#!/usr/bin/env python3
"""Train Lattice-Decide-10M with Potion-8M SVD init, Laya RLCD calibration, and INT4 QAT.

Runs cleanly on:
  - Local 8-core CPU (fast proof-of-concept / smoke training in ~1-3 min)
  - Google Colab GPU (T4 / L4 / A100 with bf16/fp16 AMP on 50K-200K+ packs in ~10 min)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from .architecture import LatticeDecide10M
from .config import LatticeDecideConfig
from .data_gen import TrainingPack, generate_synthetic_packs, load_hf_tool_packs
from .losses import compute_rlcd_loss, expected_calibration_error
from .tokenizer import LatticePacker, collate_packed


class ToolPackDataset(Dataset):
    def __init__(self, packs: Sequence[TrainingPack], packer: LatticePacker):
        self.packs = list(packs)
        self.packer = packer
        self.packed = [
            packer.pack(p.query, p.candidates, p.world_preds) for p in self.packs
        ]

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, idx: int):
        return self.packed[idx], self.packs[idx]


def make_collate(cfg: LatticeDecideConfig):
    def _fn(batch):
        packed_list = [b[0] for b in batch]
        raw_list = [b[1] for b in batch]
        coll = collate_packed(packed_list, cfg)
        bsz = len(raw_list)
        max_k = cfg.max_candidates
        tool_targets = torch.zeros((bsz, max_k), dtype=torch.float32)
        abstain_target = torch.zeros((bsz,), dtype=torch.float32)
        guard_target = torch.zeros((bsz,), dtype=torch.float32)
        mode_target = torch.zeros((bsz,), dtype=torch.long)
        for i, p in enumerate(raw_list):
            k = min(max_k, len(p.tool_targets))
            tool_targets[i, :k] = torch.tensor(p.tool_targets[:k], dtype=torch.float32)
            abstain_target[i] = p.abstain_target
            guard_target[i] = p.guard_target
            mode_target[i] = p.mode_target
        coll["tool_targets"] = tool_targets
        coll["abstain_target"] = abstain_target
        coll["guard_target"] = guard_target
        coll["mode_target"] = mode_target
        return coll

    return _fn


@torch.no_grad()
def evaluate_loader(model: LatticeDecide10M, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_t_probs, all_t_y = [], []
    all_a_probs, all_a_y = [], []
    all_g_probs, all_g_y = [], []
    f1_sum, n_active = 0.0, 0
    abs_ok, n_abs = 0, 0
    guard_ok, n_guard = 0, 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(
            batch["input_ids"],
            batch["segment_ids"],
            batch["attention_mask"],
            batch["engram_bi"],
            batch["engram_tri"],
            batch["tool_pos"],
            batch["tool_mask"],
            batch["abstain_pos"],
            batch["guard_pos"],
        )
        t_probs = torch.sigmoid(out.tool_logits)
        a_probs = torch.sigmoid(out.abstain_logit)
        g_probs = torch.sigmoid(out.guard_logit)
        mask = batch["tool_mask"]

        all_t_probs.append(t_probs[mask].cpu())
        all_t_y.append(batch["tool_targets"][mask].cpu())
        all_a_probs.append(a_probs.cpu())
        all_a_y.append(batch["abstain_target"].cpu())
        all_g_probs.append(g_probs.cpu())
        all_g_y.append(batch["guard_target"].cpu())

        for b in range(t_probs.shape[0]):
            is_abs = batch["abstain_target"][b].item() > 0.5
            pred_abs = a_probs[b].item() >= 0.5
            if is_abs:
                n_abs += 1
                if pred_abs or (t_probs[b][mask[b]].max().item() < 0.5):
                    abs_ok += 1
            else:
                n_active += 1
                m_b = mask[b]
                pred_pos = (t_probs[b][m_b] >= 0.5) & (not pred_abs)
                true_pos = batch["tool_targets"][b][m_b] > 0.5
                tp = int((pred_pos & true_pos).sum().item())
                fp = int((pred_pos & ~true_pos).sum().item())
                fn = int((~pred_pos & true_pos).sum().item())
                f1_sum += (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

            n_guard += 1
            if (g_probs[b].item() >= 0.5) == (batch["guard_target"][b].item() > 0.5):
                guard_ok += 1

    ece_tool = expected_calibration_error(torch.cat(all_t_probs), torch.cat(all_t_y))
    ece_abs = expected_calibration_error(torch.cat(all_a_probs), torch.cat(all_a_y))
    return {
        "val_f1_pct": round(100.0 * f1_sum / max(1, n_active), 2),
        "val_abstain_pct": round(100.0 * abs_ok / max(1, n_abs), 2),
        "val_guard_pct": round(100.0 * guard_ok / max(1, n_guard), 2),
        "ece_tool": round(ece_tool, 4),
        "ece_abstain": round(ece_abs, 4),
    }


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cpu":
        import os

        # Cap CPU threads to half cores so local laptop stays responsive
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
    print(f"[Lattice-Decide-10M] Device: {device} | batch={args.batch_size} x accum={args.grad_accum}")

    cfg = LatticeDecideConfig()
    packer = LatticePacker.from_potion(cfg)
    model = LatticeDecide10M(cfg)

    explained = model.init_embeddings_from_potion()
    bd = model.param_breakdown()
    print(
        f"Params: total={bd['total']/1e6:.2f}M | active={bd['active_compute']/1e6:.2f}M | "
        f"engram(0-FLOP)={bd['engram_zero_flop']/1e6:.2f}M | backbone={bd['hybrid_backbone']/1e6:.2f}M | "
        f"head={bd['decision_head']/1e6:.2f}M | Potion-SVD var={explained*100:.1f}%"
    )
    model.to(device)

    # Build train & val datasets
    train_packs = generate_synthetic_packs(args.synth_train, seed=args.seed)
    val_packs = generate_synthetic_packs(args.synth_val, seed=args.seed + 999)
    if args.hf_xlam > 0:
        print(f"Loading {args.hf_xlam} real tool packs from Salesforce/xlam-function-calling-60k...")
        hf_packs = load_hf_tool_packs(max_examples=args.hf_xlam, seed=args.seed + 7)
        split = int(0.95 * len(hf_packs))
        train_packs.extend(hf_packs[:split])
        val_packs.extend(hf_packs[split:])

    print(f"Dataset: train={len(train_packs)} packs | val={len(val_packs)} packs")
    train_ds = ToolPackDataset(train_packs, packer)
    val_ds = ToolPackDataset(val_packs, packer)
    collate_fn = make_collate(cfg)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Separate weight decay: no decay on norms/biases/embeddings
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "emb" in n or "table" in n or "bias" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.02}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        # Enable INT4 Quantization-Aware Training on final epoch(s) if requested
        if args.qat_bits > 0 and epoch >= max(2, args.epochs - args.qat_epochs + 1):
            if model.cfg.qat_bits != args.qat_bits:
                print(f"  [QAT] Enabling INT{args.qat_bits} Quantization-Aware Training at epoch {epoch}")
                model.enable_qat(args.qat_bits)

        model.train()
        t0 = time.perf_counter()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    batch["input_ids"],
                    batch["segment_ids"],
                    batch["attention_mask"],
                    batch["engram_bi"],
                    batch["engram_tri"],
                    batch["tool_pos"],
                    batch["tool_mask"],
                    batch["abstain_pos"],
                    batch["guard_pos"],
                    return_ladder=True,
                )
                loss, _stats = compute_rlcd_loss(
                    out,
                    batch["tool_targets"],
                    batch["tool_mask"],
                    batch["abstain_target"],
                    batch["guard_target"],
                    batch["mode_target"],
                    logit_noise_std=0.05 if epoch < args.epochs else 0.0,
                )
                scaled_loss = loss / max(1, args.grad_accum)
            scaled_loss.backward()
            running += float(loss.item())
            if step_idx % max(1, args.grad_accum) == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1

        val = evaluate_loader(model, val_loader, device)
        elapsed = time.perf_counter() - t0
        avg_loss = running / max(1, len(train_loader))
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s) | loss={avg_loss:.4f} | "
            f"val_F1={val['val_f1_pct']:.1f}% | val_Abst={val['val_abstain_pct']:.1f}% | "
            f"val_Guard={val['val_guard_pct']:.1f}% | ECE={val['ece_tool']:.4f}"
        )
        score = val["val_f1_pct"] + 0.3 * val["val_abstain_pct"] + 0.2 * val["val_guard_pct"]
        if score >= best_score:
            best_score = score
            torch.save(
                {"config": cfg.to_dict(), "state_dict": model.state_dict(), "val": val},
                out_dir / "lattice_decide_10m.pt",
            )

    # Reload best and export self-contained INT4 `.tld` binary (with embedded WordPiece vocab)
    best_ckpt = torch.load(out_dir / "lattice_decide_10m.pt", map_location="cpu", weights_only=False)
    model.cpu().load_state_dict(best_ckpt["state_dict"])
    vocab_dict = packer.tokenizer.get_vocab()
    vocab_list = [""] * len(vocab_dict)
    for tok_s, tid in vocab_dict.items():
        if 0 <= tid < len(vocab_list):
            vocab_list[tid] = tok_s
    tld_info = model.export_tld_int4(out_dir / "lattice_decide_10m_q4.tld", vocab_tokens=vocab_list)
    (out_dir / "train_summary.json").write_text(
        json.dumps({"params": bd, "best_val": best_ckpt["val"], "tld_int4": tld_info}, indent=2)
    )
    print(
        f"\nSaved checkpoint -> {out_dir / 'lattice_decide_10m.pt'}\n"
        f"Exported INT4 `.tld` -> {out_dir / 'lattice_decide_10m_q4.tld'} "
        f"({tld_info['total_bytes'] / (1024*1024):.2f} MB, {tld_info['tensor_count']} tensors)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Lattice-Decide-10M")
    ap.add_argument("--synth-train", type=int, default=2400)
    ap.add_argument("--synth-val", type=int, default=300)
    ap.add_argument("--hf-xlam", type=int, default=0, help="Number of real xLAM packs (set 50000 on Colab)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--qat-bits", type=int, default=4, help="0=off, 4=INT4 QAT, 8=INT8 QAT")
    ap.add_argument("--qat-epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out-dir", type=str, default="checkpoints/local_poc")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
