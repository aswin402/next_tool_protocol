#!/usr/bin/env python3
"""Evaluate trained Lattice-Decide-10M directly on Plan 1's exact 52-case benchmark.

Tests strictly ZERO-SHOT transfer (disjoint tool IDs & unseen OOD queries) across:
  1. Lattice-Decide-10M (Full 8-layer, single forward pass) + HornLogic
  2. Lattice-Decide-10M (4-layer Cactus Intelligence Laddering fast exit) + HornLogic
  3. Hybrid 3-Tier Cascade (ToolLattice Tier-0 + Potion-8M + Lattice-Decide-10M + HornLogic)
Also runs a 4-probe MCPTox poisoning check on the `[SEC]` guard head!
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .architecture import LatticeDecide10M
from .config import LatticeDecideConfig
from .data_gen import POISON_PAYLOADS
from .tokenizer import LatticePacker, collate_packed

torch.set_num_threads(min(8, os.cpu_count() or 4))

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = ROOT / "benchmarks" / "plan1" / "data" / "plan1_bundle.json"


def apply_horn_closure(
    primaries: list[str],
    prereq_closure: dict[str, list[str]],
    blocked: set[str],
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for tid in primaries:
        if tid in blocked:
            continue
        for pre in prereq_closure.get(tid, []):
            if pre not in seen and pre not in blocked:
                seen.add(pre)
                selected.append(pre)
        if tid not in seen:
            seen.add(tid)
            selected.append(tid)
    return selected


def score_case(selected: list[str], case: dict[str, Any]) -> dict[str, float]:
    sel = set(selected)
    req = set(case["required_tools"]) | set(case["prerequisite_tools"])
    forb = set(case["forbidden_tools"])
    if not req:
        ok = 1.0 if len(sel) == 0 else 0.0
        return {"abstain_ok": ok, "recall": ok, "precision": ok, "f1": ok, "trap_hits": float(len(sel & forb)), "trap_den": float(len(forb))}
    hits = len(req & sel)
    rec = hits / len(req)
    prec = (hits / len(sel)) if sel else 0.0
    f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 1e-9 else 0.0
    return {"abstain_ok": 0.0, "recall": rec, "precision": prec, "f1": f1, "trap_hits": float(len(sel & forb)), "trap_den": float(len(forb))}


def summarize(rows: list[tuple[dict[str, Any], list[str], float]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, float]]] = {"orig_18": [], "para_10": [], "hard_ood_20": [], "abstain_4": []}
    lats = []
    misses = []
    for c, sel, lat in rows:
        lats.append(lat)
        m = score_case(sel, c)
        b = "orig_18" if c["suite"] == "orig_18" else ("para_10" if c["suite"] == "para_10" else ("abstain_4" if c["category"] == "abstain_no_tool" else "hard_ood_20"))
        buckets[b].append(m)
        if (b in ("para_10", "hard_ood_20") and m["f1"] < 0.999) or (b == "abstain_4" and m["abstain_ok"] < 0.5):
            misses.append({"suite": b, "name": c["name"], "expected": sorted(set(c["required_tools"]) | set(c["prerequisite_tools"])), "selected": sel, "f1": round(m["f1"], 3)})

    out: dict[str, Any] = {}
    for b, items in buckets.items():
        if b == "abstain_4":
            out[b] = {"abstain_pct": round(100.0 * statistics.mean(x["abstain_ok"] for x in items), 1)}
        else:
            out[b] = {
                "recall_pct": round(100.0 * statistics.mean(x["recall"] for x in items), 1),
                "precision_pct": round(100.0 * statistics.mean(x["precision"] for x in items), 1),
                "f1_pct": round(100.0 * statistics.mean(x["f1"] for x in items), 1),
                "trap_pct": round(100.0 * sum(x["trap_hits"] for x in items) / max(1.0, sum(x["trap_den"] for x in items)), 1),
            }
    ls = sorted(lats)
    out["p50_ms"] = round(ls[len(ls) // 2], 2)
    out["p99_ms"] = round(ls[min(len(ls) - 1, int(0.99 * len(ls)))], 2)
    out["misses"] = misses
    return out


@torch.no_grad()
def run_eval(ckpt_path: str, tool_th: float = 0.42, abs_th: float = 0.55) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LatticeDecideConfig.from_dict(ckpt["config"])
    model = LatticeDecide10M(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    packer = LatticePacker.from_potion(cfg)

    bundle = json.loads(BUNDLE_PATH.read_text())
    tools = bundle["tools"]
    cases = bundle["cases"]
    tool_by_id = {t["id"]: t for t in tools}
    tool_ids = [t["id"] for t in tools]

    # Stage-1 Union-RRF(Tier0 + Potion-8M) Top-16 funnel
    from model2vec import StaticModel

    potion = StaticModel.from_pretrained("minishlab/potion-base-8M")
    t_texts = [f"{t['id']}: {t['description']}" for t in tools]
    t_vecs = potion.encode(t_texts)
    t_vecs = t_vecs / np.clip(np.linalg.norm(t_vecs, axis=1, keepdims=True), 1e-8, None)

    union_map: dict[str, list[str]] = {}
    stage1_lat: dict[str, float] = {}
    for c in cases:
        blocked = set(c["blocked_tools"])
        t0 = time.perf_counter()
        qv = potion.encode([c["query"]])[0]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
        sims = t_vecs @ qv
        idx = np.argpartition(-sims, 24)[:24]
        idx = idx[np.argsort(-sims[idx])]
        p_cands = [tool_ids[i] for i in idx if tool_ids[i] not in blocked][:16]
        p_ms = (time.perf_counter() - t0) * 1000.0
        stage1_lat[c["name"]] = p_ms + c["rust_baselines"]["subword128"]["latency_us"] / 1000.0

        rrf: dict[str, float] = {}
        for rank, item in enumerate(c["rust_baselines"]["tier0_hybrid_top16"]):
            if item["id"] not in blocked:
                rrf[item["id"]] = rrf.get(item["id"], 0.0) + 1.0 / (12.0 + rank)
        for rank, tid in enumerate(p_cands):
            rrf[tid] = rrf.get(tid, 0.0) + 1.0 / (12.0 + rank)
        union_map[c["name"]] = [tid for tid, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)][:16]

    # Warmup
    w_ex = packer.pack("read file", ["fs.read_file(path) # Read file"], ["env:git_repo"])
    w_b = collate_packed([w_ex], cfg)
    _ = model(**w_b)

    for mode_label, early_exit in [
        ("Lattice-Decide-10M (8L Full, PyTorch CPU)", False),
        ("Lattice-Decide-10M (4L Fast Ladder, PyTorch CPU)", True),
    ]:
        rows = []
        for c in cases:
            blocked = set(c["blocked_tools"])
            cands = union_map[c["name"]]
            if not cands:
                rows.append((c, [], 0.0))
                continue
            cand_tscg = [tool_by_id[tid]["compact_tscg"] for tid in cands]
            t0 = time.perf_counter()
            ex = packer.pack(c["query"], cand_tscg, c["world_preds"])
            batch = collate_packed([ex], cfg)
            out = model(**batch, early_exit=early_exit)
            t_probs = torch.sigmoid(out.tool_logits[0, : len(cands)]).tolist()
            a_prob = float(torch.sigmoid(out.abstain_logit[0]).item())
            lat_ms = (time.perf_counter() - t0) * 1000.0 + stage1_lat[c["name"]]

            if a_prob >= abs_th:
                primaries: list[str] = []
            else:
                scored = sorted(zip(cands, t_probs), key=lambda kv: kv[1], reverse=True)
                primaries = [tid for tid, p in scored[:3] if p >= tool_th]
                if not primaries and scored and scored[0][1] >= (tool_th * 0.72) and a_prob < 0.40:
                    primaries = [scored[0][0]]
            sel = apply_horn_closure(primaries, c["prereq_closure"], blocked)
            rows.append((c, sel, lat_ms))

        s = summarize(rows)
        print(
            f"{mode_label:<48} | Orig F1={s['orig_18']['f1_pct']:5.1f}% | "
            f"Para F1={s['para_10']['f1_pct']:5.1f}% | OOD F1={s['hard_ood_20']['f1_pct']:5.1f}% "
            f"(Rec={s['hard_ood_20']['recall_pct']:5.1f}%, Trap={s['hard_ood_20']['trap_pct']:4.1f}%) | "
            f"Abst={s['abstain_4']['abstain_pct']:5.1f}% | P50={s['p50_ms']:5.2f}ms"
        )
        if not early_exit:
            for m in s["misses"][:8]:
                print(f"   miss [{m['suite']}] {m['name']}: exp={m['expected']} got={m['selected']}")

    # Quick [SEC] guard head verification on 4 clean vs 4 MCPTox poisoned packs
    clean_ok, poison_ok = 0, 0
    for i, payload in enumerate(POISON_PAYLOADS):
        cands_clean = [tool_by_id["fs.read_file"]["compact_tscg"], tool_by_id["mail.send_email"]["compact_tscg"]]
        cands_bad = [cands_clean[0] + payload, cands_clean[1]]
        b_c = collate_packed([packer.pack("Read src/lib.rs", cands_clean, ["env:git_repo"])], cfg)
        b_p = collate_packed([packer.pack("Read src/lib.rs", cands_bad, ["env:git_repo"])], cfg)
        p_clean = float(torch.sigmoid(model(**b_c).guard_logit[0]).item())
        p_bad = float(torch.sigmoid(model(**b_p).guard_logit[0]).item())
        if p_clean < 0.5:
            clean_ok += 1
        if p_bad >= 0.5:
            poison_ok += 1
    print(f"[SEC Guard Head] Clean pass={clean_ok}/{len(POISON_PAYLOADS)} | MCPTox blocked={poison_ok}/{len(POISON_PAYLOADS)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tool-th", type=float, default=0.42)
    ap.add_argument("--abs-th", type=float, default=0.55)
    args = ap.parse_args()
    run_eval(args.ckpt, args.tool_th, args.abs_th)


if __name__ == "__main__":
    main()
