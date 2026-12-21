"""Lattice-Decide-10M v4: Dual-Stream Cross-Attention + ColBERT MaxSim + Laya Decision Head.

Key breakthroughs over v1-v3 single-sequence packing:
  1. 100% permutation-equivariant across all K candidates (zero RoPE distance bias).
  2. 28x fewer attention pairs (`Lc x Lq` cross-attention vs `(Lq + K*Lc)^2` self-attention).
  3. Frozen Rank-128 Potion-8M SVD token embeddings (`80.4%` variance) + explicit
     16-dim ColBERT Raw & Contextual MaxSim residual bridge (`sim_mlp` + `sim_skip`).
  4. Selective INT4 `TLD2` export (`~4.45 MB` self-contained with 29,528 WordPiece vocab):
     large weight matrices quantized to symmetric per-row Q4_0, tiny skip/head layers kept
     in crisp FP16 for zero calibration drop.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .architecture import BiLivConvBlock, ModelOutput, MonarchHadamardMixer, QATLinear, ZCRMSNorm


class CrossAttnBlock(nn.Module):
    """Permutation-equivariant GQA cross/self-attention (no RoPE) with QK ZCRMSNorm."""

    def __init__(
        self,
        d_model: int,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.groups = num_q_heads // num_kv_heads
        self.q_proj = QATLinear(d_model, d_model, bias=False)
        self.k_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = QATLinear(d_model, d_model, bias=False)
        self.q_norm = ZCRMSNorm(self.head_dim)
        self.k_norm = ZCRMSNorm(self.head_dim)
        self.drop_p = dropout

    def forward(self, c: torch.Tensor, q: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        bk, lc, d = c.shape
        lq = q.shape[1]
        qh = self.q_norm(self.q_proj(c).view(bk, lc, self.num_q_heads, self.head_dim).transpose(1, 2))
        kh = self.k_norm(self.k_proj(q).view(bk, lq, self.num_kv_heads, self.head_dim).transpose(1, 2))
        vh = self.v_proj(q).view(bk, lq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.groups > 1:
            kh = kh.repeat_interleave(self.groups, dim=1)
            vh = vh.repeat_interleave(self.groups, dim=1)
        bias = torch.zeros((bk, 1, 1, lq), device=c.device, dtype=qh.dtype)
        bias.masked_fill_(~q_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=bias, dropout_p=self.drop_p if self.training else 0.0
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(bk, lc, d))


class SymDecisionLayer(nn.Module):
    """Permutation-equivariant self-attention + SwiGLU layer over K + 3 markers."""

    def __init__(
        self,
        d_model: int = 256,
        ffn_dim: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.norm1 = ZCRMSNorm(d_model)
        self.attn = CrossAttnBlock(d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, dropout=dropout)
        self.norm2 = ZCRMSNorm(d_model)
        self.w_gate = QATLinear(d_model, ffn_dim, bias=False)
        self.w_up = QATLinear(d_model, ffn_dim, bias=False)
        self.w_down = QATLinear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n1 = self.norm1(x)
        x = x + self.attn(n1, n1, mask)
        h = self.norm2(x)
        x = x + self.drop(self.w_down(F.silu(self.w_gate(h)) * self.w_up(h)))
        return x


class QueryEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, k: int = 5, monarch_blocks: int = 16):
        super().__init__()
        self.norm1 = ZCRMSNorm(d_model)
        self.conv = BiLivConvBlock(d_model, kernel_size=k)
        self.norm2 = ZCRMSNorm(d_model)
        self.ch = MonarchHadamardMixer(d_model, num_blocks=monarch_blocks)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.conv(self.norm1(x), mask)
        x = x + self.ch(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class CandCrossLayer(nn.Module):
    def __init__(self, d_model: int = 256, k: int = 5, monarch_blocks: int = 16):
        super().__init__()
        self.norm_conv = ZCRMSNorm(d_model)
        self.conv = BiLivConvBlock(d_model, kernel_size=k)
        self.norm_x = ZCRMSNorm(d_model)
        self.norm_q = ZCRMSNorm(d_model)
        self.xattn = CrossAttnBlock(d_model, num_q_heads=8, num_kv_heads=2)
        self.norm_ch = ZCRMSNorm(d_model)
        self.ch = MonarchHadamardMixer(d_model, num_blocks=monarch_blocks)

    def forward(
        self,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        q: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> torch.Tensor:
        c = c + self.conv(self.norm_conv(c), c_mask)
        c = c + self.xattn(self.norm_x(c), self.norm_q(q), q_mask)
        c = c + self.ch(self.norm_ch(c))
        return c * c_mask.unsqueeze(-1).to(c.dtype)


class LatticeDecideV4(nn.Module):
    """8.52M-param Dual-Stream Cross-Attention + ColBERT MaxSim + Laya Decision Model."""

    def __init__(
        self,
        vocab_size: int = 29532,
        emb_dim: int = 128,
        d_model: int = 256,
        engram_buckets: int = 16384,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.engram_buckets = engram_buckets

        self.tok_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.tok_proj = QATLinear(emb_dim, d_model, bias=False)
        self.emb_norm = ZCRMSNorm(d_model)

        self.engram_table = nn.Embedding(engram_buckets, 64)
        self.engram_proj = QATLinear(128, d_model, bias=False)
        self.engram_gate = QATLinear(d_model * 2, d_model, bias=True)

        self.q_layers = nn.ModuleList([QueryEncoderLayer(d_model) for _ in range(2)])
        self.c_layers = nn.ModuleList([CandCrossLayer(d_model) for _ in range(3)])
        self.q_final_norm = ZCRMSNorm(d_model)
        self.c_final_norm = ZCRMSNorm(d_model)

        self.q_pool_w = QATLinear(d_model, 1, bias=False)
        self.c_pool_w = QATLinear(d_model, 1, bias=False)

        self.sim_mlp = nn.Sequential(
            QATLinear(16, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, d_model, bias=True),
        )
        self.sim_skip = QATLinear(16, 1, bias=True)

        self.role_emb = nn.Embedding(4, d_model)
        self.abs_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.sec_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dh_layers = nn.ModuleList([SymDecisionLayer(d_model, 512, 8, 2) for _ in range(2)])
        self.dh_norm = ZCRMSNorm(d_model)

        self.q_score_proj = QATLinear(d_model, d_model, bias=False)
        self.t_score_proj = QATLinear(d_model, d_model, bias=False)
        self.tool_mlp = nn.Sequential(
            QATLinear(d_model * 3, d_model, bias=True),
            nn.SiLU(),
            QATLinear(d_model, 1, bias=True),
        )
        self.abstain_head = nn.Sequential(
            QATLinear(d_model * 2 + 6, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, 1, bias=True),
        )
        self.guard_head = nn.Sequential(
            QATLinear(d_model * 2, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, 1, bias=True),
        )
        self.mode_head = QATLinear(d_model, 4, bias=True)
        self.log_temp = nn.Parameter(torch.zeros(1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    @torch.no_grad()
    def init_from_potion(self, model_name: str = "minishlab/potion-base-8M") -> float:
        from model2vec import StaticModel

        static_m = StaticModel.from_pretrained(model_name)
        mat = torch.from_numpy(np.array(static_m.embedding, dtype=np.float32, copy=True))
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        r = self.emb_dim
        var = float((s[:r].pow(2).sum() / s.pow(2).sum()).item())
        sq = s[:r].sqrt()
        left = u[:, :r] * sq.unsqueeze(0)
        right = sq.unsqueeze(1) * vh[:r, :]
        v = min(mat.shape[0], self.vocab_size)
        self.tok_emb.weight[:v].copy_(left[:v])
        self.tok_emb.weight[0].zero_()
        self.tok_proj.weight.zero_()
        self.tok_proj.weight[: self.d_model, :r].copy_(right[:, : self.d_model].T)
        self.tok_emb.weight.requires_grad_(False)
        return var

    def enable_selective_qat(self, bits: int = 4) -> None:
        for mod in self.modules():
            if isinstance(mod, MonarchHadamardMixer):
                mod.qat_bits = bits
            elif isinstance(mod, QATLinear):
                mod.qat_bits = bits if (mod.in_features >= 128 and mod.out_features >= 64) else 0

    @staticmethod
    def _colbert_stats(q_v: torch.Tensor, c_v: torch.Tensor, q_mask: torch.Tensor, c_mask: torch.Tensor):
        qn = F.normalize(q_v.float(), dim=-1, eps=1e-6)
        cn = F.normalize(c_v.float(), dim=-1, eps=1e-6)
        sim = torch.einsum("bld,bkmd->bklm", qn, cn)
        qm_f = q_mask.float()
        cm_f = c_mask.float()
        q_len = qm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        c_len = cm_f.sum(dim=-1).clamp(min=1.0)

        q2c_m = sim.masked_fill(~c_mask.unsqueeze(2), -1e4).max(dim=-1).values
        q2c_m = torch.where(c_mask.any(dim=-1, keepdim=True), q2c_m, torch.zeros_like(q2c_m))
        q2c_mean = (q2c_m * qm_f.unsqueeze(1)).sum(dim=-1) / q_len

        c2q_m = sim.masked_fill(~q_mask.unsqueeze(1).unsqueeze(-1), -1e4).max(dim=-2).values
        c2q_m = torch.where(q_mask.any(dim=-1).view(-1, 1, 1), c2q_m, torch.zeros_like(c2q_m))
        c2q_mean = (c2q_m * cm_f).sum(dim=-1) / c_len

        q2c_valid = q2c_m.masked_fill(~q_mask.unsqueeze(1), -1e4)
        top1 = q2c_valid.max(dim=-1).values.clamp(-1.0, 1.0)
        top2 = q2c_valid.topk(2, dim=-1).values[..., 1].clamp(-1.0, 1.0) if q2c_valid.shape[-1] >= 2 else top1
        min_q = q2c_m.masked_fill(~q_mask.unsqueeze(1), 1e4).min(dim=-1).values.clamp(-1.0, 1.0)

        q_mean = F.normalize((qn * qm_f.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        c_mean = F.normalize((cn * cm_f.unsqueeze(-1)).sum(dim=2), dim=-1, eps=1e-6)
        cos_mean = (q_mean.unsqueeze(1) * c_mean).sum(dim=-1)
        return q2c_mean, c2q_mean, top1, top2, min_q, cos_mean

    @staticmethod
    def _zscore(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()
        cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mu = (x * m).sum(dim=-1, keepdim=True) / cnt
        var = ((x - mu).pow(2) * m).sum(dim=-1, keepdim=True) / cnt
        return ((x - mu) / (var.sqrt() + 0.05)).clamp(-4.0, 4.0) * m

    def forward(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        c_ids: torch.Tensor,
        c_mask: torch.Tensor,
        tool_mask: torch.Tensor,
        c_ebi: torch.Tensor,
        c_etri: torch.Tensor,
        engram_drop: float = 0.0,
    ) -> ModelOutput:
        b, lq = q_ids.shape
        _, k, lc = c_ids.shape
        d = self.d_model

        q_emb_raw = self.tok_emb(q_ids)
        c_emb_raw = self.tok_emb(c_ids)

        rq2c, rc2q, rtop1, rtop2, rminq, rcos = self._colbert_stats(q_emb_raw, c_emb_raw, q_mask, c_mask)
        eq = (q_ids[:, None, :, None] == c_ids[:, :, None, :]) & q_mask[:, None, :, None] & c_mask[:, :, None, :]
        exact_ov = eq.any(dim=-1).float().sum(dim=-1) / q_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        qx = self.emb_norm(self.tok_proj(q_emb_raw))
        for ql in self.q_layers:
            qx = ql(qx, q_mask)
        qx = self.q_final_norm(qx)

        cx = self.emb_norm(self.tok_proj(c_emb_raw)).view(b * k, lc, d)
        cm_flat = c_mask.view(b * k, lc)
        if not (self.training and engram_drop > 0.0 and torch.rand((), device=cx.device).item() < engram_drop):
            eb = self.engram_table(c_ebi.view(b * k, lc))
            et = self.engram_table(c_etri.view(b * k, lc))
            ev = self.engram_proj(torch.cat((eb, et), dim=-1))
            eg = torch.sigmoid(self.engram_gate(torch.cat((cx, ev), dim=-1)))
            cx = cx + eg * ev

        q_rep = qx.unsqueeze(1).expand(b, k, lq, d).reshape(b * k, lq, d)
        qm_rep = q_mask.unsqueeze(1).expand(b, k, lq).reshape(b * k, lq)
        for cl in self.c_layers:
            cx = cl(cx, cm_flat, q_rep, qm_rep)
        cx = self.c_final_norm(cx).view(b, k, lc, d)

        cq2c, cc2q, ctop1, _, _, ccos = self._colbert_stats(qx, cx, q_mask, c_mask)

        sim_feats = torch.stack(
            [
                rq2c, rc2q, rtop1, rtop2, rminq, rcos, exact_ov,
                self._zscore(rq2c, tool_mask),
                self._zscore(rcos, tool_mask),
                self._zscore(rtop1, tool_mask),
                cq2c, cc2q, ctop1, ccos,
                self._zscore(cq2c, tool_mask),
                self._zscore(ccos, tool_mask),
            ],
            dim=-1,
        ).to(qx.dtype)

        qw = self.q_pool_w(qx).squeeze(-1).masked_fill(~q_mask, -1e4)
        h_q = torch.einsum("bl,bld->bd", F.softmax(qw, dim=-1), qx)

        cw = self.c_pool_w(cx).squeeze(-1).masked_fill(~c_mask, -1e4)
        h_c = torch.einsum("bkl,bkld->bkd", F.softmax(cw, dim=-1), cx) + self.sim_mlp(sim_feats)

        all_c_mask = (c_mask & tool_mask.unsqueeze(-1)).view(b, k * lc)
        all_c = cx.view(b, k * lc, d).masked_fill(~all_c_mask.unsqueeze(-1), -1e4)
        cand_max = all_c.max(dim=1).values
        cand_max = torch.where(all_c_mask.any(dim=1, keepdim=True), cand_max, torch.zeros_like(cand_max))

        h_abs = self.abs_token.expand(b, 1, d).squeeze(1)
        h_sec = self.sec_token.expand(b, 1, d).squeeze(1) + cand_max

        markers = torch.cat((h_q.unsqueeze(1), h_c, h_abs.unsqueeze(1), h_sec.unsqueeze(1)), dim=1)
        roles = torch.cat(
            (
                torch.zeros((b, 1), device=qx.device, dtype=torch.long),
                torch.ones((b, k), device=qx.device, dtype=torch.long),
                torch.full((b, 1), 2, device=qx.device, dtype=torch.long),
                torch.full((b, 1), 3, device=qx.device, dtype=torch.long),
            ),
            dim=1,
        )
        m_mask = torch.cat(
            (
                torch.ones((b, 1), device=qx.device, dtype=torch.bool),
                tool_mask,
                torch.ones((b, 2), device=qx.device, dtype=torch.bool),
            ),
            dim=1,
        )
        m = markers + self.role_emb(roles)
        for dl in self.dh_layers:
            m = dl(m, m_mask)
        m = self.dh_norm(m)

        q_out, t_out, abs_out, sec_out = m[:, 0, :], m[:, 1 : 1 + k, :], m[:, 1 + k, :], m[:, 2 + k, :]
        q_exp = q_out.unsqueeze(1).expand(-1, k, -1)
        bi_dot = (self.q_score_proj(q_exp) * self.t_score_proj(t_out)).sum(dim=-1) / math.sqrt(d)
        mlp_sc = self.tool_mlp(torch.cat((q_exp, t_out, q_exp * t_out), dim=-1)).squeeze(-1)
        skip_sc = self.sim_skip(sim_feats).squeeze(-1)
        temp = self.log_temp.exp().clamp(0.25, 4.0)
        tool_logits = ((bi_dot + mlp_sc + skip_sc) / temp).masked_fill(~tool_mask, -1e4)

        def safe_max(x: torch.Tensor) -> torch.Tensor:
            return x.masked_fill(~tool_mask, -1e4).max(dim=-1).values.clamp(-1.0, 1.0)

        def safe_mean(x: torch.Tensor) -> torch.Tensor:
            return (x * tool_mask.float()).sum(dim=-1) / tool_mask.float().sum(dim=-1).clamp(min=1.0)

        g_stats = torch.stack(
            [safe_max(rq2c), safe_mean(rq2c), safe_max(rcos), safe_max(rtop1), safe_max(cq2c), safe_max(ccos)],
            dim=-1,
        ).to(qx.dtype)
        abstain_logit = self.abstain_head(torch.cat((q_out, abs_out, g_stats), dim=-1)).squeeze(-1) / temp
        guard_logit = self.guard_head(torch.cat((q_out, sec_out), dim=-1)).squeeze(-1)
        mode_logits = self.mode_head(q_out)
        return ModelOutput(tool_logits, abstain_logit, guard_logit, mode_logits, None, None)

    @torch.no_grad()
    def export_tld2_int4(
        self,
        out_path: str | Path,
        vocab_tokens: Optional[list[str]] = None,
        tok_emb_q8: bool = True,
        max_c_tokens: int = 18,
    ) -> dict[str, int]:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors_meta, chunks, offset = [], [], 0
        for name, param in self.named_parameters():
            t = param.detach().cpu().float().contiguous()
            shape = list(t.shape)
            is_large_q4 = (t.ndim >= 2 and t.shape[-1] >= 64 and (t.numel() // t.shape[-1]) >= 64) or (
                t.ndim == 3 and t.shape[-1] >= 16
            )
            if tok_emb_q8 and name == "tok_emb.weight":
                flat = t.view(-1, t.shape[-1])
                scale = (flat.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-4)
                q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
                sb = scale.squeeze(-1).to(torch.float16).numpy().tobytes()
                chunk = sb + q.numpy().tobytes()
                tensors_meta.append(
                    {
                        "name": name,
                        "dtype": "q8_0",
                        "shape": shape,
                        "offset": offset,
                        "nbytes": len(chunk),
                        "scales_nbytes": len(sb),
                    }
                )
            elif is_large_q4:
                flat = t.view(-1, t.shape[-1])
                scale = (flat.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-4)
                q = torch.clamp(torch.round(flat / scale), -7, 7).to(torch.int8) + 8
                if q.shape[1] % 2 == 1:
                    q = F.pad(q, (0, 1), value=8)
                qu = q.to(torch.uint8)
                packed = (qu[:, 0::2] | (qu[:, 1::2] << 4)).numpy().tobytes()
                sb = scale.squeeze(-1).to(torch.float16).numpy().tobytes()
                chunk = sb + packed
                tensors_meta.append(
                    {
                        "name": name,
                        "dtype": "q4_0",
                        "shape": shape,
                        "offset": offset,
                        "nbytes": len(chunk),
                        "scales_nbytes": len(sb),
                    }
                )
            else:
                chunk = t.to(torch.float16).numpy().tobytes()
                tensors_meta.append(
                    {"name": name, "dtype": "f16", "shape": shape, "offset": offset, "nbytes": len(chunk)}
                )
            chunks.append(chunk)
            offset += len(chunk)
        cfg_d = {
            "arch": "dual_stream_v4",
            "vocab_size": self.vocab_size,
            "emb_factor_dim": self.emb_dim,
            "d_model": self.d_model,
            "engram_buckets": self.engram_buckets,
            "engram_dim": 64,
            "q_layers": 2,
            "c_layers": 3,
            "dh_layers": 2,
            "conv_kernel_size": 5,
            "num_q_heads": 8,
            "num_kv_heads": 2,
            "monarch_blocks": 16,
            "max_candidates": 16,
            "max_q_tokens": 36,
            "max_c_tokens": max_c_tokens,
            "tool_marker_id": 29528,
        }
        header_obj: dict[str, object] = {"config": cfg_d, "tensors": tensors_meta}
        if vocab_tokens is not None:
            vb = "\n".join(vocab_tokens).encode("utf-8")
            header_obj["vocab_offset"] = offset
            header_obj["vocab_nbytes"] = len(vb)
            chunks.append(vb)
            offset += len(vb)
        hdr = json.dumps(header_obj).encode("utf-8")
        with out_path.open("wb") as f:
            f.write(b"TLD2")
            f.write(struct.pack("<I", len(hdr)))
            f.write(hdr)
            for ch in chunks:
                f.write(ch)
        return {"total_bytes": 8 + len(hdr) + offset, "tensor_count": len(tensors_meta)}


class DiffGatedAttnBlock(nn.Module):
    """Unified Diff-Transformer V2 + Qwen3 Post-SDPA Sigmoid Gated Attention (no RoPE).

    1. Pairs adjacent query heads `(2p, 2p+1)` with token-wise excitatory/inhibitory
       subtraction (`H_{2p} - lam_{2p}*H_{2p+1}`, `H_{2p+1} - lam_{2p+1}*H_{2p}`) to cancel
       shared background-word noise between confusable sibling tools at 0 extra attention FLOPs.
    2. Multiplies differential SDPA output by an element-wise query-dependent sigmoid gate
       `sigmoid(x W_g + b_g)` (Qwen NeurIPS 2025 Best Paper) to eliminate attention sinks.
    """

    def __init__(
        self,
        d_model: int,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.groups = num_q_heads // num_kv_heads
        self.q_proj = QATLinear(d_model, d_model, bias=False)
        self.k_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = QATLinear(d_model, d_model, bias=False)
        self.q_norm = ZCRMSNorm(self.head_dim)
        self.k_norm = ZCRMSNorm(self.head_dim)
        self.lam_proj = QATLinear(d_model, num_q_heads, bias=True)
        self.gate_proj = QATLinear(d_model, d_model, bias=True)
        self.drop_p = dropout

    def forward(self, c: torch.Tensor, q: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        bk, lc, d = c.shape
        lq = q.shape[1]
        qh = self.q_norm(self.q_proj(c).view(bk, lc, self.num_q_heads, self.head_dim).transpose(1, 2))
        kh = self.k_norm(self.k_proj(q).view(bk, lq, self.num_kv_heads, self.head_dim).transpose(1, 2))
        vh = self.v_proj(q).view(bk, lq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.groups > 1:
            kh = kh.repeat_interleave(self.groups, dim=1)
            vh = vh.repeat_interleave(self.groups, dim=1)
        bias = torch.zeros((bk, 1, 1, lq), device=c.device, dtype=qh.dtype)
        bias.masked_fill_(~q_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=bias, dropout_p=self.drop_p if self.training else 0.0
        )  # [bk, H, lc, hd]
        out = out.transpose(1, 2).contiguous()  # [bk, lc, H, hd]
        lam = torch.sigmoid(self.lam_proj(c)).unsqueeze(-1)  # [bk, lc, H, 1]
        even = out[:, :, 0::2, :]
        odd = out[:, :, 1::2, :]
        d_even = even - lam[:, :, 0::2, :] * odd
        d_odd = odd - lam[:, :, 1::2, :] * even
        diff = torch.stack((d_even, d_odd), dim=3).reshape(bk, lc, d)
        gate = torch.sigmoid(self.gate_proj(c))
        return self.o_proj(diff * gate)


class CandCrossOnlyLayer(nn.Module):
    """MICE Minimal-Interaction Candidate Layer: DiffGated Cross-Attention + Monarch mixer.

    No BiLivConv here because 2 deep `c_pre_layers` (BiLivConv + Monarch) already ran offline
    and are 100% cached in `PrecomputedCandidate` (`0.0 ms` at query time).
    """

    def __init__(self, d_model: int = 256, monarch_blocks: int = 16):
        super().__init__()
        self.norm_x = ZCRMSNorm(d_model)
        self.norm_q = ZCRMSNorm(d_model)
        self.xattn = DiffGatedAttnBlock(d_model, num_q_heads=8, num_kv_heads=2)
        self.norm_ch = ZCRMSNorm(d_model)
        self.ch = MonarchHadamardMixer(d_model, num_blocks=monarch_blocks)

    def forward(
        self,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        q: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> torch.Tensor:
        c = c + self.xattn(self.norm_x(c), self.norm_q(q), q_mask)
        c = c + self.ch(self.norm_ch(c))
        return c * c_mask.unsqueeze(-1).to(c.dtype)


class Mhc2SymDecisionLayer(nn.Module):
    """Permutation-Equivariant Laya Decision Layer with DeepSeek mHC-2 Birkhoff Mixing.

    Maintains `n = 2` parallel residual streams `[B, M, 2, D]` mixed by an exact closed-form
    2x2 doubly stochastic Birkhoff matrix `[[p, 1-p], [1-p, p]]` (`p = sigmoid(theta)`),
    preserving exact identity mapping stability while separating routing vs abstain/guard lanes.
    """

    def __init__(
        self,
        d_model: int = 256,
        ffn_dim: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.norm1 = ZCRMSNorm(d_model)
        self.attn = DiffGatedAttnBlock(d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, dropout=dropout)
        self.norm2 = ZCRMSNorm(d_model)
        self.w_gate = QATLinear(d_model, ffn_dim, bias=False)
        self.w_up = QATLinear(d_model, ffn_dim, bias=False)
        self.w_down = QATLinear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.mhc_attn_pre = nn.Parameter(torch.zeros(2))
        self.mhc_attn_res = nn.Parameter(torch.tensor([2.0]))
        self.mhc_attn_post = nn.Parameter(torch.zeros(2))
        self.mhc_ffn_pre = nn.Parameter(torch.zeros(2))
        self.mhc_ffn_res = nn.Parameter(torch.tensor([2.0]))
        self.mhc_ffn_post = nn.Parameter(torch.zeros(2))

    @staticmethod
    def _mhc2_step(
        s: torch.Tensor,
        fn,
        pre_p: torch.Tensor,
        res_p: torch.Tensor,
        post_p: torch.Tensor,
    ) -> torch.Tensor:
        w_pre = F.softmax(pre_p.float(), dim=0).to(s.dtype)
        x_in = w_pre[0] * s[:, :, 0, :] + w_pre[1] * s[:, :, 1, :]
        y = fn(x_in)
        p = torch.sigmoid(res_p.float()).to(s.dtype)[0]
        q = 1.0 - p
        w_post = (2.0 * torch.sigmoid(post_p.float())).to(s.dtype)
        s0 = p * s[:, :, 0, :] + q * s[:, :, 1, :] + w_post[0] * y
        s1 = q * s[:, :, 0, :] + p * s[:, :, 1, :] + w_post[1] * y
        return torch.stack((s0, s1), dim=2)

    def forward(self, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s = self._mhc2_step(
            s,
            lambda x: self.attn(self.norm1(x), self.norm1(x), mask),
            self.mhc_attn_pre,
            self.mhc_attn_res,
            self.mhc_attn_post,
        )
        s = self._mhc2_step(
            s,
            lambda x: self.drop(self.w_down(F.silu(self.w_gate(self.norm2(x))) * self.w_up(self.norm2(x)))),
            self.mhc_ffn_pre,
            self.mhc_ffn_res,
            self.mhc_ffn_post,
        )
        return s


class LatticeDecideV7(nn.Module):
    """~8.5M-param v7 MICE-Cached Dual-Stream + DiffGatedAttn + Query-Engram + mHC-2 Model."""

    def __init__(
        self,
        vocab_size: int = 29532,
        emb_dim: int = 128,
        d_model: int = 256,
        engram_buckets: int = 16384,
        c_pre_layers: int = 2,
        c_xattn_layers: int = 1,
        query_engram: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.engram_buckets = engram_buckets
        self.num_c_pre_layers = c_pre_layers
        self.num_c_xattn_layers = c_xattn_layers
        self.query_engram = query_engram

        self.tok_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.tok_proj = QATLinear(emb_dim, d_model, bias=False)
        self.emb_norm = ZCRMSNorm(d_model)

        self.engram_table = nn.Embedding(engram_buckets, 64)
        self.engram_proj = QATLinear(128, d_model, bias=False)
        self.engram_gate = QATLinear(d_model * 2, d_model, bias=True)

        self.q_layers = nn.ModuleList([QueryEncoderLayer(d_model) for _ in range(2)])
        self.c_pre_layers = nn.ModuleList([QueryEncoderLayer(d_model) for _ in range(c_pre_layers)])
        self.c_xattn_layers = nn.ModuleList([CandCrossOnlyLayer(d_model) for _ in range(c_xattn_layers)])
        self.q_final_norm = ZCRMSNorm(d_model)
        self.c_final_norm = ZCRMSNorm(d_model)

        self.q_pool_w = QATLinear(d_model, 1, bias=False)
        self.c_pool_w = QATLinear(d_model, 1, bias=False)

        self.sim_mlp = nn.Sequential(
            QATLinear(16, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, d_model, bias=True),
        )
        self.sim_skip = QATLinear(16, 1, bias=True)

        self.role_emb = nn.Embedding(4, d_model)
        self.abs_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.sec_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dh_layers = nn.ModuleList([Mhc2SymDecisionLayer(d_model, 512, 8, 2) for _ in range(2)])
        self.dh_norm_0 = ZCRMSNorm(d_model)
        self.dh_norm_1 = ZCRMSNorm(d_model)

        self.q_score_proj = QATLinear(d_model, d_model, bias=False)
        self.t_score_proj = QATLinear(d_model, d_model, bias=False)
        self.tool_mlp = nn.Sequential(
            QATLinear(d_model * 3, d_model, bias=True),
            nn.SiLU(),
            QATLinear(d_model, 1, bias=True),
        )
        self.abstain_head = nn.Sequential(
            QATLinear(d_model * 2 + 6, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, 1, bias=True),
        )
        self.guard_head = nn.Sequential(
            QATLinear(d_model * 2, d_model // 2, bias=True),
            nn.SiLU(),
            QATLinear(d_model // 2, 1, bias=True),
        )
        self.mode_head = QATLinear(d_model, 4, bias=True)
        self.log_temp = nn.Parameter(torch.zeros(1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
        # Smooth initial biases for Diff-V2 lambda (~0.18) and Qwen3 gate (~0.73)
        for m in self.modules():
            if isinstance(m, DiffGatedAttnBlock):
                nn.init.constant_(m.lam_proj.bias, -1.5)
                nn.init.constant_(m.gate_proj.bias, 1.0)

    @torch.no_grad()
    def init_from_potion(self, model_name: str = "minishlab/potion-base-8M") -> float:
        from model2vec import StaticModel

        static_m = StaticModel.from_pretrained(model_name)
        mat = torch.from_numpy(np.array(static_m.embedding, dtype=np.float32, copy=True))
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        r = self.emb_dim
        var = float((s[:r].pow(2).sum() / s.pow(2).sum()).item())
        sq = s[:r].sqrt()
        left = u[:, :r] * sq.unsqueeze(0)
        right = sq.unsqueeze(1) * vh[:r, :]
        v = min(mat.shape[0], self.vocab_size)
        self.tok_emb.weight[:v].copy_(left[:v])
        self.tok_emb.weight[0].zero_()
        self.tok_proj.weight.zero_()
        self.tok_proj.weight[: self.d_model, :r].copy_(right[:, : self.d_model].T)
        self.tok_emb.weight.requires_grad_(False)
        return var

    def enable_selective_qat(self, bits: int = 4) -> None:
        for mod in self.modules():
            if isinstance(mod, MonarchHadamardMixer):
                mod.qat_bits = bits
            elif isinstance(mod, QATLinear):
                mod.qat_bits = bits if (mod.in_features >= 128 and mod.out_features >= 64) else 0

    def _apply_engram(self, x: torch.Tensor, ebi: torch.Tensor, etri: torch.Tensor, drop_p: float) -> torch.Tensor:
        if self.training and drop_p > 0.0 and torch.rand((), device=x.device).item() < drop_p:
            return x
        eb = self.engram_table(ebi)
        et = self.engram_table(etri)
        ev = self.engram_proj(torch.cat((eb, et), dim=-1))
        eg = torch.sigmoid(self.engram_gate(torch.cat((x, ev), dim=-1)))
        return x + eg * ev

    def forward(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        c_ids: torch.Tensor,
        c_mask: torch.Tensor,
        tool_mask: torch.Tensor,
        q_ebi: torch.Tensor,
        q_etri: torch.Tensor,
        c_ebi: torch.Tensor,
        c_etri: torch.Tensor,
        engram_drop: float = 0.0,
    ) -> ModelOutput:
        b, lq = q_ids.shape
        _, k, lc = c_ids.shape
        d = self.d_model

        q_emb_raw = self.tok_emb(q_ids)
        c_emb_raw = self.tok_emb(c_ids)

        rq2c, rc2q, rtop1, rtop2, rminq, rcos = LatticeDecideV4._colbert_stats(q_emb_raw, c_emb_raw, q_mask, c_mask)
        eq = (q_ids[:, None, :, None] == c_ids[:, :, None, :]) & q_mask[:, None, :, None] & c_mask[:, :, None, :]
        exact_ov = eq.any(dim=-1).float().sum(dim=-1) / q_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Query stream (optional Query-Side Engram; disabled in v7.3+ for pure OOD generalization)
        qx = self.emb_norm(self.tok_proj(q_emb_raw))
        if self.query_engram:
            qx = self._apply_engram(qx, q_ebi, q_etri, engram_drop)
        for ql in self.q_layers:
            qx = ql(qx, q_mask)
        qx = self.q_final_norm(qx)

        # MICE Candidate Pre-Encoder (100% query-independent, cached offline in Rust!)
        cx = self.emb_norm(self.tok_proj(c_emb_raw)).view(b * k, lc, d)
        cm_flat = c_mask.view(b * k, lc)
        cx = self._apply_engram(cx, c_ebi.view(b * k, lc), c_etri.view(b * k, lc), engram_drop)
        for cpl in self.c_pre_layers:
            cx = cpl(cx, cm_flat)

        # Minimal-Interaction DiffGated Cross-Attention
        q_rep = qx.unsqueeze(1).expand(b, k, lq, d).reshape(b * k, lq, d)
        qm_rep = q_mask.unsqueeze(1).expand(b, k, lq).reshape(b * k, lq)
        for cxl in self.c_xattn_layers:
            cx = cxl(cx, cm_flat, q_rep, qm_rep)
        cx = self.c_final_norm(cx).view(b, k, lc, d)

        cq2c, cc2q, ctop1, _, _, ccos = LatticeDecideV4._colbert_stats(qx, cx, q_mask, c_mask)

        sim_feats = torch.stack(
            [
                rq2c, rc2q, rtop1, rtop2, rminq, rcos, exact_ov,
                LatticeDecideV4._zscore(rq2c, tool_mask),
                LatticeDecideV4._zscore(rcos, tool_mask),
                LatticeDecideV4._zscore(rtop1, tool_mask),
                cq2c, cc2q, ctop1, ccos,
                LatticeDecideV4._zscore(cq2c, tool_mask),
                LatticeDecideV4._zscore(ccos, tool_mask),
            ],
            dim=-1,
        ).to(qx.dtype)

        qw = self.q_pool_w(qx).squeeze(-1).masked_fill(~q_mask, -1e4)
        h_q = torch.einsum("bl,bld->bd", F.softmax(qw, dim=-1), qx)

        cw = self.c_pool_w(cx).squeeze(-1).masked_fill(~c_mask, -1e4)
        h_c = torch.einsum("bkl,bkld->bkd", F.softmax(cw, dim=-1), cx) + self.sim_mlp(sim_feats)

        all_c_mask = (c_mask & tool_mask.unsqueeze(-1)).view(b, k * lc)
        all_c = cx.view(b, k * lc, d).masked_fill(~all_c_mask.unsqueeze(-1), -1e4)
        cand_max = all_c.max(dim=1).values
        cand_max = torch.where(all_c_mask.any(dim=1, keepdim=True), cand_max, torch.zeros_like(cand_max))

        h_abs = self.abs_token.expand(b, 1, d).squeeze(1)
        h_sec = self.sec_token.expand(b, 1, d).squeeze(1) + cand_max

        markers = torch.cat((h_q.unsqueeze(1), h_c, h_abs.unsqueeze(1), h_sec.unsqueeze(1)), dim=1)
        roles = torch.cat(
            (
                torch.zeros((b, 1), device=qx.device, dtype=torch.long),
                torch.ones((b, k), device=qx.device, dtype=torch.long),
                torch.full((b, 1), 2, device=qx.device, dtype=torch.long),
                torch.full((b, 1), 3, device=qx.device, dtype=torch.long),
            ),
            dim=1,
        )
        m_mask = torch.cat(
            (
                torch.ones((b, 1), device=qx.device, dtype=torch.bool),
                tool_mask,
                torch.ones((b, 2), device=qx.device, dtype=torch.bool),
            ),
            dim=1,
        )
        m0 = markers + self.role_emb(roles)
        # DeepSeek mHC-2 parallel residual streams
        s = torch.stack((m0, m0), dim=2)  # [B, M, 2, D]
        for dl in self.dh_layers:
            s = dl(s, m_mask)
        m_s0 = self.dh_norm_0(s[:, :, 0, :])  # Stream 0: tool routing & mode
        m_s1 = self.dh_norm_1(s[:, :, 1, :])  # Stream 1: abstain & security guard

        q_out, t_out = m_s0[:, 0, :], m_s0[:, 1 : 1 + k, :]
        q_s1, abs_out, sec_out = m_s1[:, 0, :], m_s1[:, 1 + k, :], m_s1[:, 2 + k, :]

        q_exp = q_out.unsqueeze(1).expand(-1, k, -1)
        bi_dot = (self.q_score_proj(q_exp) * self.t_score_proj(t_out)).sum(dim=-1) / math.sqrt(d)
        mlp_sc = self.tool_mlp(torch.cat((q_exp, t_out, q_exp * t_out), dim=-1)).squeeze(-1)
        skip_sc = self.sim_skip(sim_feats).squeeze(-1)
        temp = self.log_temp.exp().clamp(0.25, 4.0)
        tool_logits = ((bi_dot + mlp_sc + skip_sc) / temp).masked_fill(~tool_mask, -1e4)

        def safe_max(x: torch.Tensor) -> torch.Tensor:
            return x.masked_fill(~tool_mask, -1e4).max(dim=-1).values.clamp(-1.0, 1.0)

        def safe_mean(x: torch.Tensor) -> torch.Tensor:
            return (x * tool_mask.float()).sum(dim=-1) / tool_mask.float().sum(dim=-1).clamp(min=1.0)

        g_stats = torch.stack(
            [safe_max(rq2c), safe_mean(rq2c), safe_max(rcos), safe_max(rtop1), safe_max(cq2c), safe_max(ccos)],
            dim=-1,
        ).to(qx.dtype)
        abstain_logit = self.abstain_head(torch.cat((q_s1, abs_out, g_stats), dim=-1)).squeeze(-1) / temp
        guard_logit = self.guard_head(torch.cat((q_s1, sec_out), dim=-1)).squeeze(-1)
        mode_logits = self.mode_head(q_out)
        return ModelOutput(tool_logits, abstain_logit, guard_logit, mode_logits, None, None)

    @torch.no_grad()
    def export_tld2_v7(
        self,
        out_path: str | Path,
        vocab_tokens: Optional[list[str]] = None,
        tok_emb_q8: bool = True,
        max_c_tokens: int = 24,
    ) -> dict[str, int]:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors_meta, chunks, offset = [], [], 0
        for name, param in self.named_parameters():
            t = param.detach().cpu().float().contiguous()
            shape = list(t.shape)
            is_large_q4 = (t.ndim >= 2 and t.shape[-1] >= 64 and (t.numel() // t.shape[-1]) >= 64) or (
                t.ndim == 3 and t.shape[-1] >= 16
            )
            if tok_emb_q8 and name == "tok_emb.weight":
                flat = t.view(-1, t.shape[-1])
                scale = (flat.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-4)
                q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
                sb = scale.squeeze(-1).to(torch.float16).numpy().tobytes()
                chunk = sb + q.numpy().tobytes()
                tensors_meta.append(
                    {"name": name, "dtype": "q8_0", "shape": shape, "offset": offset, "nbytes": len(chunk), "scales_nbytes": len(sb)}
                )
            elif is_large_q4:
                flat = t.view(-1, t.shape[-1])
                scale = (flat.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-4)
                q = torch.clamp(torch.round(flat / scale), -7, 7).to(torch.int8) + 8
                if q.shape[1] % 2 == 1:
                    q = F.pad(q, (0, 1), value=8)
                qu = q.to(torch.uint8)
                packed = (qu[:, 0::2] | (qu[:, 1::2] << 4)).numpy().tobytes()
                sb = scale.squeeze(-1).to(torch.float16).numpy().tobytes()
                chunk = sb + packed
                tensors_meta.append(
                    {"name": name, "dtype": "q4_0", "shape": shape, "offset": offset, "nbytes": len(chunk), "scales_nbytes": len(sb)}
                )
            else:
                chunk = t.to(torch.float16).numpy().tobytes()
                tensors_meta.append({"name": name, "dtype": "f16", "shape": shape, "offset": offset, "nbytes": len(chunk)})
            chunks.append(chunk)
            offset += len(chunk)
        cfg_d = {
            "arch": "dual_stream_v7",
            "query_engram": self.query_engram,
            "vocab_size": self.vocab_size,
            "emb_factor_dim": self.emb_dim,
            "d_model": self.d_model,
            "engram_buckets": self.engram_buckets,
            "engram_dim": 64,
            "q_layers": 2,
            "c_layers": 0,
            "c_pre_layers": self.num_c_pre_layers,
            "c_xattn_layers": self.num_c_xattn_layers,
            "dh_layers": 2,
            "conv_kernel_size": 5,
            "num_q_heads": 8,
            "num_kv_heads": 2,
            "monarch_blocks": 16,
            "max_candidates": 16,
            "max_q_tokens": 36,
            "max_c_tokens": max_c_tokens,
            "tool_marker_id": 29528,
        }
        header_obj: dict[str, object] = {"config": cfg_d, "tensors": tensors_meta}
        if vocab_tokens is not None:
            vb = "\n".join(vocab_tokens).encode("utf-8")
            header_obj["vocab_offset"] = offset
            header_obj["vocab_nbytes"] = len(vb)
            chunks.append(vb)
            offset += len(vb)
        hdr = json.dumps(header_obj).encode("utf-8")
        with out_path.open("wb") as f:
            f.write(b"TLD2")
            f.write(struct.pack("<I", len(hdr)))
            f.write(hdr)
            for ch in chunks:
                f.write(ch)
        return {"total_bytes": 8 + len(hdr) + offset, "tensor_count": len(tensors_meta)}
