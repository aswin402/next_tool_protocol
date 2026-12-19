"""Lattice-Decide-10M PyTorch Architecture.

Synthesizes 5 cutting-edge 2025-2026 ultra-tiny mechanisms into one ~9.6M model:
  1. Potion-8M SVD Factorized Embeddings (instant pre-distilled semantics, 1.91M)
  2. DeepSeek Engram Conditional Memory (zero-FLOP hashed N-gram lookup, 4.23M)
  3. Liquid LFM2/2.5 Bidirectional Double-Gated Short Convolutions (LIV Conv)
  4. Cactus Needle 2/3 Monarch-Hadamard Channel Mixing + ZCRMSNorm (no dense MLP!)
  5. Laya/GLiClass 2-Layer Cross-Marker Decision Head ([T1..T16], [ABS], [SEC], mode)
     with Cactus Intelligence Laddering (layer-4 fast early exit) + INT4/INT8 QAT.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LatticeDecideConfig


# =============================================================================
# 1. Quantization-Aware Training (Fake-QAT Symmetric Per-Channel INT4 / INT8)
# =============================================================================

def fake_quantize_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits <= 0:
        return w
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8
    scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    # Straight-Through Estimator (STE)
    return w + (w_q - w).detach()


class QATLinear(nn.Linear):
    """Linear layer with optional per-output-channel symmetric INT4/INT8 QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, qat_bits: int = 0):
        super().__init__(in_features, out_features, bias=bias)
        self.qat_bits = qat_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quantize_weight(self.weight, self.qat_bits) if self.qat_bits > 0 else self.weight
        return F.linear(x, w, self.bias)


# =============================================================================
# 2. Zero-Centered RMSNorm (Cactus Needle 3 — prevents 2/4-bit scale drift)
# =============================================================================

class ZCRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # zero-centered: (1 + weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * (1.0 + self.weight)


# =============================================================================
# 3. Fast Walsh-Hadamard Transform + Monarch-Hadamard Channel Mixer (Cactus Needle)
# =============================================================================

def _fwht_impl(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, f"FWHT requires power-of-2 dim, got {d}"
    y = x
    h = 1
    while h < d:
        y = y.view(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return y * (d ** -0.5)


class _FWHTFunction(torch.autograd.Function):
    """Memory-free autograd wrapper: FWHT is symmetric orthogonal (H^T = H).

    Avoids saving all log2(d)=8 butterfly intermediate tensors for backprop,
    cutting training activation RAM by ~16x across Monarch-Hadamard layers.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _fwht_impl(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _fwht_impl(grad_output)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Fast Walsh-Hadamard Transform along last dim (power of 2)."""
    return _FWHTFunction.apply(x)


class MonarchHadamardMixer(nn.Module):
    """MLP-free O(d sqrt(d)) channel mixer inspired by Cactus Needle 2/3.

    Replaces heavy O(d^2) dense SwiGLU FFNs (~786K/layer at d=256) with:
      1. Fixed orthonormal FWHT mixing across all channels (0 params!)
      2. Block-diagonal Kronecker (Monarch) linear factor M1 (16 x 16 x 16 = 4K params)
      3. Input-conditioned SiLU gate + learned per-channel diagonal
      4. Second FWHT + Monarch factor M2 (4K params)
    Total: ~18K–33K params/layer (~24x smaller than dense FFN!).
    """

    def __init__(self, d_model: int, num_blocks: int = 16, dropout: float = 0.05, qat_bits: int = 0):
        super().__init__()
        assert d_model % num_blocks == 0
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.block_dim = d_model // num_blocks
        self.qat_bits = qat_bits

        # Two Kronecker block-diagonal factors (value + gate in first stage, out in second)
        scale = 1.0 / math.sqrt(self.block_dim)
        self.m1_val = nn.Parameter(torch.randn(num_blocks, self.block_dim, self.block_dim) * scale)
        self.m1_gate = nn.Parameter(torch.randn(num_blocks, self.block_dim, self.block_dim) * scale)
        self.m2 = nn.Parameter(torch.randn(num_blocks, self.block_dim, self.block_dim) * scale)
        self.diag = nn.Parameter(torch.ones(d_model))
        self.drop = nn.Dropout(dropout)

    def _block_linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [..., d] -> [..., B, K]
        wq = fake_quantize_weight(w, self.qat_bits) if self.qat_bits > 0 else w
        xb = x.view(*x.shape[:-1], self.num_blocks, self.block_dim)
        out = torch.einsum("...bk,bkj->...bj", xb, wq)
        return out.reshape(*x.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = fwht(x)
        v = self._block_linear(h, self.m1_val)
        g = F.silu(self._block_linear(h, self.m1_gate))
        h = (v * g) * self.diag
        # Transpose blocks (Monarch permutation) + FWHT + M2
        h = h.view(*x.shape[:-1], self.num_blocks, self.block_dim).transpose(-1, -2).reshape(*x.shape)
        h = fwht(h)
        h = self._block_linear(h, self.m2)
        return self.drop(h)


# =============================================================================
# 4. DeepSeek Engram Conditional Memory Module (0-FLOP N-Gram Lookup + Gated Fusion)
# =============================================================================

class EngramMemory(nn.Module):
    """Differentiable O(1) hashed bigram + trigram lookup table with context gate."""

    def __init__(self, cfg: LatticeDecideConfig):
        super().__init__()
        self.table = nn.Embedding(cfg.engram_buckets, cfg.engram_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        # Shared K/V projection from concatenated (bigram, trigram) -> d_model
        in_dim = cfg.engram_dim * 2
        self.k_proj = QATLinear(in_dim, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.v_proj = QATLinear(in_dim, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.q_norm = ZCRMSNorm(cfg.d_model)
        self.k_norm = ZCRMSNorm(cfg.d_model)
        # Local depthwise conv smoothing over retrieved memory (DeepSeek Engram)
        self.dw_conv = nn.Conv1d(
            cfg.d_model, cfg.d_model, kernel_size=3, padding=1, groups=cfg.d_model, bias=False
        )
        self.scale = 1.0 / math.sqrt(cfg.d_model)

    def forward(
        self,
        hidden: torch.Tensor,
        engram_bi: torch.Tensor,
        engram_tri: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        e_bi = self.table(engram_bi)
        e_tri = self.table(engram_tri)
        e = torch.cat((e_bi, e_tri), dim=-1)  # [B, L, 2*engram_dim]

        k = self.k_proj(e)
        v = self.v_proj(e)
        # Context-aware scalar gate per token position
        qn = self.q_norm(hidden)
        kn = self.k_norm(k)
        gate = torch.sigmoid((qn * kn).sum(dim=-1, keepdim=True) * self.scale)

        v_gated = v * gate * attention_mask.unsqueeze(-1).to(v.dtype)
        v_conv = self.dw_conv(v_gated.transpose(1, 2)).transpose(1, 2)
        return hidden + F.silu(v_conv)


# =============================================================================
# 5. Liquid AI LFM2/2.5 Bidirectional Double-Gated Short Convolution (LIV Conv)
# =============================================================================

class BiLivConvBlock(nn.Module):
    """Bidirectional double-gated short convolution (`C * dwconv(B * x)`)."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.05, qat_bits: int = 0):
        super().__init__()
        self.in_proj = QATLinear(d_model, 3 * d_model, bias=False, qat_bits=qat_bits)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.out_proj = QATLinear(d_model, d_model, bias=False, qat_bits=qat_bits)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        b_gate, c_gate, v = self.in_proj(x).chunk(3, dim=-1)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        h = (F.silu(b_gate) * v) * mask
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = (F.silu(c_gate) * h) * mask
        return self.drop(self.out_proj(h))


# =============================================================================
# 6. Bidirectional Grouped-Query Attention with RoPE + QK-Norm (LFM2 / ModernBERT)
# =============================================================================

def build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x1 * sin_b + x2 * cos_b
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class BiGqaAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000.0,
        dropout: float = 0.05,
        qat_bits: int = 0,
    ):
        super().__init__()
        assert d_model % num_q_heads == 0 and num_q_heads % num_kv_heads == 0
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.groups = num_q_heads // num_kv_heads
        self.rope_theta = rope_theta

        self.q_proj = QATLinear(d_model, num_q_heads * self.head_dim, bias=False, qat_bits=qat_bits)
        self.k_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False, qat_bits=qat_bits)
        self.v_proj = QATLinear(d_model, num_kv_heads * self.head_dim, bias=False, qat_bits=qat_bits)
        self.o_proj = QATLinear(d_model, d_model, bias=False, qat_bits=qat_bits)
        self.q_norm = ZCRMSNorm(self.head_dim)
        self.k_norm = ZCRMSNorm(self.head_dim)
        self.drop_p = dropout

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = build_rope_cache(L, self.head_dim, self.rope_theta, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        # attention_mask: [B, L] bool -> [B, 1, 1, L] additive mask
        attn_bias = torch.zeros((B, 1, 1, L), device=x.device, dtype=q.dtype)
        attn_bias.masked_fill_(~attention_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.drop_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)


# =============================================================================
# 7. Hybrid Backbone Layer + Laya/GLiClass 2-Layer Cross-Marker Decision Head
# =============================================================================

class HybridBackboneLayer(nn.Module):
    def __init__(self, cfg: LatticeDecideConfig, use_attention: bool):
        super().__init__()
        self.use_attention = use_attention
        self.norm1 = ZCRMSNorm(cfg.d_model)
        if use_attention:
            self.token_mixer = BiGqaAttention(
                cfg.d_model,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                rope_theta=cfg.rope_theta,
                dropout=cfg.dropout,
                qat_bits=cfg.qat_bits,
            )
        else:
            self.token_mixer = BiLivConvBlock(
                cfg.d_model,
                kernel_size=cfg.conv_kernel_size,
                dropout=cfg.dropout,
                qat_bits=cfg.qat_bits,
            )
        self.norm2 = ZCRMSNorm(cfg.d_model)
        self.channel_mixer = MonarchHadamardMixer(
            cfg.d_model,
            num_blocks=cfg.monarch_blocks,
            dropout=cfg.dropout,
            qat_bits=cfg.qat_bits,
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mixer(self.norm1(x), attention_mask)
        x = x + self.channel_mixer(self.norm2(x))
        return x


class DecisionTransformerLayer(nn.Module):
    """Laya-style compact full-attention + SwiGLU layer strictly over K+3 pooled markers.

    Because sequence length here is only K+3 <= 19 tokens (not 512!), this 2-layer
    cross-candidate comparator costs virtually zero FLOPs while letting all 16 tools
    compete directly against each other and against [ABS] / [SEC]!
    """

    def __init__(self, cfg: LatticeDecideConfig):
        super().__init__()
        self.norm1 = ZCRMSNorm(cfg.d_model)
        self.attn = BiGqaAttention(
            cfg.d_model,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            rope_theta=cfg.rope_theta,
            dropout=cfg.dropout,
            qat_bits=cfg.qat_bits,
        )
        self.norm2 = ZCRMSNorm(cfg.d_model)
        self.w_gate = QATLinear(cfg.d_model, cfg.decision_ffn_dim, bias=False, qat_bits=cfg.qat_bits)
        self.w_up = QATLinear(cfg.d_model, cfg.decision_ffn_dim, bias=False, qat_bits=cfg.qat_bits)
        self.w_down = QATLinear(cfg.decision_ffn_dim, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        h = self.norm2(x)
        x = x + self.drop(self.w_down(F.silu(self.w_gate(h)) * self.w_up(h)))
        return x


@dataclass
class ModelOutput:
    tool_logits: torch.Tensor       # [B, K] calibrated noul logit per candidate tool
    abstain_logit: torch.Tensor     # [B]    calibrated noul logit: P(no tool needed / missing)
    guard_logit: torch.Tensor       # [B]    calibrated noul logit: P(prompt injection / poisoning)
    mode_logits: torch.Tensor       # [B, 4] choice logits: direct/single/multi/codemode
    ladder_tool_logits: Optional[torch.Tensor] = None
    ladder_abstain_logit: Optional[torch.Tensor] = None


class DecisionHead(nn.Module):
    """Laya + GLiClass multi-primitive decision head over pooled marker tokens."""

    def __init__(self, cfg: LatticeDecideConfig):
        super().__init__()
        self.cfg = cfg
        # Learned marker-role embeddings: 0=CLS, 1=TOOL, 2=ABS, 3=SEC
        self.role_emb = nn.Embedding(4, cfg.d_model)
        self.layers = nn.ModuleList([DecisionTransformerLayer(cfg) for _ in range(cfg.decision_layers)])
        self.final_norm = ZCRMSNorm(cfg.d_model)

        # Bilinear + residual MLP scorer comparing query [CLS] and each candidate [T_i]
        self.q_score_proj = QATLinear(cfg.d_model, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.t_score_proj = QATLinear(cfg.d_model, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.tool_mlp = nn.Sequential(
            QATLinear(cfg.d_model * 3, cfg.d_model, bias=True, qat_bits=cfg.qat_bits),
            nn.SiLU(),
            QATLinear(cfg.d_model, 1, bias=True, qat_bits=cfg.qat_bits),
        )
        # Calibrated scalar heads (Laya noul & choice primitives)
        self.abstain_head = nn.Sequential(
            QATLinear(cfg.d_model * 2, cfg.d_model // 2, bias=True, qat_bits=cfg.qat_bits),
            nn.SiLU(),
            QATLinear(cfg.d_model // 2, 1, bias=True, qat_bits=cfg.qat_bits),
        )
        self.guard_head = nn.Sequential(
            QATLinear(cfg.d_model * 2, cfg.d_model // 2, bias=True, qat_bits=cfg.qat_bits),
            nn.SiLU(),
            QATLinear(cfg.d_model // 2, 1, bias=True, qat_bits=cfg.qat_bits),
        )
        self.mode_head = QATLinear(cfg.d_model, cfg.num_modes, bias=True, qat_bits=cfg.qat_bits)
        # Learnable temperature scaling (for post-hoc / RLCD calibration)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward_markers(
        self,
        h_cls: torch.Tensor,
        h_tools: torch.Tensor,
        h_abs: torch.Tensor,
        h_sec: torch.Tensor,
        tool_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, D = h_tools.shape
        device = h_tools.device

        # Build compact [B, K+3, D] marker sequence: [CLS, T1..TK, ABS, SEC]
        markers = torch.cat(
            (h_cls.unsqueeze(1), h_tools, h_abs.unsqueeze(1), h_sec.unsqueeze(1)), dim=1
        )
        roles = torch.cat(
            (
                torch.zeros((B, 1), device=device, dtype=torch.long),
                torch.ones((B, K), device=device, dtype=torch.long),
                torch.full((B, 1), 2, device=device, dtype=torch.long),
                torch.full((B, 1), 3, device=device, dtype=torch.long),
            ),
            dim=1,
        )
        m_mask = torch.cat(
            (
                torch.ones((B, 1), device=device, dtype=torch.bool),
                tool_mask,
                torch.ones((B, 2), device=device, dtype=torch.bool),
            ),
            dim=1,
        )

        m = markers + self.role_emb(roles)
        for layer in self.layers:
            m = layer(m, m_mask)
        m = self.final_norm(m)

        q_out = m[:, 0, :]               # [B, D]
        t_out = m[:, 1 : 1 + K, :]       # [B, K, D]
        abs_out = m[:, 1 + K, :]         # [B, D]
        sec_out = m[:, 2 + K, :]         # [B, D]

        # Joint bilinear dot + interaction MLP for sharp sibling discrimination
        q_exp = q_out.unsqueeze(1).expand(-1, K, -1)
        bi_dot = (self.q_score_proj(q_exp) * self.t_score_proj(t_out)).sum(dim=-1) / math.sqrt(D)
        mlp_in = torch.cat((q_exp, t_out, q_exp * t_out), dim=-1)
        mlp_score = self.tool_mlp(mlp_in).squeeze(-1)
        temp = self.log_temp.exp().clamp(0.25, 4.0)
        tool_logits = (bi_dot + mlp_score) / temp
        tool_logits = tool_logits.masked_fill(~tool_mask, -1e4)

        abstain_logit = self.abstain_head(torch.cat((q_out, abs_out), dim=-1)).squeeze(-1) / temp
        guard_logit = self.guard_head(torch.cat((q_out, sec_out), dim=-1)).squeeze(-1)
        mode_logits = self.mode_head(q_out)
        return tool_logits, abstain_logit, guard_logit, mode_logits

    def forward(
        self,
        hidden: torch.Tensor,
        tool_pos: torch.Tensor,
        tool_mask: torch.Tensor,
        abstain_pos: torch.Tensor,
        guard_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = hidden.shape[0]
        batch_idx = torch.arange(B, device=hidden.device)
        return self.forward_markers(
            hidden[:, 0, :],
            hidden[batch_idx.unsqueeze(1), tool_pos],
            hidden[batch_idx, abstain_pos],
            hidden[batch_idx, guard_pos],
            tool_mask,
        )


class LatticeDecide10M(nn.Module):
    """Complete ~9.6M Lattice-Decide-10M model."""

    def __init__(self, cfg: LatticeDecideConfig):
        super().__init__()
        self.cfg = cfg

        # 1. Factorized token embeddings (initialized from Potion-8M SVD!)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_factor_dim, padding_idx=cfg.pad_token_id)
        self.tok_proj = QATLinear(cfg.emb_factor_dim, cfg.d_model, bias=False, qat_bits=cfg.qat_bits)
        self.seg_emb = nn.Embedding(3, cfg.d_model)
        self.emb_norm = ZCRMSNorm(cfg.d_model)

        # 2. Shared DeepSeek Engram conditional memory (0 FLOPs)
        self.engram = EngramMemory(cfg)
        self.engram_layer_set = set(cfg.engram_layers)

        # 3. 8-layer Hybrid LFM (Bi-LIV-Conv) + Cactus (Bi-GQA + Monarch-Hadamard) backbone
        self.layers = nn.ModuleList(
            [HybridBackboneLayer(cfg, use_attention=(i % 2 == 1)) for i in range(cfg.num_layers)]
        )
        self.backbone_norm = ZCRMSNorm(cfg.d_model)

        # 4. Laya/GLiClass Cross-Marker Decision Head
        self.decision_head = DecisionHead(cfg)

        # Lightweight linear early-exit head for Cactus Intelligence Laddering (layer 4)
        self.ladder_tool = QATLinear(cfg.d_model * 2, 1, bias=True, qat_bits=cfg.qat_bits)
        self.ladder_abstain = QATLinear(cfg.d_model * 2, 1, bias=True, qat_bits=cfg.qat_bits)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    @torch.no_grad()
    def init_embeddings_from_potion(self, model_name: str = "minishlab/potion-base-8M") -> float:
        """SVD-factorizes Potion-8M (29528 x 256) into (29528 x 64) + (64 x 256).

        Gives Step-0 zero-overlap semantic alignment distilled from a teacher encoder!
        Returns explained variance ratio of the rank-64 factorization.
        """
        from model2vec import StaticModel

        static_m = StaticModel.from_pretrained(model_name)
        mat = torch.from_numpy(np.array(static_m.embedding, dtype=np.float32, copy=True))  # [V, 256]
        V, D_src = mat.shape
        r = self.cfg.emb_factor_dim
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        explained = float((S[:r].pow(2).sum() / S.pow(2).sum()).item())

        # Absorb sqrt(S) evenly into factor embedding & projection for balanced QAT range
        sqrt_s = S[:r].sqrt()
        left = U[:, :r] * sqrt_s.unsqueeze(0)          # [V, r]
        right = sqrt_s.unsqueeze(1) * Vh[:r, :]        # [r, D_src]

        v_copy = min(V, self.cfg.vocab_size)
        self.tok_emb.weight[:v_copy].copy_(left[:v_copy])
        self.tok_emb.weight[self.cfg.pad_token_id].zero_()

        d_copy = min(D_src, self.cfg.d_model)
        self.tok_proj.weight.zero_()
        self.tok_proj.weight[:d_copy, :r].copy_(right[:, :d_copy].T)
        return explained

    def enable_qat(self, bits: int) -> None:
        self.cfg.qat_bits = bits
        for m in self.modules():
            if isinstance(m, (QATLinear, MonarchHadamardMixer)):
                m.qat_bits = bits

    def param_breakdown(self) -> dict[str, int]:
        emb = sum(
            p.numel()
            for n, p in self.named_parameters()
            if n.startswith(("tok_emb", "tok_proj", "seg_emb", "emb_norm"))
        )
        engram = sum(p.numel() for p in self.engram.parameters())
        backbone = sum(p.numel() for p in self.layers.parameters()) + sum(
            p.numel() for p in self.backbone_norm.parameters()
        )
        head = (
            sum(p.numel() for p in self.decision_head.parameters())
            + sum(p.numel() for p in self.ladder_tool.parameters())
            + sum(p.numel() for p in self.ladder_abstain.parameters())
        )
        total = sum(p.numel() for p in self.parameters())
        return {
            "embeddings": emb,
            "engram_zero_flop": engram,
            "hybrid_backbone": backbone,
            "decision_head": head,
            "active_compute": total - self.engram.table.weight.numel(),
            "total": total,
        }

    @staticmethod
    def _derive_span_ids(
        seq_len: int,
        tool_pos: torch.Tensor,
        tool_mask: torch.Tensor,
        abstain_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Derives exact span_ids [B, L] (0=query, 1..K=cand_i, K+1=special) from marker positions."""
        B, K = tool_pos.shape
        device = tool_pos.device
        spans = torch.full((B, seq_len), K + 1, device=device, dtype=torch.long)
        for b in range(B):
            k_valid = int(tool_mask[b].sum().item())
            abs_p = int(abstain_pos[b].item())
            first_t = int(tool_pos[b, 0].item()) if k_valid > 0 else abs_p
            if first_t > 1:
                spans[b, 1:first_t] = 0
            for ci in range(k_valid):
                st = int(tool_pos[b, ci].item())
                ed = int(tool_pos[b, ci + 1].item()) if ci + 1 < k_valid else abs_p
                if ed > st:
                    spans[b, st:ed] = ci + 1
        return spans

    @staticmethod
    def _pool_spans(
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        tool_pos: torch.Tensor,
        abstain_pos: torch.Tensor,
        guard_pos: torch.Tensor,
        span_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Span mean-pooling for query & candidate descriptions + max-pooling for [SEC] guard."""
        B, _L, D = h.shape
        K = tool_pos.shape[1]
        batch_idx = torch.arange(B, device=h.device)

        qm = ((span_ids == 0) & attention_mask).unsqueeze(-1).to(h.dtype)
        q_mean = (h * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1.0)
        h_cls = 0.5 * h[:, 0, :] + 0.5 * q_mean

        t_sum = torch.zeros((B, K + 2, D), device=h.device, dtype=h.dtype)
        t_cnt = torch.zeros((B, K + 2, 1), device=h.device, dtype=h.dtype)
        valid_f = attention_mask.unsqueeze(-1).to(h.dtype)
        clamped = span_ids.clamp(0, K + 1)
        t_sum.scatter_add_(1, clamped.unsqueeze(-1).expand(-1, -1, D), h * valid_f)
        t_cnt.scatter_add_(1, clamped.unsqueeze(-1), valid_f)
        t_mean = t_sum[:, 1 : 1 + K, :] / t_cnt[:, 1 : 1 + K, :].clamp(min=1.0)
        h_tools = 0.5 * h[batch_idx.unsqueeze(1), tool_pos] + 0.5 * t_mean

        cand_m = (span_ids >= 1) & (span_ids <= K) & attention_mask
        h_cand = h.masked_fill(~cand_m.unsqueeze(-1), -1e4)
        cand_max = h_cand.max(dim=1).values
        cand_max = torch.where(cand_m.any(dim=1, keepdim=True), cand_max, torch.zeros_like(cand_max))
        h_sec = 0.5 * h[batch_idx, guard_pos] + 0.5 * cand_max
        h_abs = h[batch_idx, abstain_pos]
        return h_cls, h_tools, h_abs, h_sec

    def forward(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        engram_bi: torch.Tensor,
        engram_tri: torch.Tensor,
        tool_pos: torch.Tensor,
        tool_mask: torch.Tensor,
        abstain_pos: torch.Tensor,
        guard_pos: torch.Tensor,
        span_ids: Optional[torch.Tensor] = None,
        early_exit: bool = False,
        return_ladder: bool = False,
        engram_drop: float = 0.0,
    ) -> ModelOutput:
        x = self.tok_proj(self.tok_emb(input_ids)) + self.seg_emb(segment_ids)
        x = self.emb_norm(x)

        if span_ids is None:
            span_ids = self._derive_span_ids(input_ids.shape[1], tool_pos, tool_mask, abstain_pos)

        ladder_tool_logits = None
        ladder_abstain_logit = None
        B = input_ids.shape[0]

        for idx, layer in enumerate(self.layers):
            if idx in self.engram_layer_set:
                skip_engram = self.training and engram_drop > 0.0 and torch.rand((), device=x.device).item() < engram_drop
                if not skip_engram:
                    x = self.engram(x, engram_bi, engram_tri, attention_mask)
            x = layer(x, attention_mask)

            if idx + 1 == self.cfg.ladder_exit_layer and (early_exit or return_ladder):
                h_l = self.backbone_norm(x)
                q_l, t_l, a_l, _ = self._pool_spans(
                    h_l, attention_mask, tool_pos, abstain_pos, guard_pos, span_ids
                )
                q_exp = q_l.unsqueeze(1).expand_as(t_l)
                ladder_tool_logits = self.ladder_tool(torch.cat((q_exp, t_l), dim=-1)).squeeze(-1)
                ladder_tool_logits = ladder_tool_logits.masked_fill(~tool_mask, -1e4)
                ladder_abstain_logit = self.ladder_abstain(torch.cat((q_l, a_l), dim=-1)).squeeze(-1)
                if early_exit:
                    dummy_guard = torch.zeros((B,), device=input_ids.device, dtype=x.dtype)
                    dummy_mode = torch.zeros((B, self.cfg.num_modes), device=input_ids.device, dtype=x.dtype)
                    return ModelOutput(
                        tool_logits=ladder_tool_logits,
                        abstain_logit=ladder_abstain_logit,
                        guard_logit=dummy_guard,
                        mode_logits=dummy_mode,
                        ladder_tool_logits=ladder_tool_logits,
                        ladder_abstain_logit=ladder_abstain_logit,
                    )

        h = self.backbone_norm(x)
        h_cls, h_tools, h_abs, h_sec = self._pool_spans(
            h, attention_mask, tool_pos, abstain_pos, guard_pos, span_ids
        )
        tool_logits, abstain_logit, guard_logit, mode_logits = self.decision_head.forward_markers(
            h_cls, h_tools, h_abs, h_sec, tool_mask
        )
        return ModelOutput(
            tool_logits=tool_logits,
            abstain_logit=abstain_logit,
            guard_logit=guard_logit,
            mode_logits=mode_logits,
            ladder_tool_logits=ladder_tool_logits,
            ladder_abstain_logit=ladder_abstain_logit,
        )

    @torch.no_grad()
    def export_tld_int4(
        self,
        out_path: str | Path,
        vocab_tokens: Optional[list[str]] = None,
    ) -> dict[str, int]:
        """Exports all model weights (and optional WordPiece vocab) to compact `.tld` binary.

        Format (little-endian, trivially parsed in pure zero-dep Rust for Plan 3):
          - Magic: b"TLD1" (4 bytes)
          - Header JSON length (u32) + UTF-8 JSON config, tensor index, optional vocab span
          - Tensor payloads:
              * 2D/3D weight matrices -> symmetric per-row INT4 packed (2 weights/byte) + fp16 scales
              * 1D norms/biases/convs -> raw fp16
          - Optional newline-joined UTF-8 WordPiece vocab bytes at end of payload
        """
        import json

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tensors_meta = []
        payload_chunks: list[bytes] = []
        offset = 0

        for name, param in self.named_parameters():
            t = param.detach().cpu().float().contiguous()
            shape = list(t.shape)
            if t.ndim >= 2 and t.shape[-1] >= 16:
                flat = t.view(-1, t.shape[-1])
                scale = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
                q = torch.clamp(torch.round(flat / scale), -7, 7).to(torch.int8) + 8  # [1..15] uint4
                if q.shape[1] % 2 == 1:
                    q = F.pad(q, (0, 1), value=8)
                q_u8 = q.to(torch.uint8)
                packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).numpy().tobytes()
                scales_b = scale.squeeze(-1).to(torch.float16).numpy().tobytes()
                chunk = scales_b + packed
                tensors_meta.append(
                    {
                        "name": name,
                        "dtype": "q4_0",
                        "shape": shape,
                        "offset": offset,
                        "nbytes": len(chunk),
                        "scales_nbytes": len(scales_b),
                    }
                )
            else:
                chunk = t.to(torch.float16).numpy().tobytes()
                tensors_meta.append(
                    {
                        "name": name,
                        "dtype": "f16",
                        "shape": shape,
                        "offset": offset,
                        "nbytes": len(chunk),
                    }
                )
            payload_chunks.append(chunk)
            offset += len(chunk)

        header_obj: dict[str, object] = {"config": self.cfg.to_dict(), "tensors": tensors_meta}
        if vocab_tokens is not None:
            vocab_bytes = "\n".join(vocab_tokens).encode("utf-8")
            header_obj["vocab_offset"] = offset
            header_obj["vocab_nbytes"] = len(vocab_bytes)
            payload_chunks.append(vocab_bytes)
            offset += len(vocab_bytes)

        header = json.dumps(header_obj).encode("utf-8")
        with out_path.open("wb") as f:
            f.write(b"TLD1")
            f.write(struct.pack("<I", len(header)))
            f.write(header)
            for c in payload_chunks:
                f.write(c)

        total_bytes = 8 + len(header) + offset
        return {"total_bytes": total_bytes, "header_bytes": len(header), "tensor_count": len(tensors_meta)}
