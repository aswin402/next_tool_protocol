"""Exact hyperparameter & parameter-budget specification for Lattice-Decide-10M."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class LatticeDecideConfig:
    """~9.4M parameter hybrid non-autoregressive System-1 tool decision model.

    Parameter breakdown (v3 default):
      - Factorized Potion-SVD token embeddings (29532 x 128 + 128->256): ~3.81M (~76% Potion var, frozen)
      - DeepSeek Engram N-gram table (32768 x 64 + K/V/Conv gate):       ~2.13M (0 FLOPs!)
      - 8-layer Hybrid Backbone (4 Bi-LIV-Conv + 4 Bi-GQA + Monarch):    ~1.81M (active)
      - 2-layer Laya/GLiClass Cross-Marker Decision Head + 4 heads:      ~1.58M (active)
      -------------------------------------------------------------------------
      Total: ~9.38M params (~4.90 MB at INT4 with embedded WordPiece vocab!)
    """

    # Vocabulary & factorized embeddings (Potion-8M WordPiece 29,528 + 4 markers)
    vocab_size: int = 29532
    emb_factor_dim: int = 128
    d_model: int = 256  # Power of 2 (2^8) for exact Fast Walsh-Hadamard Transform!

    # DeepSeek-style canonicalized N-gram Engram conditional memory (0 FLOPs)
    engram_buckets: int = 32768
    engram_dim: int = 64
    engram_num_heads: int = 2  # Bigram + Trigram hash heads
    engram_layers: tuple[int, ...] = (0, 4)  # Inject Engram at early + mid depth

    # Hybrid LFM2/3 + Cactus Needle 3 Backbone
    num_layers: int = 8  # Alternating: Bi-LIV-Conv (even), Bi-GQA-Attn (odd)
    conv_kernel_size: int = 5
    num_q_heads: int = 8
    num_kv_heads: int = 2  # GQA 4:1 ratio (head_dim = 32)
    monarch_blocks: int = 16  # 16 x 16 = 256 exact Kronecker factorization
    rope_theta: float = 10000.0
    ladder_exit_layer: int = 4  # Cactus Intelligence Laddering fast early-exit (4 layers)

    # Laya / GLiClass 2-Layer Cross-Marker Decision Head
    decision_layers: int = 2
    decision_ffn_dim: int = 512
    num_modes: int = 4  # direct_answer, single_tool, multi_hop, code_mode
    max_candidates: int = 16
    max_seq_len: int = 320

    # Regularization & Quantization-Aware Training
    dropout: float = 0.05
    qat_bits: int = 0  # 0 = disabled (fp32/bf16), 4 = INT4 fake-QAT, 8 = INT8 fake-QAT

    # Reserved marker token IDs appended after Potion-8M's 29,528 vocab
    pad_token_id: int = 0
    cls_token_id: int = 101
    sep_token_id: int = 102
    tool_marker_id: int = 29528
    abstain_marker_id: int = 29529
    guard_marker_id: int = 29530
    state_marker_id: int = 29531

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["engram_layers"] = list(self.engram_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LatticeDecideConfig":
        d = dict(data)
        if "engram_layers" in d:
            d["engram_layers"] = tuple(d["engram_layers"])
        return cls(**d)
