"""Single-pass packed tokenizer + DeepSeek canonicalized Engram N-gram hasher.

Packs an entire routing decision into ONE sequence:
  [CLS] <query> [STATE] <world_summary> [TOOL] <cand_1> ... [TOOL] <cand_K> [ABS] [SEC] [SEP]

Also computes deterministic FNV-1a bigram & trigram Engram bucket IDs over
NFKC-canonicalized lowercase tokens so Python training and pure-Rust inference
produce byte-identical Engram lookups!
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .config import LatticeDecideConfig

FNV_OFFSET_64 = 0xCBF29CE484222325
FNV_PRIME_64 = 0x100000001B3
MASK_64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64_pair(a: int, b: int, seed: int = 0) -> int:
    h = FNV_OFFSET_64 ^ (seed & MASK_64)
    for val in (a, b):
        for shift in (0, 8, 16, 24):
            h ^= (val >> shift) & 0xFF
            h = (h * FNV_PRIME_64) & MASK_64
    return h


def fnv1a_64_triple(a: int, b: int, c: int, seed: int = 0) -> int:
    h = FNV_OFFSET_64 ^ (seed & MASK_64)
    for val in (a, b, c):
        for shift in (0, 8, 16, 24):
            h ^= (val >> shift) & 0xFF
            h = (h * FNV_PRIME_64) & MASK_64
    return h


def canonicalize_text(text: str) -> str:
    """NFKC + lowercase canonicalization (matches DeepSeek Engram compression)."""
    return unicodedata.normalize("NFKC", text).lower().strip()


@dataclass
class PackedExample:
    input_ids: list[int]
    segment_ids: list[int]  # 0=query/state, 1=tool candidates, 2=special markers
    span_ids: list[int]  # 0=query/state tokens, 1..K=candidate i tokens, K+1=special/pad
    engram_bigram_ids: list[int]
    engram_trigram_ids: list[int]
    tool_positions: list[int]  # Token indices of [TOOL] markers (len = K)
    abstain_pos: int
    guard_pos: int
    num_candidates: int


class LatticePacker:
    """Packs (query, world_preds, candidates[1..K]) into single-pass tensors."""

    def __init__(self, cfg: LatticeDecideConfig, hf_tokenizer) -> None:
        self.cfg = cfg
        self.tokenizer = hf_tokenizer
        # Build canonical token-ID compression map (DeepSeek Engram Step 1):
        # collapses casing/accent variants in the WordPiece vocab onto one canonical ID.
        vocab = hf_tokenizer.get_vocab()
        self.canon_map = np.arange(cfg.vocab_size, dtype=np.int64)
        canon_to_id: dict[str, int] = {}
        for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
            if tid >= cfg.vocab_size:
                continue
            c = canonicalize_text(tok_str)
            if c not in canon_to_id:
                canon_to_id[c] = tid
            self.canon_map[tid] = canon_to_id[c]

    @classmethod
    def from_potion(cls, cfg: LatticeDecideConfig, model_name: str = "minishlab/potion-base-8M") -> "LatticePacker":
        from model2vec import StaticModel

        static_m = StaticModel.from_pretrained(model_name)
        return cls(cfg, static_m.tokenizer)

    def encode_raw(self, text: str, max_tokens: int) -> list[int]:
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids = [i for i in enc.ids if 0 <= i < self.cfg.tool_marker_id]
        return ids[:max_tokens]

    def _compute_engram_ids(self, input_ids: list[int]) -> tuple[list[int], list[int]]:
        n = len(input_ids)
        buckets = self.cfg.engram_buckets
        canon = [int(self.canon_map[t]) if t < len(self.canon_map) else t for t in input_ids]
        bi = [0] * n
        tri = [0] * n
        for i in range(n):
            c0 = canon[i]
            c1 = canon[i - 1] if i >= 1 else 0
            c2 = canon[i - 2] if i >= 2 else 0
            bi[i] = fnv1a_64_pair(c1, c0, seed=0x517CC1B727220A95) % buckets
            tri[i] = fnv1a_64_triple(c2, c1, c0, seed=0x9E3779B97F4A7C15) % buckets
        return bi, tri

    def pack(
        self,
        query: str,
        candidates: Sequence[str],
        world_preds: Sequence[str] = (),
        max_query_tokens: int = 48,
        max_cand_tokens: int = 16,
    ) -> PackedExample:
        cfg = self.cfg
        cands = list(candidates)[: cfg.max_candidates]
        # Dynamic per-candidate budget so all K candidates fit within max_seq_len
        fixed_overhead = 6 + len(cands)
        q_ids = self.encode_raw(query, max_query_tokens)
        w_ids = self.encode_raw(" ".join(world_preds), 16) if world_preds else []
        avail = max(16, cfg.max_seq_len - fixed_overhead - len(q_ids) - len(w_ids))
        per_cand = max(6, min(max_cand_tokens, avail // max(1, len(cands))))

        special_span = cfg.max_candidates + 1
        input_ids: list[int] = [cfg.cls_token_id]
        segment_ids: list[int] = [0]
        span_ids: list[int] = [special_span]
        input_ids.extend(q_ids)
        segment_ids.extend([0] * len(q_ids))
        span_ids.extend([0] * len(q_ids))

        if w_ids:
            input_ids.append(cfg.state_marker_id)
            segment_ids.append(0)
            span_ids.append(0)
            input_ids.extend(w_ids)
            segment_ids.extend([0] * len(w_ids))
            span_ids.extend([0] * len(w_ids))

        tool_positions: list[int] = []
        for ci, cand_text in enumerate(cands):
            c_ids = self.encode_raw(cand_text, per_cand)
            if len(input_ids) + 1 + len(c_ids) + 3 > cfg.max_seq_len:
                c_ids = c_ids[: max(0, cfg.max_seq_len - len(input_ids) - 4)]
            tool_positions.append(len(input_ids))
            input_ids.append(cfg.tool_marker_id)
            segment_ids.append(1)
            span_ids.append(ci + 1)
            input_ids.extend(c_ids)
            segment_ids.extend([1] * len(c_ids))
            span_ids.extend([ci + 1] * len(c_ids))

        abstain_pos = len(input_ids)
        input_ids.append(cfg.abstain_marker_id)
        segment_ids.append(2)
        span_ids.append(special_span)

        guard_pos = len(input_ids)
        input_ids.append(cfg.guard_marker_id)
        segment_ids.append(2)
        span_ids.append(special_span)

        input_ids.append(cfg.sep_token_id)
        segment_ids.append(2)
        span_ids.append(special_span)

        bi, tri = self._compute_engram_ids(input_ids)
        return PackedExample(
            input_ids=input_ids,
            segment_ids=segment_ids,
            span_ids=span_ids,
            engram_bigram_ids=bi,
            engram_trigram_ids=tri,
            tool_positions=tool_positions,
            abstain_pos=abstain_pos,
            guard_pos=guard_pos,
            num_candidates=len(tool_positions),
        )


def collate_packed(
    examples: Sequence[PackedExample],
    cfg: LatticeDecideConfig,
) -> dict[str, torch.Tensor]:
    bsz = len(examples)
    max_len = max(len(e.input_ids) for e in examples)
    max_k = cfg.max_candidates

    input_ids = torch.full((bsz, max_len), cfg.pad_token_id, dtype=torch.long)
    segment_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    span_ids = torch.full((bsz, max_len), max_k + 1, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    engram_bi = torch.zeros((bsz, max_len), dtype=torch.long)
    engram_tri = torch.zeros((bsz, max_len), dtype=torch.long)

    tool_pos = torch.zeros((bsz, max_k), dtype=torch.long)
    tool_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    abstain_pos = torch.zeros((bsz,), dtype=torch.long)
    guard_pos = torch.zeros((bsz,), dtype=torch.long)

    for b, ex in enumerate(examples):
        L = len(ex.input_ids)
        input_ids[b, :L] = torch.tensor(ex.input_ids, dtype=torch.long)
        segment_ids[b, :L] = torch.tensor(ex.segment_ids, dtype=torch.long)
        span_ids[b, :L] = torch.tensor(ex.span_ids, dtype=torch.long)
        attention_mask[b, :L] = True
        engram_bi[b, :L] = torch.tensor(ex.engram_bigram_ids, dtype=torch.long)
        engram_tri[b, :L] = torch.tensor(ex.engram_trigram_ids, dtype=torch.long)

        k = len(ex.tool_positions)
        if k > 0:
            tool_pos[b, :k] = torch.tensor(ex.tool_positions, dtype=torch.long)
            tool_mask[b, :k] = True
        abstain_pos[b] = ex.abstain_pos
        guard_pos[b] = ex.guard_pos

    return {
        "input_ids": input_ids,
        "segment_ids": segment_ids,
        "span_ids": span_ids,
        "attention_mask": attention_mask,
        "engram_bi": engram_bi,
        "engram_tri": engram_tri,
        "tool_pos": tool_pos,
        "tool_mask": tool_mask,
        "abstain_pos": abstain_pos,
        "guard_pos": guard_pos,
    }
