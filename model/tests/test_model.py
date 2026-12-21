"""Unit tests for Lattice-Decide-10M architecture, FWHT, Engram, RLCD loss, and INT4 export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from lattice_decide.architecture import LatticeDecide10M, fwht
from lattice_decide.config import LatticeDecideConfig
from lattice_decide.data_gen import generate_synthetic_packs
from lattice_decide.dual_stream import LatticeDecideV4, LatticeDecideV7
from lattice_decide.losses import compute_rlcd_loss
from lattice_decide.tokenizer import LatticePacker, collate_packed


def test_fwht_is_orthonormal_involution() -> None:
    x = torch.randn(4, 16, 256)
    y = fwht(x)
    x_rec = fwht(y)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_param_budget_under_10m() -> None:
    cfg = LatticeDecideConfig()
    model = LatticeDecide10M(cfg)
    bd = model.param_breakdown()
    assert 9_000_000 <= bd["total"] <= 10_200_000, f"Unexpected param count: {bd}"
    assert bd["active_compute"] < 7_600_000, f"Active params too high: {bd}"


def test_forward_early_exit_backward_and_int4_export() -> None:
    cfg = LatticeDecideConfig()
    packer = LatticePacker.from_potion(cfg)
    model = LatticeDecide10M(cfg)
    explained = model.init_embeddings_from_potion()
    bd = model.param_breakdown()
    print(f"Param breakdown: {bd} | Potion SVD rank-{cfg.emb_factor_dim} var={explained*100:.1f}%")
    assert explained > 0.65

    packs = generate_synthetic_packs(4, seed=7)
    packed = [packer.pack(p.query, p.candidates, p.world_preds) for p in packs]
    batch = collate_packed(packed, cfg)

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
        span_ids=batch["span_ids"],
        return_ladder=True,
    )
    assert out.tool_logits.shape == (4, cfg.max_candidates)
    assert out.abstain_logit.shape == (4,)
    assert out.guard_logit.shape == (4,)
    assert out.mode_logits.shape == (4, cfg.num_modes)
    assert out.ladder_tool_logits is not None

    # Early-exit (4-layer Cactus Intelligence Laddering)
    fast_out = model(
        batch["input_ids"],
        batch["segment_ids"],
        batch["attention_mask"],
        batch["engram_bi"],
        batch["engram_tri"],
        batch["tool_pos"],
        batch["tool_mask"],
        batch["abstain_pos"],
        batch["guard_pos"],
        early_exit=True,
    )
    assert fast_out.tool_logits.shape == (4, cfg.max_candidates)

    # RLCD loss + QAT backward pass
    model.enable_qat(4)
    t_y = torch.zeros((4, cfg.max_candidates))
    for i, p in enumerate(packs):
        t_y[i, : len(p.tool_targets)] = torch.tensor(p.tool_targets)
    a_y = torch.tensor([p.abstain_target for p in packs])
    g_y = torch.tensor([p.guard_target for p in packs])
    m_y = torch.tensor([p.mode_target for p in packs], dtype=torch.long)

    loss, stats = compute_rlcd_loss(out, t_y, batch["tool_mask"], a_y, g_y, m_y)
    loss.backward()
    assert stats["total"] > 0.0

    # Compact `.tld` INT4 export (must be <= 5.5 MB!)
    with tempfile.TemporaryDirectory() as tmp:
        tld_path = Path(tmp) / "test.tld"
        info = model.export_tld_int4(tld_path)
        size_mb = info["total_bytes"] / (1024 * 1024)
        assert size_mb <= 5.5, f"INT4 `.tld` too large: {size_mb:.2f} MB"
        raw = tld_path.read_bytes()
        assert raw[:4] == b"TLD1"


def test_v4_dual_stream_permutation_equivariance_and_tld2() -> None:
    model = LatticeDecideV4()
    total_params = sum(p.numel() for p in model.parameters())
    assert 8_000_000 <= total_params <= 9_000_000, f"Unexpected v4 params: {total_params}"

    model.eval()
    b, lq, k, lc = 2, 12, 4, 10
    q_ids = torch.randint(1, 2000, (b, lq))
    q_mask = torch.ones((b, lq), dtype=torch.bool)
    c_ids = torch.randint(1, 2000, (b, k, lc))
    c_mask = torch.ones((b, k, lc), dtype=torch.bool)
    tool_mask = torch.ones((b, k), dtype=torch.bool)
    c_ebi = torch.randint(0, 1000, (b, k, lc))
    c_etri = torch.randint(0, 1000, (b, k, lc))

    with torch.no_grad():
        out1 = model(q_ids, q_mask, c_ids, c_mask, tool_mask, c_ebi, c_etri)
        perm = torch.tensor([2, 0, 3, 1])
        out2 = model(
            q_ids,
            q_mask,
            c_ids[:, perm],
            c_mask[:, perm],
            tool_mask[:, perm],
            c_ebi[:, perm],
            c_etri[:, perm],
        )

    assert torch.allclose(out1.tool_logits[:, perm], out2.tool_logits, atol=1e-4)
    assert torch.allclose(out1.abstain_logit, out2.abstain_logit, atol=1e-4)
    assert torch.allclose(out1.guard_logit, out2.guard_logit, atol=1e-4)

    model.enable_selective_qat(4)
    with tempfile.TemporaryDirectory() as tmp:
        tld2_path = Path(tmp) / "test_v4.tld"
        info = model.export_tld2_int4(tld2_path, tok_emb_q8=True)
        size_mb = info["total_bytes"] / (1024 * 1024)
        assert size_mb <= 6.8, f"INT8/INT4 `TLD2` too large: {size_mb:.2f} MB"
        assert tld2_path.read_bytes()[:4] == b"TLD2"


def test_v7_mice_diffgated_mhc2_equivariance_and_tld2() -> None:
    for q_eng in (False, True):
        model = LatticeDecideV7(query_engram=q_eng)
        total_params = sum(p.numel() for p in model.parameters())
        if not q_eng:
            print(f"v7 total_params = {total_params:,}")
        assert 8_000_000 <= total_params <= 9_200_000, f"Unexpected v7 params: {total_params}"

        model.eval()
        b, lq, k, lc = 2, 12, 4, 10
        q_ids = torch.randint(1, 2000, (b, lq))
        q_mask = torch.ones((b, lq), dtype=torch.bool)
        c_ids = torch.randint(1, 2000, (b, k, lc))
        c_mask = torch.ones((b, k, lc), dtype=torch.bool)
        tool_mask = torch.ones((b, k), dtype=torch.bool)
        q_ebi = torch.randint(0, 1000, (b, lq))
        q_etri = torch.randint(0, 1000, (b, lq))
        c_ebi = torch.randint(0, 1000, (b, k, lc))
        c_etri = torch.randint(0, 1000, (b, k, lc))

        with torch.no_grad():
            out1 = model(q_ids, q_mask, c_ids, c_mask, tool_mask, q_ebi, q_etri, c_ebi, c_etri)
            perm = torch.tensor([2, 0, 3, 1])
            out2 = model(
                q_ids,
                q_mask,
                c_ids[:, perm],
                c_mask[:, perm],
                tool_mask[:, perm],
                q_ebi,
                q_etri,
                c_ebi[:, perm],
                c_etri[:, perm],
            )

        assert torch.allclose(out1.tool_logits[:, perm], out2.tool_logits, atol=1e-4)
        assert torch.allclose(out1.abstain_logit, out2.abstain_logit, atol=1e-4)
        assert torch.allclose(out1.guard_logit, out2.guard_logit, atol=1e-4)

        model.enable_selective_qat(4)
        with tempfile.TemporaryDirectory() as tmp:
            tld_path = Path(tmp) / f"test_v7_qeng_{int(q_eng)}.tld"
            info = model.export_tld2_v7(tld_path, tok_emb_q8=True, max_c_tokens=24)
            size_mb = info["total_bytes"] / (1024 * 1024)
            assert size_mb <= 6.8, f"v7 `TLD2` too large: {size_mb:.2f} MB"
            assert tld_path.read_bytes()[:4] == b"TLD2"


if __name__ == "__main__":
    test_fwht_is_orthonormal_involution()
    test_param_budget_under_10m()
    test_forward_early_exit_backward_and_int4_export()
    test_v4_dual_stream_permutation_equivariance_and_tld2()
    test_v7_mice_diffgated_mhc2_equivariance_and_tld2()
    print("ALL LATTICE-DECIDE-10M UNIT TESTS PASSED!")
