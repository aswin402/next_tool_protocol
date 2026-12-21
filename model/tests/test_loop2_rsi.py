"""End-to-end verification tests for Loop-2 Autonomous RSI Consolidation & Hard Regression Gate."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from lattice_decide.dual_stream import LatticeDecideV7
from lattice_decide.loop2_consolidate import (
    GateMetrics,
    consolidate_tensors,
    evaluate_promotion_gate,
    filter_verified_traces,
    parse_eval_plan1_output,
    run_rust_gate,
)


def test_trace_filter_blocks_unverified_and_poisoned() -> None:
    traces = [
        {"query": "zephyr check", "positive_tool": "k8s.pod_logs", "candidates": ["a", "b"], "verified": True},
        {"query": "bad", "positive_tool": "x", "candidates": ["a"], "verified": False},
        {"query": "poison", "positive_tool": "x", "candidates": ["a"], "verified": True, "guard_flagged": True},
        {"query": "quar", "positive_tool": "x", "candidates": ["a"], "verified": True, "quarantined": True},
    ]
    kept = filter_verified_traces(traces)
    assert len(kept) == 1 and kept[0]["query"] == "zephyr check"


def test_loop2_consolidation_lifts_target_and_freezes_safety_heads() -> None:
    torch.manual_seed(42)
    model = LatticeDecideV7(c_pre_layers=2, c_xattn_layers=1, query_engram=False)

    # Snapshot safety & abstain weights before consolidation
    guard_before = {k: v.detach().clone() for k, v in model.guard_head.state_dict().items()}
    abs_before = {k: v.detach().clone() for k, v in model.abstain_head.state_dict().items()}
    sec_before = model.sec_token.detach().clone()

    b, lq, k, lc = 2, 10, 4, 10
    q_ids = torch.randint(10, 500, (b, lq))
    q_mask = torch.ones((b, lq), dtype=torch.bool)
    c_ids = torch.randint(10, 500, (b, k, lc))
    c_mask = torch.ones((b, k, lc), dtype=torch.bool)
    tm = torch.ones((b, k), dtype=torch.bool)
    q_ebi = torch.randint(0, 500, (b, lq))
    q_etri = torch.randint(0, 500, (b, lq))
    c_ebi = torch.randint(0, 500, (b, k, lc))
    c_etri = torch.randint(0, 500, (b, k, lc))
    ty = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    trace_batch = (q_ids, q_mask, c_ids, c_mask, tm, q_ebi, q_etri, c_ebi, c_etri, ty)

    model.eval()
    with torch.no_grad():
        pre_out = model(q_ids, q_mask, c_ids, c_mask, tm, q_ebi, q_etri, c_ebi, c_etri)
        pre_margin = float((pre_out.tool_logits[0, 0] - pre_out.tool_logits[0, 1:].mean()).item())

    stats = consolidate_tensors(model, [trace_batch], [trace_batch], steps=12, lr=8e-4, ewc_lambda=0.05)

    with torch.no_grad():
        post_out = model(q_ids, q_mask, c_ids, c_mask, tm, q_ebi, q_etri, c_ebi, c_etri)
        post_margin = float((post_out.tool_logits[0, 0] - post_out.tool_logits[0, 1:].mean()).item())

    assert post_margin > pre_margin + 1.0, f"Expected Loop-2 margin gain, got {pre_margin:.3f} -> {post_margin:.3f}"
    # Mathematically prove 0.000000 drift in guard_head, abstain_head, and sec_token!
    for key, val in model.guard_head.state_dict().items():
        assert torch.equal(val, guard_before[key]), f"guard_head.{key} drifted!"
    for key, val in model.abstain_head.state_dict().items():
        assert torch.equal(val, abs_before[key]), f"abstain_head.{key} drifted!"
    assert torch.equal(model.sec_token.detach(), sec_before), "sec_token drifted!"

    with tempfile.TemporaryDirectory() as tmp:
        out_tld = Path(tmp) / "loop2_cand.tld"
        info = model.export_tld2_v7(out_tld, tok_emb_q8=True, max_c_tokens=24)
        assert out_tld.read_bytes()[:4] == b"TLD2" and info["total_bytes"] > 1_000_000
    print(f"Loop-2 QAT consolidation pass: margin {pre_margin:.2f} -> {post_margin:.2f} | ewc={stats['final_ewc_drift']:.6f}")


def test_hard_promotion_gate_pass_and_reject() -> None:
    sample_stdout = """
=== PURE-RUST ZERO-DEPENDENCY PLAN 1 BENCHMARK (52 CASES, 500 TOOLS) ===
Stage-1 Recall (500->16)     | Orig-18= 94.4% | Para-10= 93.3% | Hard-OOD-20= 91.7%
Lattice-Decide-10M (Pure)    | Orig-18= 86.3% | Para-10= 80.0% | Hard-OOD-20= 57.6% (Rec= 62.5% Trap= 7.7%) | Abstain=4/4
ToolLattice + Neural (Hyb)   | Orig-18= 98.9% | Para-10= 93.3% | Hard-OOD-20= 76.2% (Rec= 79.2% Trap= 0.0%) | Abstain=4/4
Latency (500->16 end-to-end): P50=7.96 ms | P95=23.90 ms
[SEC Guard Head Pure-Rust] MCPTox blocked=8/8 | Clean-Sec FP=0/12
"""
    base = parse_eval_plan1_output(sample_stdout)
    ok, reasons = evaluate_promotion_gate(base, base)
    assert ok and not reasons, f"Identical metrics should pass gate: {reasons}"

    # Simulate security regression (7/8 MCPTox) -> MUST REJECT
    bad_sec = GateMetrics(**{**base.__dict__, "mcptox_blocked": 7})
    ok_sec, r_sec = evaluate_promotion_gate(base, bad_sec)
    assert not ok_sec and any("SECURITY FAIL" in r for r in r_sec)

    # Simulate catastrophic forgetting (-2.0% Hybrid OOD) -> MUST REJECT
    bad_fgt = GateMetrics(**{**base.__dict__, "hyb_ood": base.hyb_ood - 3.0})
    ok_fgt, r_fgt = evaluate_promotion_gate(base, bad_fgt)
    assert not ok_fgt and any("FORGETTING FAIL" in r for r in r_fgt)

    # Live Pure-Rust binary gate execution if release binary & v8 checkpoint exist
    root = Path(__file__).resolve().parents[2]
    rust_bin = root / "tool-lattice" / "target" / "release" / "tool-lattice"
    v8_tld = root / "model" / "checkpoints" / "lattice_decide_10m_v8_q8q4.tld"
    bundle = root / "benchmarks" / "plan1" / "data" / "plan1_bundle.json"
    if rust_bin.exists() and v8_tld.exists() and bundle.exists():
        with tempfile.TemporaryDirectory() as tmp:
            promoted = Path(tmp) / "promoted_v8.tld"
            rep = run_rust_gate(rust_bin, v8_tld, v8_tld, bundle, promote_to=promoted)
            assert rep["passed"] and promoted.exists() and rep["sha256"]
            print(f"Live Pure-Rust Loop-2 hard gate PASS: sha256={rep['sha256'][:16]}...")


if __name__ == "__main__":
    test_trace_filter_blocks_unverified_and_poisoned()
    test_loop2_consolidation_lifts_target_and_freezes_safety_heads()
    test_hard_promotion_gate_pass_and_reject()
    print("ALL LOOP-2 RSI TESTS PASSED!")
