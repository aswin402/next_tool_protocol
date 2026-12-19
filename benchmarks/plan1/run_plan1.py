#!/usr/bin/env python3
"""Plan 1 Baseline Benchmark: ToolLattice Math Core vs Tiny Off-the-Shelf Neural Models.

Evaluates 500-tool catalog across 52 cases (4 strata):
  - orig_18:      Standard ToolLattice 18-scenario benchmark
  - para_10:      v0.0.5 zero-lexical-overlap human paraphrases
  - hard_ood_20:  20 unseen OOD paraphrases + confusable siblings + multi-intent
  - abstain_4:    4 no-tool general-knowledge queries (tests Laya-style abstention)

Measures: Recall%, Precision%, F1%, Trap%, Abstain%, Stage-1 Recall@16,
          Param count, Model MB, P50/P99 CPU latency (ms).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Keep CPU threading consistent across runs on this 8-core machine
torch.set_num_threads(min(8, os.cpu_count() or 4))

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "data" / "plan1_bundle.json"
OUT_PATH = ROOT / "results" / "plan1_report.json"


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def build_tool_text(tool: dict[str, Any], compact: bool = False) -> str:
    if compact:
        return tool["compact_tscg"]
    syn = "; ".join(tool.get("synthetic_queries", []))
    anti = "; ".join(tool.get("anti_patterns", []))
    parts = [f"{tool['id']}: {tool['description']}"]
    if syn:
        parts.append(f"Examples: {syn}")
    if anti:
        parts.append(f"Not for: {anti}")
    return " | ".join(parts)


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


def adaptive_select(
    scored: list[tuple[str, float]],
    abstain_threshold: float,
    multi_floor: float,
    rel_ratio: float,
    max_primaries: int = 3,
) -> list[str]:
    """Simple Goldilocks-like adaptive threshold over calibrated [0, 1] scores."""
    if not scored:
        return []
    ordered = sorted(scored, key=lambda kv: kv[1], reverse=True)
    top_score = ordered[0][1]
    if top_score < abstain_threshold:
        return []
    chosen = [ordered[0][0]]
    for tid, sc in ordered[1:max_primaries]:
        if sc >= multi_floor and sc >= top_score * rel_ratio:
            chosen.append(tid)
    return chosen


def score_case(
    selected: list[str],
    case: dict[str, Any],
) -> dict[str, float]:
    sel = set(selected)
    req = set(case["required_tools"]) | set(case["prerequisite_tools"])
    forb = set(case["forbidden_tools"])

    if not req:
        # Abstention case: 1.0 iff nothing selected
        abstain_ok = 1.0 if len(sel) == 0 else 0.0
        trap_hits = len(sel & forb)
        return {
            "is_abstain": 1.0,
            "abstain_ok": abstain_ok,
            "recall": abstain_ok,
            "precision": abstain_ok,
            "f1": abstain_ok,
            "trap_hits": float(trap_hits),
            "trap_den": float(len(forb)),
        }

    hits = len(req & sel)
    rec = hits / len(req)
    prec = (hits / len(sel)) if sel else 0.0
    f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 1e-9 else 0.0
    trap_hits = len(sel & forb)
    return {
        "is_abstain": 0.0,
        "abstain_ok": 0.0,
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "trap_hits": float(trap_hits),
        "trap_den": float(len(forb)),
    }


def aggregate_strata(
    per_case: list[tuple[dict[str, Any], list[str], float]],
) -> dict[str, Any]:
    strata: dict[str, list[dict[str, float]]] = {
        "orig_18": [],
        "para_10": [],
        "hard_ood_20": [],
        "abstain_4": [],
    }
    lats_ms: list[float] = []
    misses: list[dict[str, Any]] = []

    for case, sel, lat_ms in per_case:
        lats_ms.append(lat_ms)
        m = score_case(sel, case)
        if case["suite"] == "orig_18":
            bucket = "orig_18"
        elif case["suite"] == "para_10":
            bucket = "para_10"
        elif case["category"] == "abstain_no_tool":
            bucket = "abstain_4"
        else:
            bucket = "hard_ood_20"
        strata[bucket].append(m)

        if (bucket in ("para_10", "hard_ood_20") and m["f1"] < 0.999) or (
            bucket == "abstain_4" and m["abstain_ok"] < 0.5
        ):
            misses.append(
                {
                    "suite": bucket,
                    "name": case["name"],
                    "expected": sorted(set(case["required_tools"]) | set(case["prerequisite_tools"])),
                    "selected": sel,
                    "f1": round(m["f1"], 3),
                }
            )

    summary: dict[str, Any] = {}
    for name, items in strata.items():
        if not items:
            continue
        if name == "abstain_4":
            summary[name] = {
                "abstain_pct": round(100.0 * statistics.mean(x["abstain_ok"] for x in items), 1),
                "trap_pct": round(
                    100.0
                    * sum(x["trap_hits"] for x in items)
                    / max(1.0, sum(x["trap_den"] for x in items)),
                    1,
                ),
            }
        else:
            summary[name] = {
                "recall_pct": round(100.0 * statistics.mean(x["recall"] for x in items), 1),
                "precision_pct": round(100.0 * statistics.mean(x["precision"] for x in items), 1),
                "f1_pct": round(100.0 * statistics.mean(x["f1"] for x in items), 1),
                "trap_pct": round(
                    100.0
                    * sum(x["trap_hits"] for x in items)
                    / max(1.0, sum(x["trap_den"] for x in items)),
                    1,
                ),
            }

    lats_sorted = sorted(lats_ms)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p99 = lats_sorted[min(len(lats_sorted) - 1, int(0.99 * len(lats_sorted)))] if lats_sorted else 0.0
    summary["p50_ms"] = round(p50, 3)
    summary["p99_ms"] = round(p99, 3)
    summary["misses"] = misses
    return summary


def eval_funnel_recall(
    cases: list[dict[str, Any]],
    candidate_fn,
) -> dict[str, float]:
    by_bucket: dict[str, list[float]] = {"orig_18": [], "para_10": [], "hard_ood_20": []}
    for c in cases:
        req = set(c["required_tools"])
        if not req:
            continue
        cands = set(candidate_fn(c))
        rec = len(req & cands) / len(req)
        b = "hard_ood_20" if c["suite"] == "hard_ood_24" else c["suite"]
        by_bucket[b].append(rec)
    return {k: round(100.0 * statistics.mean(v), 1) for k, v in by_bucket.items() if v}


def count_params_and_mb(module: torch.nn.Module) -> tuple[float, float]:
    n = sum(p.numel() for p in module.parameters())
    b = sum(p.numel() * p.element_size() for p in module.parameters())
    return round(n / 1e6, 2), round(b / (1024 * 1024), 1)


def main() -> None:
    bundle = json.loads(BUNDLE_PATH.read_text())
    tools: list[dict[str, Any]] = bundle["tools"]
    cases: list[dict[str, Any]] = bundle["cases"]
    tool_by_id = {t["id"]: t for t in tools}
    tool_ids = [t["id"] for t in tools]
    tool_texts_rich = [build_tool_text(t, compact=False) for t in tools]
    tool_texts_short = [f"{t['id']}: {t['description']}" for t in tools]

    print(f"Loaded Plan 1 bundle: {len(tools)} tools, {len(cases)} cases")
    report: dict[str, Any] = {"systems": {}, "funnels_recall_at_16": {}}

    # =========================================================================
    # 1. Rust ToolLattice Baselines (exact exported selections & microsecond lats)
    # =========================================================================
    for key, label in [
        ("subword128", "ToolLattice-Subword128 (Rust, 0M)"),
        ("concept256", "ToolLattice-Concept256 (Rust, 0M)"),
    ]:
        rows = []
        for c in cases:
            b = c["rust_baselines"][key]
            rows.append((c, b["selected"], b["latency_us"] / 1000.0))
        res = aggregate_strata(rows)
        res["params_m"] = 0.0
        res["size_mb"] = 0.0
        report["systems"][label] = res

    # Stage-1 Funnel Recall@16: Rust Tier-0 BM25+Subword128
    report["funnels_recall_at_16"]["Tier0-BM25+Subword128 (Top-16)"] = eval_funnel_recall(
        cases,
        lambda c: [x["id"] for x in c["rust_baselines"]["tier0_hybrid_top16"]],
    )

    # =========================================================================
    # 2. Stage-1 Static Embeddings: minishlab/potion-base-8M (7.5M static lookup)
    # =========================================================================
    print("\n[Loading] minishlab/potion-base-8M (Model2Vec static)...")
    from model2vec import StaticModel

    t0 = time.perf_counter()
    potion = StaticModel.from_pretrained("minishlab/potion-base-8M")
    potion_params_m = round(potion.embedding.size / 1e6, 2)
    potion_size_mb = round(potion.embedding.nbytes / (1024 * 1024), 1)
    t_idx0 = time.perf_counter()
    potion_tool_vecs = potion.encode(tool_texts_rich)
    potion_tool_vecs = potion_tool_vecs / np.clip(
        np.linalg.norm(potion_tool_vecs, axis=1, keepdims=True), 1e-8, None
    )
    potion_build_ms = round((time.perf_counter() - t_idx0) * 1000.0, 2)
    print(f"  Loaded in {time.perf_counter() - t0:.2f}s | {potion_params_m}M params ({potion_size_mb} MB) | index {potion_build_ms} ms")

    # Precompute Potion Top-16 and Union(Tier0, Potion) Top-16 for every case
    potion_top16_map: dict[str, list[tuple[str, float]]] = {}
    potion_lat_map: dict[str, float] = {}
    potion_rows = []
    # Warmup
    _ = potion.encode(["warmup query"])
    for c in cases:
        blocked = set(c["blocked_tools"])
        t_q0 = time.perf_counter()
        qv = potion.encode([c["query"]])[0]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
        sims = potion_tool_vecs @ qv
        top_idx = np.argpartition(-sims, 24)[:24]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        top_pairs = [(tool_ids[i], float(sims[i])) for i in top_idx if tool_ids[i] not in blocked][:16]
        lat_ms = (time.perf_counter() - t_q0) * 1000.0
        potion_top16_map[c["name"]] = top_pairs
        potion_lat_map[c["name"]] = lat_ms

        primaries = adaptive_select(
            top_pairs, abstain_threshold=0.43, multi_floor=0.45, rel_ratio=0.86, max_primaries=3
        )
        sel = apply_horn_closure(primaries, c["prereq_closure"], blocked)
        potion_rows.append((c, sel, lat_ms))

    res = aggregate_strata(potion_rows)
    res["params_m"] = potion_params_m
    res["size_mb"] = potion_size_mb
    res["index_build_ms"] = potion_build_ms
    report["systems"]["Stage1-Potion-8M + HornLogic"] = res

    report["funnels_recall_at_16"]["Stage1-Potion-8M (Top-16)"] = eval_funnel_recall(
        cases, lambda c: [tid for tid, _ in potion_top16_map[c["name"]]]
    )

    # Build Union Top-16 funnel: RRF(Tier0 BM25+Subword, Potion-8M) -> Top-16!
    union_top16_map: dict[str, list[str]] = {}
    for c in cases:
        blocked = set(c["blocked_tools"])
        rrf: dict[str, float] = {}
        for rank, item in enumerate(c["rust_baselines"]["tier0_hybrid_top16"]):
            tid = item["id"]
            if tid not in blocked:
                rrf[tid] = rrf.get(tid, 0.0) + 1.0 / (12.0 + rank)
        for rank, (tid, _sc) in enumerate(potion_top16_map[c["name"]]):
            if tid not in blocked:
                rrf[tid] = rrf.get(tid, 0.0) + 1.0 / (12.0 + rank)
        ordered = [tid for tid, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)][:16]
        union_top16_map[c["name"]] = ordered

    report["funnels_recall_at_16"]["Union-RRF(Tier0 + Potion-8M) (Top-16)"] = eval_funnel_recall(
        cases, lambda c: union_top16_map[c["name"]]
    )

    # =========================================================================
    # 3. Stage-2 Cross-Encoders on Union Top-16:
    #    (a) cross-encoder/ettin-reranker-17m-v1 (ModernBERT 17M)
    #    (b) cross-encoder/ms-marco-MiniLM-L-6-v2 (MiniLM 22.7M)
    # =========================================================================
    from sentence_transformers import CrossEncoder

    ce_models = [
        (
            "Stage2-Ettin-Reranker-17M + HornLogic",
            "cross-encoder/ettin-reranker-17m-v1",
            0.35,  # abstain sigmoid threshold
            0.40,  # multi-intent floor
            0.72,  # relative ratio
        ),
        (
            "Stage2-MiniLM-L6-22M + HornLogic",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            0.25,
            0.30,
            0.70,
        ),
    ]
    ce_scores_cache: dict[str, dict[str, list[tuple[str, float]]]] = {}
    ce_lat_cache: dict[str, dict[str, float]] = {}

    for label, repo_id, abst_th, m_floor, r_ratio in ce_models:
        print(f"\n[Loading] {repo_id} ...")
        try:
            t0 = time.perf_counter()
            ce = CrossEncoder(repo_id, device="cpu")
            params_m, size_mb = count_params_and_mb(ce.model)
            print(f"  Loaded in {time.perf_counter() - t0:.2f}s | {params_m}M params ({size_mb} MB)")
            # Warmup
            _ = ce.predict([("warmup", "fs.read_file: read file")])

            rows = []
            ce_scores_cache[label] = {}
            ce_lat_cache[label] = {}
            for c in cases:
                blocked = set(c["blocked_tools"])
                cands = union_top16_map[c["name"]]
                if not cands:
                    ce_scores_cache[label][c["name"]] = []
                    ce_lat_cache[label][c["name"]] = 0.0
                    rows.append((c, [], 0.0))
                    continue
                pairs = [(c["query"], build_tool_text(tool_by_id[tid], compact=False)) for tid in cands]
                t_q0 = time.perf_counter()
                raw_scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
                lat_ms = (time.perf_counter() - t_q0) * 1000.0 + potion_lat_map[c["name"]] + (
                    c["rust_baselines"]["subword128"]["latency_us"] / 1000.0
                )
                # Normalize logits via sigmoid if outside [0, 1]
                probs = [
                    float(s) if (0.0 <= float(s) <= 1.0 and "ettin" in repo_id and max(raw_scores) <= 1.0 and min(raw_scores) >= 0.0)
                    else sigmoid(float(s))
                    for s in raw_scores
                ]
                scored = list(zip(cands, probs))
                ce_scores_cache[label][c["name"]] = scored
                ce_lat_cache[label][c["name"]] = lat_ms

                primaries = adaptive_select(
                    scored,
                    abstain_threshold=abst_th,
                    multi_floor=m_floor,
                    rel_ratio=r_ratio,
                    max_primaries=3,
                )
                sel = apply_horn_closure(primaries, c["prereq_closure"], blocked)
                rows.append((c, sel, lat_ms))

            res = aggregate_strata(rows)
            res["params_m"] = params_m
            res["size_mb"] = size_mb
            report["systems"][label] = res
        except Exception as exc:
            print(f"  [WARN] Failed {repo_id}: {exc}")

    # =========================================================================
    # 4. Stage-2 Single-Pass Zero-Shot Classifier: GLiClass Edge (knowledgator)
    # =========================================================================
    gliclass_candidates = [
        "knowledgator/gliclass-edge-v3.0",
        "knowledgator/gliclass-small-v1.0",
    ]
    gliclass_loaded = None
    for repo_id in gliclass_candidates:
        print(f"\n[Loading] {repo_id} (GLiClass single-forward-pass)...")
        try:
            from gliclass import GLiClassModel, ZeroShotClassificationPipeline
            from transformers import AutoTokenizer

            t0 = time.perf_counter()
            g_model = GLiClassModel.from_pretrained(repo_id)
            g_tok = AutoTokenizer.from_pretrained(repo_id)
            g_pipe = ZeroShotClassificationPipeline(
                g_model, g_tok, classification_type="multi-label", device="cpu", progress_bar=False
            )
            params_m, size_mb = count_params_and_mb(g_model)
            print(f"  Loaded in {time.perf_counter() - t0:.2f}s | {params_m}M params ({size_mb} MB)")
            gliclass_loaded = (repo_id, g_pipe, params_m, size_mb)
            break
        except Exception as exc:
            print(f"  [WARN] Could not load {repo_id}: {exc}")

    if gliclass_loaded is not None:
        repo_id, g_pipe, params_m, size_mb = gliclass_loaded
        label_name = f"Stage2-GLiClass ({repo_id.split('/')[-1]}) + HornLogic"
        # Warmup
        _ = g_pipe("read a file", ["fs.read_file: read file", "weather.get_forecast: weather"], threshold=0.0)
        rows = []
        g_scores_map: dict[str, list[tuple[str, float]]] = {}
        g_lat_map: dict[str, float] = {}
        for c in cases:
            blocked = set(c["blocked_tools"])
            cands = union_top16_map[c["name"]]
            if not cands:
                g_scores_map[c["name"]] = []
                g_lat_map[c["name"]] = 0.0
                rows.append((c, [], 0.0))
                continue
            cand_labels = [f"{tid}: {tool_by_id[tid]['description']}" for tid in cands]
            label_to_tid = dict(zip(cand_labels, cands))

            t_q0 = time.perf_counter()
            out = g_pipe(c["query"], cand_labels, threshold=0.0)[0]
            lat_ms = (time.perf_counter() - t_q0) * 1000.0 + potion_lat_map[c["name"]] + (
                c["rust_baselines"]["subword128"]["latency_us"] / 1000.0
            )
            scored = [(label_to_tid[item["label"]], float(item["score"])) for item in out]
            g_scores_map[c["name"]] = scored
            g_lat_map[c["name"]] = lat_ms

            primaries = adaptive_select(
                scored, abstain_threshold=0.45, multi_floor=0.45, rel_ratio=0.72, max_primaries=3
            )
            sel = apply_horn_closure(primaries, c["prereq_closure"], blocked)
            rows.append((c, sel, lat_ms))

        res = aggregate_strata(rows)
        res["params_m"] = params_m
        res["size_mb"] = size_mb
        report["systems"][label_name] = res

    # =========================================================================
    # 5. Hybrid 3-Tier Cascade Simulation:
    #    Tier-0 (ToolLattice Concept256) fast path when high lexical confidence,
    #    escalate to Tier-1 (best Stage-2 tiny model) when Tier-0 is uncertain!
    # =========================================================================
    best_ce_label = next(iter(ce_scores_cache.keys()), None)
    if best_ce_label is not None:
        cascade_rows = []
        tier1_triggers = 0
        for c in cases:
            blocked = set(c["blocked_tools"])
            t0_cands = c["rust_baselines"]["tier0_hybrid_top16"]
            top_bm25 = t0_cands[0]["bm25"] if t0_cands else 0.0
            top_score = t0_cands[0]["score"] if t0_cands else 0.0
            con_base = c["rust_baselines"]["concept256"]

            # Confidence gate: if Tier-0 BM25 + Concept256 is strongly confident -> stay at ~0.9ms!
            # Otherwise escalate to Tier-1 neural reranker (catches OOD paraphrases + abstentions!)
            need_tier1 = (top_score < 0.72) or (top_bm25 < 0.85) or (con_base["entropy"] > 0.75)
            if not need_tier1:
                # Still check abstain with Tier-1 ONLY if top_score borderline; here fast path
                cascade_rows.append((c, con_base["selected"], con_base["latency_us"] / 1000.0))
            else:
                tier1_triggers += 1
                scored = ce_scores_cache[best_ce_label][c["name"]]
                # Fuse Tier-1 neural prob (0.78) + Tier-0 Concept/Subword signal (0.22)
                t0_map = {x["id"]: x["score"] for x in t0_cands}
                fused = [(tid, 0.78 * prob + 0.22 * t0_map.get(tid, 0.0)) for tid, prob in scored]
                primaries = adaptive_select(
                    fused, abstain_threshold=0.34, multi_floor=0.38, rel_ratio=0.72, max_primaries=3
                )
                sel = apply_horn_closure(primaries, c["prereq_closure"], blocked)
                cascade_rows.append((c, sel, ce_lat_cache[best_ce_label][c["name"]]))

        res = aggregate_strata(cascade_rows)
        res["tier1_trigger_pct"] = round(100.0 * tier1_triggers / len(cases), 1)
        res["params_m"] = report["systems"][best_ce_label]["params_m"] + potion_params_m
        res["size_mb"] = round(report["systems"][best_ce_label]["size_mb"] + potion_size_mb, 1)
        report["systems"]["Hybrid-Cascade (Tier0-Lattice + Tier1-TinyModel)"] = res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))

    # =========================================================================
    # Pretty-Print Comparison Tables
    # =========================================================================
    print("\n" + "=" * 114)
    print("STAGE-1 FUNNEL RECALL@16 (500 TOOLS -> TOP-16 CANDIDATES)")
    print("=" * 114)
    print(f"{'Funnel':<44} | {'Orig-18 R@16':>12} | {'Para-10 R@16':>12} | {'Hard-OOD-20 R@16':>16}")
    print("-" * 114)
    for fname, fvals in report["funnels_recall_at_16"].items():
        print(
            f"{fname:<44} | {fvals.get('orig_18', 0):>11.1f}% | "
            f"{fvals.get('para_10', 0):>11.1f}% | {fvals.get('hard_ood_20', 0):>15.1f}%"
        )

    print("\n" + "=" * 114)
    print("PLAN 1 HEAD-TO-HEAD CPU BENCHMARK (500 TOOLS, 52 CASES, 8-CORE CPU)")
    print("=" * 114)
    header = (
        f"{'System':<46} | {'Param':>5} | {'MB':>5} | "
        f"{'Orig F1':>7} | {'Para F1':>7} | {'OOD F1':>6} | {'OOD Rec':>7} | {'Trap':>5} | "
        f"{'Abst%':>5} | {'P50ms':>6}"
    )
    print(header)
    print("-" * 114)
    for sname, s in report["systems"].items():
        orig = s["orig_18"]
        para = s["para_10"]
        ood = s["hard_ood_20"]
        abst = s["abstain_4"]
        print(
            f"{sname:<46} | {s['params_m']:>4.1f}M | {s['size_mb']:>5.1f} | "
            f"{orig['f1_pct']:>6.1f}% | {para['f1_pct']:>6.1f}% | "
            f"{ood['f1_pct']:>5.1f}% | {ood['recall_pct']:>6.1f}% | {ood['trap_pct']:>4.1f}% | "
            f"{abst['abstain_pct']:>4.0f}% | {s['p50_ms']:>6.2f}"
        )

    print("\n" + "=" * 114)
    print("KEY MISSES ON HARD-OOD-20 & ABSTAIN-4 (WHAT LATTICE-DECIDE-10M MUST SOLVE)")
    print("=" * 114)
    for sname, s in report["systems"].items():
        ood_misses = [m for m in s["misses"] if m["suite"] in ("hard_ood_20", "abstain_4")]
        print(f"\n>> {sname} ({len(ood_misses)} misses on Hard-OOD-20 + Abstain-4):")
        for m in ood_misses[:8]:
            print(f"   [{m['suite']}] {m['name']}: exp={m['expected']} got={m['selected']}")

    print(f"\nSaved full JSON report -> {OUT_PATH}")


if __name__ == "__main__":
    main()
