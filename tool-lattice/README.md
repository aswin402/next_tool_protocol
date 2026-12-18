<div align="center">
  <a href="https://github.com/aswin402/tool-lattice">
    <img src="assets/logo.png" alt="ToolLattice Logo" width="128" height="128">
  </a>
  <h1><code>tool-lattice</code></h1>
  <p>
    <strong>Pure-Rust, zero-dependency mathematical tool management &amp; zero-trust kernel for AI agent harnesses.</strong>
  </p>
  <p>
    <a href="../CHANGELOG.md"><img src="https://img.shields.io/badge/version-v0.0.8-blue.svg?style=flat-square" alt="v0.0.8"></a>
    <img src="https://img.shields.io/badge/dependencies-0_external_crates-brightgreen.svg?style=flat-square" alt="0 External Crates">
    <img src="https://img.shields.io/badge/tests-60%2F60_passing-success.svg?style=flat-square" alt="60/60 Passing">
    <img src="https://img.shields.io/badge/wasm32-362_KB_live-654FF0.svg?style=flat-square" alt="362 KB WASM">
    <a href="../LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow.svg?style=flat-square" alt="MIT License"></a>
  </p>
  <p>
    <img src="assets/banner.svg" alt="ToolLattice Hero Banner" width="100%">
  </p>
</div>

---

## Why `tool-lattice`?

Existing agent harnesses fail at opposite extremes:
- **Too Many Tools (`DumpAll`):** Dumping 500–2,500 MCP schemas burns **112K–582K tokens/turn**, collapses precision to **0.5%**, and destroys 4K/8K SLMs (**0% survival**).
- **Too Few Tools (`Minimal3`):** Restricting to 3 raw primitives drops essential recall to **12.2%**, forcing fragile shell improvisation that breaks SLMs.
- **Naive Top-K RAG (`NaiveTopK`):** Fixed `k=10` injects distractors on simple queries (**39.5% trap leakage**), misses zero-lexical-overlap prerequisites (**66.7%**), and mutates `tools[]` every turn—shattering KV-caches (**5.6% hit rate**).

`tool-lattice` replaces prompting heuristics with **six composable mathematical & systems layers** (`23` WASM-native core modules, `35` total modules, **zero external crates**):

1. **Zero-Trust Registry, Progressive `SKILL.md` & Protocol Adapters (`registry.rs`, `skills.rs`, `mcp.rs`, `utcp.rs`)** — 3-stage `MCP-Guard` poisoning/BiDi/shadowing scanner, `ETDI` SHA-256 rug-pull pinning, L0→L1→L2 progressive `SKILL.md` disclosure, native MCP `2025-03-26` (`stdio` + Streamable HTTP SSE), and proxy-free UTCP direct HTTP/CLI adapters.
2. **Confidence-Scaled Hybrid Index, Pluggable Embedders & Online Alignment (`index.rs`, `embedders.rs`, `online_learning.rs`, `graph.rs`)** — Multi-field BM25+ with adaptive lexical-confidence fusion, pluggable 128-D `SubwordHash` / 256-D `SemanticConcept` / cached `OllamaNeural` embedders, OOV-IDF `OnlineToolAligner`, and persistent Markov + Beta-Bernoulli circuit breaker.
3. **Formal Logic Lattice, Playbook Gating & Goldilocks Optimizer (`logic.rs`, `goldilocks.rs`)** — `WorldState` precondition lattice, lazy Horn-clause backward chaining, Playbook-First gating & loaded-skill idempotence, Clause+Aspect Submodular Facility Location, Jevons-invariant cognitive penalty, and Dynamic Ready-Frontier Gating `F*(S*, W)`.
4. **Compact TSCG Compiler, Two-Plane KV-Cache Wire & Federated Daemon (`compiler.rs`, `wire.rs`, `server.rs`, `federation.rs`)** — ~60% schema compression + Universal Polyglot Call Parser, SHA-256-pinned immutable Plane-0 `WireCommitment` (`100%` KV-cache hit rate), lossless `SessionEventLog`, and standalone `tool-lattice serve` MCP + REST federated gateway (`tool-lattice.json`).
5. **Canonicalizer, `MiniScope` Multi-Agent Delegation, Cryptographic HITL Approvals & Hash-Chained Audit (`security.rs`, `delegation.rs`, `approval.rs`, `audit.rs`)** — SLM argument canonicalizer, `Progent` frozen monotonic policies, `MiniScope` capability meet ($P \sqcap R$) with cross-agent IFC taint conservation, single-use argument-pinned HTTP `202` approvals, and tamper-evident SHA-256 JSONL `AuditLog`.
6. **Code-Mode VM, Markov Speculative Prefetch, Concurrency, OTLP Telemetry, C-ABI & Live Edge WASM (`codemode.rs`, `prefetch.rs`, `scheduler.rs`, `telemetry.rs`, `ffi.rs`, `wasm_api.rs`)** — IFC-tracked `lattice.exec` sandbox, write-epoch-coherent speculative read-only prefetch (`5,095×` cache-hit I/O), `RwLock` parallel scheduler, zero-dep OTLP/HTTP JSON trace exporter, C-ABI (`libtool_lattice.so`), and **`361.7 KB` live executable WebAssembly** (`wasm32-unknown-unknown` & `wasm32-wasip2`).

---

## Verified Benchmark Highlights (`v0.0.8`)

### 1. Offline 7-Variant Progressive Ablation (500 Tools, 18 Scenarios — `just bench`)

| Variant | Avg `\|S\|` *(Simp / Cmp)* | Tok/Turn | Recall% | Prec% | F1% | Prereq% | Trap% | 4K / 8K / 128K Surv% | Entropy | KV-Cache% | Lat (µs) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1. `DumpAll` *(Too Many)* | 500.0 *(500 / 500)* | 112,587 | 100.0 | 0.5 | 0.9 | 100.0 | 100.0 | 0.0 / 0.0 / 0.0 | 5.99 | 100.0 | 3,961 |
| 2. `Minimal3` *(Too Low)* | 3.0 *(3.0 / 3.0)* | 547 | 12.2 | 7.4 | 8.6 | 0.0 | 10.5 | 0.0 / 5.6 / 5.6 | 1.00 | 100.0 | 197 |
| 3. `NaiveTopK` *(k=10)* | 10.0 *(10 / 10)* | 1,686 | 94.4 | 21.7 | 33.4 | 66.7 | 39.5 | 0.0 / 0.0 / 88.9 | 1.28 | 5.6 | 113 |
| 4. `Iter-2: Hybrid-TDWA` | 8.0 *(8.0 / 8.0)* | 1,315 | 94.4 | 27.1 | 39.6 | 66.7 | 10.5 | 0.0 / 0.0 / 88.9 | 1.33 | 5.6 | 265 |
| 5. `Iter-3: +LogicLattice` | 8.0 *(8.0 / 8.0)* | 1,273 | 100.0 | 29.2 | 42.7 | 100.0 | 5.3 | 0.0 / 0.0 / 100.0 | 1.30 | 5.6 | 475 |
| 6. `Iter-4: +Goldilocks` | 2.4 *(1.0 / 4.2)* | 386 | 100.0 | 98.1 | 98.9 | 100.0 | 0.0 | 72.2 / 100.0 / 100.0 | 0.59 | 5.6 | 815 |
| **7. `ToolLattice-Full` *(v0.0.8)*** | **2.3 *(1.0 / 4.2)*** | **158** | **100.0** | **100.0** | **100.0** | **100.0** | **0.0** | **100.0 / 100.0 / 100.0** | **0.57** | **100.0** | **1,604** |

### 2. Real-World Live 1.2B SLM & Production Systems Matrix

| Benchmark Suite (`just` Recipe) | Verified Result |
| :--- | :--- |
| **Live 1.2B SLM 5-Regime Head-to-Head** (`just eval-live`) | **`100.0%` Done / `100.0%` Turn-1** (`373` avg tok, `1.21 s`) vs. `ManyTools-40` (`50%`, `7,891` tok, `20.5 s`) & `Minimal-3` (`12.5%`) |
| **Live 1.2B SLM Zero-Overlap Paraphrases** (`just eval-live-paraphrase`) | **`100.0%` (6/6)** with 256-D `SemanticConcept` (`402` tok, `3.29 s`) vs. `50.0%` `NaiveTopK-10` (`3,231` tok) |
| **Live MCP `stdio` + HTTP SSE + UTCP Direct** (`just eval-protocols`, `eval-mcp-agent`) | `0.043–0.083 ms` P50, stealth rug-pull blocked, autonomous 4-turn 1.2B SLM Rust bug-fix loop (`100%` KV-cache) |
| **Online Jargon Alignment & Code-Mode VM** (`just eval-online`, `eval-codemode`) | Unseen org-jargon F1 **`12.5% → 100.0%`** in 1 trace (`0.0 pp` forgetting); **`97.1%–98.8%`** tokens stripped, **`3.91×`** parallel speedup |
| **Multi-Agent `MiniScope` + `SKILL.md` + Live Daemon** (`just eval-live-v006`) | `563` items → `1` tool/turn (`99.67%` saved), `5/5` multi-agent attacks blocked, `99.95%` skill token savings, `2.1 ms` daemon P50 |
| **Declarative Federation & Hash-Chained Audit** (`just eval-federation`, `eval-live-v007`) | `4.28 ms` bootstrap across MCP `stdio` + HTTP SSE + UTCP + `SKILL.md`, live hot-resync rug-pull revocation, `452`-tok live 1.2B SLM |
| **Cryptographic HITL Approvals + Markov Prefetch + OTLP** (`just eval-live-v008`) | HTTP `202` pause/resume, `3/3` TOCTOU/replay/`Deny > Ask` blocks, **`5,095×`** prefetch cache-hit I/O (`0` stale reads), live OTLP collector |
| **Live Edge WebAssembly (Node.js & Bun)** (`just eval-wasm`) | **`361.7 KB`** `wasm32-unknown-unknown` (`411 KB` `wasm32-wasip2`), zero npm deps, **`3.97 ms` Node / `2.57 ms` Bun** full 256-D plan |
| **Python 3 `ctypes` C-ABI** (`just eval-ffi`) | `libtool_lattice.so` called live in **`0.152–0.198 ms`** with full cross-session JSON state persistence (`1,966` bytes) |

---

## Quickstart (`forge` + `just`)

Run from the repository root (`../justfile`):

```bash
# Run the complete 17-stage local CI gate (lint, 60 tests, all offline/protocol/daemon/FFI/WASM suites)
just ci

# Fast verification (0 Clippy warnings + 60/60 unit, OOD, security & integration tests via forge)
just lint && just test

# Offline 7-variant ablation + 60->2,500-tool scaling + 10-attack security suite
just bench

# Per-scenario selection diagnostics & SLM-4K demo
just inspect 500
just demo

# Cross-compile & run live executable WebAssembly (Node.js / Bun)
just eval-wasm

# Run standalone MCP 2025-03-26 Streamable HTTP + REST federated router daemon
just serve 127.0.0.1:8787 . 500

# Live 1.2B SLM suites (requires local Ollama on 127.0.0.1:11434)
just eval-live
just eval-live-paraphrase
just eval-live-v006
just eval-live-v007
just eval-live-v008
```

---

## Documentation & Brand Assets

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Complete 6-layer system architecture, Two-Plane KV-Cache protocol, and 35-module map
- [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md) — 12 formal mathematical sections (lattices, submodular bounds, online metric alignment, IFC, approvals, write-epoch coherence)
- [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) — Chronological Round 1 → Round 13 empirical findings, disproved hypotheses, and live SLM logs
- [`include/tool_lattice.h`](include/tool_lattice.h) & [`examples/python_ctypes_demo.py`](examples/python_ctypes_demo.py) — C99 ABI header & live Python 3 `ctypes` integration
- [`include/tool_lattice_wasm.d.ts`](include/tool_lattice_wasm.d.ts) & [`examples/wasm_edge_demo.mjs`](examples/wasm_edge_demo.mjs) — Zero-dependency Edge WebAssembly ABI & Node.js/Bun demo
- [`assets/`](assets/) — Official `ToolLattice` brand kit ([`logo.png`](assets/logo.png), [`logo.svg`](assets/logo.svg), [`banner.svg`](assets/banner.svg))
- [`../RESEARCH.md`](../RESEARCH.md) — Master multi-agent research synthesis across 10+ AI agents, 27+ OSS projects, 39 papers, and 25 engineering blogs
- [`../CHANGELOG.md`](../CHANGELOG.md) — Release history (`v0.0.1` → `v0.0.8`)
