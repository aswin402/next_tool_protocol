# `tool-lattice` Task Tracker

## Completed (v0.1.0 — Rounds 1–5)
- [x] Scaffold pure-Rust `tool-lattice` project via `onpkg`
- [x] Iteration 1: Zero-Trust Registry, FIPS 180-4 SHA-256 ETDI pinning & sibling audit
- [x] Iteration 2: Multi-field inverted-posting TDWA-BM25+ + subword dense embedder + distinguishing-negation anti-patterns
- [x] Iteration 3: Formal `WorldState` precondition lattice, `MiniScope` subsumption & lazy Horn-clause backward chaining
- [x] Iteration 4: Online Markov transition graph, Beta-Bernoulli circuit breaker & Clause-Aware Jevons-Invariant Goldilocks optimizer
- [x] Iteration 5: Deterministic TSCG compact schema compiler, SLM argument canonicalizer & Two-Plane KV-Cache `WireCommitment` + `surfaceOp` event log
- [x] Iteration 6: `MCP-Guard` 3-stage scanner, IFC taint + opaque `$ref_N` handles, `Progent` monotonic policy & `RwLock` batch scheduler
- [x] Scientific benchmark & ablation rounds 1–5 (`100%` recall, `98.1%` precision, `98.9%` F1, `0%` traps, `100%` 4K/8K/128K parity, `100%` KV-cache hit rate, `10/10` security attacks blocked, `1.44 ms` P50 @ 2,500 tools)
- [x] OOD generalization & 2,500-tool stress test suite (`28/28` tests passing)
- [x] Complete living docs (`README.md`, `docs/ARCHITECTURE.md`, `docs/MATHEMATICS.md`, `docs/EXPERIMENT_LOG.md`)

## Next Research & Real-World Testing Milestones (v0.2.0)
- [ ] Live model-in-the-loop evaluation harness (`eval-live`) over local Ollama/vLLM SLMs (3B–8B) and frontier LLM APIs
- [ ] Stdio / Streamable HTTP MCP adapter ingesting real live MCP servers directly into `ToolLattice`
- [ ] Online metric-learning gradient update (`Online-Optimized Tool RAG`) over runtime `(query, selected, outcome)` traces
- [ ] Code-Mode sandboxed batch script bridge (`lattice.exec` over Monty / QuickJS / WASI)
