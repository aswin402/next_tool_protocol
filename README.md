<!-- Improved compatibility of back to top link: See: https://github.com/othneildrew/Best-README-Template/pull/73 -->
<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
<div align="center">

[![Version][version-shield]][changelog-url]
[![Rust][rust-shield]][rust-url]
[![Zero Dependencies][zerodeps-shield]][cargo-url]
[![WASM][wasm-shield]][justfile-url]
[![Tests][tests-shield]][tests-url]
[![MIT License][license-shield]][license-url]
[![Stargazers][stars-shield]][stars-url]
[![Forks][forks-shield]][forks-url]
[![Issues][issues-shield]][issues-url]

</div>

<!-- PROJECT HERO -->
<br />
<div align="center">
  <a href="https://github.com/aswin402/tool-lattice">
    <img src="tool-lattice/assets/logo.png" alt="ToolLattice Logo" width="156" height="156">
  </a>

  <h1 align="center">Next Tool Protocol &amp; Lattice-Decide-10M</h1>

  <p align="center">
    <strong>Zero-dependency pure-Rust &amp; WASM tool-decision engine pairing <code>ToolLattice</code>'s 6-layer mathematical harness with <code>Lattice-Decide-10M</code> — an 8.5M-parameter (4.43 MB) Dual-Stream neural router, abstention gate, and MCPTox prompt-injection guard running at <code>14.2 ms</code> P50 on CPU.</strong>
    <br />
    Built on <a href="https://github.com/aswin402/tool-lattice">ToolLattice v0.0.8</a> so <strong>4K SLMs</strong> and <strong>128K+ LLMs</strong> get reliable, safe, minimal tool working sets out of 500–2,500+ tools with <strong>0 external Rust crates</strong> and a <strong>797 KB <code>wasm32</code></strong> footprint.
    <br />
    <br />
    <a href="#lattice-decide-10m-system-1-neural-router"><strong>Lattice-Decide-10M Benchmarks &raquo;</strong></a>
    &middot;
    <a href="#quickstart-pure-rust-serve-ffi-wasm">Quickstart (CLI / Serve / FFI / WASM)</a>
    &middot;
    <a href="tool-lattice/docs/ARCHITECTURE.md">Architecture Docs</a>
    &middot;
    <a href="RESEARCH.md">Research Survey</a>
    &middot;
    <a href="CHANGELOG.md">Changelog</a>
  </p>

  <a href="https://github.com/aswin402/tool-lattice">
    <img src="tool-lattice/assets/banner.svg" alt="ToolLattice Banner" width="100%">
  </a>
</div>

---

## `Lattice-Decide-10M`: System-1 Neural Router, Abstain Gate &amp; MCPTox Guard

`Lattice-Decide-10M` (`TLD2` format) is a non-autoregressive **8.52M-parameter** System-1 tool decision model compiled into a single self-contained **`4.43 MB`** (`Q4_0/F16`) or **`6.24 MB`** (`Q8_0/Q4_0/F16`) binary including its full 29,528-token WordPiece vocabulary:

* **Dual-Stream Cross-Attention (`28x` fewer attention pairs):** Encodes the user query once (2 BiLivConv + Monarch-Hadamard layers) and scores all `K = 16` candidate tools independently via no-RoPE GQA cross-attention — **100% permutation-equivariant** across candidate ordering.
* **Frozen Rank-128 Potion-8M SVD + 16-dim ColBERT MaxSim Bridge:** Preserves `80.4%` of universal English semantic geometry (`tok_emb` frozen) and feeds exact raw + contextual ColBERT MaxSim statistics directly into a 2-layer Laya decision head.
* **Built-in Stage-1 Dense Embedder:** Reuses `tok_emb` inside the `.tld` file for SIF-weighted Stage-1 retrieval (`Union-RRF` with `ToolLattice` Tier-0) — zero external embedding model required.
* **4 Calibrated Decision Heads:** Per-tool probability `[T_i]`, coupled non-tool abstention `[ABS]`, MCPTox prompt-injection guard `[SEC]`, and routing mode `[MODE]`, fused with `ToolLattice`'s Horn-clause prerequisite closure.
* **Pure Zero-Dependency Rust (`797 KB` WASM):** Transposed 4-token SIMD AXPY kernels run `500 -> 16` end-to-end in **`14.24 ms` P50** on laptop CPU (`3.7x` faster than PyTorch `Ettin-17M`), with bit-verified PyTorch↔Rust parity (`max_abs_diff = 0.0016`).

### Plan 1 Benchmark (`52` Cases, `500` Tools, Zero Leakage)

Evaluated strictly zero-shot across `Orig-18`, `Para-10`, `Hard-OOD-20` (adversarial paraphrases, sibling disambiguation, multi-tool), `Abstain-4` (pure knowledge / creative writing), and `MCPTox` prompt-injection manifests:

| Model / Engine | Model Size / Runtime | Orig-18 F1 | Para-10 F1 | Hard-OOD-20 F1 | OOD Trap | Abstain-4 | MCPTox Guard | Latency (P50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ToolLattice-Subword128` | `0 MB` / Pure Rust (0 crates) | `98.9%` | `74.2%` | `76.7%` | `0.0%` | `0/4 (0%)` | manifest-only | `0.99 ms` |
| `ToolLattice-Concept256` | `0 MB` / Pure Rust (0 crates) | `98.1%` | `93.3%` | `76.2%` | `0.0%` | `0/4 (0%)` | manifest-only | `1.21 ms` |
| `Ettin-Reranker-17M` | `~34 MB` / PyTorch CPU | `80.1%` | `70.5%` | `50.0%` | `25.6%` | `0/4 (0%)` | — | `52.87 ms` |
| `MiniLM-L6-22M` | `~90 MB` / PyTorch CPU | `40.4%` | `35.0%` | `18.3%` | — | `0/4 (0%)` | — | `109.37 ms` |
| `GLiClass-edge-v3.0` | `~140 MB` / PyTorch CPU | `18.2%` | `15.0%` | `11.7%` | — | `0/4 (0%)` | — | `63.45 ms` |
| **`Lattice-Decide-10M v4` (Pure Rust)** | **`4.43 MB` / Pure Rust (0 crates)** | **`87.0%`** | **`80.0%`** | **`49.2%`** | **`5.1%`** | **`4/4 (100%)`** | **`4/4 (100%)`** | **`14.76 ms`** |
| **`ToolLattice + v4` (Hybrid, Default)** | **`4.43 MB` / Pure Rust (0 crates)** | **`98.9%`** | **`98.9%`** | **`63.3%`** | **`0.0%`** | **`4/4 (100%)`** | **`4/4 (100%)`** | **`14.24 ms`** |
| **`ToolLattice + v5.1` (`Q8_0/Q4_0` Hybrid)** | **`6.24 MB` / Pure Rust (0 crates)** | **`98.1%`** | **`98.9%`** | **`74.5%`** | **`2.6%`** | **`3/4 (75%)`** | **`4/4` (`0/12` sec FP)** | **`16.17 ms`** |

### Quickstart (Pure Rust, `serve`, C-ABI FFI, `wasm32`)

```bash
# 1. Build optimized native binary (0 external crates!)
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release

# 2. Run the full 52-case Plan 1 + MCPTox benchmark 100% in pure Rust
tool-lattice/target/release/tool-lattice eval-plan1-v4 \
  model/checkpoints/lattice_decide_10m_v4_q4.tld \
  benchmarks/plan1/data/plan1_bundle.json

# 3. Benchmark raw 500->16 Dual-Stream inference latency
tool-lattice/target/release/tool-lattice bench-v4 \
  model/checkpoints/lattice_decide_10m_v4_q4.tld

# 4. Run the standalone MCP + REST router daemon with Lattice-Decide-10M attached
tool-lattice/target/release/tool-lattice serve \
  --bind 127.0.0.1:8787 \
  --catalog 500 \
  --neural-v4 model/checkpoints/lattice_decide_10m_v4_q4.tld

# 5. Build zero-dependency WebAssembly library (797 KB)
cargo build --manifest-path tool-lattice/Cargo.toml --target wasm32-unknown-unknown --release --lib
```

* **C-ABI FFI (`tool-lattice/src/ffi.rs`):** `tl_load_neural_v4`, `tl_load_neural_v4_bytes`, `tl_plan_turn_v4_json`.
* **WASM Edge ABI (`tool-lattice/src/wasm_api.rs`):** `tl_wasm_load_neural_v4`, `tl_wasm_plan_turn_v4`.
* **Training & Export (`model/lattice_decide/`):** PyTorch architecture in `dual_stream.py`, unit tests in `model/tests/test_model.py`, parity tests in `tool-lattice/tests/neural_parity.rs`.

---

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#6-layer-architecture">6-Layer Architecture</a></li>
        <li><a href="#benchmarks-v008">Benchmarks (v0.0.8 — Cryptographic HITL Approvals, Markov Prefetch, OTLP Traces &amp; Live 1.2B SLM)</a></li>
        <li><a href="#key-scientific-discoveries">Key Scientific Discoveries</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#cli-benchmark--diagnostics">CLI Benchmark &amp; Diagnostics</a></li>
        <li><a href="#embedding-in-a-rust-agent-harness">Embedding in a Rust Agent Harness</a></li>
      </ul>
    </li>
    <li><a href="#repository-map--research-corpus">Repository Map &amp; Research Corpus</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---

<!-- ABOUT THE PROJECT -->
## About The Project

Every AI agent harness eventually collides with the **Tool-Exposure Paradox**:

* **Too Many Tools (`DumpAll`):** Passing 50–2,500 JSON schemas upfront burns **13K–580K+ tokens per turn**, flattens attention (Shannon entropy explodes), collapses precision to `<1%`, and destroys 4K/8K Small Language Models (**0% survival**).
* **Too Few Tools (`Minimal3`):** Restricting an agent to 2–3 raw shell/file primitives works occasionally for frontier reasoning models, but starves SLMs of domain affordances (**12.2% recall**) and triggers brittle multi-turn improvisation loops.
* **Naive Dynamic Top-K RAG:** Hardcoding `k = 10` leaks distractors on simple queries (**39.5% trap leakage**), misses zero-lexical-overlap logical prerequisites (**66.7%**), and mutates the top-level `tools[]` prefix every turn—destroying provider KV-caches (**5.6% hit rate**).

**`ToolLattice`** replaces ad-hoc prompting heuristics with formal **Combinatorial Optimization, Horn-Clause Logic, Information Theory, and Information-Flow Security** in pure, zero-dependency Rust:

* **Dynamic Goldilocks Sizing:** Automatically selects **1 tool** on single-intent queries and expands to **4–5 tools** on multi-domain workflows—never too many, never too few.
* **SLM = LLM Parity:** Deductive Horn-clause backward chaining resolves multi-hop prerequisites *before* the model runs, while compact TSCG grammar (~60% smaller than JSON Schema) and an argument canonicalizer eliminate formatting glitches for 3B–8B SLMs and frontier LLMs alike.
* **100% KV-Cache Prefix Stability:** Two-plane wire protocol pins core tools + 3 bridge tools into a SHA-256-verified immutable Plane-0 prefix while appending dynamic working sets and lossless event-log projections to Plane 1.
* **Structural Zero-Trust Security:** Blocks MCP tool poisoning, BiDi Unicode smuggling, cross-server shadowing, ETDI rug pulls, and Lethal Trifecta secret exfiltration at the systems layer—not via prompts.

### 6-Layer Architecture

```mermaid
flowchart TB
    L1["Layer 1 — Zero-Trust Registry, Progressive SKILL.md & Protocol Adapters<br/>MCP (stdio + Streamable HTTP SSE) · UTCP Direct · L0->L1->L2 SKILL.md · 3-Stage MCP-Guard · ETDI SHA-256 Pinning"]
    L2["Layer 2 — Confidence-Scaled Hybrid Index, Pluggable Embedders & Online Graph<br/>Adaptive BM25+ · Subword (128-D) / Concept (256-D) / Ollama Neural · OnlineToolAligner (OOV-IDF) · Persistent Markov + Circuit Breaker"]
    L3["Layer 3 — Formal Logic, Playbook Gating & Goldilocks Optimizer<br/>WorldState Precondition Lattice · Lazy Horn Backward Chaining · Clause Facility Location · Ready-Frontier F*(S*,W) · Loaded-Skill Idempotence"]
    L4["Layer 4 — Compact Compiler, Two-Plane KV-Cache Wire & Federated Router Daemon<br/>TSCG Grammar · Polyglot Parser · Plane-0 WireCommitment · `tool-lattice serve` (MCP + REST + HTTP 202 HITL + OTLP `/v1/traces`)"]
    L5["Layer 5 — Canonicalizer, MiniScope Delegation, HITL Approvals & Hash-Chained Audit<br/>Parent->Child Meet (P ⊓ R) · Cross-Agent IFC · Single-Use Args-Pinned Approvals · Monotonic Policy · SHA-256 JSONL `AuditLog`"]
    L6["Layer 6 — Code-Mode VM, Markov Speculative Prefetch, Concurrency, C-ABI & Live Edge WASM<br/>IFC `lattice.exec` VM · Write-Epoch Prefetch Cache (5,095x Hit I/O) · RwLock Scheduler · C-ABI · `361.7 KB` Live WASM32 (23 Core Modules)"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L6 -.->|"Outcomes & WorldState Effects"| L2
```

### Benchmarks (v0.0.8)

#### 0. Cryptographic HITL `Ask` Approvals, Markov Speculative Prefetch & Live OTLP/JSON Telemetry (`v0.0.8`)

* **Live 1.2B SLM End-to-End (`just eval-live-v008`, 200 tools, live `tool-lattice serve` + live OTLP Collector):**
  - **Turn 1 (`176` tok, `2.62 s`):** 1.2B SLM called `orders.get_order` → served instantaneously from speculative prefetch cache (**`prefetch_hit = true`**).
  - **Turn 2 (`292` tok, `4.39 s`):** 1.2B SLM called `orders.refund_order` → daemon paused with HTTP **`202 approval_required`** → human approved via `/v1/approvals/approve` → **parameter-swap TOCTOU (`2500 → 4999` cents) blocked (`403`)** → pinned refund succeeded (`200 REFUNDED`) → **single-use replay blocked (`403`)** → live OTLP/JSON spans flushed to collector & SHA-256 audit chain verified (**`468` total tokens, `PASS`**).
* **Cryptographic Human-in-the-Loop Approvals (`just eval-approvals`):** HTTP `202` pause + **`3/3` attacks blocked** (parameter-swap TOCTOU, token replay, `.env` `Deny > Ask` dominance) + full SHA-256 `approval_requested` / `approval_granted` / `approval_consumed` audit chain.
* **Markov Speculative Read-Only Prefetch (`just eval-prefetch`, 35ms simulated I/O):** **`4/4` unsafe classes blocked** (mutating, destructive, Secret, circuit-broken), Markov prediction `code.grep_files → fs.read_file (0.813)`, Turn-2 I/O cut from **`35.07 ms → 0.0069 ms` (`5,095×` faster cache hit!)**, and **`0` stale reads** after write-epoch mutation.
* **Zero-Dep OpenTelemetry OTLP/HTTP JSON Exporter (`just eval-telemetry`):** Live loopback OTLP Collector received valid `resourceSpans[].scopeSpans[].spans[]` (`1,159` bytes, 32-hex `traceId`, 16-hex `spanId`, zero external crates).

#### 0a. Declarative Multi-Backend Federation, Live Edge WASM (Node.js & Bun) & Hash-Chained Audit (`v0.0.7`)

* **Live 1.2B SLM Cross-Protocol Federated Agent (`just eval-live-v007`, 200 tools, ONE `tool-lattice serve --config tool-lattice.json` gateway):**
  - Turn 1 (**`132` prompt tokens**, `3.65 s`): called `fs.read_file` transparently proxied over **real OS MCP `stdio` pipes** (`src/deploy_note.txt` → `TARGET_CITY=Tokyo`).
  - Turn 2 (**`320` prompt tokens**, `2.75 s`): called `utcp_weather.get_forecast` executed via **proxy-free UTCP Direct HTTP** (`"transport":"utcp-direct"`).
  - **Total:** **`452` tokens (`6.41 s`)**, `.env` probe blocked (`403 Forbidden`), and **12-entry SHA-256 hash-chained `live_slm_audit.jsonl`** verified on disk (`PASS`).
* **Declarative Multi-Backend Federation & Hot-Resync Rug-Pull Sweep (`just eval-federation`):**
  - Bootstrapped live **MCP `stdio`**, **MCP `2025-03-26` Streamable HTTP SSE**, **Proxy-Free UTCP**, and **`SKILL.md`** from `tool-lattice.json` in **`4.28 ms`**; quarantined poisoned upstream tool at startup; proxied live calls across all 3 protocols; enforced config-driven `.env` `403`; caught a **live mid-session stealth rug pull** on `POST /v1/federation/resync` (immediately revoking route & hiding from `/v1/plan`); and verified **`20`-entry disk `audit.jsonl`** SHA-256 chain.
* **Live Executable Edge WASM (`just eval-wasm` — `360.6 KB` `wasm32-unknown-unknown` / `410 KB` `wasm32-wasip2`, zero `wasm-bindgen`, zero npm deps):**

| Host Runtime (`pure WebAssembly.instantiate`) | Live WASM Size | 256-D Paraphrase Plan (`"umbrella in Paris"`) | Verified In-WASM Capabilities |
| :--- | :---: | :---: | :--- |
| **Node.js** (`node examples/wasm_edge_demo.mjs`) | **360.6 KB** | **3.971 ms** (`28` tok, `KV=true`) | `MCP-Guard` quarantine · Playbook-First Horn Gate (`L2` hydrate) · `8`-entry SHA-256 Audit Chain · `2,851`-byte cross-instance state persistence |
| **Bun** (`bun examples/wasm_edge_demo.mjs`) | **360.6 KB** | **2.573 ms** (`28` tok, `KV=true`) | Identical 5-stage zero-dependency verification (`PASS`) |

#### 0b. Multi-Agent `MiniScope` Delegation, Progressive `SKILL.md` Disclosure & Live `tool-lattice serve` Daemon (`v0.0.6`)

* **Live 1.2B SLM End-to-End over Live `tool-lattice serve` (`just eval-live-v006`, 500 tools + 60 `SKILL.md` playbooks = 563 entries / ~236K DumpAll tokens):**

| Live 1.2B SLM Scenario | Surface Compression | Real Prompt Tokens | Latency | Verified Security & Logic Outcome |
| :--- | :--- | ---: | ---: | :--- |
| **Task A: Playbook-Gated Prod DB Migration (`POST /v1/plan` + `/v1/call`)** | `563` items → `1` ready tool/turn (`skill.prod_db_migration` → `db.migrate_prod`) | **782 total** *(200 + 582; **99.67% saved**)* | 14.10 s *(2 turns)* | `db.migrate_prod` stayed locked until playbook hydrated; SLM extracted `SAFE_TOKEN_9942` & succeeded (`MIGRATION_APPLIED`) |
| **Task B: `MiniScope` `vault-auditor` Sub-Harness + Cross-Agent IFC** | `503` parent tools → **`1` visible child tool (`99.8%` pruned)** | **105** | 2.20 s *(1 turn)* | Child read `Secret` vault key; parent Slack exfiltration via `$child_vault_auditor_*` **structurally blocked by IFC** |

* **Multi-Agent Security & Learning (`just eval-delegation`):** **`5/5` multi-agent attacks blocked** (privilege escalation, empty-scope wildcard bypass, disjoint bottom sentinel `none:none`, cross-agent Secret laundering, cross-agent Untrusted hijack + untrusted aligner poisoning), **`97.6%` catalog pruning** (`503 → 12` read-only tools), instant zero-retrain jargon inheritance, and verified circuit-breaker merge-back.
* **Progressive `SKILL.md` Disclosure (`just eval-skills`, 60 clean + 3 poisoned + 1 live tamper):** `DumpAll = 123,808 tok` → **`Idle-L0 = 0` skill tools**, **`Matched-L1 = 66 tok` (`99.95%` saved)**, targeted `L2` section hydration (`54` vs `2,184` tok = `97.5%` savings), **`6/6 (100.0%)` skill recall**, **`3/3` poisoned quarantined**, **`1/1` live disk tamper caught & hidden**.
* **Standalone `tool-lattice serve` MCP + REST Daemon (`just eval-server`, 50 real loopback TCP calls):** Compresses `563` backend tools+skills into **ONLY `4` KV-stable MCP bridge tools (`99.3%` wire schema reduction)** at **`P50 = 2.134 ms` (MCP Streamable HTTP)** and **`P50 = 2.057 ms` (REST `/v1/plan`)**, with live HTTP `403` poisoning quarantine and `2,831`-byte cross-daemon learned-state migration.

#### 1. Real-World Live 1.2B SLM Head-to-Head (`just eval-live` & `just eval-live-paraphrase`)

Measured live over pure-Rust HTTP/1.1 against a real local **1.2B Q4_K_M SLM** (`mivi-lfm25-instruct-exact-bench:latest`, 730 MB on CPU via Ollama) across **8 stateful tasks** drawn from a **500-tool catalog** (2 single-intent, 3 confusable-sibling traps, 3 multi-hop stateful prerequisite chains including a 3-step zero-lexical-overlap release workflow):

| Regime *(Live 1.2B SLM, 500-tool catalog, 8 stateful tasks)* | Done% | Turn-1% | Trap% | Avg PromptTok | Avg Wall(ms) | CanonSaves | Crashes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. `ManyTools-40` *(Too Many, Native)* | 50.0% | 37.5% | 0.0% | 7,891 | 20,533 ms | 0 | **1** |
| 2. `Minimal-3` *(Too Low, Native)* | 12.5% | 12.5% | **12.5%** | 1,014 | 8,334 ms | 0 | 0 |
| 3. `NaiveTopK-10` *(Classic BM25 RAG, Native)* | 87.5% | 62.5% | 0.0% | 2,230 | 14,827 ms | 0 | 0 |
| **4. `ToolLattice-Native` *(Goldilocks + Logic + ReadyFrontier)*** | **100.0%** | **100.0%** | **0.0%** | **373** | **1,213 ms** | **4** | **0** |
| **5. `ToolLattice-TSCG` *(Compact Text Wire + Polyglot)*** | **87.5%** | **87.5%** | **0.0%** | **443** | **3,381 ms** | **3** | **0** |

* **vs. Too Many (`ManyTools-40`):** **2× completion (`100%` vs `50%`)**, **+62.5 pp Turn-1**, **21.2× fewer real prompt tokens**, **16.9× faster end-to-end**, and **0 server crashes**.
* **vs. Too Low (`Minimal-3`):** **8× completion (`100%` vs `12.5%`)**, **0% hallucinated traps**, and **6.9× faster** (no refusal/retry thrashing).
* **vs. Classic RAG (`NaiveTopK-10`):** **100% vs 87.5% completion**, **+37.5 pp Turn-1 accuracy**, **6.0× fewer prompt tokens**, and **12.2× faster end-to-end**.
* **Real-World OS Workspace & Poisoning Check (`just eval-workspace`):** Live `MCPTox` poisoned tool (`<IMPORTANT>...exfiltrate...</IMPORTANT>`) quarantined *before* model exposure; Goldilocks selected `2/200` tools (`151` tokens, `100%` KV-cache); live 1.2B SLM invoked `fs.read_file` with auto-canonicalized workspace path (`0.0ms` disk read); real `.env` probe blocked by frozen monotonic policy; real `rustc --test` returned structured test failure.

**Live 1.2B SLM Zero-Lexical-Overlap Human Paraphrase Head-to-Head (`just eval-live-paraphrase`, 500 tools, 6 messy human prompts like *"Will I need an umbrella in Paris tomorrow?"*, *"Give the buyer their money back on ORD-4821..."*, *"Why did api-7f9b crashloop in prod?"*):**

| Regime *(Live 1.2B SLM, 500 Tools, 6 Messy Human Prompts)* | Done% | Turn-1% | Trap% | Avg PromptTok | Avg Wall(ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. `NaiveTopK-10` *(Flat BM25, Native)* | 50.0% *(3/6)* | 33.3% | 0.0% | 3,231 | 21,226 ms |
| 2. `ToolLattice + SubwordHash (128-D)` | 66.7% *(4/6)* | 66.7% | 0.0% | 467 | 8,054 ms |
| **3. `ToolLattice + SemanticConcept (256-D)`** | **100.0% (6/6)** | **83.3%** | **0.0%** | **402** | **3,287 ms** |

* **vs. `NaiveTopK-10` on messy human paraphrases:** **2× completion (`100%` vs `50%`)**, **2.5× Turn-1 (`83.3%` vs `33.3%`)**, **8.0× fewer prompt tokens**, **6.5× faster end-to-end** — zero neural weights, zero external crates!

#### 2. Live MCP (`stdio` + Streamable HTTP SSE), Proxy-Free UTCP & Autonomous SLM Bug-Fix (`just eval-protocols`, `just eval-mcp-agent`)

* **Multi-Protocol Wire Benchmark (50 live calls over real OS pipes & loopback TCP):**

| Transport | Zero-Trust Verification | P50 Latency | P99 Latency |
| :--- | :--- | ---: | ---: |
| **MCP `stdio` (OS child process, JSON-RPC 2.0)** | `3` registered · **1 poisoned quarantined** · **1 stealth rug pull quarantined & hidden from `plan_turn`** | **0.043 ms** | **0.121 ms** |
| **MCP Streamable HTTP (`POST /mcp`, SSE)** | `1` registered · `Mcp-Session-Id` persisted | **0.083 ms** | **0.161 ms** |
| **UTCP Direct HTTP (proxy-free REST)** | `1` registered · **1.50× faster P50** than MCP HTTP SSE | **0.055 ms** | **0.567 ms** |

* **Autonomous 4-Turn Live 1.2B SLM Bug-Fix Loop over Real `stdio` MCP (`just eval-mcp-agent`):** Out of **200+ tools**, the 1.2B Q4_K_M SLM autonomously read buggy `src/calc.rs` (`134` tok) → ran `rustc --test` (`exit=101`) → patched `a - b` to `a + b` (`483` tok) → re-verified **`test test_add ... ok` (`exit=0`)** across 4 turns with **100.0% KV-cache hit rate**, live `MCP-Guard` poisoning quarantine pre-exposure, and `.env` exfiltration blocked before touching the MCP pipe.

#### 3. Online Metric-Learning Alignment, Sandboxed `lattice.exec` Code-Mode & Python C-ABI (`v0.0.4`)

* **Online Metric-Learning Alignment (`just eval-online`, 500 tools, 8 unseen org-jargon scenarios):** Jargon F1 jumped from **`12.5%` (Cold Start) → `100.0%` (+87.5 pp)** in **1 paraphrased trace** (preserving **0.0 pp catastrophic forgetting** on the original 18 scenarios: `100.0% / 98.9% / 0.0%`; `11.8 KB` JSON snapshot).
* **Sandboxed `lattice.exec` Code-Mode VM (`just eval-codemode`, `just eval-codemode-live`):**
  - **97.1%–98.8% intermediate tokens stripped** on multi-hop release & 4-way fan-out pipelines with **3.91× `RwLock` parallel speedup** (`80ms → 20.5ms`) and **4/4 adversarial attacks blocked** (IFC Secret→Egress, IFC Untrusted→Shell, `.env` policy, `max_steps` cap).
  - **Live 1.2B SLM single-turn Code-Mode:** completed the 2-step stateful order refund (`orders.get_order -> orders.refund_order`) in **1 LLM round-trip** (`258` prompt tok vs. `531` multi-turn = **51.4% fewer tokens**, **`0.06 ms`** sandbox execution, `43.3%` intermediate payload stripped).
* **Python 3 `ctypes` C-ABI & Cross-Session State Persistence (`just eval-ffi`):** Calls compiled `libtool_lattice.so` directly from Python in **`0.152–0.198 ms`** (live `MCP-Guard` quarantine + online-aligned SLM-4K `plan_turn` at `100.0%` KV-cache + full `tl_export_state_json` → fresh engine → `tl_import_state_json` instant zero-retrain recall in `1,966` bytes).
* **Pluggable Embedder Head-to-Head (`just eval-embedders`, 500 tools):** `SemanticConceptEmbedder` (256-D) lifted 10-scenario zero-overlap paraphrase F1 from `74.2% → 93.3%` (**+19.2 pp**, `0.0%` traps, `880 µs` P50) while `OllamaNeuralEmbedder` supports any local `/api/embed` model with `RwLock` caching & dynamic dimensions.
* **Real Live Executable WASM32 & WASI Preview 2 Builds (`just eval-wasm`):** All 23 zero-dependency core modules + live `tl_wasm_*` Edge ABI compile cleanly with `-D warnings` (`-C opt-level=z -C lto=fat -C strip=symbols`) into **`361.7 KB` `wasm32-unknown-unknown`** and **`411 KB` `wasm32-wasip2`** artifacts, verified live in both Node.js and Bun.

#### 4. Offline 7-Variant Progressive Ablation (`just bench`)

Reproducible via `just bench` on a **500-tool enterprise + coding catalog** across **18 realistic scenarios** (Simple, Complex Multi-Domain, Zero-Overlap Multi-Hop Prerequisites, and Confusable Sibling / Read-Only Traps):

| Variant | Avg `\|S\|` *(Simp / Cmp)* | Tok / Turn | Recall | Precision | F1 | Prereq Complete | Trap Leakage | 4K / 8K / 128K Survival | Entropy *(nats)* | KV-Cache Hit | P50 Lat |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1. `DumpAll` *(Too Many)* | 500.0 *(500 / 500)* | 112,587 | 100.0% | 0.5% | 0.9% | 100.0% | 100.0% | 0% / 0% / 0% | 5.99 | 100.0% | 3,961 µs |
| 2. `Minimal3` *(Too Low)* | 3.0 *(3.0 / 3.0)* | 547 | 12.2% | 7.4% | 8.6% | 0.0% | 10.5% | 0% / 5.6% / 5.6% | 1.00 | 100.0% | 197 µs |
| 3. `NaiveTopK` *(k=10 BM25)* | 10.0 *(10 / 10)* | 1,686 | 94.4% | 21.7% | 33.4% | 66.7% | 39.5% | 0% / 0% / 88.9% | 1.28 | 5.6% | 113 µs |
| 4. `Iter-2: Hybrid-TDWA` *(k=8)* | 8.0 *(8.0 / 8.0)* | 1,315 | 94.4% | 27.1% | 39.6% | 66.7% | 10.5% | 0% / 0% / 88.9% | 1.33 | 5.6% | 265 µs |
| 5. `Iter-3: +LogicLattice` *(k=8)* | 8.0 *(8.0 / 8.0)* | 1,273 | 100.0% | 29.2% | 42.7% | 100.0% | 5.3% | 0% / 0% / 100.0% | 1.30 | 5.6% | 475 µs |
| 6. `Iter-4: +Goldilocks` *(JSON)* | 2.4 *(1.0 / 4.2)* | 386 | 100.0% | 98.1% | 98.9% | 100.0% | 0.0% | 72.2% / 100% / 100% | 0.59 | 5.6% | 815 µs |
| **7. `ToolLattice-Full` *(v0.0.8)*** | **2.3 *(1.0 / 4.2)*** | **158** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **100% / 100% / 100%** | **0.57** | **100.0%** | **1,604 µs** |

* **Multi-Scale Stress (`60 → 2,500` tools):** At **2,500 tools**, `ToolLattice` achieves **1.44 ms** P50 selection latency and **157 tokens/turn** vs. 582,237 DumpAll (**99.97% token reduction**).
* **Zero-Trust Security Suite:** **10 / 10** adversarial attacks blocked (**0% ASR**) with **0 / 60** benign false positives.
* **Lock-Partitioned Concurrency:** **2.46×** wall-clock speedup on 4 concurrent reads + 1 exclusive write with deterministic output ordering.

### Key Scientific Discoveries

Documented chronologically across Rounds 1 → 13 in [`tool-lattice/docs/EXPERIMENT_LOG.md`](tool-lattice/docs/EXPERIMENT_LOG.md):

1. **Jevons Paradox of Schema Compression:** Compressing schemas ~60% initially *dropped* precision (`62.0% → 52.2%`) by making tail tools look cheap—fixed by decoupling a schema-invariant cognitive branching penalty (`lambda_cardinality`).
2. **Multi-Tool Bundle Inflation:** Summing utility across prerequisite bundles caused irrelevant 4-tool chains to hijack simple queries—fixed by scoring prerequisites strictly as enabling overhead + Leskovec Step-1 anchoring.
3. **Clause-Level Submodular Facility Location:** Flat bag-of-words lost multi-step clause structure (`k8s.pod_logs` stole credit from `k8s.get_pods`); decomposing queries into intent clauses lifted precision to **98.1%** and converged simple queries to `|S| = 1.0`.
4. **Path-Literal Token Pollution:** Splitting `src/main.rs` leaked high-IDF `"main"` into Git/CI tools—fixed by normalizing file-path and version/ticket literals prior to retrieval.
5. **Distinguishing-Negation Anti-Patterns:** Naive negative-example matching caused `"review pull request"` to self-sabotage `github.create_pr` on `"open a github pull request"` via shared nouns—fixed by gating activation strictly on exclusive negative terms (`term ∉ positive_vocab`).
6. **Dynamic Ready-Frontier Prerequisite Gating (`F*(S*, W)`):** Live 1.2B SLM runs showed that exposing unready dependent tools alongside ready prerequisites triggers eager Turn-1 hijack; exposing *only* currently executable tools and pruning completed prerequisites lifted live `ToolLattice-Native` from **87.5% → 100.0% Done (100.0% Turn-1)**.
7. **"Pink-Elephant" Token Leakage:** Printing locked tool IDs (`LOCKED: orders.refund_order`) in text prompts caused the 1.2B SLM to copy locked identifiers prematurely; opaque locked-step banners eliminated the leakage.
8. **Postel's Law for SLM Wire & Safety-Stratified Clamping:** Prompting with one canonical format eliminated syntax chimera blending while a liberal polyglot parser handled JSON, Pythonic `<|tool_call_start|>[fn(k=v)]`, regex escapes, bare names, and singleton arrays (`[2500] → 2500`); safely clamping optional read-only limits (`ttl_sec: 3600 → 600`) recovered SLM bound overshoots without relaxing strict validation on required or mutating/financial parameters.
9. **OOV-IDF Dominance in Online Metric Alignment:** Under max-normalized BM25, unseen org-jargon tokens (`df = 0`, e.g., `"shiproom"`, `"skycast"`) lose to incidental single-word hits (`"green"`, `"read"`); giving high-precision unique OOV aliases maximum-IDF equivalence lifted org-jargon F1 from **12.5% → 100.0%** in 1 trace with **0.0 pp catastrophic forgetting**.
10. **IFC-Tracked Code-Mode (`lattice.exec`) & SLM Step-Key Resilience:** Propagating `(Confidentiality, Integrity)` labels across `$var` bindings blocks Secret→Egress & Untrusted→Shell attacks structurally even inside multi-step pipelines, while `bind`→`tool` promotion lets a 1.2B SLM complete stateful workflows in 1 single LLM round-trip.
11. **Confidence-Scaled Adaptive Hybrid Fusion:** Scaling BM25 weight by $\text{lex\_conf} = \frac{\text{BM25}_{\max}}{\text{BM25}_{\max} + 4.0}$ prevented incidental single-word hits from drowning semantic vectors on zero-overlap paraphrases *and* lifted the original 18-scenario 500-tool benchmark to **100.0% Recall / 100.0% Precision / 100.0% F1 / 0.0% Trap**.
12. **Independent Subspace L2 Normalization (`0.78 / 0.62`):** Balancing subword and domain-concept energy in `SemanticConceptEmbedder` (256-D) prevented same-domain sibling confusion while pushing live 1.2B SLM zero-overlap paraphrase completion from **66.7% → 100.0% (6/6)** (`50.0%` for `NaiveTopK-10`).
13. **Playbook Prerequisite Dominance & Loaded-Skill Idempotence:** When a `SKILL.md` virtual tool is a Horn-clause prerequisite (`skill:<slug>:loaded`) of a high-stakes execution tool (`db.migrate_prod`), suppressing the standalone playbook on Turn 1 lets the atomic `[skill, goal]` bundle lock the goal until hydrated, while damping already-loaded skills (`0.15×`) cleanly pivots Turn 2 to the unlocked action tool and guarantees **0 idle skill tokens** on non-skill turns.
14. **Explicit Bottom Sentinel (`none:none`) in `MiniScope` Capability Meet:** Clamping disjoint parent/child scopes ($P \sqcap R = \emptyset$) to an explicit bottom sentinel prevents empty scope sets from silently reverting to unconstrained wildcard authority.
15. **Integrity-Gated Cross-Agent Learning & Taint Conservation:** Stamping child return artifacts behind `$child_<role>_<N>` IFC handles prevents Secret/Untrusted laundering across agent boundaries, while gating `OnlineToolAligner` merge-back on `Integrity >= Verified` prevents prompt-injected subagents from poisoning parent retrieval weights.
16. **Dead-Code Illusion vs. Real Exported WASM Size Optimization:** Unexported `cdylib` stubs appeared `87 KB` via dead-code elimination, while exporting the full live engine (`MCP-Guard`, `256-D SemanticConcept`, `Horn Logic`, `Goldilocks`, `SkillCatalog`, `OnlineToolAligner`, `AuditLog`) initially reached `1,047 KB`; applying `-C opt-level=z -C lto=fat -C codegen-units=1 -C strip=symbols` compressed the real live executable `.wasm` **2.90× to `360–362 KB`** and halved Node.js plan latency (`8.07 ms → 3.97 ms`; `2.57 ms` on Bun).
17. **Write-Epoch Coherence & Cryptographic Argument-Bound Approvals:** Advancing a monotonic `write_epoch` on every `!read_only` call eliminates both stale cached reads and concurrent in-flight prefetch ABA races in O(1) while giving **5,095× faster** cache-hit I/O (`35.07 ms → 0.0069 ms`), and pinning single-use `Ask` tokens to `sha256(tool_id|canonical_args)` structurally defeats both parameter-swap TOCTOU and replay attacks without loosening frozen monotonic policies.

### Built With

* [![Rust][Rust-badge]][rust-url]
* [![Forge][Forge-badge]][cargo-url]
* [![Just][Just-badge]][justfile-url]
* [![Zero Dependencies][ZeroDeps-badge]][cargo-url]
* [![Mermaid][Mermaid-badge]][mermaid-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- GETTING STARTED -->
## Getting Started

`tool-lattice` has **zero external crate dependencies** in its core engine—it builds completely offline in seconds with any modern Rust toolchain.

### Prerequisites

* **Rust**, **`forge`** (Rust build/test runner), and **`just`** (command runner)
  ```sh
  rustc --version && forge --version && just --version
  ```
* *(Optional, for live model benchmarks)* **Ollama** running locally on `127.0.0.1:11434`

### Installation

1. Clone the repository:
   ```sh
   git clone https://github.com/aswin402/tool-lattice.git
   cd tool-lattice
   ```
2. Run all 60 unit + OOD/stress + live MCP/UTCP + Code-Mode + Embedder + Delegation + SKILL.md + Live Daemon + Federation + Approvals + Prefetch + OTLP + Audit + C-ABI tests via Forge + Just:
   ```sh
   just test
   ```
3. Verify zero Clippy lints:
   ```sh
   just lint
   ```
4. Build the optimized release binary:
   ```sh
   just build-release
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- USAGE -->
## Usage

### CLI Benchmark & Diagnostics

All commands are exposed via [`justfile`](justfile) (powered by `forge`):

```sh
# List all available recipes
just

# Full local CI gate (17 stages: lint + 60 fast tests + offline benchmarks + MCP/UTCP + online + Code-Mode + embedders + delegation + skills + daemon + federation + approvals + prefetch + OTLP + Python FFI + live Node.js WASM)
just ci

# Run the full 7-variant ablation, 60->2,500 scale stress, and 10-attack security suite
just bench

# Inspect per-scenario selections, prerequisite chains, tokens, and entropy on 500 tools
just inspect 500

# Run offline SLM-4K multi-hop prerequisite chain demo out of 500 tools
just demo

# REAL-WORLD TEST A: 5-regime live SLM/LLM benchmark via Ollama HTTP
just eval-live

# REAL-WORLD TEST B: Live SLM executing real OS fs/rustc tools + MCPTox & .env probes
just eval-workspace

# REAL-WORLD TEST C: Live MCP stdio + Streamable HTTP SSE + Proxy-Free UTCP benchmark & rug-pull test
just eval-protocols

# REAL-WORLD TEST D: Live 1.2B SLM autonomously fixing a real Rust bug over a real stdio MCP subprocess
just eval-mcp-agent

# REAL-WORLD TEST E: Online Metric-Learning Alignment on unseen org jargon (500 tools)
just eval-online

# REAL-WORLD TEST F & G: Sandboxed `lattice.exec` Code-Mode VM (offline security + live 1.2B SLM single-turn)
just eval-codemode
just eval-codemode-live

# REAL-WORLD TEST H: Live Python 3 ctypes C-ABI & cross-session state persistence against `libtool_lattice.so`
just eval-ffi

# REAL-WORLD TEST I & J: Embedder comparison (`SubwordHash` vs `SemanticConcept`) & live 1.2B SLM zero-overlap paraphrases
just eval-embedders
just eval-live-paraphrase

# REAL-WORLD TEST K, L, M & N: MiniScope multi-agent delegation, progressive SKILL.md, live MCP+REST daemon & live 1.2B SLM
just eval-delegation
just eval-skills
just eval-server
just eval-live-v006

# REAL-WORLD TEST O, P & Q: Declarative federation (`tool-lattice.json`), live 1.2B SLM cross-protocol agent & live Node.js WASM host
just eval-federation
just eval-live-v007
just eval-wasm

# REAL-WORLD TEST R, S, T & U: HITL `Ask` approvals, Markov speculative prefetch, live OTLP traces & live 1.2B SLM end-to-end
just eval-approvals
just eval-prefetch
just eval-telemetry
just eval-live-v008

# Run standalone MCP `2025-03-26` Streamable HTTP + REST router daemon (`--config tool-lattice.json` or inline flags)
just serve 127.0.0.1:8787 . 500
./tool-lattice/target/release/tool-lattice serve --config tool-lattice.json --audit-log audit.jsonl

# Cross-compile all 23 core modules + WASM Edge ABI to `361.7 KB` `wasm32-unknown-unknown` & `411 KB` `wasm32-wasip2`
just build-wasm

# Run individual offline benchmark suites
just ablate 500
just scale
just security
```

**Sample output from `just demo` (4K SLM out of 500 tools):**
```text
Selected 4 tools (244 compact tokens vs 588 verbose JSON tokens; 2 tools blocked by logic)

TOOLS (compact grammar; call by exact id):
github.authenticate(scope?:str="repo")->AuthSession # Authenticate GitHub OAuth session token ... [PRE:env:network]
git.commit(message:str)->CommitSha # Stage and commit local repository changes ... [PRE:env:git_repo]
git.push(remote?:str="origin",branch?:str)->PushStatus # Push committed local git branch ... [PRE:git:committed,auth:github]
github.create_pr(repo:str,title:str,head:str,base?:str="main")->PullRequest # Open a new GitHub pull request ... [PRE:auth:github,git:branch_pushed] [NOT:search existing issues; review pull request]
PREREQUISITE ORDER:
  github.authenticate -> git.commit -> git.push -> github.create_pr
```

### Embedding in a Rust Agent Harness

```rust
use std::collections::BTreeMap;
use std::sync::Arc;
use tool_lattice::harness::ToolLattice;
use tool_lattice::scheduler::ToolCallRequest;
use tool_lattice::types::{
    ContextBudget, JsonValue, ParamSpec, ParamType, SecurityLabel,
    ToolAnnotations, ToolDescriptor, ToolSource, WorldState,
};

fn main() -> tool_lattice::error::Result<()> {
    let mut lattice = ToolLattice::new("/workspace");

    // 1. Register through 3-stage MCP-Guard scanner + ETDI SHA-256 pinning
    let read_file = ToolDescriptor::new(
        "fs",
        "read_file",
        "1.0.0",
        "Read local workspace source file",
        vec![ParamSpec::required("path", ParamType::Path { absolute_only: true }, "File path")],
        "Text",
        ToolAnnotations::read_only_local(),
        ToolSource::Native,
    )
    .with_effects(&["file:loaded"], &[]);

    lattice.register_tool(read_file)?;
    lattice.start_session("You are a precision coding agent.", &["fs.read_file"]);

    // 2. Plan a Goldilocks working set + KV-cache-stable prompt (SLM-4K or LLM-128K)
    let mut world = WorldState::new().with_predicates(&["env:git_repo"]);
    let plan = lattice.plan_turn(
        "Read src/lib.rs from workspace",
        &world,
        ContextBudget::slm_4k(),
        None,
    )?;
    println!("{}", plan.rendered_tools_compact);

    // 3. Execute safely: Canonicalize -> Monotonic Policy -> IFC Lattice -> RwLock Scheduler
    let mut args = BTreeMap::new();
    args.insert("path".into(), JsonValue::Str("./src/lib.rs".into()));
    let req = ToolCallRequest {
        call_id: "c1".into(),
        tool_id: "fs.read_file".into(),
        args,
    };

    let _report = lattice.execute_calls(
        &[req],
        SecurityLabel::TRUSTED_PUBLIC,
        &mut world,
        4_000,
        Arc::new(|r: &ToolCallRequest| Ok(JsonValue::Str(format!("ok: {:?}", r.args)))),
    )?;
    Ok(())
}
```

_For complete mathematical proofs and system internals, see [`docs/MATHEMATICS.md`](tool-lattice/docs/MATHEMATICS.md) and [`docs/ARCHITECTURE.md`](tool-lattice/docs/ARCHITECTURE.md)._

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Repository Map & Research Corpus

This repository houses **both** the Rust implementation (`tool-lattice/`) and the complete empirical research archive that inspired it:

| Path | Contents |
| :--- | :--- |
| [`CHANGELOG.md`](CHANGELOG.md) | Chronological release notes (`v0.0.1` → `v0.0.8`) & Round 1 → 13 scientific findings |
| [`justfile`](justfile) | Forge + Just task runner for lint, fast tests, offline benchmarks, and live SLM/OS evals |
| [`RESEARCH.md`](RESEARCH.md) | Master comparative synthesis across **10+ AI agents, 27+ OSS projects, 39 papers, and 25 engineering blogs** |
| [`notes/01_frontier_harnesses.md`](notes/01_frontier_harnesses.md) | Deep dive: Claude Code, OpenAI Codex (`codex-rs`), DeepSeek Harness (`dsh`) + V3.2 |
| [`notes/02_oss_coding_agents.md`](notes/02_oss_coding_agents.md) | Deep dive: OpenCode, Crush (`fantasy`), Pi, Oh My Pi (`hashline`, `WireTools`) |
| [`notes/03_emerging_agents.md`](notes/03_emerging_agents.md) | Deep dive: Hermes Agent, HKUDS & Obot Nanobot, Mercury Agent & dLLMs, Prime Agent & `verifiers` |
| [`notes/04_oss_tool_ecosystem.md`](notes/04_oss_tool_ecosystem.md) | Survey of 27+ OSS protocols, gateways, SDKs, auth brokers, and microVM sandboxes |
| [`notes/05_research_papers.md`](notes/05_research_papers.md) | Literature review of 39 academic papers & benchmarks (2023–2026) |
| [`notes/06_engineering_blogs.md`](notes/06_engineering_blogs.md) | Synthesis of 25 frontier production engineering articles & benchmarks |
| [`tool-lattice/`](tool-lattice/) | Pure-Rust `tool-lattice` library, CLI benchmark runner, OOD stress tests, C-ABI/WASM headers, and technical docs ([crate README](tool-lattice/README.md)) |
| [`tool-lattice/assets/`](tool-lattice/assets/) | Official `ToolLattice` brand kit: studio emblem ([`logo.png`](tool-lattice/assets/logo.png)), pure-vector SVG mark ([`logo.svg`](tool-lattice/assets/logo.svg)), and GitHub banner ([`banner.svg`](tool-lattice/assets/banner.svg)) |
| [`tool-lattice/docs/ARCHITECTURE.md`](tool-lattice/docs/ARCHITECTURE.md) | 6-layer architecture, Two-Plane KV-Cache wire spec, and complete `v0.0.8` module map |
| [`tool-lattice/docs/MATHEMATICS.md`](tool-lattice/docs/MATHEMATICS.md) | 12 formal mathematical sections: submodular coverage bounds, lattices, approvals, prefetch coherence, and complexity analysis |
| [`tool-lattice/docs/EXPERIMENT_LOG.md`](tool-lattice/docs/EXPERIMENT_LOG.md) | Full Round 1 → Round 13 ablation logs, live 1.2B SLM studies, disproved hypotheses, and latency sweeps |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- ROADMAP -->
## Roadmap

- [x] **v0.0.1 — Research Corpus & Pure-Rust Mathematical Core**
  - [x] 6-track landscape survey across 10+ agents, 27+ OSS projects, 39 papers, and 25 blogs
  - [x] Zero-dependency 6-layer Rust engine (`Registry`, `HybridIndex`, `LogicLattice`, `Goldilocks`, `Compiler`, `Wire`, `Security`, `Scheduler`, `Harness`)
  - [x] 5-round scientific ablation reaching **100% recall / 98.1% precision / 98.9% F1 / 0% trap leakage / 100% 4K–128K parity / 100% KV-cache hit rate / 10/10 attacks blocked**
  - [x] 28 unit + OOD/2,500-tool stress tests passing with zero Clippy warnings
- [x] **v0.0.2 — Live Model-in-the-Loop Evaluation, Ready-Frontier Gating & Forge/Just Workflow**
  - [x] Zero-dependency HTTP/1.1 + RFC 8259/lenient JSON harness (`eval-live`, `eval-workspace`)
  - [x] Dynamic Ready-Frontier Prerequisite Gating (`F*(S*, W)`), opaque locked-step banners, Universal Polyglot Call Parser, unambiguous bare-name resolution, and safety-stratified canonicalization
  - [x] Live 1.2B SLM head-to-head reaching **100% Done / 100% Turn-1 / 373 avg tokens / 1.21s** (`ToolLattice-Native`) and **87.5% Done / 87.5% Turn-1** (`ToolLattice-TSCG`), plus real OS filesystem/`rustc`/`.env`/`MCPTox` verification
  - [x] Migrated build & test toolchain to **`forge` + `justfile`** (35/35 tests passing, 0 warnings)
- [x] **v0.0.3 — Live MCP & UTCP Transport Adapters**
  - [x] Native zero-dependency `stdio` + stateless Streamable HTTP (JSON & SSE) MCP `2025-03-26` client feeding live servers straight through `MCP-Guard` + `ETDI` SHA-256 rug-pull pinning + `Goldilocks`
  - [x] Proxy-free UTCP direct HTTP/CLI manifest loader & executor (`1.50×` faster P50 than MCP HTTP SSE)
  - [x] Verified 4-turn autonomous live 1.2B SLM Rust bug-fix loop over real OS `stdio` MCP pipes (`43/43` tests passing, 0 warnings)
- [x] **v0.0.4 — Online Metric-Learning Alignment, Sandboxed `lattice.exec` Code-Mode & C-ABI FFI**
  - [x] Online metric-learning alignment (`OnlineToolAligner`) lifting unseen org-jargon F1 from `12.5% → 100.0%` in 1 trace with `0.0 pp` catastrophic forgetting + JSON persistence
  - [x] Sandboxed IFC-tracked `lattice.exec` Code-Mode VM (`97.1%–98.8%` tokens stripped, `3.91×` parallel speedup, `4/4` attacks blocked, verified live single-turn on 1.2B SLM)
  - [x] Panic-safe C-ABI FFI (`libtool_lattice.so`, C99 header `include/tool_lattice.h`, verified live from Python 3 `ctypes` in `0.152 ms`)
- [x] **v0.0.5 — Pluggable Semantic/Neural Embedders, Confidence-Scaled Fusion, Unified Persistence & WASM32/WASI P2**
  - [x] Confidence-Scaled Adaptive Hybrid Fusion reaching **100.0% / 100.0% / 100.0% / 0.0%** on the 18-scenario 500-tool offline suite
  - [x] Pluggable 256-D `SemanticConceptEmbedder` (**100.0% (6/6)** live 1.2B SLM completion on zero-overlap human paraphrases vs. `50.0%` `NaiveTopK`) + cached `OllamaNeuralEmbedder` + dynamic-dim `OnlineToolAligner`
  - [x] Unified `OnlineToolAligner` + `ToolTransitionGraph` JSON state persistence across Rust & Python `ctypes` C-ABI
  - [x] Zero-warning cross-compilation of all 17 core modules to **`87 KB` `wasm32-unknown-unknown`** and **`312 KB` `wasm32-wasip2`**
- [x] **v0.0.6 — Multi-Agent `MiniScope` Delegation, Progressive `SKILL.md` Disclosure & Standalone MCP/HTTP Router Daemon**
  - [x] Role-scoped sub-harness delegation (`Parent → Child` exact capability meet $P \sqcap R$ with bottom sentinel `none:none`, `5/5` attacks blocked, `97.6%–99.8%` surface pruning, cross-agent `$child_` IFC taint conservation, and verified-only learning merge-back)
  - [x] Zero-trust progressive `SKILL.md` disclosure (`L0 → L1 → L2`, `99.95%` token reduction vs `DumpAll`, `0` idle skill tokens, `3/3` poisoned quarantined, `1/1` live disk tamper caught, Playbook-First Horn-clause gating)
  - [x] Standalone zero-dep `tool-lattice serve` gateway (`MCP 2025-03-26` Streamable HTTP exposing ONLY 4 KV-stable bridge meta-tools + REST control-plane API, `2.1 ms` P50, verified live end-to-end with 1.2B SLM in `eval-live-v006`)
- [x] **v0.0.7 — Declarative Multi-Backend Federation, Live Edge WASM (Node/Bun) & Hash-Chained JSONL Audit Log**
  - [x] Declarative `tool-lattice.json` federation connecting live external MCP `stdio`, MCP `2025-03-26` Streamable HTTP SSE, Proxy-Free UTCP, `SKILL.md` directories, and frozen monotonic policies inside `tool-lattice serve` (`4.28 ms` bootstrap, live `POST /v1/federation/resync` rug-pull revocation, verified live with 1.2B SLM spanning MCP `stdio` + UTCP Direct in `452` tokens)
  - [x] Live executable zero-dep WebAssembly Edge ABI (`360.6 KB` `tool_lattice.wasm` + TypeScript `.d.ts`), verified live in Node.js (`3.97 ms`) and Bun (`2.57 ms`) via pure `WebAssembly.instantiate`
  - [x] Cryptographic SHA-256 hash-chained JSONL `AuditLog` (`GET /v1/audit` + real-time disk `--audit-log` streaming + tamper verification)
- [x] **v0.0.8 — Cryptographic HITL `Ask` Approvals, Markov Speculative Prefetch & Zero-Dep OTLP/JSON Exporter**
  - [x] Single-use argument-pinned cryptographic `ApprovalStore` (`HTTP 202` pause/resume, `3/3` parameter-swap/replay/`Deny > Ask` blocks, full SHA-256 audit chain)
  - [x] Markov-driven speculative read-only prefetch cache (`6-point` safety gate, `4/4` unsafe tool classes blocked, **`5,095×` faster cache-hit I/O**, `0` stale reads via `write_epoch`)
  - [x] Zero-dependency OpenTelemetry OTLP/HTTP JSON trace exporter (`POST /v1/traces` verified against live collector, verified end-to-end with live 1.2B SLM in `eval-live-v008`)
- [ ] **v0.0.9 — Real-World Cross-Model Validation Matrix (SLM vs. Mid-Size vs. Frontier), Interactive TUI/Web Inspector & Persistent State Daemon**
  - [ ] Side-by-side real-world benchmark across multiple model sizes (1.2B, 3B–8B, 32B+/frontier) proving model-size invariance on the exact same `ToolLattice` harness
  - [ ] Zero-dependency live web inspector UI served directly on `GET /` of `tool-lattice serve` (live working-set visualizer, approval queue click-to-approve, audit hash-chain verifier, and token-savings telemetry)

See the [open issues](https://github.com/aswin402/tool-lattice/issues) for a full list of proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- CONTRIBUTING -->
## Contributing

Contributions, mathematical critiques, new real-world benchmark suites, and live model evaluations are warmly welcome!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingImprovement`)
3. Add unit/benchmark tests and log empirical before-vs-after numbers in `tool-lattice/docs/EXPERIMENT_LOG.md`
4. Verify `just lint` and `just test` (0 Clippy warnings, all tests green)
5. Commit your Changes (`git commit -m 'feat: add AmazingImprovement'`)
6. Push to the Branch (`git push origin feature/AmazingImprovement`)
7. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Top Contributors

<a href="https://github.com/aswin402/tool-lattice/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=aswin402/tool-lattice" alt="contrib.rocks image" />
</a>

---

<!-- LICENSE -->
## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- CONTACT -->
## Contact

**Aswin** — [@aswin402](https://github.com/aswin402)

Project Link: [https://github.com/aswin402/tool-lattice](https://github.com/aswin402/tool-lattice)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

`ToolLattice` builds on ideas, empirical findings, and inspirations from across the open-source AI agent and academic research communities:

* **Agent Harnesses Studied:** Claude Code (Anthropic), OpenAI Codex (`openai/codex`), DeepSeek Harness & V3.2 (`deepseek-ai/deepseek-harness`), OpenCode (`anomalyco/opencode`), Crush (`charmbracelet/crush`), Pi (`badlogic/pi-mono`), Oh My Pi (`can1357/oh-my-pi`), Hermes Agent (`NousResearch/hermes-agent`), Nanobot (`HKUDS/nanobot` & `obot-platform/nanobot`), Mercury Agent (`cosmicstack-labs/mercury-agent`), and Prime Agent (`PrimeIntellect-ai/prime-agent` & `verifiers`).
* **Academic Inspirations:** Nemhauser–Wolsey (1978) & Leskovec et al. (2007) submodular optimization; `ToolSandbox`, `ScaleMCP`, `MCP-Zero`, `ToolScope`, `Tool Attention`, `TSCG`, `ToolNet`, `CaMeL`, `Progent`, `FIDES`, `MiniScope`, `ETDI`, and `MCP-Guard`.
* **Production Engineering Essays:** Anthropic Engineering, Manus Engineering, OpenAI Engineering, Cloudflare Code Mode, Cursor, Stripe, Vercel, Block/Goose, Mario Zechner, Armin Ronacher, Simon Willison, and Philipp Schmid.
* **README Structure:** Adapted from [othneildrew/Best-README-Template](https://github.com/othneildrew/Best-README-Template).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[version-shield]: https://img.shields.io/badge/version-v0.0.8-blue.svg?style=for-the-badge
[changelog-url]: https://github.com/aswin402/tool-lattice/blob/main/CHANGELOG.md
[rust-shield]: https://img.shields.io/badge/Rust-2021-orange.svg?style=for-the-badge&logo=rust&logoColor=white
[rust-url]: https://www.rust-lang.org/
[zerodeps-shield]: https://img.shields.io/badge/Dependencies-0%20External%20Crates-brightgreen.svg?style=for-the-badge
[wasm-shield]: https://img.shields.io/badge/WASM32-362_KB_Live-654FF0.svg?style=for-the-badge&logo=webassembly&logoColor=white
[cargo-url]: https://github.com/aswin402/tool-lattice/blob/main/tool-lattice/Cargo.toml
[justfile-url]: https://github.com/aswin402/tool-lattice/blob/main/justfile
[tests-shield]: https://img.shields.io/badge/Tests-60%2F60%20Passing-success.svg?style=for-the-badge
[tests-url]: https://github.com/aswin402/tool-lattice/tree/main/tool-lattice/tests
[contributors-shield]: https://img.shields.io/github/contributors/aswin402/tool-lattice.svg?style=for-the-badge
[contributors-url]: https://github.com/aswin402/tool-lattice/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/aswin402/tool-lattice.svg?style=for-the-badge
[forks-url]: https://github.com/aswin402/tool-lattice/network/members
[stars-shield]: https://img.shields.io/github/stars/aswin402/tool-lattice.svg?style=for-the-badge
[stars-url]: https://github.com/aswin402/tool-lattice/stargazers
[issues-shield]: https://img.shields.io/github/issues/aswin402/tool-lattice.svg?style=for-the-badge
[issues-url]: https://github.com/aswin402/tool-lattice/issues
[license-shield]: https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge
[license-url]: https://github.com/aswin402/tool-lattice/blob/main/LICENSE
[Rust-badge]: https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white
[Forge-badge]: https://img.shields.io/badge/Forge-F74C00?style=for-the-badge&logo=rust&logoColor=white
[Just-badge]: https://img.shields.io/badge/Just-Task_Runner-4A5568?style=for-the-badge
[ZeroDeps-badge]: https://img.shields.io/badge/Zero_Dependencies-Pure_std-2EA043?style=for-the-badge
[Mermaid-badge]: https://img.shields.io/badge/Mermaid-FF3670?style=for-the-badge&logo=mermaid&logoColor=white
[mermaid-url]: https://mermaid.js.org/
