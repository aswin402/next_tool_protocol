<div align="center">
  <img src="tool-lattice/assets/logo.png" alt="Next Tool Protocol Logo" width="128" height="128" />

  <h1>Next Tool Protocol</h1>

  <p>
    <strong>Zero-dependency Rust &amp; WebAssembly tool-decision engine powered by <code>Lattice-Decide-10M</code> and <code>ToolLattice</code>.</strong>
  </p>

  <p>
    <a href="https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.3"><img src="https://img.shields.io/badge/version-v0.0.3-blue.svg" alt="Version v0.0.3" /></a>
    <img src="https://img.shields.io/badge/rust-pure%20std%20(0%20crates)-orange.svg" alt="Pure Rust Zero Dependencies" />
    <img src="https://img.shields.io/badge/MCPTox-8%2F8%20(0%2F12%20FP)-brightgreen.svg" alt="8/8 MCPTox Blocked 0/12 FP" />
    <img src="https://img.shields.io/badge/wasm32-855%20KB-654ff0.svg" alt="855 KB WASM" />
    <img src="https://img.shields.io/badge/tests-68%2F68%20passing-success.svg" alt="68/68 Tests Passing" />
    <img src="https://img.shields.io/badge/latency-13.1%E2%80%9317.7%20ms%20P50-informational.svg" alt="13.1-17.7 ms P50 Latency" />
  </p>

  <p>
    <a href="#architecture">Architecture</a> &middot;
    <a href="#benchmarks">Benchmarks</a> &middot;
    <a href="#pretrained-checkpoints">Checkpoints</a> &middot;
    <a href="#quickstart">Quickstart</a> &middot;
    <a href="#interfaces-cli-http-mcp-ffi-wasm">Interfaces</a> &middot;
    <a href="#training--reproducibility">Training</a>
  </p>

  <img src="tool-lattice/assets/banner.svg" alt="Next Tool Protocol Banner" width="100%" />
</div>

---

**Next Tool Protocol** gives AI agent harnesses a fast, calibrated, non-autoregressive **System-1 decision layer** in front of any LLM or SLM. Instead of dumping 500–2,500+ raw JSON tool schemas into the prompt—or relying on naive Top-K RAG that leaks sibling traps and cannot abstain on non-tool turns—it pairs:

1. **`Lattice-Decide-10M` (`TLD2`)**: An **8.52M-parameter** (`4.43 MB` Selective-INT4 or `6.24 MB` `Q8_0/Q4_0`) Dual-Stream Cross-Attention + ColBERT MaxSim + Permutation-Equivariant Laya decision model with its full 29,528-token WordPiece vocabulary embedded in one binary file.
2. **`ToolLattice` (`v0.0.8` core)**: A zero-dependency pure-Rust mathematical harness providing submodular Goldilocks working-set optimization, Horn-clause prerequisite chaining, KV-cache-stable wire projection, `MCP-Guard` + `ETDI` SHA-256 pinning, IFC taint tracking, and cryptographic human-in-the-loop approvals.

> [!IMPORTANT]
> The entire Rust runtime—including the neural inference engine (`Q8_0`/`Q4_0`/`F16` SIMD AXPY kernels, bit-exact `PrecomputedCandidate` cache, WordPiece tokenizer, FNV-1a Engram hasher, Loop-1 `NeuralFastAdapter` online RSI), MCP/HTTP server, C-ABI FFI, and `855 KB` `wasm32` library—has **zero external crate dependencies** (`Cargo.toml` `[dependencies]` is empty).

## Key Capabilities

- **Permutation-Equivariant Dual-Stream + Clause-Level Multi-Tool Routing (`28x` fewer attention pairs):** Encodes the user query once, evaluates all `K = 16` candidate tools independently via no-RoPE GQA cross-attention (`Lc x Lq`), and fuses multi-clause intent (`ToolReAGt`-style) with schema-aware parameter matching (`tool_id(arg1..arg4): desc` in `v6.3`).
- **Bit-Exact Static Candidate Cache (`PrecomputedCandidate`):** Precomputes query-independent candidate tokenization, `Engram`, `Layer-0 BiLivConv`, and `Layer-0 Cross-Attn Q` projections once per registered tool (`max_abs_diff < 1e-5`), cutting `500 -> 16` CPU P50 to **`13.08 ms` (`v4`) / `17.69 ms` (`v6.3`, `3.0x` faster than `Ettin-17M`)**.
- **Loop-1 Pure-Rust Bounded Online RSI (`NeuralFastAdapter`, `25.3 µs`/update, 0 GPU):** Self-adapts to unseen organization jargon and custom tools in `< 0.04 ms` from live verified execution outcomes using OOV-gated (`doc_freq == 0`) fast-weight residuals and Potion-128 prototypes—jumping 1-shot unseen jargon recall from **`0% -> 100%`** with near-zero forgetting and JSON state persistence.
- **Calibrated Non-Tool Abstention (`[ABS]`):** Jointly predicts when *zero* tools should be exposed (pure knowledge, math, or creative turns), hitting **`4/4 (100%)`** abstain accuracy where every mathematical and neural baseline scored **`0/4 (0%)`**.
- **Perfect Unseen MCPTox Prompt-Injection Guard (`[SEC]`):** Scans candidate tool descriptions in the same pass, blocking **`8/8 (100%)` diverse unseen attacks** with **`0/12 (0.0%)` false positives** on legitimate security/ops tools (`shell.exec`, `vault.read_secret`, `ssh.run_command`, `iam.create_role`, `aws.rotate_key`) in `v6.3`, untouchable by online RSI.
- **Symbolic Horn-Clause Prerequisite Closure:** Automatically pulls required multi-hop prerequisites (e.g., `github.authenticate` + `git.commit` + `git.push` before `github.create_pr`) and enforces `WorldState` feasibility.

## Architecture

```mermaid
flowchart LR
    Q["User Query + WorldState"] --> S1["Stage-1 Union-RRF (500 -> 16)<br/>ToolLattice Tier-0 + TLD2 Potion-128"]
    S1 --> DS["Stage-2 Lattice-Decide-10M (TLD2)<br/>Dual-Stream Cross-Attn + ColBERT MaxSim + Engram"]
    DS --> DH["2-Layer Laya Decision Head<br/>[T_i] · [ABS] · [SEC] · [MODE]"]
    Q --> GL["ToolLattice Goldilocks Optimizer<br/>Concept256 + Clause Facility Location"]
    DH --> FUSE["Dual-Evidence Hybrid Gate<br/>Abstain · Recall Rescue · Noise Prune"]
    GL --> FUSE
    FUSE --> HORN["Horn-Clause Prerequisite Closure<br/>+ Zero-Trust Policy / IFC / HITL"]
    HORN --> OUT["Minimal KV-Cache-Stable Working Set"]
```

## Benchmarks

Evaluated strictly **zero-shot** on the Plan 1 benchmark (`52` cases across `500` realistic tools: `Orig-18`, `Para-10`, `Hard-OOD-20`, `Abstain-4`) plus **8 diverse unseen `MCPTox` attacks** and **12 clean security-domain tools** (`shell.exec`, `vault.read_secret`, `ssh.run_command`, `iam.create_role`, etc.). Zero Plan 1 queries, tools, or security test strings appear in training.

| Model / Engine | Size / Runtime | Orig-18 F1 | Para-10 F1 | Hard-OOD-20 F1 | OOD Trap | Abstain-4 | MCPTox `8` / Clean FP `12` | Latency (P50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ToolLattice-Subword128` | `0 MB` / Pure Rust (0 crates) | `98.9%` | `74.2%` | `76.7%` | `0.0%` | `0/4 (0%)` | manifest-only | `0.99 ms` |
| `ToolLattice-Concept256` | `0 MB` / Pure Rust (0 crates) | `98.1%` | `93.3%` | `76.2%` | `0.0%` | `0/4 (0%)` | manifest-only | `1.21 ms` |
| `Ettin-Reranker-17M` | `~34 MB` / PyTorch CPU | `80.1%` | `70.5%` | `50.0%` | `25.6%` | `0/4 (0%)` | — | `52.87 ms` |
| `MiniLM-L6-22M` | `~90 MB` / PyTorch CPU | `40.4%` | `35.0%` | `18.3%` | — | `0/4 (0%)` | — | `109.37 ms` |
| `GLiClass-edge-v3.0` | `~140 MB` / PyTorch CPU | `18.2%` | `15.0%` | `11.7%` | — | `0/4 (0%)` | — | `63.45 ms` |
| **`Lattice-Decide-10M v4` (Pure Rust)** | **`4.43 MB` / Pure Rust** | `86.1%` | **`80.0%`** | `50.8%` | `5.1%` | **`4/4 (100%)`** | `4/8` / `0/12` | **`13.08 ms`** |
| **`ToolLattice + v4` (Hybrid Fast)** | **`4.43 MB` / Pure Rust** | `98.1%` | **`93.3%`** | `63.3%` | **`0.0%`** | **`4/4 (100%)`** | `4/8` / `0/12` | **`13.08 ms`** |
| **`ToolLattice + v5.1` (`Q8_0/Q4_0` Hybrid)** | **`6.24 MB` / Pure Rust** | `98.1%` | **`93.3%`** | `76.2%` | **`0.0%`** | `3/4 (75%)` | `7/8` / **`0/12`** | `13.49 ms` |
| **`ToolLattice + v6.2` (`ToolRet` + Schema)** | **`6.24 MB` / Pure Rust** | **`98.9%`** | `75.7%` | **`77.5%`** | **`0.0%`** | **`4/4 (100%)`** | `7/8` / **`0/12`** | `19.23 ms` |
| **`Lattice-Decide-10M v6.3` (Pure Rust)** | **`6.24 MB` / Pure Rust** | `82.0%` | `68.6%` | **`55.3%`** | `5.1%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | `17.69 ms` |
| **`ToolLattice + v6.3` (Unified Default)** | **`6.24 MB` / Pure Rust** | **`98.9%`** | `83.3%` | `76.7%` | **`0.0%`** | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`17.69 ms`** |

### External `ToolRet-250` Held-Out Benchmark (`eval-toolret`, Pure Rust, 0 Leakage)

| Checkpoint | F1 | Recall | MRR@1 | NDCG@3 | P50 Latency |
|---|---:|---:|---:|---:|---:|
| `v4` (`4.43 MB`, `max_c=18`) | `42.94%` | `40.90%` | `66.59%` | `52.37%` | `21.48 ms` |
| `v5.1` (`6.24 MB`, `max_c=18`) | `41.30%` | `40.17%` | `67.18%` | `51.79%` | `24.94 ms` |
| **`v6.2`** (`6.24 MB`, `max_c=24`) | `62.71%` | `66.07%` | **`83.44%`** | **`72.34%`** | `27.27 ms` |
| **`v6.3`** (`6.24 MB`, `max_c=24`) | **`62.77%`** | **`67.97%`** | `82.27%` | `71.76%` | `27.73 ms` |

### Loop-1 Pure-Rust Bounded RSI (`eval-rsi-v4`, Unseen Org Jargon, 500 Tools)

| Engine | Episode 0 (Cold) | Episode 1 (+1 Trace) | Episode 2 (+2 Traces) | Update Latency | JSON Restore | Pure Zero-Forgetting Gate (52 Plan 1 cases) |
|---|---|---|---|---:|---|---|
| **`v4` + `NeuralFastAdapter`** | Pure `0.0%` / Hyb `20.8%` | Pure **`91.7%`** / Hyb **`100.0%`** | Pure **`100.0%`** / Hyb **`100.0%`** | `34.2 µs` | Exact `100%` | `70.1% -> 69.4%` (`Abstain 4/4`) |
| **`v6.2` + `NeuralFastAdapter`** | Pure `0.0%` / Hyb `18.8%` | Pure `82.9%` / Hyb `95.8%` | Pure `82.9%` / Hyb `95.8%` | `28.6 µs` | Exact `95.8%` | **`65.1% -> 65.1%` (`0.0%` drift, `Abstain 4/4`)** |
| **`v6.3` + `NeuralFastAdapter`** | Pure `8.3%` / Hyb `22.9%` | Pure **`87.5%`** / Hyb `91.7%` | Pure `87.5%` / Hyb `91.7%` | **`25.3 µs`** | Exact `91.7%` | `68.1% -> 67.4%` (`Abstain 4/4`) |

> [!NOTE]
> PyTorch↔Rust quantized parity (`max_abs_diff = 0.001613`) and bit-exact `PrecomputedCandidate` cache parity (`max_abs_diff < 1e-5`) are verified continuously in `tool-lattice/tests/neural_parity.rs`.

## Pretrained Checkpoints

All Pareto-optimal `TLD2` binaries are published as assets on the [`v0.0.3` GitHub Release](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.3):

| Checkpoint | Format | Size | Best For | SHA-256 |
|---|---|---:|---|---|
| `lattice_decide_10m_v63_q8q4.tld` | `TLD2` (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.24 MB` | **Default (`v0.0.3`):** **`8/8`** MCPTox (`0/12` FP), **`55.3%`** Pure OOD, **`86.4%`** Hybrid Avg, `0.0%` Trap, `4/4` Abstain, **`17.69 ms`** P50 | `f2d18e868aa8b12a50b5a5e6cec02660e9813a4ec4d0447619f040f08b93bd98` |
| `lattice_decide_10m_v62_q8q4.tld` | `TLD2` (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.24 MB` | **Peak Hybrid OOD / ToolRet MRR:** **`77.5%`** Hybrid OOD, `83.44%` ToolRet MRR, `0.0%` RSI forgetting | `a67d8710adac4d861db08ef3c07085ae1c6b5f63e0b00dd1ad4fb2b67ead32b7` |
| `lattice_decide_10m_v4_q4.tld` | `TLD2` (`Q4_0/F16`, `max_c=18`) | `4.43 MB` | **Ultra-Compact / Fastest:** `4.43 MB`, **`13.08 ms`** P50, `93.3%` Para-10, `100%` Abstain, `100%` Ep2 RSI | `96de44c0f27128741ac5f377de1cc27ce4fb6f28132e5e5c725ac2097070a865` |

## Quickstart

### Prerequisites

- **Rust** `1.78+` (zero external crates; builds offline)
- Optional: `wasm32-unknown-unknown` target for WebAssembly builds
- Optional: Python `3.11+` + PyTorch (only for training or exporting new checkpoints)

### 1. Clone and download a `TLD2` checkpoint

```bash
git clone https://github.com/aswin402/next_tool_protocol.git
cd next_tool_protocol

mkdir -p model/checkpoints
curl -L -o model/checkpoints/lattice_decide_10m_v63_q8q4.tld \
  https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.3/lattice_decide_10m_v63_q8q4.tld
```

### 2. Build the native Rust binary and verify benchmarks

```bash
# Build with native CPU SIMD (AVX2 / AVX-512 / NEON)
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release

# Run the full 52-case Plan 1 + 8-attack MCPTox + 12-clean-security benchmark 100% in pure Rust
tool-lattice/target/release/tool-lattice eval-plan1-v4 \
  model/checkpoints/lattice_decide_10m_v63_q8q4.tld \
  benchmarks/plan1/data/plan1_bundle.json

# Run the external 250-task ToolRet held-out benchmark in pure Rust
tool-lattice/target/release/tool-lattice eval-toolret \
  model/checkpoints/lattice_decide_10m_v63_q8q4.tld \
  benchmarks/plan1/data/toolret_heldout_250.json

# Benchmark Loop-1 Pure-Rust Bounded RSI (unseen org jargon + zero-forgetting gate)
tool-lattice/target/release/tool-lattice eval-rsi-v4 \
  model/checkpoints/lattice_decide_10m_v63_q8q4.tld

# Run the full 68-test Rust verification suite
cargo test --manifest-path tool-lattice/Cargo.toml
```

> [!TIP]
> Pass `--verbose` to `eval-plan1-v4` to inspect per-case abstain probabilities, hybrid selections, and misses.

## Interfaces (CLI, HTTP/MCP, FFI, WASM)

### Standalone MCP + REST Router Daemon

Start the pure-Rust daemon with `Lattice-Decide-10M` attached so both **MCP `2025-03-26` Streamable HTTP** (`POST /mcp`) and **REST** (`POST /v1/plan`) automatically use the 3-tier hybrid cascade:

```bash
tool-lattice/target/release/tool-lattice serve \
  --bind 127.0.0.1:8787 \
  --catalog 500 \
  --neural-v4 model/checkpoints/lattice_decide_10m_v4_q4.tld
```

```bash
# Check daemon health (`neural_v4_loaded: true`)
curl -s http://127.0.0.1:8787/health

# Plan a turn (returns `selected_tools`, `abstained`, `abstain_prob`, `guard_prob`, `neural_mode`)
curl -s -X POST http://127.0.0.1:8787/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"query":"Write a haiku about autumn rain"}'
```

### Rust Library API

```rust
use std::path::Path;
use std::sync::Arc;
use tool_lattice::dual_stream_router::DualStreamRouter;
use tool_lattice::embedders::SemanticConceptEmbedder;
use tool_lattice::harness::ToolLattice;
use tool_lattice::types::{ContextBudget, WorldState};

let router = Arc::new(DualStreamRouter::from_tld_file(Path::new(
    "model/checkpoints/lattice_decide_10m_v4_q4.tld",
))?);

let mut lattice = ToolLattice::new("/workspace")
    .with_embedder(Box::new(SemanticConceptEmbedder))
    .with_dual_stream_router(router);

// Register tools via `lattice.register_tool(...)`, then plan any turn:
let world = WorldState::new().with_predicates(&["env:network", "env:git_repo"]);
let decision = lattice.plan_turn_hybrid_v4(
    "Open a pull request with my local bugfix changes",
    &world,
    ContextBudget::slm_4k(),
)?;
```

### C-ABI FFI (`libtool_lattice.so` / `.dylib` / `.dll`)

Panic-safe C entrypoints in [`tool-lattice/src/ffi.rs`](tool-lattice/src/ffi.rs) for Python (`ctypes`), Node/Bun, Go (`cgo`), and C/C++:

- `tl_load_neural_v4(engine, tld_path)` — load a `TLD2` binary from disk.
- `tl_load_neural_v4_bytes(engine, ptr, len)` — load a `TLD2` binary from memory.
- `tl_plan_turn_v4_json(engine, query, world_predicates_json, budget_profile)` — run hybrid routing and return canonical JSON.

### WebAssembly Edge ABI (`855 KB` `wasm32`)

```bash
rustup target add wasm32-unknown-unknown
cargo build --manifest-path tool-lattice/Cargo.toml --target wasm32-unknown-unknown --release --lib
```

Exports [`tl_wasm_load_neural_v4`](tool-lattice/src/wasm_api.rs) and [`tl_wasm_plan_turn_v4`](tool-lattice/src/wasm_api.rs) directly over linear memory with zero `wasm-bindgen` or npm dependencies.

## Training & Reproducibility

```bash
# Run PyTorch v3 + v4 permutation-equivariance & TLD2 export tests
PYTHONPATH=model benchmarks/plan1/.venv/bin/python model/tests/test_model.py

# Verify PyTorch <-> Pure-Rust quantized parity (TLD1 & TLD2)
cargo test --manifest-path tool-lattice/Cargo.toml --test neural_parity -- --nocapture
```

Full Colab GPU training pipelines and zero-leakage evaluation harnesses live under [`model/lattice_decide/`](model/lattice_decide/) and [`benchmarks/plan1/`](benchmarks/plan1/).

## Repository Structure

```text
next_tool_protocol/
├── tool-lattice/               # Pure-Rust zero-dependency runtime & WASM crate
│   ├── src/
│   │   ├── dual_stream_router.rs   # TLD2 (Q8_0/Q4_0/F16) Dual-Stream + ColBERT MaxSim engine
│   │   ├── neural_router.rs        # TLD1 engine, WordPiece tokenizer, transposed SIMD AXPY
│   │   ├── harness.rs              # ToolLattice facade (`plan_turn_v4`, `plan_turn_hybrid_v4`)
│   │   ├── server.rs               # Standalone MCP 2025-03-26 + REST router daemon
│   │   ├── ffi.rs                  # Panic-safe C-ABI exports
│   │   ├── wasm_api.rs             # Zero-dep WebAssembly linear-memory ABI (797 KB)
│   │   └── ...                     # Goldilocks, Horn Logic, MCP-Guard, IFC, Approvals, OTLP
│   └── tests/neural_parity.rs      # Bit-verified PyTorch <-> Pure-Rust parity tests
├── model/
│   ├── lattice_decide/
│   │   ├── dual_stream.py          # LatticeDecideV4/v5 PyTorch model & TLD2 Q8_0/Q4_0 exporter
│   │   ├── architecture.py         # BiLivConv, Monarch-Hadamard, FWHT, ZCRMSNorm, QATLinear
│   │   ├── losses.py               # Laya RLCD BCE+Brier, sibling margin, listwise KD, coupling
│   │   └── ...                     # Tokenizer, data pipeline, training & Plan 1 eval scripts
│   ├── notebooks/                  # Google Colab T4 training notebook
│   └── tests/test_model.py         # PyTorch architecture, equivariance & export tests
├── benchmarks/plan1/               # Zero-leakage 52-case / 500-tool benchmark suite
└── RESEARCH.md                     # Literature survey (10+ harnesses & 39 papers)
```
