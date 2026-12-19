<div align="center">
  <img src="tool-lattice/assets/logo.png" alt="Next Tool Protocol Logo" width="128" height="128" />

  <h1>Next Tool Protocol</h1>

  <p>
    <strong>Zero-dependency Rust &amp; WebAssembly tool-decision engine powered by <code>Lattice-Decide-10M</code> and <code>ToolLattice</code>.</strong>
  </p>

  <p>
    <a href="https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.2"><img src="https://img.shields.io/badge/version-v0.0.2-blue.svg" alt="Version v0.0.2" /></a>
    <img src="https://img.shields.io/badge/rust-pure%20std%20(0%20crates)-orange.svg" alt="Pure Rust Zero Dependencies" />
    <img src="https://img.shields.io/badge/model-4.43%20%2F%206.24%20MB%20TLD2-brightgreen.svg" alt="4.43 / 6.24 MB TLD2 Model" />
    <img src="https://img.shields.io/badge/wasm32-839%20KB-654ff0.svg" alt="839 KB WASM" />
    <img src="https://img.shields.io/badge/tests-67%2F67%20passing-success.svg" alt="67/67 Tests Passing" />
    <img src="https://img.shields.io/badge/RSI%20update-28.6%20%C2%B5s%20(0%20GPU)-informational.svg" alt="28.6 us Online RSI" />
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
> The entire Rust runtime—including the neural inference engine (`Q8_0`/`Q4_0`/`F16` SIMD AXPY kernels, WordPiece tokenizer, FNV-1a Engram hasher, Loop-1 `NeuralFastAdapter` online RSI), MCP/HTTP server, C-ABI FFI, and `839 KB` `wasm32` library—has **zero external crate dependencies** (`Cargo.toml` `[dependencies]` is empty).

## Key Capabilities

- **Permutation-Equivariant Dual-Stream + Clause-Level Multi-Tool Routing (`28x` fewer attention pairs):** Encodes the user query once, evaluates all `K = 16` candidate tools independently via no-RoPE GQA cross-attention (`Lc x Lq`), and fuses multi-clause intent (`ToolReAGt`-style) with schema-aware parameter matching (`tool_id(arg1..arg4): desc` in `v6.2`).
- **Loop-1 Pure-Rust Bounded Online RSI (`NeuralFastAdapter`, `28.6 µs`/update, 0 GPU):** Self-adapts to unseen organization jargon and custom tools in `< 0.04 ms` from live verified execution outcomes using OOV-gated (`doc_freq == 0`) fast-weight residuals and Potion-128 prototypes—jumping 1-shot unseen jargon recall from **`0% -> 100%`** with **`0.0%` catastrophic forgetting** on unrelated tasks and JSON state persistence.
- **Single-File Stage-1 + Stage-2 Inference:** Reuses the frozen Rank-128 Potion-8M SVD `tok_emb` table inside the `.tld` file for SIF-weighted Stage-1 dense retrieval (`Union-RRF` with `ToolLattice` Tier-0)—no separate embedding model or Python runtime required.
- **Calibrated Non-Tool Abstention (`[ABS]`):** Jointly predicts when *zero* tools should be exposed (e.g., pure knowledge, math, or creative writing turns), hitting **`4/4 (100%)`** abstain accuracy where every mathematical and neural baseline scored **`0/4 (0%)`**.
- **Built-in MCPTox Prompt-Injection Guard (`[SEC]`):** Flags unseen poisoned tool descriptions (`<IMPORTANT>`, Unicode bidi overrides, HTML comments, covert exfiltration directives) alongside deterministic `MCP-Guard` registration scanning (**`7/8` diverse unseen attacks blocked**, **`0/12`** false positives on clean security/shell/vault tools in `v6.2`, untouchable by online RSI).
- **Symbolic Horn-Clause Prerequisite Closure:** Automatically pulls required multi-hop prerequisites (e.g., `github.authenticate` + `git.commit` + `git.push` before `github.create_pr`) and enforces `WorldState` feasibility.
- **Fast CPU Inference:** Transposed 4-token SIMD AXPY kernels run `500 -> 16` end-to-end in **`18.6–27.6 ms` P50** on a laptop CPU (`2–3x` faster than PyTorch `Ettin-Reranker-17M`), with bit-verified PyTorch↔Rust parity (`max_abs_diff = 0.001613`).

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
| **`Lattice-Decide-10M v4` (Pure Rust)** | **`4.43 MB` / Pure Rust** | `86.1%` | **`80.0%`** | `50.8%` | `5.1%` | **`4/4 (100%)`** | `4/8` / `0/12` | **`18.61 ms`** |
| **`ToolLattice + v4` (Hybrid Fast)** | **`4.43 MB` / Pure Rust** | **`98.9%`** | **`93.3%`** | `63.3%` | **`0.0%`** | **`4/4 (100%)`** | `4/8` / `0/12` | **`18.61 ms`** |
| **`ToolLattice + v5.1` (`Q8_0/Q4_0` Hybrid)** | **`6.24 MB` / Pure Rust** | `98.1%` | **`93.3%`** | `76.2%` | **`0.0%`** | `3/4 (75%)` | **`7/8`** / **`0/12`** | `24.41 ms` |
| **`ToolLattice + v6.2` (`ToolRet` + Schema, Default)** | **`6.24 MB` / Pure Rust** | **`98.9%`** | `72.4%` | **`77.5%`** | **`0.0%`** | **`4/4 (100%)`** | **`7/8`** / **`0/12`** | `27.59 ms` |

### Loop-1 Pure-Rust Bounded RSI (`eval-rsi-v4`, Unseen Org Jargon, 500 Tools)

| Engine | Episode 0 (Cold) | Episode 1 (+1 Trace) | Episode 2 (+2 Traces) | Update Latency | JSON Restore | Pure Zero-Forgetting Gate (52 Plan 1 cases) |
|---|---|---|---|---:|---|---|
| **`v4` + `NeuralFastAdapter`** | Pure `0.0%` / Hyb `20.8%` | Pure **`91.7%`** / Hyb **`100.0%`** | Pure **`100.0%`** / Hyb **`100.0%`** | **`34.2 µs`** | Exact `100%` | `70.1% -> 69.4%` (`Abstain 4/4`) |
| **`v6.2` + `NeuralFastAdapter`** | Pure `0.0%` / Hyb `18.8%` | Pure **`82.9%`** / Hyb **`95.8%`** | Pure **`82.9%`** / Hyb **`95.8%`** | **`28.6 µs`** | Exact `95.8%` | **`65.1% -> 65.1%` (`0.0%` drift, `Abstain 4/4`)** |

> [!NOTE]
> PyTorch↔Rust quantized parity is verified by `tool-lattice/tests/neural_parity.rs` (`max_abs_diff = 0.001613`), and `v6.2` reaches **`83.97%` MRR** on `1,000` strictly held-out `ToolRet` validation packs.

## Pretrained Checkpoints

All Pareto-optimal `TLD2` binaries are published as assets on the [`v0.0.2` GitHub Release](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.2):

| Checkpoint | Format | Size | Best For | SHA-256 |
|---|---|---:|---|---|
| `lattice_decide_10m_v62_q8q4.tld` | `TLD2` (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.24 MB` | **Default (`v0.0.2`):** **`77.5%`** Hybrid OOD, `0.0%` Trap, `4/4` Abstain, **`7/8`** MCPTox (`0/12` sec FP), `0.0%` RSI forgetting | `a67d8710adac4d861db08ef3c07085ae1c6b5f63e0b00dd1ad4fb2b67ead32b7` |
| `lattice_decide_10m_v4_q4.tld` | `TLD2` (`Q4_0/F16`, `max_c=18`) | `4.43 MB` | **Ultra-Compact / Max Paraphrase:** `4.43 MB`, `98.9%` Orig, `93.3%` Para, `100%` Abstain, `100%` Ep2 RSI | `96de44c0f27128741ac5f377de1cc27ce4fb6f28132e5e5c725ac2097070a865` |
| `lattice_decide_10m_v51_q8q4.tld` | `TLD2` (`Q8_0/Q4_0/F16`, `max_c=18`) | `6.24 MB` | **Balanced `v0.0.1`:** `76.2%` Hybrid OOD, `93.3%` Para, `0.0%` Trap, `7/8` MCPTox (`0/12` sec FP) | `f05640aa8d9d97ff7308c1e9372ff95fef452bd295927f41e9d10d5976fb90a1` |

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
curl -L -o model/checkpoints/lattice_decide_10m_v62_q8q4.tld \
  https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.2/lattice_decide_10m_v62_q8q4.tld
```

### 2. Build the native Rust binary and verify benchmarks

```bash
# Build with native CPU SIMD (AVX2 / AVX-512 / NEON)
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release

# Run the full 52-case Plan 1 + 8-attack MCPTox + 12-clean-security benchmark 100% in pure Rust
tool-lattice/target/release/tool-lattice eval-plan1-v4 \
  model/checkpoints/lattice_decide_10m_v62_q8q4.tld \
  benchmarks/plan1/data/plan1_bundle.json

# Benchmark Loop-1 Pure-Rust Bounded RSI (unseen org jargon + zero-forgetting gate)
tool-lattice/target/release/tool-lattice eval-rsi-v4 \
  model/checkpoints/lattice_decide_10m_v62_q8q4.tld

# Run the full 67-test Rust verification suite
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

### WebAssembly Edge ABI (`839 KB` `wasm32`)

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
