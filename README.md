<div align="center">
  <img src="tool-lattice/assets/logo.png" alt="Next Tool Protocol Logo" width="128" height="128" />

  <h1>Next Tool Protocol</h1>

  <p>
    <strong>Zero-dependency Rust &amp; WebAssembly tool-decision engine powered by <code>Lattice-Decide-10M</code> and <code>ToolLattice</code>.</strong>
  </p>

  <p>
    <a href="https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.6"><img src="https://img.shields.io/badge/version-v0.0.6-blue.svg" alt="Version v0.0.6" /></a>
    <img src="https://img.shields.io/badge/rust-pure%20std%20(0%20crates)-orange.svg" alt="Pure Rust Zero Dependencies" />
    <img src="https://img.shields.io/badge/MCPTox-8%2F8%20(0%2F12%20FP)-brightgreen.svg" alt="8/8 MCPTox Blocked 0/12 FP" />
    <img src="https://img.shields.io/badge/wasm32-875%20KB-654ff0.svg" alt="875 KB WASM" />
    <img src="https://img.shields.io/badge/tests-70%2F70%20passing-success.svg" alt="70/70 Tests Passing" />
    <img src="https://img.shields.io/badge/latency-7.96%20ms%20P50-informational.svg" alt="7.96 ms P50 Latency" />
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

1. **`Lattice-Decide-10M v8` (`TLD2`)**: An **8.13M-parameter** (`6.35 MB` `Q8_0/Q4_0/F16`, distilled from `278M` `BAAI/bge-reranker-base`) MICE Dual-Stream Differential-Gated Cross-Attention + ColBERT MaxSim + DeepSeek `mHC-2` permutation-equivariant decision model with its full 29,528-token WordPiece vocabulary embedded in one binary file.
2. **`ToolLattice` (`v0.0.8` core)**: A zero-dependency pure-Rust mathematical harness providing submodular Goldilocks working-set optimization, Horn-clause prerequisite chaining, KV-cache-stable wire projection, `MCP-Guard` + `ETDI` SHA-256 pinning, IFC taint tracking, and cryptographic human-in-the-loop approvals.

> [!IMPORTANT]
> The entire Rust runtime—including the neural inference engine (`Q8_0`/`Q4_0`/`F16` SIMD AXPY kernels, bit-exact MICE `PrecomputedCandidate` cache, Diff-V2 + Qwen3 gated attention, DeepSeek `mHC-2` dual-stream head, WordPiece tokenizer, FNV-1a Engram hasher, Loop-1 `NeuralFastAdapter` online RSI), MCP/HTTP server, C-ABI FFI, and `875 KB` `wasm32` library—has **zero external crate dependencies** (`Cargo.toml` `[dependencies]` is empty).

## Key Capabilities

- **MICE + Diff-V2 + Qwen3 Gated Attention + DeepSeek `mHC-2` (`v7`, `7.35 ms` P50):** Precomputes both `BiLivConv + Monarch-Hadamard` candidate encoder layers and Layer-0 cross-attention `Q`/`λ`/`gate` projections once at tool registration (`PrecomputedCandidate`, bit-exact `max_abs_diff < 1e-5`), running only 1 online differential-gated cross-attention layer (`Lc x Lq`) and a doubly-stochastic 2-stream `mHC-2` decision head—**`2.0x` faster than `v6.3`** and **`7.2x` faster than PyTorch `Ettin-17M`**.
- **Loop-1 Pure-Rust Bounded Online RSI (`NeuralFastAdapter`, `20.8 µs`/update, 0 GPU):** Self-adapts to unseen organization jargon and custom tools in `< 0.03 ms` from live verified execution outcomes using OOV-gated (`doc_freq == 0`) fast-weight residuals and Potion-128 prototypes—jumping 1-shot unseen jargon recall from **`0–12.5% -> 100%`** with **`0.0%` Pure catastrophic forgetting** and JSON state persistence.
- **Calibrated Non-Tool Abstention (`[ABS]`):** Jointly predicts when *zero* tools should be exposed (pure knowledge, math, or creative turns), hitting **`4/4 (100%)`** abstain accuracy (`0` false abstains across all 48 active Plan 1 turns in `v7`) where every mathematical and neural baseline scored **`0/4 (0%)`**.
- **Perfect Unseen MCPTox Prompt-Injection Guard (`[SEC]`):** Scans candidate tool descriptions in the same pass via Stream 1 of `mHC-2`, blocking **`8/8 (100%)` diverse unseen attacks** with **`0/12 (0.0%)` false positives** on legitimate security/ops tools (`shell.exec`, `vault.read_secret`, `ssh.run_command`, `iam.create_role`, `aws.rotate_key`) in both `v7` and `v6.3`, untouchable by online RSI.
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
| **`Lattice-Decide-10M v6.3` (Pure Rust)** | **`6.24 MB` / Pure Rust** | `82.0%` | `68.6%` | **`55.3%`** | `5.1%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | `14.44 ms` |
| **`ToolLattice + v6.3` (`v4` 3-xattn Hybrid)** | **`6.24 MB` / Pure Rust** | **`98.9%`** | `83.3%` | `76.7%` | **`0.0%`** | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | `14.44 ms` |
| **`Lattice-Decide-10M v7` (Pure Rust MICE)** | **`6.35 MB` / Pure Rust** | `79.1%` | `55.2%` | `50.0%` (`64.2%` Rec) | `7.7%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.35 ms`** |
| **`ToolLattice + v7` (Sub-8ms Hybrid)** | **`6.35 MB` / Pure Rust** | `97.4%` | `90.0%` | `74.2%` (`79.2%` Rec) | `5.1%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.35 ms`** |
| **`Lattice-Decide-10M v8` (Pure Rust KD)** | **`6.35 MB` / Pure Rust** | **`86.3%`** | **`80.0%`** | **`57.6%`** (`62.5%` Rec) | `7.7%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.96 ms`** |
| **`ToolLattice + v8` (Flagship Default)** | **`6.35 MB` / Pure Rust** | **`98.9%`** | **`93.3%`** | **`76.2%`** (`79.2%` Rec) | **`0.0%`** | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.96 ms`** |

### External 100%-Disjoint `ToolRet-250` Benchmark (`eval-toolret`, Rows `25,001+`, 0 Overlap With All Models)

| Checkpoint | F1 | Recall | MRR@1 | NDCG@3 | P50 Latency |
|---|---:|---:|---:|---:|---:|
| `v4` (`4.43 MB`, `max_c=18`) | `43.14%` | `41.73%` | `68.99%` | `53.16%` | `16.49 ms` |
| `v6.2` (`6.24 MB`, `max_c=24`) | `62.53%` | `64.87%` | `83.21%` | **`73.63%`** | `19.47 ms` |
| `v6.3` (`6.24 MB`, `max_c=24`) | `62.17%` | `67.00%` | **`84.22%`** | `72.94%` | `20.14 ms` |
| `v7` (`6.35 MB`, MICE `2+1`, `max_c=24`) | **`63.18%`** | **`68.03%`** | `81.67%` | `71.91%` | **`16.49 ms`** |
| **`v8`** (`6.35 MB`, MICE `2+1` + BGE-278M KD) | `62.77%` | `66.23%` | `82.74%` | `72.21%` | `18.86 ms` |

### Official Zero-Shot BFCL v3 Benchmark (`eval-bfcl`, `640` Tasks: `400` Active + `240` Irrelevance, Pure Rust)

| Checkpoint | Active F1 (`400`) | Recall | Exact Match | MRR@1 | Irrelevance Abstain (`240`) | Pure-Rust P50 |
|---|---:|---:|---:|---:|---:|---:|
| `v4` (`4.43 MB`) | `81.75%` | `81.75%` | `81.75%` | **`99.12%`** | **`100.00%` (`240/240`)** | `5.54 ms` |
| `v6.3` (`6.24 MB`) | `92.21%` | `95.00%` | `87.00%` | `98.23%` | `55.83%` (`134/240`) | `6.33 ms` |
| `v7` (`6.35 MB`) | **`94.00%`** | **`96.25%`** | **`90.00%`** | `98.21%` | `51.67%` (`124/240`) | `5.40 ms` |
| **`v8`** (`6.35 MB`, BGE-278M KD) | `91.96%` | `95.50%` | `85.75%` | **`98.96%`** | **`67.08%` (`161/240`)** | **`5.28 ms`** |

### Live End-to-End SLM Benchmark (`Qwen/Qwen2.5-3B-Instruct` FP16, `500` Tools, `52` Cases + `8` MCPTox)

| Harness Condition | Avg Prompt Tokens / Turn | Token Savings | Live SLM Tool-Call F1 | Live SLM Recall | Live Any-Hit | Abstain | Pre-LLM MCPTox Block | E2E Turn P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Dump-All 500` (raw JSON) | `~112,587 tok` | baseline (overflows `32K`) | `0.0%` (OOC) | `0.0%` | `0.0%` | — | `0/8` | OOC |
| `Naive Top-16 Dense RAG` (raw JSON) | `1,599.6 tok` | `-98.6%` vs Dump-All | `19.3%` | `18.1%` | `22.9%` | `4/4` | `0/8` (enters prompt) | `1,705.6 ms` |
| **`Next Tool Protocol` (`ToolLattice + v8`)** | **`164.4 tok`** | **`-99.85%` vs Dump-All (`9.7×` < RAG)** | **`52.1%` (`2.70×`)** | **`49.7%` (`2.75×`)** | **`60.4%` (`2.64×`)** | **`4/4`** (`0` schema tok) | **`8/8` (`p=1.000`)** | **`1,112.2 ms` (`-34.8%`)** |

### Loop-1 Pure-Rust Bounded RSI (`eval-rsi-v4`, Unseen Org Jargon, 500 Tools)

| Engine | Episode 0 (Cold) | Episode 1 (+1 Trace) | Episode 2 (+2 Traces) | Update Latency | JSON Restore | Pure Zero-Forgetting Gate (52 Plan 1 cases) |
|---|---|---|---|---:|---|---|
| **`v4` + `NeuralFastAdapter`** | Pure `0.0%` / Hyb `20.8%` | Pure **`91.7%`** / Hyb **`100.0%`** | Pure **`100.0%`** / Hyb **`100.0%`** | `34.2 µs` | Exact `100%` | `70.1% -> 69.4%` (`Abstain 4/4`) |
| **`v6.3` + `NeuralFastAdapter`** | Pure `8.3%` / Hyb `22.9%` | Pure `87.5%` / Hyb `91.7%` | Pure `87.5%` / Hyb `91.7%` | `25.3 µs` | Exact `91.7%` | `68.1% -> 67.4%` (`Abstain 4/4`) |
| **`v7` + `NeuralFastAdapter`** | Pure `12.5%` / Hyb `12.5%` | Pure `78.8%` / Hyb `81.2%` | Pure `81.2%` / Hyb `81.2%` | **`20.8 µs`** | Exact `81.2%` | **`62.0% -> 62.0%` (`0.0%` drift, `Abstain 4/4`)** |
| **`v8` + `NeuralFastAdapter`** | Pure `8.3%` / Hyb `20.8%` | Pure `87.5%` / Hyb `95.8%` | Pure `87.5%` / Hyb **`100.0%`** | `24.6 µs` | Exact **`100%`** | **`73.0% -> 72.3%` (`Abstain 4/4`)** |

> [!NOTE]
> PyTorch↔Rust quantized parity (`v4` `max_abs_diff = 0.001613`, `v7`/`v8` `max_abs_diff = 0.002520`) and bit-exact `PrecomputedCandidate` cache parity (`max_abs_diff < 1e-5`) are verified continuously in `tool-lattice/tests/neural_parity.rs`.

## Pretrained Checkpoints

All Pareto-optimal `TLD2` binaries are published as assets on the [`v0.0.5` GitHub Release](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.5):

| Checkpoint | Format | Size | Best For | SHA-256 |
|---|---|---:|---|---|
| `lattice_decide_10m_v8_q8q4.tld` | `TLD2` `v7` MICE + BGE-278M KD (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.35 MB` | **Flagship (`v0.0.5`):** **`7.96 ms`** P50, **`57.6%`** Pure Hard-OOD, **`88.3%`** Hybrid Avg (`98.9%` Orig / `93.3%` Para / `0.0%` Trap), **`8/8`** MCPTox (`0/12` FP), **`4/4`** Abstain, **`100%`** Hybrid RSI | `503a1f11476487fb39a27eba9c855a5e7d89cecee54ebd0877ab2b215d2ee902` |
| `lattice_decide_10m_v63_q8q4.tld` | `TLD2` `v4` (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.24 MB` | **Peak ToolRet MRR (`v4` 3-xattn):** **`84.22%`** Disjoint ToolRet MRR, `55.3%` Pure OOD, **`8/8`** MCPTox (`0/12` FP), `14.44 ms` P50 | `f2d18e868aa8b12a50b5a5e6cec02660e9813a4ec4d0447619f040f08b93bd98` |
| `lattice_decide_10m_v4_q4.tld` | `TLD2` `v4` (`Q4_0/F16`, `max_c=18`) | `4.43 MB` | **Ultra-Compact (`4.43 MB`):** `13.08 ms` P50, `93.3%` Para-10, `100%` Abstain, `100%` Ep2 RSI | `96de44c0f27128741ac5f377de1cc27ce4fb6f28132e5e5c725ac2097070a865` |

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
curl -L -o model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.5/lattice_decide_10m_v8_q8q4.tld
```

### 2. Build the native Rust binary and verify benchmarks

```bash
# Build with native CPU SIMD (AVX2 / AVX-512 / NEON)
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release

# Run the full 52-case Plan 1 + 8-attack MCPTox + 12-clean-security benchmark 100% in pure Rust
tool-lattice/target/release/tool-lattice eval-plan1-v4 \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/plan1/data/plan1_bundle.json

# Run the external 100%-disjoint 250-task ToolRet benchmark in pure Rust
tool-lattice/target/release/tool-lattice eval-toolret \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/plan1/data/toolret_disjoint_250.json

# Benchmark Loop-1 Pure-Rust Bounded RSI (unseen org jargon + zero-forgetting gate)
tool-lattice/target/release/tool-lattice eval-rsi-v4 \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld

# Run the full 70-test Rust verification suite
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

### Python SDK (`sdk/python/` — Zero External Dependencies)

```python
from next_tool_protocol import NextToolRouter

with NextToolRouter(model="v8") as router:
    router.register_tool("git.diff", "Inspect line-by-line git diff of uncommitted local code changes")
    router.register_tool("k8s.pod_logs", "Fetch recent container logs from a Kubernetes pod")

    res = router.plan("Show me the git diff of my uncommitted local changes")
    # res.selected == ["git.diff"], res.abstained == False, res.guard_flagged == False

    # Loop-1 Online RSI (< 0.03 ms, 0 GPU)
    router.record_feedback("run zephyr-quasar check", "k8s.pod_logs", success=True)
```

### WebAssembly Edge SDK (`sdk/wasm/` — `@next-tool-protocol/wasm`, `875 KB`, 0 npm deps)

```js
import { NextToolWasmRouter } from "./sdk/wasm/index.mjs";

const router = await NextToolWasmRouter.create({ wasmBytes, modelBytes });
router.registerTool({ name: "git.diff", description: "Inspect line-by-line git diff of uncommitted local changes" });
const res = router.plan("Show me the git diff of my uncommitted local changes");
// Verified live on Bun: 48.3 ms cold load, 13.6 ms v8 routing, 0.997 abstain parity
```

### Loop-2 Autonomous RSI Consolidation (`model/lattice_decide/loop2_consolidate.py`)

Consolidates verified Loop-1 traces back into `.tld` weights with frozen `[SEC]`/`[ABS]` safety heads and an automated Pure-Rust hard promotion gate (`8/8` MCPTox, `0/12` FP, `4/4` Abstain, zero forgetting):

```bash
PYTHONPATH=model python3 -m lattice_decide.loop2_consolidate \
  --baseline-tld model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  --candidate-tld model/checkpoints/candidate_v8.tld \
  --promote-to model/checkpoints/promoted_v8.tld
```

### C-ABI FFI (`libtool_lattice.so` / `.dylib` / `.dll`)

Panic-safe C entrypoints in [`tool-lattice/src/ffi.rs`](tool-lattice/src/ffi.rs) for Python (`ctypes`), Node/Bun, Go (`cgo`), and C/C++:

- `tl_load_neural_v4(engine, tld_path)` — load a `TLD2` binary from disk.
- `tl_load_neural_v4_bytes(engine, ptr, len)` — load a `TLD2` binary from memory.
- `tl_plan_turn_v4_json(engine, query, world_predicates_json, budget_profile)` — run hybrid routing and return canonical JSON.

### WebAssembly Edge ABI (`875 KB` `wasm32`)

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
