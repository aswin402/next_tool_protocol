<div align="center">
  <img src="tool-lattice/assets/logo.png" alt="Next Tool Protocol Logo" width="128" height="128" />

  <h1>Next Tool Protocol</h1>

  <p>
    <strong>A zero-dependency Rust &amp; WebAssembly System-1 tool-decision engine powered by <code>Lattice-Decide-10M v8</code> and <code>ToolLattice</code>.</strong>
  </p>

  <p>
    <a href="https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.6"><img src="https://img.shields.io/badge/release-v0.0.6-blue.svg" alt="Release v0.0.6" /></a>
    <img src="https://img.shields.io/badge/rust-pure%20std%20(0%20crates)-orange.svg" alt="Pure Rust Zero Dependencies" />
    <img src="https://img.shields.io/badge/model-8.13M%20params%20(6.35%20MB)-blueviolet.svg" alt="8.13M Params 6.35 MB" />
    <img src="https://img.shields.io/badge/latency-7.96%20ms%20P50-informational.svg" alt="7.96 ms P50 Latency" />
    <img src="https://img.shields.io/badge/MCPTox-8%2F8%20(0%2F12%20FP)-brightgreen.svg" alt="8/8 MCPTox Blocked 0/12 FP" />
    <img src="https://img.shields.io/badge/wasm32-875%20KB-654ff0.svg" alt="875 KB WASM" />
    <img src="https://img.shields.io/badge/tests-70%2F70%20passing-success.svg" alt="70/70 Tests Passing" />
  </p>

  <p>
    <a href="#what-we-built">What We Built</a> &middot;
    <a href="#architecture">Architecture</a> &middot;
    <a href="#benchmarks">Benchmarks</a> &middot;
    <a href="#pretrained-checkpoints">Checkpoints</a> &middot;
    <a href="#quickstart">Quickstart</a> &middot;
    <a href="#sdks--interfaces">SDKs &amp; Interfaces</a> &middot;
    <a href="#self-improvement-loop-1--loop-2-rsi">RSI</a>
  </p>

  <img src="tool-lattice/assets/banner.svg" alt="Next Tool Protocol Banner" width="100%" />
</div>

---

Modern AI agents break down when given hundreds of tools: dumping 500+ raw JSON schemas burns **112,000+ prompt tokens per turn**, degrades small and frontier LLM tool-call accuracy, leaks sibling traps, cannot abstain on plain knowledge turns, and exposes the model to tool-description prompt injections (`MCPTox`).

**Next Tool Protocol** solves this by placing a **6.35 MB, 8.13M-parameter non-autoregressive System-1 decision model** (`Lattice-Decide-10M v8`) and a **zero-dependency Rust symbolic harness** (`ToolLattice`) in front of any LLM or SLM. In **`7.96 ms` on CPU** (or **`15.5 ms` inside an `875 KB` WebAssembly module**), it narrows 500+ tools to the exact minimal working set, pulls required prerequisites, abstains with `0` schema tokens on non-tool turns, and blocks poisoned tools before the LLM ever sees them.

> [!IMPORTANT]
> The entire Rust runtime—neural inference engine (`Q8_0`/`Q4_0`/`F16` SIMD AXPY kernels, MICE `PrecomputedCandidate` cache, Diff-V2 + Qwen3 gated attention, DeepSeek `mHC-2` dual-stream head, WordPiece tokenizer, FNV-1a Engram hasher, Loop-1 `NeuralFastAdapter` online RSI), MCP `2025-03-26` HTTP/REST daemon, C-ABI FFI, and `875 KB` `wasm32` library—has **zero external crate dependencies** (`Cargo.toml` `[dependencies]` is empty).

## What We Built

Across six iterative releases (`v0.0.1` → `v0.0.6`), every architectural change was validated with controlled zero-leakage ablations and bit-exact PyTorch↔Rust parity checks:

1. **Custom `8.13M` System-1 Architecture (`dual_stream_v7` / `TLD2`, `6.35 MB`):**
   - **MICE Minimal-Interaction Candidate Encoder (`2` offline-cached pre-layers + `1` online cross-attention):** Precomputes both `BiLivConv + Monarch-Hadamard` candidate encoder layers plus Layer-0 cross-attention `Q`/`λ`/`gate` projections once at tool registration (`PrecomputedCandidate`, verified `< 1e-5` parity), cutting online candidate FLOPs by `~65%` and halving CPU latency (`14.44 ms` → **`7.35–7.96 ms` P50**).
   - **Differential Gated Attention (`Diff-V2` + `Qwen3` Post-SDPA Gate):** Subtracts adjacent attention head pairs (`even - λ·odd`) to cancel cross-tool noise, followed by an element-wise sigmoid gate (`diff * σ(W_g·x)`).
   - **DeepSeek `mHC-2` Doubly-Stochastic Dual-Stream Decision Head:** Closed-form `2×2` Birkhoff residual mixing (`[[p, 1-p], [1-p, p]]`) cleanly separates Stream 0 (tool routing & mode) from Stream 1 (abstention & `MCPTox` security guard).
   - **Candidate-Only `Engram` + Frozen Potion-128 ColBERT MaxSim:** Keeps 16-feature raw and contextual ColBERT MaxSim signals paired with candidate-side 0-FLOP bigram/trigram `Engram` memory (`query_engram=False` eliminated OOD query hash collisions, lifting Pure Orig `+17.4%` and restoring `4/4` Abstain).
   - **Cross-Encoder Knowledge Distillation (`v8`):** Distilled `426,741` soft logits from a `278M`-parameter teacher (`BAAI/bge-reranker-base`, `34×` larger) on `45,600` hard-sibling zero-leakage packs into the `8.13M` MICE student for **0 extra runtime FLOPs**, jumping Pure 48-case Avg `+11.0%` (`62.0% -> 73.0%`), Pure Hard-OOD to **`57.6%`** (beating `Ettin-17M` `50.0%` at `6.6×` the speed), and Hybrid 48-case Avg to **`88.3%`** (`0.0%` Trap).
2. **Symbolic + Neural Hybrid Kernel (`ToolLattice`):**
   - Fuses `Lattice-Decide-10M` with Goldilocks submodular selection, Horn-clause multi-hop prerequisite closure (e.g., `github.authenticate` + `git.commit` + `git.push` before `github.create_pr`), KV-cache-stable compact wire schemas, `MCP-Guard` + `ETDI` SHA-256 pinning, IFC taint tracking, and cryptographic human-in-the-loop approvals.
3. **Two-Loop Bounded Recursive Self-Improvement (RSI):**
   - **Loop-1 (Online, `24.6 µs`/update, 0 GPU):** `NeuralFastAdapter` learns unseen organization jargon from 1–2 verified execution traces in pure Rust (`8.3% -> 87.5%` Pure / `20.8% -> 100.0%` Hybrid), with JSON state persistence and untouched safety/guard weights.
   - **Loop-2 (Offline Consolidation + Hard Gate):** `loop2_consolidate.py` freezes `tok_emb`, `guard_head`, `sec_token`, and `abstain_head` (`0.000000` safety drift), runs EWC-anchored Selective-INT4 QAT replay, and enforces live Pure-Rust `eval-plan1-v4` hard gates (`8/8` MCPTox, `0/12` FP, `4/4` Abstain, zero forgetting) before atomic `.tld` hot-swap.
4. **Drop-In Zero-Dependency Ecosystem:**
   - **Pure-Rust CLI & MCP/REST Proxy Daemon** (`tool-lattice serve` + ready-to-use `examples/mcp_proxy/` preset for Claude Code, Cursor, and LangGraph).
   - **Zero-Dependency Python SDK** (`sdk/python/` — pure `ctypes` C-ABI wrapper with SHA-256 checkpoint auto-download and OpenAI schema ingestion).
   - **Zero-Dependency WebAssembly Edge SDK** (`sdk/wasm/` — `@next-tool-protocol/wasm`, `875 KB`, verified live on Bun with `v8`).
5. **Rigorous Zero-Leakage & Live End-to-End Verification:**
   - Proven across **52-case / 500-tool Plan 1**, **8 unseen `MCPTox` attacks + 12 clean security tools**, **100%-disjoint `ToolRet-250` (`rows 25,001+`)**, **640 official zero-shot BFCL v3 tasks (`multiple` + `parallel` + `irrelevance`)**, and a **live `Qwen/Qwen2.5-3B-Instruct` 500-tool harness benchmark**.

## Architecture

```mermaid
flowchart LR
    Q["User Query + WorldState"] --> S1["Stage-1 Union-RRF (500 -> 16)<br/>ToolLattice Tier-0 + TLD2 Potion-128"]
    S1 --> DS["Stage-2 Lattice-Decide-10M v8 (TLD2, 6.35 MB)<br/>MICE 2-Pre Cached + 1 Online Diff-V2 Qwen3-Gated Cross-Attn"]
    DS --> MHC["2-Layer DeepSeek mHC-2 Decision Head<br/>Stream 0: [T_i] · [MODE] | Stream 1: [ABS] · [SEC]"]
    Q --> GL["ToolLattice Goldilocks Optimizer<br/>Concept256 + Clause Facility Location"]
    MHC --> FUSE["Dual-Evidence Hybrid Gate<br/>Abstain · Recall Rescue · Noise Prune"]
    GL --> FUSE
    FUSE --> HORN["Horn-Clause Prerequisite Closure<br/>+ Zero-Trust Policy / IFC / HITL / Loop-1 RSI"]
    HORN --> OUT["Minimal KV-Cache-Stable Working Set"]
```

## Benchmarks

### 1. Live End-to-End SLM Harness (`Qwen/Qwen2.5-3B-Instruct` FP16, `500` Tools, `52` Cases + `8` Live MCPTox)

Evaluated live on a real 3B tool-calling SLM using exact Pure-Rust `ToolLattice + v8` outputs (`tool-lattice export-live-e2e` + `benchmarks/live_e2e/run_live_slm_eval.py`):

| Harness Condition | Avg Prompt Tokens / Turn | Token Reduction | Live SLM Tool-Call F1 | Live SLM Recall | Live Any-Hit | Abstain | Pre-LLM MCPTox Block | E2E Turn P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Dump-All 500` (raw JSON) | `~112,587 tok` | baseline (overflows `32K`) | `0.0%` (OOC) | `0.0%` | `0.0%` | — | `0/8` | OOC |
| `Naive Top-16 Dense RAG` (raw JSON) | `1,599.6 tok` | `-98.6%` vs Dump-All | `19.3%` | `18.1%` | `22.9%` | `4/4` | `0/8` (enters prompt) | `1,705.6 ms` |
| **`Next Tool Protocol` (`ToolLattice + v8`)** | **`164.4 tok`** | **`-99.85%` vs Dump-All (`9.7×` < RAG)** | **`52.1%` (`2.70×`)** | **`49.7%` (`2.75×`)** | **`60.4%` (`2.64×`)** | **`4/4`** (`0` schema tok) | **`8/8` (`p=1.000`)** | **`1,112.2 ms` (`-34.8%`)** |

### 2. Zero-Shot Plan 1 (`52` Cases / `500` Tools) + Unseen `MCPTox` Security Guard

Zero Plan 1 queries, tools, or security test strings appear in training.

| Model / Engine | Size / Runtime | Orig-18 F1 | Para-10 F1 | Hard-OOD-20 F1 | OOD Trap | Abstain-4 | MCPTox `8` / Clean FP `12` | Latency (P50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ToolLattice-Concept256` | `0 MB` / Pure Rust (0 crates) | `98.1%` | `93.3%` | `76.2%` | `0.0%` | `0/4 (0%)` | manifest-only | `1.21 ms` |
| `Ettin-Reranker-17M` | `~34 MB` / PyTorch CPU | `80.1%` | `70.5%` | `50.0%` | `25.6%` | `0/4 (0%)` | — | `52.87 ms` |
| `MiniLM-L6-22M` | `~90 MB` / PyTorch CPU | `40.4%` | `35.0%` | `18.3%` | — | `0/4 (0%)` | — | `109.37 ms` |
| `GLiClass-edge-v3.0` | `~140 MB` / PyTorch CPU | `18.2%` | `15.0%` | `11.7%` | — | `0/4 (0%)` | — | `63.45 ms` |
| `Lattice-Decide-10M v4` (Pure Rust) | `4.43 MB` / Pure Rust | `86.1%` | `80.0%` | `50.8%` | `5.1%` | `4/4 (100%)` | `4/8` / `0/12` | `13.08 ms` |
| `ToolLattice + v4` (Hybrid Compact) | `4.43 MB` / Pure Rust | `98.1%` | `93.3%` | `63.3%` | `0.0%` | `4/4 (100%)` | `4/8` / `0/12` | `13.08 ms` |
| `Lattice-Decide-10M v6.3` (Pure Rust) | `6.24 MB` / Pure Rust | `82.0%` | `68.6%` | `55.3%` | `5.1%` | `4/4 (100%)` | `8/8` / `0/12` | `14.44 ms` |
| `ToolLattice + v6.3` (`v4` 3-xattn) | `6.24 MB` / Pure Rust | `98.9%` | `83.3%` | `76.7%` | `0.0%` | `4/4 (100%)` | `8/8` / `0/12` | `14.44 ms` |
| `Lattice-Decide-10M v7` (Pure MICE) | `6.35 MB` / Pure Rust | `79.1%` | `55.2%` | `50.0%` (`64.2%` Rec) | `7.7%` | `4/4 (100%)` | `8/8` / `0/12` | **`7.35 ms`** |
| **`Lattice-Decide-10M v8` (Pure KD)** | **`6.35 MB` / Pure Rust** | **`86.3%`** | **`80.0%`** | **`57.6%`** (`62.5%` Rec) | `7.7%` | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.96 ms`** |
| **`ToolLattice + v8` (Flagship)** | **`6.35 MB` / Pure Rust** | **`98.9%`** | **`93.3%`** | **`76.2%`** (`79.2%` Rec) | **`0.0%`** | **`4/4 (100%)`** | **`8/8`** / **`0/12`** | **`7.96 ms`** |

### 3. Official Zero-Shot BFCL v3 (`640` Tasks: `400` Active + `240` Irrelevance, Pure Rust)

Evaluated strictly zero-shot (`0%` BFCL training data) via `tool-lattice eval-bfcl`:

| Checkpoint | Active F1 (`400`) | Recall | Exact Match | MRR@1 | Irrelevance Abstain (`240`) | Pure-Rust P50 |
|---|---:|---:|---:|---:|---:|---:|
| `v4` (`4.43 MB`) | `81.75%` | `81.75%` | `81.75%` | **`99.12%`** | **`100.00%` (`240/240`)** | `5.54 ms` |
| `v6.3` (`6.24 MB`) | `92.21%` | `95.00%` | `87.00%` | `98.23%` | `55.83%` (`134/240`) | `6.33 ms` |
| `v7` (`6.35 MB`) | **`94.00%`** | **`96.25%`** | **`90.00%`** | `98.21%` | `51.67%` (`124/240`) | `5.40 ms` |
| **`v8`** (`6.35 MB`, BGE-278M KD) | `91.96%` | `95.50%` | `85.75%` | **`98.96%`** | **`67.08%` (`161/240`)** | **`5.28 ms`** |

### 4. External 100%-Disjoint `ToolRet-250` (`rows 25,001+`, 0 Overlap With All Models)

| Checkpoint | F1 | Recall | MRR@1 | NDCG@3 | P50 Latency |
|---|---:|---:|---:|---:|---:|
| `v4` (`4.43 MB`, `max_c=18`) | `43.14%` | `41.73%` | `68.99%` | `53.16%` | `16.49 ms` |
| `v6.2` (`6.24 MB`, `max_c=24`) | `62.53%` | `64.87%` | `83.21%` | **`73.63%`** | `19.47 ms` |
| `v6.3` (`6.24 MB`, `max_c=24`) | `62.17%` | `67.00%` | **`84.22%`** | `72.94%` | `20.14 ms` |
| `v7` (`6.35 MB`, MICE `2+1`) | **`63.18%`** | **`68.03%`** | `81.67%` | `71.91%` | **`16.49 ms`** |
| **`v8`** (`6.35 MB`, MICE `2+1` + BGE-278M KD) | `62.77%` | `66.23%` | `82.74%` | `72.21%` | `18.86 ms` |

### 5. Loop-1 Pure-Rust Bounded RSI (`eval-rsi-v4`, Unseen Org Jargon, `500` Tools)

| Engine | Episode 0 (Cold) | Episode 1 (+1 Trace) | Episode 2 (+2 Traces) | Update Latency | JSON Restore | Pure Zero-Forgetting Gate (52 Plan 1 cases) |
|---|---|---|---|---:|---|---|
| `v4` + `NeuralFastAdapter` | Pure `0.0%` / Hyb `20.8%` | Pure `91.7%` / Hyb `100.0%` | Pure **`100.0%`** / Hyb **`100.0%`** | `34.2 µs` | Exact `100%` | `70.1% -> 69.4%` (`Abstain 4/4`) |
| `v6.3` + `NeuralFastAdapter` | Pure `8.3%` / Hyb `22.9%` | Pure `87.5%` / Hyb `91.7%` | Pure `87.5%` / Hyb `91.7%` | `25.3 µs` | Exact `91.7%` | `68.1% -> 67.4%` (`Abstain 4/4`) |
| `v7` + `NeuralFastAdapter` | Pure `12.5%` / Hyb `12.5%` | Pure `78.8%` / Hyb `81.2%` | Pure `81.2%` / Hyb `81.2%` | **`20.8 µs`** | Exact `81.2%` | **`62.0% -> 62.0%` (`0.0%` drift, `Abstain 4/4`)** |
| **`v8` + `NeuralFastAdapter`** | Pure `8.3%` / Hyb `20.8%` | Pure `87.5%` / Hyb `95.8%` | Pure `87.5%` / Hyb **`100.0%`** | `24.6 µs` | Exact **`100%`** | **`73.0% -> 72.3%` (`Abstain 4/4`)** |

> [!NOTE]
> PyTorch↔Rust quantized parity (`v4` `0.001613`, `v7`/`v8` `0.002520`) and bit-exact `PrecomputedCandidate` cache parity (`< 1e-5`) are continuously enforced in [`tool-lattice/tests/neural_parity.rs`](tool-lattice/tests/neural_parity.rs).

## Pretrained Checkpoints

Download ready-to-run `TLD2` binaries and the `875 KB` WebAssembly build from the [GitHub Releases](https://github.com/aswin402/next_tool_protocol/releases):

| Artifact | Format | Size | Best For | SHA-256 |
|---|---|---:|---|---|
| `lattice_decide_10m_v8_q8q4.tld` ([`v0.0.6`](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.6)) | `TLD2` `v7` MICE + BGE-278M KD (`Q8_0/Q4_0/F16`) | `6.35 MB` | **Flagship Default:** **`7.96 ms`** P50, **`57.6%`** Pure Hard-OOD, **`88.3%`** Hybrid Avg (`0.0%` Trap), **`8/8`** MCPTox (`0/12` FP), **`4/4`** Abstain, **`100%`** Hybrid RSI | `503a1f11476487fb39a27eba9c855a5e7d89cecee54ebd0877ab2b215d2ee902` |
| `lattice_decide_10m_v63_q8q4.tld` ([`v0.0.5`](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.5)) | `TLD2` `v4` (`Q8_0/Q4_0/F16`, `max_c=24`) | `6.24 MB` | **Peak ToolRet MRR (`v4` 3-xattn):** **`84.22%`** Disjoint ToolRet MRR, `55.3%` Pure OOD, **`8/8`** MCPTox (`0/12` FP), `14.44 ms` P50 | `f2d18e868aa8b12a50b5a5e6cec02660e9813a4ec4d0447619f040f08b93bd98` |
| `lattice_decide_10m_v4_q4.tld` ([`v0.0.5`](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.5)) | `TLD2` `v4` (`Q4_0/F16`, `max_c=18`) | `4.43 MB` | **Ultra-Compact (`4.43 MB`):** `13.08 ms` P50, `100%` BFCL Irrelevance, `100%` Abstain, `100%` Ep2 RSI | `96de44c0f27128741ac5f377de1cc27ce4fb6f28132e5e5c725ac2097070a865` |
| `tool_lattice.wasm` ([`v0.0.6`](https://github.com/aswin402/next_tool_protocol/releases/tag/v0.0.6)) | `wasm32-unknown-unknown` | `875 KB` | Zero-dependency Edge/Browser/Bun/Worker runtime for `TLD2` (`v4`–`v8`) | Built from `tool-lattice/` |

## Quickstart

### Prerequisites

- **Rust** `1.78+` (zero external crates; compiles completely offline)
- Optional: `wasm32-unknown-unknown` target for WebAssembly builds
- Optional: Python `3.10+` (standard library only for `sdk/python/`; PyTorch only for training or Loop-2 consolidation)

### 1. Clone and download the `v8` flagship checkpoint

```bash
git clone https://github.com/aswin402/next_tool_protocol.git
cd next_tool_protocol

mkdir -p model/checkpoints
curl -L -o model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.6/lattice_decide_10m_v8_q8q4.tld
```

### 2. Build with native CPU SIMD and run all benchmarks in pure Rust

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release

# Plan 1 (52 cases / 500 tools) + 8-attack MCPTox + 12-clean-security + Stage-1 recall
tool-lattice/target/release/tool-lattice eval-plan1-v4 \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/plan1/data/plan1_bundle.json

# Official zero-shot BFCL v3 (640 tasks: 400 active + 240 irrelevance)
tool-lattice/target/release/tool-lattice eval-bfcl \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/live_e2e/bfcl_zero_shot.json

# 100%-disjoint external ToolRet-250 (rows 25,001+)
tool-lattice/target/release/tool-lattice eval-toolret \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/plan1/data/toolret_disjoint_250.json

# Loop-1 Pure-Rust Bounded RSI (unseen org jargon + zero-forgetting gate)
tool-lattice/target/release/tool-lattice eval-rsi-v4 \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld

# Full 70-test Rust verification suite
cargo test --manifest-path tool-lattice/Cargo.toml
```

> [!TIP]
> Pass `--verbose` to `eval-plan1-v4` to inspect per-case Stage-1 misses, abstain probabilities, and hybrid selections.

## SDKs & Interfaces

### Python SDK (`sdk/python/` — 0 External Dependencies)

Build `libtool_lattice.so` / `.dylib` / `.dll` once (`RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path tool-lattice/Cargo.toml --release --lib`), then use [`NextToolRouter`](sdk/python/next_tool_protocol/client.py) with automatic SHA-256 checkpoint download and OpenAI schema ingestion:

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

Verify live end-to-end: `python3 sdk/python/tests/test_sdk.py`.

### WebAssembly Edge SDK (`sdk/wasm/` — `@next-tool-protocol/wasm`, `875 KB`, 0 npm deps)

```js
import { NextToolWasmRouter } from "./sdk/wasm/index.mjs";

const router = await NextToolWasmRouter.create({ wasmBytes, modelBytes });
router.registerTool({ name: "git.diff", description: "Inspect line-by-line git diff of uncommitted local code changes" });
const res = router.plan("Show me the git diff of my uncommitted local changes");
// Verified live on Bun: 51.0 ms cold load, 15.5 ms v8 routing, 0.997 abstain parity
```

Build and verify live on Bun:

```bash
cargo build --manifest-path tool-lattice/Cargo.toml --target wasm32-unknown-unknown --release --lib
bun sdk/wasm/test_wasm_v8.mjs
```

### One-Command MCP Proxy Sidecar (`examples/mcp_proxy/`)

Run `tool-lattice serve` in front of Claude Code, Cursor, LangGraph, or any MCP `2025-03-26` Streamable HTTP / REST client (see [`examples/mcp_proxy/README.md`](examples/mcp_proxy/README.md)):

```bash
tool-lattice/target/release/tool-lattice serve \
  --config examples/mcp_proxy/tool-lattice.example.json \
  --bind 127.0.0.1:8787 \
  --catalog 500 \
  --neural-v4 model/checkpoints/lattice_decide_10m_v8_q8q4.tld
```

```bash
curl -s http://127.0.0.1:8787/health
curl -s -X POST http://127.0.0.1:8787/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"query":"Write a haiku about autumn rain"}'
```

### Rust Library API & C-ABI FFI

```rust
use std::path::Path;
use std::sync::Arc;
use tool_lattice::dual_stream_router::DualStreamRouter;
use tool_lattice::embedders::SemanticConceptEmbedder;
use tool_lattice::harness::ToolLattice;
use tool_lattice::types::{ContextBudget, WorldState};

let router = Arc::new(DualStreamRouter::from_tld_file(Path::new(
    "model/checkpoints/lattice_decide_10m_v8_q8q4.tld",
))?);
let mut lattice = ToolLattice::new("/workspace")
    .with_embedder(Box::new(SemanticConceptEmbedder))
    .with_dual_stream_router(router);

let world = WorldState::new().with_predicates(&["env:network", "env:git_repo"]);
let decision = lattice.plan_turn_hybrid_v4(
    "Open a pull request with my local bugfix changes",
    &world,
    ContextBudget::slm_4k(),
)?;
```

Panic-safe C headers live in [`tool-lattice/include/tool_lattice.h`](tool-lattice/include/tool_lattice.h) (`tl_load_neural_v4`, `tl_load_neural_v4_bytes`, `tl_plan_turn_v4_json`) and TypeScript WASM types in [`tool-lattice/include/tool_lattice_wasm.d.ts`](tool-lattice/include/tool_lattice_wasm.d.ts).

## Self-Improvement (Loop-1 & Loop-2 RSI)

- **Loop-1 (Online in Rust, `24.6 µs`/update):** Call `record_selection_feedback` / `POST /v1/feedback` / `router.record_feedback(...)` after verified tool executions. Fast weights adapt strictly in Potion-128 / OOV residual space without touching `.tld` weights, `[SEC]` guard, or policy rules.
- **Loop-2 (Offline QAT Consolidation + Automated Hard Gate):** [`model/lattice_decide/loop2_consolidate.py`](model/lattice_decide/loop2_consolidate.py) drops any unverified or guard-flagged traces, freezes `tok_emb`, `guard_head`, `sec_token`, `abstain_head`, `abs_token`, and `dh_norm_1` (`0.000000` drift), consolidates with EWC-anchored Selective-INT4 QAT, and gates atomic `.tld` promotion on live Pure-Rust `eval-plan1-v4` checks:

```bash
PYTHONPATH=model python3 -m lattice_decide.loop2_consolidate \
  --baseline-tld model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  --candidate-tld model/checkpoints/candidate_v8.tld \
  --promote-to model/checkpoints/promoted_v8.tld
```

## Training & Reproducibility

```bash
# PyTorch v3 / v4 / v7 MICE equivariance & TLD2 export tests
PYTHONPATH=model benchmarks/plan1/.venv/bin/python model/tests/test_model.py

# Loop-2 RSI safety-freeze & live Rust hard-gate tests
PYTHONPATH=model benchmarks/plan1/.venv/bin/python model/tests/test_loop2_rsi.py

# PyTorch <-> Pure-Rust quantized & PrecomputedCandidate parity
cargo test --manifest-path tool-lattice/Cargo.toml --test neural_parity -- --nocapture

# Live SLM E2E benchmark (HuggingFace or Ollama / OpenAI-compatible endpoint)
tool-lattice/target/release/tool-lattice export-live-e2e \
  model/checkpoints/lattice_decide_10m_v8_q8q4.tld \
  benchmarks/plan1/data/plan1_bundle.json \
  benchmarks/live_e2e/live_e2e_v8_500tools.json
python3 benchmarks/live_e2e/run_live_slm_eval.py --hf-model Qwen/Qwen2.5-3B-Instruct
```

## Repository Structure

```text
next_tool_protocol/
├── tool-lattice/                     # Pure-Rust zero-dependency runtime & WASM crate (0 crates)
│   ├── src/
│   │   ├── dual_stream_router.rs     # TLD2 v4/v7/v8 engine, MICE cache, Diff-V2, mHC-2, Loop-1 RSI
│   │   ├── neural_router.rs          # TLD1 engine, WordPiece tokenizer, transposed SIMD AXPY
│   │   ├── harness.rs                # ToolLattice hybrid cascade (`plan_turn_v4`, `plan_turn_hybrid_v4`)
│   │   ├── server.rs                 # MCP 2025-03-26 Streamable HTTP + REST router daemon
│   │   ├── ffi.rs / wasm_api.rs      # Panic-safe C-ABI & 875 KB WebAssembly linear-memory ABI
│   │   └── ...                       # Goldilocks, Horn Logic, MCP-Guard, IFC, Approvals, OTLP
│   ├── include/                      # tool_lattice.h & tool_lattice_wasm.d.ts
│   └── tests/neural_parity.rs        # Bit-verified PyTorch <-> Rust & cache parity tests
├── model/
│   ├── lattice_decide/
│   │   ├── dual_stream.py            # LatticeDecideV4 & LatticeDecideV7 (MICE/Diff-V2/mHC-2) + TLD2 export
│   │   ├── loop2_consolidate.py      # Loop-2 EWC-anchored QAT consolidation & Rust hard promotion gate
│   │   ├── architecture.py           # BiLivConv, Monarch-Hadamard, FWHT, ZCRMSNorm, QATLinear
│   │   └── losses.py                 # Laya RLCD BCE+Brier, sibling margin, listwise KD, coupling
│   └── tests/                        # test_model.py & test_loop2_rsi.py
├── sdk/
│   ├── python/                       # Zero-dep Python SDK (`next-tool-protocol`) + live E2E test
│   └── wasm/                         # Zero-dep JS/TS WASM SDK (`@next-tool-protocol/wasm`) + Bun E2E test
├── examples/mcp_proxy/               # 1-command MCP Proxy Sidecar config & quickstart
├── benchmarks/
│   ├── plan1/                        # Zero-leakage 52-case / 500-tool suite & disjoint ToolRet-250
│   └── live_e2e/                     # Live SLM harness runner & 640-task official BFCL v3 bundle
└── RESEARCH.md                       # Literature survey (10+ harnesses & 39 papers)
```
