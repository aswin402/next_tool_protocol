# ToolLattice developer & benchmark task runner (powered by Forge + Just)
set shell := ["bash", "-euo", "pipefail", "-c"]

manifest := "tool-lattice/Cargo.toml"
default_model := env_var_or_default("OLLAMA_MODEL", "mivi-lfm25-instruct-exact-bench:latest")
default_host := env_var_or_default("OLLAMA_HOST", "127.0.0.1:11434")

# List all available recipes
default:
    @just --list

# Fast typecheck with Forge backend
check:
    forge check --manifest-path {{manifest}}

# Strict zero-warning Clippy lint across all targets
lint:
    forge clippy --all-targets --manifest-path {{manifest}} -- -D warnings

# Run all unit & OOD stress tests in parallel using Forge fast test runner
test:
    forge test --fast --manifest-path {{manifest}}

# Run full test suite in optimized release mode
test-release:
    forge test --release --manifest-path {{manifest}}

# Build debug binary with Forge
build:
    forge build --manifest-path {{manifest}}

# Build optimized release binary with Forge
build-release:
    forge build --release --manifest-path {{manifest}}

# Watch source changes and re-run fast tests continuously
watch:
    cd tool-lattice && forge watch -x "test --fast"

# Run full offline benchmark suite (7-variant ablation + 60..2500 scale + 10-attack security)
bench:
    forge run --release --manifest-path {{manifest}} -- all

# Run progressive ablation on a catalog of N tools (default: 500)
ablate N="500":
    forge run --release --manifest-path {{manifest}} -- ablate {{N}}

# Run 60 -> 2,500 tool latency & token scaling sweep
scale:
    forge run --release --manifest-path {{manifest}} -- scale

# Run 10-attack zero-trust security kernel & RwLock concurrency benchmark
security:
    forge run --release --manifest-path {{manifest}} -- security

# Inspect per-scenario working-set selections, chains, tokens, and entropy
inspect N="500":
    forge run --release --manifest-path {{manifest}} -- inspect {{N}}

# Live offline SLM-4K multi-hop prerequisite demo out of 500 tools
demo:
    forge run --release --manifest-path {{manifest}} -- demo

# REAL-WORLD TEST A: Head-to-head live SLM/LLM benchmark via Ollama / OpenAI-compatible HTTP
eval-live MODEL=default_model HOST=default_host MODE="all":
    forge run --release --manifest-path {{manifest}} -- eval-live "{{MODEL}}" "{{HOST}}" "{{MODE}}"

# REAL-WORLD TEST A (fast): Run only ToolLattice Native + TSCG regimes against live model
eval-live-lattice MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-live "{{MODEL}}" "{{HOST}}" lattice

# REAL-WORLD TEST B: Live model executing REAL OS filesystem/grep/test tools in a temp workspace
eval-workspace MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-workspace "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST C: Live MCP stdio + Streamable HTTP (SSE) + Proxy-Free UTCP benchmark & rug-pull defense
eval-protocols:
    forge run --release --manifest-path {{manifest}} -- eval-protocols

# REAL-WORLD TEST D: Live 1.2B SLM autonomously fixing a real Rust bug over a real stdio MCP subprocess
eval-mcp-agent MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-mcp-agent "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST E: Online Metric-Learning Alignment on unseen org jargon (500 tools, Episode 0 -> 2 + zero forgetting)
eval-online:
    forge run --release --manifest-path {{manifest}} -- eval-online

# REAL-WORLD TEST F: Sandboxed `lattice.exec` Code-Mode VM (RwLock parallel + token strip + 4/4 IFC/policy blocks)
eval-codemode:
    forge run --release --manifest-path {{manifest}} -- eval-codemode

# REAL-WORLD TEST G: Live 1.2B SLM solving a multi-step stateful workflow in 1 turn via `lattice.exec` Code-Mode
eval-codemode-live MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-codemode-live "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST H: Live Python 3 ctypes C-ABI integration test calling `libtool_lattice.so`
eval-ffi: build-release
    python3 tool-lattice/examples/python_ctypes_demo.py

# REAL-WORLD TEST I: Pluggable embedder head-to-head (`SubwordHash` 128-D vs `SemanticConcept` 256-D + state persistence)
eval-embedders:
    forge run --release --manifest-path {{manifest}} -- eval-embedders

# REAL-WORLD TEST J: Live 1.2B SLM on 6 brutal Zero-Lexical-Overlap Human Paraphrase tasks out of 500 tools
eval-live-paraphrase MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-live-paraphrase "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST K: Role-scoped MiniScope multi-agent delegation & cross-agent IFC taint benchmark
eval-delegation:
    forge run --release --manifest-path {{manifest}} -- eval-delegation

# REAL-WORLD TEST L: Progressive SKILL.md disclosure (60 skills + 3 poisoned + 1 live tamper + Horn playbook gate)
eval-skills:
    forge run --release --manifest-path {{manifest}} -- eval-skills

# REAL-WORLD TEST M: Live standalone `tool-lattice serve` MCP Streamable HTTP + REST router daemon benchmark
eval-server:
    forge run --release --manifest-path {{manifest}} -- eval-server

# REAL-WORLD TEST N: Live 1.2B SLM over live `tool-lattice serve` (Playbook-Gated DB Migration + MiniScope Sub-Agent)
eval-live-v006 MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-live-v006 "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST O: Declarative `tool-lattice.json` Multi-Backend Federation (MCP stdio + MCP HTTP SSE + UTCP + SKILL.md + Hash-Chained Audit)
eval-federation:
    forge run --release --manifest-path {{manifest}} -- eval-federation

# REAL-WORLD TEST P: Live 1.2B SLM Autonomous Multi-Protocol Agent (MCP stdio + UTCP Direct through ONE Federated Gateway)
eval-live-v007 MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-live-v007 "{{MODEL}}" "{{HOST}}"

# REAL-WORLD TEST Q: Live Node.js execution against compiled `tool_lattice.wasm` (zero npm deps, pure WebAssembly.instantiate)
eval-wasm: build-wasm
    node tool-lattice/examples/wasm_edge_demo.mjs

# REAL-WORLD TEST R: Cryptographic Human-in-the-Loop `Ask` Approvals (202 pause, parameter-swap & replay block, Deny dominance)
eval-approvals:
    forge run --release --manifest-path {{manifest}} -- eval-approvals

# REAL-WORLD TEST S: Markov Speculative Read-Only Prefetch & Write-Epoch Coherence Benchmark
eval-prefetch:
    forge run --release --manifest-path {{manifest}} -- eval-prefetch

# REAL-WORLD TEST T: Live Zero-Dependency OpenTelemetry OTLP/HTTP JSON Collector Test (`POST /v1/traces`)
eval-telemetry:
    forge run --release --manifest-path {{manifest}} -- eval-telemetry

# REAL-WORLD TEST U: Live 1.2B SLM End-to-End (Prefetch Hit + HITL 202 Approval + Parameter-Swap/Replay Block + Live OTLP)
eval-live-v008 MODEL=default_model HOST=default_host:
    forge run --release --manifest-path {{manifest}} -- eval-live-v008 "{{MODEL}}" "{{HOST}}"

# Run standalone MCP `2025-03-26` Streamable HTTP + REST router daemon (`tool-lattice serve`)
serve BIND="127.0.0.1:8787" WORKSPACE="." CATALOG="60":
    forge run --release --manifest-path {{manifest}} -- serve --bind "{{BIND}}" --workspace "{{WORKSPACE}}" --catalog "{{CATALOG}}"

# Cross-compile core library (23 zero-dep modules + WASM Edge ABI) to real `wasm32-unknown-unknown` & `wasm32-wasip2` artifacts
build-wasm:
    mkdir -p tool-lattice/target/wasm32-unknown-unknown/release tool-lattice/target/wasm32-wasip2/release
    rustc +stable --edition 2021 --crate-name tool_lattice --crate-type rlib --target wasm32-unknown-unknown -C opt-level=z -C panic=abort -D warnings tool-lattice/src/lib.rs --out-dir tool-lattice/target/wasm32-unknown-unknown/release
    rustc +stable --edition 2021 --crate-name tool_lattice --crate-type cdylib --target wasm32-unknown-unknown -C opt-level=z -C lto=fat -C codegen-units=1 -C strip=symbols -C panic=abort -D warnings tool-lattice/src/lib.rs -o tool-lattice/target/wasm32-unknown-unknown/release/tool_lattice.wasm
    rustc +stable --edition 2021 --crate-name tool_lattice --crate-type rlib --target wasm32-wasip2 -C opt-level=z -C panic=abort -D warnings tool-lattice/src/lib.rs --out-dir tool-lattice/target/wasm32-wasip2/release
    rustc +stable --edition 2021 --crate-name tool_lattice --crate-type cdylib --target wasm32-wasip2 -C opt-level=z -C lto=fat -C codegen-units=1 -C strip=symbols -C panic=abort -D warnings tool-lattice/src/lib.rs -o tool-lattice/target/wasm32-wasip2/release/tool_lattice.wasm
    ls -lh tool-lattice/target/wasm32-unknown-unknown/release/tool_lattice.wasm tool-lattice/target/wasm32-wasip2/release/tool_lattice.wasm

# Inspect release binary size breakdown via Forge
size:
    cd tool-lattice && forge size --release --bin tool-lattice

# Profile build timings via Forge
timings:
    cd tool-lattice && forge timings --release

# Full local CI gate (17 stages: lint + tests + offline benchmarks + MCP/UTCP + online + codemode + embedders + delegation + skills + server + federation + approvals + prefetch + OTLP + Python FFI + live Node.js WASM)
ci: lint test bench eval-protocols eval-online eval-codemode eval-embedders eval-delegation eval-skills eval-server eval-federation eval-approvals eval-prefetch eval-telemetry eval-ffi eval-wasm
