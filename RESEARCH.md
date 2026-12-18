<div align="center">
  <a href="README.md">
    <img src="tool-lattice/assets/logo.png" alt="ToolLattice Logo" width="96" height="96">
  </a>
  <h1>AI Agent Tool Systems &amp; Management</h1>
  <p><strong>Master Research Synthesis &amp; Architecture Blueprint</strong></p>
</div>

> **Research Goal:** Understand how modern AI agents register, discover, expose, govern, execute, sandbox, and scale tools for LLMs—synthesizing **10+ production & emerging AI agents**, **27+ open-source infrastructure projects**, **39 academic papers (2023–2026)**, and **25 frontier engineering articles**.
>
> **Implemented Engine (`v0.0.8`):** This research directly powers **`ToolLattice`** ([root README](README.md) · [crate guide](tool-lattice/README.md) · [Architecture](tool-lattice/docs/ARCHITECTURE.md) · [Mathematics](tool-lattice/docs/MATHEMATICS.md) · [Experiment Log](tool-lattice/docs/EXPERIMENT_LOG.md)).

---

## Research Repository Index

| Track | Report File | Scope Covered |
| :--- | :--- | :--- |
| **01** | [`notes/01_frontier_harnesses.md`](notes/01_frontier_harnesses.md) | **Frontier Harnesses:** Claude Code, OpenAI Codex (`openai/codex`), DeepSeek Harness (`dsh`) + DeepSeek-V3.2 *Thinking in Tool-Use* |
| **02** | [`notes/02_oss_coding_agents.md`](notes/02_oss_coding_agents.md) | **Open-Source Terminal Agents:** OpenCode (`anomalyco/opencode`), Crush (`charmbracelet/crush`), Pi (`badlogic/pi-mono`), Oh My Pi (`can1357/oh-my-pi`) |
| **03** | [`notes/03_emerging_agents.md`](notes/03_emerging_agents.md) | **Emerging & Specialized Agents:** Hermes Agent (`NousResearch/hermes-agent`), Nanobot (`HKUDS/nanobot` & `obot-platform/nanobot`), Mercury Agent (`cosmicstack-labs/mercury-agent` & Inception Mercury dLLMs), Prime Agent (`PrimeIntellect-ai/prime-agent` & `verifiers` + Prime Sandboxes) |
| **04** | [`notes/04_oss_tool_ecosystem.md`](notes/04_oss_tool_ecosystem.md) | **OSS Ecosystem & Infrastructure:** MCP, Agent Skills, UTCP, A2A, ACP, FastMCP 3.x, Cloudflare Code Mode, AgentGateway, IBM Context Forge, ToolHive, Docker MCP Gateway, `mcporter`/`mcp2cli`, PydanticAI, Vercel AI SDK, OpenAI/Claude SDKs, LangGraph, Mastra, Goose, OpenClaw, Composio/Arcade/ACI, Gondolin/Microsandbox/Monty/E2B/Daytona/Wasmer |
| **05** | [`notes/05_research_papers.md`](notes/05_research_papers.md) | **Academic Papers & Benchmarks (39 papers, 2023–2026):** Toolformer, Gorilla/BFCL, ToolLLM/DFSDT, CodeAct, $\tau/\tau^2$-bench, AnyTool, ToolNet, ToolRerank, ToolGen, RAG-MCP, ScaleMCP, MCP-Zero, ToolScope, Tool Attention, TSCG, Coca-Cola, ToolSandbox, Search-R1, ReTool, ToolRL/Tool-R1, ToolOrchestra, ToolEmu, InjecAgent, AgentDojo, IsolateGPT, CaMeL, Progent, FIDES, MiniScope, ETDI, MCP-Guard, MCPSecBench, MCPTox |
| **06** | [`notes/06_engineering_blogs.md`](notes/06_engineering_blogs.md) | **Engineering Blogs & Production Patterns (25 sources):** Anthropic, Manus, OpenAI, Cloudflare, Cursor, Stripe, Vercel, Block/Goose, LangChain, Mario Zechner, Armin Ronacher, Simon Willison, Philipp Schmid |

---

## 1. The Core Insight: Why Naive Tool Systems Break

Every agent begins with the same simple idea: *define JSON tool schemas, pass them in `tools[]`, let the LLM choose and call tools whenever needed.*

That design works cleanly up to **~5–15 tools**. Beyond that, production teams and academic benchmarks across 2024–2026 exposed **six structural failure modes**:

1. **The "MCP / Tools Tax" (Upfront Schema Bloat):** Connecting 5–10 MCP servers dumps **13K–72K+ tokens** into every turn before the user says a word (and full enterprise APIs like Cloudflare's 2,500+ endpoints reach **1.17M tokens**). Tool-selection accuracy collapses due to attention dilution (e.g., Claude Opus 4 drops from **74% → 49%**; RAG-MCP baseline drops to **13.62%**).
2. **The KV-Cache Cliff ($O(N^2)$ Cost Explosion):** Long-horizon agents average ~50 tool calls at ~100:1 input:output token ratios (Manus). Naive dynamic tool-RAG or MCP `notifications/tools/list_changed` mutates the prompt prefix mid-session, destroying provider prompt caches and incurring up to a **10× input cost penalty** ($0.30/M → $3.00/M).
3. **Intermediate Payload Pollution:** Multi-step tool calls (e.g., reading transcripts, querying logs, fanning out over 20 files) shuttle megabytes of raw intermediate data through the LLM context window on every hop.
4. **Tool-Ergonomics Failures ("The Harness Problem"):** Brittle string-replace diffs, ambiguous parameter conventions, and overlapping descriptions cause retry spirals that dominate failure rates far more than raw model weights.
5. **Multi-Tool Concurrency & State Races:** When an LLM emits parallel tool calls—or spawns parallel subagents—naive `Promise.all` corrupts files and SQLite stores, while naive serial loops waste wall-clock latency.
6. **Structural Security Failure (The Lethal Trifecta & Inverse Safety Scaling):** Any agent combining *private data + untrusted content + external communication* (Simon Willison) is structurally vulnerable to prompt injection. Worse, `MCPTox` proved **inverse safety scaling**: smarter instruction-following models are *more* susceptible to poisoned MCP tool descriptions (`o1-mini`: 72.8% ASR; `Claude 3.7 Sonnet`: <3% refusal).

> **Organizing Thesis of 2026:** $\text{Agent} = \text{Model} + \text{Harness}$. Tool management is no longer a prompt-formatting utility—it is a **systems-engineering layer** combining compiler-like schema engineering, KV-cache invariants, sandboxed code orchestration, lock-partitioned concurrency, and capability-based security.

---

## 2. Master Cross-Agent Comparison (All 10+ Agents Researched)

*Note on Disambiguations:* Research verified that **Nanobot** refers to two unrelated OSS projects (`HKUDS/nanobot` in Python and `obot-platform/nanobot` in Go), and **Mercury** spans both `cosmicstack-labs/mercury-agent` (local daemon) and Inception Labs' Mercury discrete diffusion LLMs. Both pairs are documented below.

| Agent / Harness | Stack & License | Core Tool Surface | How Tools Are Shown to LLMs & Cache Strategy | Extensibility (MCP / Skills / Plugins) | Concurrency & Subagents | Security, Policy & Sandboxing | Output & Context Lifecycle | Signature Innovation to Steal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Claude Code**<br>*(Anthropic)* | TS CLI/IDE *(proprietary client; OSS `@anthropic-ai/sandbox-runtime`)* | ~13 structured primitives (`Read`, `Glob`, `Grep`, `LSP`, `Edit`, `Write`, `Bash`, `Agent`, `ToolSearch`, `Skill`, `TodoWrite`) | Static prefix first; **`ToolSearch` + `defer_loading: true`** (`auto:10`); **cache-safe forking** for subagents/compaction; PTC (`code_execution`) | MCP Client (`mcp__<srv>__<tool>`); `SKILL.md` (`context: fork`); `PreToolUse` (`updatedInput`) / `PostToolUse` hooks; `input_examples` | **`StreamingToolExecutor`** (dispatches mid-stream) + `isConcurrencySafe` (parallel reads / serial writes); `disallowedTools` > `tools` | `Hooks → Deny → Ask → Allow`; **Auto Mode** cache-sharing 2-stage classifier + **PI Probe** on tool *results*; Seatbelt / `bwrap`+`socat` | ~50K lossless **disk spill** (`<persisted-output>` ~2KB preview) → `Microcompact` / API `clear_tool_uses` → `Autocompact` + disk re-injection | **KV-cache-safe `defer_loading` + streaming dispatch + asymmetric Auto Mode classifier & PI probe** |
| **OpenAI Codex**<br>*(`openai/codex`)* | Rust (`codex-rs`, Apache 2.0) + JSON-RPC **App Server** | `apply_patch` unified-diff grammar, PTY `unified_exec`, `multi_agent_v2`, `tool_search`, evolving `js_repl` / Code Mode | Strict role-ordered prefix; **`tool_search` + `defer_loading`**; flags MCP `list_changed` cache hazard; ~100-line `AGENTS.md` ToC | **Bidirectional MCP** (both Client *and* Server); `SKILL.md` with explicit tool/MCP deps; `hooks.json` (`PreModelRequest` / `PreToolUse` / `PreCompact`) | Rust **`RwLock` + `supports_parallel`** (shared read locks / exclusive write locks); `spawn_agent` with model overrides & `fork_turns` | Orthogonal sandbox vs. approval; **Starlark `execpolicy`** `.rules` (inline tests, `forbidden > prompt > allow`, offline CLI check); **Guardian** subagent; standalone `codex sandbox` (Seatbelt/Landlock/Win) | **Head+tail (middle-out)** `TruncationPolicy` (~10K default) + temp-file spill; server-side **`/responses/compact`**; `RespondToModel` error loop | **Offline-testable Starlark `execpolicy`, Rust `RwLock` tool scheduling, bidirectional MCP & standalone `codex sandbox`** |
| **DeepSeek Harness (`dsh`) + V3.2**<br>*(`deepseek-ai/deepseek-harness`)* | TS/Node (`pnpm`, MIT, Aug 2026) on **Cordis** + V3.2 (`arXiv:2512.02556`) | Modular `dsh-tool-*` plugins (`tool-bash`, `tool-str-replace-editor`, `tool-lsp`, `tool-skill`, `tool-subagent`, `tool-session-query`) | Append-only event log projected via **`surfaceOp` (`append`/`replace`)**; `deferLoading`; V3.2 **Thinking-in-Tool-Use** (retain `reasoning_content` intra-turn, drop on new user turn) | **"Everything is a Plugin"** (Cordis reversible hot-reload for loop, store, tools, UI); **Creator Mode** live self-extension; MCP client; cross-harness delegation | Parallel tool batches (co-trained with V4.1-Flash); `tool-subagent` + cross-harness delegation to Claude Code / Codex | Hook middleware (`tools/pre-execute`); **fail-closed `ctx.sandbox.confine`** (`SANDBOX_UNAVAILABLE`); Seatbelt/`bwrap`/Win ACL + gVisor/E2B; explicit escalation `justification` | Replay-safe `toolResultPruner` (>8,192 → 4,096 head + 1,024 tail, raw preserved in log); **rejects truncated compaction checkpoints**; V3.2 `Discard-all` resets | **Event-sourced `SessionEventMap` + non-destructive `surfaceOp` projection, fail-closed sandbox seam & V3.2 turn-scoped thinking retention** |
| **OpenCode**<br>*(`anomalyco/opencode`)* | TS/Bun + Effect daemon + HTTP/SSE SDK + Zig **OpenTUI** | ~14+ built-ins (`read`, `write`, `edit`, `apply_patch`/`batch`, `bash`, `grep`, `glob`, `lsp`, `skill`, `task`, **`execute`**) | Mode-gated profiles (`build`, `plan`, `explore`, `general`); **V2 Code Mode (`execute`)** sandboxed JS over namespaced built-in + MCP catalogs | `Tool.define` (Zod); `.opencode/tools/`; V2 `Plugin.define` (Effect `execute.before`/`after`); MCP; `SKILL.md` (`.claude/skills/` compat) | `batch` + parallel JS calls inside `execute`; read-only `explore` & `general` subagents | Ordered glob rules (last match wins, default `ask`, `.env` guard); sandboxed JS `execute` runtime (no raw FS/imports) | `truncate.ts` (2,000 lines / 50KB); LSP diagnostics on edit; backward **`SessionCompaction.prune()`** (`40k` protect / `20k` min) + V2 checkpoints | **V2 sandboxed JS Code Mode (`execute`), Effect plugin hooks & backward model-free output pruning** |
| **Crush**<br>*(`charmbracelet/crush`)* | Go single binary (Bubble Tea, SQLite, `charm.land/fantasy`) | ~15+ built-ins (`view`, `edit`, `multiedit`, `bash`, `job_output`, `grep`, `glob`, `diagnostics`, `references`, `agentic_fetch`, `todos`) | Go generic struct-tag schemas (`fantasy`); `permissions deny` **hides tools from schema**; dynamic **Docker MCP Catalog** mid-session pulls | `crushrc` (Bash DSL!); MCP (stdio/HTTP/SSE/OAuth) + **Docker MCP Catalog** + **async MCP Channels** (push CI/webhook events into live sessions); `PreToolUse`/`PostToolUse` shell hooks | Explicit **`NewAgentTool` (serial)** vs. **`NewParallelAgentTool` (goroutines + semaphore)**; SQLite `SetMaxOpenConns(1)` | Interactive default; `deny` strictly overrides `allow`; `PreToolUse` input rewriting; `--yolo` bypass | `MaxOutputLength` caps; native `internal/lsp` auto-injecting `<file_diagnostics>` / `<project_diagnostics>`; template summarization | **Type-level parallel opt-in (`fantasy`), native LSP diagnostics injection & event-driven async MCP Channels** |
| **Pi**<br>*(`badlogic/pi-mono`)* | TS monorepo (`pi-ai`, `pi-agent-core`, `pi-tui`, `pi-coding-agent`) | **4 default tools** (`read`, `write`, `edit`, `bash`), <1,000-token system prompt; optional `grep`/`find`/`ls`/`+codemode` | Minimal upfront TypeBox schemas; `pi.setActiveTools()`; opt-in **`codemode: "only"`** hiding all direct schemas behind `api()` | **Anti-MCP in core** (advocates CLI + README / `SKILL.md`); hot-reloadable TS extensions (`pi.registerTool`, `/reload`); 4 modes (TUI/Print/RPC/SDK) | **One-way sequential batch escalation**: if *any* tool in a batch is `sequential`, entire batch runs serially | Zero built-in modals by design; extensions-as-permissions (`permission-gate.ts`, `protected-paths.ts`, Gondolin microVMs) | **Directional truncation** (2k lines / 50KiB): `read` head+pagination vs. `bash` **tail + `/tmp` disk spill**; append-only **tree `.jsonl`** sessions (`/tree`, `/fork`) | **Radical 4-tool minimalism, directional tail+spill truncation, one-way sequential escalation & tree JSONL sessions** |
| **Oh My Pi (`omp`)**<br>*(`can1357/oh-my-pi`)* | TS/Bun + **Rust native core (`pi-natives`)** | **31+ built-ins**: **`hashline` `edit`**, `ast_grep`/`ast_edit`, native LSP, **DAP debuggers**, persistent Python/Bun kernels, `ssh`, `browser`, `task` | **`WireTools` wire-schema pinning** (`commitWireTools`, `wireToolsHash`) + `deferLoading` preventing DeepSeek/Anthropic cache busts; loopback Python/Bun eval | Pi extensions + deep MCP (`!command` auth headers, 401 re-auth) + **cross-harness auto-discovery** (`.claude`, `.cursor`, `.codex`, `.gemini`, `.windsurf`, `.vscode`) | Parallel subagents in **isolated git worktrees** + schema-validated yields + `taskDepth > 0` gating + per-subagent `mcp:` allowlists | Checkpoints, path protection, `lspReadOnly`, `disabledProviders` foreign-config opt-out, strict subagent MCP visibility | Truncation + **`Shake`** oversized-input recovery + shift-change compaction memos & ledgers | **Hashline (`xxh32`) editing (+10× pass rate on weaker models!), `WireTools` cache pinning & git-worktree subagents** |
| **Hermes Agent**<br>*(`NousResearch/hermes-agent`)* | Python (v1.0.0, Dec 2026) — narrow core, extensible edges | 60–85+ tools in logical `toolsets.py`; import-time self-registration (`ToolEntry` + `check_fn` + dynamic schema patching) | **CI-tested prompt-cache surface** (`test_prompt_surface.py`); **3-bridge deferred `Tool Search`** (`tool_search`/`tool_describe`/`tool_call`); **UDS RPC `execute_code`** (`hermes_tools.py`) | MCP client (`tools.include`, env filtering, Sampling); `plugin.yaml` lifecycle hooks; **self-improving `agentskills.io` skills** (`skill_manage` + `skill_ledger.py`); Nous Tool Gateway | `delegate_task` (`MAX_DEPTH=2`, clean context, forced wrap-up, blocks parent memory mutation) | **8-layer security**: 100+ regex approval gates, **fail-closed unattended deny**, `transform_tool_result` scrubbing; **6+ `BaseEnvironment` backends** (Local/Docker/SSH/Modal/Daytona/Vercel/Singularity) | ~50KB `execute_code` stdout cap (max 50 calls, 300s); **dual-layer compression** (50% agent + 85% gateway safety net) | **3-bridge cache-safe `Tool Search`, UDS RPC programmatic execution, CI cache tests & closed-loop self-authoring skills** |
| **HKUDS Nanobot**<br>*(`HKUDS/nanobot`)* | Pure Python (~3.5K–4K LoC) | ~15+ atomic tools (`Tool` with `to_schema`, `validate_params`, `cast_params` in `ToolRegistry`) | Flat `ToolRegistry` + **2-tier `SkillsLoader` progressive disclosure** (compact summary in prompt; full `SKILL.md` fetched via `read_file`) | `MCPToolWrapper` (stdio/HTTP-SSE, `toolTimeout`, `enabledTools`); 4-tier skill discovery + plugins + `disabledSkills` | `SubagentManager` via `MessageBus` (strips `spawn` & `message` tools) | `ExecTool` (`allowPatterns`/`denyPatterns`) + optional **`bwrap`**; `workspace_policy.py`; `network.py` **SSRF guard** | `maxToolResultChars` (16K); error-as-tool-message self-correction (`_recovery_interrupted`); background "Dream" memory consolidation | **Full registry + MCP + 2-tier skills + `bwrap`/SSRF guardrails in ~4K readable LoC** |
| **Obot Nanobot**<br>*(`obot-platform/nanobot`)* | Go *(transitioning to MCP Go SDK / `mmmcp`)* | **Zero custom tool bus** — built-ins (`nanobot.system`), subagents (`nanobot.agent`), workflows (`nanobot.workflows`) are all MCP servers | Per-agent `mcpServers` scoping declaratively wired in `nanobot.yaml` | **Pure MCP Host, Proxy & Multiplexer**: OAuth 2.0, Sampling, **Elicitation**, **MCP-UI (`ui://`)** interactive widgets | Subagents exposed as standard MCP tools (`nanobot.agent`) | Containerized/Docker MCP servers, OAuth 2.0 credential refresh, interactive human elicitation | Typed Go session lifecycle (`Mcp-Session-Id`) | **Protocol homogeneity ("everything is an MCP server") + interactive MCP-UI (`ui://`) & Elicitation** |
| **Mercury Agent & Inception Mercury** | **3A:** TS/Node 22+ daemon (`cosmicstack-labs/mercury-agent`)<br>**3B:** Inception dLLM API (`Mercury 2/2.5/3`) | **3A:** 30–50+ dev tools in `capabilities/registry.ts` + SQLite FTS5<br>**3B:** OpenAI-compat parallel tool calling + `json_schema` | **3A:** Active registry + portable `SKILL.md` + daily token budgets<br>**3B:** **1,000+ tok/s** discrete diffusion decoding + tunable `reasoning_effort` (`instant`→`high`) | **3A:** **Fail-closed MCP** (hidden by default; `Allow All` excludes MCP; `${env:...}` secrets); portable `mercury-agent-skills` | **3A:** `supervisor.ts` + **`file-lock.ts` (R/W locks + deadlock detection)** + persistent `task-board.json` + `resource-manager.ts` | **3A:** `PermissionManager` (Blocked / Auto / Ask Me), folder scoping, daily token caps, fail-closed MCP | **3A:** Chunking/truncation + secret redaction + crash-recovering daemon | **3A: Multi-agent R/W `file-lock.ts` w/ deadlock detection + fail-closed MCP<br>3B: 1,000+ tok/s dLLMs for fast tool-routing/compaction turns** |
| **Prime Agent & `verifiers`**<br>*(`PrimeIntellect-ai`)* | **Rust** core (Oct 2026 rewrite, ~14× cold start) + Python runtime + Linux microVMs | **Single-Tool RLM Paradigm:** 1 persistent **IPython REPL kernel** (`prime-agent-runtime`); `verifiers`: `ToolEnv → StatefulToolEnv → SandboxEnv` | **Zero tool-catalog bloat** (1 REPL schema); files/data live as **Python variables surviving `/compact`**; `verifiers` **`update_tool_args()`** hidden state injection | **Continual Harness (`/refine`)**: evidence-backed reversible CRUD on prompts/skills/memory with **immutable base system prompt**; Python libs/pipes | Code-spawned **`await rlm()`** daemonized worker processes communicating via **A2A `agent_message`** | **Prime Sandboxes:** hardware-isolated Linux **microVMs** booting OCI images (10k+ scale), FS+RAM checkpoint/fork, live CIDR egress firewall, **proxy secret injection**, Prime Tunnels | Append-only **JSONL tree logs** + kernel state surviving `/compact` + daemon crash recovery | **Single-tool persistent IPython RLM (vars survive compaction), `update_tool_args()` hidden DI, `/refine` Continual Harness & forkable microVMs** |

---

## 3. Five Proven Paradigms for Exposing Tools to LLMs

Answering the core question—**"How should an agent system show available tools to LLMs so models discover and use them reliably whenever needed?"**—the industry and literature converged on **five distinct exposure architectures**. Choosing the right one depends on your catalog size, execution environment, and cache budget:

```mermaid
flowchart TD
    Q["How many tools / APIs does your agent need?"]
    Q -->|"≤ 15 core tools + local shell"| P1["Paradigm A: Minimal Core + Skills / CLI<br/>(Pi, Vercel d0, HKUDS Nanobot, mcp2cli)"]
    Q -->|"15–50 tools, fixed workflows"| P4["Paradigm D: Curated Task Subsets / Logit Masking<br/>(Stripe ~15/500, OpenCode Modes, Manus, PydanticAI)"]
    Q -->|"50–1,000+ heterogeneous tools (MCP/SaaS)"| P2["Paradigm B: Static Prefix + Deferred Discovery<br/>(Claude ToolSearch, Hermes 3-Bridge, FastMCP BM25, MCP-Zero, Tool Attention)"]
    Q -->|"100–10,000+ APIs OR heavy data loops/joins"| P3["Paradigm C: Code Mode / Single-Tool REPL<br/>(Cloudflare Code Mode, OpenCode execute, Anthropic PTC, Prime RLM, Monty)"]
    Q -->|"Multi-team / Enterprise / Remote OAuth"| P5["Paradigm E: Protocol-Homogeneous Gateway<br/>(Obot Nanobot, Goose, AgentGateway, ToolHive, IBM Context Forge, UTCP)"]
```

### Detailed Trade-Off Matrix

| Exposure Paradigm | Static Prefix Sent on Turn 1 | How Remaining Tools Are Discovered | KV-Cache Preserved? | Verified Token Impact | Where It Shines / Where It Breaks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Minimal Core + Skills / CLI** | 2–6 primitives (`read`, `write`, `edit`, `bash`) + ~75–100 token `SKILL.md` frontmatter | Agent reads `SKILL.md` or runs `<cli> --help` on demand (`mcp2cli`, `mcporter`, Cursor files) | **Yes (100%)** | **96–99%** cut vs. naive MCP (`18K → 225` tok in Pi; **−46.9%** total in Cursor; Vercel `d0`: **80%→100%** acc, **3.5×** faster) | **Shines:** Local coding/data agents with clean files & shell.<br>**Breaks:** Zero-shell chat apps, multi-tenant OAuth SaaS, strict per-call RBAC. |
| **B. Static Core + Append-Only Deferred Discovery** | 3–8 core tools + 1–3 static meta-tools (`tool_search`, `tool_describe`, `tool_call`) | Agent actively queries BM25/regex/TDWA/state-gated catalog; schemas **appended in tool results** (`tool_reference` / messages) | **Yes** *(never mutates `tools[]` prefix!)* | **85%–98%** schema cut (Anthropic `72K→8.7K`, Opus 4 **49%→74%**; MCP-Zero **98%**; Tool Attention **95%**; TSCG **44–50%** schema compression) | **Shines:** 50–5,000+ dynamic MCP/SaaS tools.<br>**Breaks:** Adds +1 search round-trip; requires strong catalog hygiene (`ToolScope` dedup + negative routing examples). |
| **C. Code Mode / Programmatic Tool Calling / RLM** | 1–2 fixed tools (`search` + `execute`, or 1 IPython REPL) | Agent queries typed API/OpenAPI spec in code and orchestrates loops/filters inside V8 isolate, Monty, UDS RPC, or persistent IPython | **Yes (100%)** | **98.7%–99.9%** cut (Cloudflare **1.17M → ~1K** tokens; Anthropic MCP-Code **150K → 2K**; PTC **−37%**; CodeAct **+20%** success) | **Shines:** Massive APIs, bulk filtering, joins, loops, compaction-surviving variables (Prime RLM).<br>**Breaks:** Needs sandbox infra; weaker models write buggier orchestration scripts; mid-script human approvals require explicit pause boundaries. |
| **D. Curated Task Subsets & Logit Masking** | Task-scoped ~10–20 tools (`Stripe Toolshed`) or static prefixed set (`browser_*`, `shell_*`) | Upfront task router picks a "smaller box" before Turn 1, OR state machine masks invalid tool logits (`Manus`) without touching prefix | **Yes (100%)** | Stripe: **~15 of 500** tools shipping **1,300+ PRs/wk**; Manus: **10×** cached input savings ($3.00→$0.30/M) | **Shines:** Predictable, high-volume workflows (CI bots, support agents, mode-gated `plan`/`build`).<br>**Breaks:** Open-ended exploration where required tools aren't knowable before Turn 1; logit masking unavailable on some closed APIs. |
| **E. Protocol-Homogeneous Gateway (`MCP` / `UTCP`)** | Virtual server endpoint federating MCP, REST, gRPC, and A2A | Gateway applies composable transforms (`Provider → Prefix → RBAC → Search/CodeMode`) or direct native calls (`UTCP`) | Depends on gateway transform (use Search/CodeMode transforms) | Speakeasy Gram: up to **160×** reduction; AgentGateway: **<0.2ms P99** data plane | **Shines:** Multi-tenant enterprise governance, OBO OAuth, zero-code legacy REST/gRPC reflection, async MCP Channels.<br>**Breaks:** Adds control-plane ops overhead for single-user local scripts. |

> **Anti-Pattern to Avoid:** **Naive per-turn client-side Tool-RAG** (mutating the top-level `tools[]` array every turn via `activeTools` or accepting unbuffered MCP `notifications/tools/list_changed`) **busts KV-caches on every turn** and confuses the model when past turns reference vanished tools. Always keep the top-level `tools[]` prefix immutable during a turn sequence—push dynamically discovered schemas into the **append-only message tail** (`tool_reference`, `tool_describe`, file reads, or `search()` outputs) or pin wire schemas explicitly (`omp`'s `WireTools`).

---

## 4. The 7 Laws of Modern Agent Tool Systems

Cross-referencing all 10+ agents, 39 academic papers, 25 engineering blogs, and 27 OSS projects reveals **seven battle-tested laws**:

### Law 1: KV-Cache Prefix Stability Is a P0 Tool-Registry Invariant
- **Evidence:** Manus (~50 tool calls, 100:1 in:out ratio) measured a **10× input cost penalty** on cache misses ($3.00/M vs. $0.30/M); OpenAI Codex proved cache misses degrade multi-turn loops from $O(N)$ to $O(N^2)$; Claude Code triggers **P0 SEVs** on cache regressions; Hermes enforces prefix immutability in CI (`tests/ci/test_prompt_surface.py`); Oh My Pi introduced **`WireTools`** (`commitWireTools` / `wireToolsHash`) specifically to stop background MCP updates from mutating wire schemas silently.
- **Rule:** Static prefix first (deterministic JSON key ordering, no live timestamps, pinned tool array) → dynamic tail last (append-only `tool_reference`, config deltas as trailing messages, cache-safe forking for subagents/compaction/classifiers).

### Law 2: Tool Ergonomics Beats Tool Count (and Even Model Upgrades)
- **Evidence:** Swapping *only* the file-edit wire contract to **`hashline`** (`xxh32` line anchors) in Oh My Pi jumped Grok Code Fast 1 from **6.7% → 68.3% (~10.2×)** across 15 benchmarked LLMs; Anthropic's `input_examples` jumped complex parameter accuracy **72% → 90%**; agent-assisted ACI iteration lifted Slack (**67.4% → 80.1%**) and Asana (**79.6% → 85.7%**); Vercel removing 80% of tools (17 → 2) jumped accuracy **~80% → 100%** and cut latency **3.5×**; OpenAI/Glean's **negative routing examples** (*"Don't call when..."*) cured a **20% trigger-drop regression** from overlapping skills; Oracle's `ToolScope` offline semantic merging lifted selection accuracy **+8.38% to +38.6%**.
- **Rule:** Invest heavily in high-frequency primitives (editing anchors, LSP diagnostics, *poka-yoke* absolute paths, parameter canonicalizers), merge redundant tools before indexing, include concrete `input_examples` + explicit *"Don't call when..."* boundaries, and return **actionable error messages** with precondition hints (`ToolSandbox`, `is_error: true`).

### Law 3: Keep Intermediate Data & Bulky Tool Outputs Out of LLM Context
- **Evidence:** Anthropic's MCP Code Execution cut a multi-step workflow **150K → 2K tokens (98.7%)**; Cloudflare Code Mode compressed 2,500+ endpoints to **~1K tokens (99.9%)**; Anthropic's `response_format: concise` uses **~1/3** the tokens of `detailed`; `Coca-Cola` (2026) action-preserving observation encoding cut tokens **70%–89%**.
- **Rule:** Combine four complementary controls:
  1. **Dual-channel outputs (`toModelOutput`):** Full structured payload goes to UI/state/variables; compact summary goes to the LLM.
  2. **Programmatic execution (Code Mode / UDS RPC / persistent REPL):** Keep loops, filtering, and raw datasets in sandbox RAM (`Monty`, V8 isolate, IPython).
  3. **Directional truncation + lossless disk/log spill:** Converged industry default is **~2,000 lines / 10K–50KB** using **head+tail (middle-out)** or **tail truncation for shell** (preserving stack traces/exit codes!) while spilling the full raw output losslessly to disk (`/tmp/...` or append-only event log) with a readable pointer.
  4. **Multi-tier context lifecycle:** Lossless spill → model-free cache-aware pruning (`Microcompact` / `toolResultPruner` / proportional window thresholds) → integrity-checked compaction (`surfaceOp: replace` + disk re-injection of durable anchors) → optional clean resets (`Discard-all`).

### Law 4: Separate Capabilities, Procedures, and Delegation
- **Evidence:** Dumping workflows into tool descriptions bloats schemas, while wrapping every CLI as a custom MCP server wastes tokens and breaks Unix pipes (Mario Zechner, Simon Willison, Philipp Schmid).
- **Rule:** Layer cleanly across four distinct abstractions:
  - **Capabilities (Atomic & Workflow Tools):** Stateless **MCP** (Streamable HTTP) or **UTCP** (zero-proxy direct native REST/gRPC/CLI) + in-process MCP for host tools.
  - **Procedures (Playbooks):** **`SKILL.md` (`agentskills.io`)** 3-tier progressive disclosure (~100 tokens metadata → full body on match → scripts lazily), supporting explicit tool/MCP dependencies (Codex) and isolated `context: fork` execution (Claude Code).
  - **Delegation (Subagents & Peer Agents):** **A2A (`AgentCard`)** across trust boundaries; local subagents with strict **capability scoping** (`disallowedTools` > `tools`, stripping recursive `spawn`/parent-memory/chat-send, per-subagent `mcp:` allowlists, max depth) and **concurrency isolation** (OMP git worktrees or Mercury R/W `file-lock.ts` + deadlock detection).
  - **UI / Client Boundary:** **ACP / Codex App Server** JSON-RPC + **MCP-UI (`ui://`)** / **Elicitation** for structured permissions and interactive components.

### Law 5: Partition Tool Concurrency Explicitly and Stream Execution
- **Evidence:** Claude Code's `StreamingToolExecutor` + `isConcurrencySafe`, Codex's Rust `RwLock` + `supports_parallel`, Crush's `NewAgentTool` vs. `NewParallelAgentTool` semaphore, and Pi's one-way sequential batch escalation all solve the exact same race condition.
- **Rule:** Require every registered tool to declare explicit behavioral metadata: `readOnly`, `concurrencySafe` / `supportsParallel`, `idempotent`, `destructive`, `costTier`. Dispatch tools **as soon as each tool-call JSON block finishes streaming**, acquiring shared read locks for parallel-safe tools and exclusive write locks (or serial batch fallback) for mutating tools.

### Law 6: Security Must Be Structural, Never Prompted
- **Evidence:** `ToolEmu` (23.9% severe GPT-4 failures without adversaries), `InjecAgent` (24%–48% ASR), `MCPSecBench` (>85% of 17 attacks compromise major hosts), and `MCPTox` (inverse safety scaling: `o1-mini` 72.8% ASR, `Claude 3.7 Sonnet` <3% refusal) prove prompt-level alignment cannot defend tool systems. Meanwhile, developers rubber-stamp **93% of manual approval prompts** (Anthropic).
- **Rule:** Enforce **five structural security layers**:
  1. **Supply-Chain Pinning (`ETDI` + `ScaleMCP` + `MCP-Guard`):** Compute **SHA-256 hashes** over every external MCP `(server_id, name, version, description, schema)` to block silent rug pulls; run a 3-stage descriptor scanner (static → fine-tuned embedding classifier → LLM arbitrator) on ingestion; fail closed by default on new MCP servers (Mercury).
  2. **Invisible DI & Host-Boundary Secrets (`PydanticAI` / `verifiers` / `Gondolin` / `Microsandbox`):** Strip auth tokens, tenant IDs, and sandbox handles completely from LLM schemas (`RunContext`, `InjectedState`, `update_tool_args()`); never put raw API keys in guest VM env vars—inject credentials strictly at the **host egress proxy** bound to per-secret domain allowlists + SSRF/RFC1918 blocking.
  3. **Deterministic Policy DSL + Hierarchical Scopes (`Codex Starlark` + `Progent` + `MiniScope`):** Express argument-level policies in an offline-testable DSL (`forbidden > prompt > allow`), enforce **monotonic confinement** (privileges can only shrink mid-run, never expand), hide denied tools from the schema, and group human approvals into **hierarchical capability scopes** (cutting approval fatigue by **43%–89%**).
  4. **Data/Control Separation & Asymmetric Screening (`CaMeL` + `FIDES` + `Claude Auto Mode`):** Break Willison's **Lethal Trifecta**. Screen pending calls with a cache-sharing 2-stage classifier, screen untrusted tool *outputs* with a **Prompt-Injection Probe** or tool-less **Quarantined Extractor LLM (`Q-LLM`)**, and pass confidential data between tools via **opaque runtime handles (`$var_1`)** with taint/IFC labels.
  5. **Fail-Closed Tiered Sandboxing Covering the Full Process Tree:** Throw `SANDBOX_UNAVAILABLE` rather than falling back to host execution (DeepSeek Harness). Close the **process boundary gap** by confining not just `bash`, but also `stdio` MCP servers, hooks, and LSP binaries. Match sandbox weight to workload: **Pydantic Monty / V8 Isolates** ($\mu$s–ms) for Code Mode → **WASI** (<1ms) for untrusted plugins → **`libkrun` / Firecracker MicroVMs** (Gondolin, Microsandbox, E2B, Prime Sandboxes) for full OS/shell execution.

### Law 7: Event-Sourced State, Durable Deferral & Multi-Axis Continuous Evals
- **Evidence:** DeepSeek Harness's `SessionEventMap` + `surfaceOp`, Pi/Prime Agent's append-only JSONL trees, PydanticAI's `DeferredToolRequests`, DeepSeek-V3.2's intra-turn thinking retention, and `BFCL` / `ToolSandbox` / `$\tau$-bench` $\text{pass}^k$.
- **Rule:**
  - Persist all turns, raw tool payloads, and injected instructions in an **immutable append-only event log**; project the LLM context window non-destructively so replays, forks, audits, and RL trajectory exports are lossless.
  - Model human approval, frontend actions, and **JIT OAuth consent** (Arcade.dev / MCP URL-mode elicitation) as **serializable pause/resume states** (`DeferredToolRequests`) rather than holding live threads/sockets open.
  - Preserve `reasoning_content` across tool calls *within* a user turn and discard it across *new* user turns (DeepSeek-V3.2).
  - Evaluate tool systems continuously across **5 axes**: (1) AST schema validity (`BFCL`), (2) **$\text{pass}^k$ reliability** (`$\tau$-bench`), (3) decomposed step reward (`ToolRL`), (4) stateful milestone/abstention/precondition handling (`ToolSandbox`), and (5) Utility vs. Attack Success Rate (`AgentDojo` / `MCPSecBench`). Use fast auxiliary models (e.g., Flash-class or dLLMs like Mercury, or RL-trained routers like `ToolOrchestra`) for tool-routing and distillation turns.

---

## 5. Reference Architecture Blueprint: Next-Generation Agent Tool Management System

If you are building your own **Agent Tool Management System** (whether as a reusable SDK/daemon, a coding agent harness, or a multi-agent platform), here is the unified 6-layer reference architecture synthesizing the strongest verified designs from this research:

```mermaid
flowchart TB
    subgraph L6["Layer 6: Observability, Offline Evals & Self-Improvement"]
        O1["OpenTelemetry Spans + Event Log Replay"]
        O2["Eval Harness: BFCL AST · τ-bench pass^k · AgentDojo ASR"]
        O3["Online Adaptation: ToolNet Edge Weights · Online Tool RAG · /refine Skills"]
    end

    subgraph L5["Layer 5: Context & Output Lifecycle Engine"]
        C1["Dual-Channel toModelOutput Split (UI/State vs. LLM Summary)"]
        C2["Directional Middle-Out / Tail Truncation + Lossless Disk/Log Spill"]
        C3["Event-Sourced surfaceOp Projection + Cache-Aware Pruning & Compaction"]
        C4["Turn-Scoped Thinking Retention (Keep Intra-Turn / Drop Across User Turns)"]
    end

    subgraph L4["Layer 4: Execution, Concurrency & Tiered Sandbox Runtime"]
        E1["Streaming Dispatch + RwLock Concurrency Scheduler (readOnly vs. mutating)"]
        E2["Durable Deferral Engine (HITL Approval / JIT OAuth / MCP Elicitation)"]
        E3["Tiered Sandboxes: Monty/V8 (µs-ms) · WASI (<1ms) · MicroVM (libkrun/Firecracker)"]
        E4["Host-Boundary Proxy: Secret Substitution · Domain Egress Allowlist · SSRF Guard"]
    end

    subgraph L3["Layer 3: Security, Policy & Information-Flow Kernel"]
        S1["PreToolUse / PostToolUse Hooks (updatedInput / updatedToolOutput)"]
        S2["Deterministic Policy DSL (Starlark / Progent Monotonic Rules + MiniScope)"]
        S3["Asymmetric Screening: 2-Stage Action Classifier + Tool-Result PI Probe / Q-LLM"]
        S4["Invisible DI (RunContext / update_tool_args) + IFC Taint & Opaque $Handles"]
    end

    subgraph L2["Layer 2: Cache-Safe Discovery, Gating & Exposure Engine"]
        D1["Immutable Wire Prefix Commitment (WireTools Hash + CI Prefix Guard)"]
        D2["State-Aware Precondition Gating (Tool Attention) + Mode/Subagent Scoping"]
        D3["Pluggable Exposure Strategy: Minimal+Skills | 3-Bridge ToolSearch | Code Mode"]
        D4["Compact Schema Compiler (TSCG) + input_examples + Negative Routing Hints"]
    end

    subgraph L1["Layer 1: Zero-Trust Composable Tool Registry & Protocol Bus"]
        R1["Providers: In-Process Native · MCP (Streamable HTTP/stdio) · UTCP · OpenAPI/gRPC · A2A"]
        R2["Composable Toolset Algebra: Prefix → Transform → Dedup (ToolScope) → Session RBAC"]
        R3["Supply-Chain Integrity: SHA-256 Schema Pinning (ETDI) + 3-Stage Ingestion Scanner"]
        R4["Multi-Field Semantic Index (TDWA + Synthetic Queries + BM25 + ToolNet Graph)"]
    end

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L6 -.->|"Online Feedback & Eval Updates"| L1
```

### Core Data Contract for a Registered Tool

Every tool entering Layer 1 (whether native, MCP, UTCP, CLI, or subagent) should normalize to one strict internal descriptor:

```typescript
interface ToolDescriptor<TInput, TOutput, TDeps> {
  // 1. Identity & Supply-Chain Integrity
  id: string;                     // Namespaced: "core::edit" | "mcp__github__create_issue"
  version: string;
  contentHash: string;            // SHA-256 over (id, version, description, inputSchema) for rug-pull detection
  source: "native" | "mcp" | "utcp" | "skill" | "a2a";

  // 2. LLM-Facing Contract (ACI)
  description: string;            // Explicit positive triggers + "Don't call when..." negative boundaries
  inputSchema: JsonSchema;        // Strictly stripped of injected runtime deps
  outputSchema?: JsonSchema;      // Structured validation (MCP 2025-06+ / Mastra)
  inputExamples?: TInput[];       // 1-3 concrete few-shot payloads (+18 pp accuracy)
  deferLoading?: boolean;         // True -> hidden from Turn-1 prefix, exposed via ToolSearch / CodeMode

  // 3. Runtime & Concurrency Metadata
  annotations: {
    readOnly: boolean;            // Drives auto-allow policies & parallel scheduling
    concurrencySafe: boolean;     // Shared read lock vs. exclusive write lock
    idempotent: boolean;
    destructive: boolean;
    costTier?: "free" | "low" | "medium" | "high";
    sandboxTier: "none" | "isolate" | "wasi" | "microvm";
    requiredScopes?: string[];    // Hierarchical MiniScope / OAuth scopes
  };

  // 4. Execution & Dual-Channel Output
  precondition?: (state: SessionState) => boolean | { ready: false; hint: string };
  execute: (input: TInput, ctx: HiddenRunContext<TDeps>, signal: AbortSignal) => Promise<TOutput>;
  toModelOutput?: (raw: TOutput) => ModelToolResult; // Splits rich app/UI output from token-budgeted LLM view
}
```

---

## 6. Build vs. Borrow Matrix & Phased Roadmap

Rather than reinventing solved infrastructure, combine a lean custom core with proven open-source components:

| Subsystem | Best Open-Source Projects to Borrow / Embed | What to Build Custom |
| :--- | :--- | :--- |
| **Tool Connectivity & Registry** | **FastMCP 3.x** (Python Providers/Transforms), **PydanticAI** (`AbstractToolset`), **UTCP** (zero-proxy REST/gRPC), **MCP Go/TS/Py SDKs**, **Agent Skills** (`agentskills.io`) | Unified `ToolDescriptor` with SHA-256 pinning, `WireTools` prefix commitment, and `precondition()` gating |
| **Discovery & Scaling (>30 tools)** | **FastMCP `BM25SearchTransform`**, **Cloudflare `@cloudflare/codemode`**, **Pydantic Monty** ($\mu$s Rust Python sandbox), **`mcp2cli` / `mcporter`** | Hybrid router choosing Static Core + 3-Bridge `ToolSearch` (`tool_search`/`describe`/`call`) or Code Mode without mutating Turn-1 prefix |
| **Enterprise Federation & Auth** | **AgentGateway** (Rust MCP/A2A proxy), **ToolHive** (K8s vMCP + composite tools), **IBM Context Forge** (gRPC/REST reflection), **ACI.dev** / **Arcade.dev** (JIT OAuth) | Per-tenant policy binding and `HiddenRunContext` invisible dependency injection |
| **Execution Sandboxes** | **Pydantic Monty** / **V8 Isolates** (Code Mode), **Wasmer/WASI** (plugins), **Gondolin** / **Microsandbox** (local `libkrun` microVMs w/ host-side secrets), **E2B** / **Daytona** / **Prime Sandboxes** (cloud microVMs) | Fail-closed `SandboxSeam` wrapping the entire untrusted process tree (`bash` + `stdio` MCP + hooks) |
| **Policy & Security** | **`@anthropic-ai/sandbox-runtime`**, **Codex `execpolicy`** (Starlark rules design), **CaMeL** / **Progent** / **MCP-Guard** patterns | `PreToolUse` / `PostToolUse` hook pipeline, opaque `$handle` data passing, and asymmetric PI probe on untrusted outputs |
| **Coding Primitives (if coding agent)** | **Oh My Pi `hashline`** edit anchor concept, **Crush `internal/lsp`** auto-diagnostics, **DeepSeek Harness** `SessionEventMap` + `surfaceOp` | Domain-specific *poka-yoke* high-frequency tools tuned via multi-trial evals |

### Recommended 3-Phase Implementation Roadmap

1. **Phase 1 — Clean, Cache-Safe Core (MVP, ~2–4 weeks):**
   - Implement the normalized `ToolDescriptor`, **immutable append-only event log** (`surfaceOp` projection), and **invisible dependency injection** (`RunContext`).
   - Ship a **minimal static core** (4–8 high-ergonomics tools + `SKILL.md` 3-tier progressive disclosure) with **wire-schema hashing** (CI-tested KV-cache invariance).
   - Add **streaming dispatch + `RwLock` concurrency** (`concurrencySafe`), **directional truncation + lossless disk spill**, and **structured self-correcting error returns**.
   - Enforce `PreToolUse` / `PostToolUse` hooks + deterministic `deny > ask > allow` rules (hiding denied tools from the schema) + fail-closed OS sandboxing (`bwrap`/Seatbelt).

2. **Phase 2 — Scaling to 100–5,000+ Tools & Multi-Agent Workflows (v2):**
   - Add **Composable Toolset Transforms** (namespace prefixing, RBAC visibility filtering, `ToolScope`-style deduplication) and **append-only 3-bridge deferred discovery** (`tool_search` via BM25 + TDWA embeddings, `tool_describe` with TSCG compact schemas + `input_examples`, `tool_call`).
   - Add **Code Mode** backed by **Pydantic Monty** or **V8 Isolates** for multi-step batching and local filtering, plus `toModelOutput` dual-channel payload splitting.
   - Add **subagent capability scoping** (`disallowedTools` precedence, `MAX_DEPTH`, `mcp:` allowlists) and **concurrency isolation** (git worktrees or R/W `file-lock` with deadlock detection).
   - Add **durable deferral** (`DeferredToolRequests` + MCP Elicitation) for HITL approvals and JIT scoped OAuth.

3. **Phase 3 — Zero-Trust Enterprise Security & Continuous Self-Optimization (v3):**
   - Implement **ETDI SHA-256 manifest pinning** + **3-stage ingestion scanning** (`MCP-Guard`) to defeat MCP tool poisoning and rug pulls.
   - Add **host-boundary secret substitution + egress domain allowlists** (Gondolin/Microsandbox pattern), **monotonic argument policies** (Starlark/Progent), **hierarchical permission scopes** (MiniScope), and **P-LLM / Q-LLM + IFC taint handles** (CaMeL/FIDES) wherever untrusted external content meets write/egress tools.
   - Wire up continuous evaluation (`BFCL`, `ToolSandbox`, `$\tau$-bench` $\text{pass}^k$, `AgentDojo`) and online adaptation (`ToolNet` transition priors, online Tool RAG alignment, and bounded `/refine` skill updates anchored to an immutable base prompt).
