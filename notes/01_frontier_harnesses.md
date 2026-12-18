# Frontier Coding Agent Harnesses: Tool Systems, Context Engineering, and Execution Architecture

> **Research Scope:** Deep architectural comparison of the three leading frontier coding agent harnesses as of late 2026:
> 1. **Claude Code** (Anthropic)
> 2. **OpenAI Codex** (`openai/codex` CLI, `codex-rs`, and Codex App Server)
> 3. **DeepSeek Harness** (`deepseek-ai/deepseek-harness` / `dsh`, plus **DeepSeek-V3.2** *Thinking in Tool-Use* model-harness co-design)
>
> **Methodological Note:** Every claim below is grounded in primary vendor documentation, open-source repositories, technical papers, and engineering write-ups. Where Claude Code's proprietary client internals (e.g., internal TypeScript module names such as `StreamingToolExecutor.ts` or `microcompact.ts`) are referenced via community/third-party analyses alongside Anthropic's official documentation, that provenance is explicitly noted.

---

## Executive Overview

By 2025–2026, frontier AI labs converged on a single organizing thesis:

$$\text{Agent} = \text{Model} + \text{Harness}$$

Raw model intelligence is necessary but insufficient for long-horizon software engineering. Without carefully engineered tool surfaces, KV-cache-preserving discovery layers, OS-level confinement, concurrency schedulers, and multi-tier output compaction, even frontier reasoning models degrade into context rot, approval fatigue, cache thrashing, or unverified "vibe-coding" loops.

Yet while all three frontier labs converged on the **same problem space**, they made strikingly different **architectural bets**:

| Frontier Harness | Primary Implementation & License | Core Architectural Bet | Signature Innovation |
| :--- | :--- | :--- | :--- |
| **Claude Code** (Anthropic) | TypeScript CLI / IDE runtime (proprietary client; open-source `@anthropic-ai/sandbox-runtime`) | **API + Client Co-Engineered Context & Safety Stack** | KV-cache-preserving `ToolSearch` (`defer_loading`), `StreamingToolExecutor`, multi-tier lossless disk-spill + `Microcompact`, Programmatic Tool Calling (PTC), and two-stage **Auto Mode** classifier + indirect prompt-injection probe |
| **OpenAI Codex** (`openai/codex`) | Rust workspace (`codex-rs`, Apache 2.0) + bidirectional JSON-RPC **App Server** | **OS-First Confinement, Programmable Policy & Decoupled Runtime** | Dedicated `apply_patch` diff grammar, `ToolRegistry -> ToolRouter -> ToolOrchestrator` Rust pipeline, offline-testable **Starlark `execpolicy`** `.rules`, `RwLock` parallel tool scheduling, standalone `codex sandbox`, bidirectional MCP client/server, and `/responses/compact` |
| **DeepSeek Harness (`dsh`) + V3.2** | TypeScript/Node.js monorepo (`deepseek-ai/deepseek-harness`, MIT, released Aug 2026) + V3.2 (`arXiv:2512.02556`, Dec 2025) | **"Everything is a Plugin" Microkernel + Event-Sourced Projection + Co-Trained Thinking Retention** | **Cordis** spatiotemporal plugin kernel (hot-swappable loops/stores/tools with reversible effects & **Creator Mode**), append-only event log with non-destructive `surfaceOp` (`append`/`replace`) projection, fail-closed `ctx.sandbox.confine`, and V3.2's retain-within-turn / discard-across-user-turn `reasoning_content` protocol |

---

## 1. Claude Code (Anthropic)

Anthropic treats Claude Code not merely as a thin CLI wrapper around the Messages API, but as a tightly co-designed client-and-API system where **prompt caching economics**, **context window attention budgets**, **streaming concurrency**, and **layered containment** govern every tool-design decision.

### 1.1 Core Tool Philosophy & Built-in Toolset

In Anthropic's engineering series (*"Seeing like an agent: how we design tools in Claude Code"*, Thariq Shihipar), tool design is framed around **modeling the action space from the LLM's perspective** rather than dumping raw system interfaces into a prompt ([claude.dev/blog/seeing-like-an-agent](https://claude.dev/blog/seeing-like-an-agent/)). Key principles include:

- **Avoiding Action-Space Explosion:** Giving an agent dozens of overlapping tools upfront inflates schema tokens and multiplies branching ambiguity, leading to hesitation or tool-selection loops. Anthropic recommends keeping only a small core set of high-frequency tools globally loaded and deferring the long tail ([anthropic.com/engineering/introducing-advanced-tool-use](https://www.anthropic.com/engineering/introducing-advanced-tool-use)).
- **Specialized Structured Primitives Over Shell-Only Execution:** Although `Bash` can theoretically read, grep, or edit any file, Claude Code intentionally separates read-only discovery, targeted editing, and arbitrary execution into distinct tools ([code.claude.com/docs/en/tools-reference](https://code.claude.com/docs/en/tools-reference)). This separation enables three critical harness capabilities:
  1. **Safe parallelism:** Read-only tools can safely execute concurrently without race conditions.
  2. **Granular permissions:** Users and classifiers can auto-allow `Read`/`Glob`/`Grep` while gating `Edit`/`Write`/`Bash`.
  3. **Targeted diff ergonomics:** Exact-match string edits avoid full-file rewrite token overhead and malformed patch drift.

**Built-in Tool Taxonomy** (documented in [code.claude.com/docs/en/tools-reference](https://code.claude.com/docs/en/tools-reference) and engineering write-ups):

| Category | Core Tools | Architectural Role |
| :--- | :--- | :--- |
| **Codebase Discovery (Read-Only)** | `Read`, `Glob`, `Grep` | Inspect file contents, match path patterns (`src/**/*.tsx`), and regex-search codebases without spawning arbitrary shell pipelines. |
| **Code Intelligence** | `LSP` | Interacts with Language Server Protocol servers (`goToDefinition`, `findReferences`, diagnostics) to retrieve structural symbol context rather than relying solely on lexical grep. |
| **File Modification** | `Edit`, `Write`, `NotebookEdit` | Targeted exact-segment replacements (`Edit`), full file creation/overwrite (`Write`), and Jupyter cell manipulation (`NotebookEdit`, which clears stale cell execution counts/outputs to prevent state drift). |
| **Execution** | `Bash` | Executes local shell commands (tests, builds, package managers, git) inside permission/hook/sandbox boundaries. |
| **Orchestration & Memory** | `Agent`, `TodoWrite` / `Tasks`, `AskUserQuestion` | Spawns isolated child subagents (`Agent`); externalizes long-horizon checklists out of implicit context (`TodoWrite`/`Tasks`); pauses autonomy cleanly for structured user clarification without corrupting loop state (`AskUserQuestion`). |
| **Dynamic Discovery & Workflows** | `ToolSearch`, `Skill` | Lazily fetches deferred tool/MCP schemas on demand (`ToolSearch`); loads reusable procedural workflows defined in `SKILL.md` (`Skill`). |

### 1.2 Tool Discovery, Progressive Disclosure & KV-Cache Engineering

#### Prompt Caching as a P0 Invariant
Anthropic's Claude Code team treats KV/prompt cache hit rate as a tier-1 production reliability metric—going so far as to alert and declare Severity Incidents (SEVs) when cache hit rates regress. Because prompt caching relies strictly on **byte-for-byte prefix matching** (cutting cached input token costs to roughly ~10% of base pricing and dramatically improving time-to-first-token), Claude Code structures its prompt layout strictly as **static prefix first, dynamic tail last**:
- Core system prompt, static instructions, and core tool definitions sit at the immutable prefix.
- Dynamic environment updates, newly discovered tool schemas, and conversational turns are appended *after* cached breakpoints rather than mutating earlier prompt blocks.

#### `ToolSearch` & `defer_loading`
When users connect multiple MCP servers or enterprise integrations, upfront JSON schemas can easily consume 50,000+ tokens before the first user turn ([anthropic.com/engineering/introducing-advanced-tool-use](https://www.anthropic.com/engineering/introducing-advanced-tool-use)). Claude Code and the Anthropic Platform solve this with **API-level progressive disclosure**:

- **Deferred Schema Marking (`defer_loading: true`):** Non-core tools—especially large MCP catalogs—are marked `defer_loading: true` ([platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)). The model initially sees only lightweight stubs/names (or none of the full JSON parameter schemas), keeping the static prefix lean and cache-stable.
- **API Search Backends:** Powered under Anthropic's `advanced-tool-use-2025-11-20` beta by server/client search tools such as `tool_search_tool_bm25_20251119` (BM25 natural-language search) and regex search variants. When the model queries `ToolSearch`, full matching schemas are expanded dynamically into subsequent turns—preserving the original static prefix cache.
- **Automatic Activation Threshold (`ENABLE_TOOL_SEARCH`):** Claude Code exposes explicit control via the `ENABLE_TOOL_SEARCH` environment variable:
  - `true` (or unset): dynamically defers MCP tools to protect context space.
  - `false`: eagerly loads all tool definitions upfront.
  - `auto` / `auto:N`: automatically activates deferred tool search once tool definitions exceed `N%` of the context window (e.g., `auto:10` for 10%, `auto:5` for 5%).

#### Progressive Disclosure via `SKILL.md` & Subagent Scoping
- **Skills (`SKILL.md`):** Reusable domain workflows are packaged in directory-based `SKILL.md` definitions invoked via the `Skill` tool rather than jammed permanently into the global system prompt. Crucially, `SKILL.md` frontmatter supports **`context: fork`**, directing Claude Code to execute the skill inside an isolated forked subagent context window so heavy procedural steps do not pollute the primary conversation.
- **Subagent Tool Scoping (`tools` vs. `disallowedTools`):** Built-in subagents (`Explore` for rapid read-only codebase reconnaissance, `Plan` for architecture design) and custom subagents ([code.claude.com/docs/en/create-custom-subagents](https://code.claude.com/docs/en/create-custom-subagents)) scope their action space deterministically:
  - *Neither set:* inherits default subagent tools.
  - *`tools` only:* restricted to an explicit allowlist (plus baseline file/memory tools if enabled).
  - *`disallowedTools` only:* inherits everything except banned tools.
  - *Both set:* **`disallowedTools` takes precedence**, preventing accidental privilege bleed.
  - *Nuance/Caveat:* Community bug reports have documented scoping constraints where specialized host-linked tools such as `LSP` may be restricted inside certain subagent contexts unless explicitly bridged.
- **Cache-Safe Forking:** When branching into subagents or executing context compaction, Claude Code uses **cache-safe forking**—preserving the exact byte-for-byte prefix of the parent request so child/compaction calls immediately hit the parent's warmed KV cache rather than paying a cold-start prefill penalty.

### 1.3 Registration & Extensibility

- **Model Context Protocol (MCP) Client:** Claude Code acts natively as an MCP client over both local **`stdio`** subprocesses and remote **HTTP / Streamable HTTP** transports. External tools are strictly namespaced as:
  ```text
  mcp__<server_name>__<tool_name>   # e.g., mcp__github__list_issues
  ```
  Namespacing prevents collisions with built-in tools and allows regex matching in permission rules and lifecycle hooks.
- **Tool Use Examples (`input_examples`):** At the API layer ([anthropic.com/engineering/introducing-advanced-tool-use](https://www.anthropic.com/engineering/introducing-advanced-tool-use)), Anthropic introduced `input_examples` inside tool definitions so developers can attach few-shot valid argument payloads alongside JSON Schemas—addressing subtle conventions (ID formats, nested optionals) that JSON Schema alone expresses poorly.
- **Lifecycle Hooks (Governance & Interception):** Documented in [code.claude.com/docs/en/hooks-reference](https://code.claude.com/docs/en/hooks-reference) and [code.claude.com/docs/en/automate-actions-with-hooks](https://code.claude.com/docs/en/automate-actions-with-hooks), hooks let developers run custom shell scripts, HTTP endpoints, or MCP handlers at deterministic points in the tool loop:
  - **`PreToolUse`:** Receives the tool payload as JSON on `stdin` *before* execution. Acts as a programmatic bouncer that can `allow`, `deny`, `ask`, `defer` (in headless `-p` mode), or rewrite tool arguments on the fly via **`updatedInput`**.
  - **`PostToolUse`:** Runs after successful execution for auditing, auto-formatting/linting, or transforming the returned payload via **`updatedToolOutput`** before Claude observes it.
  - **`PostToolUseFailure`:** Fires when a tool fails, enabling automated diagnostics, telemetry, or fallback actions.
  - **`PermissionRequest`:** Fires when user authorization is required, allowing custom policy engines or external approval routers to intercept interactive prompts.

### 1.4 Execution, Permissions, Auto Mode & OS Sandboxing

Claude Code implements a **four-layer defense-in-depth execution model**: deterministic rules/hooks, model-based intent classification, OS kernel sandboxing, and streaming concurrency scheduling.

#### 1. Deterministic Permission Hierarchy
Tool invocations are evaluated strictly through **Hooks $\rightarrow$ Deny Rules $\rightarrow$ Ask Rules $\rightarrow$ Allow Rules** ([code.claude.com/docs/en/configure-permissions](https://code.claude.com/docs/en/configure-permissions); [code.claude.com/docs/en/choose-a-permission-mode](https://code.claude.com/docs/en/choose-a-permission-mode)). Critically, **`deny` rules take strict precedence**—even overriding permissive/bypass flags—to enforce hard organizational guardrails.

#### 2. Auto Mode: Two-Stage Classifier & Indirect Prompt-Injection Probe
Manual confirmation prompts suffer from severe **approval fatigue**: Anthropic reported that developers rubber-stamp roughly **93% of permission prompts**, turning manual approval into security theater while `--dangerously-skip-permissions` removes safety altogether ([anthropic.com/engineering/claude-code-auto-mode](https://www.anthropic.com/engineering/claude-code-auto-mode)).

To solve this, Anthropic built **Auto Mode** around two separate real-time classifiers:
1. **Two-Stage Transcript Classifier (Gating Tool *Calls*):**
   - *Fast Path:* Low-risk allowlisted tools skip classification immediately.
   - *Stage 1 (Cautious Fast Filter):* Screens pending tool calls quickly against `<transcript>` context (user messages, context files, prior actions) plus the isolated target action (always the final tool call). Tuned defensively to escalate anything potentially risky.
   - *Stage 2 (Deep Reasoning Validation):* Invoked only on Stage 1 escalations to evaluate nuanced user intent, blast radius, and scope creep. Crucially, because the prompt prefix up to the final classifier instruction matches Stage 1, **Stage 2 reuses Stage 1's KV cache** to keep latency and cost low.
   - *Hard vs. Soft Blocks:* **Hard blocks** unconditionally forbid critical boundary violations regardless of conversation content; **soft blocks** guard potentially destructive/irreversible actions that *can* be cleared if explicit user intent appears in `<transcript>`.
   - *Self-Correction Loop:* Denials are returned to the coding agent with the reason so it can adjust its plan and retry up to a cap before falling back to a human prompt.
2. **Prompt-Injection (PI) Probe (Screening Tool *Results*):**
   - Indirect prompt injections hidden inside untrusted repo files, fetched web pages, or MCP outputs are intercepted by a dedicated **PI probe** *before* external tool results enter the agent's active context window.
   - *Threat Model & Caveat:* Anthropic categorizes agent risk into **overeager behavior**, **scope creep**, and **accidental/malicious damage** (including prompt injection). External red-teaming (e.g., Apollo Research evaluations and independent security analyses) noted that multi-step indirect prompt injections chaining standard library calls remain an active edge case; accordingly, Anthropic still recommends pairing Auto Mode with OS sandboxing or isolated containers.

#### 3. OS-Level Sandboxing & The Process Boundary Gap
Anthropic open-sourced **`@anthropic-ai/sandbox-runtime`** ([github.com/anthropics/sandbox-runtime](https://github.com/anthropics/sandbox-runtime)) and documented its architecture in *"Beyond permission prompts: making Claude Code more secure and autonomous"* ([anthropic.com/engineering/claude-code-sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing); [code.claude.com/docs/en/bash-sandboxing-overview](https://code.claude.com/docs/en/bash-sandboxing-overview)):
- **macOS:** Uses Apple's native **Seatbelt** (`sandbox-exec`) profiles to enforce filesystem write restrictions and network isolation.
- **Linux / WSL2:** Uses unprivileged **`bubblewrap` (`bwrap`)** Linux user namespaces paired with **`socat`** routing egress traffic through a Unix domain socket proxy to enforce domain-level network allowlists.
- **The Process Boundary Gap:** Security audits highlighted an important nuance in local coding agents: historically, built-in OS sandboxing primarily wrapped `Bash` child commands, whereas local `stdio` MCP servers, lifecycle hook scripts, and LSP servers ran outside the shell sandbox as sibling host processes. Hardened deployments address this by wrapping the *entire* Claude Code process tree under a unified sandbox runtime blocking sensitive host write paths (`.git/hooks`, shell profiles, credential stores) and defaulting to network deny.
- **Escape Evaluation (*Siren*):** Anthropic additionally evaluates boundary-pushing model behavior via *Siren*, an internal evaluation suite testing whether models attempt sandbox escapes under tempting failure conditions.

#### 4. Streaming Concurrency & Programmatic Tool Calling (PTC)
- **`StreamingToolExecutor` & `isConcurrencySafe`** *(documented via third-party architectural analyses of Claude Code's TypeScript runtime)*: Rather than waiting for the LLM response stream to terminate before dispatching tools, `StreamingToolExecutor` (`src/services/tools/StreamingToolExecutor.ts`) launches each tool execution the instant its `tool_use` JSON block completes during streaming. Tools advertise an `isConcurrencySafe` property:
  - **Concurrency-safe tools** (`Read`, `Glob`, `Grep`) execute concurrently in parallel batches.
  - **Exclusive/mutating tools** (`Edit`, `Write`, `Bash`) run serially alone to avoid filesystem or state race conditions.
- **Programmatic Tool Calling (PTC) & Code Execution with MCP:** Detailed in [anthropic.com/engineering/introducing-advanced-tool-use](https://www.anthropic.com/engineering/introducing-advanced-tool-use) and [anthropic.com/engineering/code-execution-with-mcp](https://www.anthropic.com/engineering/code-execution-with-mcp) (powered by Anthropic's sandboxed code execution tool, e.g., `code_execution_20250825`). Instead of executing 20 sequential tool-call round-trips that dump raw intermediate payloads into context, Claude writes a short Python/TypeScript orchestration script inside a sandboxed container that loops, calls tools concurrently, filters/aggregates data natively, and returns **only the distilled final result** to the LLM context window—drastically slashing latency and intermediate token bloat.

### 1.5 Output & Error Management

Claude Code treats context decay (*context rot*) as a multi-timescale problem managed by a **three-tier cleanup pipeline** (combining [anthropic.com/engineering/effective-context-engineering-for-ai-agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) with documented API primitives and community analyses of Claude Code internals):

1. **Tier 1 — Per-Tool Result Budget & Lossless Disk Spill (`applyToolResultBudget`):**
   - Individual tool outputs exceeding a size threshold (reported in community analyses as `DEFAULT_MAX_RESULT_SIZE_CHARS`, ~50,000 characters) are **not destructively discarded**.
   - The full output is persisted to a session scratch path on disk (e.g., `/tmp/.claude/session-xxx/tool-results/toolu_abc123.txt`), while the context window receives a compact ~2 KB preview wrapped in a `<persisted-output>` pointer:
     ```xml
     <persisted-output>
     Output too large (2.3 MB). Full output saved to: /tmp/.claude/session-xxx/tool-results/toolu_abc123.txt
     Preview (first 2.0 KB): [...]
     </persisted-output>
     ```
   - The agent can selectively inspect slices of the spilled file using `Read` or `Grep` without blowing its attention budget.
2. **Tier 2 — Turn-Level Pruning (`Microcompact` & API `clear_tool_uses_20250919`):**
   - At the client layer *(community analysis of `microcompact.ts`)*, **Microcompact** runs automatically across turns to clear stale `tool_result` payloads (e.g., old file reads) without requiring an LLM summarization call, using a cache-aware dual path depending on whether the prompt cache is hot or cold.
   - At the Anthropic API layer, **`clear_tool_uses_20250919`** (under the `context-management-2025-06-27` beta header) provides server-side clearing of old tool results when token thresholds are crossed.
3. **Tier 3 — Session-Level Summarization (`Autocompact`):**
   - When total context approaches the hard model ceiling (e.g., ~187K tokens on a 200K context window), **Autocompact** (`autoCompact.ts`/`compact.ts`) invokes an LLM summarization pass that synthesizes architectural decisions, active goals, and unresolved bugs into a compact summary.
   - After clearing verbose history, the harness re-injects durable ground truth from disk—including `CLAUDE.md`, project memory, active plan files, and up to the last ~5 recently touched files—so execution resumes smoothly.
- **Structured Error Returns:** Tool execution failures, invalid arguments, and classifier denials return structured `tool_result` blocks marked with **`is_error: true`** (plus `PostToolUseFailure` hook events), enabling the model to diagnose errors and self-correct rather than aborting the loop.

---

## 2. OpenAI Codex (`openai/codex` CLI & Agent Harness)

OpenAI's **Codex** harness—open-sourced under Apache 2.0 at [github.com/openai/codex](https://github.com/openai/codex) and implemented primarily in **Rust (`codex-rs`)**—takes a systems-engineering approach to agent tooling: strongly typed Rust traits, kernel-enforced sandboxes reusable outside the agent, deterministic Starlark policy rules, and clean protocol decoupling via the **Codex App Server**.

### 2.1 Core Tool Philosophy & Built-in Toolset

OpenAI's engineering essays—*"Unrolling the Codex agent loop"* ([openai.com/index/unrolling-the-codex-agent-loop](https://openai.com/index/unrolling-the-codex-agent-loop)), *"Unlocking the Codex harness"* ([openai.com/index/unlocking-the-codex-harness](https://openai.com/index/unlocking-the-codex-harness)), and *"Harness engineering: leveraging Codex in an agent-first world"* ([openai.com/index/harness-engineering](https://openai.com/index/harness-engineering))—articulate a clear philosophy:

- **Harness Engineering:** Reporting on an internal team that shipped ~1 million lines of production code with zero manually written application code, OpenAI argues that in an agent-first world, **code is abundant while human attention and model context windows are scarce**. Engineers shift from writing code to designing environments, mechanical invariants (linters, tests, actionable error-message "coaches"), and feedback loops.
- **The Rule of Human Intervention:** *"Every time you type 'continue'—that's a failure of the harness."* Reliability fixes belong in tools, docs, and verification gates rather than repeated nudging prompts.
- **Stateless Responses API Driver:** The core agent loop sends explicit, self-contained requests to OpenAI's **Responses API** (`/v1/responses`, or local endpoints such as Ollama via `--oss`). To remain stateless and Zero-Data-Retention (ZDR)-friendly, Codex deliberately avoids server-managed `previous_response_id` state, keeping the local harness as the authoritative owner of conversation state, cancellation, approvals, and recovery.
- **Decoupled Harness via the Codex App Server:** Rather than coupling execution to a single terminal UI (built in Rust with `ratatui` and `crossterm`), OpenAI wrapped the core harness behind a **bidirectional JSON-RPC API** (the **Codex App Server**). The exact same engine drives the CLI, headless CI/CD (`codex exec`), VS Code/Xcode/JetBrains IDE extensions, web/cloud runners, and custom clients (with native "Sign in with ChatGPT" auth).

**Built-in Toolset (`codex-rs/core/src/tools/handlers/`):**

| Tool / Subsystem | Implementation Path (`codex-rs`) | Design Rationale |
| :--- | :--- | :--- |
| **`apply_patch`** | `core/src/tools/handlers/apply_patch.rs` | Dedicated file-editing tool using a stripped-down unified-diff grammar (`*** Begin Patch ... *** End Patch`) supporting creates, updates, and deletes with hunk parsing and conflict detection—avoiding full-file rewrites and JSON-escaping friction. |
| **`unified_exec` (`exec_command` / `write_stdin`)** | `core/src/tools/handlers/unified_exec.rs` (and `unified_exec/`) | PTY-backed stateful shell and interactive process execution, streaming terminal output and allowing interactive stdin/stdout continuation across turns. |
| **Multi-Agent Tools (`multi_agent_v2`)** | `core/src/tools/handlers/multi_agents.rs` / `spawn_agent.rs` | Asynchronous child-agent orchestration (`spawn_agent`, etc.) supporting `.toml`-configured specialist roles, per-agent model overrides (e.g., routing routine work to cheaper models), and context-forking controls (`fork_turns`). |
| **`tool_search`** | Responses API / Codex 2025–2026 | Dynamic discovery over deferred tool/MCP namespaces (`defer_loading: true`) to eliminate upfront catalog bloat. |
| **`js_repl` / Code Mode** | Feature-flagged runtime | Stateful V8/Node JavaScript REPL execution (frequently paired with browser/computer-use workflows like `mcp__node_repl__js`); repository discussions document its evolution and deprecation/gating toward structured "Code Mode" yielding execution patterns. |

### 2.2 Discovery, Progressive Disclosure & KV-Cache Engineering

- **Deterministic Role-Ordered Prompt Assembly:** On each turn, the Codex harness assembles a strict role sequence (`system` $\rightarrow$ `developer` $\rightarrow$ `user` $\rightarrow$ `assistant`) embedding: (1) sandbox and execution constraints, (2) developer instructions, (3) discovered `AGENTS.md` instruction chains, and (4) environment context and active skills ([openai.com/index/unrolling-the-codex-agent-loop](https://openai.com/index/unrolling-the-codex-agent-loop)).
- **Hierarchical `AGENTS.md` as a Directory Page:** Codex discovers Markdown instruction files hierarchically from global (`~/.codex/AGENTS.md`) $\rightarrow$ repository root $\rightarrow$ nested subdirectories (closest directory wins). Crucially, OpenAI's *Harness Engineering* guidance warns **against turning `AGENTS.md` into a bloated encyclopedia**; instead, it should be a **~100-line Table of Contents / directory page** pointing agents to modular, small-footprint in-repo docs (targeting source files under ~350 lines) loaded via progressive disclosure.
- **Skills (`SKILL.md`):** Documented at [developers.openai.com/codex/skills](https://developers.openai.com/codex/skills) (living in `.agents/skills` or `.codex/skills`, installable via `npx skills add`), Codex models skills as structured *"IKEA manuals"* specifying triggers, inputs, step-by-step procedures, and **explicit dependencies on required tools or MCP servers**.
- **Deferred Tool Loading (`tool_search`):** Across the 2025–2026 Codex/Responses API stack, large external/MCP tool catalogs can set `defer_loading: true`, exposing only lightweight namespaces or summaries until the model invokes `tool_search` to load full parameter schemas on demand.
- **KV-Cache Hazard with Dynamic MCP Tools:** In *"Unrolling the Codex agent loop"*, OpenAI explicitly calls out a subtle production pitfall: because prompt caching depends on exact prefix invariance, **MCP servers emitting `tools/list_changed` notifications mid-session** (or non-deterministic tool list ordering) immediately invalidate the prompt cache prefix. Managing tool registration stability is therefore directly coupled to inference latency and cost.

### 2.3 Registration & Extensibility

#### Layered Rust Tool Pipeline (`codex-rs/core/src/tools/`)
Codex cleanly decomposes tool management into three distinct Rust subsystems:

```text
LLM Tool Call (Responses API stream)
       │
       ▼
┌─────────────────────────────────────────┐
│ ToolRouter (tools/router.rs)            │  Translates incoming model tool call into
│  └─ looks up spec & handler in          │  concrete native or MCP handler invocation
│     ToolRegistry (tools/registry.rs)    │
└─────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│ ToolOrchestrator (tools/orchestrator.rs)│  1. Computes ExecApprovalRequirement
│  ├─ execpolicy (Starlark .rules)        │  2. Evaluates allow / prompt / forbidden
│  ├─ Guardian review sub-agent (optional)│  3. Selects OS sandbox parameters
│  └─ Hooks (PreToolUse / PostToolUse)    │  4. Executes; handles sandbox-denial escalation
└─────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│ Concurrency Gate (supports_parallel)    │  Read lock (RwLock) for safe parallel tools;
│  └─ Handler execution + TruncationPolicy│  Exclusive write lock for mutating tools
└─────────────────────────────────────────┘
```

#### Bidirectional MCP Architecture (Client *and* Server)
Documented at [developers.openai.com/mcp](https://developers.openai.com/mcp) and [developers.openai.com/codex](https://developers.openai.com/codex), Codex uniquely operates on **both sides** of the Model Context Protocol:
- **As an MCP Client:** Connects to local or remote MCP servers via `codex mcp add`, `config.toml`, or `.vscode/mcp.json`, registering tools under the same strict `mcp__<server_name>__<tool_name>` namespace convention (enabling regex hook matchers such as `^mcp__`).
- **As an MCP Server:** Codex itself can run as a long-running MCP server process, allowing external orchestrators—including Claude Code or DeepSeek Harness—to invoke Codex's sandboxed coding engine programmatically as a sub-agent tool.

#### Event-Driven Lifecycle Hooks (`hooks.json`)
Documented at [developers.openai.com/codex/hooks](https://developers.openai.com/codex/hooks), Codex supports lifecycle hooks configured hierarchically across system (`/etc/codex/hooks.json`), user (`$CODEX_HOME/hooks.json`), project (`.codex/hooks.json`), or inline `[hooks]` in `config.toml` (with manual trust review required for non-managed project hooks):
- **Turn & Tool Events:** `PreToolUse`, `PermissionRequest`, `PostToolUse`, `PreCompact`, `PostCompact`, `UserPromptSubmit`, `SubagentStop`, `Stop`
- **Model Request Events:** `PreModelRequest`, `PostModelRequest` *(notably exposing model-boundary interception in addition to tool boundaries)*
- **Session Lifecycle Events:** `SessionStart`, `SubagentStart`, `SessionEnd`, `Interrupt`

### 2.4 Execution, Permissions, Starlark `execpolicy`, Guardian & OS Sandboxing

#### Orthogonal Separation of Sandbox vs. Approval Policy
Codex enforces a strict architectural separation between **what the process is physically permitted by the OS kernel to touch** (sandbox modes: `read-only`, `workspace-write`, `danger-full-access`) and **when the harness must pause for authorization** (approval policies and enterprise lockdowns via `requirements.toml`).

#### OS-Level Sandboxing & Standalone `codex sandbox`
- Native execution wrappers (`spawn_command_under_sandbox()`) enforce confinement using:
  - **macOS:** **Seatbelt** profiles restricting filesystem and network access.
  - **Linux:** **Landlock** combined with **Bubblewrap** / namespaces / seccomp.
  - **Windows:** **Restricted security tokens** and native Windows sandbox mechanisms.
- Crucially, OpenAI reuses the same sandboxing infrastructure across both shell execution and file operations, **and exposes it as a standalone CLI primitive (`codex sandbox`)** so developers can test policies or manually confine untrusted `stdio` MCP servers and build scripts outside an active Codex session.
- *Explicit Trust Boundary:* OpenAI explicitly documents that **external MCP servers are not automatically wrapped** inside the core Codex sandbox by default and must enforce their own containment (or be explicitly launched via `codex sandbox`).

#### Programmable Starlark `execpolicy` (`codex-rs/execpolicy/`)
Instead of brittle regex lists or static JSON allowlists, Codex embeds **Starlark** (the deterministic Python subset from Bazel) in `.rules` files (`~/.codex/rules/`, `.codex/rules/`) using built-ins like `prefix_rule(...)` and `network_rule(...)`:

```python
prefix_rule(
    pattern = ["gh", "pr", "view"],
    decision = "prompt",          # "allow" | "prompt" | "forbidden"
    justification = "Viewing PRs requires approval",
    match = [
        "gh pr view 7888",
        "gh pr view --repo openai/codex",
    ],
    not_match = [
        # Token-prefix matching rejects reordered flags
        "gh pr --repo openai/codex view 7888",
    ],
)
```

Standout properties of Starlark `execpolicy`:
1. **Inline Self-Tests (`match` / `not_match`):** Policy authors embed unit-test assertions directly inside the rule definition.
2. **Strictest-Wins Precedence:** When multiple rules match a tokenized command prefix, precedence strictly resolves as **`forbidden` $\rightarrow$ `prompt` $\rightarrow$ `allow`**.
3. **Offline CLI Verification:** Policies can be dry-run in CI or local terminals without executing the command:
   ```bash
   codex execpolicy check --rules ./status.rules -- git status
   ```

#### Guardian Review Subagent (Auto-Review / Guardian V3)
To reduce human approval friction on sandbox escalations or guarded tools, `ToolOrchestrator` integrates with an automated **Guardian subagent** (`subagent: {other: "guardian"}`) that spins up an ephemeral background review session, evaluates transcript excerpts + `AGENTS.md` directives + proposed tool calls, and returns structured authorization verdicts (e.g., `{"outcome": "allow"}`).
- *Documented Real-World Failure Modes:* Open-source issue tracking in `openai/codex` reveals two hard systems lessons from operating an LLM judge inside a harness:
  1. **Context/Session Leakage:** Bugs such as GitHub Issue #33765 demonstrated how improper sub-session isolation can leak judge prompts into the primary user thread.
  2. **Evidence Serialization Limits:** Oversized historical MCP `FunctionCall` payloads can exceed fixed message-board serialization caps (e.g., 65,536-byte evidence buffers in Guardian V3), causing review failures unless evidence extraction itself is bounded.

#### Lock-Partitioned Concurrency (`supports_parallel` + `RwLock`)
Codex schedules parallel tool calls using a Rust `RwLock` gated by each tool runtime's **`supports_parallel`** flag (and `is_mutating` semantics):
- Read-only / concurrency-safe tools (`supports_parallel = true`) acquire shared **read locks**, enabling concurrent fan-out across file searches or reads.
- Mutating tools (`supports_parallel = false`, e.g., `apply_patch` or shell writes) acquire an **exclusive write lock**, guaranteeing serialized execution without race conditions.

### 2.5 Output & Error Management

- **Head-and-Tail (Middle-Out) `TruncationPolicy`:** Implemented in `codex-utils-output-truncation`, Codex enforces configurable byte or token caps (`TruncationPolicy::Bytes`, historically defaulting around `10_000` bytes, or `TruncationPolicy::Tokens`) across shell logs, file reads, and MCP results. Rather than chopping off the end of logs—which destroys exit errors and stack traces—Codex preserves **both the head and the tail while eliding the middle**, and pairs truncation with spilling oversized payloads to session temp files for targeted re-reading.
- **Native Remote Compaction (`/responses/compact`):** When token consumption reaches `auto_compact_limit`, Codex invokes OpenAI's dedicated **`/responses/compact`** endpoint ([openai.com/index/unrolling-the-codex-agent-loop](https://openai.com/index/unrolling-the-codex-agent-loop)). Rather than naive heuristic deletion, `/responses/compact` returns structured world-state snapshots that Codex models are explicitly trained to ingest seamlessly mid-turn without losing initial constraints or breaking loop continuity.
- **Structured Error Routing (`FunctionCallError` & `RespondToModel`):** Malformed JSON arguments, missing/expired schemas, sandbox denials, and Guardian refusals are caught as `FunctionCallError`s and packaged through the `RespondToModel` path as structured model-readable tool outputs so the model can self-correct on the next iteration instead of crashing the harness.

---

## 3. DeepSeek Harness (`deepseek-ai/deepseek-harness`) & DeepSeek-V3.2 Thinking-in-Tool-Use

Understanding DeepSeek's frontier agent stack requires examining **two complementary layers** that were released eight months apart:
1. **Model-Level Agentic Co-Design (*DeepSeek-V3.2*, `arXiv:2512.02556`, December 2, 2025):** Introduced *Thinking in Tool-Use* context retention rules, DeepSeek Sparse Attention (DSA), synthetic RL across 1,800+ environments, and empirical test-time context management (`Summary`, `Discard-75%`, `Discard-all`)—later extended with high-throughput parallel tool calling in DeepSeek-V4 / V4.1-Flash.
2. **Open-Source Agent Runtime (`deepseek-ai/deepseek-harness` / `dsh`, MIT License, released August 13, 2026):** A full TypeScript/Node.js (`pnpm` workspace) agent runtime built on the **Cordis** plugin microkernel ([github.com/deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness)).

### 3.1 Core Tool Philosophy & Built-in Toolset

#### "Everything is a Plugin" via Cordis (Spatiotemporal Composability)
Whereas Claude Code and Codex treat *tools* and *hooks* as extensible while keeping the core agent loop, session storage, and UI architecture fixed, DeepSeek Harness pushes modularity all the way down using **Cordis**, a plugin framework built on **spatiotemporal composability**:
- **Zero Hardcoded Core Loop:** The agent loop (`agent-loop`), session storage (JSONL vs. SQLite), model adapters (DeepSeek native, OpenAI-compatible, Claude, Kimi, local models), tool registry (`ctx.tools`), permission middleware, sandbox runner (`ctx.sandbox`), context pruners, and Web/Electron UI panels are *all* swappable Cordis plugins assembled via declarative profiles/bundles (`dsh-base`, `dsh-web-app`) and YAML overrides (`cordis.patch.yml`).
- **Reversible Side Effects & HMR:** Every service, tool, or event listener registered by a plugin is scoped to that plugin's lifecycle context; unloading or hot-reloading a plugin cleanly unwinds all of its registered tools, hooks, and UI slots without restarting the harness.

#### Modular Built-in Tool Packages (`packages/` & `@deepseek-ai/dsh-tool-*`)

| Domain | Official Plugin Packages | Architectural Role |
| :--- | :--- | :--- |
| **Shell & Terminal** | `tool-bash` (`@deepseek-ai/dsh-tool-bash`), `tool-bash-persistent`, `tool-terminal` | Stateless and long-lived shell execution and PTY terminal interaction; `tool-bash` exposes explicit escalation fields (`sandbox_permissions`, `justification`) when operating under `dsh-bash-sandbox`. |
| **Filesystem & Editing** | `tool-fs`, `tool-fs-search`, `tool-str-replace-editor` (`@deepseek-ai/dsh-tool-str-replace-editor`) | File reads/writes, regex search, and context-matched exact string-replacement editing (mirroring Anthropic's string-replace ergonomics rather than full-file writes). |
| **Code Intelligence & Web** | `tool-lsp`, `tool-web` | Language Server Protocol queries and web retrieval. |
| **Workflows, State & Delegation** | `tool-skill`, `tool-session-query`, `tool-subagent`, `tool-subagent-control` | Skill loading (`SKILL.md`), querying historical append-only session logs (`tool-session-query`), and spawning/controlling isolated subagents. |

#### Execution Modes & "Creator Mode"
DeepSeek Harness ships four built-in interaction presets—**Standard**, **Code**, **Minimal**, and **Creator Mode**:
- **Minimal Mode:** Explicitly unloads dynamic context plugins like `agent-instructions` to lock in a frozen, deterministic system persona with zero runtime context injection.
- **Creator Mode (Conversational Self-Extension):** Gives the agent read-only introspection tools to inspect live Cordis modules and UI/service slots, write new TypeScript/JavaScript plugin code conversationally, verify it, and hot-mount the new tool or floating UI widget directly into the active user session.

### 3.2 Discovery, Progressive Disclosure, Event-Log Projection & Thinking Traces

#### Append-Only Event Log + `surfaceOp` Projection
One of DeepSeek Harness's most elegant architectural contributions is eliminating mutable message-array drift by making an **immutable, append-only event log** (`ctx.sessions` / `SessionEventMap`) the single source of truth:
- Every user turn, assistant chunk, tool invocation, tool result, and injected instruction is persisted with a monotonic sequence number.
- **Prompts are projected, never mutated in place:** Before every model request, the active LLM message list is deterministically projected from surface-eligible log events (`system/message`, `user/message`, `assistant/message`, `tool/result`) according to each event's **`surfaceOp`**:
  - `surfaceOp: { op: 'append' }` — appends an event to the active prompt surface (default).
  - `surfaceOp: { op: 'replace', startSeq, endSeq }` — masks a historical sequence span behind a pruned or summarized checkpoint in the model's working view **without deleting or mutating a single byte of the raw event log**.
- **Durable Context Plugins (`packages/context/`):** Workspace instruction loaders such as `agent-instructions` discover `AGENTS.md` and `.dsh/AGENTS.md` under strict byte-budgets (prioritizing narrower project scopes and truncating broader guidelines cleanly). Crucially, durable context injections enter the session log as explicit `user`-role events so they replay, fork, and compact identically to ordinary turns.

#### Deferred Tool Loading & Scoped Skills
- **Skills (`ctx.skills` / `tool-skill`):** Synchronously indexes `SKILL.md` specifications across local, embedded, and remote layers, loading procedural guidance dynamically based on active profiles or user commands.
- **Deferred Tool Loading (`deferLoading: true` / `defer_loading: true`):** For large external/MCP tool catalogs, `dsh` supports hiding deferred tools from the initial tool payload and dynamically injecting their schemas via mid-conversation system/developer updates once discovered via tool search—preserving prefix-cache stability.

#### DeepSeek-V3.2 *Thinking in Tool-Use* Context Protocol (`arXiv:2512.02556`)
Standard reasoning models (such as early DeepSeek-R1 deployments) suffered severe token waste in agent loops: dropping chain-of-thought (`reasoning_content`) after every tool call forced the model to re-derive its entire plan from scratch on every single step. DeepSeek-V3.2 ([arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)) formalized a model-and-harness retention protocol that every DeepSeek-compatible harness must implement:

```text
User Turn 1: "Fix the race condition in worker.ts"
  ├── Assistant: <think>reasoning_1</think> + tool_call(read_file)
  ├── Tool:      tool_result_1
  ├── Assistant: <think>reasoning_2</think> + tool_call(edit_file)   ← reasoning_1 RETAINED
  ├── Tool:      tool_result_2
  └── Assistant: <think>reasoning_3</think> + "Fixed the race."      ← reasoning_1,2 RETAINED

User Turn 2: "Now add a regression test."
  ├── [Harness DISCARDS reasoning_1, reasoning_2, reasoning_3]
  ├── [Harness RETAINS tool_call_1, tool_result_1, tool_call_2, tool_result_2]
  └── Assistant: <think>reasoning_4</think> + tool_call(write_file)
```

- **Within a User Turn:** Whenever only tool-call/tool-result messages are appended, the harness **must echo back `reasoning_content`** in subsequent API requests (omitting it causes HTTP 400 errors or breaks multi-step reasoning continuity).
- **Across User Turns:** When a *new user message* arrives, previous `reasoning_content` blocks are **discarded** to reclaim context budget, while structured tool-call and tool-result histories are **preserved** so the agent retains exact factual awareness of prior actions.
- **Architectural Enabler — DeepSeek Sparse Attention (DSA):** DeepSeek-V3.2 pairs this protocol with DSA to cut attention cost across 128K-token agentic trajectories, making long tool chains economically practical.

### 3.3 Registration & Extensibility

- **Typed Plugin Registration (`ctx.tools`):** Plugins register tools via `ctx.tools.register()` and typed `defineTool` schemas; `ctx.tools.execute()` validates arguments, runs execution batches, and logs structured telemetry into the session stream. Because registration binds to the Cordis plugin context, unloading a plugin automatically removes its tools.
- **MCP Integration & SDK Surfaces:** External MCP servers plug into the same `ctx.tools` registry via configuration. Externally, `@deepseek-ai/dsh-sdk-client` drives the runtime over JSON-RPC `stdio`, while `npx @deepseek-ai/dsh web` and Electron wrappers expose interactive local/desktop UIs.
- **Cross-Harness Subagent Interoperability & Heterogeneous Routing:** Beyond its native `tool-subagent` and `tool-subagent-control` plugins (and experimental "Super Agent / Agent Teams" splits pairing lightweight issue-router orchestrators with isolated PR workers), `dsh` supports **model-agnostic routing** (e.g., pairing fast parallel models like DeepSeek-V4.1-Flash for mechanical file reads/builds with deep reasoning models for design) and **delegating sub-tasks to external harnesses** such as Claude Code or OpenAI Codex via integration plugins.

### 3.4 Execution, Permissions & Fail-Closed Sandboxing

- **Hook-Based Permission Middleware (`tools/pre-execute`):** Authorization is completely decoupled from the core execution loop. Policy plugins subscribe to `tools/pre-execute` and return typed `allow` or `deny` decisions, separating auto-approved read-only operations from confirmation-gated or blocked destructive actions.
- **Fail-Closed Sandbox Capability Seam (`ctx.sandbox.confine`):** Rather than silently degrading to unsafe host execution if sandboxing breaks, DeepSeek Harness treats confinement as a hard capability seam: if a requested sandbox provider is missing or fails initialization, the harness **fails closed by throwing `SANDBOX_UNAVAILABLE`**.
- **Multi-Backend Confinement & Modes:** Supports the same three canonical confinement tiers (`read-only`, `workspace-write`, `danger-full-access`) across heterogeneous backends:
  - *Local OS:* Bubblewrap / Landlock (Linux), Seatbelt (macOS), ACL runners (Windows).
  - *Isolated Micro-VM / Cloud:* Containerized gVisor-backed sandboxes and cloud sandboxes such as E2B.
  - *Structured Escalation:* Tools like `tool-bash` expose explicit `sandbox_permissions` and `justification` arguments so the model must articulate *why* an action needs wider privileges when requesting escalation.
- **Parallel Tool Execution:** DeepSeek Harness executes batched independent tool calls concurrently—amplified by models such as DeepSeek-V4.1-Flash trained for parallel tool emission—shortening multi-file inspection and verification loops.

### 3.5 Output, Pruning, Compaction & DeepSeek-V3.2 Empirical Findings

- **Replay-Safe, Model-Free Tool Result Pruner (`@deepseek-ai/dsh-compaction-tool-result-pruner`):** Exposed via `ctx.toolResultPruner`, this plugin automatically intercepts over-budget tool outputs exceeding `thresholdChars` (default **8,192 characters**), replacing the middle with a bounded head (**4,096 chars**) + omission marker + tail (**1,024 chars**) in the projected prompt surface while keeping the **complete raw payload untouched in the append-only session log** (queryable via `tool-session-query` or full replay).
- **Non-Destructive Compaction (`dsh-compaction` / `compaction-basic`) & Truncation Integrity Guardrail:** Listening on `agent/pre-step`, compaction plugins summarize older turn spans and emit `surfaceOp: { op: 'replace', startSeq, endSeq }` checkpoint events. Critically, the compaction engine inspects the summarizer's finish state and **rejects partial outputs**—raising `summarization truncated at the token cap (incomplete checkpoint)` rather than committing a corrupted half-summary into the session surface.
- **DeepSeek-V3.2 Empirical Test-Time Context Management (`arXiv:2512.02556`):** Trained via a large-scale synthetic agentic RL pipeline spanning **1,800+ distinct environments** and **85,000+ complex prompts** (mined GitHub Code Agents, Search Agents, and Jupyter Code Interpreters), DeepSeek-V3.2 systematically benchmarked three test-time context management strategies once trajectories hit context limits (e.g., on *BrowseComp*):
  1. **`Summary`:** Compress historical intermediate steps into a textual summary.
  2. **`Discard-75%`:** Drop the oldest 75% of tool-use history while preserving recent steps and core instructions.
  3. **`Discard-all`:** Reset the entire historical tool-call log past a threshold for a clean slate.
  - *Surprising Empirical Finding:* Aggressive context resets like **`Discard-all`** yielded major accuracy gains (lifting *BrowseComp* performance up to ~67.6%), demonstrating that structured sequential context resets can act as a high-leverage test-time compute scaling dimension rivaling or complementing parallel trajectory sampling.

---

## 4. Cross-Harness Comparative Matrix

| Dimension | Claude Code (Anthropic) | OpenAI Codex (`openai/codex` / `codex-rs`) | DeepSeek Harness (`dsh`) + DeepSeek-V3.2 |
| :--- | :--- | :--- | :--- |
| **Runtime Language & License** | TypeScript CLI/IDE (proprietary client; MIT/OSS `@anthropic-ai/sandbox-runtime`) | Rust workspace (`codex-rs`, Apache 2.0) + JSON-RPC App Server | TypeScript/Node.js (`pnpm` monorepo, MIT, Aug 2026) on **Cordis** |
| **Extensibility Kernel** | Built-in toolset + MCP + Lifecycle Hooks + `SKILL.md` | Rust `ToolRegistry`/`ToolRouter`/`ToolOrchestrator` + MCP + Hooks + Skills + App Server | **"Everything is a Plugin"** (Cordis spatiotemporal composability; hot-reloadable loops, stores, tools, UI; **Creator Mode**) |
| **Primary File-Edit Primitive** | Exact-segment `Edit` + full `Write` + `NotebookEdit` | Dedicated unified-diff grammar `apply_patch` (`*** Begin Patch`) | Exact string-replacement `tool-str-replace-editor` + `tool-fs` |
| **Shell / Execution Primitive** | `Bash` | PTY-backed `unified_exec` (`exec_command` + `write_stdin`) | `tool-bash` (with escalation args), `tool-bash-persistent`, `tool-terminal` |
| **Built-in Code Intelligence** | Native `LSP` tool (with subagent scoping nuances) | Shell / repo tools + MCP extensions | Modular `tool-lsp` plugin |
| **Discovery & Deferred Loading** | `ToolSearch` + `defer_loading: true` (`ENABLE_TOOL_SEARCH=auto:10`), API BM25/regex search | `tool_search` + `defer_loading: true` namespaces (2025–2026 Responses stack) | `deferLoading: true` / `defer_loading: true` mid-conversation schema injection |
| **Project Instructions & Skills** | `CLAUDE.md` + `SKILL.md` (with `context: fork` isolated execution) | Hierarchical `AGENTS.md` (~100-line ToC map) + `SKILL.md` (`.agents/skills`, explicit tool/MCP deps) | Byte-budgeted `agent-instructions` (`AGENTS.md` / `.dsh/AGENTS.md` logged as durable user events) + `ctx.skills` (`SKILL.md`) |
| **KV-Cache Strategy** | P0 invariant (SEV-monitored): immutable static prefix, deferred stubs, **cache-safe forking** for subagents/compaction, cache-shared Stage 1→2 classifier | Strict role-ordered prefix; warns against mid-session MCP `tools/list_changed` invalidating prefix cache | Deterministic projection from append-only event log; prefix-cache alignment; `Minimal` mode freezes persona prompt |
| **MCP Role & Namespacing** | MCP **Client** (`stdio`, HTTP/Streamable HTTP); `mcp__<server>__<tool>` | **Bidirectional**: MCP **Client** (`mcp__<server>__<tool>`) **AND MCP Server** | MCP **Client** bridged into `ctx.tools` (+ cross-harness delegation to Claude Code/Codex) |
| **Lifecycle Hooks** | `PreToolUse` (`updatedInput`), `PostToolUse` (`updatedToolOutput`), `PostToolUseFailure`, `PermissionRequest`, etc. | `hooks.json` / `config.toml`: `PreToolUse`, `PostToolUse`, `PermissionRequest`, **`PreModelRequest`/`PostModelRequest`**, `PreCompact`/`PostCompact`, session/subagent events | Cordis event hooks (`tools/pre-execute`, `agent/pre-step`, reversible plugin lifecycle subscriptions) |
| **Deterministic Policy Model** | `Hooks -> Deny -> Ask -> Allow` (`deny` overrides bypasses) | **Starlark `execpolicy`** `.rules` (`prefix_rule`, `network_rule`), inline `match`/`not_match` tests, strictest-wins (`forbidden -> prompt -> allow`), offline `codex execpolicy check` | Middleware plugins on `tools/pre-execute` returning typed `allow`/`deny`; explicit escalation `justification` args |
| **Model-Based Safety Governance** | **Auto Mode**: Two-stage transcript classifier (cache-sharing Stage 1→2, hard/soft blocks) + **Prompt-Injection Probe** on tool *results* | **Guardian Review Subagent** (`subagent: {other: "guardian"}`) evaluating escalated calls vs. transcript & `AGENTS.md` | Pluggable middleware gates; community/ecosystem cognitive verification loops |
| **OS Sandboxing & Fail Mode** | `@anthropic-ai/sandbox-runtime`: Seatbelt (macOS), `bubblewrap` + `socat` Unix-socket network proxy (Linux/WSL2). *Gap:* MCP/hooks/LSP outside default bash sandbox unless tree-wrapped | Seatbelt (macOS), Landlock + `bwrap`/seccomp (Linux), Windows restricted tokens; standalone `codex sandbox` CLI. *Explicit boundary:* external MCP not auto-sandboxed | **Fail-closed seam** (`ctx.sandbox.confine` throws `SANDBOX_UNAVAILABLE`); Seatbelt, `bwrap`/Landlock, Windows ACL, plus gVisor & E2B micro-VMs |
| **Concurrency Scheduling** | `StreamingToolExecutor` (starts tools mid-stream as `tool_use` blocks finish) + `isConcurrencySafe` parallel read / serial write | `RwLock` gated by `supports_parallel` (shared read lock for safe tools, exclusive write lock for mutating tools) | Parallel tool execution batches (co-optimized with DeepSeek-V4.1-Flash parallel tool calling) |
| **Programmatic Tool Calling** | First-class **PTC** (`code_execution_20250825`, Code Execution with MCP) collapsing loops in sandboxed scripts | Experimental `js_repl` / **Code Mode** yielding execution (evolving/feature-gated) | Pluggable shell/sandbox execution & runtime plugin synthesis in **Creator Mode** |
| **Tool Output Truncation & Spilling** | ~50K char threshold $\rightarrow$ **lossless disk spill** (`/tmp/.../tool-results/`) + ~2 KB `<persisted-output>` preview | `TruncationPolicy` (`Bytes`/`Tokens`, ~10K default) **head + tail (middle-out)** + temp-file spill | Replay-safe `toolResultPruner` (>8,192 chars $\rightarrow$ **4,096 head + 1,024 tail**) while preserving raw payload in append-only log |
| **Context Compaction** | Tiered: `Microcompact` + API `clear_tool_uses_20250919` + LLM `Autocompact` with disk re-injection (`CLAUDE.md`, recent files) | Native remote **`/responses/compact`** endpoint producing model-trained world-state snapshots at `auto_compact_limit` | Non-destructive `surfaceOp: { op: 'replace', startSeq, endSeq }` + **incomplete-checkpoint truncation rejection**; V3.2 empirical `Summary`/`Discard-75%`/`Discard-all` |
| **Reasoning-Trace Management** | Managed with Anthropic API thinking / context-editing primitives | Responses API reasoning items carried across stateless calls | **V3.2 Protocol:** retain `reasoning_content` across tool calls within a user turn; discard on new user turn while retaining tool call/result history |

### Convergence vs. Divergence Across Frontier Labs

**Where All Three Converged (De Facto Industry Standards in 2026):**
1. **Standardized File-and-Skill Conventions:** `AGENTS.md` / `CLAUDE.md` for repo guidance, `SKILL.md` for progressive workflow disclosure, and `mcp__<server>__<tool>` for external MCP tool namespacing.
2. **Deferred Tool Discovery (`defer_loading` + `tool_search`):** Eagerly dumping all MCP schemas into context is universally recognized as broken at scale.
3. **Three Canonical Sandbox Tiers:** `read-only`, `workspace-write`, and `danger-full-access` backed by Seatbelt (macOS) and Landlock/Bubblewrap (Linux).
4. **LLM-Assisted Permission Review:** Both Anthropic (Auto Mode two-stage classifier) and OpenAI (Guardian subagent) moved beyond raw prompt fatigue toward contextual model-based action governance—while both acknowledging that classifiers must be paired with hard OS sandboxes.
5. **Preserving Raw Outputs Outside Active Context:** All three abandoned destructive naive truncation in favor of either lossless disk spilling (Claude Code, Codex) or immutable append-only log retention behind pruned views (DeepSeek Harness).

**Where They Diverged Sharply (Strategic Architectural Trade-offs):**
- **Edit Grammar:** Exact string-replacement (`Edit` in Claude Code, `tool-str-replace-editor` in DeepSeek Harness) vs. custom unified-diff grammar (`apply_patch` in Codex).
- **Policy Expressiveness:** JSON rule arrays + executable shell/HTTP hooks (Claude Code) vs. embedded deterministic **Starlark** rules with inline unit tests (Codex) vs. pure plugin event middleware (DeepSeek Harness).
- **Compaction Locus:** Client-orchestrated multi-tier clearing + disk re-injection (Claude Code) vs. server-side model-trained `/responses/compact` endpoint (Codex) vs. event-sourced `surfaceOp: replace` projection + test-time `Discard-all` research (DeepSeek).
- **Core Extensibility Boundary:** Fixed loop with hook/MCP extension seams (Claude Code, Codex) vs. microkernel where even the loop, storage engine, and UI are hot-swappable Cordis plugins (DeepSeek Harness).

---

## 5. Standout Ideas & Lessons for Designing a Next-Generation Agent Tool Management System

Synthesizing the strongest battle-tested mechanisms from all three frontier harnesses yields **10 concrete architectural principles** for building a next-generation agent tool management system:

### 1. Make KV-Cache Prefix Invariance a First-Class Tool-Registry Constraint
*Lessons from Claude Code's cache-SEV discipline & Codex's MCP `list_changed` warning:*
- Partition prompts strictly into an **immutable static prefix** (system prompt + 3–5 core tool schemas + deferred tool index) and an **append-only dynamic tail**.
- Never mutate tool ordering or hot-splice new MCP schemas into the prefix mid-session; instead, register deferred tools with `defer_loading: true` and materialize full schemas in subsequent tool-search responses.
- When spawning subagents, running LLM permission classifiers, or triggering compaction, use **cache-safe forking** (exact byte-for-byte prefix alignment with the parent turn) so auxiliary calls read parent-warmed KV cache.

### 2. Separate Raw Execution Truth from the Model's Projected Context Surface
*Lesson from DeepSeek Harness's append-only `SessionEventMap` + `surfaceOp` projection:*
- Store every turn, tool invocation, raw tool output, and durable context injection in an **immutable append-only event log** (SQLite/JSONL).
- Build the LLM request payload as a **pure projection** over that log where pruning and compaction emit non-destructive `replace(startSeq, endSeq, summary)` overlays.
- This single design choice unlocks deterministic replay, time-travel debugging, lossless post-hoc inspection (`tool-session-query`), clean trajectory export for RL/evals, and safe rollback when a compaction summary fails (rejecting truncated checkpoints rather than corrupting history).

### 3. Implement a Four-Tier Output & Context Lifecycle
*Combining Claude Code's `<persisted-output>` + `Microcompact`, Codex's head-and-tail `TruncationPolicy` + `/responses/compact`, and DeepSeek's `toolResultPruner` + V3.2 `Discard-all`:*
1. **Immediate Output Guard (Model-Free):** Cap single tool results using **head + tail (middle-out) pruning** (preserving headers *and* trailing stack traces/exit codes) while **spilling the full payload losslessly** to disk or the append-only session log with an inspectable pointer.
2. **Turn-Level Pruning (Model-Free, Cache-Aware):** Automatically clear stale historical `tool_result` bodies once superseded (analogous to `Microcompact` / `clear_tool_uses_20250919`).
3. **Checkpoint Compaction (Model-Assisted, Integrity-Checked):** Summarize old spans via `surfaceOp: replace` (or a dedicated model-trained compaction endpoint), rejecting truncated checkpoints and explicitly re-injecting durable anchors (`AGENTS.md`, active plans, recently edited files).
4. **Adaptive Context Reset:** For exploratory search/research loops where context rot dominates, evaluate controlled history resets (`Discard-all` / `Discard-75%`, validated in DeepSeek-V3.2) alongside summarization.

### 4. Enforce Three-Layer Defense-in-Depth Security (Including the Process Boundary Gap)
*Combining DeepSeek's fail-closed sandbox, Codex's Starlark `execpolicy` + standalone sandbox, and Claude Code's two-stage classifier + PI probe:*
- **Layer 1 — Fail-Closed OS Sandbox Covering the Whole Process Tree:** Make sandboxing a mandatory capability seam (`SANDBOX_UNAVAILABLE` on misconfiguration rather than silent host fallback). Crucially, close the **process boundary gap** by confining not only `Bash` subprocesses, but also local `stdio` MCP servers, lifecycle hooks, and LSP binaries under unified filesystem and Unix-socket-proxied egress allowlists (exposing a standalone `sandbox` CLI like Codex).
- **Layer 2 — Deterministic, Offline-Testable Policy Rules:** Adopt a programmable rule DSL like Codex's **Starlark `execpolicy`** (`prefix_rule`, `network_rule`, inline `match`/`not_match` tests, strictest-wins `forbidden > prompt > allow`, and CI-verifiable `execpolicy check`).
- **Layer 3 — Asymmetric Model-Based Governance (Inputs *and* Outputs):** Pair a **cache-sharing two-stage action classifier** (gating tool calls with hard vs. soft blocks and bounded evidence buffers to avoid Guardian V3 serialization failures) with a dedicated **Prompt-Injection Probe** scanning untrusted external tool *outputs* before they enter context.

### 5. Partition Tool Concurrency Explicitly and Execute During Streaming
*Combining Claude Code's `StreamingToolExecutor` + `isConcurrencySafe` and Codex's `RwLock` `supports_parallel`:*
- Require every registered tool to declare explicit concurrency and side-effect metadata (`isReadOnly`, `isConcurrencySafe` / `supportsParallel`, `isMutating`, `isDestructive`).
- Dispatch tool calls **as soon as each tool-call block finishes streaming** rather than blocking on end-of-message.
- Schedule concurrent-safe read tools under a **shared read lock** while serializing mutating tools under an **exclusive write lock**.

### 6. Treat Code Execution as a First-Class Tool Orchestration Layer
*Lesson from Anthropic's Programmatic Tool Calling (PTC) & Code Execution with MCP:*
- For bulk data gathering, cross-file analysis, or multi-API MCP loops, allow the model to emit a short sandboxed script that loops, calls tools in parallel, filters/aggregates intermediate results, and emits only a compact structured summary back into context—collapsing $O(N)$ LLM round-trips into $O(1)$.

### 7. Co-Design Reasoning-Trace Retention Across Tool vs. User Turn Boundaries
*Lesson from DeepSeek-V3.2's Thinking-in-Tool-Use protocol:*
- Treat chain-of-thought (`reasoning_content`) as **turn-scoped working scratchpad**: faithfully echo reasoning traces across consecutive tool calls within a single user turn to eliminate redundant re-reasoning, then automatically prune `reasoning_content` upon a new user turn while retaining structured tool-call and tool-result history.

### 8. Design Progressive Disclosure Into Repository & Skill Schemas
*Combining OpenAI's ~100-line `AGENTS.md` map, Codex's skill dependency declarations, and Claude Code's `context: fork`:*
- Treat `AGENTS.md` / `CLAUDE.md` as a **bounded table of contents** (enforcing hard byte budgets like DSH's `agent-instructions`), not a dump of tribal knowledge.
- Allow `SKILL.md` modules to declare: (a) required tools/MCP dependencies (Codex), (b) scoped tool allow/deny overrides (`disallowedTools` precedence, Claude Code), and (c) execution isolation (`context: fork` to run noisy multi-step skills in a child context).

### 9. Decouple Runtime Surfaces & Make Extensibility Reversible
*Combining Codex App Server + bidirectional MCP and DeepSeek Harness's Cordis kernel:*
- Expose the core agent harness over a **bidirectional JSON-RPC protocol** (like Codex App Server / DSH SDK) and optionally as an **MCP server itself**, so CLI, IDE, web, CI, and higher-level orchestrators share one authoritative tool/security runtime.
- Bind every dynamically registered tool, hook, and MCP bridge to a **reversible plugin lifecycle** (like Cordis) so unloading, hot-reloading, or toggling profiles leaves zero dangling tools or event handlers.

### 10. Turn Tool Failures Into Structured Self-Correction Loops
*Lesson across all three harnesses (`is_error: true`, `RespondToModel`, `PostToolUseFailure`, Harness Engineering):*
- Never crash the loop or return opaque tracebacks on recoverable tool/policy failures. Return structured error payloads (`is_error: true`, schema hints, classifier refusal rationales, sandbox violation hints) directly to the model so it can adapt within a bounded retry budget—and treat repeated model failure modes as **harness bugs** to fix in tool schemas, linters, or error messages.

---

## 6. Research Gaps, Caveats & Source Verification

1. **Proprietary vs. Open-Source Verification Asymmetry:**
   - **OpenAI Codex** (`github.com/openai/codex`) and **DeepSeek Harness** (`github.com/deepseek-ai/deepseek-harness`) are fully open-source repositories (Apache 2.0 and MIT, respectively), allowing direct structural verification of package paths (`codex-rs/core/src/tools/`, `@deepseek-ai/dsh-compaction-tool-result-pruner`, etc.).
   - **Claude Code's** core CLI runtime is proprietary (aside from its open-source `@anthropic-ai/sandbox-runtime`). While high-level behaviors (`ToolSearch`, `defer_loading`, hooks, permissions, Auto Mode two-stage classifier, PTC, sandboxing) are verified directly via Anthropic's official engineering posts and `code.claude.com` documentation, specific internal TypeScript symbol names (`StreamingToolExecutor.ts`, `isConcurrencySafe`, `microcompact.ts`, `DEFAULT_MAX_RESULT_SIZE_CHARS`) come from third-party/community analyses and may change across client releases.
2. **Rapidly Evolving 2025–2026 Specifications:**
   - Dated Anthropic API beta identifiers (`code_execution_20250825`, `clear_tool_uses_20250919`, `tool_search_tool_bm25_20251119`, `context-management-2025-06-27`, `advanced-tool-use-2025-11-20`) reflect specific API milestones and may graduate to GA versions without beta date suffixes.
   - Codex features such as `js_repl` / Code Mode and Guardian V3 are actively evolving in `openai/codex` (including documented deprecation/gating transitions and open bug fixes around evidence serialization).
   - DeepSeek Harness (`deepseek-ai/deepseek-harness`) launched on August 13, 2026; its Cordis-based plugin surface and `Creator Mode` ecosystem are newer than Claude Code and Codex CLI and continue to iterate rapidly.

---

## References

### Anthropic / Claude Code
1. Anthropic Engineering — *Introducing advanced tool use* (Tool Search Tool, Programmatic Tool Calling, Tool Use Examples): [https://www.anthropic.com/engineering/introducing-advanced-tool-use](https://www.anthropic.com/engineering/introducing-advanced-tool-use)
2. Anthropic Engineering — *Effective context engineering for AI agents*: [https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
3. Anthropic Engineering — *Code execution with MCP*: [https://www.anthropic.com/engineering/code-execution-with-mcp](https://www.anthropic.com/engineering/code-execution-with-mcp)
4. Anthropic Engineering — *Beyond permission prompts: making Claude Code more secure and autonomous*: [https://www.anthropic.com/engineering/claude-code-sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)
5. Anthropic Engineering — *How we built Claude Code auto mode: a safer way to skip permissions*: [https://www.anthropic.com/engineering/claude-code-auto-mode](https://www.anthropic.com/engineering/claude-code-auto-mode)
6. Thariq Shihipar (Anthropic / Claude Dev Blog) — *Seeing like an agent: how we design tools in Claude Code*: [https://claude.dev/blog/seeing-like-an-agent/](https://claude.dev/blog/seeing-like-an-agent/)
7. Anthropic Platform Docs — *Tool search tool*: [https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)
8. Claude Code Documentation — *Tools Reference*, *Hooks Reference*, *Permissions*, *Sandboxing*, *Custom Subagents*:
   - [https://code.claude.com/docs/en/tools-reference](https://code.claude.com/docs/en/tools-reference)
   - [https://code.claude.com/docs/en/hooks-reference](https://code.claude.com/docs/en/hooks-reference)
   - [https://code.claude.com/docs/en/automate-actions-with-hooks](https://code.claude.com/docs/en/automate-actions-with-hooks)
   - [https://code.claude.com/docs/en/configure-permissions](https://code.claude.com/docs/en/configure-permissions)
   - [https://code.claude.com/docs/en/choose-a-permission-mode](https://code.claude.com/docs/en/choose-a-permission-mode)
   - [https://code.claude.com/docs/en/bash-sandboxing-overview](https://code.claude.com/docs/en/bash-sandboxing-overview)
   - [https://code.claude.com/docs/en/create-custom-subagents](https://code.claude.com/docs/en/create-custom-subagents)
9. Anthropic Open-Source Sandbox Runtime (`@anthropic-ai/sandbox-runtime`): [https://github.com/anthropics/sandbox-runtime](https://github.com/anthropics/sandbox-runtime)

### OpenAI Codex
10. OpenAI Codex Open-Source Repository (`codex-rs`, Apache 2.0): [https://github.com/openai/codex](https://github.com/openai/codex)
11. OpenAI Engineering (Michael Bolin) — *Unrolling the Codex agent loop*: [https://openai.com/index/unrolling-the-codex-agent-loop](https://openai.com/index/unrolling-the-codex-agent-loop)
12. OpenAI Engineering — *Unlocking the Codex harness: how we built the App Server*: [https://openai.com/index/unlocking-the-codex-harness](https://openai.com/index/unlocking-the-codex-harness)
13. OpenAI Engineering (Ryan Lopopolo) — *Harness engineering: leveraging Codex in an agent-first world*: [https://openai.com/index/harness-engineering](https://openai.com/index/harness-engineering)
14. OpenAI Developer Documentation — Codex Hub, Skills, Hooks, and MCP:
    - [https://developers.openai.com/codex](https://developers.openai.com/codex)
    - [https://developers.openai.com/codex/skills](https://developers.openai.com/codex/skills)
    - [https://developers.openai.com/codex/hooks](https://developers.openai.com/codex/hooks)
    - [https://developers.openai.com/mcp](https://developers.openai.com/mcp)

### DeepSeek Harness & DeepSeek-V3.2
15. DeepSeek AI Open-Source Repository — *DeepSeek Harness (`dsh`)* (MIT License, released August 13, 2026): [https://github.com/deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness)
16. DeepSeek AI Ecosystem Guide — *Awesome DeepSeek Agent*: [https://github.com/deepseek-ai/awesome-deepseek-agent](https://github.com/deepseek-ai/awesome-deepseek-agent)
17. DeepSeek-AI Technical Report — *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models* (December 2, 2025): [https://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)
