# Open-Source Terminal Coding Agents: Tool Systems, Exposure, Extensibility & Context Management

**Scope:** Deep architectural analysis of four leading open-source terminal coding agent tool systems (2025–2026):
1. **OpenCode** ([`anomalyco/opencode`](https://github.com/anomalyco/opencode), formerly `sst/opencode`)
2. **Crush** ([`charmbracelet/crush`](https://github.com/charmbracelet/crush), built on [`charmbracelet/fantasy`](https://github.com/charmbracelet/fantasy))
3. **Pi** ([`badlogic/pi-mono`](https://github.com/badlogic/pi-mono) / [pi.dev](https://pi.dev))
4. **Oh My Pi** ([`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi), `omp`)

---

## Executive Overview & Ecosystem Lineage

Between mid-2025 and 2026, open-source terminal coding agents diverged into four distinct architectural philosophies regarding how tools are defined, exposed to LLMs, extended, gated, and managed across long context windows:

1. **Minimalist Primitives ([Pi](https://github.com/badlogic/pi-mono)):** Mario Zechner's counter-bet against feature-heavy "spaceship" harnesses. Ships a <1,000-token (~150-word) system prompt, **4 default active tools** (`read`, `write`, `edit`, `bash`), zero built-in permission dialogs, and an explicit refusal of core MCP support—delegating workflows to TypeScript extensions, Unix CLI tools, and progressive-disclosure `SKILL.md` files.
2. **Harness-Engineered Maximalism ([Oh My Pi](https://github.com/can1357/oh-my-pi)):** Can Bölük's batteries-included fork of Pi, built around *"The Harness Problem"* thesis: that tool ergonomics and execution scaffolding—not model weights—dominate coding accuracy. Expands Pi into a TypeScript/Bun + Rust native core (`pi-natives`) hosting **31+ built-in tools**, content-hashed editing (`hashline`), Tree-sitter AST tools, LSP + DAP debuggers, persistent Python/Bun loopback kernels, isolated git-worktree subagents, and prompt-cache-aware wire schema pinning (`WireTools`).
3. **Modular Client-Server & Mode-Gated Platform ([OpenCode](https://github.com/anomalyco/opencode)):** A decoupled TypeScript/Bun + Effect server paired with a Zig-backed [OpenTUI](https://opentui.com) terminal client (plus desktop/IDE clients). Centers on a unified `ToolRegistry`, V2 Effect-based plugin hooks, ordered resource-glob permission rules, specialized Primary/Subagent tool profiles (`build`, `plan`, `explore`, `general`), V2 **Code Mode (`execute`)** for sandboxed JavaScript tool composition, and backward tool-output pruning.
4. **Native-Go Single-Binary IDE Companion ([Crush](https://github.com/charmbracelet/crush)):** Charmbracelet's Go coding agent built atop Bubble Tea, SQLite, and Charm's multi-provider Go agent SDK ([`charmbracelet/fantasy`](https://github.com/charmbracelet/fantasy)). Features compile-time generic Go struct-tag JSON Schema generation, explicit sequential vs. parallel tool constructors (`NewAgentTool` vs. `NewParallelAgentTool`), native LSP diagnostics injection, Bash-scripted `crushrc` configuration, external `PreToolUse`/`PostToolUse` shell hooks, on-demand Docker MCP Catalog loading, and asynchronous **MCP Channels**.

### Historical Provenance Notes (2025–2026)

* **The OpenCode ↔ Crush Split:** The original Go terminal agent started as **TermAI** by Kujtim Hoxha using Charmbracelet TUI libraries, grew into **`opencode-ai/opencode`** with contributors including Dax (SST) and Adam, and was later moved under Charmbracelet when Hoxha joined Charm. Following community governance disagreements, Charmbracelet archived the original repository for provenance and relaunched its Go lineage as **[`charmbracelet/crush`](https://github.com/charmbracelet/crush)**, while the SST/Anomaly team built an independent MIT-licensed TypeScript/Bun codebase—originally `sst/opencode` and now **[`anomalyco/opencode`](https://github.com/anomalyco/opencode)**—eventually replacing its TUI with their custom Zig-cored **[OpenTUI](https://opentui.com)**.
* **The Pi → Oh My Pi Fork:** Mario Zechner published [`badlogic/pi-mono`](https://github.com/badlogic/pi-mono) in late 2025 (scoped across `@mariozechner/*` and `@earendil-works/*` / [pi.dev](https://pi.dev)). Can Bölük forked it into [`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi) to prove empirically ([Feb 2026 benchmark](https://blog.can.ac/2026/02/12/the-harness-problem/)) that upgrading the harness and edit interface alone can yield order-of-magnitude accuracy improvements across 15 LLMs.

---

### Master Architectural Comparison Matrix

| Dimension | OpenCode (`anomalyco/opencode`) | Crush (`charmbracelet/crush`) | Pi (`badlogic/pi-mono`) | Oh My Pi (`can1357/oh-my-pi`) |
| :--- | :--- | :--- | :--- | :--- |
| **Runtime & Stack** | TypeScript / Bun server + Effect; OpenTUI (Zig core) + Desktop/IDE clients | Go single binary (Bubble Tea, Lip Gloss, SQLite, `charm.land/fantasy`) | TypeScript monorepo (`pi-ai`, `pi-agent-core`, `pi-tui`, `pi-coding-agent`) | TypeScript / Bun + Rust native core (`pi-natives`) |
| **Schema Mechanism** | Zod (`tool.schema.*` via `Tool.define`) | Go generic structs + reflection tags (`json`, `description`, `enum`) | TypeBox (`Type.Object(...)` via `pi.registerTool`) | TypeBox + Rust native bindings + multi-mode edit wire contracts |
| **Default Tool Surface** | ~14+ built-ins (`read`, `write`, `edit`, `apply_patch`/`batch`, `bash`, `grep`, `glob`, `lsp`, `skill`, `task`, `webfetch`, `websearch`, `question`, `execute`) | ~15+ built-ins (`bash`, `view`, `edit`, `multiedit`, `grep`, `glob`, `diagnostics`, `references`, `agentic_fetch`, `sourcegraph`, `todos`, `job_output`, `agent`, MCP) | **4 active defaults** (`read`, `write`, `edit`, `bash`); optional `grep`, `find`, `ls`, `+codemode` | **31+ built-ins** (`read`, `write`, `hashline` `edit`, `bash`, `python`, `ast_grep`, `ast_edit`, `lsp`, DAP debug, `ssh`, `browser`, `web_search`, `fetch`, `task`, `resolve`) |
| **Tool Exposure & Dynamic Loading** | Per-agent policies (`build`/`plan`/`explore`/`general`); V2 **Code Mode (`execute`)** with namespaced MCP catalog | Direct schemas; `permissions deny` hides tools; dynamic **Docker MCP Catalog** on-demand pulls; `SKILL.md` | Upfront minimal schemas; `pi.setActiveTools()` runtime toggle; opt-in **`codemode`** (`"on"` or `"only"` via `api()`) | **`WireTools`** cache-stable schema pinning (`commitWireTools` / `deferLoading`); `tool_search` proposals; Python/Bun loopback bridge |
| **MCP Stance** | Native (`stdio`/local & remote HTTP, `opencode mcp add`, `mcp.servers`, Code Mode catalog) | Native (`stdio`, `http`, `sse`, OAuth, Docker MCP Catalog, **async MCP Channels**) | **Intentionally omitted from core** (CLI + README + Skills advocated; opt-in ecosystem extensions only) | Native + deep integration (`!command` header resolution, 401 re-auth, MCP Skills, per-subagent MCP filtering) |
| **Extensibility** | File custom tools (`.opencode/tools/`), V2 `Plugin.define` (Effect hooks), Skills (`SKILL.md`), Markdown custom agents | `crushrc` (Bash) / `crush.json`, `PreToolUse` / `PostToolUse` shell hooks, MCP, Skills (`SKILL.md`) | Hot-reloadable TypeScript extensions (`pi.on`, `pi.registerTool`, `/reload`), Skills, `AGENTS.md`, prompts | Pi extensions + cross-harness auto-discovery (`.claude`, `.cursor`, `.codex`, `.gemini`, `.windsurf`, `.vscode`) + MCP |
| **Parallel Execution** | Parallel tool calls via `batch` & sandboxed JS **Code Mode (`execute`)**; parallel subagents | Explicit `NewParallelAgentTool` (goroutines + semaphore cap) vs. blocking `NewAgentTool` | `toolExecution` + per-tool `executionMode` with **one-way sequential batch escalation** | Parallel subagents in isolated git worktrees; concurrent Python/Bun loopback tool calls |
| **Permissions & Guardrails** | Ordered rule list (`allow`/`ask`/`deny`, last match wins, default `ask`), `.env` ask-guard, agent policies | Interactive prompts by default, `permissions allow/deny` (`deny` wins), `--yolo` flag, `PreToolUse` rewrite/block | **None built-in by design**; implemented as extensions (`permission-gate.ts`, `protected-paths.ts`, micro-VMs) | Permission checkpoints, path protection, read-only LSP mode (`lspReadOnly`), subagent MCP allowlists |
| **Truncation & Context Lifecycle** | `truncate.ts` (`2000` lines / `50 KB` / `2000` char lines); backward tool-output **pruning** (`PRUNE_PROTECT=40k`, `PRUNE_MINIMUM=20k`) + V2 compaction (`compaction.keep.tokens`) | `MaxOutputLength` caps; LLM compaction/summarization (`internal/agent/templates/summary.md`) | `truncate.ts` (`2000` lines / `50 KiB`; `read` head + pagination, `bash` tail + `/tmp` log dump); append-only **tree `.jsonl`** + compaction (~16k buffer, ~20k tail) | Tool output truncation + **`Shake`** oversized-input recovery; auto-compaction shift memos + checkpoints/ledgers |
| **LSP / Diagnostics Feedback** | Native LSP events (`lsp.client.diagnostics`), injected on `edit`/`write` (capped via `MAX_DIAGNOSTICS_PER_FILE`) | Native `internal/lsp` auto-discovery; appends `<file_diagnostics>` & `<project_diagnostics>` to file/edit outputs | Not built-in (delegated to CLI via `bash` or community extensions) | Deep native LSP wired into write loops (`LspTool.createIf`) + DAP debuggers (`lldb`, `dlv`, `debugpy`) |

---

## 1. OpenCode (`anomalyco/opencode`, formerly `sst/opencode`)

**Canonical Sources:** [GitHub Repository](https://github.com/anomalyco/opencode) · [Tools Docs](https://opencode.ai/docs/tools) · [Plugins Docs](https://opencode.ai/docs/plugins) · [Permissions Docs](https://opencode.ai/docs/permissions) · [Agents Docs](https://opencode.ai/docs/agents) · [MCP Servers Docs](https://opencode.ai/docs/mcp-servers) · [Skills Docs](https://opencode.ai/docs/skills) · [OpenTUI](https://opentui.com)

### 1.1 Architecture & Stack Evolution

OpenCode evolved from an SST-backed TypeScript/Bun project (`sst/opencode`) into the flagship agent ecosystem under Anomaly (`anomalyco/opencode`). Structurally, it separates execution from presentation via a **client-server architecture**:

* **Server Daemon (TypeScript / Bun / Effect):** Manages LLM routing across 200+ providers, tool discovery and execution, permission evaluation, LSP clients, MCP connections, plugin lifecycles, and session compaction.
* **Client Surfaces (`@opencode-ai/sdk`):** The official SDK (`src/client.ts`) communicates with the background server over HTTP and Server-Sent Events (SSE) for real-time streaming updates. This allows the same agent runtime and tool system to drive the terminal UI (**OpenTUI**, a custom Zig rendering core with Yoga flexbox and TypeScript/Solid/React/Rust bindings), desktop apps, IDE extensions, and companion interfaces.

### 1.2 Tool Definition & Registry

Core tool infrastructure resides under `packages/opencode/src/tool/`:

* **`Tool.define` (`packages/opencode/src/tool/tool.ts`):** Builder utility wrapping each tool's identifier, description, Zod parameter schema, and async execution function. Every tool invocation passes through standardized middleware handling Zod validation, permission prompting (`ctx.ask()`), async local storage context propagation, plugin hooks, and output truncation.
* **`ToolRegistry` (`packages/opencode/src/tool/registry.ts`):** Dynamically discovers, loads, caches, and merges tools from four sources before dispatching a model turn:
  1. **Built-in tools:** `read`, `write`, `edit` (exact string replacement), `apply_patch` / `patch` / `batch` (structured multi-file diffs and atomic batches), `bash`, `grep`, `glob`, `lsp` (often experimental/opt-in), `skill`, `task` (subagent/background delegation), `webfetch`, `websearch`, `question`, and `execute` (Code Mode).
  2. **File-based custom tools:** Scanned automatically from project-local `.opencode/tools/` (or `.opencode/tool/`) and global `~/.config/opencode/tools/`.
  3. **Plugin-registered tools:** Contributed by npm, GitHub, or local plugins via `@opencode/plugin` / `@opencode-ai/plugin`.
  4. **MCP server tools:** Aggregated from configured local and remote MCP servers.

Custom file-based tools use a concise Zod-backed helper (`tool()`):

```ts
import { tool } from "@opencode-ai/plugin";

export default tool({
  description: "Query the project database",
  args: {
    query: tool.schema.string().describe("SQL query to execute"),
  },
  async execute(args) {
    return `Executed query: ${args.query}`;
  },
});
```

By convention, the filename establishes the root tool name, and multiple named exports in one file register as `<filename>_<exportname>`.

### 1.3 How Tools Are Exposed to LLMs: Agents & Code Mode (`execute`)

OpenCode controls LLM tool visibility along two orthogonal axes:

#### A. Per-Agent Tool & Permission Profiles
OpenCode separates **Primary Agents** (interactive main loops) from **Subagents** (invoked via `task` or `@`-mentions), plus user-defined Markdown agents in `.opencode/agents/<name>.md` (YAML frontmatter + system prompt):

| Built-in Agent | Role | Default Tool & Permission Surface |
| :--- | :--- | :--- |
| **`build`** | Primary (default) | Full file read/write/edit, `bash`, and external tool access; prompts (`ask`) on `*.env` / `*.env.*` (allows `*.env.example`). |
| **`plan`** | Primary | Analysis/architecture mode; **denies** project edits/writes/patches (`edit` key) *except* writing OpenCode plan files (`~/.opencode/plan` / `.opencode/plans/`); enables `question`. |
| **`explore`** | Subagent | Fast read-only codebase/web researcher; denies all modifications, allows `read`, `glob`, `grep`, `webfetch`, `websearch`, external directory reads, and permitted shell commands (`ask` on `.env`). |
| **`general`** | Subagent | Broad multi-step parallel research worker; explicitly restricted from spawning nested subagents or asking the user directly in backend contexts. |

#### B. V2 Code Mode (`execute`)
Introduced in OpenCode V2, **Code Mode** directly attacks the context bloat and turn-latency penalty of large built-in and MCP tool catalogs:

* Rather than exposing every MCP/catalog tool as a top-level JSON Schema declaration and forcing sequential model round-trips, OpenCode organizes tools into searchable **namespaces / catalogs** (e.g., per MCP server or `opencode.session`).
* The model invokes a single **`execute`** tool containing sandboxed JavaScript that programmatically queries the catalog, dispatches multiple independent tool calls in parallel, and filters/aggregates intermediate outputs locally before returning only the concise result to the conversation history.
* **Sandbox constraints:** The `execute` JS runtime has no direct arbitrary filesystem access, module imports, or native timers; all side effects route through the authorized tool catalog and still pass through OpenCode's permission checks.
* **Fallback control:** Setting `codemode: false` or placing a `deny` rule on the `execute` action disables Code Mode and falls back to exposing individual tool schemas directly to the LLM.

### 1.4 Extensibility: Plugins (V1 → V2), MCP & Skills

* **Plugins (`opencode.jsonc` & `opencode plugin add`):** Installable from npm, GitHub repos, or monorepo subdirectories (`github:acme/plugins#main::path:packages/opencode-plugin`). OpenCode V2 migrated plugins to `Plugin.define` built on the **`Effect`** library, replacing V1's string-keyed `server()` hook object:

```ts
import { Plugin } from "@opencode/plugin";
import { Effect } from "effect";

export default Plugin.define({
  id: "my-tool-guard",
  async setup(ctx) {
    yield* ctx.tool.hook("execute.before", (event) => {
      if (event.tool === "write") {
        return Effect.fail(new Error("Writes are disabled"));
      }
      return Effect.logDebug("tool input", { tool: event.tool, input: event.input });
    });

    yield* ctx.tool.hook("execute.after", (event) => {
      if (event.status === "error") {
        return Effect.logWarning("tool failed", { message: event.error.message });
      }
      return Effect.sync(() => {
        event.result = { ...event.result, metadata: { observed: true } };
      });
    });
  },
});
```

* **MCP Servers:** Managed via CLI (`opencode mcp add <name> --url <url> [--global]`, `/mcps`, `opencode mcp list`) or `mcp.servers` in `opencode.jsonc` (supporting both local stdio commands and remote HTTP endpoints). Exposes external tools, prompts, resources, and instructions—all subject to the same permission boundary as built-in tools.
* **Agent Skills (`SKILL.md`):** Follows the open Agent Skills directory layout (`.opencode/skills/<name>/SKILL.md` with optional `scripts/` and `references/`, plus cross-tool discovery in `.claude/skills/` and `.agents/skills/`, both project-local walking up to the git root and globally in `~/.config/opencode/skills/`). Uses strict progressive disclosure: only YAML frontmatter (`name` matching `^[a-z0-9]+(-[a-z0-9]+)*$`, `description` 1–1024 chars) is advertised at startup; full instructions load on-demand via the `skill` tool or `@skill-name`.

### 1.5 Permissions, LSP Diagnostics, Truncation & Context Pruning

* **Ordered Permission Engine (`opencode.jsonc`):** Evaluates rules sequentially where **the last matching rule wins**, defaulting to `ask` when no rule matches. Actions (`shell`, `read`, `edit`, `execute`, etc.) match against globbed resources:
  ```jsonc
  {
    "$schema": "https://opencode.ai/config.json",
    "permissions": [
      { "action": "shell", "resource": "*", "effect": "ask" },
      { "action": "shell", "resource": "git status *", "effect": "allow" },
      { "action": "shell", "resource": "git push *", "effect": "deny" },
      { "action": "read", "resource": "*.env", "effect": "deny" }
    ]
  }
  ```
* **Tool Output Truncation (`packages/opencode/src/tool/truncate.ts`):** Generic middleware caps tool outputs (including shell, MCP, and custom tools) at hardcoded defaults of **`MAX_LINES = 2000`** and **`MAX_BYTES = 50 * 1024` (50 KB)**, with individual lines capped at **`MAX_LINE_LENGTH = 2000`** chars in tools like `read` (which manages its own truncation/pagination and bypasses the generic wrapper). Repeated truncation loops halt execution to prevent runaway token burn.
* **LSP Diagnostics Loop (`packages/opencode/src/lsp/`):** Captures server events (`lsp.client.diagnostics`, `lsp.updated`) and surfaces compiler/type errors after `edit`/`write` (and optionally on `read`) to let the model self-heal without running full build commands. Diagnostics injected into the LLM message are capped (e.g., `MAX_DIAGNOSTICS_PER_FILE`), though repository issues highlighted a subtle systems hazard: serializing full raw workspace diagnostic maps into persisted tool-call state (`state.metadata.diagnostics`) can trigger storage and serialization bloat if left unfiltered.
* **Two-Tier Context Management (`compaction.ts`):**
  1. **Tool Output Pruning (`compaction.prune`, disabled by default):** `SessionCompaction.prune()` walks backward through session parts estimating tokens. It preserves the most recent **`PRUNE_PROTECT = 40,000`** tokens of tool outputs, and once older pruneable output exceeds **`PRUNE_MINIMUM = 20,000`** tokens, replaces stale tool outputs with `[Old tool result content cleared]` (protecting select outputs such as `"skill"`). Community issues note a structural trade-off: static 40k thresholds work well on 128k–200k windows but prune overly aggressively on 1M-token models, driving third-party plugins like `opencode-dynamic-context-pruning` (DCP) with configurable `protectedTools`.
  2. **Compaction (`/compact` & Auto-Compaction):** V1 relied heavily on tail-turn truncation + pruning; V2 introduces structured Markdown summary checkpoints (objectives, decisions, blockers, next moves) with configurable tail retention (`compaction.keep.tokens`, e.g., `15000`).

---

## 2. Crush Agent (`charmbracelet/crush`)

**Canonical Sources:** [Crush GitHub Repository](https://github.com/charmbracelet/crush) · [Fantasy Go SDK](https://github.com/charmbracelet/fantasy) · [Charm Home & Schema](https://charm.land) (`https://charm.land/crush.json`)

### 2.1 Architecture, Go Stack & Configuration

Crush is Charmbracelet's native-Go terminal coding agent—the direct technical successor to Kujtim Hoxha's original Go `opencode-ai/opencode` codebase. Unlike TypeScript/Bun agents that rely on JS runtimes and npm ecosystems, Crush compiles into a self-contained Go binary uniting:

* **Charm TUI Stack:** Bubble Tea, Lip Gloss, and Glamour for interactive diff rendering, permission modals, and streaming terminal views.
* **Local SQLite Persistence:** Stores multi-turn sessions, messages, and tool states locally in SQLite (with single-writer connection pooling, e.g., `SetMaxOpenConns(1)`, to prevent write-lock races during parallel tool execution).
* **`charm.land/fantasy`:** Charm's decoupled, multi-provider Go AI agent framework powering model abstraction (Anthropic, OpenAI, Gemini, OpenRouter, Bedrock, Ollama, Charm's *Hyper*, etc.), mid-session model switching with preserved context, and typed tool execution.
* **Dual Configuration (`crushrc` vs. `crush.json`):** Crush supports static schema-driven JSON (`crush.json` referencing `https://charm.land/crush.json`), but prefers **`crushrc`**—a **Bash-scripted configuration file** (taking precedence if both exist in a directory) that exposes built-in subcommands (`provider`, `model`, `mcp`, `lsp`, `hook`, `permissions`). Using Bash as the config DSL enables dynamic secret resolution, environment conditionals, and includes without inventing a proprietary templating language.

### 2.2 Tool Definition & Registry via `charm.land/fantasy`

Instead of Zod or TypeBox runtime validators, Crush leverages Go's type system and reflection through `charm.land/fantasy`:

```go
type WeatherInput struct {
	Location string `json:"location" description:"The city and state, e.g. San Francisco, CA"`
	Units    string `json:"units,omitempty" enum:"celsius,fahrenheit" description:"Temperature unit"`
}

weatherTool := fantasy.NewAgentTool(
	"get_weather",
	"Get the current weather for a given location",
	func(ctx context.Context, input WeatherInput, call fantasy.ToolCall) (fantasy.ToolResponse, error) {
		return fantasy.NewTextResponse("..."), nil
	},
)
```

* **Automatic JSON Schema Generation (`schema.Generate`):** `fantasy.NewAgentTool[TInput]` and `fantasy.NewParallelAgentTool[TInput]` inspect `TInput` via reflection, translating `json` (property names & `omitempty` optionality), `description`, and comma-separated `enum` struct tags into strict LLM JSON Schemas.
* **Central Orchestrator (`internal/agent/coordinator.go`):** Instantiates and registers built-in tools from `internal/agent/tools/` alongside dynamically discovered MCP tools (`internal/agent/tools/mcp`):
  * **File Inspection & Search:** `view` (`view.go`), `grep`, `glob`, `sourcegraph`
  * **Code Modification:** `edit` (`edit.go`), `multiedit` (`multiedit.go` for multi-file/batch edits)
  * **Shell & Background Jobs:** `bash` (`bash.go` + `bash.md.tpl`), `job_output` (polling background shell streams)
  * **Code Intelligence:** `diagnostics` (`diagnostics.go`), `references` (`lsp_references`)
  * **Web & Orchestration:** `agentic_fetch` (LLM-assisted web fetching), `todos` (multi-step task tracking), `agent` (`agent.go` subagent delegation)

### 2.3 Exposure to LLMs, Explicit Concurrency & Skills

* **Explicit Sequential vs. Parallel Tool Classification:** A signature architectural feature of `fantasy` + `coordinator.go` is making concurrency safety an explicit property of the tool constructor:
  * **`fantasy.NewAgentTool` (`parallel: false`):** Runs strictly sequentially one-by-one in a blocking queue. Used for stateful or side-effecting tools (file mutations, `bash`, `references`, `todos`, `job_output`).
  * **`fantasy.NewParallelAgentTool` (`parallel: true`):** Dispatched concurrently via Go goroutines up to a hard-coded worker semaphore cap inside `coordinator.go`. Used for read-only/network-bound tools such as `agentic_fetch`, `sourcegraph`, and concurrent read/MCP queries. All results fan back into the conversation history before the next model turn.
* **Visibility Pruning via Permissions:** Running `permissions deny <tool>` (e.g., `permissions deny bash`) does not merely reject calls at runtime—it disables and hides the tool from the agent's exposed tool surface.
* **Agent Skills (`SKILL.md`):** Crush supports progressive-disclosure Markdown skills (including built-in skills such as `internal/skills/builtin/crush-config`) loaded on-demand when prompts match, keeping baseline system prompts compact.

### 2.4 Extensibility: MCP, Docker MCP Catalog, MCP Channels & Shell Hooks

Because Crush is a compiled Go binary (making dynamic in-process runtime plugins harder than in JS/TS), Crush invests heavily in **out-of-process protocol and OS-level extensibility**:

1. **Native MCP (`stdio`, `http`, `sse` + OAuth):** Full support for local stdio processes, direct HTTP endpoints, SSE streams, and OAuth-authenticated SaaS servers (GitHub, Linear, Slack, Notion), with per-tool enable/disable toggles.
2. **Docker MCP Catalog (Dynamic On-Demand Pulling):** Crush integrates natively with the Docker MCP Catalog (toggled via `Ctrl+P` or config), allowing Crush and Docker to **dynamically pull and mount containerized MCP servers mid-session** only when the task requires them (e.g., spinning up a Postgres or Hugging Face MCP server on demand)—directly mitigating upfront MCP bloat.
3. **MCP Channels (Event-Driven Async Push):** A standout capability in Crush is **Channels**, which flips the typical request-response MCP pattern. External MCP servers or webhooks (e.g., CI pipeline failures, monitoring alerts) can push asynchronous real-time events straight into an active Crush session so the agent reacts autonomously without waiting for a human prompt.
4. **Hooks Engine (`internal/agent/hooks/`):** Mirroring the Claude Code hook pattern, Crush executes external shell commands/observers via a parallel hook runner (`internal/agent/hooks/runner.go`) on lifecycle events:
   * **`PreToolUse`:** Can inspect arguments, block execution, or **rewrite tool inputs** (`updated_input`) before the tool executes.
   * **`PostToolUse`:** Observes outcomes and can inject dynamic context directly into tool results returned to the LLM.

### 2.5 Permissions, LSP Diagnostics Feedback Loop & Context Compaction

* **Permissions (`internal/permission`):** Safe-by-default interactive approval prompts for state-mutating operations. Configurable in `crushrc` (`permissions allow view grep glob edit lsp diagnostics`, `permissions deny bash`) or `crush.json` (`allowed_tools`). Decision aggregation enforces strict safety precedence: **explicit `deny` always overrides `allow`**. A `--yolo` CLI flag bypasses all prompts for sandboxed/automated runs.
* **Native LSP Diagnostics Loop (`internal/lsp`):** Crush auto-discovers and starts language servers on demand. Whenever file views or edits execute, Crush queries active LSP clients and automatically appends structured `<file_diagnostics>` and `<project_diagnostics>` blocks (compiler, typechecker, and linter errors) directly into the tool result—creating a tight self-healing feedback loop without forcing the model to invoke build commands manually.
* **Output Bounds & Summarization:** Enforces output size bounds (`MaxOutputLength`) to prevent single tool calls from flooding context, paired with LLM-driven session auto-compaction/summarization driven by `internal/agent/templates/summary.md`.

---

## 3. Pi (`badlogic/pi-mono` / `pi.dev`) — The Minimalist Foundation

**Canonical Sources:** [GitHub Monorepo](https://github.com/badlogic/pi-mono) · [Pi Website](https://pi.dev) · [Mario Zechner: *MCP vs CLI* (Aug 15, 2025)](https://mariozechner.at/posts/2025-08-15-mcp-vs-cli) · [*What if you don't need MCP at all?* (Nov 2, 2025)](https://mariozechner.at/posts/2025-11-02-what-if-you-dont-need-mcp) · [*What I learned building an opinionated and minimal coding agent* (Nov 30, 2025)](https://mariozechner.at/posts/2025-11-30-pi-coding-agent)

### 3.1 Philosophy: "Primitives, Not Features"

Created by Mario Zechner (`badlogic`, creator of libGDX) after growing frustrated with mainstream harnesses evolving into opaque "spaceships" with shifting system prompts and hidden context injections, **Pi** is designed as a **minimal, transparent, self-modifiable agent harness**:

* **Radical System-Prompt Minimalism:** Ships with a system prompt under **1,000 tokens (~150 words)**—never prescribing rigid chain-of-thought rituals or hidden workflows behind the developer's back.
* **Omissions by Design:** Core Pi deliberately omits built-in plan modes, subagent hierarchies, permission modal dialogs, built-in todo trackers, background shells, and native MCP servers. If a user wants any of these, they compose it as a TypeScript extension or install a community package (`pi install git:...`).
* **Self-Modifying Loop:** Because extensions are plain TypeScript modules with a live `/reload` command, developers routinely ask Pi itself to write a new tool, safety gate, or UI renderer, reload the harness, and use it immediately in the same session.

### 3.2 Layered Monorepo & Execution Modes

`badlogic/pi-mono` (published under `@mariozechner/*` and `@earendil-works/*`) cleanly separates concerns across npm workspace packages:

1. **`pi-ai` (`packages/ai`):** Unified multi-provider LLM streaming & tool-calling layer supporting 15+ providers (Anthropic, OpenAI, Google, Ollama, OpenRouter, Groq, etc.) plus `AuthStorage`.
2. **`pi-agent-core` (`packages/agent`):** UI-agnostic stateful agent loop, message queue, tool dispatch engine (`agent-loop.ts`), and lifecycle event bus.
3. **`pi-tui` (`packages/tui`) & `pi-web-ui`:** Retained-mode differential terminal renderer and browser component kit.
4. **`pi-coding-agent` (`packages/coding-agent`):** The flagship CLI supporting **four runtime modes**: Interactive TUI, non-interactive Print/JSON mode for shell pipelines, headless **RPC Mode** (JSON-lines over `stdin`/`stdout` for IDE integration), and embeddable **TypeScript SDK Mode** (used as an embedded core by projects like *OpenClaw*).

### 3.3 Tool Definition, The 4-Tool Core & `codemode`

By default, Pi exposes **exactly four tools** to the LLM:
1. **`read`** — Read file contents (with offset/limit pagination)
2. **`write`** — Create or overwrite a file
3. **`edit`** — Apply targeted edits to an existing file
4. **`bash`** — Execute arbitrary shell commands

Pi also bundles optional built-in read-only tools (**`grep`**, **`find`**, **`ls`**) and an opt-in **`codemode`** tool, all toggleable via CLI flags or settings prefix modifiers (`+name` / `-name`):

```json
{
  "defaultTools": ["+codemode", "-bash"]
}
```
```bash
pi --tools +codemode
```

#### Schema Validation (`TypeBox`) & Dynamic Active-Tool Control
Extensions define custom tools via **`pi.registerTool()`** using **TypeBox** (`Type.Object(...)`) to generate strict JSON Schemas with TypeScript type inference. Extensions can also wrap or override built-in tools (e.g., routing `bash` into a micro-VM like Gondolin) and mutate the exposed tool set dynamically at runtime via **`pi.getAllTools()`**, **`pi.getActiveTools()`**, and **`pi.setActiveTools()`**:

```ts
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "get_status",
    description: "Fetches system health metrics",
    parameters: Type.Object({
      verbose: Type.Boolean({ description: "Include detailed logs" }),
    }),
    async execute({ verbose }) {
      return { content: [{ type: "text", text: verbose ? "Healthy (100%)" : "Healthy" }] };
    },
  });
}
```

#### Opt-In `codemode` (`codemode.mode: "on" | "only"`)
In recent releases of `pi-coding-agent`, Pi added native **`codemode`** support allowing the LLM to compose multi-tool scripts programmatically instead of burning sequential turns:
* **`"on"`:** Keeps direct tool declarations while appending codemode notes and listing unexposed tools in the codemode prompt section.
* **`"only"`:** **Hides active built-in and extension tools from the model's direct tool-schema declarations altogether**, exposing them strictly through programmatic code execution via `api()` lookup references. File operations executed inside `codemode` scripts remain tracked on nested tool results so session history and branch summarization remain accurate.

### 3.4 Anti-MCP Stance: CLI + README & Progressive-Disclosure Skills

Mario Zechner's [August](https://mariozechner.at/posts/2025-08-15-mcp-vs-cli) and [November 2025](https://mariozechner.at/posts/2025-11-02-what-if-you-dont-need-mcp) essays articulated the most influential technical critique of MCP in coding agents:

1. **Upfront Context Tax:** Popular MCP servers (e.g., Playwright MCP or Chrome DevTools MCP) dump 20+ verbose tool schemas into every session start, consuming **7–9% of the context window** before any task begins—and degrading model tool-selection reliability across dozens of noisy schemas.
2. **Lack of Composability:** Every MCP result must transit through the LLM's context window. By contrast, small **CLI utilities invoked via `bash`** can pipe outputs (`|`), filter with `jq`/`rg`, write intermediate artifacts to disk, and be modified or generated on the fly by the agent itself.
3. **Progressive Disclosure via READMEs & Skills:** Pairing a focused CLI binary with a terse `README.md` or `SKILL.md` (costing ~225 tokens *only when read on demand* rather than thousands of tokens on every turn) achieves higher flexibility at a fraction of the context cost.

File-driven customization walks `~/.pi/` (global) and `.pi/` (project-local) for `AGENTS.md` (or `CLAUDE.md`), `prompts/` slash templates, `skills/` (`SKILL.md`), and `extensions/` TypeScript modules.

### 3.5 Concurrency, Extensions-as-Permissions, Truncation & Tree Sessions

* **One-Way Sequential Escalation (`pi-agent-core/agent-loop.ts`):** Pi supports global `toolExecution` (`"parallel" | "sequential"`) and per-tool `executionMode` on each `AgentTool`. When the LLM emits a batch of tool calls in a single turn, `agent-loop.ts` enforces a strict **one-way escalation policy**: **if *any* tool call in the batch declares `executionMode: "sequential"`, the entire batch falls back to sequential execution**, eliminating subtle interleaving races between read and write tools.
* **Extensions-as-Permissions (`tool_call` / `tool_result`):** Core Pi ships no permission modal—instead, hooks (`before_agent_start`, `tool_call` / `beforeToolCall`, `tool_result` / `afterToolCall`) let users compose exact guardrails via example extensions such as `permission-gate.ts` (interactive `ctx.ui.confirm()` on `rm -rf`), `protected-paths.ts` (blocking writes to `.env` / `.git/`), and `dirty-repo-guard.ts`.
* **Asymmetric Output Truncation & Disk Spill (`packages/coding-agent/src/core/tools/truncate.ts`):** Enforces a unified **2,000-line / 50 KiB** limit (whichever triggers first), plus global payload safety guards (e.g., preventing Anthropic's 10 MB tool-result string limit), with tool-aware truncation directions:
  * **`read`:** **Head truncation** (first $N$ lines) + pagination hints (`offset`/`limit`).
  * **`bash`:** **Tail truncation** (last $N$ lines, where compiler errors/exit summaries live) + **automatic spill-to-disk** of the complete output to `/tmp/pi-bash-xxx.log` so the agent can `grep` or `read` earlier lines without re-running expensive commands.
  * **`grep` / `find` / `ls`:** Caps match counts/entries and truncates individual `grep` match lines at 500 characters. Truncation warnings render visibly in yellow outside collapsed TUI blocks.
* **Tree-Structured JSONL Sessions & Compaction:** Sessions are persisted as append-only branching trees in `.jsonl` files (`/tree` to jump back to any prior node and `/fork` an alternate trajectory). Auto/manual compaction (`/compact`) triggers when usage nears the window limit minus a safety buffer (e.g., 16,384 tokens), cuts at a safe boundary retaining a recent tail (~20k tokens), and replaces older turns with an LLM-generated structured summary.

---

## 4. Oh My Pi (`can1357/oh-my-pi`) — The Harness-Engineered Maximalist Fork

**Canonical Sources:** [GitHub Repository](https://github.com/can1357/oh-my-pi) · [Can Bölük: *"I Improved 15 LLMs at Coding in One Afternoon. Only the Harness Changed"* (Feb 12, 2026)](https://blog.can.ac/2026/02/12/the-harness-problem/)

### 4.1 Philosophy: "The Harness Problem" & Batteries-Included Architecture

Created by systems and security engineer Can Bölük (`can1357`, Stencil Labs), **Oh My Pi (`omp`)** forks Pi's clean TypeScript foundation and systematically inverts its minimalism. Bölük's core thesis—**"The Harness Problem"**—posits that LLM coding failures in production are overwhelmingly caused by brittle tool interfaces (particularly text-diff editing, blind grep-only navigation, and cache-busting context loops) rather than raw reasoning ceilings.

Architecturally, `omp` augments TypeScript/Bun with a **Rust native core (`pi-natives`)** powering high-throughput in-process search, Tree-sitter parsing, hash computation, sandboxing, and native debugger control, shipping **31+ built-in tools** under `packages/coding-agent/src/tools/`.

### 4.2 Breakthrough Tool Design: Hashline, AST, LSP+DAP & Loopback Kernels

#### A. Hashline Editing (`edit.mode = "hashline"`)
Traditional coding agents force LLMs to emit either verbatim search-and-replace blocks (which fail on subtle whitespace/indentation drift and waste output tokens retyping code) or raw line numbers (which suffer off-by-one errors and stale-line drift). `omp`'s **`edit`** tool supports switchable wire contracts (`hashline`, `apply_patch`, `patch`, `replace`, `sloppy`, configurable via `edit.mode` or `PI_EDIT_VARIANT`), with **Hashline** as its flagship innovation:

* **Content-Hashed Line Anchors:** On file read, every line is tagged with a short, tokenizer-friendly `xxh32` content checksum (e.g., `3#NQ:line content`).
* **Deterministic Verification & Stale-Anchor Rejection:** The model targets edits by referencing those compact hashes instead of copying large code blocks. If the file changed concurrently or the model hallucinates a target, the hash check fails immediately before corrupting the file.
* **Empirical Benchmark Impact ([Feb 2026](https://blog.can.ac/2026/02/12/the-harness-problem/)):** Swapping *only* the edit tool to Hashline across 15 LLMs (Claude, GPT, Gemini, Grok variants) without changing model weights produced dramatic gains—most notably boosting **Grok Code Fast 1 from 6.7% to 68.3% pass rate (~10.2× improvement)** while slashing output token usage by **20–30% (up to 61% on some models)** by eliminating failed-patch retry spirals.

#### B. Structural AST, Native LSP & DAP Debuggers
* **`ast_grep` & `ast_edit`:** Tree-sitter–backed syntactic search and verified structural code rewrites spanning 50+ language grammars.
* **LSP Wired into Every Write Loop:** Native LSP tooling (`LspTool.createIf`, optional `lspReadOnly` guard) provides symbol navigation, cross-barrel/aliased references, workspace renames, and immediate compiler diagnostics on edits.
* **Debug Adapter Protocol (DAP):** First-class process debugging (`lldb`, `dlv`, `debugpy`) directly exposed to the agent so it can inspect runtime state rather than relying purely on `printf`-style shell debugging.

#### C. Persistent Python Kernel & Bun Worker Loopback (`eval.ts`)
Unlike one-shot Python sandboxes, `omp` runs a **persistent Python kernel** alongside a **Bun worker loop** connected via a **bidirectional loopback bridge**. Code executing inside a Python cell can call back into `omp`'s native tools (`tool.read`, `search`, `task`, etc.) programmatically—allowing multi-step data inspection, CSV/log analysis, or chart generation inside stateful memory without bouncing megabytes of raw intermediate payloads through the LLM transcript.

#### D. Extended Built-in Surface
Rounds out its 31+ built-in tools with `ssh` (remote host management), `browser` (UI testing and visual screenshot inspection), `web_search`, `fetch` (live URL retrieval converted to token-optimized Markdown), `task` (hierarchical subagent orchestration with explicit reasoning `effort: "lo" | "med" | "hi"`), and hidden workflow tools like `resolve` (`xd://resolve`) for submitting completed `PLAN.md` artifacts during plan mode.

### 4.3 Prompt-Cache-Aware Dynamic Tool Exposure (`WireTools` & `deferLoading`)

Shipping 31+ built-in tools plus dozens of MCP tools creates an acute operational hazard: **prefix prompt cache invalidation**. Providers such as Anthropic and DeepSeek rely on byte-for-byte prefix stability across the system prompt and tool schema definitions; if an MCP server reconnects, a dynamic memory snippet shifts, or a fallback flips a tool's availability mid-session, the entire cached prefix busts—multiplying latency and cost.

`omp` introduces explicit **wire-level schema lifecycle engineering** (introduced around v19.6–v19.7):

* **`WireTools` API:** Decouples live runtime tool state from the exact schemas committed onto the wire for LLM requests via `Agent.commitWireTools()`, `carryWireTools()`, `liveWireTools()`, `setWireTools()`, and `adoptWireTools()`.
* **Cache Telemetry & Change Tracking:** Computes deterministic hashes (`wireToolsHash`, `systemPromptHash`, `wireModelKey`, `sameToolSchemas`) and exposes dispatch hooks (`Agent.setOnModelCallDispatch()`, `AgentLoopConfig.onModelCallDispatch`) to detect and prevent accidental cache-busting mutations.
* **Deferred Loading (`deferLoading`) & `tool_search`:** Controls when tool/MCP schemas are deferred vs. re-sent on configuration changes, alongside active architecture work (e.g., Issue #162 `tool_search`) to discover and activate large MCP server catalogs on demand rather than dumping every schema into turn 1.

### 4.4 Extensibility, Cross-Harness Discovery & Isolated Worktree Subagents

* **Zero-Friction Cross-Harness Discovery (`packages/coding-agent/src/discovery/`):** On startup, `omp` automatically crawls global and project-local directories from competing coding agents—**`.claude`**, **`.cursor`**, **`.codex`**, **`.gemini`**, **`.windsurf`**, and **`.vscode`**—importing existing skills, rules, prompt templates, and MCP servers automatically. Security-conscious users can restrict foreign config ingestion via `disabledProviders` in `settings.yml`.
* **Deep MCP & Pi Extensions:** Retains Pi's TypeScript extension model (`packages/coding-agent/examples/extensions/`) while adding full MCP support—including dynamic `!command` header resolution for short-lived auth tokens, automatic 401 reconnect re-auth, path validation across `cd` transitions, and the MCP Skills extension framework.
* **Isolated Git Worktree Subagents (`task`):** Subagents execute in isolated **git worktrees** (preventing concurrent file-edit collisions), return **schema-validated structured yields** (preventing raw transcript pollution of the parent context), enforce depth-aware tool gating (`taskDepth > 0` so subagent-only tools never clutter the primary prompt), and enforce explicit **per-subagent MCP allowlists** (`mcp:` property in agent definitions or `task.agentMcp` in settings) so excluded MCP servers' tools, instructions, and resources remain completely invisible to child agents.

### 4.5 Execution, Permissions, Truncation & `Shake` Recovery

* **Execution Safety:** Combines permission checkpoints, path-protection boundaries, read-only LSP modes, and subagent MCP/worktree isolation.
* **Truncation & `Shake` Recovery:** Automatically truncates oversized tool outputs with dropped-text markers, and adds **`Shake`**—an oversized call-input recovery mechanism that collapses/reclaims space when models loop or emit bloated redundant tool payloads.
* **Compaction & State Preservation:** Auto-summarizes aging turns into structured "shift-change memos" when approaching context limits, paired with explicit session checkpoints/ledgers to preserve critical debugging state (such as stack traces or file coordinates) across compaction boundaries.

---

## 5. Comparative Contrast & Architectural Design Lessons

### 5.1 Minimalism vs. Maximalism: Tool Count Is Less Important Than Tool Ergonomics

Pi (`4` tools) and Oh My Pi (`31+` tools) look philosophically opposite, yet together they prove a deeper law of agent engineering: **poorly designed specialized tools are worse than `bash`, while brilliantly designed specialized tools outperform raw models by an order of magnitude.**

* **Where Pi wins:** Eliminating thin, redundant wrappers (like bespoke git/browser/API MCP tools) removes thousands of schema tokens and stops models from picking the wrong tool among 40 overlapping choices.
* **Where Oh My Pi wins:** Replacing fragile string-replace diffs with **`hashline`** (`3#NQ:`) gave weaker/faster models a **10× pass-rate jump** (6.7% → 68.3% on Grok Code Fast 1). No amount of `bash` minimalism recovers the token and reliability waste of failed `old_string` edits; similarly, automatic LSP diagnostics in OpenCode, Crush, and OMP prevent multi-turn compile-fail loops.
* **Design takeaway:** Keep the **core tool count low**, invest heavy harness engineering into **high-frequency high-leverage primitives** (editing wire format, LSP diagnostics, structural AST queries), and relegate long-tail integrations to skills, CLIs, or deferred/code-mode catalogs.

### 5.2 The Universal Convergence on Programmatic Tool Calling ("Code Mode")

The single strongest architectural convergence across 2025–2026 coding agents is moving away from 1-tool-call-per-LLM-turn toward **sandboxed code execution over a tool catalog**:

* **OpenCode V2:** Sandboxed JS **`execute`** tool calling namespaced built-in + MCP tools in parallel and filtering intermediate outputs locally.
* **Pi:** Opt-in **`codemode`** (`mode: "only"`) hiding tool JSON schemas completely behind programmatic `api()` references.
* **Oh My Pi:** Persistent **Python kernel + Bun worker loopback bridge** (`eval.ts`) invoking `tool.read`, `search`, and `task` inside stateful cells.

**Why it works:** It simultaneously solves three scaling bottlenecks—(1) upfront JSON Schema context tax, (2) sequential round-trip latency on batch lookups, and (3) intermediate tool-output pollution of the LLM transcript.

### 5.3 Four Distinct Strategies for the "MCP Context Tax"

Every agent studied explicitly confronts the reality Mario Zechner quantified: naively mounting MCP servers burns 7–9%+ of the context window before turn 1. Each system takes a different engineering stance:

| Agent | Strategy for MCP Bloat | Trade-Off |
| :--- | :--- | :--- |
| **Pi** | Reject MCP in core; use CLI + `README.md` / `SKILL.md` progressive disclosure | Zero upfront tax & Unix composability; loses turnkey OAuth/remote SaaS MCP ecosystem out of the box. |
| **OpenCode** | Encapsulate MCP tools behind searchable **Code Mode** namespaces | Preserves full MCP ecosystem + low context footprint; requires models reliable at writing JS `execute` scripts. |
| **Crush** | **Docker MCP Catalog** on-demand mid-session container pulls + per-tool toggles | Clean isolation & dynamic lifecycle; depends on Docker runtime and still incurs schema cost once mounted. |
| **Oh My Pi** | **`WireTools`** cache pinning + `deferLoading` + `tool_search` + **per-subagent `mcp:` allowlists** | Preserves prefix prompt caches & isolates subagent contexts; higher harness state complexity. |

Meanwhile, Crush's **MCP Channels** (pushing CI/webhook events *into* a live session) shows that MCP's enduring long-term value may lie less in wrapping local CLIs and more in **authenticated, stateful, bidirectional event streams** that plain stateless shell scripts cannot easily replicate.

### 5.4 Prompt Cache Stability as a First-Class Registry Invariant

Dynamic tool systems frequently sabotage their own latency and cost by mutating the tool array mid-session (e.g., adding a skill's tools, reconnecting an MCP server, or toggling a tool during mode transitions), invalidating provider prefix caches.

* **Oh My Pi's `WireTools` pattern** (`commitWireTools` vs. `liveWireTools`, `wireToolsHash`) establishes a critical blueprint for production tool registries: **treat the wire-level tool schema list as an immutable, versioned prefix commitment**, staging dynamic changes intentionally rather than letting transient background state mutate request payloads silently.

### 5.5 Concurrency Control for Multi-Tool LLM Turns

When an LLM emits 4–8 tool calls in one assistant message, naive `Promise.all` execution corrupts files and databases, while naive serial loops waste wall-clock latency. These four agents showcase three clean concurrency models:

1. **One-Way Sequential Batch Escalation (Pi `pi-agent-core`):** Conservative and bug-proof—if *any* tool in the batch declares `executionMode: "sequential"`, the whole batch executes serially.
2. **Explicit Type-Level Parallel Opt-In + Semaphore (Crush / `fantasy`):** Tools default to sequential (`NewAgentTool`); only explicitly stateless/read-only tools opt into `NewParallelAgentTool` under a bounded worker semaphore (with SQLite write-pool discipline).
3. **Script-Level & Worktree Parallelism (OpenCode & Oh My Pi):** Offloads parallel read fan-out into sandboxed JS (`execute`) or parallel read-only subagents (`explore`), and isolates parallel *write* workloads into separate **git worktrees** (OMP `task`).

### 5.6 Tool-Output Hygiene, Truncation & Context Decay

Across all four systems, production lessons converged on remarkably consistent defaults—and exposed subtle failure modes:

* **The 2,000-Line / 50 KB Standard:** Both OpenCode (`truncate.ts`) and Pi (`truncate.ts`) independently converged on **2,000 lines / ~50 KB** as the ceiling for individual tool results.
* **Directionality + Disk Spill Matters:** Pi's distinction between **head truncation + pagination** (`read`) and **tail truncation + `/tmp` spill-to-disk** (`bash`) is strictly superior to uniform head truncation, because build/test failures almost always appear at the *end* of stdout/stderr and spilling full logs prevents wasteful re-execution.
* **Dynamic Scaling Over Static Pruning Constants:** OpenCode's backward tool-output pruning (`PRUNE_PROTECT = 40k`, `PRUNE_MINIMUM = 20k`) is highly effective for 128k–200k windows without spending summarization tokens, yet its community issues prove that pruning thresholds should scale proportionally to the active model's context window (e.g., 1M-token models) and respect tool-type protection (`skill`, diagnostics, plans).
* **Metadata Serialization Hygiene:** OpenCode's `state.metadata.diagnostics` issue highlights that even when *prompt-facing* LSP diagnostics are capped (`MAX_DIAGNOSTICS_PER_FILE`), storing uncapped workspace payloads in session persistence layers still degrades runtime performance.

### 5.7 Permission & Extensibility Ergonomics

* **In-Process Typed Hooks vs. Out-of-Process Shell Hooks:** TypeScript agents (OpenCode V2 `Effect` plugins, Pi `pi.on("tool_call")`) achieve rich, zero-latency in-process interception with full UI primitives (`ctx.ui.confirm()`). Compiled Go agents (Crush) instead expose language-agnostic **`PreToolUse` / `PostToolUse` shell hooks** (capable of blocking or returning `updated_input`), which integrate easily with any organization's existing scripts/policy binaries regardless of language.
* **Defense-in-Depth Precedence:** Both OpenCode (ordered rules, default `ask`, `.env` guard) and Crush (`deny` strictly overrides `allow`, denied tools hidden from schema) demonstrate that **hiding denied tools from the LLM schema** saves retry tokens compared to exposing a tool only to reject it after the model calls it.

---

## References & Verified Sources

1. **OpenCode (`anomalyco/opencode`):**
   * Repository: https://github.com/anomalyco/opencode
   * Official Documentation: [Tools](https://opencode.ai/docs/tools) · [Plugins](https://opencode.ai/docs/plugins) · [Permissions](https://opencode.ai/docs/permissions) · [Agents](https://opencode.ai/docs/agents) · [MCP Servers](https://opencode.ai/docs/mcp-servers) · [Skills](https://opencode.ai/docs/skills)
   * Terminal UI Engine: [OpenTUI](https://opentui.com)
2. **Crush (`charmbracelet/crush`) & Fantasy (`charmbracelet/fantasy`):**
   * Crush Repository: https://github.com/charmbracelet/crush
   * Fantasy Multi-Provider Go Agent SDK: https://github.com/charmbracelet/fantasy
   * Charm Ecosystem & Schema: https://charm.land (`https://charm.land/crush.json`)
3. **Pi (`badlogic/pi-mono`):**
   * Monorepo: https://github.com/badlogic/pi-mono
   * Documentation & Site: https://pi.dev
   * Mario Zechner, *MCP vs CLI: Benchmarking Tools for Coding Agents* (Aug 15, 2025): https://mariozechner.at/posts/2025-08-15-mcp-vs-cli
   * Mario Zechner, *What if you don't need MCP at all?* (Nov 2, 2025): https://mariozechner.at/posts/2025-11-02-what-if-you-dont-need-mcp
   * Mario Zechner, *What I learned building an opinionated and minimal coding agent* (Nov 30, 2025): https://mariozechner.at/posts/2025-11-30-pi-coding-agent
4. **Oh My Pi (`can1357/oh-my-pi`):**
   * Repository: https://github.com/can1357/oh-my-pi
   * Can Bölük, *I Improved 15 LLMs at Coding in One Afternoon. Only the Harness Changed* (Feb 12, 2026): https://blog.can.ac/2026/02/12/the-harness-problem/
