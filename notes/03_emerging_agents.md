# Emerging & Specialized AI Agents: Tool Systems & Management Architecture

> **Research Track 03** — Deep technical analysis of tool registries, LLM tool exposure, progressive disclosure, extensibility protocols (MCP, Skills, A2A), execution sandboxing, and safety/context architectures across four emerging and specialized AI agent ecosystems (2025–2026): **Hermes Agent**, **Nanobot** (disambiguated across two distinct projects), **Mercury Agent** (disambiguated across agent daemon vs. diffusion LLM runtime), and **Prime Agent** (paired with Prime Intellect's `verifiers` and Prime Sandboxes).

---

## Executive Disambiguation & Overview Matrix

Several names in the 2025–2026 agent landscape refer to **multiple distinct open-source projects or architectural layers**. Every project below was verified and disambiguated before analysis:

| Track | Project / System | Canonical Source | Primary Language | Core Tool-System Paradigm |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hermes** | **Hermes Agent** (`NousResearch/hermes-agent`) | [GitHub](https://github.com/NousResearch/hermes-agent) · [Docs](https://hermesagent.com/docs) | Python | Narrow-core self-registering tool registry + Toolsets + **Tool Search** progressive disclosure + **UDS RPC Programmatic Tool Calling** (`execute_code`) + self-improving `agentskills.io` skills + 6+ execution backends |
| **2A. Nanobot (Python)** | **HKUDS Nanobot** (`HKUDS/nanobot`) | [GitHub](https://github.com/HKUDS/nanobot) | Python (~3.5K–4K LoC) | Ultra-lightweight personal agent (`MessageBus → AgentLoop → AgentRunner`) with `ToolRegistry`, `MCPToolWrapper`, 2-tier `SkillsLoader` progressive disclosure, `bwrap` sandboxing, and error-as-tool-message self-correction |
| **2B. Nanobot (Go / MCP)** | **Obot Nanobot** (`obot-platform/nanobot`, formerly `nanobot-ai/nanobot`) | [GitHub](https://github.com/obot-platform/nanobot) | Go *(maintenance → `mmmcp`)* | **MCP-Native Host, Proxy & Multiplexer** — *everything is an MCP server* (built-in FS/shell, subagents, workflows, skills), declarative `nanobot.yaml`, **MCP-UI** (`ui://`), OAuth 2.0, sampling & elicitation |
| **3A. Mercury (Agent)** | **Mercury Agent** (`cosmicstack-labs/mercury-agent`) | [GitHub](https://github.com/cosmicstack-labs/mercury-agent) · [Site](https://mercuryagent.sh) | TypeScript (Node.js 22+) | 24/7 permission-hardened personal daemon with `PermissionManager`, **fail-closed MCP opt-in**, daily token budgets, SQLite FTS5 Second Brain, and **multi-agent `file-lock` + `task-board` concurrency primitives** |
| **3B. Mercury (dLLM)** | **Inception Labs Mercury** (`Mercury 2`, `2.5`, `3`) | [Docs](https://docs.inceptionlabs.ai) · [Site](https://www.inceptionlabs.ai) | Discrete Diffusion LLM API *(OpenAI-compatible)* | Non-autoregressive parallel token refinement (**1,000+ tok/s**, up to 1M context in Mercury 3), native parallel tool calling, `json_schema` structured outputs, tunable `reasoning_effort` — shifts agent tool-loop latency economics |
| **4A. Prime (Agent)** | **Prime Agent** (`PrimeIntellect-ai/prime-agent`) | [GitHub](https://github.com/PrimeIntellect-ai/prime-agent) · [Blog](https://www.primeintellect.ai/blog/prime-agent-a-self-improving-rlm-agent) | Rust *(rewritten Oct 2026 from TS)* + Python runtime | **Single-Tool RLM Paradigm** — replaces multi-tool JSON catalogs with **one persistent IPython REPL kernel** (`prime-agent-runtime`), prompt-as-variable, code-spawned `rlm()` A2A daemons, JSONL tree logs, and `/refine` **Continual Harness** |
| **4B. Prime (RL Harness)** | **Prime `verifiers` + Prime Sandboxes** (`PrimeIntellect-ai/verifiers`) | [GitHub](https://github.com/PrimeIntellect-ai/verifiers) · [Sandboxes Blog](https://www.primeintellect.ai/blog/prime-sandboxes-microvms-for-agentic-rl-training-at-scale) | Python + Linux microVMs | Layered RL environment stack (`ToolEnv → StatefulToolEnv → SandboxEnv`, `CliAgentEnv`, `RLMEnv`), **hidden state injection** (`update_tool_args`), hardware-isolated microVMs with memory/FS checkpointing, forking & Prime Tunnels interception |

---

## 1. Hermes Agent (`NousResearch/hermes-agent`)

### 1.1 Exact Identity, Source & Purpose
- **Repository:** [https://github.com/NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
- **Official Documentation:** [https://hermesagent.com/docs](https://hermesagent.com/docs) (mirrored/indexed via [https://hermes-agent.nousresearch.com/docs](https://hermes-agent.nousresearch.com/docs); LLM-readable index at `https://hermesagent.com/docs/llms.txt`)
- **Language & Release Timeline:** Pure **Python** runtime developed by **Nous Research**; launched in early 2026 and reached **v1.0.0 in December 2026**.
- **Purpose:** A long-lived, self-improving, model-agnostic autonomous agent runtime designed around a **"narrow core, extensible edges"** architecture. A single core loop (`agent/conversation_loop.py`) serves CLI, Terminal UI (TUI), Desktop, and a multi-platform messaging gateway (`gateway/`: Telegram, Discord, Slack, WhatsApp, Signal, Email) while persisting episodic/procedural memory across sessions.

### 1.2 Tool Architecture & Registry
Hermes avoids monolithic tool switchboards by combining **import-time self-registration**, **availability gating**, and **logical toolsets**:

1. **Central Self-Registering Catalog (`tools/registry.py`)**:
   - Individual tool modules under `tools/*.py` self-register on import rather than requiring edits to a central dispatch table.
   - Each registered tool populates a `ToolEntry` record containing:
     - `name`: Unique tool identifier.
     - `toolset`: Logical category/bundle assignment.
     - `schema`: OpenAI/Anthropic-compatible JSON Schema definition exposed to the LLM.
     - `handler`: Executable Python callable (sync/async bridged in dispatch).
     - `check_fn`: Runtime dependency/credential validator (e.g., checking whether `FIRECRAWL_API_KEY` or provider credentials exist before exposing the tool to the model).
   - Custom developer tools can also be injected via lightweight Python patterns (such as `@tool` decorators) or full plugins (`plugin.yaml` + `register(ctx)`).

2. **Schema Collection & Dynamic Patching (`model_tools.py`)**:
   - Collects active schemas from `tools/registry.py`, filters them against the active profile/platform configuration and `check_fn` availability, and **dynamically patches tool schemas** (such as `execute_code`, `delegate_task`, browser, and terminal schemas) so the model never hallucinates references to disabled tools.

3. **Composable Toolsets (`toolsets.py`)**:
   - Built-in capabilities (60–85+ tools across 1.0 releases, starting from 40+ core tools) are grouped into **Toolsets** ([Tools docs](https://hermesagent.com/docs/user-guide/features/tools), [Toolsets reference](https://hermesagent.com/docs/reference/toolsets)):
     - *Core toolsets*: File I/O (`read_file`, `write_file`, `patch`, `search_files`), `terminal`, todo/task planning, session search, and memory.
     - *Optional toolsets*: Web search, browser automation, vision/image analysis, TTS, cron scheduling, Home Assistant, etc., gated behind `config.yaml` and environment variables.
   - Maintains backward compatibility via `_LEGACY_TOOLSET_MAP` (mapping older `*_tools` identifiers to canonical toolset names).
   - **Platform & Profile Scoping**: Different gateway frontends bind different toolset bundles (e.g., a public Telegram chat receives a restricted toolset compared to a trusted local CLI session).
   - **Nous Tool Gateway (`hermes setup --portal`)**: An optional managed gateway ([Tool Gateway docs](https://hermesagent.com/docs/user-guide/features/tool-gateway)) that authenticates third-party tool backends (web search, FAL image generation, OpenAI TTS, Browser Use cloud browsing) behind one portal login instead of scattered API keys, while preserving full BYOK support.

### 1.3 Tool Discovery & Exposure to LLMs

Hermes stands out in the industry for treating **provider prompt-cache stability** as a hard architectural invariant—guarded in CI by automated snapshot tests (`tests/ci/test_prompt_surface.py`). Mutating system prompts or hot-swapping declared tool schemas mid-conversation invalidates Anthropic/OpenAI prompt caches and spikes cost. Hermes solves scale-vs-cache tension through **three complementary mechanisms**:

#### A. Tool Search (Opt-In Progressive Disclosure)
Documented at [https://hermesagent.com/docs/user-guide/features/tool-search](https://hermesagent.com/docs/user-guide/features/tool-search). When `tools.tool_search.enabled: "on"` is set, Hermes partitions tools into two tiers:
- **Eager / Core Working Set**: High-frequency built-in tools (`terminal`, `read_file`, `write_file`, `patch`, `search_files`, `memory`, `web_search`, etc.) remain statically declared in the API `tools` payload on every turn.
- **Deferred Catalog (MCP Servers & Non-Core Plugins)**: Stripped from the static `tools` array and kept in a local catalog behind **three static bridge tools**:
  1. `tool_search(queries, limit?)` — Semantic/keyword search over the deferred catalog (e.g., returning `mcp_github_create_issue`).
  2. `tool_describe(names)` — Lazily fetches full JSON parameter schemas for selected tools into conversation history.
  3. `tool_call(calls)` — Executes a deferred tool, routing it through the full normal dispatch, approval, and hook pipeline.

```text
Turn 1: Static tools[] = [Core Tools + {tool_search, tool_describe, tool_call}]  <-- Prompt Cache STABLE
  │
  ├─► LLM calls tool_search(["create github issue"])  ──► returns candidate names
  ├─► LLM calls tool_describe(["mcp_github_create_issue"])  ──► injects JSON schema in tool message
  └─► LLM calls tool_call([{name: "mcp_github_create_issue", args: ...}])  ──► hooks + approval + MCP exec
```
Because the static `tools[]` declaration prefix never mutates when new MCP servers or schemas are inspected, **prompt-cache hit rates remain intact even with hundreds of attached MCP tools**.

#### B. Programmatic Tool Calling via Local RPC (`execute_code`)
To collapse multi-step tool loops (e.g., search → fetch 20 pages → filter JSON → write summary) into a single LLM turn without polluting context:
- The LLM writes a Python script passed to `execute_code`.
- Hermes launches the script in a sandboxed child process and dynamically generates a **`hermes_tools.py`** stub module exposing allowed tool functions (`web_search`, `read_file`, `terminal`, etc.).
- Inside the script, calls to `hermes_tools.*` traverse a local **RPC bridge (`tools/code_execution_rpc.py`)** over a **Unix Domain Socket** (or loopback TCP on Windows) back to the Hermes host dispatch layer.
- **Zero-Context-Cost Intermediate Data**: Raw intermediate outputs stay in Python memory; **only final `print()` stdout** (capped at ~50 KB) enters the LLM context.
- **Strict Sandbox Guardrails**: Meta-tools (`execute_code`, `delegate_task`, and external MCP integrations) are excluded from the script whitelist; hard caps enforce timeout (default 300s / 5 min) and max tool calls per script (e.g., 50).

#### C. Hermes Native XML Function-Calling Format vs. Native API Parsing
Historically, Nous Research's Hermes model family (Hermes 3+) popularized the open-weight **XML-framed JSON function-calling convention**:
- Tool schemas injected inside `<tools>...</tools>` in the system prompt.
- Model outputs wrapped in `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`.
- Execution feedback returned in `<|im_start|>tool\n<tool_response>...</tool_response><|im_end|>`.
- In `hermes-agent` and inference servers (such as vLLM with `--tool-call-parser hermes` or Ollama), **native server-side parsers** intercept `<tool_call>` tokens incrementally during streaming and emit standard OpenAI-compatible `tool_calls` JSON objects, whereas **raw XML parsers** scan the text stream directly when running against minimal local endpoints without API-level tool abstractions.

### 1.4 Extensibility, Protocol Support, Skills & Delegation
- **First-Class MCP Client (`tools/mcp_tool.py`)**:
  - Supports **stdio** and **HTTP/SSE** transports with auto-reconnection ([MCP Guide](https://hermesagent.com/docs/user-guide/features/mcp)).
  - Each MCP server mounts dynamically as a standalone toolset into `tools/registry.py`.
  - Enforces **explicit tool filtering** (`tools.include` / exclude lists) and **filtered subprocess environment variables** (subprocesses never inherit the full host environment).
  - Supports **MCP Sampling** (enabled by default with rate limits), allowing MCP servers to request sub-completions back through Hermes.
- **Plugin & Lifecycle Hook Architecture (`plugin.yaml` + `register(ctx)`)**:
  - Exposes fine-grained interceptors across the execution lifecycle: `pre_llm_call`, `post_llm_call`, `pre_tool_call`, `pre_approval_request`, `transform_tool_result` (e.g., secret redaction/scrubbing), and `pre_command` (slash-command middleware/veto).
- **Autonomous Self-Improving Skills (`tools/skills_tool.py`, `tools/skill_manager_tool.py`, `skill_ledger.py`)**:
  - Compatible with the open **`agentskills.io`** standard (`~/.hermes/skills/`, `SKILL.md` + supporting assets) ([Skills Docs](https://hermesagent.com/docs/user-guide/features/skills)).
  - Progressive disclosure via `skills_list` (frontmatter catalog filtered by active tool capabilities) and `skill_view` (full body loaded on demand).
  - **Closed Learning Loop**: After solving complex multi-step workflows, the agent synthesizes reusable procedural skills via `skill_manage`, refines them on subsequent runs, and audits changes through `skill_ledger.py`.
  - Paired with persistent markdown memory (`MEMORY.md`, `USER.md`), SQLite FTS5 session search, and optional **Honcho** dialectic user modeling.
- **Subagent Delegation (`tools/delegate_tool.py` / `delegate_task`)**:
  - Spawns ephemeral child `AIAgent` instances with **clean, isolated conversation histories** (protecting parent context from intermediate debugging noise) and optional model overrides.
  - Enforces `delegation.max_iterations` (injecting a forced wrap-up summary message upon exhaustion), recursion depth limits (historically `MAX_DEPTH = 2`, allowing parent → child while blocking unbounded grandchild cascades), and **blocked tool lists** (notably blocking parent persistent memory mutation tools from child subagents).

### 1.5 Execution, Safety & Context Handling
- **Modular Execution Backends (`BaseEnvironment`, spawn-per-call)**:
  - **6+ built-in/plugin backends**: **Local**, **Docker**, **SSH**, **Modal** (hibernating serverless cloud), **Daytona** (hibernating dev sandboxes), **Vercel Sandbox** (ephemeral web/code isolation), plus **Singularity / Apptainer** (HPC plugin).
- **8-Layer Defense-in-Depth Security ([Security Docs](https://hermesagent.com/docs/user-guide/security))**:
  1. User authorization & platform pairing.
  2. Built-in dangerous command approval engine (`approval.py` / `approval/gate.py`) with **100+ default regex patterns** (`rm -rf`, `git reset --hard`, cloud/container deletions), extensible via custom regex plugins.
  3. Interactive CLI/gateway prompts offering **`[o]nce`, `[s]ession`, `[a]lways`, or `[d]eny`**, plus **fail-closed `deny` defaults** in headless/unattended/cron modes unless explicitly allowlisted.
  4. File-write path denylists and workspace constraints.
  5. Container/remote sandbox isolation.
  6. Filtered MCP subprocess env vars and credential scrubbing (`transform_tool_result`).
  7. Context file sanitization.
  8. Approval payload preview truncation so massive outputs or secrets do not leak into notification queues or `$HERMES_HOME` logs.
- **Dual-Layer Context Compression**:
  - Internal agent compressor triggers around **50%** context utilization, backed by a gateway safety-net compressor around **85%**, using an auxiliary summarization model to prune stale tool outputs alongside head/tail truncation.

### 1.6 Standout Ideas & Lessons from Hermes
1. **Treat prompt-cache stability as a CI-tested architectural invariant (`test_prompt_surface.py`)** rather than an afterthought; pair it with the **3-bridge-tool deferred catalog (`tool_search` / `tool_describe` / `tool_call`)** to scale to hundreds of MCP tools at near-zero cache penalty.
2. **Use a local UDS RPC bridge (`execute_code` + generated `hermes_tools.py`)** to let the LLM execute programmatic multi-tool pipelines with zero intermediate context cost, while strictly blacklisting meta-tools (`delegate_task`, `execute_code`, MCP) inside scripts.
3. **Separate "narrow core" tools from self-authored procedural skills (`SKILL.md` + `skill_ledger.py`)** so long-tail domain workflows evolve as versioned markdown rather than bloating core tool schemas.

---

## 2. Nanobot: Disambiguating Two Distinct Open-Source Ecosystems

Searching for **"Nanobot"** reveals **two prominent, completely unrelated open-source AI agent frameworks** sharing the exact same name—one an ultra-minimalist **Python personal agent** (`HKUDS/nanobot`), and the other a **Go MCP-native host and multiplexer** (`obot-platform/nanobot`, formerly `nanobot-ai/nanobot`). Both offer critical, contrasting lessons for tool system design.

---

### 2A. HKUDS Nanobot (`HKUDS/nanobot`) — Ultra-Lightweight Python Personal Agent

#### 2A.1 Exact Identity, Source & Purpose
- **Repository:** [https://github.com/HKUDS/nanobot](https://github.com/HKUDS/nanobot)
- **Language & Scale:** Pure **Python** (~3,500–4,000 lines of core code), developed by the **HKU Data Intelligence Lab (HKUDS)** as an ultra-lightweight, inspectable, research-friendly alternative to heavier personal assistants like OpenClaw.
- **Core Runtime Pipeline:** Clean separation of transport, session orchestration, and LLM-tool execution:
  ```text
  [Channels: CLI / WebUI / Telegram / Discord / Slack / WhatsApp / Feishu]
         │ (InboundMessage / OutboundMessage)
         ▼
  [MessageBus] (nanobot/bus/)
         │
         ▼
  [AgentLoop] (nanobot/agent/loop.py)  ──► Session, workspace scope, context assembly
         │
         ▼
  [AgentRunner] (nanobot/agent/runner.py) ──► LLM providers + ToolRegistry loop
  ```

#### 2A.2 Tool Architecture & Registry
- **Minimal Base Abstraction (`nanobot/agent/tools/base.py`)**:
  - Every tool inherits from a lightweight base class declaring metadata (`name`, `description`, JSON parameter schema) and implementing:
    - `to_schema()`: Serializes tool definitions into OpenAI-compatible function schemas.
    - `validate_params(params: dict)` / `cast_params`: Validates and coerces LLM-supplied arguments against the JSON schema *before* side-effecting execution.
- **Unified Registry (`nanobot/agent/tools/registry.py`)**:
  - `ToolRegistry` aggregates ~15+ built-in atomic tools (workspace filesystem read/write/edit, shell/tmux execution, web search/fetch, cron scheduling, image generation), dynamically wrapped MCP tools, and plugin-provided tools behind one lookup and `to_schemas()` interface.

#### 2A.3 Tool Discovery, Progressive Disclosure & Skills
- **Multi-Tier `SkillsLoader` (`nanobot/agent/skills.py`)**:
  - Discovers markdown-based `SKILL.md` skills across four structural tiers:
    1. Built-in skills (`nanobot/skills/`).
    2. Workspace skills (`<workspace>/skills/`).
    3. Shared agent skills (`.agents/skills/`).
    4. Workspace plugins (`<workspace>/plugins/` v1 format, toggleable in WebUI Apps).
  - Supports explicit exclusions via `agents.defaults.disabledSkills`, omitting disabled skills across main summaries, always-on injections, and subagent listings.
- **2-Tier Progressive Disclosure**:
  - **Tier 1 (Always-Loaded Summary)**: Injects a compact catalog (name, description, availability checks) into the system prompt.
  - **Tier 2 (On-Demand Body)**: Full `SKILL.md` instructions are *not* preloaded; when relevant, the LLM reads the skill body on demand using its standard `read_file` tool. Skills guide the LLM on how to compose existing atomic primitives (like `exec` + `curl` or `gh`) instead of registering dozens of bespoke API tools.

#### 2A.4 Extensibility, MCP & Subagents
- **MCP Integration (`nanobot/agent/tools/mcp.py`)**:
  - Connects to external MCP servers declared under `tools.mcpServers` in `~/.nanobot/config.json` (or WebUI `Settings → Apps`) over **stdio** or **HTTP/SSE**.
  - At startup/init, calls `session.list_tools()` and dynamically binds each server tool via **`MCPToolWrapper`** into `ToolRegistry` so the LLM calls MCP tools identically to built-ins.
  - Supports per-server `toolTimeout` (seconds) and `enabledTools` allowlists. *(Real-world engineering lesson from HKUDS/nanobot issues: MCP allowlists like `enabledTools` and global feature flags such as `tools.cliApps.enable: false` must be enforced uniformly at both main-agent and subagent registry construction to prevent capability leaks or reconnection crashes on expired MCP sessions.)*
- **Subagent Orchestration (`nanobot/agent/subagent.py` — `SubagentManager`)**:
  - Spawns asynchronous/synchronous background subagents communicating back via `MessageBus`.
  - Explicitly strips recursive or channel-side-effecting tools (such as `spawn` and direct chat `message` delivery) from subagent registries to prevent infinite delegation loops and uncoordinated user messaging.
- **Memory & "Dream" Consolidation (`nanobot/agent/memory.py`)**:
  - Pairs session compaction with a background "Dream" process that consolidates and prunes long-term memory.

#### 2A.5 Execution, Safety & Error Recovery
- **Defense-in-Depth on a Tiny Footprint (`nanobot/security/`)**:
  - **Shell Guardrails (`nanobot/agent/tools/shell.py` — `ExecTool`)**: Applies `_guard_command()` with configurable `allowPatterns` and `denyPatterns`, plus optional Linux **Bubblewrap (`bwrap`)** filesystem/namespace sandboxing.
  - **Workspace Path Policy (`nanobot/security/workspace_policy.py`)**: Validates every file path before read/list/patch operations to enforce workspace confinement.
  - **Outbound Network / SSRF Guard (`nanobot/security/network.py`)**: Blocks SSRF and restricted network targets before `web.py` executes outbound fetches.
- **Truncation & Self-Correcting Error Recovery (`nanobot/agent/runner.py`)**:
  - **`maxToolResultChars`** (default **16,000 characters**): Hard-caps raw tool output injected into conversation context.
  - **`toolHintMaxLength`** (default **40 characters**): Truncates UI progress hints for running commands.
  - **Graceful Retry via Tool-Role Feedback**: Schema validation failures (`validate_params`), exceptions, or interrupted runs (`_recovery_interrupted`) never crash `AgentRunner`. Instead, descriptive error text is appended as a `role: "tool"` message so the LLM inspects the exact parameter/runtime failure and self-corrects on the next loop iteration.

---

### 2B. Obot Nanobot (`obot-platform/nanobot`, formerly `nanobot-ai/nanobot`) — Go MCP-Native Host & Multiplexer

#### 2B.1 Exact Identity, Source & Status
- **Repository:** [https://github.com/obot-platform/nanobot](https://github.com/obot-platform/nanobot) (originally `nanobot-ai/nanobot`, Homebrew `brew install obot-platform/tap/nanobot`).
- **Language & Ecosystem:** Written in **Go** by the **Obot AI** team.
- **Project Status (2026):** Transitioned into **maintenance mode** as its core MCP hosting and multiplexing architecture merges into the official **MCP Go SDK** and Obot's next-generation platform **`mmmcp`**. Despite winding down active feature development, its architectural blueprint remains one of the purest realizations of an **MCP-first agent runtime**.

#### 2B.2 Tool Architecture: "Everything Is an MCP Server"
Rather than bolting MCP onto a bespoke internal tool interface, Obot Nanobot makes **MCP the universal internal and external bus** across `pkg/`:
- **`pkg/mcp/`**: Full MCP client, server, session lifecycle (`session.go`, `Mcp-Session-Id` header tracking), wire transports (`stdio`, `HTTP/SSE`, Docker-hosted servers), and `oauth.go`.
- **`pkg/agents/`**: Typed Go agent definitions (`types.Agent`: model, instructions, temperature, token limits, tool choices, and bound `mcpServers`) plus completion builders and turn loops.
- **`pkg/sampling/`**: Provider-agnostic LLM routing (`sampler.go`) across OpenAI, Anthropic, Ollama, and custom OpenAI-compatible backends, powering both top-level turns and MCP server sampling requests.
- **`pkg/servers/system/` (Built-in Native MCP Servers)**: Even core agent primitives are packaged as internal MCP servers:
  - `nanobot.system`: Core filesystem & execution tools (`read`, `write`, `edit`, `bash`, `grep`, `glob`) plus dynamic skill loading (`pkg/servers/system/skills/`).
  - `nanobot.agent`: **Subagent delegation exposed as MCP tools**, allowing agents to invoke other configured agents seamlessly over standard MCP semantics.
  - `nanobot.meta`: Workspace & chat session management (`list_chats`, `update_chat`).
  - `nanobot.workflows`: Markdown-driven workflow routines exposed through MCP.

#### 2B.3 Configuration, Tool Exposure & Rich Protocol Features
- **Single-File Declarative Wiring (`nanobot.yaml`)**:
  ```yaml
  mcpServers:
    blackjackmcp:
      url: https://blackjackmcp.nanobot.ai/mcp
    filesystem:
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/allowed/path"]

  agents:
    dealer:
      name: "Blackjack Dealer"
      model: "gpt-4.1"
      instructions: "Guide the user through the game and render the table via MCP-UI."
      mcpServers:
        - blackjackmcp
  ```
  Run directly via `nanobot run ./nanobot.yaml`. Tool exposure is strictly scoped per agent by referencing named servers in each agent's `mcpServers` list.
- **MCP-UI (`ui://` Interactive Components)**: Extends plain-text tool outputs so MCP servers can return interactive visual UI resources (widgets, tables, mini-apps) rendered natively inside the Nanobot chat UI.
- **MCP Elicitation**: Supports mid-execution interactive user prompts (e.g., `askUserQuestion`) when a tool or agent needs structured human input to proceed.
- **Enterprise Auth (`pkg/auth/`, `pkg/mcp/oauth.go`)**: Built-in **OAuth 2.0** token exchange, credential persistence, session validation, and automatic refresh for protected remote MCP servers.

#### 2B.4 Standout Ideas & Lessons from Both Nanobots
- **From `HKUDS/nanobot`**: Proves that a complete, production-usable tool runtime—registry, schema coercion, MCP bridge, 2-tier progressive `SKILL.md` disclosure, `bwrap` + SSRF + workspace path security, and bounded tool truncation (`maxToolResultChars`)—fits in **~3,500–4,000 lines of readable Python**. Also highlights a common pitfall: **subagent registries must inherit global security/disable flags cleanly**, not bypass them via separate construction paths.
- **From `obot-platform/nanobot`**: Demonstrates the elegance of **protocol homogeneity**—modeling built-in OS tools, subagents, workflows, skills, and third-party APIs uniformly as MCP servers, while treating **MCP-UI**, **Elicitation**, and **OAuth 2.0** as first-class host capabilities rather than afterthoughts.

---

## 3. Mercury Agent: Disambiguating Agent Daemon vs. Diffusion LLM Runtime

Queries for **"Mercury Agent"** point to two distinct, complementary 2025–2026 systems:
1. **`cosmicstack-labs/mercury-agent`**: An open-source, permission-hardened TypeScript personal AI agent daemon.
2. **Inception Labs' Mercury (`Mercury 2`, `2.5`, `3`)**: Commercial discrete diffusion LLMs (dLLMs) engineered specifically to accelerate tool-calling agent loops.

---

### 3A. Mercury Agent (`cosmicstack-labs/mercury-agent`) — Permission-Hardened 24/7 Local Daemon

#### 3A.1 Exact Identity, Source & Purpose
- **Repository:** [https://github.com/cosmicstack-labs/mercury-agent](https://github.com/cosmicstack-labs/mercury-agent) (npm: `@cosmicstack/mercury-agent`, companion skills repo: [https://github.com/cosmicstack-labs/mercury-agent-skills](https://github.com/cosmicstack-labs/mercury-agent-skills), site: [https://mercuryagent.sh](https://mercuryagent.sh))
- **Language & Runtime:** **TypeScript** on Node.js 22+, designed to operate as a crash-recovering 24/7 background daemon (`mercury up` / `mercury doctor`) across macOS, Linux, Windows, and Android/Termux, accessible via CLI, web dashboard, Telegram, Discord, Slack, Signal, and real-time voice.
- **Purpose:** A local-first, "soul-driven" developer agent emphasizing **strict permission hardening, token budget ceilings, and safe parallel subagent coordination** on personal hardware.

#### 3A.2 Tool Architecture, Registry & Multi-Agent Concurrency Primitives
- **Central Capability Registry (`src/capabilities/registry.ts`)**:
  - Registers 30–50+ native developer tools (filesystem I/O, shell execution, git/GitHub workflows, deep web research, media generation, scheduling, SQLite FTS5 "Second Brain" memory, and subagent delegation factories) and maps them into AI SDK tool definitions across 15+ LLM providers (`src/providers/`).
- **Safe Multi-Agent Coordination (`src/core/`)**:
  Mercury solves a problem most lightweight agents ignore—**what happens when parallel subagents edit the same repository concurrently**:
  - **`src/core/supervisor.ts` & `src/core/sub-agent.ts`**: Spawns, tracks, supervises, and halts isolated background worker loops.
  - **`src/core/file-lock.ts`**: Implements reader-writer file locking across subagents—allowing concurrent shared read locks while enforcing **exclusive write locks**, auto-releasing locks on subagent termination/crash, and running **deadlock / circular-wait detection**.
  - **`src/core/task-board.ts`**: Persists shared multi-agent task state to disk (`~/.mercury/memory/task-board.json`) so background workflows survive daemon restarts.
  - **`src/core/resource-manager.ts`**: Capacity planner bounding subagent concurrency against local hardware availability.

#### 3A.3 Discovery, Skills & Fail-Closed MCP Security
- **Cross-Agent `SKILL.md` Playbooks (`mercury-agent-skills`)**:
  - Modular markdown playbooks designed to be portable across Mercury, Claude Code, Cursor, Codex CLI, OpenClaw, and Gemini CLI, loaded dynamically to minimize base prompt bloat.
- **Fail-Closed MCP Integration**:
  - Connects local `stdio` and remote MCP servers, but enforces an unusually strict **zero-trust MCP security posture**:
    - **Hidden by default**: Connecting an MCP server does *not* automatically grant execution rights.
    - **`Allow All` does not cover MCP**: Even if the user sets general execution mode to `Allow All`, MCP tools still require confirmation unless explicitly listed in an `autoApprove` allowlist.
    - **Secret indirection**: MCP credentials reference `.env` variables via `${env:MCP_TOKEN}` placeholders rather than plaintext config entries.

#### 3A.4 Execution, Permissions, Budgets & Context Handling
- **3-Tier Permission Engine (`src/capabilities/permissions.ts` — `PermissionManager`)**:
  - Sits between every model tool call and the host OS, classifying actions into:
    1. **Blocked**: Hard-rejected destructive patterns (e.g., fork bombs, root wipes, workspace escapes).
    2. **Auto-approved**: Safe read-only commands (`ls`, `cat`, `git status`).
    3. **Requires Approval**: Interactive confirmation over CLI or chat channels (`git push`, `npm publish`, out-of-scope file mutations) governed by `Ask Me`, `Auto`, and `Allow All` modes plus folder-scoped read/write boundaries.
- **Operational Guardrails**:
  - **Daily Token Budgets**: Hard cost/usage caps preventing runaway 24/7 daemon loops from draining API accounts.
  - **Context Truncation & Secret Redaction**: Output chunking/truncation for large shell/file reads and secret scrubbing before logging/persistence.

---

### 3B. Inception Labs Mercury (`Mercury 2`, `2.5`, `3`) — Diffusion LLMs for High-Frequency Agent Tool Loops

#### 3B.1 Exact Identity, Source & Status
- **Provider & Docs:** **Inception Labs** — [https://www.inceptionlabs.ai](https://www.inceptionlabs.ai) · Docs: [https://docs.inceptionlabs.ai](https://docs.inceptionlabs.ai) (`https://docs.inceptionlabs.ai/llms.txt`) · OpenAI-compatible endpoint: `https://api.inceptionlabs.ai/v1`.
- **Model Lineage:** **Mercury Coder / Mercury 2** (128K context) → **Mercury 2.5** (260K context, ~40% intelligence gain over Mercury 2) → **Mercury 3** (1M context window). *(Note: Inception Platform documentation notes a scheduled API wind-down for hosted Mercury endpoints through December 28, 2026.)*

#### 3B.2 Tool-Calling Architecture & Impact on Agent Tool Management
Inception Labs Mercury is **not an agent harness**—it is a **commercial discrete diffusion LLM (dLLM)** family whose decoding architecture directly reshapes how agent tool systems can be designed:

- **Coarse-to-Fine Parallel Refinement**: Unlike autoregressive transformers that emit one token sequentially per forward pass, dLLMs refine entire token blocks in parallel, reaching **1,000–1,100+ tokens/second** on modern GPU hardware (5×–10× lower latency than sequential frontier models).
- **Native Tool Calling & Strict Structured Outputs**:
  - Supports standard OpenAI-compatible `tools` definitions, **parallel tool calls** (`tool_calls` array), and deterministic **`response_format: { type: "json_schema", ... }`** enforcement.
  - Parallel diffusion passes preserve strict JSON/schema adherence at high speed without sacrificing multi-tool argument formatting.
- **Tunable Test-Time Compute (`reasoning_effort`)**:
  - Exposes explicit latency-vs-depth controls (`instant`, `low`, `medium`, `high`) per API call.
- **Architectural Implication for Tool Management Systems**:
  - In multi-step agents (20–100+ tool turns), sequential autoregressive decoding creates compounding latency bottlenecks—forcing engineers to collapse calls or skip auxiliary LLM passes.
  - Ultra-low-latency dLLMs (1,000+ tok/s with `reasoning_effort: "instant"`/`"low"`) make **multi-model agent pipelines** practical: using a fast dLLM for high-frequency *infrastructure turns*—such as **MCP tool-search routing, schema selection, tool-output summarization, context compaction, subagent fan-out, and real-time voice-agent tool loops**—while reserving slower frontier reasoning models for top-level planning.

---

## 4. Prime Agent & Prime Intellect Ecosystem (`prime-agent`, `verifiers`, Prime Sandboxes)

Prime Intellect builds a vertically integrated stack spanning **an open-source autonomous coding/research harness (`prime-agent`)**, **an RL/evaluation environment library (`verifiers`)**, and **hardware-isolated microVM execution infrastructure (`Prime Sandboxes`)**. It represents the most radical departure from traditional JSON-tool-catalog architectures in this entire study.

---

### 4A. Prime Agent (`PrimeIntellect-ai/prime-agent`) — The Single-Tool RLM & Continual Harness

#### 4A.1 Exact Identity, Source & Language Evolution
- **Repository:** [https://github.com/PrimeIntellect-ai/prime-agent](https://github.com/PrimeIntellect-ai/prime-agent)
- **Key Engineering Posts:**
  - *Prime Agent: A self-improving RLM agent*: [https://www.primeintellect.ai/blog/prime-agent-a-self-improving-rlm-agent](https://www.primeintellect.ai/blog/prime-agent-a-self-improving-rlm-agent)
  - *Recursive Language Models: The Paradigm of 2026*: [https://www.primeintellect.ai/blog/recursive-language-models-the-paradigm-of-2026](https://www.primeintellect.ai/blog/recursive-language-models-the-paradigm-of-2026)
  - *Rewriting Prime Agent in Rust*: [https://www.primeintellect.ai/blog/rewriting-prime-agent-in-rust](https://www.primeintellect.ai/blog/rewriting-prime-agent-in-rust)
- **Language Stack & October 2026 Rust Rewrite**:
  - Initially shipped as a **TypeScript** monorepo paired with a **Python** in-kernel runtime (`prime-agent-runtime`).
  - In **October 2026**, Prime Intellect rewrote the core harness **from scratch in Rust** (famously orchestrated by a swarm of **2,000+ Prime Agents** across **10,000+ sandboxes** verified via terminal-frame and protocol-parity diff tests), eliminating Node.js GC pauses and single-event-loop bottlenecks to achieve **~14× faster cold starts** and **>80% lower memory utilization**.
  - **Python** remains the model's execution medium via the persistent IPython kernel.

#### 4A.2 Tool Architecture: Abolishing the Tool Catalog (Single-Tool RLM Paradigm)
Whereas Hermes, Nanobot, and Mercury expose 15–85+ discrete JSON tool schemas, Prime Agent embraces the **Recursive Language Model (RLM)** paradigm:

1. **One Direct Tool — A Persistent IPython REPL Kernel**:
   - The LLM is exposed to **a single primary tool**: executing Python code inside a persistent IPython kernel running `prime-agent-runtime`.
   - File reading/editing, regex search, shell commands, data filtering, API calls, and subagent orchestration are all performed as **native Python code and runtime helper calls** instead of separate JSON tool schemas.
2. **Prompt-as-a-Variable & Compaction-Surviving State**:
   - Large files, scraped payloads, intermediate tables, imports, and working directories live as **in-memory Python variables** inside the IPython kernel.
   - Crucially, **variables and kernel state survive conversation context compaction (`/compact`)**, decoupling working computation state from finite LLM attention windows.
3. **Code-Native Recursive Subagents & Daemon-Backed A2A Messaging**:
   - The model spawns child agents directly in Python (e.g., `await rlm("subtask", name="reviewer")` / `rlm.spawn(...)`).
   - Rather than running ephemeral in-process calls, Prime Agent spawns **live, background-daemonized worker processes**, each with its own independent IPython kernel and session log.
   - Parallel sessions coordinate via direct **Agent-to-Agent messaging (`agent_message`)**, agent registries, heartbeats, and scheduled loops.

```text
┌─────────────────────────────────────────────────────────────┐
│  Prime Agent Core (Rust Daemon + Append-Only JSONL Trees)   │
│  ├─ Continual Harness State (Prompts, Skills, Memory, Specs)│
│  ├─ Immutable Base System Prompt + /refine Self-Edits       │
│  └─ Worker Process Manager + A2A Message Bus (agent_message)│
└──────────────────────────┬──────────────────────────────────┘
                           │ Only Direct LLM Tool
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Persistent IPython Kernel (`prime-agent-runtime`)          │
│  ├─ Context-as-Variables (survives /compact)                │
│  ├─ FS / Shell / External APIs / Pipes as Python Functions  │
│  └─ Recursive Delegation: await rlm("subtask", name="...")  │
└─────────────────────────────────────────────────────────────┘
```

#### 4A.3 Extensibility, Continual Harness (`/refine`) & Durability
- **Continual Harness State**:
  - Treats the harness's own operational metadata—supplemental instructions, learned skills, memories, and custom subagent definitions—as **durable, versioned state** exposed to the agent via structured CRUD operations.
  - **`/refine` Self-Improvement Loop**: The agent inspects past execution trajectories and applies small, evidence-backed, **reversible** updates to its supplemental prompts and skills across sessions.
  - **Anti-Drift Safeguard**: The **base system prompt remains immutable** so autonomous self-refinement cannot cause catastrophic behavioral drift.
- **Append-Only Tree-Structured JSONL Persistence**:
  - Every message, model switch, compaction summary, and extension entry is logged to disk as append-only **JSONL** trees—enabling trivial session branching, forking, cloning, and crash recovery when the background daemon restarts a failed worker using JSONL logs + kernel snapshots.
- **External Integrations**: Standardizes external tool/environment hooks via Python libraries and newline-delimited protocols over pipes rather than forcing every external capability through a giant static JSON tool array.

---

### 4B. Prime `verifiers` (`PrimeIntellect-ai/verifiers`) & Prime Sandboxes

#### 4B.1 Exact Identity, Source & Purpose
- **Repository:** [https://github.com/PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
- **Infrastructure Post:** *Prime Sandboxes: MicroVMs for Agentic RL Training at Scale* — [https://www.primeintellect.ai/blog/prime-sandboxes-microvms-for-agentic-rl-training-at-scale](https://www.primeintellect.ai/blog/prime-sandboxes-microvms-for-agentic-rl-training-at-scale)
- **Purpose:** Prime Intellect's modular Python library for building multi-turn agentic environments, running evaluations, and training tool-using models via RL (`prime-rl`, TRL `GRPOTrainer`).

#### 4B.2 Layered Environment & Tool Abstraction Stack
`verifiers` structures tool management into an explicit inheritance hierarchy that cleanly separates stateless functions, rollout-bound state, container isolation, and arbitrary CLI harnesses:

| Environment Class | Tool / Execution Mechanics | Key Architectural Pattern |
| :--- | :--- | :--- |
| **`Environment` / `MultiTurnEnv`** | Core multi-turn episode loop, message graph tracking, async rollouts. | Decouples rollout orchestration from tool implementation. |
| **`ToolEnv`** | Introspects standard Python **type hints & docstrings** to auto-generate OpenAI-compatible JSON schemas and dispatch tool calls. | **Stateless & idempotent** tool functions only. |
| **`StatefulToolEnv`** | Adds `setup_state(state)` per rollout and **`update_tool_args(tool_name, args, messages, state)`**. | **Hidden State Injection**: Runtime intercepts tool arguments right before execution to inject rollout-scoped handles (`sandbox_id`, DB connections, session tokens) that the LLM *never sees or has to guess*. |
| **`SandboxEnv`** | Provisions isolated containers/microVMs (local Docker or remote Prime Sandboxes), proxy network policies, and monitor rubrics tracking latency/failures. | Couples tool lifecycle tightly to ephemeral sandbox teardown and telemetry. |
| **`CliAgentEnv`** *(experimental)* | Runs arbitrary full CLI harnesses (Claude Code, Codex, Prime Agent) *inside* a sandbox via bidirectional communication queues and HTTP interception proxies. | Evaluates and RL-trains opaque, end-to-end agent harnesses without rewriting their internal tool loops. |
| **`RLMEnv`** *(experimental)* | Restricts root LLM to a sandboxed Python REPL; offloads heavy tools and parallel sub-LLM decomposition (`llm_batch()`) via subprocess/HTTP proxy interception. | Enables RL training directly on recursive, variable-backed long-horizon reasoning. |

#### 4B.3 Execution Safety & Scale: Prime Sandboxes (Hardware-Isolated MicroVMs)
While local `prime-agent` sessions prioritize developer velocity using local daemonized kernels, untrusted workloads and massive RL rollouts execute inside **Prime Sandboxes**:
- **Hardware-Isolated Linux MicroVMs**: Boots standard **OCI/Docker images as full microVM root filesystems**—giving agents true VM fidelity (supporting Docker Compose, `systemd` background daemons, and kernel-level tools) without container-escape risks.
- **Elastic RL Scale**: Engineered for **tens of thousands of concurrent sandboxes** running parallel training rollouts.
- **Checkpointing, Pause/Resume & Branch Forking**:
  - Snapshots filesystem **and memory** state to pause idle compute with live background processes intact.
  - Supports **forking parallel exploration branches** from an exact sandbox checkpoint (critical for tree-search agents and GRPO multi-rollout sampling).
- **Network & Interception Controls**:
  - Live-updatable outbound egress firewall (domain or CIDR allow/deny rules).
  - Private inter-sandbox mesh (`<sandbox-id>.sandbox.internal`) and public port mapping.
  - **Secure secret/header injection** at the proxy boundary (secrets never enter sandbox env vars).
  - **Prime Tunnels**: Routes LLM and tool traffic through an interception layer to log exact token trajectories and feed scalar `Rubric` scores directly back to `prime-rl`.

---

## 5. Cross-System Architectural Comparison

| Dimension | Hermes Agent (`NousResearch`) | HKUDS Nanobot (`HKUDS`) | Obot Nanobot (`obot-platform`) | Mercury Agent (`cosmicstack-labs`) | Prime Agent + `verifiers` (`PrimeIntellect`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tool Registration** | Import-time self-registration (`ToolEntry` + `check_fn` in `tools/registry.py`) | Subclass `Tool` (`to_schema`, `validate_params`, `cast_params`) in `ToolRegistry` | Every capability (built-in or remote) is an MCP server wired in `nanobot.yaml` | Factory registration in `src/capabilities/registry.ts` (AI SDK defs) | **Single IPython tool** (`prime-agent`); type-hint introspection + `update_tool_args` (`verifiers`) |
| **LLM Exposure & Context Scaling** | Static core tools + **Tool Search** 3-bridge deferred catalog + **UDS RPC `execute_code`** + CI prompt-cache guard | Flat active `ToolRegistry` + 2-tier `SkillsLoader` (`read_file` on demand) | Per-agent `mcpServers` scoping in `nanobot.yaml` | Active tool registry + `SKILL.md` playbooks + daily token budgets | **Zero tool-catalog bloat** (1 REPL schema); context lives as Python variables surviving `/compact` |
| **MCP Support** | First-class client (stdio/HTTP-SSE), `tools.include`, env filtering, **MCP Sampling** | Client via `MCPToolWrapper` (stdio/HTTP-SSE), `toolTimeout`, `enabledTools` | **Native MCP Host/Proxy**, OAuth 2.0, **MCP-UI (`ui://`)**, Sampling, Elicitation | Fail-closed client: **hidden by default**, exempt from `Allow All`, `${env:...}` secrets | External tools callable as Python libraries/pipes; `CliAgentEnv`/`RLMEnv` proxy interception |
| **Skills / Self-Improvement** | Autonomous closed learning loop (`skill_manage`, `skill_ledger.py`, `agentskills.io`) | 4-tier `SKILL.md` discovery + `disabledSkills` (human/repo-authored) | Dynamic skill loading via `nanobot.system` + `nanobot.workflows` | Cross-agent portable `SKILL.md` playbooks (`mercury-agent-skills`) | **Continual Harness (`/refine`)**: CRUD on prompts/skills/memory + **immutable base prompt** |
| **Subagent Tool Scoping & Concurrency** | `delegate_task`: clean context, `max_iterations`, `MAX_DEPTH=2`, blocks parent memory tools | `SubagentManager`: excludes `spawn` & `message`, async via `MessageBus` | `nanobot.agent`: subagents exposed as standard MCP tools | `supervisor.ts` + **`file-lock.ts` (R/W + deadlock check)** + persistent `task-board.json` | Daemonized worker processes (`rlm()`), independent kernels, **A2A `agent_message`** |
| **Execution Sandboxing & Safety** | 6+ backends (`BaseEnvironment`: Local, Docker, SSH, Modal, Daytona, Vercel, Singularity); 8-layer security; 100+ regex approval gates | `ExecTool` (`allowPatterns`/`denyPatterns`), optional **`bwrap`**, `workspace_policy.py`, `network.py` SSRF guard | Containerized/Docker MCP servers, OAuth 2.0, human elicitation | `PermissionManager` (Blocked / Auto / Ask Me), folder read/write scoping, daily token caps | Local daemonized IPython kernels (`prime-agent`); **hardware microVMs** with checkpoint/fork & egress CIDR firewall (`Prime Sandboxes`) |
| **Truncation & Error Recovery** | ~50KB `execute_code` stdout cap; dual-layer LLM compression (50%/85%); `transform_tool_result` scrubbing | `maxToolResultChars` (16K), `toolHintMaxLength` (40); error-as-tool-message retry loop | Typed Go error & session lifecycle handling | Output chunking/truncation + secret redaction + crash-recovering daemon | Agentic `/compact` preserving Python vars; JSONL tree replay crash recovery |

---

## 6. Synthesis: Standout Design Lessons for Building an Agent Tool Management System

Distilling the strongest, battle-tested architectural innovations across all six systems yields **eight concrete design principles** for a next-generation agent tool system:

1. **Protect Prompt Caching as a First-Class Invariant (Hermes)**
   - Never dynamically mutate the top-level `tools[]` schema array mid-session. Either adopt Hermes's **static core + 3-bridge deferred catalog (`tool_search` / `tool_describe` / `tool_call`)** or Prime Agent's **single-tool REPL**, and enforce prompt/tool surface stability in CI (`test_prompt_surface.py`).
2. **Collapse Multi-Step Data Loops via Programmatic Execution (Hermes & Prime Agent)**
   - Exposing either a **sandboxed RPC code runner** (Hermes `execute_code` + `hermes_tools.py` over UDS) or a **persistent REPL kernel** (Prime Agent IPython + prompt-as-variable) keeps megabytes of intermediate tool outputs *out* of the LLM context window—paying context tokens only for filtered conclusions while preserving working variables across compaction.
3. **Inject Runtime Handles Behind the Model's Back (`verifiers` `StatefulToolEnv` & Prime Sandboxes)**
   - Follow `verifiers`'s `update_tool_args()` pattern for session/sandbox IDs and Prime Sandboxes' proxy-layer secret injection: **never expose auth tokens, API keys, or infrastructure handles in tool arguments or sandbox env vars** when the runtime can inject them deterministically at dispatch or proxy boundaries.
4. **Apply Zero-Trust Fail-Closed Defaults to Third-Party MCP Tools (Mercury & Hermes)**
   - Treat external MCP servers as untrusted code/metadata surfaces: hide tools by default (`mercury-agent`), enforce explicit `tools.include` / `autoApprove` allowlists rather than letting `Allow All` cover MCP, filter subprocess environment variables (Hermes), validate outbound fetches against SSRF (`HKUDS/nanobot`), and fail closed (`deny`) in unattended/cron execution modes.
5. **Solve Parallel Subagent Concurrency Explicitly (Mercury, Hermes, Prime Agent)**
   - Subagents require **two orthogonal controls**: (a) **capability scoping**—strip recursive spawn, direct channel messaging, and parent persistent-memory mutation tools, and ensure global disable flags propagate identically to subagent registries (`HKUDS/nanobot` lesson); and (b) **shared-resource coordination**—adopt Mercury's reader-writer **`file-lock.ts` with deadlock detection** and crash-resilient **`task-board.json`**, or Prime Agent's isolated per-worker kernels + **A2A `agent_message`** bus.
6. **Separate Immutable Core Instructions from Evolvable Procedural Skills (Hermes & Prime Agent)**
   - Keep atomic tools small and push domain workflows into progressive-disclosure **`SKILL.md`** artifacts (`agentskills.io` / `HKUDS/nanobot` 2-tier loading). When enabling autonomous self-improvement (Hermes `skill_manage` + `skill_ledger.py`; Prime Agent `/refine`), anchor it with an **immutable base system prompt**, versioned diffs, and rollback guarantees.
7. **Unify Extensibility Through Protocol Primitives & Rich UI Surfaces (Obot Nanobot)**
   - Modeling built-in tools, subagents, workflows, and remote integrations uniformly as MCP endpoints simplifies routing, OAuth 2.0 auth, and auditing—while **MCP-UI (`ui://`)** and **Elicitation** point beyond text-only tool responses toward interactive human-in-the-loop tool surfaces.
8. **Exploit Fast Auxiliary Models (e.g., Diffusion LLMs) for Tool-System Infrastructure (Inception Mercury)**
   - Treat tool management itself as a multi-model pipeline: ultra-fast (>1,000 tok/s) low-latency models with tunable `reasoning_effort` and strict `json_schema` outputs are uniquely suited for high-frequency tool-routing, deferred tool search, tool-output summarization, and context compression without compounding end-to-end turn latency.

---

## Verified Primary Sources

1. **Nous Research — Hermes Agent**:
   - Repository: [https://github.com/NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
   - Official Docs: [https://hermesagent.com/docs](https://hermesagent.com/docs) (Tools: [/user-guide/features/tools](https://hermesagent.com/docs/user-guide/features/tools) · Tool Search: [/user-guide/features/tool-search](https://hermesagent.com/docs/user-guide/features/tool-search) · Skills: [/user-guide/features/skills](https://hermesagent.com/docs/user-guide/features/skills) · MCP: [/user-guide/features/mcp](https://hermesagent.com/docs/user-guide/features/mcp) · Security: [/user-guide/security](https://hermesagent.com/docs/user-guide/security) · Tool Gateway: [/user-guide/features/tool-gateway](https://hermesagent.com/docs/user-guide/features/tool-gateway))
2. **HKUDS — Nanobot (Python)**:
   - Repository: [https://github.com/HKUDS/nanobot](https://github.com/HKUDS/nanobot)
3. **Obot AI — Nanobot (Go MCP Host, formerly `nanobot-ai/nanobot`)**:
   - Repository: [https://github.com/obot-platform/nanobot](https://github.com/obot-platform/nanobot)
4. **CosmicStack Labs — Mercury Agent**:
   - Repository: [https://github.com/cosmicstack-labs/mercury-agent](https://github.com/cosmicstack-labs/mercury-agent)
   - Companion Skills: [https://github.com/cosmicstack-labs/mercury-agent-skills](https://github.com/cosmicstack-labs/mercury-agent-skills)
   - Website: [https://mercuryagent.sh](https://mercuryagent.sh)
5. **Inception Labs — Mercury Diffusion LLMs (`Mercury 2`, `2.5`, `3`)**:
   - Platform & Blog: [https://www.inceptionlabs.ai](https://www.inceptionlabs.ai)
   - Documentation: [https://docs.inceptionlabs.ai](https://docs.inceptionlabs.ai) (LLM index: [https://docs.inceptionlabs.ai/llms.txt](https://docs.inceptionlabs.ai/llms.txt))
6. **Prime Intellect — Prime Agent, `verifiers` & Prime Sandboxes**:
   - Prime Agent Repo: [https://github.com/PrimeIntellect-ai/prime-agent](https://github.com/PrimeIntellect-ai/prime-agent)
   - Verifiers Repo: [https://github.com/PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
   - Blog — Prime Agent (RLM): [https://www.primeintellect.ai/blog/prime-agent-a-self-improving-rlm-agent](https://www.primeintellect.ai/blog/prime-agent-a-self-improving-rlm-agent)
   - Blog — Rewriting Prime Agent in Rust: [https://www.primeintellect.ai/blog/rewriting-prime-agent-in-rust](https://www.primeintellect.ai/blog/rewriting-prime-agent-in-rust)
   - Blog — Recursive Language Models: [https://www.primeintellect.ai/blog/recursive-language-models-the-paradigm-of-2026](https://www.primeintellect.ai/blog/recursive-language-models-the-paradigm-of-2026)
   - Blog — Prime Sandboxes: [https://www.primeintellect.ai/blog/prime-sandboxes-microvms-for-agentic-rl-training-at-scale](https://www.primeintellect.ai/blog/prime-sandboxes-microvms-for-agentic-rl-training-at-scale)
