# Engineering Blogs, Technical Articles & Battle-Tested Production Patterns (2024–2026)

> **Scope:** A synthesis of the highest-signal engineering articles, post-mortems, and production tool-system architectures published by AI labs, platform engineering teams, and independent practitioners between December 2024 and late 2026. Every title, author, publication date, URL, and metric below has been verified against published sources.

---

## 1. Executive Synthesis: The 2024–2026 Arc of Agent Tool Systems

Across two years of large-scale production deployments—spanning autonomous coding agents (Stripe Minions, OpenAI Codex, Cursor, Claude Code), general-purpose computer agents (Manus), developer platforms (Cloudflare, Vercel, Block/Goose), and orchestration frameworks (LangChain)—the industry converged on a stark realization: **tool management is primarily a context-engineering and systems-architecture problem, not a prompt-tweaking problem.**

The production consensus evolved through four distinct phases:

1. **Late 2024 – Mid 2025: Agent-Computer Interface (ACI) & Workflow Tools.** Teams stopped mapping 1-to-1 REST CRUD endpoints directly to LLM functions and began designing error-proofed (*poka-yoke*), workflow-level tools with human-readable outputs (Anthropic *Building Effective Agents*; Block *Ogres/Layers* & *Playbook*).
2. **Mid 2025: KV-Cache Economics & Context Engineering.** Production telemetry from long-horizon agents (Manus's ~50-step loops and ~100:1 input-to-output token ratio) showed that mutating tool schemas mid-session destroys prompt caching and incurs up to a 10× cost penalty. Context engineering (Write / Select / Compress / Isolate; logit masking; filesystem scratchpads) became first-class infrastructure (Manus, LangChain).
3. **Late 2025: Progressive Disclosure via Skills, Filesystems & Code Execution.** Faced with 13K–150K+ tokens of MCP schema and intermediate-result bloat, teams shifted from *pushing* static tool definitions and raw outputs into context to letting agents *pull* definitions on demand via Markdown Skills (`SKILL.md`), filesystem search (`grep`/`cat`), or sandboxed code execution (Anthropic *Agent Skills*, *Code Execution with MCP*, *Advanced Tool Use*; Cloudflare *Code Mode*; Mario Zechner; Armin Ronacher; Simon Willison; Vercel *d0*).
4. **2026: Production Convergence on Minimal Static Prefixes + Bounded Harnesses.** Leading systems converged on keeping the static tool prefix tiny and cache-stable while scaling to hundreds or thousands of backend capabilities via two-tool Code Mode (`search()`/`execute()`), append-only deferred tool loading (`defer_loading`), filesystem-backed dynamic context discovery, or task-scoped static subsets inside hybrid deterministic/agentic harnesses (Cursor, OpenAI Codex, Stripe Minions, Cloudflare 1,000-token MCP, Phil Schmid).

---

## 2. Verified Production Benchmarks & Metrics Summary

All figures below are directly reported by the cited engineering teams:

| Organization / Author | System / Pattern | Baseline | Optimized Pattern | Verified Quantitative Result |
| :--- | :--- | :--- | :--- | :--- |
| **Anthropic** (Sep 2025) | Agent-assisted tool evals & iteration (MCP) | Initial internal MCP tools | Iteratively refined schemas, descriptions & `response_format` | **Slack: 67.4% → 80.1%**; **Asana: 79.6% → 85.7%** held-out task success; `concise` mode uses **~1/3 tokens** of `detailed` |
| **Anthropic** (Nov 2025) | Code Execution with MCP | Direct multi-turn MCP tool calls + upfront schemas | Filesystem tool discovery + sandboxed code orchestration | **~150,000 → ~2,000 tokens** (**98.7% reduction**) on representative multi-step workflow |
| **Anthropic** (Nov 2025) | Tool Search Tool (`defer_loading: true`) | Upfront loading of 50+ MCP tools (~72K tokens) | On-demand tool search + inline `tool_reference` expansion | **72K → 8.7K tokens (~85% reduction)**; accuracy **49% → 74%** (Opus 4) and **79.5% → 88.1%** (Opus 4.5) |
| **Anthropic** (Nov 2025) | Programmatic Tool Calling (PTC) | Sequential natural-language tool round-trips | Sandboxed code orchestrating loops & filtering | **43,588 → 27,297 avg tokens** (**37% reduction**) on complex workflows |
| **Anthropic** (Nov 2025) | Tool Use Examples (`input_examples`) | Pure JSON Schema definitions | JSON Schema + concrete few-shot input examples | Complex parameter accuracy **72% → 90%** |
| **Manus** (Jul 2025) | KV-Cache prefix stability & logit masking | Uncached input tokens in ~50-step loops (~100:1 in:out) | Append-only prefix + static tool schemas + logit masking | **10× input cost delta** (**$3.00/M → $0.30/M** on Claude Sonnet) + major TTFT reduction |
| **Cloudflare** (Feb 2026) | Code Mode MCP Server (`search` + `execute`) | Naive 1-to-1 MCP mapping of 2,500+ API endpoints | Two fixed tools querying OpenAPI spec & executing in V8 isolates | **1.17M tokens → ~1,000 tokens** (**99.9% reduction**) |
| **Cursor** (Jan 2026) | Dynamic Context Discovery (MCP-as-files) | Static upfront MCP tool schemas in prompt | MCP definitions synced to files; lightweight stubs loaded upfront | **46.9% reduction** in total agent tokens across runs invoking an MCP tool |
| **Vercel** (Dec 2025) | `d0` Text-to-SQL radical tool removal | 17 specialized tools + heavy scaffolding | 2 primitive tools (sandboxed bash/filesystem + SQL) over semantic layer | Accuracy **~80% → 100%**; latency **274.8s → 77.4s (~3.5× faster)**; **37% fewer tokens**; **42% fewer steps** |
| **OpenAI / Glean** (Feb 2026) | Agent Skills + negative routing examples | Baseline without specialized skill / overlapping skills | Salesforce `SKILL.md` + explicit *"Don't call when..."* boundaries | Eval accuracy **73% → 85%**; TTFT **−18.1%** (after fixing an initial **20% trigger drop** from overlapping skill descriptions) |
| **Stripe** (Feb 2026) | Minions + Toolshed curation | 400+ (growing to ~500) internal Toolshed MCP tools | Curated task-scoped subset (**~15 tools**) + Blueprints + 2-round CI cap | **1,000+ → 1,300+ merged PRs/week** with zero human-written code |
| **Mario Zechner** (Nov 2025) | Browser automation CLI vs. MCP | Pre-packaged browser/DevTools MCP server metadata | Minimal Puppeteer/CDP CLI scripts invoked via Bash | **13,000–18,000 tokens → ~225 tokens** upfront metadata footprint |

---

## 3. Frontier AI Lab Engineering Deep Dives

### 3.1 Anthropic Engineering Blog

Anthropic produced the single most comprehensive arc of production tool-system engineering essays across 2024–2025, moving systematically from single-tool ergonomics to enterprise-scale tool discovery and programmatic orchestration.

#### 1. *Building effective agents*
* **Authors:** Erik Schluntz & Barry Zhang (Anthropic) | **Published:** December 19, 2024
* **URL:** https://www.anthropic.com/engineering/building-effective-agents
* **Core Engineering Insights:**
  * **Workflows vs. Agents:** Distinguishes *workflows* (LLMs and tools orchestrated through predefined code paths) from *agents* (LLMs dynamically directing their own tool usage and control flow). Recommends starting with composable primitives and reducing framework abstraction layers when moving to production.
  * **Agent-Computer Interface (ACI):** Coined the foundational framing that tool definitions, schemas, documentation, and error messages deserve the same design rigor as Human-Computer Interfaces (HCI).
  * **Appendix 2 — *Poka-Yoke* (Mistake-Proofing Tools):** In Anthropic's SWE-bench agent, the team noted: *"While building our agent for SWE-bench, we actually spent more time optimizing our tools than the overall prompt."* When the model repeatedly made relative-filepath mistakes after leaving the repository root, switching the tool contract to **require absolute filepaths** eliminated the error class completely. Similarly, keeping editing formats close to natural code distributions (avoiding brittle line-number-counting diff formats or heavy JSON string escaping) dramatically lowered tool-call failure rates.
* **Trade-offs / Failure Modes:** Hand-crafting bespoke ACI affordances pays huge dividends on core high-frequency tools (file edits, shell, search) but does not scale linearly if repeated across hundreds of enterprise SaaS endpoints without automation or progressive disclosure.

#### 2. *Writing effective tools for agents — with agents*
* **Author:** Ken Aizawa (Anthropic) | **Published:** September 11, 2025
* **URL:** https://www.anthropic.com/engineering/writing-tools-for-agents
* **Core Engineering Insights:**
  * **Tools as a Non-Deterministic Contract:** Traditional APIs assume deterministic callers that strictly follow docs; agent tools mediate between deterministic backends and stochastic reasoning loops.
  * **Evaluation-Driven Tool Iteration ("With Agents"):** Build realistic multi-step eval harnesses (running multiple trials to measure variance), inspect agent transcripts, and use coding agents (like Claude Code) to diagnose systematic parameter misuse and rewrite tool specs/implementations. On held-out internal MCP test suites, this loop raised task success from **67.4% → 80.1%** (Slack) and **79.6% → 85.7%** (Asana).
  * **Five Production Principles:**
    1. *Choose high-leverage consolidated workflows over thin CRUD wrappers:* Combine `list_users` + `list_events` + `create_event` into `schedule_event`; prefer targeted `search_logs` over raw `read_logs`.
    2. *Namespace clearly:* Prefix by service/resource domain (`github_create_issue`, `github_search_prs`) to establish sharp tool boundaries.
    3. *Return high-signal semantic context:* Favor human-readable names and statuses over opaque UUIDs, MIME strings, or raw database keys unless required for downstream calls.
    4. *Engineer outputs for token efficiency:* Expose a `response_format` enum (`concise` vs. `detailed`)—in Slack integrations, `concise` strips metadata IDs (`thread_ts`, `channel_id`, `user_id`) and consumes **~1/3 the tokens** of `detailed`. Enforce pagination, filtering, and sensible truncation caps (e.g., Claude Code's **25,000-token** default cap) paired with actionable next-step guidance (`page=2`, narrower date filters).
    5. *Prompt-engineer schemas like onboarding a new hire:* Explicitly document query syntax, domain jargon, edge cases, and inter-tool relationships—ambiguities cause silent failures (e.g., models appending hardcoded years to search queries).
* **Trade-offs / Failure Modes:** Over-consolidating workflows into monolithic mega-tools can rob the agent of flexibility on unanticipated edge cases; well-designed tools balance high-level workflow defaults with composable escape hatches.

#### 3. *Equipping agents for the real world with Agent Skills*
* **Authors:** Barry Zhang, Keith Lazuka, & Mahesh Murag (Anthropic) | **Published:** October 16, 2025
* **URL:** https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills
* **Core Engineering Insights:**
  * **Modular Procedural Knowledge on Disk:** Introduces **Agent Skills** (later open-sourced at `agentskills.io`)—folders centered on a `SKILL.md` file (YAML frontmatter + Markdown instructions) alongside optional executable scripts and reference templates.
  * **Three-Stage Progressive Disclosure:**
    1. *Discovery:* Startup context loads only lightweight YAML metadata (`name` and `description`).
    2. *Activation:* When a user task matches a skill, the agent reads the full `SKILL.md` into context.
    3. *Execution:* Bundled scripts and auxiliary reference files are invoked/read only when specifically required.
  * **Deterministic Code Inside Skills:** Rather than asking an LLM to re-implement fragile document transforms or parsing logic from scratch, skills package deterministic scripts that the agent executes via bash/filesystem tools.
* **Trade-offs / Failure Modes:** Requires a sandboxed filesystem and execution runtime; skills are unsuitable for zero-shell chat environments, and overlapping skill descriptions can cause routing collisions (as OpenAI/Glean later quantified).

#### 4. *Code execution with MCP: Building more efficient agents*
* **Authors:** Adam Jones & Conor Kelly (Anthropic) | **Published:** November 4, 2025
* **URL:** https://www.anthropic.com/engineering/code-execution-with-mcp
* **Core Engineering Insights:**
  * **Two Structural Bottlenecks of Naive MCP:** (1) *Tool definition overload* (dumping hundreds of MCP schemas into context upfront) and (2) *intermediate result bloat* (piping large payloads—e.g., reading a Google Drive meeting transcript and pushing it into Salesforce—through the LLM's context window on every hop).
  * **MCP Servers as Code Modules:** Expose MCP tools as typed code APIs/files inside a sandboxed execution runtime. The agent inspects directory trees on demand, imports only needed stubs, writes script logic for loops/conditionals/filtering, and keeps bulky intermediate payloads in local variables (also enabling privacy/PII tokenization before data ever touches the LLM).
  * **Verified Metric:** Reduced a representative multi-step workflow from **~150,000 tokens down to ~2,000 tokens** (**98.7% reduction**).
* **Trade-offs / Failure Modes:** Introduces real infrastructure complexity—secure sandboxing, resource/CPU limits, network egress control, and execution monitoring—which is overkill when an agent only uses 3–5 lightweight tools.

#### 5. *Introducing advanced tool use on the Claude Developer Platform*
* **Organization:** Anthropic | **Published:** November 24, 2025
* **URL:** https://www.anthropic.com/engineering/advanced-tool-use
* **Core Engineering Insights & Verified Metrics:**
  * **Tool Search Tool (`defer_loading: true`):** Core tools stay always-loaded (`defer_loading: false`), while large catalogs are declared with `defer_loading: true` and excluded from initial context. Claude queries the catalog dynamically and receives inline `tool_reference` blocks expanded into context on demand.
    * *Metrics:* Cuts tool-definition tokens by **~85%** (**72K → 8.7K tokens** on multi-MCP setups) while lifting tool-selection accuracy from **49% → 74%** (Claude Opus 4) and **79.5% → 88.1%** (Claude Opus 4.5).
    * *Cache Mechanics:* Because deferred tools are omitted from the static prefix and appended inline via `tool_reference` inside tool results, **the cached system/core-tool prefix remains intact**. (Note: `defer_loading: true` and `cache_control` are mutually exclusive on the same tool block—cache breakpoints go on system prompts, non-deferred core tools, or message boundaries; strict-mode grammars compile upfront across the full tool registry.)
  * **Programmatic Tool Calling (PTC):** Lets Claude invoke registered tools directly from Python inside an Anthropic-managed sandbox container so loops, batching, and filtering bypass model round-trips.
    * *Metrics:* **37% average token reduction** (**43,588 → 27,297 tokens**) on complex workflows, with accuracy gains on multi-step benchmarks (e.g., BrowseComp, GIA).
  * **Tool Use Examples (`input_examples`):** Adds concrete few-shot input objects directly to tool definitions to teach formatting conventions, optional-parameter coupling, and nested idioms that JSON Schema cannot specify.
    * *Metrics:* Lifted complex parameter-handling accuracy from **72% → 90%**.
* **Trade-offs / Failure Modes:** Adds one search round-trip latency when discovering deferred tools; PTC requires stateless or cleanly pause/resume-compatible tool execution and cannot easily handle mid-script human-in-the-loop approvals without explicit pause boundaries.

---

### 3.2 Manus Engineering Blog

#### *Context Engineering for AI Agents: Lessons from Building Manus*
* **Author:** Yichao "Peak" Ji (Co-Founder & Chief Scientist, Manus) | **Published:** July 18, 2025
* **URL:** https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
* **Production Workload Profile:** General-purpose autonomous agent averaging **~50 tool calls per task** with an extreme **~100:1 input-to-output token ratio**. Because input tokens dominate cost and Time-To-First-Token (TTFT), Manus identifies **KV-cache hit rate as the single most important metric for production AI agents**—citing the **10× cost delta** between uncached (**$3.00/M**) and cached (**$0.30/M**) input tokens on Claude Sonnet.
* **Six Battle-Tested Production Principles:**
  1. **Design Around the KV-Cache:** Never put volatile timestamps (e.g., per-second clocks) at the start of the system prompt; keep context strictly **append-only** (never mutate past observations or messages); enforce **deterministic JSON key serialization**; insert explicit cache breakpoints cleanly separating static prefixes from dynamic turns.
  2. **Mask, Don't Remove (Logit Masking State Machine):** Dynamically adding or removing tool definitions mid-session breaks two things simultaneously: (a) it **invalidates the KV-cache** (since tool definitions sit at the front of the prompt), and (b) it **confuses the LLM** when historical turns reference tools that disappeared from the schema. Manus keeps the entire tool list static, enforces **consistent action-group prefixes** (`browser_`, `shell_`, etc.), and uses a state machine to apply **logit masking** + response prefilling during decoding across three modes—`auto`, `required`, and `specified`—preventing invalid tool prefixes without touching the prompt prefix.
  3. **Use the File System as Unlimited Context:** Treat the sandbox filesystem as externalized, persistent, agent-addressable memory. Apply **restorable compression**: strip bulky content (e.g., full web page text or long document contents) from older observations while retaining the URL or file path so the agent can re-fetch if needed.
  4. **Manipulate Attention Through Recitation (`todo.md`):** Over ~50 tool calls, models suffer severe goal drift ("lost in the middle"). By instructing the agent to continually create and rewrite a `todo.md` checklist, the global plan is repeatedly pushed into the very end of the context window where transformer attention is sharpest.
  5. **Keep the Wrong Stuff In:** Resist the developer instinct to sanitize failed tool calls, hide stack traces, or silently retry. Keeping failed actions and exact error messages in context lets the model implicitly update its posterior and avoid repeating the exact failure.
  6. **Don't Get Few-Shotted:** In repetitive batch tasks (e.g., reviewing 20 resumes sequentially), uniform action-observation templates cause the model to fall into hypnotic mimicry, drift, or hallucination. Inject **controlled variation** (minor phrasing/template diversity across observations) to break behavioral lock-in.
* **Trade-offs / Failure Modes:** Logit masking requires provider/inference support for constrained decoding or response prefilling (unavailable or restricted on some closed reasoning APIs), and keeping *all* tool definitions static stops scaling once a catalog grows past ~30–50 tools (requiring reconciliation with Code Mode or append-only `defer_loading`; see Section 6.1).

---

### 3.3 OpenAI Engineering Blog

#### 1. *Unrolling the Codex agent loop*
* **Author:** Michael Bolin (OpenAI) | **Published:** January 24, 2026
* **URL:** https://openai.com/index/unrolling-the-codex-agent-loop/
* **Core Engineering Insights:**
  * **Stateless Responses API Harness:** Codex CLI orchestrates its agent loop via stateless Responses API calls, constructing an explicit prompt stack (system instructions, repository instructions like `AGENTS.md`, environment metadata, tool schemas, and accumulated turn history).
  * **Quadratic vs. Linear Economics of Prompt Caching:** Because every loop iteration re-sends the full accumulated conversation and tool history, **un-cached multi-turn agent loops incur quadratic ($O(N^2)$) token processing cost**. Maintaining strict prefix immutability collapses effective prefill cost back to linear ($O(N)$).
  * **The MCP Cache-Invalidation Trap:** OpenAI explicitly flags **MCP's `notifications/tools/list_changed`** (or non-deterministic tool ordering) as a subtle production hazard: modifying the tool array mid-session invalidates the prompt prefix and causes expensive cache misses. Similarly, when runtime configuration changes mid-session (such as `cwd` or sandbox permissions), Codex avoids mutating earlier prefix entries and instead **appends configuration deltas as new trailing input items**.
  * **Compaction & OS Sandboxing:** Uses `/responses/compact` to compress long coding trajectories while preserving critical state, paired with OS-level sandboxing (filesystem path restrictions and controlled network proxying) around `exec_command`.
* **Trade-offs / Failure Modes:** Compaction is inherently lossy; if critical file paths or error traces are compressed away without persisting to disk, the agent may re-read files or repeat dead ends.

#### 2. *Shell + Skills + Compaction: Tips for long-running agents that do real work*
* **Author:** Charlie Guo / OpenAI Developers Team | **Published:** February 11, 2026
* **URL:** https://developers.openai.com/blog/skills-shell-tips
* **Core Engineering Insights & Verified Metrics:**
  * **Three Convergent Primitives:** Combines (1) **upgraded Shell containers** (hosted or local execution environments with network allowlists), (2) open-standard **Agent Skills** (`SKILL.md` + `/scripts`, consuming only a tiny startup budget for directory summaries), and (3) **server-side compaction** triggered automatically at token thresholds to prevent long-horizon degradation.
  * **Glean Production Case Study:** Adding a Salesforce workflow skill lifted eval accuracy from **73% → 85%** while cutting time-to-first-token by **18.1%**.
  * **The "Skill Misfire" Pitfall & Negative Routing Examples:** Glean discovered a critical failure mode when scaling skills: adding similar-looking skills initially caused a **20% drop in targeted eval triggers** due to router ambiguity. The fix was authoring explicit **negative examples and exclusion rules** inside skill descriptions (*"Don't call this skill when..."*) alongside crisp edge-case coverage.
* **Trade-offs / Failure Modes:** Skill routing quality degrades rapidly once dozens of overlapping skills exist unless teams treat skill descriptions like classifier boundaries and run regression evals whenever a new skill is added.

---

## 4. Production Platform Case Studies

### 4.1 Cloudflare: Code Mode (2025 & 2026)

#### 1. *Code Mode: the better way to use MCP*
* **Authors:** Kenton Varda & Sunil Pai (Cloudflare) | **Published:** September 26, 2025
* **URL:** https://blog.cloudflare.com/code-mode-the-better-way-to-use-mcp/
* **Core Engineering Insights:**
  * **Training-Distribution Mismatch:** Frontier LLMs have seen orders of magnitude more real-world TypeScript/JavaScript code during pre-training than synthetic JSON tool-calling transcripts. Converting MCP server schemas into a **strongly-typed TypeScript API with JSDoc comments** and letting the model write code to call those functions unlocks far higher multi-step reliability, branching, and composition.
  * **Security via V8 Isolates + Capability Bindings:** Generated code executes inside lightweight **Cloudflare Workers V8 isolates** (millisecond startup, low memory overhead) with **no raw internet access**. Isolates can only talk to external systems through explicitly bound MCP RPC stubs—API keys and OAuth tokens live strictly outside both LLM context and sandbox memory.

#### 2. *Code Mode: give agents an entire API in 1,000 tokens*
* **Author:** Matt Carey (Cloudflare) | **Published:** February 20, 2026
* **URL:** https://blog.cloudflare.com/code-mode-give-agents-an-entire-api-in-1000-tokens/
* **Core Engineering Insights & Verified Metrics:**
  * **The 1.17M-Token Ceiling:** Exposing Cloudflare's full API (**2,500+ endpoints**) as standard 1-to-1 MCP tools consumes **1.17 million tokens** of tool definitions alone—exceeding the entire context window of most frontier models.
  * **Two-Tool Compression (`search()` + `execute()`):** Cloudflare's Code Mode MCP server exposes exactly **two fixed tools**:
    1. `search()`: The agent writes short JS/TS queries against a compact, typed representation of the OpenAPI specification to discover relevant endpoints and schemas on demand.
    2. `execute()`: The agent runs JS/TS code inside sandboxed Dynamic Workers V8 isolates to chain requests, handle pagination, and filter payloads before returning only the distilled output.
  * **Verified Metric:** Collapses **1.17 million tokens → ~1,000 tokens** (**99.9% reduction**), while keeping the tool schema prefix completely static and KV-cache friendly across an entire enterprise API.
* **Trade-offs / Failure Modes:** Requires high-quality machine-readable OpenAPI/TypeScript specs and a fast, secure JS/TS isolate runtime; weaker/smaller models write buggier orchestration code than frontier models, and debugging multi-call scripts requires structured sandbox error reporting.

---

### 4.2 Cursor: Dynamic Context Discovery

#### *Dynamic Context Discovery*
* **Author:** Jediah Katz (Cursor) | **Published:** January 6, 2026
* **URL:** https://www.cursor.com/blog/dynamic-context-discovery
* **Core Engineering Insights & Verified Metrics:**
  * **Pull-Based Context Over Files:** Combats "context rot" by shifting from static upfront context injection to **pull-based discovery using files as the universal abstraction**:
    1. *Long tool responses → files:* Write bulky shell/search/tool outputs to disk so the agent inspects only needed slices (`tail`, `grep`, targeted reads) instead of truncating blindly or polluting history.
    2. *Chat history persistence during summarization:* Persist the full conversation transcript to a file before compacting, allowing the agent to look back up exact details if a summarized detail turns out to matter.
    3. *Agent Skills support:* Index domain skills on disk and load on demand.
    4. *MCP tool definitions synced to files:* Instead of injecting full schemas for every connected MCP server upfront, Cursor writes MCP tool definitions into a folder and passes only lightweight tool names/stubs in the static prompt; the agent reads the full definition file only when it decides to use that tool.
    5. *Terminal sessions as files:* Expose integrated terminal buffers as readable files.
  * **Verified Metric:** Dynamic MCP loading cut **total agent token consumption by 46.9%** across runs that called an MCP tool.
* **Trade-offs / Failure Modes:** Adds extra file-read steps when an agent genuinely needs an MCP tool; depends on the agent having fast, reliable filesystem search/read primitives and clean workspace hygiene so temp context files do not confuse codebase searches.

---

### 4.3 Stripe: Minions & Toolshed

#### *Minions: Stripe's one-shot, end-to-end coding agents* (Part 1 & Part 2)
* **Author:** Alistair Gray (Stripe) | **Published:** February 9, 2026 (Part 1) & February 19, 2026 (Part 2)
* **URLs:**
  * https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents
  * https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2
* **Core Engineering Insights & Verified Metrics:**
  * **Production Scale:** Stripe's unattended, one-shot coding agents ("Minions")—triggered from Slack or CLI—ship **1,000+ (growing past 1,300+) merged PRs per week** that are human-reviewed with zero human-written code.
  * **Toolshed & The "Smaller Box" Principle:** Stripe operates **Toolshed**, a central internal MCP hub exposing **400+ tools** (growing to **nearly 500** by Part 2) across internal services and SaaS platforms. Crucially, Stripe **never** hands all ~500 tools to a Minion. Because agents perform more reliably inside a tightly scoped "smaller box," each Minion receives a **tastefully curated subset (~15 tools)** selected via prompt scanning plus optional thematic bundles.
  * **Blueprints (Hybrid Deterministic + Agentic Graphs):** Rather than letting an unbounded ReAct loop handle predictable engineering ceremony (linting, git branching, formatting, pushing PRs), Minions execute **Blueprints**—state graphs interleaving deterministic code nodes with bounded agent loops.
  * **Ephemeral Devboxes & Hard CI Caps:** Minions run inside isolated AWS EC2 devboxes, and CI fix iterations are strictly capped at **2 rounds** (initial push + one automated fix cycle) before escalating to a human—avoiding the diminishing returns and runaway token burn of infinite self-healing loops.
* **Trade-offs / Failure Modes:** Static task-time curation (~15 tools) preserves KV-caching and high selection accuracy, but requires maintaining prompt-to-tool-bundle routing rules and works best for well-defined workflows rather than open-ended exploratory tasks where needed tools cannot be predicted upfront.

---

### 4.4 Vercel: Radical Tool Minimalism (`d0`)

#### *We removed 80% of our agent's tools*
* **Author:** Andrew Qu (Chief of Software, Vercel) | **Published:** December 22, 2025
* **URL:** https://vercel.com/blog/we-removed-80-percent-of-our-agents-tools
* **Core Engineering Insights & Verified Metrics:**
  * **The Over-Engineering Trap:** Vercel spent months building **d0**, an internal Slack text-to-SQL analyst agent, equipping it with **17 specialized tools** (schema lookups, join-path finders, query validators, intent clarifiers, error recovery routines) and elaborate prompt scaffolding. Despite heavy investment, accuracy plateaued at **~80%** and queries were slow and brittle.
  * **The Pivot (17 Tools → 2 Primitives):** Vercel deleted ~80%+ of the specialized tools and gave Claude Opus a sandboxed execution environment with raw Unix filesystem utilities (`grep`, `cat`, `find`, `ls`) to explore their YAML/JSON semantic layer directly, plus SQL execution.
  * **Verified Benchmark Comparison:**

| Metric | Before (17 Specialized Tools) | After (2 Primitive Tools: Bash/FS + SQL) | Delta |
| :--- | :--- | :--- | :--- |
| **Benchmark Success Rate** | ~80% | **100%** | +20 pts |
| **Average Execution Time** | 274.8 s | **77.4 s** | **~3.5× faster** |
| **Token Usage** | Baseline | **−37%** | 37% fewer tokens |
| **Steps per Query** | Baseline | **−42%** | 42% fewer steps |

  * **Core Lesson:** *"Every specialized tool is a choice you force upon the model."* Over-scaffolding often encodes developer distrust of frontier reasoning and blocks the model from using exploration skills (`grep`, `find`, file reading) it already mastered during pre-training.
* **Trade-offs / Failure Modes (Critical Preconditions):** Vercel's approach succeeded **specifically because**: (1) their underlying semantic layer was already cleanly structured and well-documented as readable YAML/JSON files; (2) the task was read-only analysis inside a secure sandbox; and (3) they used a frontier reasoning model. Removing guardrails breaks down when underlying schemas are undocumented/messy, when strict multi-step transactional invariants or RBAC must be enforced server-side, or when running smaller/weaker models.

---

### 4.5 Block (Goose) & LangChain

#### Block Engineering (Goose & Square MCP)
* **Articles:**
  * *Build MCP Tools Like Ogres... With Layers* (Richard Moot, May 9, 2025) — https://engineering.block.xyz/blog/build-mcp-tools-like-ogres-with-layers
  * *Block's Playbook for Designing MCP Servers* (Block Engineering, June 16, 2025) — https://engineering.block.xyz/blog/blocks-playbook-for-designing-mcp-servers
* **Core Engineering Insights:**
  * **The Layered Tool Pattern (3 Tools for 30+ APIs / 200+ Endpoints):** Wrapping Square's 30+ APIs (~200+ endpoints) 1-to-1 breaks LLM context and causes malformed calls. Block compressed the entire surface into three progressive tool layers:
    1. *Discovery Layer* (`get_service_info`): Explores available services and operations.
    2. *Planning Layer* (`get_type_info`): Fetches exact schemas and parameter types for the selected operation.
    3. *Execution Layer* (`make_api_request`): Executes the validated call and returns a concise payload.
  * **Lessons from 60+ Internal MCP Servers:** Design **top-down from user workflows** (not bottom-up from REST specs); enforce strict Pydantic parameter validation; store credentials in platform keyrings rather than plaintext configs; separate **read-only vs. write/mutating** actions cleanly via tool annotations to power Goose's three-tier permission model (**Always Allow**, **Ask Before**, **Never Allow**).

#### LangChain Engineering
* **Articles:**
  * *Context Engineering for Agents* (Lance Martin & Harrison Chase, July 2, 2025) — https://blog.langchain.com/context-engineering-for-agents/
  * *How Agents Can Use Filesystems for Context Engineering* (Nick Huang, November 21, 2025) — https://blog.langchain.com/how-agents-can-use-filesystems-for-context-engineering/
* **Core Engineering Insights:**
  * **Four-Pillar Context Engineering Taxonomy:** Framing the LLM as CPU and context window as RAM (citing Andrej Karpathy), LangChain organizes tool & context management into:
    1. **Write:** Persist state/tool artifacts outside context (scratchpads, filesystems, LangGraph checkpoints).
    2. **Select:** Pull only relevant context/tools per step—e.g., `langgraph-bigtool` indexes hundreds/thousands of tool definitions in a vector store (`InMemoryStore`/`PostgresStore`) and performs semantic retrieval to bind only relevant tools per turn.
    3. **Compress:** Summarize or prune aging message histories and tool outputs.
    4. **Isolate:** Delegate heavy sub-tasks to sub-agents with narrow, isolated context windows so intermediate tool noise never contaminates the orchestrator.
  * **Filesystem Offloading:** Automatically write oversized tool outputs (scrapes, query dumps, search results) to disk and let the agent selectively pull slices via `ls`/`glob`/`grep`—aligning with models' pre-training strength on code navigation.
* **Trade-offs / Failure Modes:** Pure client-side semantic tool retrieval (`langgraph-bigtool`) that mutates the bound `tools` list on every turn risks breaking provider prompt caching (see Section 6.1) and suffers recall misses when user phrasing diverges from tool docstring embeddings.

---

## 5. Practitioner Debates & Battle-Tested Perspectives (2025–2026)

### 5.1 The Great Debate: MCP vs. CLI/Bash vs. Skills vs. Code Mode

One of the sharpest technical debates of 2025–2026 centered on whether the Model Context Protocol (MCP) is an essential universal integration bus or an over-engineered token tax compared to Unix CLIs, Skills, and Code Mode.

| Voice & Article | Date & URL | Core Position & Evidence |
| :--- | :--- | :--- |
| **Mario Zechner**<br>*What if you don't need MCP at all?* | Nov 2, 2025<br>https://mariozechner.at/posts/2025-11-02-what-if-you-dont-need-mcp | **Pro-CLI / Bash for local & dev tools.** Pre-packaged MCP servers (e.g., Playwright/Chrome DevTools) dump **13,000–18,000 tokens** of upfront metadata and force every result through LLM context, breaking Unix composability (`&&`, pipes, writing directly to disk). Minimal Puppeteer/CDP CLI scripts drop upfront metadata to **~225 tokens** and can be inspected/extended by the agent on the fly. |
| **Armin Ronacher**<br>*Tools: Code Is All You Need*<br>*Your MCP Doesn't Need 30 Tools: It Needs Code*<br>*What is Codemode* | Jul 3, 2025 · Aug 18, 2025 · Oct 6, 2026<br>https://lucumr.pocoo.org/2025/7/3/tools/<br>https://lucumr.pocoo.org/2025/8/18/code-mcps/<br>https://lucumr.pocoo.org/2026/10/6/what-is-codemode/ | **Pro-Code Execution / Harness-Side Codemode.** Tracks an influential evolution: first critiquing MCP's inference overhead vs. writing code (Jul 2025); next proposing single-tool code-accepting MCP servers (Aug 2025); culminating in harness-side **Codemode** (Oct 2026), where agents compose tool calls in JS/TS inside constrained QuickJS/WASM sandboxes with strict memory/network/FS caps, stashing intermediate payloads outside transcripts and cleanly exposing harness primitives (sub-agents, classifiers). |
| **Simon Willison**<br>*Claude Skills are awesome, maybe a bigger deal than MCP* | Oct 16, 2025<br>https://simonwillison.net/2025/Oct/16/claude-skills/ | **Pro-Skills + Shell for procedural capability.** Contrasts MCP's protocol complexity (hosts, clients, servers, transports, tens of thousands of schema tokens) with Skills' radical simplicity: a Markdown file + optional scripts costing only **a few dozen tokens** of YAML frontmatter at startup. Plain-text Skills are far easier to audit and version-control than opaque servers, though they strictly depend on strong execution sandboxing. |
| **Philipp Schmid**<br>*MCP is Not the Problem, It's your Server* | Jan 21, 2026<br>https://philschmid.de/mcp-best-practices | **Nuanced Defense of MCP as Transport/Governance.** Pushes back on "MCP is dead" rhetoric: enterprise adoption proves the protocol works; failures arise when developers wrap human-designed REST APIs 1-to-1 instead of designing MCP as an **Agent UI** (fewer, outcome-oriented workflow tools) paired with Skills and Context Engineering. |

#### Synthesis: When Each Integration Pattern Wins

| Dimension | Native MCP (Workflow Tools) | CLI / Bash + Skills (`SKILL.md`) | Code Mode (Sandbox + Typed SDK) |
| :--- | :--- | :--- | :--- |
| **Best Fit** | Remote multi-tenant SaaS, enterprise OAuth/RBAC, zero-shell clients, audited read/write boundaries | Local dev/coding agents, composable file/data pipelines, rapid human-auditable workflows | Massive API surfaces (100–2,500+ endpoints), heavy data filtering, multi-call loops/joins |
| **Upfront Token Cost** | High if naive (13K–1.17M); low if curated (~15 tools) or deferred (`defer_loading`) | Very low (~225 tokens for CLI; dozens of tokens per Skill YAML frontmatter) | Constant & tiny (~1,000 tokens for `search()` + `execute()`) |
| **Intermediate Data Flow** | Flows through LLM context (unless offloaded to files) | Pipes & writes stay on disk/shell | Stays in sandbox variables; only final output returns |
| **Auth & Governance** | Strong (OAuth, server-side RBAC, tool annotations, zero secret exposure to prompt) | Weak by default (inherits shell env/secrets unless containerized & proxied) | Strong when using capability bindings (Cloudflare V8 isolates hold secrets outside VM) |
| **Failure Mode** | Schema bloat, `list_changed` cache invalidation, poor composability | Requires shell sandbox, OS dependency drift, brittle CLI output parsing | Sandbox ops complexity, codegen bugs on smaller models, harder HITL mid-script |

---

### 5.2 Tool Description & Schema Engineering

Across Anthropic, OpenAI/Glean, Block, and Phil Schmid, four concrete rules emerged for tool schemas and descriptions:

1. **Treat descriptions as high-leverage routing classifiers, not API reference docs:** State *when to use* the tool AND—crucially—**when NOT to use it** (Glean's negative examples resolved a **20% trigger-drop regression** caused by overlapping skills).
2. **Add concrete `input_examples` for non-trivial schemas:** JSON Schema validates syntax, not semantics or parameter coupling. Anthropic's `input_examples` lifted complex parameter accuracy from **72% → 90%**.
3. **Eliminate ambiguous affordances (*poka-yoke*):** Prefer mandatory absolute paths over relative paths (Anthropic SWE-bench); constrain enums (`response_format: "concise" | "detailed"`) instead of open strings; use Pydantic validation with informative, self-correcting error messages rather than raw HTTP 400 stack traces.
4. **Never trust intuition—run multi-trial evals on real trajectories:** Small description tweaks shift accuracy by double digits (Anthropic's Slack 67.4% → 80.1% and Asana 79.6% → 85.7% lifts).

---

### 5.3 Security, Isolation & Permission Boundaries

#### Simon Willison — *The lethal trifecta for AI agents: private data, untrusted content, and external communication*
* **Author:** Simon Willison | **Published:** June 16, 2025
* **URL:** https://simonwillison.net/2025/Jun/16/the-lethal-trifecta
* **Core Security Model:** Any tool-using agent that simultaneously holds all three capabilities—(1) **access to private data**, (2) **exposure to untrusted content** (web pages, emails, GitHub issues, shared docs), and (3) **external communication / exfiltration channels** (email, HTTP requests, comments, PRs)—is structurally vulnerable to prompt-injection data exfiltration because LLMs cannot reliably separate data from instructions.
* **Production Mitigations Observed Across Case Studies:**
  * **Break the Trifecta / Rule of Two:** Architect tool permissions so a single context never combines all three legs without a hard deterministic or human gate.
  * **Capability Isolation & Zero-Secret Sandboxes (Cloudflare):** Run generated code in V8 isolates with **zero raw network egress**, communicating strictly via bound MCP RPC handles so credentials never exist inside the LLM context or sandbox environment.
  * **Read/Write Separation & Tiered Approvals (Block/Goose):** Annotate tools cleanly as read-only vs. mutating/destructive and enforce granular policies (*Always Allow*, *Ask Before*, *Never Allow*), backed by OS keyring credential storage instead of plaintext files.
  * **OS Sandboxes & Deterministic Wrappers (OpenAI Codex, Stripe Minions):** Enforce OS-level filesystem/network sandboxing (`exec_command` proxies, ephemeral AWS EC2 devboxes) and move sensitive side-effects (pushing branches, opening PRs, CI triggers) into deterministic **Blueprint** nodes rather than unconstrained LLM tool calls.

---

## 6. Reconciling the Core Architectural Tensions

### 6.1 Tension 1: Manus's KV-Cache Stability Rule vs. Dynamic Tool Discovery

At first glance, two of the highest-signal 2025–2026 findings appear to contradict each other:
* **Manus & OpenAI Codex:** *Never mutate the tool list mid-session.* Tool definitions sit at the front of the prompt; mutating them (or accepting MCP `notifications/tools/list_changed`) destroys the KV-cache prefix, turning $O(N)$ cached inference back into $O(N^2)$ prefill cost and forfeiting a **10× input token discount** ($3.00 → $0.30/M).
* **Anthropic, Cursor, Cloudflare & LangChain:** *Never load 50–2,500 tool definitions upfront.* Upfront schema overload burns 50K–1.17M tokens and severely degrades selection accuracy (Opus 4 drops from 74% down to 49%).

**How production systems reconcile both constraints:** The invariant that actually matters is **immutable prompt-prefix stability**, *not* "loading every tool upfront." Four proven architectures preserve KV-cache hits while controlling tool bloat:

| Architecture | Static Prefix (`tools[]`) | How Scaling / Dynamic Restriction Works | KV-Cache Preserved? | Best Tool-Catalog Scale |
| :--- | :--- | :--- | :--- | :--- |
| **1. Manus Logit Masking** | Fixed full toolset (`browser_*`, `shell_*`) | State machine masks disallowed tool-name token logits during decoding (`auto`/`required`/`specified`) | **Yes (100%)** | ~10–50 core tools |
| **2. Anthropic `defer_loading` + `tool_reference`** | Tiny core set + Tool Search Tool only | Deferred tools are omitted from prefix; discovered schemas are **appended inline** inside `tool_result` blocks | **Yes** (prefix stays immutable; append-only tail) | ~50–1,000+ tools |
| **3. Cloudflare Code Mode** | Fixed 2 tools (`search`, `execute`, ~1K tokens) | Discovery & execution happen inside V8 isolate against OpenAPI spec | **Yes (100%)** | ~100–10,000+ API endpoints |
| **4. Cursor / Skills Filesystem Pull** | Fixed FS/shell primitives + tiny stubs/frontmatter | Full MCP schemas & `SKILL.md` live on disk and are **appended via file-read tool results** only when pulled | **Yes (100%)** | Arbitrary (bounded only by disk) |
| **Anti-Pattern: Naive RAG Tool Binding / Unbuffered MCP `list_changed`** | Mutates top-level `tools[]` array every turn | Dynamically swaps tool schemas in the prompt prefix | **No — breaks KV-cache every turn** | Avoid in multi-turn loops |

> **Engineering Takeaway:** Whenever you need dynamic tool discovery across multi-turn loops, **push dynamic definitions into the append-only tail** (via `tool_reference`, file reads, or `search()` outputs) rather than mutating the top-level `tools[]` prefix.

---

### 6.2 Tension 2: Radical Tool Minimalism (Vercel/CLI) vs. Curated/Structured Toolsets (Stripe/Anthropic/Block)

| Condition | Favor Minimal Primitives (Bash/FS/SQL/Code Mode) | Favor Curated Workflow Tools (Stripe ~15 / Anthropic / Block) |
| :--- | :--- | :--- |
| **Underlying Data / API Surface** | Clean, self-documenting text/YAML/code/OpenAPI artifacts on disk | Opaque internal RPCs, fragmented microservices, legacy schemas |
| **Execution Environment** | Sandboxed container/shell available (coding, data analysis) | Zero-shell environments, browser/chat apps, strict multi-tenant SaaS |
| **Safety & Compliance** | Read-only exploration or ephemeral disposable devboxes | Mutating enterprise actions requiring server-side validation, audit logs, and RBAC |
| **Model Tier** | Frontier reasoning/coding models (Opus, Codex/GPT-5-class) | Smaller, faster, or cost-constrained models that benefit from tight workflow guardrails |
| **Task Predictability** | Open-ended investigation where paths cannot be pre-enumerated | High-volume repeatable workflows (e.g., Stripe Minions one-shot migrations) |

---

### 6.3 Tension 3: Free-Running Autonomy vs. Deterministic Harnesses

Both Anthropic (*Building Effective Agents*) and Stripe (*Minions*) converge on a critical production boundary: **never use an LLM tool call for deterministic choreography.**
* Put git branch creation, lint/format execution, CI triggering, secret injection, and retry caps (**Stripe's 2-round CI limit**) in deterministic **Blueprint / workflow code**.
* Reserve LLM tool loops strictly for the non-deterministic reasoning core (diagnosing failures, writing patches, synthesizing ambiguous inputs).

---

## 7. Battle-Tested Production Design Checklist

1. **Protect the KV-cache prefix relentlessly:** Keep system prompts deterministic (no live timestamps), sort tool schemas deterministically, never mutate `tools[]` mid-session, and handle dynamic MCP updates (`notifications/tools/list_changed`) or runtime config shifts via append-only trailing messages or deferred loading.
2. **Stay inside the "smaller box" (~5–20 active tools):** If your catalog exceeds ~20–30 tools, adopt one of the cache-safe scaling architectures—task-scoped static subsets (Stripe), append-only `defer_loading` (Anthropic), two-tool Code Mode (Cloudflare), Layered Discovery/Planning/Execution (Block), or filesystem-synced stubs + Skills (Cursor/Anthropic/OpenAI).
3. **Keep bulky intermediate payloads out of the context window:** Offload large outputs to files (Cursor, LangChain, Manus), cap single responses with pagination guidance (Anthropic's 25K cap + `response_format: concise`), or filter data inside sandboxed code execution (Anthropic PTC/MCP Code Execution, Cloudflare Code Mode).
4. **Design tools as an Agent-Computer Interface (ACI):** Mistake-proof parameters (*poka-yoke*, e.g., mandatory absolute paths), add concrete `input_examples` for complex schemas, write explicit **negative routing boundaries** (*"Don't call when..."*) for overlapping tools/skills, and return high-signal natural-language errors that enable self-correction.
5. **Preserve errors, recite plans, and diversify repetitive loops:** Keep failed tool calls and stack traces in context (Manus), use periodic `todo.md` recitation for 20+ step trajectories, and break hypnotic mimicry in batch loops.
6. **Enforce security structurally, not via prompting:** Break Simon Willison's **Lethal Trifecta** wherever possible; keep secrets outside LLM context and sandboxes (V8 isolate bindings, OS keyrings); separate read-only vs. write tools with explicit permission tiers; wrap execution in OS/container sandboxes with hard retry caps.
7. **Evaluate tools like code—with agents:** Run multi-trial, real-world trajectory evaluations whenever modifying tool schemas, descriptions, or skills, watching explicitly for routing regressions (such as Glean's 20% misfire drop).

---

## 8. Verified Source Index

| # | Organization / Author | Article Title | Publication Date | Verified URL |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Anthropic** (Erik Schluntz & Barry Zhang) | Building effective agents | Dec 19, 2024 | https://www.anthropic.com/engineering/building-effective-agents |
| 2 | **Block** (Richard Moot) | Build MCP Tools Like Ogres... With Layers | May 9, 2025 | https://engineering.block.xyz/blog/build-mcp-tools-like-ogres-with-layers |
| 3 | **Block Engineering** | Block's Playbook for Designing MCP Servers | Jun 16, 2025 | https://engineering.block.xyz/blog/blocks-playbook-for-designing-mcp-servers |
| 4 | **Simon Willison** | The lethal trifecta for AI agents: private data, untrusted content, and external communication | Jun 16, 2025 | https://simonwillison.net/2025/Jun/16/the-lethal-trifecta |
| 5 | **LangChain** (Lance Martin & Harrison Chase) | Context Engineering for Agents | Jul 2, 2025 | https://blog.langchain.com/context-engineering-for-agents/ |
| 6 | **Armin Ronacher** | Tools: Code Is All You Need | Jul 3, 2025 | https://lucumr.pocoo.org/2025/7/3/tools/ |
| 7 | **Manus** (Yichao "Peak" Ji) | Context Engineering for AI Agents: Lessons from Building Manus | Jul 18, 2025 | https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus |
| 8 | **Armin Ronacher** | Your MCP Doesn't Need 30 Tools: It Needs Code | Aug 18, 2025 | https://lucumr.pocoo.org/2025/8/18/code-mcps/ |
| 9 | **Anthropic** (Ken Aizawa) | Writing effective tools for agents — with agents | Sep 11, 2025 | https://www.anthropic.com/engineering/writing-tools-for-agents |
| 10 | **Cloudflare** (Kenton Varda & Sunil Pai) | Code Mode: the better way to use MCP | Sep 26, 2025 | https://blog.cloudflare.com/code-mode-the-better-way-to-use-mcp/ |
| 11 | **Anthropic** (Barry Zhang, Keith Lazuka, Mahesh Murag) | Equipping agents for the real world with Agent Skills | Oct 16, 2025 | https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills |
| 12 | **Simon Willison** | Claude Skills are awesome, maybe a bigger deal than MCP | Oct 16, 2025 | https://simonwillison.net/2025/Oct/16/claude-skills/ |
| 13 | **Mario Zechner** | What if you don't need MCP at all? | Nov 2, 2025 | https://mariozechner.at/posts/2025-11-02-what-if-you-dont-need-mcp |
| 14 | **Anthropic** (Adam Jones & Conor Kelly) | Code execution with MCP: Building more efficient agents | Nov 4, 2025 | https://www.anthropic.com/engineering/code-execution-with-mcp |
| 15 | **LangChain** (Nick Huang) | How Agents Can Use Filesystems for Context Engineering | Nov 21, 2025 | https://blog.langchain.com/how-agents-can-use-filesystems-for-context-engineering/ |
| 16 | **Anthropic** | Introducing advanced tool use on the Claude Developer Platform | Nov 24, 2025 | https://www.anthropic.com/engineering/advanced-tool-use |
| 17 | **Vercel** (Andrew Qu) | We removed 80% of our agent's tools | Dec 22, 2025 | https://vercel.com/blog/we-removed-80-percent-of-our-agents-tools |
| 18 | **Cursor** (Jediah Katz) | Dynamic Context Discovery | Jan 6, 2026 | https://www.cursor.com/blog/dynamic-context-discovery |
| 19 | **Philipp Schmid** | MCP is Not the Problem, It's your Server: Best Practices for Building MCP Servers | Jan 21, 2026 | https://philschmid.de/mcp-best-practices |
| 20 | **OpenAI** (Michael Bolin) | Unrolling the Codex agent loop | Jan 24, 2026 | https://openai.com/index/unrolling-the-codex-agent-loop/ |
| 21 | **Stripe** (Alistair Gray) | Minions: Stripe's one-shot, end-to-end coding agents | Feb 9, 2026 | https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents |
| 22 | **OpenAI** (Charlie Guo) | Shell + Skills + Compaction: Tips for long-running agents that do real work | Feb 11, 2026 | https://developers.openai.com/blog/skills-shell-tips |
| 23 | **Stripe** (Alistair Gray) | Minions: Stripe's one-shot, end-to-end coding agents—Part 2 | Feb 19, 2026 | https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2 |
| 24 | **Cloudflare** (Matt Carey) | Code Mode: give agents an entire API in 1,000 tokens | Feb 20, 2026 | https://blog.cloudflare.com/code-mode-give-agents-an-entire-api-in-1000-tokens/ |
| 25 | **Armin Ronacher** | What is Codemode | Oct 6, 2026 | https://lucumr.pocoo.org/2026/10/6/what-is-codemode/ |
