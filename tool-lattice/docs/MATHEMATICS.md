<div align="center">
  <img src="../assets/logo.png" alt="ToolLattice Logo" width="96" height="96">
  <h1>Mathematical Foundations of <code>tool-lattice</code></h1>
  <p><em>12 Formal Mathematical Structures · v0.0.1 → v0.0.8</em></p>
</div>

This document formalizes the **twelve mathematical structures** powering `tool-lattice` (`v0.0.1` → `v0.0.8`) so that **Small Language Models (SLMs, 1.2B–8B, 4K–8K windows)** and **Frontier Large Language Models (LLMs, 128K–1M windows)** operate at parity without suffering from either **"too many tools"** (attention dilution, context starvation) or **"too few tools"** (missing affordances, brittle shell improvisation).

---

## 1. Symbolic Precondition Lattice & Horn-Clause Backward Chaining (`src/logic.rs`)

Let $\mathcal{P}$ be a finite set of world-state predicates and $W \subseteq \mathcal{P}$ the active `WorldState`. Every tool $t \in \mathcal{T}$ defines a STRIPS/Horn rule:

$$\Phi(t) \subseteq \mathcal{P} \quad (\text{preconditions}), \qquad \Delta^+(t) \subseteq \mathcal{P} \quad (\text{add effects}), \qquad \Delta^-(t) \subseteq \mathcal{P} \quad (\text{delete effects})$$

### Hierarchical `MiniScope` Capability Subsumption
Capabilities form a partial order over `(verb, domain)` with `read < write < admin` and wildcard dominance `*`:

$$(v_g, d_g) \succeq (v_r, d_r) \iff \text{rank}(v_g) \ge \text{rank}(v_r) \;\land\; (d_g = \texttt{*} \lor d_g = d_r)$$

### Bounded Prerequisite Closure Operator $\text{Closure}(t, W)$
For a candidate tool $t$ passing static mode (`!read_only_mode || t.read_only`) and `MiniScope` checks:
- If $\Phi(t) \subseteq W$, then $\text{Feasibility}(t) = \text{Ready}$ (depth $d=0$).
- Otherwise, let $M = \Phi(t) \setminus W$. Backward chaining resolves each $p \in M$ recursively up to depth $D_{\max}=3$ with cycle prevention ($t \notin \text{Visiting}$), choosing the enabler chain minimizing lexicographic tuple $(\text{depth}, |\text{chain}|, \text{cost\_tier})$.
- If any $p \in M$ has no valid enabler chain, $\text{Feasibility}(t) = \text{Blocked}$ and $t$ is **masked out before optimization** (0 wasted tokens, 0 impossible calls).

**SLM = LLM Parity Guarantee:** Zero-lexical-overlap prerequisites (e.g., `docs.publish_release_notes` requiring `ci.verify_pipeline` and `vault.unlock_signing_key`) are resolved deductively in Rust and enforced turn-by-turn via Dynamic Ready-Frontier Gating.

### Dynamic Ready-Frontier Prerequisite Gating (`WorkingSetPlan::ready_frontier`, v0.0.2)
Live 1.2B SLM experiments (Round 6) showed that exposing a *not-yet-ready* dependent goal tool alongside its ready prerequisites causes attention hijack: small models ignore prose ordering instructions and eagerly invoke the lexically-closest goal tool on Turn 1.

Given the optimal Goldilocks working set $S^* = S_{\text{primary}} \cup S_{\text{prereq}}$ and current world state $W_k$ at turn $k$, define:
- **Ready predicate:** $\text{ready}(t, W_k) \iff \Phi(t) \subseteq W_k$
- **Satisfied-prerequisite predicate:** $\text{done}_{\text{pre}}(t, W_k) \iff t \in S_{\text{prereq}} \;\land\; \Delta^+(t) \ne \emptyset \;\land\; \Delta^+(t) \subseteq W_k$

The **Executable Ready Frontier** exposed to the model on turn $k$ is:

$$F^*(S^*, W_k) = \big\{ t \in S^* \;\big|\; \text{ready}(t, W_k) \;\land\; \neg \text{done}_{\text{pre}}(t, W_k) \big\}$$

with locked downstream set $L(S^*, W_k) = \{ t \in S^* \mid \neg \text{ready}(t, W_k) \}$.

**Three Structural Guarantees:**
1. **Out-of-order calls are structurally impossible:** Dependent tools $t \in L(S^*, W_k)$ are hidden until $\Phi(t) \subseteq W_k$.
2. **Redundant prerequisite loops are eliminated:** Once a prerequisite's effects enter $W_k$, $\text{done}_{\text{pre}}(t, W_k)$ prunes it from subsequent turns.
3. **Pink-Elephant Opacity (Round 7 Discovery):** Downstream locked tool identifiers in $L(S^*, W_k)$ are *never* echoed by name into text prompts—only the opaque count $|L|$ is shown—preventing autoregressive attention from copying locked IDs into premature calls.

---

## 2. Multi-Field TDWA-BM25+ with Distinguishing-Negation Anti-Patterns (`src/index.rs`)

### Weighted Multi-Field BM25+
Each tool $t$ aggregates weighted term frequencies across fields (`name: 3.2`, `namespace: 2.2`, `synthetic_queries: 2.3`, `description: 1.5`, `params: 0.9`) into an inverted posting table $P[w] = [(t_i, \text{tf}_{\text{eff}})]$:

$$\text{BM25}^+(t, q) = \sum_{w \in \text{terms}(q)} \text{idf}(w) \cdot \left(\frac{\text{tf}_{\text{eff}}(t, w)(k_1 + 1)}{\text{tf}_{\text{eff}}(t, w) + k_1\left(1 - b + b \frac{L_t}{\bar{L}}\right)} + \delta_+\right)$$

with smooth $\text{idf}(w) = \ln\!\left(1 + \frac{N - n_w + 0.5}{n_w + 0.5}\right)$, $k_1 = 1.2$, $b = 0.65$, $\delta_+ = 0.5$.

### Query Path-Literal Normalization (Round 3 Discovery)
File paths matching `*.rs`, `*.ts`, `src/...` normalize to semantic token `"file"`, and version/ticket literals (`v2.4.0`, `ORD-4821`) are stripped from intent keywords—preventing literal basenames like `src/main.rs` from colliding with high-IDF domain words like Git branch `main`.

### Tool Document Weighted Average (TDWA) & Confidence-Scaled Adaptive Hybrid Fusion (`src/index.rs`, `src/embedders.rs`)
Using a pluggable `SemanticEmbedder` (either 128-D `SubwordHashEmbedder`, 256-D `SemanticConceptEmbedder` with independent subword/concept L2 subspace normalization at `0.78 / 0.62`, or cached `OllamaNeuralEmbedder`):

$$\mathbf{e}^{\text{TDWA}}_t = \text{norm}_2\!\big(0.45\,\mathbf{e}_{\text{name}} + 0.30\,\mathbf{e}_{\text{desc}} + 0.25\,\mathbf{e}_{\text{synth}}\big)$$

To prevent a single incidental lexical hit from saturating max-normalized BM25 on zero-overlap human paraphrases (Round 10 Discovery #16), lexical blending scales smoothly with BM25 evidence confidence ($\tau_{\text{lex}} = 4.0$):

$$\text{lex\_conf} = \frac{\text{BM25}^+_{\max}}{\text{BM25}^+_{\max} + \tau_{\text{lex}}}, \qquad \alpha_{\text{eff}} = \alpha_{\text{bm25}} \cdot \text{lex\_conf}$$

$$r_{\text{base}}(t \mid q) = \alpha_{\text{eff}} \cdot \frac{\text{BM25}^+(t, q)}{\text{BM25}^+_{\max}} + (1 - \alpha_{\text{eff}}) \cdot \cos_+(\mathbf{e}_q, \mathbf{e}^{\text{TDWA}}_t)$$

### Distinguishing-Negation Anti-Pattern Suppression (Round 5 Discovery)
Naively penalizing query overlap against negative routing examples (*"Don't call when: review pull request"* on `github.create_pr`) causes **self-sabotage** on shared domain nouns (`"pull request"`). For each anti-pattern phrase $p \in \mathcal{A}(t)$, define its **exclusive negative vocabulary**:

$$E(p) = \text{terms}(p) \setminus \text{terms}_{\text{positive}}(t)$$

Phrase $p$ activates **if and only if** $E(p) = \emptyset \lor (\text{terms}(q) \cap E(p) \ne \emptyset)$, yielding:

$$r_{\text{neg}}(t \mid q) = \max_{p \in \mathcal{A}_{\text{active}}(t, q)} \Big(0.70 \cdot \text{idf\_recall}(p, q) + 0.30 \cdot \cos_+(\mathbf{e}_q, \mathbf{e}_p)\Big)$$

$$r_{\text{final}}(t \mid q) = \max\!\Big(0,\; r_{\text{base}}(t \mid q)\,(1 - 0.62\,r_{\text{neg}}) - 0.38\,\lambda_{\text{neg}}\,r_{\text{neg}}\Big)$$

---

## 3. Online Markov Transition Graph & Beta-Bernoulli Circuit Breaker (`src/graph.rs`)

- **Reliability Posterior:** Every tool maintains $\text{Beta}(\alpha_t, \beta_t)$ initialized to $(3.0, 0.5)$ ($\mathbb{E}[\text{health}] = 0.857$). Success updates $\alpha_t \leftarrow \alpha_t + 1.0$; failure applies asymmetric decay $\beta_t \leftarrow \beta_t + 1.5$.
- **Circuit Breaker:** If `consecutive_failures >= 3` and posterior mean $< 0.35$, health is cut by $0.25\times$ so healthy sibling endpoints win automatically.
- **Smoothed Markov Transition Prior:**
  $$P_{\text{trans}}(v \mid u) = \frac{W_{u,v} + 0.25}{\sum_{w} W_{u,w} + 1.0} \cdot \text{health}(v)$$

---

## 4. The Clause-Aware, Jevons-Invariant Goldilocks Optimizer (`src/goldilocks.rs`)

Given feasible candidate pool $\mathcal{F} \subseteq \mathcal{T}$ (Top-$M$ global + per-clause funnel + Markov successors), query clauses $\mathcal{C}(q) = \{c_1, \dots, c_m\}$, and query aspects $\mathcal{I}(q) = \{(a_i, w_i)\}$, we select working set $S = S_{\text{primary}} \cup S_{\text{prereq}}$ maximizing:

$$F(S) = \sum_{t \in S_{\text{primary}}} u(t) + \beta\,C_{\text{FL}}(S \mid q) - \gamma\,R(S) - \delta\,H_{\text{excess}}(S) - \lambda_{\text{card}}\,|S_{\text{primary}}| - \lambda_{\text{pre}}\,|S_{\text{prereq}}| - \eta\,\frac{\text{Cost}(S)}{B_{\text{tok}}}$$

### Component Properties
1. **Blended Submodular Facility-Location Coverage:**
   $$C_{\text{FL}}(S \mid q) = 0.78 \cdot \underbrace{\frac{1}{m}\sum_{j=1}^{m} \max_{t \in S} s(t \mid c_j)}_{\text{Clause Facility Location}} + 0.22 \cdot \underbrace{\frac{\sum_{a \in \mathcal{I}(q)} w_a \max_{t \in S} \text{cov}(t, a)}{\sum_{a} w_a}}_{\text{Aspect Facility Location}}$$
   *Property:* Both terms are weighted sums of $\max_{t \in S}(\cdot)$, hence **strictly monotone submodular** ($C(S \cup \{x\}) - C(S) \ge C(T \cup \{x\}) - C(T)$ for $S \subseteq T$), enjoying the Nemhauser-Wolsey $(1 - 1/e)$ greedy approximation guarantee.
   *Effect:* On 1-clause queries ($m=1$), Tool #1 saturates $C_{\text{clause}}$, driving marginal gain of any 2nd tool negative ($|S|=1$). On $m$-clause workflows, each uncovered clause awards an equal $1/m$ coverage jump ($|S| \approx m$).
2. **Pairwise Sibling Confusion $R(S)$:**
   $$R(S) = \sum_{\{u, v\} \subset S} \max\!\big(0,\; \text{sim}_{\text{conf}}(u, v) - \theta_{\text{conf}}\big)$$
   Amplifies cross-namespace identical-verb clones (`github.search_issues` vs. `jira.search_issues`) by $1.15\times$ to eliminate decision paralysis.
3. **Excess Shannon Decision Entropy $H_{\text{excess}}(S)$:**
   $$p_i = \frac{\exp(u(t_i)/T)}{\sum_{j \in S} \exp(u(t_j)/T)}, \qquad H(S) = -\sum_{i} p_i \ln p_i, \qquad H_{\text{excess}}(S) = \max(0, H(S) - 1.25)$$
4. **Jevons-Invariant Cognitive Cardinality Cost ($-\lambda_{\text{card}}|S_{\text{primary}}| - \lambda_{\text{pre}}|S_{\text{prereq}}|$):**
   Discovered in Round 1: compressing schemas shrinks $\frac{\text{Cost}(S)}{B_{\text{tok}}}$ and would otherwise cause an optimizer to pack extra low-value tools. Separating cognitive branching cost $\lambda_{\text{card}}$ from token cost keeps $|S|$ invariant to schema compression!
5. **Atomic Prerequisite Bundles & Leskovec Step-1 Safeguard:**
   Every candidate $t$ is evaluated atomically with its missing prerequisites $B(t) = \{t\} \cup (\text{Prereq}(t) \setminus S)$. Per Leskovec et al. (2007), Step 1 selects the unnormalized maximum $\Delta F(B \mid \emptyset)$ so a cheap 1-tool prerequisite never beats a high-utility multi-hop goal bundle; subsequent steps apply cost-normalized greedy $\Delta F / (c(B)/50)^\rho$ and halt naturally when $\Delta F \le \tau_{\text{stop}}$.

### Computational Complexity
- **Index Build:** $O(N \cdot \bar{L} \cdot D)$ (~10.6 ms at $N=500$, ~60.7 ms at $N=2,500$).
- **Per-Turn Selection:** Inverted BM25+ scans $O(\sum_{w \in q} |P[w]|)$, dense cosine $O(N \cdot D)$, lazy Horn chaining & incremental greedy operate strictly on the bounded funnel $M \le 40 \implies O(M \cdot k_{\max} \cdot (m + |\mathcal{I}| + k_{\max}))$ (**0.68 ms P50 at $N=500$**, **1.44 ms P50 at $N=2,500$**).

---

## 5. Security Product Lattice & Monotonic Policy Confinement (`src/security.rs`)

Values carry product-lattice labels $(c, i) \in \mathcal{L}_C \times \mathcal{L}_I$:
- **Confidentiality join-semilattice:** $\text{Public} < \text{Internal} < \text{Secret}$, combined via $c_1 \sqcup c_2 = \max(c_1, c_2)$.
- **Integrity meet-semilattice:** $\text{Untrusted} < \text{Verified} < \text{Trusted}$, combined via $i_1 \sqcap i_2 = \min(i_1, i_2)$.

Every tool call $(t, \text{args})$ must satisfy two structural invariants:
1. **Non-Exfiltration (Anti-Lethal-Trifecta):** $\text{external\_egress}(t) \implies c_{\text{eff}}(\text{args}) < \text{Secret}$.
2. **Control-Flow Integrity:** $i_{\text{eff}}(\text{args}) \ge \text{min\_input\_integrity}(t)$.
3. **Monotonic Policy Confinement (`Progent`):** Once frozen at user-intent time ($P_0$), any runtime policy update $P_k \to P_{k+1}$ must satisfy $\text{Allowed}(P_{k+1}) \subseteq \text{Allowed}(P_k)$ (no new `Allow` rules or granted scopes may be added mid-session).

---

## 6. Postel's Law for Model-Agnostic Wire Parsing & Safe Canonicalization (`src/compiler.rs`, `src/json_parse.rs`)

Live evaluation on small models revealed three deterministic failure classes that are cleanly resolved at the wire/canonicalizer boundary without model-specific hacks:

1. **Strict Emit Prompt, Liberal Polyglot Parse:** Prompting with *one* canonical call format eliminates syntax chimera blending on SLMs, while the zero-dependency polyglot parser deterministically accepts JSON envelopes (including lenient regex escapes `\s`/`\.` and trailing commas), Pythonic calls (`<|tool_call_start|>[tool(k="v")]<|tool_call_end|>`), and hybrid calls (`tool({...})`).
2. **Unambiguous Identifier Resolution (`resolve_tool_id`):** Resolves case drift, separator substitution (`orders_get_order` $\to$ `orders.get_order`), and bare suffixes (`refund_order` $\to$ `orders.refund_order`) **if and only if** the match is unique within the active frontier $F^*(S^*, W_k)$; ambiguous matches are always rejected.
3. **Safety-Stratified Argument Canonicalization:** Singleton-array wrapping (`[2500]` $\to$ `2500`) and relative workspace paths auto-recover cleanly; numeric clamping to $[\min, \max]$ is permitted **strictly** for optional parameters on `read_only` tools (e.g., `ttl_sec`, `limit`), whereas required parameters and mutating/financial tools (e.g., `orders.refund_order.amount_cents`) strictly reject out-of-range inputs.

---

## 7. Online Metric-Learning Alignment & OOV-IDF Dominance (`src/online_learning.rs`, v0.0.4)

To adapt to organization-specific jargon and confusable sibling margins without neural retraining or catastrophic forgetting, `OnlineToolAligner` maintains per-tool EMA query centroids $\mathbf{c}_t \in \mathbb{R}^{128}$, diagonal metric weights $\mathbf{w} \in [0.5, 2.5]^{128}$, and a precision-gated token-alias table $(w, t) \mapsto (\text{pos}, \text{neg})$:

1. **Weighted Mahalanobis-Diagonal Affinity:**
   $$s_{\text{online}}(q, t) = \frac{\langle \mathbf{w} \odot \mathbf{e}_q,\; \mathbf{c}_t \rangle}{\|\mathbf{w} \odot \mathbf{e}_q\|_2\,\|\mathbf{c}_t\|_2}$$
2. **Closed-Form Triplet Hinge Subgradient:** For each positive trace $(q, t^+)$ and hard negative $t^-$ violating $s_{\text{online}}(q, t^+) - s_{\text{online}}(q, t^-) < m$ ($m = 0.28$), $\mathbf{c}_{t^+}$ is pulled toward $\mathbf{e}_q$, $\mathbf{c}_{t^-}$ is repelled, and diagonal weights update via $w_d \leftarrow \text{clip}\big(w_d + \eta_w e_{q,d}(c_{t^+,d} - c_{t^-,d}),\; 0.5,\; 2.5\big)$.
3. **OOV-IDF Dominance (Round 9 Discovery):** Under max-normalized BM25, an out-of-vocabulary jargon token ($\text{df}(w) = 0$) contributes $0$ while any incidental in-vocabulary word saturates $\text{BM25}/\text{BM25}_{\max} = 1.0$. Any unique-tool learned alias for an OOV token with precision $\frac{\text{pos}}{\text{pos}+\text{neg}} \ge 0.80$ receives maximum-IDF equivalence ($\le 0.94$) alongside symmetric hard-negative suppression and learned Aspect Facility Location credit.
4. **Security Dominance Invariant:** Online alignment NEVER overrides symbolic `LogicEngine` preconditions, `PolicyEngine`, or `MCP-Guard`/`ETDI` quarantines, and returns exact `0.0` at cold start.

---

## 8. IFC Product-Lattice Propagation in Sandboxed `lattice.exec` (`src/codemode.rs`, v0.0.4)

Every variable binding `$v` inside the bounded `CodeModeVm` (no shell, no loops, hard `max_steps` / `max_output_bytes` / `max_wall_ms` caps) carries a pair `(JsonValue, SecurityLabel)`. When step $k$ calls tool $t$ with arguments referencing bindings $\{\$v_1, \dots, \$v_r\}$:

$$\ell_{\text{in}} = \ell_{\text{caller}} \otimes \bigotimes_{j=1}^{r} \ell(\$v_j) = \left(\max_j c_j,\; \min_j i_j\right)$$

The call is dispatched directly through `ToolLattice::execute_calls` under $\ell_{\text{in}}$:
- **Secret→Egress Blocked:** If any referenced `$v_j` carries `Confidentiality::Secret` and `external_egress(t)`, `IfcRuntime` rejects the pipeline before execution.
- **Untrusted→Verified Hijack Blocked:** If any referenced `$v_j` carries `Integrity::Untrusted` and `min_input_integrity(t) > Untrusted`, `IfcRuntime` rejects the pipeline before execution.
- **Output Label Inheritance:** Bound result `$out` receives $\ell_{\text{out}} = \ell_{\text{in}} \otimes (c_{\text{out}}(t), i_{\text{out}}(t))$.

---

## 9. Multi-Agent `MiniScope` Capability Meet & Cross-Agent Taint Conservation (`src/delegation.rs`, `src/security.rs`, v0.0.6)

### Capability Product-Lattice Meet ($P \sqcap R$)
Capabilities form the product lattice $\mathcal{L}_{\text{cap}} = (\mathcal{V}, \le) \times (\mathcal{D}, \le)$ where $\text{read} < \text{write} < \text{admin}$ and $d < *$ for every concrete domain $d$, augmented with explicit bottom sentinel $\bot = \text{"none:none"}$:

$$\text{meet}(v_1{:}d_1,\; v_2{:}d_2) = \begin{cases} \min(v_1, v_2){:}d & \text{if } d = d_1 = d_2 \text{ or } d_1 = * \text{ (taking } d_2\text{)} \text{ or } d_2 = * \text{ (taking } d_1\text{)} \\ \text{undefined} & \text{otherwise} \end{cases}$$

$$P \sqcap R = \begin{cases} \{\text{meet}(p, r) \mid p \in P, r \in R\} & \text{if non-empty} \\ \{\bot\} & \text{if } P \neq \emptyset \land R \neq \emptyset \land \text{disjoint} \end{cases}$$

**Monotonicity Theorem:** For every derived child capability $c \in P \sqcap R$, $\text{satisfies}(P, c) \land \text{satisfies}(R, c)$, and $\text{Rules}_{\text{child}} = \text{Rules}_{\text{parent}} \cup \text{Rules}_{\text{deny/ask}}$ frozen immediately against runtime widening.

### Cross-Agent IFC Taint Conservation & Verified Learning Merge-Back
Each `DelegatedAgent` maintains a monotonic watermark $\omega_k \in \mathcal{L}_C \times \mathcal{L}_I$ initialized to $\omega_0 = \ell_{\text{handoff}}$ and updated after every batch execution via $\omega_{k+1} = \omega_k \otimes \ell_{\text{batch}}$. On completion, the child payload is stored in the parent's `IfcRuntime` under opaque handle `$child_<role>_<N>` stamped with $\omega_{\text{final}}$. Furthermore, child `OnlineToolAligner` traces merge back into the parent **if and only if** $i(\omega_{\text{final}}) \ge \text{Verified}$, preventing untrusted subagents from poisoning parent retrieval weights.

---

## 10. Playbook-First Progressive Skill Disclosure (`src/skills.rs`, `src/goldilocks.rs`, v0.0.6)

Each verified `SKILL.md` playbook $m$ compiles to a zero-overhead L0 virtual tool $t_m = \text{skill}.\text{slug}(m)$ with `add_effects = ["skill:<slug>:loaded"]`. Three graph-theoretic rules ensure optimal 3-tier disclosure ($L0 \to L1 \to L2$):
1. **Playbook Prerequisite Dominance:** If $t_m \in \text{Prereqs}(g)$ for any feasible high-utility goal $g$ ($u(g) \ge 0.45 u_{\max}$) whose atomic bundle fits within $k_{\max}$, $t_m$ is suppressed as a standalone primary so $[t_m, g]$ leads and `ReadyFrontier` exposes $t_m$ while tracking $g$ in `locked_goal_ids`.
2. **Loaded-Skill Idempotence:** Once $\text{skill}{:}\text{slug}(m){:}\text{loaded} \in W_k$, both $u(t_m)$ and clause relevance $r_c(t_m)$ are damped by $0.15\times$ so the hydrated playbook retires cleanly in favor of the unlocked execution tool.
3. **Idle-Turn Skill Precision Guard:** On non-empty turns ($|S| \ge 1$), tangential non-prerequisite skills require direct relevance $r(q, t_m) \ge 0.52$, guaranteeing $0$ skill tokens on unrelated turns.

---

## 11. Tamper-Evident SHA-256 Hash-Chained Audit Log (`src/audit.rs`, v0.0.7)

Every security and telemetry record $e_k$ ($k \ge 1$) is serialized in canonical sorted-key JSON and bound to the full history via FIPS 180-4 SHA-256:

$$h_0 = 0^{64}, \qquad h_k = \text{SHA-256}\!\left(k \,\|\, \text{"|"} \,\|\, h_{k-1} \,\|\, \text{"|"} \,\|\, \text{canon\_json}(e_k)\right)$$

Because each $h_k$ commits to the sequence number, prior head $h_{k-1}$, and canonical event payload, any post-hoc edit, silent deletion, or reordering of any JSONL line breaks the invariant $h_k = \text{recompute}(e_k)$ in $O(N)$ verification time (`AuditLog::verify_chain()`).

---

## 12. Cryptographic Argument-Pinned Approvals & Write-Epoch Prefetch Coherence (`src/approval.rs`, `src/prefetch.rs`, v0.0.8)

1. **Single-Use Parameter-Pinned Approval Commitment:** For any `PolicyDecision::Ask` call $(t, \mathbf{a}_{\text{canon}})$, the pending ticket commits to $H_{\text{args}} = \text{SHA-256}(t \,\|\, \text{"|"} \,\|\, \text{canon\_json}(\mathbf{a}_{\text{canon}}))$. Verification succeeds **if and only if**:
   $$\text{status}(\text{ticket}) = \text{Approved} \;\land\; \text{SHA-256}(\text{tok}) = h_{\text{tok}} \;\land\; H_{\text{args}}^{\text{live}} = H_{\text{args}}^{\text{pinned}} \;\land\; \text{Policy}(t, \mathbf{a}) \neq \text{Deny}$$
   and atomically transitions $\text{Approved} \to \text{Consumed}$.
2. **Write-Epoch Cache Coherence:** Speculative cache entries store $(v, \varepsilon_{\text{snap}}, \tau)$ keyed by $H_{\text{args}}$. Any mutating execution ($\neg\text{read\_only}(t)$) increments global epoch $\varepsilon \leftarrow \varepsilon + 1$. Both in-flight speculative stores ($\varepsilon_{\text{snap}} = \varepsilon$) and reads ($\varepsilon_{\text{entry}} = \varepsilon \land \Delta\tau \le \tau_{\text{ttl}}$) enforce strict epoch equality, preventing stale reads and concurrent write-vs-prefetch ABA races in $O(1)$.
