//! Iteration 4b (Refined in Round 4): The Clause-Aware, Jevons-Invariant Goldilocks
//! Submodular Working-Set Optimizer.
//!
//! Solves the fundamental "too many vs. too low" paradox mathematically via:
//!   F(S) = sum_{t in S_primary} u(t)
//!        + beta        * C_FL(S | q)      [Submodular Clause + Aspect Facility Location]
//!        - gamma       * R(S)             [Pairwise sibling confusion / redundancy penalty]
//!        - delta       * H_excess(S)      [Information-theoretic decision entropy penalty]
//!        - lambda_card * |S_primary|      [Schema-invariant cognitive branching cost (kills Jevons Paradox!)]
//!        - lambda_pre  * |S_prereq|       [Discounted enabling cost for pulled prerequisites]
//!        - eta         * Cost(S) / B_tok  [Token budget pressure]
//!
//! Key Mathematical Innovations (Round 1 -> Round 4 empirical evolution):
//! 1. **Clause-Level Facility Location (`C_clause`):** Decomposes multi-step prompts into
//!    intent clauses `{c_1..c_m}` and maximizes `(1/m) sum_j max_{t in S} score(t | c_j)`
//!    — a canonical monotone submodular function with `(1 - 1/e)` greedy guarantee.
//!    On 1-clause queries, Tool #1 saturates `C_clause`, stopping cleanly at `|S| = 1`;
//!    on m-clause workflows, each uncovered clause grants an equal `1/m` boost!
//! 2. **Jevons-Invariant Cognitive Penalty (`lambda_cardinality`):** Decouples branching
//!    complexity from compact schema token savings.
//! 3. **Prerequisite-Aware Atomic Bundles:** Pulls missing Horn-clause prerequisites
//!    without additive utility inflation.
//! 4. **Per-Clause + Global Top-M Funnel + Lazy Logic + Incremental State:**
//!    Maintains sub-millisecond selection latency at N=500 and ~1.5ms at N=2,500 tools.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::ToolTransitionGraph;
use crate::index::{extract_intent_clauses, tokenize_query_terms, HybridToolIndex, SemanticEmbedder};
use crate::logic::{Feasibility, LogicEngine};
use crate::online_learning::OnlineToolAligner;
use crate::types::{ContextBudget, ToolDescriptor, WorldState};

/// Hyperparameters for the Round-4 Clause-Aware Jevons-Invariant Goldilocks objective.
#[derive(Debug, Clone, Copy)]
pub struct GoldilocksConfig {
    /// Weight on submodular Clause+Aspect Facility-Location Coverage `C_FL(S | q)`.
    pub beta_coverage: f64,
    /// Weight on pairwise sibling confusion `R(S)` (prevents TOO MANY duplicates).
    pub gamma_confusion: f64,
    /// Weight on excess decision entropy `H_excess(S)`.
    pub delta_entropy: f64,
    /// Schema-invariant cognitive branching penalty per primary tool (kills Jevons Paradox).
    pub lambda_cardinality: f64,
    /// Discounted cognitive cost per automatically chained prerequisite tool.
    pub lambda_prereq: f64,
    /// Weight on normalized token cost `Cost(S) / B_tok`.
    pub eta_token_tax: f64,
    /// Stability bonus for tools carried over from the previous turn's working set.
    pub mu_hysteresis: f64,
    /// Similarity threshold above which two tools are treated as confusable siblings.
    pub confusion_threshold: f64,
    /// Adaptive marginal-gain stopping threshold once `|S| >= min_tools`.
    pub stop_threshold: f64,
    /// Exponent `rho` in cost-normalized greedy score `Delta_F / cost^rho`.
    pub cost_exponent: f64,
    /// Softmax temperature for Shannon decision entropy over selected tools.
    pub entropy_temperature: f64,
    /// Minimum relevance floor for considering non-prerequisite candidates.
    pub min_relevance_floor: f64,
    /// Relative utility cliff: rejects weak tail noise unless it covers an uncovered clause.
    pub relative_utility_cliff: f64,
    /// Minimum utility required for a goal tool to pull a multi-hop prerequisite chain.
    pub prereq_chain_min_utility: f64,
    /// Size of fast Top-M candidate funnel evaluated by lazy Horn chaining and greedy loop.
    pub candidate_funnel_size: usize,
}

impl Default for GoldilocksConfig {
    fn default() -> Self {
        Self {
            beta_coverage: 2.30,
            gamma_confusion: 0.95,
            delta_entropy: 0.24,
            lambda_cardinality: 0.34,
            lambda_prereq: 0.05,
            eta_token_tax: 0.14,
            mu_hysteresis: 0.03,
            confusion_threshold: 0.38,
            stop_threshold: 0.08,
            cost_exponent: 0.18,
            entropy_temperature: 0.24,
            min_relevance_floor: 0.14,
            relative_utility_cliff: 0.30,
            prereq_chain_min_utility: 0.38,
            candidate_funnel_size: 28,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRole {
    /// High-utility tool directly addressing the user's intent.
    Primary,
    /// Automatically pulled in via Horn-clause backward chaining to satisfy a
    /// primary tool's missing preconditions.
    Prerequisite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Marginal objective gain dropped below `tau_stop` (natural Goldilocks optimum!).
    MarginalGainThreshold,
    /// Hit hard token budget `max_tool_tokens`.
    TokenBudget,
    /// Hit Goldilocks upper cardinality bound `max_tools`.
    CardinalityCap,
    /// All feasible candidates exhausted.
    CandidatesExhausted,
}

#[derive(Debug, Clone)]
pub struct SelectedTool {
    pub tool_id: String,
    pub role: ToolRole,
    pub base_utility: f64,
    pub marginal_gain: f64,
    pub estimated_tokens: usize,
    pub feasibility: Feasibility,
}

#[derive(Debug, Clone)]
pub struct SelectionMetrics {
    pub total_selected: usize,
    pub primary_count: usize,
    pub prerequisite_count: usize,
    pub blocked_by_logic: usize,
    pub total_compact_tokens: usize,
    pub total_verbose_tokens: usize,
    pub intent_coverage: f64,
    pub sibling_confusion: f64,
    pub shannon_entropy_nats: f64,
    pub signal_to_noise_ratio: f64,
    pub objective_value: f64,
    pub stop_reason: StopReason,
}

/// Dynamic state-gated projection of a full Goldilocks working set `S*` onto
/// the current `WorldState` execution frontier `F*(S*, W)`.
///
/// Structurally prevents any SLM or LLM from invoking a dependent tool out of
/// order before its Horn-clause prerequisites complete, and prunes already-
/// completed prerequisite tools once their required predicates hold in `W`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadyFrontier {
    /// Tools whose preconditions hold right now and that still have work to do.
    pub ready_tool_ids: Vec<String>,
    /// Dependent tools in `S*` currently locked on unsatisfied preconditions
    /// (they unlock automatically as `WorldState` advances).
    pub locked_goal_ids: Vec<String>,
    /// Prerequisite tools in `S*` whose enabling effects are already satisfied in `W`.
    pub completed_prereq_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct WorkingSetPlan {
    pub selected: Vec<SelectedTool>,
    /// Topological execution hints for multi-hop prerequisite chains.
    pub execution_chains: Vec<Vec<String>>,
    pub metrics: SelectionMetrics,
}

impl WorkingSetPlan {
    pub fn tool_ids(&self) -> Vec<&str> {
        self.selected.iter().map(|s| s.tool_id.as_str()).collect()
    }

    /// Computes the executable Ready Frontier `F*(S*, W)` for the current `WorldState`.
    pub fn ready_frontier(
        &self,
        descriptors: &BTreeMap<&str, &ToolDescriptor>,
        world: &WorldState,
    ) -> ReadyFrontier {
        let mut ready_tool_ids = Vec::new();
        let mut locked_goal_ids = Vec::new();
        let mut completed_prereq_ids = Vec::new();
        let mut fallback_ready = Vec::new();

        for sel in &self.selected {
            let Some(&desc) = descriptors.get(sel.tool_id.as_str()) else {
                ready_tool_ids.push(sel.tool_id.clone());
                continue;
            };

            let is_ready = desc.preconditions.iter().all(|p| world.has(p));
            if !is_ready {
                locked_goal_ids.push(sel.tool_id.clone());
                continue;
            }

            fallback_ready.push(sel.tool_id.clone());
            let is_satisfied_prereq = sel.role == ToolRole::Prerequisite
                && !desc.add_effects.is_empty()
                && desc.add_effects.iter().all(|e| world.has(e));

            if is_satisfied_prereq {
                completed_prereq_ids.push(sel.tool_id.clone());
            } else {
                ready_tool_ids.push(sel.tool_id.clone());
            }
        }

        if ready_tool_ids.is_empty() && !fallback_ready.is_empty() {
            ready_tool_ids = fallback_ready;
            completed_prereq_ids.clear();
        }

        ReadyFrontier {
            ready_tool_ids,
            locked_goal_ids,
            completed_prereq_ids,
        }
    }
}

/// Core mathematical solver implementing Round-4 Clause-Aware Goldilocks optimization.
#[derive(Debug, Clone, Default)]
pub struct GoldilocksOptimizer {
    pub config: GoldilocksConfig,
    pub logic: LogicEngine,
}

struct BundleCandidate {
    primary_id: String,
    bundle: Vec<String>,
    delta_f: f64,
    greedy_score: f64,
    delta_clause_sum: f64,
    delta_aspect_w: f64,
    delta_confusion: f64,
    bundle_tokens: usize,
}

impl GoldilocksOptimizer {
    pub fn new(config: GoldilocksConfig, logic: LogicEngine) -> Self {
        Self { config, logic }
    }

    /// Selects the mathematically optimal working set `S*` for `(query, world, budget)`.
    #[allow(clippy::too_many_arguments)]
    pub fn select<F>(
        &self,
        query: &str,
        tools: &[&ToolDescriptor],
        index: &HybridToolIndex,
        embedder: &dyn SemanticEmbedder,
        graph: &ToolTransitionGraph,
        world: &WorldState,
        budget: ContextBudget,
        prev_tool: Option<&str>,
        prev_working_set: &BTreeSet<String>,
        token_cost_fn: F,
    ) -> WorkingSetPlan
    where
        F: Fn(&ToolDescriptor) -> usize,
    {
        self.select_with_aligner(
            query,
            tools,
            index,
            embedder,
            graph,
            world,
            budget,
            prev_tool,
            prev_working_set,
            None,
            token_cost_fn,
        )
    }

    /// Selects `S*` incorporating optional online metric-learning & alias alignment
    /// (`OnlineToolAligner`). When `aligner` is `None` or empty, output is identical
    /// to cold-start `select`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_with_aligner<F>(
        &self,
        query: &str,
        tools: &[&ToolDescriptor],
        index: &HybridToolIndex,
        embedder: &dyn SemanticEmbedder,
        graph: &ToolTransitionGraph,
        world: &WorldState,
        budget: ContextBudget,
        prev_tool: Option<&str>,
        prev_working_set: &BTreeSet<String>,
        aligner: Option<&OnlineToolAligner>,
        token_cost_fn: F,
    ) -> WorkingSetPlan
    where
        F: Fn(&ToolDescriptor) -> usize,
    {
        let by_id: BTreeMap<&str, &ToolDescriptor> =
            tools.iter().map(|t| (t.id.as_str(), *t)).collect();

        let clauses = extract_intent_clauses(query);

        // Step 1: Fast Top-M candidate funnel combining global query + per-clause leaders
        // (guarantees short sub-clauses in multi-step prompts are never starved!).
        let top_scored =
            index.score_top_candidates(query, embedder, self.config.candidate_funnel_size);
        let mut rel_map: BTreeMap<String, f64> = BTreeMap::new();
        let mut funnel_ids: Vec<String> = Vec::with_capacity(self.config.candidate_funnel_size + 12);
        let mut funnel_set: BTreeSet<String> = BTreeSet::new();

        for item in &top_scored {
            if by_id.contains_key(item.tool_id.as_str()) {
                rel_map.insert(item.tool_id.clone(), item.final_score);
                if funnel_set.insert(item.tool_id.clone()) {
                    funnel_ids.push(item.tool_id.clone());
                }
            }
        }

        if clauses.len() > 1 {
            for clause in &clauses {
                for item in index.score_top_candidates(clause, embedder, 4) {
                    if by_id.contains_key(item.tool_id.as_str()) {
                        let e = rel_map.entry(item.tool_id.clone()).or_insert(0.0);
                        // Preserve strong clause-level match signal when multi-clause prompt dilutes global BM25.
                        *e = (*e).max(item.final_score * 0.78);
                        if funnel_set.insert(item.tool_id.clone()) {
                            funnel_ids.push(item.tool_id.clone());
                        }
                    }
                }
            }
        }

        if let Some(prev) = prev_tool {
            for (succ_id, prior) in graph.top_successors(prev, 4) {
                if prior >= 0.25
                    && by_id.contains_key(succ_id.as_str())
                    && funnel_set.insert(succ_id.clone())
                {
                    rel_map.entry(succ_id.clone()).or_insert(0.0);
                    funnel_ids.push(succ_id);
                }
            }
        }

        // Step 1b: Online Metric-Learning & Alias Alignment (`OnlineToolAligner`, v0.0.4).
        // Seeds zero-BM25-overlap learned jargon tools into the funnel and refines margins.
        let active_aligner = aligner.filter(|a| !a.is_empty());
        if let Some(al) = active_aligner {
            let q_terms = tokenize_query_terms(query);
            let q_vec = embedder.embed(&q_terms.join(" "));
            for (aligned_id, _boost) in al.top_aligned_candidates(&q_terms, &q_vec, 6) {
                if by_id.contains_key(aligned_id.as_str()) && funnel_set.insert(aligned_id.clone()) {
                    rel_map.entry(aligned_id.clone()).or_insert(0.0);
                    funnel_ids.push(aligned_id);
                }
            }
            for id in &funnel_ids {
                let boost = al.alignment_boost_with_oov(&q_terms, &q_vec, id, |t| {
                    index.doc_freq(t) == 0
                });
                if boost.abs() > 1e-6 {
                    let entry = rel_map.entry(id.clone()).or_insert(0.0);
                    *entry = (*entry + boost).clamp(0.0, 1.0);
                }
            }
        }

        // Step 2: Lazy Horn-clause feasibility evaluation strictly over the Top-M funnel.
        let funnel_refs: Vec<&str> = funnel_ids.iter().map(String::as_str).collect();
        let feasibility_map = self.logic.evaluate_targets(tools, &funnel_refs, world);
        let blocked_by_logic = feasibility_map
            .values()
            .filter(|f| !f.is_feasible())
            .count();

        let mut token_costs: BTreeMap<String, usize> = BTreeMap::new();
        let mut verbose_costs: BTreeMap<String, usize> = BTreeMap::new();
        let mut ensure_cost = |id: &str| {
            if !token_costs.contains_key(id) {
                if let Some(&desc) = by_id.get(id) {
                    token_costs.insert(id.to_string(), token_cost_fn(desc).max(1));
                    let vtok = index
                        .verbose_tokens(id)
                        .unwrap_or_else(|| desc.verbose_json_tokens());
                    verbose_costs.insert(id.to_string(), vtok);
                }
            }
        };

        let mut base_utility: BTreeMap<String, f64> = BTreeMap::new();
        let mut max_utility = 0.0f64;

        for id in &funnel_ids {
            let feas = feasibility_map
                .get(id)
                .cloned()
                .unwrap_or(Feasibility::Ready);
            if !feas.is_feasible() {
                continue;
            }
            ensure_cost(id);
            for pre in feas.prerequisites() {
                ensure_cost(pre);
            }

            let rel = *rel_map.get(id).unwrap_or(&0.0);
            let trans = graph.transition_prior(prev_tool, id);
            let health = graph.health_score(id);
            let depth_factor = 0.96f64.powi(feas.depth() as i32);
            let hyst = if prev_working_set.contains(id) && rel >= self.config.min_relevance_floor {
                self.config.mu_hysteresis
            } else {
                0.0
            };

            // Loaded-Skill Idempotence (`v0.0.6`): once a virtual `skill.*` playbook's
            // `skill:<slug>:loaded` effect is already present in `WorldState`, dampen its
            // utility so it does not shadow the downstream execution tool it just unlocked.
            let skill_loaded_factor = by_id
                .get(id.as_str())
                .map(|desc| {
                    if desc.namespace == "skill"
                        && !desc.add_effects.is_empty()
                        && desc.add_effects.iter().all(|e| world.has(e))
                    {
                        0.15
                    } else {
                        1.0
                    }
                })
                .unwrap_or(1.0);

            let u =
                health * depth_factor * skill_loaded_factor * (0.86 * rel + 0.14 * trans + hyst);
            if u > max_utility {
                max_utility = u;
            }
            base_utility.insert(id.clone(), u);
        }

        // Playbook Prerequisite Dominance (`v0.0.6`): if a virtual `skill.*` tool is already
        // a Horn-clause prerequisite of a high-utility reachable goal tool (and the atomic
        // `[skill, goal]` bundle fits within `budget.max_tools`), suppress the skill as a
        // standalone primary so the atomic bundle leads and `ReadyFrontier` surfaces the
        // skill as ready while tracking the gated goal in `locked_goal_ids`.
        let mut subsumed_skill_prereqs: BTreeSet<String> = BTreeSet::new();
        let mut loaded_skills: BTreeSet<String> = BTreeSet::new();
        for (id, desc) in &by_id {
            if desc.namespace == "skill"
                && !desc.add_effects.is_empty()
                && desc.add_effects.iter().all(|e| world.has(e))
            {
                loaded_skills.insert((*id).to_string());
            }
        }
        for (goal_id, &u) in &base_utility {
            if u >= 0.45 * max_utility
                && by_id
                    .get(goal_id.as_str())
                    .map(|d| d.namespace != "skill")
                    .unwrap_or(false)
            {
                if let Some(feas) = feasibility_map.get(goal_id) {
                    if !feas.prerequisites().is_empty()
                        && feas.prerequisites().len() < budget.max_tools
                    {
                        for pre in feas.prerequisites() {
                            if by_id
                                .get(pre.as_str())
                                .map(|d| d.namespace == "skill")
                                .unwrap_or(false)
                            {
                                subsumed_skill_prereqs.insert(pre.clone());
                            }
                        }
                    }
                }
            }
        }
        for pre_skill in &subsumed_skill_prereqs {
            base_utility.remove(pre_skill);
        }

        let mut candidates: Vec<String> = base_utility
            .iter()
            .filter(|(id, &u)| {
                let rel = *rel_map.get(*id).unwrap_or(&0.0);
                let trans = graph.transition_prior(prev_tool, id);
                u > 0.0 && (rel >= self.config.min_relevance_floor || trans >= 0.25)
            })
            .map(|(id, _)| id.clone())
            .collect();

        if candidates.len() < budget.min_tools {
            let mut all_feas: Vec<(String, f64)> =
                base_utility.iter().map(|(id, &u)| (id.clone(), u)).collect();
            all_feas.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (id, _) in all_feas.into_iter().take(budget.min_tools * 2) {
                if !candidates.contains(&id) {
                    candidates.push(id);
                }
            }
        }

        // Precompute Submodular Clause-Level Facility-Location matrix `clause_scores[j][tool_id]`
        // and word-aspect coverage vectors over our tiny feasible funnel (O(|clauses| * M)).
        let active_pool: Vec<String> = token_costs.keys().cloned().collect();
        let feasible_pool: Vec<String> = active_pool
            .iter()
            .filter(|id| {
                feasibility_map
                    .get(*id)
                    .map(Feasibility::is_feasible)
                    .unwrap_or(true)
            })
            .cloned()
            .collect();

        let clause_maps: Vec<BTreeMap<String, f64>> = clauses
            .iter()
            .map(|c| {
                let mut cmap = index.score_clause_subset(c, &feasible_pool, embedder);
                if let Some(al) = active_aligner {
                    let c_terms = tokenize_query_terms(c);
                    let c_vec = embedder.embed(&c_terms.join(" "));
                    for id in &feasible_pool {
                        let boost = al.alignment_boost_with_oov(&c_terms, &c_vec, id, |t| {
                            index.doc_freq(t) == 0
                        });
                        if boost.abs() > 1e-6 {
                            let e = cmap.entry(id.clone()).or_insert(0.0);
                            *e = (*e + boost).clamp(0.0, 1.0);
                        }
                    }
                }
                for loaded_id in &loaded_skills {
                    if let Some(sc) = cmap.get_mut(loaded_id) {
                        *sc *= 0.15;
                    }
                }
                cmap
            })
            .collect();

        let aspects = index.extract_query_aspects(query);
        let total_aspect_weight: f64 = aspects.iter().map(|(_, w)| *w).sum::<f64>().max(1e-9);
        let mut aspect_cov_cache: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for id in &active_pool {
            let vec: Vec<f64> = aspects
                .iter()
                .map(|(a, _)| {
                    let base_cov = index.aspect_coverage(id, a);
                    if let Some(al) = active_aligner {
                        base_cov.max(al.aspect_alias_coverage(a, id))
                    } else {
                        base_cov
                    }
                })
                .collect();
            aspect_cov_cache.insert(id.clone(), vec);
        }

        // Pairwise sibling confusion excess cache.
        let mut sim_cache: BTreeMap<(String, String), f64> = BTreeMap::new();
        for i in 0..active_pool.len() {
            for j in (i + 1)..active_pool.len() {
                let sim = index.tool_similarity(&active_pool[i], &active_pool[j]);
                if sim > self.config.confusion_threshold {
                    let excess = sim - self.config.confusion_threshold;
                    sim_cache.insert((active_pool[i].clone(), active_pool[j].clone()), excess);
                    sim_cache.insert((active_pool[j].clone(), active_pool[i].clone()), excess);
                }
            }
        }

        // Step 3: Incremental Cost-Normalized Submodular Greedy with Clause Facility Location.
        let mut selected_ids: Vec<String> = Vec::new();
        let mut selected_set: BTreeSet<String> = BTreeSet::new();
        let mut roles: BTreeMap<String, ToolRole> = BTreeMap::new();
        let mut marginal_gains: BTreeMap<String, f64> = BTreeMap::new();
        let mut execution_chains: Vec<Vec<String>> = Vec::new();

        let n_clauses = clause_maps.len().max(1) as f64;
        let mut best_clause_cov = vec![0.0f64; clause_maps.len()];
        let mut best_aspect_cov = vec![0.0f64; aspects.len()];
        let mut current_clause_sum = 0.0f64;
        let mut current_aspect_weighted = 0.0f64;
        let mut current_primary_utility = 0.0f64;
        let mut current_primary_count = 0usize;
        let mut current_prereq_count = 0usize;
        let mut current_confusion = 0.0f64;
        let mut used_tokens = 0usize;
        let mut current_obj = 0.0f64;
        let stop_reason;

        loop {
            if selected_ids.len() >= budget.max_tools {
                stop_reason = StopReason::CardinalityCap;
                break;
            }

            let mut best_bundle: Option<BundleCandidate> = None;
            let mut saw_budget_blocked = false;

            for cand_id in &candidates {
                if selected_set.contains(cand_id) {
                    continue;
                }
                let Some(feas) = feasibility_map.get(cand_id) else {
                    continue;
                };
                let primary_u = *base_utility.get(cand_id).unwrap_or(&0.0);

                let mut prereqs_to_add: Vec<String> = Vec::new();
                for pre in feas.prerequisites() {
                    if !selected_set.contains(pre) && !prereqs_to_add.contains(pre) {
                        prereqs_to_add.push(pre.clone());
                    }
                }

                // Idle-Turn Skill Precision Guard (`v0.0.6`): do not attach a tangential
                // `skill.*` playbook onto an already-satisfied non-skill turn unless the
                // skill has strong direct relevance (`rel >= 0.52`).
                if !selected_ids.is_empty()
                    && by_id
                        .get(cand_id.as_str())
                        .map(|d| d.namespace == "skill")
                        .unwrap_or(false)
                    && *rel_map.get(cand_id).unwrap_or(&0.0) < 0.52
                {
                    continue;
                }

                // Multi-hop prerequisite gate: only pull a multi-tool chain for a high-utility goal tool.
                if !prereqs_to_add.is_empty()
                    && !selected_ids.is_empty()
                    && primary_u < self.config.prereq_chain_min_utility.max(0.45 * max_utility)
                {
                    continue;
                }

                let mut bundle = prereqs_to_add;
                bundle.push(cand_id.clone());

                let bundle_tokens: usize = bundle
                    .iter()
                    .map(|id| *token_costs.get(id).unwrap_or(&40))
                    .sum();

                if selected_ids.len() + bundle.len() > budget.max_tools {
                    continue;
                }
                if used_tokens + bundle_tokens > budget.max_tool_tokens {
                    saw_budget_blocked = true;
                    continue;
                }

                // 1. Incremental Clause-Level Facility-Location gain (0.78 weight).
                let mut delta_clause_sum = 0.0f64;
                for (c_idx, cmap) in clause_maps.iter().enumerate() {
                    let prev_c = best_clause_cov[c_idx];
                    let mut new_c = prev_c;
                    for b_id in &bundle {
                        if let Some(&sc) = cmap.get(b_id) {
                            if sc > new_c {
                                new_c = sc;
                            }
                        }
                    }
                    if new_c > prev_c {
                        delta_clause_sum += new_c - prev_c;
                    }
                }
                let delta_clause_cov = delta_clause_sum / n_clauses;

                // 2. Incremental Word-Aspect Facility-Location gain (0.22 weight).
                let mut delta_aspect_w = 0.0f64;
                for (a_idx, (_, w)) in aspects.iter().enumerate() {
                    let prev_a = best_aspect_cov[a_idx];
                    let mut new_a = prev_a;
                    for b_id in &bundle {
                        if let Some(cv) = aspect_cov_cache.get(b_id) {
                            if cv[a_idx] > new_a {
                                new_a = cv[a_idx];
                            }
                        }
                    }
                    if new_a > prev_a {
                        delta_aspect_w += *w * (new_a - prev_a);
                    }
                }

                // On single-clause queries (n_clauses == 1), once Clause 1 is already saturated
                // (best_clause_cov[0] >= 0.72), block redundant single-clause extras unless they
                // raise clause coverage substantially!
                if clause_maps.len() == 1
                    && selected_ids.len() >= budget.min_tools
                    && best_clause_cov[0] >= 0.72
                    && delta_clause_cov < 0.12
                {
                    continue;
                }

                // Relative Utility Cliff Gate.
                if selected_ids.len() >= budget.min_tools
                    && primary_u < max_utility * self.config.relative_utility_cliff
                    && delta_clause_cov < 0.08
                {
                    continue;
                }

                // Incremental pairwise sibling confusion delta.
                let mut delta_confusion = 0.0f64;
                for b_id in &bundle {
                    for s_id in &selected_ids {
                        if let Some(&exc) = sim_cache.get(&(b_id.clone(), s_id.clone())) {
                            delta_confusion += exc;
                        }
                    }
                }
                for i in 0..bundle.len() {
                    for j in (i + 1)..bundle.len() {
                        if let Some(&exc) = sim_cache.get(&(bundle[i].clone(), bundle[j].clone())) {
                            delta_confusion += exc;
                        }
                    }
                }

                // Shannon decision entropy on trial set.
                let mut trial_ids = selected_ids.clone();
                trial_ids.extend(bundle.iter().cloned());
                let trial_entropy = shannon_decision_entropy(
                    &trial_ids,
                    &base_utility,
                    self.config.entropy_temperature,
                );
                let excess_entropy = (trial_entropy - 1.25).max(0.0);

                // Blended submodular Facility-Location Coverage: 78% Clause + 22% Aspect.
                let new_clause_cov = (current_clause_sum + delta_clause_sum) / n_clauses;
                let new_aspect_cov =
                    (current_aspect_weighted + delta_aspect_w) / total_aspect_weight;
                let new_blended_cov = 0.78 * new_clause_cov + 0.22 * new_aspect_cov;

                let new_primary_utility = current_primary_utility + primary_u;
                let new_confusion = current_confusion + delta_confusion;
                let new_primary_count = current_primary_count + 1;
                let new_prereq_count = current_prereq_count + (bundle.len() - 1);
                let new_tokens = used_tokens + bundle_tokens;
                let token_ratio = (new_tokens as f64) / (budget.max_tool_tokens.max(1) as f64);

                let trial_obj = new_primary_utility
                    + self.config.beta_coverage * new_blended_cov
                    - self.config.gamma_confusion * new_confusion
                    - self.config.delta_entropy * excess_entropy
                    - self.config.lambda_cardinality * (new_primary_count as f64)
                    - self.config.lambda_prereq * (new_prereq_count as f64)
                    - self.config.eta_token_tax * token_ratio;

                let delta_f = trial_obj - current_obj;
                // Leskovec (2007) budgeted submodular optimization safeguard:
                // Never divide Step-1 primary goal anchor by bundle size/cost, otherwise a
                // cheap 1-tool prerequisite singleton can beat the user's actual multi-hop goal!
                let greedy_score = if selected_ids.is_empty() {
                    delta_f
                } else {
                    let norm_cost = ((bundle_tokens as f64) / 50.0).max(0.5);
                    delta_f / norm_cost.powf(self.config.cost_exponent)
                };

                let is_better = match &best_bundle {
                    None => true,
                    Some(best) => greedy_score > best.greedy_score,
                };
                if is_better {
                    best_bundle = Some(BundleCandidate {
                        primary_id: cand_id.clone(),
                        bundle,
                        delta_f,
                        greedy_score,
                        delta_clause_sum,
                        delta_aspect_w,
                        delta_confusion,
                        bundle_tokens,
                    });
                }
            }

            let Some(BundleCandidate {
                primary_id,
                bundle,
                delta_f,
                delta_clause_sum: delta_clause_s,
                delta_aspect_w,
                delta_confusion: delta_conf,
                bundle_tokens,
                ..
            }) = best_bundle
            else {
                stop_reason = if saw_budget_blocked {
                    StopReason::TokenBudget
                } else {
                    StopReason::CandidatesExhausted
                };
                break;
            };

            if selected_ids.len() >= budget.min_tools && delta_f <= self.config.stop_threshold {
                stop_reason = StopReason::MarginalGainThreshold;
                break;
            }

            if let Some(Feasibility::Reachable {
                prerequisite_chain, ..
            }) = feasibility_map.get(&primary_id)
            {
                let mut full_chain = prerequisite_chain.clone();
                full_chain.push(primary_id.clone());
                if !execution_chains.contains(&full_chain) {
                    execution_chains.push(full_chain);
                }
            }

            for (c_idx, cmap) in clause_maps.iter().enumerate() {
                let mut new_c = best_clause_cov[c_idx];
                for b_id in &bundle {
                    if let Some(&sc) = cmap.get(b_id) {
                        if sc > new_c {
                            new_c = sc;
                        }
                    }
                }
                best_clause_cov[c_idx] = new_c;
            }
            for a_idx in 0..aspects.len() {
                let mut new_a = best_aspect_cov[a_idx];
                for b_id in &bundle {
                    if let Some(cv) = aspect_cov_cache.get(b_id) {
                        if cv[a_idx] > new_a {
                            new_a = cv[a_idx];
                        }
                    }
                }
                best_aspect_cov[a_idx] = new_a;
            }

            let primary_u = *base_utility.get(&primary_id).unwrap_or(&0.0);
            current_primary_utility += primary_u;
            current_primary_count += 1;
            current_prereq_count += bundle.len() - 1;
            current_clause_sum += delta_clause_s;
            current_aspect_weighted += delta_aspect_w;
            current_confusion += delta_conf;
            used_tokens += bundle_tokens;
            current_obj += delta_f;

            for id in bundle {
                let role = if id == primary_id {
                    ToolRole::Primary
                } else {
                    ToolRole::Prerequisite
                };
                selected_set.insert(id.clone());
                selected_ids.push(id.clone());
                roles.insert(id.clone(), role);
                marginal_gains.insert(id, delta_f);
            }
        }

        let mut selected = Vec::with_capacity(selected_ids.len());
        let mut total_verbose_tokens = 0usize;

        for id in &selected_ids {
            let role = roles.get(id).copied().unwrap_or(ToolRole::Primary);
            let verbose_tok = *verbose_costs.get(id).unwrap_or(&0);
            total_verbose_tokens += verbose_tok;

            selected.push(SelectedTool {
                tool_id: id.clone(),
                role,
                base_utility: *base_utility.get(id).unwrap_or(&0.0),
                marginal_gain: *marginal_gains.get(id).unwrap_or(&0.0),
                estimated_tokens: *token_costs.get(id).unwrap_or(&0),
                feasibility: feasibility_map
                    .get(id)
                    .cloned()
                    .unwrap_or(Feasibility::Ready),
            });
        }

        let final_entropy = shannon_decision_entropy(
            &selected_ids,
            &base_utility,
            self.config.entropy_temperature,
        );
        let snr = compute_snr(&selected_ids, &base_utility);
        let final_cov = 0.78 * (current_clause_sum / n_clauses)
            + 0.22 * (current_aspect_weighted / total_aspect_weight);

        WorkingSetPlan {
            selected,
            execution_chains,
            metrics: SelectionMetrics {
                total_selected: selected_ids.len(),
                primary_count: current_primary_count,
                prerequisite_count: current_prereq_count,
                blocked_by_logic,
                total_compact_tokens: used_tokens,
                total_verbose_tokens,
                intent_coverage: final_cov,
                sibling_confusion: current_confusion,
                shannon_entropy_nats: final_entropy,
                signal_to_noise_ratio: snr,
                objective_value: current_obj,
                stop_reason,
            },
        }
    }
}

/// Computes Shannon entropy `H(p) = -sum p_i ln(p_i)` over softmax-normalized
/// tool utilities in `[0, 1]`. Higher entropy = flatter attention / harder choice.
pub fn shannon_decision_entropy(
    ids: &[String],
    utilities: &BTreeMap<String, f64>,
    temperature: f64,
) -> f64 {
    if ids.len() <= 1 {
        return 0.0;
    }
    let temp = temperature.max(0.05);
    let max_u = ids
        .iter()
        .map(|id| *utilities.get(id).unwrap_or(&0.0))
        .fold(f64::NEG_INFINITY, f64::max);

    let exps: Vec<f64> = ids
        .iter()
        .map(|id| ((*utilities.get(id).unwrap_or(&0.0) - max_u) / temp).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 1e-12 {
        return (ids.len() as f64).ln();
    }

    let mut h = 0.0f64;
    for e in exps {
        let p = e / sum;
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    h
}

fn compute_snr(ids: &[String], utilities: &BTreeMap<String, f64>) -> f64 {
    if ids.is_empty() {
        return 0.0;
    }
    let mut vals: Vec<f64> = ids
        .iter()
        .map(|id| *utilities.get(id).unwrap_or(&0.0))
        .collect();
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let signal = vals[0];
    let noise: f64 = vals.iter().skip(1).copied().sum::<f64>();
    if noise <= 1e-6 {
        signal * 10.0
    } else {
        signal / (noise / (vals.len().saturating_sub(1).max(1) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{FieldWeights, SubwordHashEmbedder};
    use crate::types::{ParamSpec, ParamType, ToolAnnotations, ToolSource};

    fn mk(ns: &str, name: &str, desc: &str) -> ToolDescriptor {
        ToolDescriptor::new(
            ns,
            name,
            "1.0.0",
            desc,
            vec![ParamSpec::required("q", ParamType::Str, "input")],
            "Out",
            ToolAnnotations::read_only_local(),
            ToolSource::Mcp {
                server: ns.to_string(),
            },
        )
    }

    #[test]
    fn stops_naturally_small_for_simple_query_and_expands_for_multi_domain() {
        let t_weather = mk("weather", "forecast", "Get weather temperature forecast for city");
        let t_weather_dup = mk(
            "meteo",
            "forecast",
            "Get weather temperature forecast for city location",
        );
        let t_fs_read = mk("fs", "read_file", "Read local file contents from workspace");
        let t_git_diff = mk("git", "diff", "Show git diff of modified repository code");
        let t_test = mk("shell", "run_tests", "Execute unit test suite cargo pytest");
        let t_pr = mk("github", "create_pr", "Open pull request on GitHub repository");
        let t_slack = mk("slack", "post_message", "Send notification message to Slack channel");
        let t_email = mk("mail", "send_email", "Send external SMTP email message");

        let tools = vec![
            &t_weather,
            &t_weather_dup,
            &t_fs_read,
            &t_git_diff,
            &t_test,
            &t_pr,
            &t_slack,
            &t_email,
        ];
        let embedder = SubwordHashEmbedder;
        let idx = HybridToolIndex::build(&tools, &embedder, FieldWeights::default());
        let graph = ToolTransitionGraph::new();
        let world = WorldState::new();
        let opt = GoldilocksOptimizer::default();
        let budget = ContextBudget::slm_8k();
        let empty = BTreeSet::new();

        let simple = opt.select(
            "check weather temperature forecast for Tokyo",
            &tools,
            &idx,
            &embedder,
            &graph,
            &world,
            budget,
            None,
            &empty,
            |_| 35,
        );

        let complex = opt.select(
            "read file, inspect git diff, run unit test suite, open github pull request, and notify slack channel",
            &tools,
            &idx,
            &embedder,
            &graph,
            &world,
            budget,
            None,
            &empty,
            |_| 35,
        );

        assert!(
            simple.selected.len() == 1,
            "simple 1-clause query should stop sharply at 1 tool, got {}: {:?}",
            simple.selected.len(),
            simple.tool_ids()
        );
        assert!(
            complex.selected.len() >= 4 && complex.selected.len() > simple.selected.len(),
            "complex multi-clause query should expand cleanly, got {}: {:?}",
            complex.selected.len(),
            complex.tool_ids()
        );
    }

    #[test]
    fn ready_frontier_gates_dependent_goal_until_prerequisites_complete() {
        let t_ci = mk("ci", "verify_pipeline", "Verify CI workflow green")
            .with_preconditions(&["env:network"])
            .with_effects(&["ci:green_build"], &[]);
        let t_vault = mk("vault", "unlock_signing_key", "Unlock HSM hardware signing key")
            .with_preconditions(&["env:network"])
            .with_effects(&["sec:signing_key_unlocked"], &[]);
        let t_pub = mk(
            "docs",
            "publish_release_notes",
            "Publish signed release notes to customer portal",
        )
        .with_preconditions(&["ci:green_build", "sec:signing_key_unlocked"]);

        let tools = vec![&t_ci, &t_vault, &t_pub];
        let by_id: BTreeMap<&str, &ToolDescriptor> =
            tools.iter().map(|t| (t.id.as_str(), *t)).collect();
        let embedder = SubwordHashEmbedder;
        let idx = HybridToolIndex::build(&tools, &embedder, FieldWeights::default());
        let graph = ToolTransitionGraph::new();
        let opt = GoldilocksOptimizer::default();
        let mut world = WorldState::new().with_predicates(&["env:network"]);

        let plan = opt.select(
            "publish signed release notes to customer portal",
            &tools,
            &idx,
            &embedder,
            &graph,
            &world,
            ContextBudget::slm_8k(),
            None,
            &BTreeSet::new(),
            |_| 35,
        );

        // Turn 1: Only the two prerequisites are ready; dependent goal is locked.
        let f1 = plan.ready_frontier(&by_id, &world);
        assert_eq!(f1.locked_goal_ids, vec!["docs.publish_release_notes"]);
        assert!(f1.ready_tool_ids.contains(&"ci.verify_pipeline".to_string()));
        assert!(f1.ready_tool_ids.contains(&"vault.unlock_signing_key".to_string()));
        assert!(!f1.ready_tool_ids.contains(&"docs.publish_release_notes".to_string()));

        // Turn 2: After ci.verify_pipeline succeeds, it is pruned and only vault remains ready.
        world.apply_effects(&t_ci.add_effects, &t_ci.del_effects);
        let f2 = plan.ready_frontier(&by_id, &world);
        assert_eq!(f2.ready_tool_ids, vec!["vault.unlock_signing_key"]);
        assert_eq!(f2.completed_prereq_ids, vec!["ci.verify_pipeline"]);
        assert_eq!(f2.locked_goal_ids, vec!["docs.publish_release_notes"]);

        // Turn 3: After vault succeeds, both prereqs are pruned and docs.publish_release_notes unlocks!
        world.apply_effects(&t_vault.add_effects, &t_vault.del_effects);
        let f3 = plan.ready_frontier(&by_id, &world);
        assert_eq!(f3.ready_tool_ids, vec!["docs.publish_release_notes"]);
        assert!(f3.locked_goal_ids.is_empty());
        assert_eq!(f3.completed_prereq_ids.len(), 2);
    }
}
