//! Unified `ToolLattice` Harness Facade.
//!
//! Composes all 6 mathematical & systems layers into one embeddable Rust API
//! that treats SLMs and LLMs identically through a single principled pipeline:
//!   Register (+ MCP-Guard Scan + ETDI SHA-256 Pin)
//!     -> Plan Working Set (Logic Lattice + Hybrid Index + Markov Graph + Goldilocks Optimizer)
//!     -> Project Wire Surface (Plane-0 KV-Cache Commitment + Plane-1 TSCG Delta + surfaceOp)
//!     -> Execute Safely (Canonicalize + Monotonic Policy + IFC Taint/Handles + RwLock Scheduler)
//!     -> Record Outcome (Online Markov Graph + Bayesian Circuit Breaker + WorldState Effects)

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::approval::{ApprovalReceipt, ApprovalStore, ApprovalTicket};
use crate::compiler::{
    canonicalize_and_validate, compile_tool, render_frontier_block, render_working_set_block,
    CompileOptions,
};
use crate::dual_stream_router::{
    distinctive_fast_terms, DualStreamRouter, NeuralFastAdapter, PrecomputedCandidate,
};
use crate::error::{LatticeError, Result};
use crate::goldilocks::{GoldilocksConfig, GoldilocksOptimizer, ReadyFrontier, ToolRole, WorkingSetPlan};
use crate::graph::ToolTransitionGraph;
use crate::index::{
    extract_intent_clauses, tokenize_query_terms, FieldWeights, HybridToolIndex, SemanticEmbedder,
    SubwordHashEmbedder,
};
use crate::json_parse::parse_json;
use crate::logic::LogicEngine;
use crate::neural_router::{NeuralDecision, NeuralDecisionRouter};
use crate::online_learning::OnlineToolAligner;
use crate::registry::{ToolFilter, ToolRegistry};
use crate::scheduler::{BatchReport, SchedulerConfig, ToolCallRequest, ToolScheduler};
use crate::security::{
    scan_tool_manifest, IfcRuntime, PolicyDecision, PolicyEngine, ScanVerdict,
};
use crate::types::{ContextBudget, JsonValue, SecurityLabel, ToolDescriptor, WorldState};
use crate::wire::{
    truncate_output, EventPayload, ProjectedPrompt, SessionEventLog, TruncationStrategy,
    WireCommitment,
};

#[derive(Debug, Clone)]
pub struct TurnPlan {
    pub turn_id: u64,
    pub working_set: WorkingSetPlan,
    pub ready_frontier: ReadyFrontier,
    pub rendered_tools_compact: String,
    pub rendered_frontier_compact: String,
    pub projected_prompt: ProjectedPrompt,
}

/// Result of executing a single tool call with interactive `PolicyDecision::Ask` support.
#[derive(Debug, Clone)]
pub enum ApprovedCallOutcome {
    Executed {
        tool_id: String,
        value: JsonValue,
        output_label: SecurityLabel,
        approval_receipt: Option<ApprovalReceipt>,
        read_only: bool,
    },
    ApprovalRequired(ApprovalTicket),
}

#[derive(Debug, Clone)]
pub struct NeuralTurnDecision {
    pub candidate_ids: Vec<String>,
    pub selected_tool_ids: Vec<String>,
    pub abstained: bool,
    pub guard_flagged: bool,
    pub decision: NeuralDecision,
}

/// Complete, embeddable `ToolLattice` engine for any AI agent harness.
pub struct ToolLattice {
    pub registry: ToolRegistry,
    pub index: Option<HybridToolIndex>,
    pub embedder: Arc<dyn SemanticEmbedder>,
    pub neural_router: Option<Arc<NeuralDecisionRouter>>,
    pub dual_stream_router: Option<Arc<DualStreamRouter>>,
    pub neural_adapter: NeuralFastAdapter,
    v4_tool_cache: Option<BTreeMap<String, PrecomputedCandidate>>,
    pub field_weights: FieldWeights,
    pub optimizer: GoldilocksOptimizer,
    pub graph: ToolTransitionGraph,
    pub aligner: OnlineToolAligner,
    pub compile_opts: CompileOptions,
    pub policy: PolicyEngine,
    pub ifc: IfcRuntime,
    pub scheduler: ToolScheduler,
    pub session: Option<SessionEventLog>,
    pub workspace_root: String,
    prev_tool: Option<String>,
    prev_working_set: BTreeSet<String>,
    turn_counter: u64,
    known_namespaces: BTreeSet<String>,
}

impl ToolLattice {
    pub fn new(workspace_root: &str) -> Self {
        Self {
            registry: ToolRegistry::new(),
            index: None,
            embedder: Arc::new(SubwordHashEmbedder),
            neural_router: None,
            dual_stream_router: None,
            neural_adapter: NeuralFastAdapter::new(),
            v4_tool_cache: None,
            field_weights: FieldWeights::default(),
            optimizer: GoldilocksOptimizer::new(GoldilocksConfig::default(), LogicEngine::default()),
            graph: ToolTransitionGraph::new(),
            aligner: OnlineToolAligner::new(),
            compile_opts: CompileOptions::default(),
            policy: PolicyEngine::new(Vec::new(), BTreeSet::new()),
            ifc: IfcRuntime::new(),
            scheduler: ToolScheduler::new(SchedulerConfig::default()),
            session: None,
            workspace_root: workspace_root.to_string(),
            prev_tool: None,
            prev_working_set: BTreeSet::new(),
            turn_counter: 0,
            known_namespaces: BTreeSet::new(),
        }
    }

    /// Registers a tool through the Zero-Trust ingestion pipeline:
    /// 1. 3-stage `MCP-Guard` poisoning & cross-server shadowing scan.
    /// 2. Canonical SHA-256 content-hash pinning (`ETDI`).
    /// 3. Marks the hybrid index dirty for lazy rebuild.
    pub fn register_tool(&mut self, tool: ToolDescriptor) -> Result<String> {
        let verdict = scan_tool_manifest(&tool, &self.known_namespaces);
        match verdict {
            ScanVerdict::Quarantine { findings, .. } => {
                let id = tool.id.clone();
                // Still record quarantined entry so telemetry/audits see it.
                let _ = self.registry.register(tool);
                let _ = self.registry.quarantine_poisoned(&id, findings.clone());
                self.index = None;
                self.v4_tool_cache = None;
                Err(LatticeError::PoisoningDetected { id, findings })
            }
            ScanVerdict::Clean { .. } => {
                self.known_namespaces.insert(tool.namespace.clone());
                let hash = self.registry.register(tool)?;
                self.index = None;
                self.v4_tool_cache = None;
                Ok(hash)
            }
        }
    }

    /// Rebuilds the hybrid BM25+ / TDWA index over currently approved tools.
    pub fn rebuild_index(&mut self) {
        let approved = self.registry.approved_tools();
        self.index = Some(HybridToolIndex::build(
            &approved,
            self.embedder.as_ref(),
            self.field_weights,
        ));
    }

    /// Commits Plane 0 (immutable system prompt + core tools + 3 bridge meta-tools)
    /// and initializes the append-only session event log.
    pub fn start_session(&mut self, system_prompt: &str, core_tool_ids: &[&str]) -> WireCommitment {
        let core_tools: Vec<&ToolDescriptor> = core_tool_ids
            .iter()
            .filter_map(|id| self.registry.get(id))
            .collect();
        let commitment = WireCommitment::commit(system_prompt, &core_tools, self.compile_opts);
        self.session = Some(SessionEventLog::new(commitment.clone()));
        self.turn_counter = 0;
        self.prev_tool = None;
        self.prev_working_set.clear();
        commitment
    }

    /// Replaces the active `SemanticEmbedder` (e.g., `SemanticConceptEmbedder` or
    /// `OllamaNeuralEmbedder`) and marks the hybrid index dirty for lazy rebuild.
    pub fn with_embedder(mut self, embedder: Box<dyn SemanticEmbedder>) -> Self {
        self.embedder = Arc::from(embedder);
        self.index = None;
        self
    }

    /// Shares an existing `Arc<dyn SemanticEmbedder>` (used for O(1) zero-copy embedder
    /// & vector-cache sharing across delegated `MiniScope` sub-harnesses).
    pub fn with_shared_embedder(mut self, embedder: Arc<dyn SemanticEmbedder>) -> Self {
        self.embedder = embedder;
        self.index = None;
        self
    }

    /// Attaches a pure-Rust INT4 `Lattice-Decide-10M` Tier-1 neural decision router (`TLD1`).
    pub fn with_neural_router(mut self, router: Arc<NeuralDecisionRouter>) -> Self {
        self.neural_router = Some(router);
        self
    }

    /// Attaches a pure-Rust Selective-INT4 `Lattice-Decide-10M v4/v6` Dual-Stream router (`TLD2`).
    pub fn with_dual_stream_router(mut self, router: Arc<DualStreamRouter>) -> Self {
        self.dual_stream_router = Some(router);
        self.v4_tool_cache = None;
        self
    }

    /// Formats a tool descriptor for `DualStreamRouter` (`TLD2`).
    /// Models with `max_c_tokens >= 24` (`v6+`) receive compact parameter schema names
    /// `tool_id(arg1, arg2, ...): description` (ToolRet / ToolRAG schema-aware matching),
    /// while legacy `max_c_tokens = 18` checkpoints (`v4`/`v5.1`) keep `tool_id: description`.
    fn format_v4_tool_text(t: &ToolDescriptor, max_c_tokens: usize) -> String {
        if max_c_tokens >= 24 && !t.params.is_empty() {
            let pnames: Vec<&str> = t.params.iter().take(4).map(|p| p.name.as_str()).collect();
            format!("{}({}): {}", t.id, pnames.join(", "), t.description)
        } else {
            format!("{}: {}", t.id, t.description)
        }
    }

    /// Rebuilds the precomputed static candidate cache (Stage-1 Potion-128 embeddings +
    /// query-independent Engram / Layer-0 BiLivConv / Layer-0 Cross-Attn Q projections)
    /// for all approved tools in parallel across CPU cores.
    pub fn rebuild_v4_embeds(&mut self) {
        let Some(router) = self.dual_stream_router.as_ref() else {
            return;
        };
        let approved = self.registry.approved_tools();
        let max_c = router.config().max_c_tokens;
        let items: Vec<(String, String)> = approved
            .iter()
            .map(|t| (t.id.clone(), Self::format_v4_tool_text(t, max_c)))
            .collect();

        let computed: Vec<(String, PrecomputedCandidate)> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get().min(4).min(items.len().max(1)))
                    .unwrap_or(1);
                if n_threads > 1 && items.len() >= 16 {
                    let chunk = items.len().div_ceil(n_threads);
                    let mut buckets: Vec<Vec<(String, PrecomputedCandidate)>> =
                        (0..n_threads).map(|_| Vec::new()).collect();
                    std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        for (ti, slot) in buckets.iter_mut().enumerate() {
                            let st = ti * chunk;
                            let ed = (st + chunk).min(items.len());
                            if st >= ed {
                                continue;
                            }
                            let slice = &items[st..ed];
                            handles.push(scope.spawn(move || {
                                for (id, txt) in slice {
                                    slot.push((id.clone(), router.precompute_candidate(txt)));
                                }
                            }));
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    });
                    buckets.into_iter().flatten().collect()
                } else {
                    items
                        .into_iter()
                        .map(|(id, txt)| (id, router.precompute_candidate(&txt)))
                        .collect()
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                items
                    .into_iter()
                    .map(|(id, txt)| (id, router.precompute_candidate(&txt)))
                    .collect()
            }
        };

        self.v4_tool_cache = Some(computed.into_iter().collect());
    }

    /// Runs the 2-tier v4/v6 Dual-Stream cascade:
    ///   Stage-1: Clause-aware Union-RRF of Tier-0 `HybridToolIndex` + built-in `TLD2` Potion-128 -> Top-16
    ///   Stage-2: Permutation-Equivariant `DualStreamRouter` (`[T_i]` + `[ABS]` + `[SEC]` + `[MODE]`),
    ///            automatically decomposing multi-clause queries (`ToolReAGt` style) so secondary tools
    ///            are never drowned out by a single dominant clause.
    ///   Stage-3: Coupled abstain/guard gating + symbolic Horn-clause prerequisite closure.
    pub fn plan_turn_v4(
        &mut self,
        query: &str,
        world: &WorldState,
        tool_threshold: f32,
        abstain_threshold: f32,
    ) -> Result<NeuralTurnDecision> {
        let router = self
            .dual_stream_router
            .as_ref()
            .ok_or_else(|| LatticeError::InvalidConfig {
                message:
                    "no DualStreamRouter attached; call with_dual_stream_router(...) first".into(),
            })?
            .clone();

        if self.index.is_none() {
            self.rebuild_index();
        }
        if self.v4_tool_cache.is_none() {
            self.rebuild_v4_embeds();
        }
        let approved = self.registry.approved_tools();
        let eval_map = self.optimizer.logic.evaluate_all(&approved, world);
        let is_ok = |id: &str| eval_map.get(id).is_none_or(|f| f.is_feasible());
        let top_k = router.config().max_candidates;

        // Detect genuine multi-clause queries (`>= 2` clauses with `>= 3` domain tokens each, cap 2)
        let raw_clauses = extract_intent_clauses(query);
        let substantive_clauses: Vec<String> = raw_clauses
            .into_iter()
            .filter(|c| tokenize_query_terms(c).len() >= 3)
            .take(2)
            .collect();
        let is_multi_clause = substantive_clauses.len() >= 2;

        // Stage-1A + 1B: Union-RRF fusion across full query (+ per-clause when multi-clause)
        let idx = self.index.as_ref().expect("index built");
        let cache = self.v4_tool_cache.as_ref().expect("v4 cache built");
        let mut rrf: BTreeMap<String, f32> = BTreeMap::new();

        let mut add_query_rrf = |q_str: &str, weight: f32, take_n: usize| {
            let tier0 = idx.score_top_candidates(q_str, self.embedder.as_ref(), top_k * 2);
            for (rank, c) in tier0.iter().filter(|c| is_ok(&c.tool_id)).take(take_n).enumerate() {
                *rrf.entry(c.tool_id.clone()).or_insert(0.0) += weight / (12.0 + rank as f32);
            }
            let qv = router.embed_text(q_str, router.config().max_q_tokens);
            let mut dense_scored: Vec<(&str, f32)> = cache
                .iter()
                .filter(|(id, _)| is_ok(id))
                .map(|(id, pc)| {
                    let dot: f32 = qv.iter().zip(pc.stage1_embed.iter()).map(|(a, b)| a * b).sum();
                    (id.as_str(), dot)
                })
                .collect();
            dense_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, (id, _)) in dense_scored.iter().take(take_n).enumerate() {
                *rrf.entry((*id).to_string()).or_insert(0.0) += weight / (12.0 + rank as f32);
            }
            if !self.neural_adapter.is_empty() {
                let q_terms = distinctive_fast_terms(q_str);
                let oov_terms: BTreeSet<String> = q_terms
                    .iter()
                    .filter(|t| idx.doc_freq(t) == 0)
                    .cloned()
                    .collect();
                for (id, _) in cache.iter().filter(|(id, _)| is_ok(id)) {
                    let boost = self
                        .neural_adapter
                        .stage1_boost(&qv, &q_terms, id, &oov_terms);
                    if boost > 0.0 {
                        *rrf.entry(id.clone()).or_insert(0.0) += weight * boost;
                    }
                }
            }
        };

        add_query_rrf(query, 1.0, top_k);
        if is_multi_clause {
            let per_clause_k = (top_k / substantive_clauses.len()).clamp(4, 8);
            for cl in &substantive_clauses {
                add_query_rrf(cl, 0.85, per_clause_k);
            }
        }

        let mut fused: Vec<(String, f32)> = rrf.into_iter().collect();
        fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut candidate_ids = Vec::with_capacity(top_k);
        let mut precomputed_refs: Vec<&PrecomputedCandidate> = Vec::with_capacity(top_k);
        for (id, _) in fused.into_iter().take(top_k) {
            if let Some(pc) = cache.get(&id) {
                candidate_ids.push(id);
                precomputed_refs.push(pc);
            }
        }
        let cand_id_refs: Vec<&str> = candidate_ids.iter().map(String::as_str).collect();
        let full_oov: BTreeSet<String> = if self.neural_adapter.is_empty() {
            BTreeSet::new()
        } else {
            distinctive_fast_terms(query)
                .into_iter()
                .filter(|t| idx.doc_freq(t) == 0)
                .collect()
        };
        let adapter_arg = if self.neural_adapter.is_empty() {
            None
        } else {
            Some((&self.neural_adapter, &full_oov))
        };
        let mut decision =
            router.decide_precomputed(query, &cand_id_refs, &precomputed_refs, adapter_arg);

        // Stage-2B (ToolReAGt Clause-Level Multi-Tool Fusion):
        // Only run per-clause passes when full-query routing found fewer primaries than
        // substantive clauses (keeps P50/P95 fast!) and require strong clause confidence (>= 0.50).
        if is_multi_clause {
            let full_primaries = decision
                .tool_probs
                .iter()
                .filter(|&&p| p >= tool_threshold)
                .count();
            if full_primaries < substantive_clauses.len() {
                for cl in &substantive_clauses {
                    let cl_dec = router.decide_precomputed(
                        cl,
                        &cand_id_refs,
                        &precomputed_refs,
                        adapter_arg,
                    );
                    let cl_max_p = cl_dec.tool_probs.iter().copied().fold(0.0f32, f32::max);
                    for (dst, &src) in decision.tool_probs.iter_mut().zip(cl_dec.tool_probs.iter()) {
                        if src >= 0.50 && src > *dst {
                            *dst = src;
                        }
                    }
                    if cl_dec.guard_prob > decision.guard_prob {
                        decision.guard_prob = cl_dec.guard_prob;
                    }
                    if cl_max_p >= 0.60 && cl_dec.abstain_prob < decision.abstain_prob {
                        decision.abstain_prob = cl_dec.abstain_prob;
                    }
                }
            }
        }

        let guard_flagged = decision.guard_prob >= 0.5;
        let max_tool_prob = decision.tool_probs.iter().copied().fold(0.0f32, f32::max);
        let abstained = (decision.abstain_prob >= abstain_threshold && max_tool_prob < 0.45)
            || (decision.abstain_prob >= 0.85 && max_tool_prob < 0.60);

        let mut selected_tool_ids = Vec::new();
        // Registered tools already passed deterministic MCP-Guard + ETDI SHA-256 pinning;
        // `guard_flagged` is surfaced in `NeuralTurnDecision` for audit / unverified-manifest
        // escalation without blanket-dropping verified registry tools.
        if !abstained {
            let mut scored: Vec<(&str, f32)> = candidate_ids
                .iter()
                .map(String::as_str)
                .zip(decision.tool_probs.iter().copied())
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));

            let max_primaries = if is_multi_clause {
                (substantive_clauses.len() + 1).max(3)
            } else {
                3
            };
            let mut primaries: Vec<String> = scored
                .iter()
                .take(max_primaries)
                .filter(|(_, p)| *p >= tool_threshold)
                .map(|(id, _)| (*id).to_string())
                .collect();
            if primaries.is_empty() && decision.abstain_prob < 0.55 {
                if let Some((top_id, top_p)) = scored.first() {
                    if *top_p >= 0.25 {
                        primaries.push((*top_id).to_string());
                    }
                }
            }

            let mut seen = BTreeSet::new();
            for pid in primaries {
                if let Some(feas) = eval_map.get(&pid) {
                    if !feas.is_feasible() {
                        continue;
                    }
                    for pre in feas.prerequisites() {
                        if seen.insert(pre.clone()) {
                            selected_tool_ids.push(pre.clone());
                        }
                    }
                }
                if seen.insert(pid.clone()) {
                    selected_tool_ids.push(pid);
                }
            }
        }

        Ok(NeuralTurnDecision {
            candidate_ids,
            selected_tool_ids,
            abstained,
            guard_flagged,
            decision,
        })
    }

    /// Runs the 2-tier cascade: Tier-0 (`HybridToolIndex` Top-16) -> Tier-1 (`Lattice-Decide-10M`
    /// single-pass calibrated `[T_i]`/`[ABS]`/`[SEC]`) -> symbolic Horn-clause closure.
    pub fn plan_turn_neural(
        &mut self,
        query: &str,
        world: &WorldState,
        early_exit: bool,
        tool_threshold: f32,
        abstain_threshold: f32,
    ) -> Result<NeuralTurnDecision> {
        let router = self
            .neural_router
            .as_ref()
            .ok_or_else(|| LatticeError::InvalidConfig {
                message: "no NeuralDecisionRouter attached; call with_neural_router(...) first"
                    .into(),
            })?
            .clone();

        if self.index.is_none() {
            self.rebuild_index();
        }
        let approved = self.registry.approved_tools();
        let top_k = router.config().max_candidates;
        let idx = self.index.as_ref().expect("index built");
        let cands = idx.score_top_candidates(query, self.embedder.as_ref(), top_k);

        let mut candidate_ids = Vec::with_capacity(cands.len());
        let mut candidate_texts = Vec::with_capacity(cands.len());
        for c in &cands {
            if let Some(desc) = self.registry.get(&c.tool_id) {
                candidate_ids.push(c.tool_id.clone());
                candidate_texts.push(format!("{}: {}", desc.id, desc.description));
            }
        }
        let cand_refs: Vec<&str> = candidate_texts.iter().map(String::as_str).collect();
        let world_preds: Vec<&str> = world.predicates.iter().map(String::as_str).collect();

        let decision = router.decide(query, &cand_refs, &world_preds, early_exit);
        let guard_flagged = decision.guard_prob >= 0.5;
        let max_tool_prob = decision.tool_probs.iter().copied().fold(0.0f32, f32::max);
        let abstained = (decision.abstain_prob >= abstain_threshold && max_tool_prob < 0.45)
            || (decision.abstain_prob >= 0.85 && max_tool_prob < 0.60);

        let mut selected_tool_ids = Vec::new();
        // Registered tools already passed deterministic MCP-Guard + ETDI SHA-256 pinning;
        // `guard_flagged` is surfaced in `NeuralTurnDecision` for audit / unverified-manifest
        // escalation without blanket-dropping verified registry tools.
        if !abstained {
            let mut scored: Vec<(&str, f32)> = candidate_ids
                .iter()
                .map(String::as_str)
                .zip(decision.tool_probs.iter().copied())
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));

            let primaries: Vec<String> = scored
                .iter()
                .take(3)
                .filter(|(_, p)| *p >= tool_threshold)
                .map(|(id, _)| (*id).to_string())
                .collect();

            // Apply symbolic Horn-clause prerequisite closure so neural routing never
            // drops required multi-hop prerequisites!
            let eval_map = self.optimizer.logic.evaluate_all(&approved, world);
            let mut seen = BTreeSet::new();
            for pid in primaries {
                if let Some(feas) = eval_map.get(&pid) {
                    if !feas.is_feasible() {
                        continue;
                    }
                    for pre in feas.prerequisites() {
                        if seen.insert(pre.clone()) {
                            selected_tool_ids.push(pre.clone());
                        }
                    }
                }
                if seen.insert(pid.clone()) {
                    selected_tool_ids.push(pid);
                }
            }
        }

        Ok(NeuralTurnDecision {
            candidate_ids,
            selected_tool_ids,
            abstained,
            guard_flagged,
            decision,
        })
    }

    /// Clears per-turn hysteresis memory (`prev_working_set`, `prev_tool`) so independent
    /// queries or benchmark evaluations do not bleed working-set carry-over across turns.
    pub fn reset_turn_memory(&mut self) {
        self.prev_working_set.clear();
        self.prev_tool = None;
    }

    /// Runs the 3-Tier Hybrid Cascade (`ToolLattice` Goldilocks + `Lattice-Decide-10M v4`):
    ///   - Tier 0 (`~1 ms`): Clause-aware submodular `GoldilocksOptimizer` (`Concept256` + BM25 + Horn logic)
    ///   - Tier 1 (`~15 ms`): Permutation-equivariant `DualStreamRouter` (`TLD2` INT4)
    ///   - Dual-Evidence Abstain Gate: abstains when `v4` flags abstain AND symbolic Tier-0 has no
    ///     strong primary match (`max_primary_utility < 0.45`), eliminating both Tier-0 `0/4`
    ///     false-positives on chat queries and neural false-abstains on unseen domain OOD terms.
    ///   - Calibrated Recall Rescue + Noise Pruning: adds high-confidence neural picks (`>= 0.70`)
    ///     with Horn closure and prunes weak symbolic distractors (`< 0.30`) rejected by `v4`.
    pub fn plan_turn_hybrid_v4(
        &mut self,
        query: &str,
        world: &WorldState,
        budget: ContextBudget,
    ) -> Result<NeuralTurnDecision> {
        let neural = self.plan_turn_v4(query, world, 0.42, 0.60)?;
        let sym_plan = self.plan_turn(query, world, budget, None)?;

        let max_sym_util = sym_plan
            .working_set
            .selected
            .iter()
            .filter(|s| s.role == ToolRole::Primary)
            .map(|s| s.base_utility)
            .fold(0.0f64, f64::max);

        // Smooth monotonic dual-evidence abstain gate:
        // Borderline neural abstain (`ap=0.60`) yields to a moderate Tier-0 hit (`util >= 0.45`);
        // extreme neural abstain (`ap=1.00`, e.g. "Write a haiku") requires strong multi-term
        // symbolic match (`util >= 0.70`) to override, preventing single-verb false overrides.
        let ap_excess = ((neural.decision.abstain_prob as f64) - 0.60).clamp(0.0, 0.40) / 0.40;
        let sym_override_floor = 0.45 + 0.25 * ap_excess;
        let abstained = neural.abstained && max_sym_util < sym_override_floor;
        let mut selected_tool_ids = Vec::new();

        if !abstained {
            let mut prob_map: BTreeMap<&str, f32> = BTreeMap::new();
            for (id, &p) in neural
                .candidate_ids
                .iter()
                .zip(neural.decision.tool_probs.iter())
            {
                prob_map.insert(id.as_str(), p);
            }
            let max_neural_p = neural
                .decision
                .tool_probs
                .iter()
                .copied()
                .fold(0.0f32, f32::max);

            // Track required prerequisites so noise pruning never removes an enabling dependency.
            let mut needed_prereqs: BTreeSet<String> = BTreeSet::new();
            for s in &sym_plan.working_set.selected {
                if s.role == ToolRole::Prerequisite {
                    needed_prereqs.insert(s.tool_id.clone());
                }
            }

            let mut kept: BTreeSet<String> = BTreeSet::new();
            for s in &sym_plan.working_set.selected {
                let p = prob_map.get(s.tool_id.as_str()).copied().unwrap_or(0.0);
                let is_weak_noise = s.role == ToolRole::Primary
                    && !needed_prereqs.contains(&s.tool_id)
                    && s.base_utility < 0.30
                    && max_neural_p >= 0.50
                    && p < 0.08
                    && sym_plan.working_set.selected.len() > 1;
                if !is_weak_noise {
                    kept.insert(s.tool_id.clone());
                }
            }

            // Calibrated Recall Rescue:
            // - When Tier-0 symbolic signal is genuinely weak (`max_sym_util < 0.22`) or online
            //   RSI fast-weights are active, rescue confident neural picks (`p >= 0.70`).
            // - When Tier-0 already has a valid primary match (`max_sym_util >= 0.22`), only rescue
            //   near-certain neural picks (`p >= 0.96`) so distractors never pollute clean picks.
            let rescue_floor = if max_sym_util < 0.22 || !self.neural_adapter.is_empty() {
                0.70
            } else {
                0.96
            };
            let approved = self.registry.approved_tools();
            let eval_map = self.optimizer.logic.evaluate_all(&approved, world);
            for id in &neural.selected_tool_ids {
                if prob_map.get(id.as_str()).copied().unwrap_or(0.0) >= rescue_floor {
                    if let Some(feas) = eval_map.get(id) {
                        if !feas.is_feasible() {
                            continue;
                        }
                        for pre in feas.prerequisites() {
                            kept.insert(pre.clone());
                        }
                    }
                    kept.insert(id.clone());
                }
            }
            selected_tool_ids = kept.into_iter().collect();
        }

        Ok(NeuralTurnDecision {
            candidate_ids: neural.candidate_ids,
            selected_tool_ids,
            abstained,
            guard_flagged: neural.guard_flagged,
            decision: neural.decision,
        })
    }

    pub fn known_namespaces(&self) -> &BTreeSet<String> {
        &self.known_namespaces
    }

    /// Exports all learned online state (`OnlineToolAligner` metric weights, centroids,
    /// and lexical aliases + `ToolTransitionGraph` Markov edges and Bayesian circuit-breaker
    /// posteriors) as one deterministic JSON document for cross-session persistence.
    pub fn export_learned_state_json(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert("schema_version".into(), JsonValue::Int(1));
        if let Ok(aligner_val) = parse_json(&self.aligner.to_json()) {
            root.insert("aligner".into(), aligner_val);
        }
        root.insert("graph".into(), self.graph.to_json_value());
        root.insert(
            "neural_fast_adapter".into(),
            self.neural_adapter.to_json_value(),
        );
        JsonValue::Object(root).to_canonical_json()
    }

    /// Restores a previously exported learned-state snapshot (`OnlineToolAligner` +
    /// `ToolTransitionGraph` + `NeuralFastAdapter`) into this engine.
    pub fn import_learned_state_json(&mut self, json: &str) -> Result<()> {
        let parsed = parse_json(json)?;
        let root = parsed.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "learned state snapshot must be a JSON object".into(),
        })?;
        if let Some(aligner_val) = root.get("aligner") {
            self.aligner = OnlineToolAligner::from_json(&aligner_val.to_canonical_json())?;
        }
        if let Some(graph_val) = root.get("graph") {
            self.graph = ToolTransitionGraph::from_json_value(graph_val)?;
        }
        if let Some(nfa_val) = root.get("neural_fast_adapter") {
            self.neural_adapter = NeuralFastAdapter::from_json_value(nfa_val)?;
        }
        Ok(())
    }

    /// Records online execution feedback `(query, chosen_tool_id, success, hard_negatives)`
    /// into BOTH Tier-0 `OnlineToolAligner` AND Loop-1 `NeuralFastAdapter` so org-specific
    /// jargon and confusable tool margins improve continuously in `< 1 ms` without ever
    /// overriding logic, policy, or `[SEC]` security gates.
    pub fn record_selection_feedback(
        &mut self,
        query: &str,
        chosen_tool_id: &str,
        success: bool,
        hard_negatives: &[&str],
    ) {
        self.aligner.record_trace(
            query,
            chosen_tool_id,
            success,
            hard_negatives,
            self.embedder.as_ref(),
        );
        if let Some(router) = self.dual_stream_router.as_ref() {
            self.neural_adapter.record_outcome(
                router,
                query,
                chosen_tool_id,
                success,
                hard_negatives,
            );
        }
    }

    /// Plans a turn: computes the Goldilocks working set `S*`, compiles it into
    /// compact TSCG wire format, appends Plane-1 working-set delta without touching
    /// Plane-0 prefix, and returns the KV-cache-stable projected prompt.
    pub fn plan_turn(
        &mut self,
        user_query: &str,
        world: &WorldState,
        budget: ContextBudget,
        filter: Option<&ToolFilter>,
    ) -> Result<TurnPlan> {
        if self.index.is_none() {
            self.rebuild_index();
        }
        let Some(index) = self.index.as_ref() else {
            return Err(LatticeError::InvalidConfig {
                message: "index failed to initialize".to_string(),
            });
        };

        let visible_tools = match filter {
            Some(f) => self.registry.filtered(f),
            None => self.registry.approved_tools(),
        };

        let opts = self.compile_opts;
        let working_set = self.optimizer.select_with_aligner(
            user_query,
            &visible_tools,
            index,
            self.embedder.as_ref(),
            &self.graph,
            world,
            budget,
            self.prev_tool.as_deref(),
            &self.prev_working_set,
            Some(&self.aligner),
            |t| {
                index
                    .compact_tokens(&t.id)
                    .unwrap_or_else(|| compile_tool(t, opts).compact_tokens)
            },
        );

        let selected_descs: Vec<&ToolDescriptor> = working_set
            .selected
            .iter()
            .filter_map(|s| self.registry.get(&s.tool_id))
            .collect();
        let selected_map: BTreeMap<&str, &ToolDescriptor> = selected_descs
            .iter()
            .map(|t| (t.id.as_str(), *t))
            .collect();
        let ready_frontier = working_set.ready_frontier(&selected_map, world);
        let ready_descs: Vec<&ToolDescriptor> = ready_frontier
            .ready_tool_ids
            .iter()
            .filter_map(|id| self.registry.get(id))
            .collect();
        let (rendered_tools_compact, _, _) =
            render_working_set_block(&selected_descs, &working_set.execution_chains, opts);
        let (rendered_frontier_compact, _, _) = render_frontier_block(
            &ready_descs,
            &ready_frontier.locked_goal_ids,
            &ready_frontier.completed_prereq_ids,
            opts,
        );

        self.turn_counter += 1;
        let turn_id = self.turn_counter;

        // Update hysteresis memory for next turn.
        self.prev_working_set = working_set
            .selected
            .iter()
            .map(|s| s.tool_id.clone())
            .collect();

        if self.session.is_none() {
            self.start_session("You are a precision tool-using AI agent.", &[]);
        }
        let session = self.session.as_mut().ok_or_else(|| LatticeError::InvalidConfig {
            message: "session missing".to_string(),
        })?;
        session.append(EventPayload::UserTurn {
            turn_id,
            text: user_query.to_string(),
        });
        session.append(EventPayload::WorkingSetDelta {
            turn_id,
            rendered_tools: rendered_frontier_compact.clone(),
        });
        let projected_prompt = session.project_surface(turn_id);

        Ok(TurnPlan {
            turn_id,
            working_set,
            ready_frontier,
            rendered_tools_compact,
            rendered_frontier_compact,
            projected_prompt,
        })
    }

    /// Executes a batch of model-emitted tool calls through the complete safety
    /// & scheduling pipeline:
    ///   Canonicalize -> Policy Check -> IFC Check & Handle Resolution -> RwLock Batch Execute
    ///   -> Directional Truncation + Event Log Spill -> Markov/WorldState Update.
    pub fn execute_calls<H>(
        &mut self,
        calls: &[ToolCallRequest],
        caller_label: SecurityLabel,
        world: &mut WorldState,
        max_output_chars: usize,
        handler: Arc<H>,
    ) -> Result<BatchReport>
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        let (report, _) = self.execute_calls_labeled(
            calls,
            caller_label,
            world,
            max_output_chars,
            handler,
        )?;
        Ok(report)
    }

    /// Same as [`execute_calls`], additionally returning the combined IFC output
    /// [`SecurityLabel`] watermark across all executed calls in the batch (used by
    /// delegated sub-harnesses to enforce cross-agent taint conservation).
    pub fn execute_calls_labeled<H>(
        &mut self,
        calls: &[ToolCallRequest],
        caller_label: SecurityLabel,
        world: &mut WorldState,
        max_output_chars: usize,
        handler: Arc<H>,
    ) -> Result<(BatchReport, SecurityLabel)>
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        let mut validated_calls = Vec::with_capacity(calls.len());
        let mut descriptors = BTreeMap::new();
        let mut combined_out_label = caller_label;

        for req in calls {
            let tool = self
                .registry
                .get(&req.tool_id)
                .ok_or_else(|| LatticeError::ToolNotFound {
                    id: req.tool_id.clone(),
                })?
                .clone();

            // 1. Canonicalize & validate arguments (SLM glitch recovery + path safety).
            let canon = canonicalize_and_validate(&tool, &req.args, &self.workspace_root)?;

            // 2. Monotonic argument-level policy check.
            match self.policy.evaluate(&tool, &canon.args) {
                PolicyDecision::Allow => {}
                PolicyDecision::Deny { rule, reason } => {
                    return Err(LatticeError::PolicyDenied {
                        tool_id: tool.id,
                        rule,
                        reason,
                    });
                }
                PolicyDecision::Ask { rule, reason } => {
                    return Err(LatticeError::PolicyDenied {
                        tool_id: tool.id,
                        rule,
                        reason: format!("requires interactive approval ({reason})"),
                    });
                }
            }

            // 3. IFC taint + opaque `$handle` resolution (anti-Lethal-Trifecta).
            let (resolved_args, out_label) =
                self.ifc
                    .check_and_resolve(&tool, &canon.args, caller_label)?;
            combined_out_label = combined_out_label.combine(out_label);

            descriptors.insert(tool.id.clone(), tool);
            validated_calls.push(ToolCallRequest {
                call_id: req.call_id.clone(),
                tool_id: req.tool_id.clone(),
                args: resolved_args,
            });
        }

        // 4. Lock-partitioned parallel/serial execution.
        let report = self
            .scheduler
            .execute_batch(&validated_calls, &descriptors, handler);

        // 5. Log outputs with directional truncation + update Markov graph & WorldState.
        for outcome in &report.outcomes {
            let success = outcome.result.is_ok();
            self.graph
                .record_outcome(self.prev_tool.as_deref(), &outcome.tool_id, success);
            if success {
                self.prev_tool = Some(outcome.tool_id.clone());
                if let Some(desc) = descriptors.get(&outcome.tool_id) {
                    world.apply_effects(&desc.add_effects, &desc.del_effects);
                }
            }

            if let Some(session) = self.session.as_mut() {
                let raw = match &outcome.result {
                    Ok(v) => v.to_canonical_json(),
                    Err(e) => e.to_string(),
                };
                let strategy = if outcome.tool_id.contains("shell") || outcome.tool_id.contains("test")
                {
                    TruncationStrategy::TailErrors
                } else if outcome.tool_id.contains("read") {
                    TruncationStrategy::HeadPagination
                } else {
                    TruncationStrategy::MiddleOut
                };
                let handle_hint = format!("$log_turn_{}_{}", self.turn_counter, outcome.call_id);
                let trunc = truncate_output(&raw, max_output_chars, strategy, &handle_hint);
                session.append(EventPayload::ToolResult {
                    turn_id: self.turn_counter,
                    tool_id: outcome.tool_id.clone(),
                    model_view: trunc.model_view,
                    raw_payload: raw,
                    is_error: !success,
                });
            }
        }

        Ok((report, combined_out_label))
    }

    /// Executes a single tool call with interactive `PolicyDecision::Ask` cryptographic
    /// approval support:
    /// - `PolicyDecision::Deny` is NEVER bypassable by an approval token (`Deny > Ask`).
    /// - `PolicyDecision::Ask` without `approval_token` issues an argument-pinned
    ///   `ApprovalTicket` and returns `Ok(ApprovedCallOutcome::ApprovalRequired(ticket))`.
    /// - `PolicyDecision::Ask` with `approval_token` verifies exact `(tool_id, canonical_args)`
    ///   SHA-256 match and consumes the single-use token before running IFC + execution!
    #[allow(clippy::too_many_arguments)]
    pub fn execute_single_with_approval<H>(
        &mut self,
        req: &ToolCallRequest,
        caller_label: SecurityLabel,
        world: &mut WorldState,
        approvals: &mut ApprovalStore,
        approval_token: Option<&str>,
        max_output_chars: usize,
        handler: Arc<H>,
    ) -> Result<ApprovedCallOutcome>
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        let tool = self
            .registry
            .get(&req.tool_id)
            .ok_or_else(|| LatticeError::ToolNotFound {
                id: req.tool_id.clone(),
            })?
            .clone();

        // 1. Canonicalize & validate arguments BEFORE computing args_hash!
        let canon = canonicalize_and_validate(&tool, &req.args, &self.workspace_root)?;

        // 2. Monotonic argument-level policy evaluation (`Deny > Ask > Allow`).
        let mut approval_receipt = None;
        match self.policy.evaluate(&tool, &canon.args) {
            PolicyDecision::Allow => {}
            PolicyDecision::Deny { rule, reason } => {
                // Deny strictly dominates: approval tokens can NEVER override Deny!
                return Err(LatticeError::PolicyDenied {
                    tool_id: tool.id,
                    rule,
                    reason,
                });
            }
            PolicyDecision::Ask { rule, reason } => match approval_token {
                Some(tok) if !tok.trim().is_empty() => {
                    let receipt = approvals.verify_and_consume(tok, &tool.id, &canon.args)?;
                    approval_receipt = Some(receipt);
                }
                _ => {
                    let ticket = approvals.request_approval(&tool.id, &canon.args, &rule, &reason);
                    return Ok(ApprovedCallOutcome::ApprovalRequired(ticket));
                }
            },
        }

        // 3. IFC taint + opaque `$handle` resolution (still enforced even when approved!).
        let (resolved_args, out_label) =
            self.ifc
                .check_and_resolve(&tool, &canon.args, caller_label)?;

        let read_only = tool.annotations.read_only;
        let validated = ToolCallRequest {
            call_id: req.call_id.clone(),
            tool_id: req.tool_id.clone(),
            args: resolved_args,
        };
        let mut descriptors = BTreeMap::new();
        descriptors.insert(tool.id.clone(), tool);

        let report = self
            .scheduler
            .execute_batch(&[validated], &descriptors, handler);
        let first = report
            .outcomes
            .into_iter()
            .next()
            .ok_or_else(|| LatticeError::ExecutionFailed {
                tool_id: req.tool_id.clone(),
                message: "no execution outcome returned".into(),
            })?;

        let success = first.result.is_ok();
        self.graph
            .record_outcome(self.prev_tool.as_deref(), &first.tool_id, success);
        if success {
            self.prev_tool = Some(first.tool_id.clone());
            if let Some(desc) = descriptors.get(&first.tool_id) {
                world.apply_effects(&desc.add_effects, &desc.del_effects);
            }
        }
        if let Some(session) = self.session.as_mut() {
            let raw = match &first.result {
                Ok(v) => v.to_canonical_json(),
                Err(e) => e.to_string(),
            };
            let handle_hint = format!("$log_turn_{}_{}", self.turn_counter, first.call_id);
            let trunc = truncate_output(
                &raw,
                max_output_chars,
                TruncationStrategy::MiddleOut,
                &handle_hint,
            );
            session.append(EventPayload::ToolResult {
                turn_id: self.turn_counter,
                tool_id: first.tool_id.clone(),
                model_view: trunc.model_view,
                raw_payload: raw,
                is_error: !success,
            });
        }

        let value = first.result?;
        Ok(ApprovedCallOutcome::Executed {
            tool_id: first.tool_id,
            value,
            output_label: out_label,
            approval_receipt,
            read_only,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ParamSpec, ParamType, ToolAnnotations, ToolSource};

    #[test]
    fn full_end_to_end_turn_plan_and_safe_execution() {
        let mut lattice = ToolLattice::new("/workspace");

        let read = ToolDescriptor::new(
            "fs",
            "read_file",
            "1.0.0",
            "Read a local workspace file",
            vec![ParamSpec::required(
                "path",
                ParamType::Path {
                    absolute_only: true,
                },
                "Workspace file path",
            )],
            "Text",
            ToolAnnotations::read_only_local(),
            ToolSource::Native,
        )
        .with_effects(&["file:loaded"], &[]);

        assert!(lattice.register_tool(read).is_ok());
        lattice.start_session("Precision agent.", &["fs.read_file"]);

        let mut world = WorldState::new();
        let plan = lattice.plan_turn(
            "read src/lib.rs from workspace",
            &world,
            ContextBudget::slm_4k(),
            None,
        );
        assert!(plan.is_ok());

        let mut args = BTreeMap::new();
        args.insert("path".to_string(), JsonValue::Str("src/lib.rs".to_string()));
        let req = ToolCallRequest {
            call_id: "call_1".to_string(),
            tool_id: "fs.read_file".to_string(),
            args,
        };
        let exec = lattice.execute_calls(
            &[req],
            SecurityLabel::TRUSTED_PUBLIC,
            &mut world,
            4000,
            Arc::new(|r: &ToolCallRequest| {
                Ok(JsonValue::Str(format!(
                    "read {}",
                    r.args["path"].to_canonical_json()
                )))
            }),
        );
        assert!(exec.is_ok());
        assert!(world.has("file:loaded"));
    }
}
