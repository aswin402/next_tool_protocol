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
use crate::error::{LatticeError, Result};
use crate::goldilocks::{GoldilocksConfig, GoldilocksOptimizer, ReadyFrontier, WorkingSetPlan};
use crate::graph::ToolTransitionGraph;
use crate::index::{FieldWeights, HybridToolIndex, SemanticEmbedder, SubwordHashEmbedder};
use crate::json_parse::parse_json;
use crate::logic::LogicEngine;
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

/// Complete, embeddable `ToolLattice` engine for any AI agent harness.
pub struct ToolLattice {
    pub registry: ToolRegistry,
    pub index: Option<HybridToolIndex>,
    pub embedder: Arc<dyn SemanticEmbedder>,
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
                Err(LatticeError::PoisoningDetected { id, findings })
            }
            ScanVerdict::Clean { .. } => {
                self.known_namespaces.insert(tool.namespace.clone());
                let hash = self.registry.register(tool)?;
                self.index = None;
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
        JsonValue::Object(root).to_canonical_json()
    }

    /// Restores a previously exported learned-state snapshot (`OnlineToolAligner` +
    /// `ToolTransitionGraph`) into this engine.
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
        Ok(())
    }

    /// Records online execution feedback `(query, chosen_tool_id, success, hard_negatives)`
    /// into the metric-learning aligner so org-specific jargon and confusable tool margins
    /// improve continuously over time without ever overriding logic or security gates.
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
