//! Iteration 3: Formal Logic Precondition Lattice & Horn-Clause Backward Chaining.
//!
//! Solves `ToolSandbox`-style implicit state dependencies deterministically:
//! 1. Masks unsatisfiable tools (`Blocked`) BEFORE retrieval scoring (`Tool Attention`).
//! 2. Uses bounded Horn-clause backward chaining to discover minimal prerequisite
//!    enabler chains (`Reachable`) so SLMs and LLMs receive complete, ordered chains
//!    on Turn 1 instead of failing into error loops.
//! 3. Enforces hierarchical `MiniScope` capability subsumption (`admin > write > read`).

use std::collections::{BTreeMap, BTreeSet};

use crate::types::{ToolDescriptor, WorldState};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Feasibility {
    /// All preconditions are already satisfied in `WorldState`.
    Ready,
    /// Some preconditions are missing, but a finite Horn-clause chain of approved
    /// tools establishes them in topological order (earliest prerequisite first).
    Reachable {
        missing: Vec<String>,
        prerequisite_chain: Vec<String>,
        depth: usize,
    },
    /// Unsatisfiable under current world state, mode, or granted scopes.
    Blocked { reason: String },
}

impl Feasibility {
    pub fn is_feasible(&self) -> bool {
        !matches!(self, Self::Blocked { .. })
    }

    pub fn depth(&self) -> usize {
        match self {
            Self::Ready => 0,
            Self::Reachable { depth, .. } => *depth,
            Self::Blocked { .. } => usize::MAX,
        }
    }

    pub fn prerequisites(&self) -> &[String] {
        match self {
            Self::Reachable {
                prerequisite_chain, ..
            } => prerequisite_chain.as_slice(),
            _ => &[],
        }
    }
}

/// Checks hierarchical `MiniScope` capability subsumption:
/// - `admin:<dom>` subsumes `write:<dom>` and `read:<dom>`
/// - `write:<dom>` subsumes `read:<dom>`
/// - `<verb>:*` subsumes `<verb>:<dom>` (and lower verbs on any domain)
pub fn scope_satisfied(granted: &BTreeSet<String>, required: &str) -> bool {
    if granted.is_empty() {
        // Empty scope set means unconstrained mode (explicit scopes not configured).
        return true;
    }
    if granted.contains(required) || granted.contains("*") || granted.contains("admin:*") {
        return true;
    }
    let Some((req_verb, req_domain)) = required.split_once(':') else {
        return false;
    };
    let req_rank = verb_rank(req_verb);
    for g in granted {
        let Some((g_verb, g_domain)) = g.split_once(':') else {
            continue;
        };
        let domain_match = g_domain == "*" || g_domain == req_domain;
        if domain_match && verb_rank(g_verb) >= req_rank {
            return true;
        }
    }
    false
}

fn verb_rank(verb: &str) -> u8 {
    match verb {
        "read" => 1,
        "write" => 2,
        "admin" => 3,
        _ => 0,
    }
}

/// Formal Horn-clause precondition gate and backward-chaining planner.
#[derive(Debug, Clone)]
pub struct LogicEngine {
    pub max_chain_depth: usize,
}

impl Default for LogicEngine {
    fn default() -> Self {
        Self { max_chain_depth: 3 }
    }
}

impl LogicEngine {
    pub fn new(max_chain_depth: usize) -> Self {
        Self { max_chain_depth }
    }

    /// Evaluates feasibility for every tool in `tools` against `world`.
    pub fn evaluate_all(
        &self,
        tools: &[&ToolDescriptor],
        world: &WorldState,
    ) -> BTreeMap<String, Feasibility> {
        let targets: Vec<&str> = tools.iter().map(|t| t.id.as_str()).collect();
        self.evaluate_targets(tools, &targets, world)
    }

    /// Evaluates feasibility lazily for `target_ids` (while building the Horn-clause
    /// provider graph over all approved `tools`), avoiding unnecessary backward-chaining
    /// on thousands of irrelevant background tools.
    pub fn evaluate_targets(
        &self,
        tools: &[&ToolDescriptor],
        target_ids: &[&str],
        world: &WorldState,
    ) -> BTreeMap<String, Feasibility> {
        let by_id: BTreeMap<&str, &ToolDescriptor> =
            tools.iter().map(|t| (t.id.as_str(), *t)).collect();

        // Build inverted index: predicate -> list of candidate provider tool IDs
        // that pass static mode & scope checks.
        let mut providers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        let mut static_block: BTreeMap<&str, String> = BTreeMap::new();

        for tool in tools {
            if let Some(reason) = check_static_constraints(tool, world) {
                static_block.insert(tool.id.as_str(), reason);
                continue;
            }
            for eff in &tool.add_effects {
                providers
                    .entry(eff.as_str())
                    .or_default()
                    .push(tool.id.as_str());
            }
        }

        let mut results = BTreeMap::new();
        for &tid in target_ids {
            let Some(&tool) = by_id.get(tid) else {
                continue;
            };
            if let Some(reason) = static_block.get(tid) {
                results.insert(
                    tool.id.clone(),
                    Feasibility::Blocked {
                        reason: reason.clone(),
                    },
                );
                continue;
            }

            let missing: Vec<String> = tool
                .preconditions
                .iter()
                .filter(|p| !world.has(p))
                .cloned()
                .collect();

            if missing.is_empty() {
                results.insert(tool.id.clone(), Feasibility::Ready);
                continue;
            }

            let mut visiting = BTreeSet::new();
            visiting.insert(tool.id.as_str());
            match self.resolve_predicates(
                &missing,
                world,
                &by_id,
                &providers,
                &mut visiting,
                self.max_chain_depth,
            ) {
                Some((chain, depth)) => {
                    results.insert(
                        tool.id.clone(),
                        Feasibility::Reachable {
                            missing,
                            prerequisite_chain: chain,
                            depth,
                        },
                    );
                }
                None => {
                    results.insert(
                        tool.id.clone(),
                        Feasibility::Blocked {
                            reason: format!(
                                "unsatisfiable preconditions: [{}]",
                                missing.join(", ")
                            ),
                        },
                    );
                }
            }
        }

        results
    }

    /// Recursively backward-chains a conjunction of missing predicates via Horn clauses.
    /// Returns `(topologically_ordered_unique_chain, max_depth)` if every predicate is achievable.
    fn resolve_predicates<'a>(
        &self,
        predicates: &[String],
        world: &WorldState,
        by_id: &BTreeMap<&'a str, &'a ToolDescriptor>,
        providers: &BTreeMap<&'a str, Vec<&'a str>>,
        visiting: &mut BTreeSet<&'a str>,
        remaining_depth: usize,
    ) -> Option<(Vec<String>, usize)> {
        if predicates.is_empty() {
            return Some((Vec::new(), 0));
        }
        if remaining_depth == 0 {
            return None;
        }

        let mut combined_chain: Vec<String> = Vec::new();
        let mut seen_in_chain: BTreeSet<String> = BTreeSet::new();
        let mut max_depth = 0usize;

        // Track predicates established earlier in this conjunction so shared
        // prerequisites are reused cleanly without duplicate providers.
        let mut established: BTreeSet<String> = world.predicates.clone();

        for pred in predicates {
            if established.contains(pred) {
                continue;
            }
            let candidates = providers.get(pred.as_str())?;

            // Pick the shortest-depth, lowest-cost valid provider for `pred`.
            let mut best_choice: Option<(Vec<String>, usize, u8, &'a ToolDescriptor)> = None;

            for &cand_id in candidates {
                if visiting.contains(cand_id) {
                    continue;
                }
                let Some(&cand_tool) = by_id.get(cand_id) else {
                    continue;
                };

                let sub_missing: Vec<String> = cand_tool
                    .preconditions
                    .iter()
                    .filter(|p| !established.contains(p.as_str()))
                    .cloned()
                    .collect();

                visiting.insert(cand_id);
                let resolved = if sub_missing.is_empty() {
                    Some((Vec::new(), 1))
                } else {
                    self.resolve_predicates(
                        &sub_missing,
                        world,
                        by_id,
                        providers,
                        visiting,
                        remaining_depth - 1,
                    )
                    .map(|(sub_chain, sub_d)| (sub_chain, sub_d + 1))
                };
                visiting.remove(cand_id);

                if let Some((mut sub_chain, depth)) = resolved {
                    sub_chain.push(cand_id.to_string());
                    let cost_rank = cand_tool.annotations.cost_tier as u8;
                    let is_better = match &best_choice {
                        None => true,
                        Some((best_chain, best_d, best_cost, _)) => {
                            (depth, sub_chain.len(), cost_rank)
                                < (*best_d, best_chain.len(), *best_cost)
                        }
                    };
                    if is_better {
                        best_choice = Some((sub_chain, depth, cost_rank, cand_tool));
                    }
                }
            }

            let (chosen_chain, depth, _, chosen_tool) = best_choice?;
            max_depth = max_depth.max(depth);
            for step in chosen_chain {
                if seen_in_chain.insert(step.clone()) {
                    if let Some(&t) = by_id.get(step.as_str()) {
                        for eff in &t.add_effects {
                            established.insert(eff.clone());
                        }
                    }
                    combined_chain.push(step);
                }
            }
            for eff in &chosen_tool.add_effects {
                established.insert(eff.clone());
            }
        }

        Some((combined_chain, max_depth))
    }
}

fn check_static_constraints(tool: &ToolDescriptor, world: &WorldState) -> Option<String> {
    if world.read_only_mode && !tool.annotations.read_only {
        return Some("read-only mode blocks mutating tool".to_string());
    }
    for req_scope in &tool.annotations.required_scopes {
        if !scope_satisfied(&world.granted_scopes, req_scope) {
            return Some(format!("missing required capability scope '{req_scope}'"));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ParamSpec, ParamType, ToolAnnotations, ToolSource};

    fn mk_tool(
        ns: &str,
        name: &str,
        pre: &[&str],
        add: &[&str],
        ann: ToolAnnotations,
    ) -> ToolDescriptor {
        ToolDescriptor::new(
            ns,
            name,
            "1.0.0",
            name,
            vec![ParamSpec::required("arg", ParamType::Str, "arg")],
            "Result",
            ann,
            ToolSource::Native,
        )
        .with_preconditions(pre)
        .with_effects(add, &[])
    }

    #[test]
    fn backward_chaining_discovers_multi_hop_prerequisites() {
        let auth = mk_tool(
            "github",
            "auth",
            &["env:network"],
            &["auth:github"],
            ToolAnnotations::external_read(),
        );
        let commit = mk_tool(
            "git",
            "commit",
            &["env:git_repo"],
            &["git:committed"],
            ToolAnnotations::mutating_local(),
        );
        let push = mk_tool(
            "git",
            "push",
            &["git:committed", "auth:github"],
            &["git:branch_pushed"],
            ToolAnnotations::external_write(),
        );
        let pr = mk_tool(
            "github",
            "create_pr",
            &["git:branch_pushed", "auth:github"],
            &["github:pr_open"],
            ToolAnnotations::external_write(),
        );
        let k8s = mk_tool(
            "k8s",
            "deploy",
            &["env:kubeconfig"],
            &["k8s:deployed"],
            ToolAnnotations::external_write(),
        );

        let tools = vec![&auth, &commit, &push, &pr, &k8s];
        let world = WorldState::new().with_predicates(&["env:git_repo", "env:network"]);
        let engine = LogicEngine::default();
        let res = engine.evaluate_all(&tools, &world);

        assert_eq!(res["github.auth"], Feasibility::Ready);
        assert!(matches!(res["k8s.deploy"], Feasibility::Blocked { .. }));

        match &res["github.create_pr"] {
            Feasibility::Reachable {
                prerequisite_chain, ..
            } => {
                // Must include auth, commit, and push before create_pr (push after commit & auth).
                assert!(prerequisite_chain.contains(&"github.auth".to_string()));
                assert!(prerequisite_chain.contains(&"git.commit".to_string()));
                assert!(prerequisite_chain.contains(&"git.push".to_string()));
                let pos_commit = prerequisite_chain
                    .iter()
                    .position(|s| s == "git.commit")
                    .unwrap_or(99);
                let pos_push = prerequisite_chain
                    .iter()
                    .position(|s| s == "git.push")
                    .unwrap_or(0);
                assert!(pos_commit < pos_push);
            }
            other => panic!("expected Reachable, got {other:?}"),
        }
    }

    #[test]
    fn miniscope_hierarchy_subsumes_lower_privileges() {
        let mut scopes = BTreeSet::new();
        scopes.insert("write:github".to_string());
        assert!(scope_satisfied(&scopes, "read:github"));
        assert!(scope_satisfied(&scopes, "write:github"));
        assert!(!scope_satisfied(&scopes, "admin:github"));
        assert!(!scope_satisfied(&scopes, "read:postgres"));
    }
}
