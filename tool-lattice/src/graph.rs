//! Iteration 4a: Directed Markov Tool Transition Graph (`ToolNet`) +
//! Beta-Bernoulli Bayesian Reliability Circuit Breaker.
//!
//! Learns sequential workflow priors online from executed tool trajectories and
//! automatically downweights flaky/failing endpoints without manual rules.

use std::collections::BTreeMap;

use crate::error::{LatticeError, Result};
use crate::types::JsonValue;

#[derive(Debug, Clone, Copy)]
pub struct ToolHealthStats {
    pub alpha: f64,
    pub beta: f64,
    pub consecutive_failures: u32,
}

impl Default for ToolHealthStats {
    fn default() -> Self {
        // Optimistic Beta(3.0, 0.5) prior -> initial health ~0.857.
        Self {
            alpha: 3.0,
            beta: 0.5,
            consecutive_failures: 0,
        }
    }
}

impl ToolHealthStats {
    pub fn posterior_mean(&self) -> f64 {
        self.alpha / (self.alpha + self.beta)
    }

    pub fn is_circuit_open(&self) -> bool {
        self.consecutive_failures >= 3 && self.posterior_mean() < 0.35
    }
}

#[derive(Debug, Clone, Default)]
pub struct ToolTransitionGraph {
    /// Directed weighted transitions `(from_tool, to_tool) -> weight`.
    edges: BTreeMap<(String, String), f64>,
    /// Per-tool Bayesian reliability posterior.
    health: BTreeMap<String, ToolHealthStats>,
}

impl ToolTransitionGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seeds a prior workflow edge (e.g., from historical trace mining).
    pub fn add_prior_edge(&mut self, from: &str, to: &str, weight: f64) {
        if weight > 0.0 {
            let entry = self
                .edges
                .entry((from.to_string(), to.to_string()))
                .or_insert(0.0);
            *entry += weight;
        }
    }

    /// Online update after executing `tool_id` following optional `prev_tool`.
    pub fn record_outcome(&mut self, prev_tool: Option<&str>, tool_id: &str, success: bool) {
        let stats = self.health.entry(tool_id.to_string()).or_default();
        if success {
            stats.alpha += 1.0;
            stats.consecutive_failures = 0;
        } else {
            // Asymmetric failure penalty so broken endpoints degrade rapidly.
            stats.beta += 1.5;
            stats.consecutive_failures = stats.consecutive_failures.saturating_add(1);
        }

        if let Some(prev) = prev_tool {
            let key = (prev.to_string(), tool_id.to_string());
            let edge = self.edges.entry(key).or_insert(0.0);
            if success {
                *edge = (*edge * 0.95) + 1.0;
            } else {
                *edge *= 0.5;
            }
        }
    }

    /// Returns Bayesian health multiplier in `(0, 1]` (heavily penalized if circuit is open).
    pub fn health_score(&self, tool_id: &str) -> f64 {
        let stats = self.health.get(tool_id).copied().unwrap_or_default();
        if stats.is_circuit_open() {
            stats.posterior_mean() * 0.25
        } else {
            stats.posterior_mean()
        }
    }

    pub fn is_circuit_open(&self, tool_id: &str) -> bool {
        self.health
            .get(tool_id)
            .map(ToolHealthStats::is_circuit_open)
            .unwrap_or(false)
    }

    /// Laplace-smoothed Markov transition probability `P(candidate | prev_tool)` in `[0, 1]`.
    pub fn transition_prior(&self, prev_tool: Option<&str>, candidate: &str) -> f64 {
        let Some(prev) = prev_tool else {
            return 0.0;
        };
        let mut out_sum = 0.0f64;
        let mut direct = 0.0f64;
        for ((from, to), &w) in &self.edges {
            if from == prev {
                out_sum += w;
                if to == candidate {
                    direct = w;
                }
            }
        }
        if out_sum <= 1e-9 || direct <= 1e-9 {
            return 0.0;
        }
        let prob = (direct + 0.25) / (out_sum + 1.0);
        (prob * self.health_score(candidate)).clamp(0.0, 1.0)
    }

    /// Returns top-`k` predicted next tools given `prev_tool` (for speculative prefetching).
    pub fn top_successors(&self, prev_tool: &str, k: usize) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = self
            .edges
            .iter()
            .filter_map(|((from, to), _)| {
                if from == prev_tool {
                    Some((to.clone(), self.transition_prior(Some(prev_tool), to)))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        out.truncate(k);
        out
    }

    /// Serializes learned Markov transition weights and Bayesian health posteriors
    /// into a deterministic `JsonValue` for cross-session persistence.
    pub fn to_json_value(&self) -> JsonValue {
        let mut root = BTreeMap::new();

        let mut edges_arr = Vec::with_capacity(self.edges.len());
        for ((from, to), &w) in &self.edges {
            let mut eo = BTreeMap::new();
            eo.insert("from".into(), JsonValue::Str(from.clone()));
            eo.insert("to".into(), JsonValue::Str(to.clone()));
            eo.insert("weight".into(), JsonValue::Float((w * 10_000.0).round() / 10_000.0));
            edges_arr.push(JsonValue::Object(eo));
        }
        root.insert("edges".into(), JsonValue::Array(edges_arr));

        let mut health_obj = BTreeMap::new();
        for (id, st) in &self.health {
            let mut ho = BTreeMap::new();
            ho.insert("alpha".into(), JsonValue::Float(st.alpha));
            ho.insert("beta".into(), JsonValue::Float(st.beta));
            ho.insert(
                "consecutive_failures".into(),
                JsonValue::Int(st.consecutive_failures as i64),
            );
            health_obj.insert(id.clone(), JsonValue::Object(ho));
        }
        root.insert("health".into(), JsonValue::Object(health_obj));
        JsonValue::Object(root)
    }

    /// Restores a previously serialized `ToolTransitionGraph` from `JsonValue`.
    pub fn from_json_value(val: &JsonValue) -> Result<Self> {
        let root = val.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "expected JSON object for ToolTransitionGraph".into(),
        })?;
        let mut g = Self::new();
        if let Some(JsonValue::Array(edges)) = root.get("edges") {
            for item in edges {
                if let Some(eo) = item.as_object() {
                    if let (Some(f), Some(t), Some(w)) = (
                        eo.get("from").and_then(JsonValue::as_str),
                        eo.get("to").and_then(JsonValue::as_str),
                        eo.get("weight").and_then(JsonValue::as_f64),
                    ) {
                        g.edges.insert((f.to_string(), t.to_string()), w);
                    }
                }
            }
        }
        if let Some(health) = root.get("health").and_then(JsonValue::as_object) {
            for (id, hval) in health {
                if let Some(ho) = hval.as_object() {
                    let alpha = ho.get("alpha").and_then(JsonValue::as_f64).unwrap_or(3.0);
                    let beta = ho.get("beta").and_then(JsonValue::as_f64).unwrap_or(0.5);
                    let cf = ho
                        .get("consecutive_failures")
                        .and_then(JsonValue::as_i64)
                        .unwrap_or(0)
                        .max(0) as u32;
                    g.health.insert(
                        id.clone(),
                        ToolHealthStats {
                            alpha,
                            beta,
                            consecutive_failures: cf,
                        },
                    );
                }
            }
        }
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_opens_on_repeated_failures() {
        let mut g = ToolTransitionGraph::new();
        let initial = g.health_score("flaky.api");
        for _ in 0..5 {
            g.record_outcome(Some("fs.read"), "flaky.api", false);
        }
        assert!(g.is_circuit_open("flaky.api"));
        assert!(g.health_score("flaky.api") < initial * 0.2);
    }

    #[test]
    fn markov_prior_learns_sequential_workflows() {
        let mut g = ToolTransitionGraph::new();
        for _ in 0..4 {
            g.record_outcome(Some("fs.edit"), "shell.run_tests", true);
        }
        g.record_outcome(Some("fs.edit"), "slack.post", true);
        assert!(
            g.transition_prior(Some("fs.edit"), "shell.run_tests")
                > g.transition_prior(Some("fs.edit"), "slack.post")
        );
    }
}
