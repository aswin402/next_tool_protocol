//! Online Metric-Learning Alignment (`Online-Optimized Tool RAG`, `v0.0.4`).
//!
//! Learns organization-specific jargon, acronyms, and confusable-tool margins online
//! directly from real execution traces `(query, tool_id, success, hard_negatives)`
//! without requiring neural retraining or external ML frameworks:
//!
//! 1. **Per-Tool Learned Query Centroid `c_t in R^128`:** EMA-normalized dense vector
//!    pulled toward successful query embeddings and repelled on negative feedback.
//! 2. **Learned Diagonal Metric Weights `w in [0.5, 2.5]^128`:** Exact closed-form
//!    subgradient of triplet margin hinge loss `max(0, m - s(q, t+) + s(q, t-))`,
//!    amplifying embedding dimensions that separate `t+` from confusable hard negatives.
//! 3. **Confidence-Gated Lexical Alias Table `(token -> tool_id)`:** Learns zero-overlap
//!    org slang/acronyms (e.g., `"shiproom" -> slack.post_message`, `"oomkiller" -> k8s.pod_logs`)
//!    with precision gating (`pos / (pos + neg) >= 0.70`) and bounded lift so it never overfits.
//! 4. **Zero-Cold-Start-Regression & Security Dominance:** Returns exact `0.0` before any
//!    trace is recorded, and NEVER overrides symbolic `LogicEngine`, `PolicyEngine`, or
//!    `MCP-Guard`/`ETDI` quarantines.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{LatticeError, Result};
use crate::index::{tokenize_query_terms, SemanticEmbedder};
use crate::json_parse::parse_json;
use crate::types::JsonValue;

#[derive(Debug, Clone)]
pub struct ToolPrototype {
    pub centroid: Vec<f64>,
    pub success_count: u64,
    pub failure_count: u64,
    pub margin_bias: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AliasStats {
    pub pos: f64,
    pub neg: f64,
}

/// Online metric-learning & alias aligner that adapts retrieval to real usage traces.
#[derive(Debug, Clone)]
pub struct OnlineToolAligner {
    pub metric_weights: Vec<f64>,
    pub prototypes: BTreeMap<String, ToolPrototype>,
    /// `query_token -> (tool_id -> AliasStats)`
    pub token_aliases: BTreeMap<String, BTreeMap<String, AliasStats>>,
    pub total_updates: u64,
    pub triplet_margin: f64,
    pub base_lr: f64,
    pub metric_lr: f64,
}

impl Default for OnlineToolAligner {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineToolAligner {
    pub fn new() -> Self {
        Self {
            // Sized lazily on first trace so any embedder dimension (128, 256, 768, 1024+) works seamlessly.
            metric_weights: Vec::new(),
            prototypes: BTreeMap::new(),
            token_aliases: BTreeMap::new(),
            total_updates: 0,
            triplet_margin: 0.28,
            base_lr: 0.42,
            metric_lr: 0.08,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.total_updates == 0
    }

    fn ensure_dim(&mut self, dim: usize) {
        if dim > 0 && self.metric_weights.len() != dim {
            self.metric_weights = vec![1.0; dim];
        }
    }

    /// Records a real execution trace `(query, tool_id, success, hard_negatives)` and
    /// applies the exact triplet-margin subgradient + lexical alias update.
    pub fn record_trace(
        &mut self,
        query: &str,
        tool_id: &str,
        success: bool,
        hard_negatives: &[&str],
        embedder: &dyn SemanticEmbedder,
    ) {
        let q_terms = tokenize_query_terms(query);
        if q_terms.is_empty() {
            return;
        }
        let q_vec = embedder.embed(&q_terms.join(" "));
        self.ensure_dim(q_vec.len());
        self.total_updates += 1;

        // 1. Update positive/negative tool prototype centroid + margin bias.
        if success {
            let lr = {
                let entry = self
                    .prototypes
                    .entry(tool_id.to_string())
                    .or_insert_with(|| ToolPrototype {
                        centroid: q_vec.clone(),
                        success_count: 0,
                        failure_count: 0,
                        margin_bias: 0.0,
                    });
                let lr = self.base_lr / (1.0 + 0.08 * (entry.success_count as f64));
                if entry.success_count == 0 {
                    entry.centroid = q_vec.clone();
                } else {
                    for (c, &q) in entry.centroid.iter_mut().zip(q_vec.iter()) {
                        *c = (1.0 - lr) * (*c) + lr * q;
                    }
                    normalize_l2(&mut entry.centroid);
                }
                entry.success_count += 1;
                entry.margin_bias = (entry.margin_bias + 0.025).clamp(-0.15, 0.14);
                lr
            };

            // 2. Hard-negative contrastive triplet margin update + diagonal metric update.
            let pos_centroid = self
                .prototypes
                .get(tool_id)
                .map(|p| p.centroid.clone())
                .unwrap_or_else(|| q_vec.clone());
            let pos_score = self.weighted_cosine(&q_vec, &pos_centroid);

            for &neg_id in hard_negatives {
                if neg_id == tool_id {
                    continue;
                }
                let neg_centroid_opt = self.prototypes.get(neg_id).map(|p| p.centroid.clone());
                let neg_score = neg_centroid_opt
                    .as_deref()
                    .map(|c| self.weighted_cosine(&q_vec, c))
                    .unwrap_or(0.0);

                // Hinge condition: `s(q, t+) - s(q, t-) < margin`
                if pos_score - neg_score < self.triplet_margin {
                    if let Some(neg_proto) = self.prototypes.get_mut(neg_id) {
                        let repel = lr * 0.35;
                        for (c, &q) in neg_proto.centroid.iter_mut().zip(q_vec.iter()) {
                            *c -= repel * q;
                        }
                        normalize_l2(&mut neg_proto.centroid);
                        neg_proto.margin_bias = (neg_proto.margin_bias - 0.02).clamp(-0.15, 0.14);
                    }
                    if let Some(neg_c) = neg_centroid_opt {
                        for d in 0..self.metric_weights.len().min(q_vec.len()) {
                            let grad = q_vec[d] * (pos_centroid[d] - neg_c[d]);
                            self.metric_weights[d] =
                                (self.metric_weights[d] + self.metric_lr * grad).clamp(0.5, 2.5);
                        }
                    }
                }
            }

            // 3. Update distinctive query-token lexical aliases (skip ultra-generic short tokens).
            let unique_terms: BTreeSet<&str> = q_terms
                .iter()
                .map(String::as_str)
                .filter(|t| t.len() >= 3 && !is_generic_alias_stopword(t))
                .collect();
            for term in &unique_terms {
                let tool_map = self.token_aliases.entry((*term).to_string()).or_default();
                let st = tool_map.entry(tool_id.to_string()).or_default();
                st.pos += 1.0;

                for &neg_id in hard_negatives {
                    if neg_id != tool_id {
                        let nst = tool_map.entry(neg_id.to_string()).or_default();
                        nst.neg += 0.65;
                    }
                }
            }
        } else {
            // Negative trace: repel chosen tool centroid and penalize its token aliases.
            if let Some(proto) = self.prototypes.get_mut(tool_id) {
                let repel = 0.25;
                for (c, &q) in proto.centroid.iter_mut().zip(q_vec.iter()) {
                    *c -= repel * q;
                }
                normalize_l2(&mut proto.centroid);
                proto.failure_count += 1;
                proto.margin_bias = (proto.margin_bias - 0.04).clamp(-0.15, 0.14);
            }
            for term in &q_terms {
                if let Some(tool_map) = self.token_aliases.get_mut(term) {
                    if let Some(st) = tool_map.get_mut(tool_id) {
                        st.neg += 1.0;
                    }
                }
            }
        }
    }

    /// Computes bounded online alignment boost for `(query, tool_id)`.
    /// Returns exact `0.0` when no relevant traces have been recorded.
    pub fn alignment_boost(
        &self,
        q_terms: &[String],
        q_vec: &[f64],
        tool_id: &str,
    ) -> f64 {
        self.alignment_boost_with_oov(q_terms, q_vec, tool_id, |_| false)
    }

    /// Computes online alignment boost with OOV-IDF dominance awareness:
    /// when a query contains an out-of-vocabulary org-jargon term (`is_oov(term) == true`,
    /// i.e., `df == 0` in the static catalog) that maps uniquely with high precision
    /// (`>= 0.80`) to `tool_id`, it receives maximum-IDF equivalence so incidental
    /// single-word BM25 hits (e.g., `"green"`, `"read"`) cannot hijack the query!
    pub fn alignment_boost_with_oov<F>(
        &self,
        q_terms: &[String],
        q_vec: &[f64],
        tool_id: &str,
        is_oov: F,
    ) -> f64
    where
        F: Fn(&str) -> bool,
    {
        if self.total_updates == 0 {
            return 0.0;
        }

        // Component A: Learned Mahalanobis-diagonal prototype affinity (requires >= 1 success).
        let proto_boost = if let Some(proto) = self.prototypes.get(tool_id) {
            let sim = self.weighted_cosine(q_vec, &proto.centroid);
            let conf = (proto.success_count as f64) / ((proto.success_count as f64) + 1.0);
            if sim > 0.32 {
                conf * ((sim - 0.25).max(0.0) * 0.42 + proto.margin_bias.max(0.0))
            } else if proto.margin_bias < 0.0 {
                proto.margin_bias * 0.5
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Component B: Confidence-gated distinctive lexical alias lift + symmetric hard-negative suppression.
        let mut best_alias = 0.0f64;
        let mut best_oov_alias = 0.0f64;
        let mut matched_aliases = 0usize;
        let mut neg_penalty = 0.0f64;
        for term in q_terms {
            if let Some(tool_map) = self.token_aliases.get(term) {
                if let Some(st) = tool_map.get(tool_id) {
                    let total = st.pos + st.neg;
                    if st.pos >= 1.0 && total > 0.0 {
                        let precision = st.pos / total;
                        // Specificity across tools: prefer aliases distinctive to 1-2 tools.
                        let active_tools = tool_map
                            .values()
                            .filter(|s| s.pos >= 1.0 && s.pos / (s.pos + s.neg).max(1e-9) >= 0.65)
                            .count()
                            .max(1);
                        let specificity = 1.0 / (active_tools as f64).sqrt();
                        if precision >= 0.70 {
                            let strength = ((st.pos / (st.pos + 0.60)) * precision * specificity)
                                .clamp(0.0, 1.0);
                            if strength > best_alias {
                                best_alias = strength;
                            }
                            if active_tools == 1 && precision >= 0.80 && is_oov(term) {
                                let oov_str = ((st.pos / (st.pos + 0.25)) * precision).clamp(0.0, 1.0);
                                if oov_str > best_oov_alias {
                                    best_oov_alias = oov_str;
                                }
                            }
                            matched_aliases += 1;
                        }
                    } else if st.pos < 0.5 && st.neg >= 0.60 {
                        // Symmetric contrastive suppression for recorded hard negatives!
                        neg_penalty += (st.neg / (st.neg + 1.0)) * 0.24;
                    }
                }
            }
        }
        let multi_alias_bonus = if matched_aliases >= 2 { 0.14 } else { 0.0 };
        let alias_boost = (best_alias * 0.44 + multi_alias_bonus)
            .max(best_oov_alias * 0.94)
            .min(0.95);

        (proto_boost + alias_boost - neg_penalty.min(0.32)).clamp(-0.32, 0.98)
    }

    /// Learned word-aspect coverage in `[0, 1]` for a single query term, allowing
    /// submodular Aspect Facility Location to credit org-specific learned jargon.
    pub fn aspect_alias_coverage(&self, term: &str, tool_id: &str) -> f64 {
        let Some(tool_map) = self.token_aliases.get(term) else {
            return 0.0;
        };
        let Some(st) = tool_map.get(tool_id) else {
            return 0.0;
        };
        let total = st.pos + st.neg;
        if st.pos >= 1.0 && total > 0.0 {
            let precision = st.pos / total;
            if precision >= 0.70 {
                return ((st.pos / (st.pos + 0.60)) * precision).clamp(0.0, 1.0);
            }
        }
        0.0
    }

    /// Returns top-`k` candidate tool IDs that have strong learned alignment for `query`,
    /// ensuring zero-BM25-overlap jargon/acronym queries enter the Goldilocks Top-M funnel!
    pub fn top_aligned_candidates(
        &self,
        q_terms: &[String],
        q_vec: &[f64],
        limit: usize,
    ) -> Vec<(String, f64)> {
        if self.total_updates == 0 || limit == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(String, f64)> = self
            .prototypes
            .keys()
            .filter_map(|id| {
                let boost = self.alignment_boost(q_terms, q_vec, id);
                if boost >= 0.14 {
                    Some((id.clone(), boost))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(limit);
        scored
    }

    /// Serializes learned metric weights, centroids, and aliases to canonical JSON
    /// so online alignment persists cleanly across agent restarts.
    pub fn to_json(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert(
            "total_updates".into(),
            JsonValue::Int(self.total_updates as i64),
        );
        root.insert(
            "metric_weights".into(),
            JsonValue::Array(
                self.metric_weights
                    .iter()
                    .map(|&x| JsonValue::Float((x * 10_000.0).round() / 10_000.0))
                    .collect(),
            ),
        );

        let mut protos_obj = BTreeMap::new();
        for (id, p) in &self.prototypes {
            let mut po = BTreeMap::new();
            po.insert("success_count".into(), JsonValue::Int(p.success_count as i64));
            po.insert("failure_count".into(), JsonValue::Int(p.failure_count as i64));
            po.insert(
                "margin_bias".into(),
                JsonValue::Float((p.margin_bias * 10_000.0).round() / 10_000.0),
            );
            po.insert(
                "centroid".into(),
                JsonValue::Array(
                    p.centroid
                        .iter()
                        .map(|&x| JsonValue::Float((x * 10_000.0).round() / 10_000.0))
                        .collect(),
                ),
            );
            protos_obj.insert(id.clone(), JsonValue::Object(po));
        }
        root.insert("prototypes".into(), JsonValue::Object(protos_obj));

        let mut aliases_obj = BTreeMap::new();
        for (tok, map) in &self.token_aliases {
            let mut m = BTreeMap::new();
            for (tid, st) in map {
                let mut so = BTreeMap::new();
                so.insert("pos".into(), JsonValue::Float(st.pos));
                so.insert("neg".into(), JsonValue::Float(st.neg));
                m.insert(tid.clone(), JsonValue::Object(so));
            }
            aliases_obj.insert(tok.clone(), JsonValue::Object(m));
        }
        root.insert("token_aliases".into(), JsonValue::Object(aliases_obj));

        JsonValue::Object(root).to_canonical_json()
    }

    /// Restores a previously serialized `OnlineToolAligner` snapshot.
    pub fn from_json(text: &str) -> Result<Self> {
        let parsed = parse_json(text)?;
        let root = parsed.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "expected JSON object for OnlineToolAligner".into(),
        })?;
        let mut aligner = Self::new();
        aligner.total_updates = root
            .get("total_updates")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            .max(0) as u64;

        if let Some(JsonValue::Array(mw)) = root.get("metric_weights") {
            let vec: Vec<f64> = mw.iter().filter_map(JsonValue::as_f64).collect();
            if !vec.is_empty() {
                aligner.metric_weights = vec;
            }
        }
        if let Some(protos) = root.get("prototypes").and_then(JsonValue::as_object) {
            for (id, val) in protos {
                if let Some(po) = val.as_object() {
                    let centroid: Vec<f64> = match po.get("centroid") {
                        Some(JsonValue::Array(arr)) => {
                            arr.iter().filter_map(JsonValue::as_f64).collect()
                        }
                        _ => Vec::new(),
                    };
                    if !centroid.is_empty() {
                        if aligner.metric_weights.is_empty() {
                            aligner.metric_weights = vec![1.0; centroid.len()];
                        }
                        aligner.prototypes.insert(
                            id.clone(),
                            ToolPrototype {
                                centroid,
                                success_count: po
                                    .get("success_count")
                                    .and_then(JsonValue::as_i64)
                                    .unwrap_or(0)
                                    .max(0) as u64,
                                failure_count: po
                                    .get("failure_count")
                                    .and_then(JsonValue::as_i64)
                                    .unwrap_or(0)
                                    .max(0) as u64,
                                margin_bias: po
                                    .get("margin_bias")
                                    .and_then(JsonValue::as_f64)
                                    .unwrap_or(0.0),
                            },
                        );
                    }
                }
            }
        }
        if let Some(aliases) = root.get("token_aliases").and_then(JsonValue::as_object) {
            for (tok, map_val) in aliases {
                if let Some(map_obj) = map_val.as_object() {
                    let mut inner = BTreeMap::new();
                    for (tid, st_val) in map_obj {
                        if let Some(so) = st_val.as_object() {
                            inner.insert(
                                tid.clone(),
                                AliasStats {
                                    pos: so.get("pos").and_then(JsonValue::as_f64).unwrap_or(0.0),
                                    neg: so.get("neg").and_then(JsonValue::as_f64).unwrap_or(0.0),
                                },
                            );
                        }
                    }
                    aligner.token_aliases.insert(tok.clone(), inner);
                }
            }
        }

        Ok(aligner)
    }

    fn weighted_cosine(&self, a: &[f64], b: &[f64]) -> f64 {
        let len = a.len().min(b.len()).min(self.metric_weights.len());
        if len == 0 {
            return 0.0;
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..len {
            let w = self.metric_weights[i];
            let wa = w * a[i];
            dot += wa * b[i];
            na += wa * wa;
            nb += b[i] * b[i];
        }
        if na <= 1e-12 || nb <= 1e-12 {
            0.0
        } else {
            (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
        }
    }
}

fn normalize_l2(v: &mut [f64]) {
    let norm_sq: f64 = v.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn is_generic_alias_stopword(t: &str) -> bool {
    matches!(
        t,
        "check"
            | "run"
            | "get"
            | "set"
            | "show"
            | "make"
            | "file"
            | "now"
            | "please"
            | "latest"
            | "current"
            | "using"
            | "against"
            | "local"
            | "prod"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::SubwordHashEmbedder;

    #[test]
    fn online_aligner_learns_zero_overlap_org_jargon_and_roundtrips_json() {
        let embedder = SubwordHashEmbedder;
        let mut aligner = OnlineToolAligner::new();

        let jargon_q = "ping shiproom that release is live";
        let q_terms = tokenize_query_terms(jargon_q);
        let q_vec = embedder.embed(&q_terms.join(" "));

        // Cold start: exact 0.0 (zero regression!)
        assert_eq!(aligner.alignment_boost(&q_terms, &q_vec, "slack.post_message"), 0.0);

        // Observe 2 successful traces distinguishing slack.post_message from mail.send_email
        aligner.record_trace(
            "ping shiproom that canary passed",
            "slack.post_message",
            true,
            &["mail.send_email"],
            &embedder,
        );
        aligner.record_trace(
            "ping shiproom with hotfix status",
            "slack.post_message",
            true,
            &["mail.send_email"],
            &embedder,
        );

        let boost_pos = aligner.alignment_boost(&q_terms, &q_vec, "slack.post_message");
        let boost_neg = aligner.alignment_boost(&q_terms, &q_vec, "mail.send_email");
        assert!(
            boost_pos >= 0.30 && boost_pos > boost_neg + 0.25,
            "expected strong learned margin: pos={boost_pos:.3}, neg={boost_neg:.3}"
        );

        // Persistence round-trip check
        let serialized = aligner.to_json();
        let restored = OnlineToolAligner::from_json(&serialized);
        assert!(restored.is_ok());
        if let Ok(r) = restored {
            let restored_boost = r.alignment_boost(&q_terms, &q_vec, "slack.post_message");
            assert!((restored_boost - boost_pos).abs() < 1e-3);
        }
    }
}
