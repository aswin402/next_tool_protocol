//! Iteration 2 (Refined in Round 2): Multi-Field TDWA-BM25+ & Subword Dense
//! Semantic Hybrid Index with Anti-Pattern Suppression, Cached Token Budgets,
//! and Fast Inverted-Posting Retrieval for Sub-Millisecond Scaling at N=2,500+.

use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::{compile_tool, CompileOptions};
use crate::crypto::fnv1a_64;
use crate::types::ToolDescriptor;

pub const EMBED_DIM: usize = 128;

/// Pluggable dense embedding interface so production harnesses can swap in
/// local ONNX/Ollama/API neural embedders while tests and edge deployments
/// work with zero external dependencies.
pub trait SemanticEmbedder: Send + Sync {
    fn embed(&self, text: &str) -> Vec<f64>;
}

/// Zero-dependency deterministic subword (char 3-gram + word token) signed
/// random-projection embedder (CountSketch feature hashing, L2-normalized).
#[derive(Debug, Clone, Copy, Default)]
pub struct SubwordHashEmbedder;

impl SemanticEmbedder for SubwordHashEmbedder {
    fn embed(&self, text: &str) -> Vec<f64> {
        let mut vec = vec![0.0f64; EMBED_DIM];
        let terms = tokenize_terms(text);

        for term in &terms {
            add_hashed_feature(&mut vec, term.as_bytes(), 2.0);
            let bytes = term.as_bytes();
            if bytes.len() >= 3 {
                for gram in bytes.windows(3) {
                    add_hashed_feature(&mut vec, gram, 0.85);
                }
            }
        }

        l2_normalize(&mut vec);
        vec
    }
}

fn add_hashed_feature(vec: &mut [f64], feature: &[u8], weight: f64) {
    let h1 = fnv1a_64(feature);
    let idx1 = (h1 as usize) % vec.len();
    let sign1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx1] += sign1 * weight;

    let mut salted = Vec::with_capacity(feature.len() + 1);
    salted.push(0x5a);
    salted.extend_from_slice(feature);
    let h2 = fnv1a_64(&salted);
    let idx2 = (h2 as usize) % vec.len();
    let sign2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx2] += sign2 * (weight * 0.5);
}

fn l2_normalize(vec: &mut [f64]) {
    let norm_sq: f64 = vec.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x * y)
        .sum::<f64>()
        .clamp(-1.0, 1.0)
}

/// Tunable multi-field weights inspired by ScaleMCP's Tool Document Weighted Average (TDWA).
#[derive(Debug, Clone, Copy)]
pub struct FieldWeights {
    pub name: f64,
    pub namespace: f64,
    pub synthetic_queries: f64,
    pub description: f64,
    pub params: f64,
    pub bm25_alpha: f64,
    pub anti_pattern_lambda: f64,
}

impl Default for FieldWeights {
    fn default() -> Self {
        Self {
            name: 3.2,
            namespace: 2.2,
            synthetic_queries: 2.3,
            description: 1.5,
            params: 0.9,
            bm25_alpha: 0.74,
            anti_pattern_lambda: 0.90,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IndexedTool {
    pub id: String,
    pub namespace: String,
    pub weighted_tf: BTreeMap<String, f64>,
    /// Individual tokenized anti-pattern phrases (keeps per-phrase precision & exclusive-term checks).
    pub anti_phrases: Vec<(Vec<String>, Vec<f64>)>,
    pub doc_len: f64,
    pub tdwa_embedding: Vec<f64>,
    pub term_set: BTreeSet<String>,
    /// Precomputed TSCG compact wire token count (eliminates per-query recompilation!).
    pub compact_tokens: usize,
    /// Precomputed verbose OpenAI/MCP JSON Schema token count.
    pub verbose_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelevanceBreakdown {
    pub tool_id: String,
    pub bm25_norm: f64,
    pub semantic_sim: f64,
    pub anti_penalty: f64,
    pub final_score: f64,
}

/// Multi-field hybrid BM25+ + TDWA dense vector index backed by contiguous storage
/// and an inverted posting table for sub-millisecond retrieval across thousands of tools.
#[derive(Debug, Clone)]
pub struct HybridToolIndex {
    weights: FieldWeights,
    tools: Vec<IndexedTool>,
    id_to_idx: BTreeMap<String, usize>,
    /// Inverted index: term -> Vec<(tool_idx, weighted_tf)> for O(postings) BM25+!
    postings: BTreeMap<String, Vec<(usize, f64)>>,
    df: BTreeMap<String, usize>,
    avg_doc_len: f64,
}

impl HybridToolIndex {
    pub fn build(
        tools: &[&ToolDescriptor],
        embedder: &dyn SemanticEmbedder,
        weights: FieldWeights,
    ) -> Self {
        let compile_opts = CompileOptions::default();
        let mut indexed = Vec::with_capacity(tools.len());
        let mut id_to_idx = BTreeMap::new();
        let mut postings: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
        let mut df: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_len = 0.0f64;

        for (slot, tool) in tools.iter().enumerate() {
            let mut weighted_tf: BTreeMap<String, f64> = BTreeMap::new();
            let mut term_set = BTreeSet::new();

            add_field_terms(&mut weighted_tf, &mut term_set, &tool.name, weights.name);
            add_field_terms(
                &mut weighted_tf,
                &mut term_set,
                &tool.namespace,
                weights.namespace,
            );
            add_field_terms(
                &mut weighted_tf,
                &mut term_set,
                &tool.description,
                weights.description,
            );
            for sq in &tool.synthetic_queries {
                add_field_terms(&mut weighted_tf, &mut term_set, sq, weights.synthetic_queries);
            }
            for param in &tool.params {
                add_field_terms(&mut weighted_tf, &mut term_set, &param.name, weights.params);
                add_field_terms(
                    &mut weighted_tf,
                    &mut term_set,
                    &param.description,
                    weights.params * 0.5,
                );
            }

            let mut anti_phrases = Vec::new();
            for ap in &tool.anti_patterns {
                let terms = tokenize_terms(ap);
                if !terms.is_empty() {
                    let emb = embedder.embed(ap);
                    anti_phrases.push((terms, emb));
                }
            }

            for (term, &tf) in &weighted_tf {
                *df.entry(term.clone()).or_insert(0) += 1;
                postings.entry(term.clone()).or_default().push((slot, tf));
            }

            let doc_len: f64 = weighted_tf.values().sum::<f64>().max(1.0);
            total_len += doc_len;

            // ScaleMCP TDWA multi-field weighted embedding.
            let e_name = embedder.embed(&format!("{} {}", tool.namespace, tool.name));
            let e_desc = embedder.embed(&tool.description);
            let e_sq = if tool.synthetic_queries.is_empty() {
                vec![0.0; e_name.len()]
            } else {
                embedder.embed(&tool.synthetic_queries.join(" "))
            };
            let mut tdwa = vec![0.0; e_name.len()];
            for i in 0..tdwa.len() {
                tdwa[i] = 0.45 * e_name[i] + 0.30 * e_desc[i] + 0.25 * e_sq[i];
            }
            l2_normalize(&mut tdwa);

            let compiled = compile_tool(tool, compile_opts);

            id_to_idx.insert(tool.id.clone(), slot);
            indexed.push(IndexedTool {
                id: tool.id.clone(),
                namespace: tool.namespace.clone(),
                weighted_tf,
                anti_phrases,
                doc_len,
                tdwa_embedding: tdwa,
                term_set,
                compact_tokens: compiled.compact_tokens,
                verbose_tokens: compiled.verbose_json_tokens,
            });
        }

        let avg_doc_len = if indexed.is_empty() {
            1.0
        } else {
            total_len / (indexed.len() as f64)
        };

        Self {
            weights,
            tools: indexed,
            id_to_idx,
            postings,
            df,
            avg_doc_len,
        }
    }

    pub fn compact_tokens(&self, tool_id: &str) -> Option<usize> {
        self.id_to_idx
            .get(tool_id)
            .map(|&i| self.tools[i].compact_tokens)
    }

    pub fn verbose_tokens(&self, tool_id: &str) -> Option<usize> {
        self.id_to_idx
            .get(tool_id)
            .map(|&i| self.tools[i].verbose_tokens)
    }

    pub fn doc_freq(&self, term: &str) -> usize {
        *self.df.get(term).unwrap_or(&0)
    }

    pub fn idf(&self, term: &str) -> f64 {
        let n = self.tools.len().max(1) as f64;
        let doc_freq = *self.df.get(term).unwrap_or(&0) as f64;
        (1.0 + (n - doc_freq + 0.5) / (doc_freq + 0.5)).ln()
    }

    /// Extracts distinct IDF-weighted intent aspects from a natural-language query.
    pub fn extract_query_aspects(&self, query: &str) -> Vec<(String, f64)> {
        let mut seen = BTreeSet::new();
        let mut aspects = Vec::new();
        for term in tokenize_query_terms(query) {
            if seen.insert(term.clone()) {
                let weight = self.idf(&term).max(0.35);
                aspects.push((term, weight));
            }
        }
        aspects
    }

    /// Computes how strongly `tool_id` covers a specific query aspect in `[0, 1]`.
    pub fn aspect_coverage(&self, tool_id: &str, aspect: &str) -> f64 {
        let Some(&idx) = self.id_to_idx.get(tool_id) else {
            return 0.0;
        };
        let entry = &self.tools[idx];
        if let Some(&tf) = entry.weighted_tf.get(aspect) {
            return (tf / (tf + 1.5)).clamp(0.0, 1.0);
        }
        if aspect.len() >= 4 {
            for term in &entry.term_set {
                if term.len() >= 4
                    && (term.starts_with(aspect) || aspect.starts_with(term.as_str()))
                {
                    return 0.65;
                }
            }
        }
        0.0
    }

    /// Pairwise sibling confusion similarity in `[0, 1]` between two tools.
    pub fn tool_similarity(&self, id_a: &str, id_b: &str) -> f64 {
        let (Some(&ia), Some(&ib)) = (self.id_to_idx.get(id_a), self.id_to_idx.get(id_b)) else {
            return 0.0;
        };
        let a = &self.tools[ia];
        let b = &self.tools[ib];
        let cos = cosine_similarity(&a.tdwa_embedding, &b.tdwa_embedding).max(0.0);
        let inter = a.term_set.intersection(&b.term_set).count();
        let union = a.term_set.union(&b.term_set).count();
        let jaccard = if union > 0 {
            inter as f64 / union as f64
        } else {
            0.0
        };
        let raw_sim = (0.55 * cos + 0.45 * jaccard).clamp(0.0, 1.0);
        let verb_a = extract_action_verb(&a.id);
        let verb_b = extract_action_verb(&b.id);
        let same_verb = verb_a.is_some() && verb_a == verb_b;
        if a.namespace != b.namespace && same_verb {
            (raw_sim * 1.15).clamp(0.0, 1.0)
        } else {
            raw_sim
        }
    }

    /// Scores a restricted candidate subset `subset_ids` against a single intent clause
    /// (normalized to `[0, 1]` relative to the strongest match in `subset_ids`), powering
    /// submodular Clause-Level Facility Location in O(|subset|).
    pub fn score_clause_subset(
        &self,
        clause: &str,
        subset_ids: &[String],
        embedder: &dyn SemanticEmbedder,
    ) -> BTreeMap<String, f64> {
        let q_terms = tokenize_query_terms(clause);
        if q_terms.is_empty() || subset_ids.is_empty() {
            return BTreeMap::new();
        }
        let q_vec = embedder.embed(&q_terms.join(" "));
        let k1 = 1.2f64;
        let b = 0.65f64;
        let delta_plus = 0.5f64;

        let mut raw_bm25: Vec<f64> = Vec::with_capacity(subset_ids.len());
        let mut max_bm25 = 0.0f64;

        for id in subset_ids {
            let mut bm25 = 0.0f64;
            if let Some(&slot) = self.id_to_idx.get(id) {
                let entry = &self.tools[slot];
                for term in &q_terms {
                    if let Some(&tf) = entry.weighted_tf.get(term) {
                        let idf = self.idf(term);
                        let denom = tf + k1 * (1.0 - b + b * (entry.doc_len / self.avg_doc_len));
                        bm25 += idf * (((tf * (k1 + 1.0)) / denom) + delta_plus);
                    }
                }
            }
            if bm25 > max_bm25 {
                max_bm25 = bm25;
            }
            raw_bm25.push(bm25);
        }

        // Confidence-scaled adaptive hybrid fusion: when lexical BM25 signal is sparse
        // or absent (zero-lexical-overlap human paraphrases), smoothly shift weight onto
        // dense semantic similarity instead of letting 1 incidental word saturate to 1.0!
        let lex_conf = if max_bm25 > 1e-9 {
            max_bm25 / (max_bm25 + 4.0)
        } else {
            0.0
        };
        let alpha_eff = self.weights.bm25_alpha * lex_conf;

        let mut out = BTreeMap::new();
        for (i, id) in subset_ids.iter().enumerate() {
            let Some(&slot) = self.id_to_idx.get(id) else {
                continue;
            };
            let entry = &self.tools[slot];
            let bm25_norm = if max_bm25 > 1e-9 {
                raw_bm25[i] / max_bm25
            } else {
                0.0
            };
            let sem_sim = cosine_similarity(&q_vec, &entry.tdwa_embedding).max(0.0);
            let base = alpha_eff * bm25_norm + (1.0 - alpha_eff) * sem_sim;
            let anti_penalty = if base > 0.05 && !entry.anti_phrases.is_empty() {
                compute_anti_penalty(&q_terms, &q_vec, entry, self)
            } else {
                0.0
            };
            let score = (base * (1.0 - 0.65 * anti_penalty)
                - self.weights.anti_pattern_lambda * 0.35 * anti_penalty)
                .clamp(0.0, 1.0);
            out.insert(id.clone(), score);
        }
        out
    }

    /// Fast top-`limit` candidate scoring using the inverted posting list for BM25+
    /// + TDWA dense cosine + anti-pattern suppression.
    pub fn score_top_candidates(
        &self,
        query: &str,
        embedder: &dyn SemanticEmbedder,
        limit: usize,
    ) -> Vec<RelevanceBreakdown> {
        let q_terms = tokenize_query_terms(query);
        let q_vec = embedder.embed(&q_terms.join(" "));
        let n_tools = self.tools.len();
        if n_tools == 0 {
            return Vec::new();
        }

        let mut raw_bm25 = vec![0.0f64; n_tools];
        let k1 = 1.2f64;
        let b = 0.65f64;
        let delta_plus = 0.5f64;

        // O(postings) exact BM25+ accumulation!
        let mut unique_q = BTreeSet::new();
        for term in &q_terms {
            if !unique_q.insert(term.as_str()) {
                continue;
            }
            if let Some(list) = self.postings.get(term) {
                let idf = self.idf(term);
                for &(slot, tf) in list {
                    let dl = self.tools[slot].doc_len;
                    let denom = tf + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    raw_bm25[slot] += idf * (((tf * (k1 + 1.0)) / denom) + delta_plus);
                }
            } else if term.len() >= 4 {
                // Prefix fallback via BTreeMap range scan (logarithmic!).
                for (doc_term, list) in self.postings.range(term.clone()..) {
                    if !doc_term.starts_with(term.as_str()) {
                        break;
                    }
                    let idf = self.idf(doc_term);
                    for &(slot, tf) in list {
                        raw_bm25[slot] += 0.35 * idf * (tf / (tf + 2.0));
                    }
                }
            }
        }

        let max_bm25 = raw_bm25.iter().copied().fold(0.0f64, f64::max);
        let lex_conf = if max_bm25 > 1e-9 {
            max_bm25 / (max_bm25 + 4.0)
        } else {
            0.0
        };
        let alpha_eff = self.weights.bm25_alpha * lex_conf;

        let mut scored: Vec<RelevanceBreakdown> = Vec::with_capacity(n_tools);
        for (slot, entry) in self.tools.iter().enumerate() {
            let bm25_norm = if max_bm25 > 1e-9 {
                raw_bm25[slot] / max_bm25
            } else {
                0.0
            };
            let sem_sim = cosine_similarity(&q_vec, &entry.tdwa_embedding).max(0.0);

            // Only pay anti-pattern cost for tools with meaningful positive score.
            let base = alpha_eff * bm25_norm + (1.0 - alpha_eff) * sem_sim;
            let anti_penalty = if base > 0.05 && !entry.anti_phrases.is_empty() {
                compute_anti_penalty(&q_terms, &q_vec, entry, self)
            } else {
                0.0
            };

            let final_score = (base * (1.0 - 0.62 * anti_penalty)
                - self.weights.anti_pattern_lambda * 0.38 * anti_penalty)
                .max(0.0);

            scored.push(RelevanceBreakdown {
                tool_id: entry.id.clone(),
                bm25_norm,
                semantic_sim: sem_sim,
                anti_penalty,
                final_score,
            });
        }

        scored.sort_by(|a, b| {
            b.final_score
                .partial_cmp(&a.final_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.tool_id.cmp(&b.tool_id))
        });
        if limit < scored.len() {
            scored.truncate(limit);
        }
        scored
    }

    /// Scores all indexed tools into a `BTreeMap` (convenience wrapper).
    pub fn score_all(
        &self,
        query: &str,
        embedder: &dyn SemanticEmbedder,
    ) -> BTreeMap<String, RelevanceBreakdown> {
        self.score_top_candidates(query, embedder, self.tools.len())
            .into_iter()
            .map(|r| (r.tool_id.clone(), r))
            .collect()
    }

    /// Naive single-field flat BM25 baseline with `[0, 1]`-normalized scores
    /// (ensuring apples-to-apples Shannon entropy comparisons in ablations).
    pub fn naive_bm25_top_k(&self, query: &str, k: usize) -> Vec<(String, f64)> {
        let q_terms = tokenize_terms(query);
        let mut raw = vec![0.0f64; self.tools.len()];
        for term in &q_terms {
            if let Some(list) = self.postings.get(term) {
                let idf = self.idf(term);
                for &(slot, tf) in list {
                    raw[slot] += idf * tf.ln_1p();
                }
            }
        }
        let max_s = raw.iter().copied().fold(0.0f64, f64::max).max(1e-9);
        let mut scored: Vec<(String, f64)> = self
            .tools
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.clone(), raw[i] / max_s))
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(k);
        scored
    }
}

/// Distinguishing-Negation Anti-Pattern Penalty (Round 5 mathematical fix).
///
/// Prevents shared domain nouns (e.g. `"pull request"` inside `"review pull request"`
/// on `github.create_pr`) from self-sabotaging the tool on its own target query!
/// An anti-pattern phrase ONLY activates if at least one *exclusive* negative term
/// (`term not in tool.term_set`) appears in the query, scored as `max` over phrases.
fn compute_anti_penalty(
    q_terms: &[String],
    q_vec: &[f64],
    entry: &IndexedTool,
    index: &HybridToolIndex,
) -> f64 {
    if entry.anti_phrases.is_empty() {
        return 0.0;
    }

    let mut max_penalty = 0.0f64;
    for (phrase_terms, phrase_emb) in &entry.anti_phrases {
        let exclusive: Vec<&String> = phrase_terms
            .iter()
            .filter(|t| !entry.term_set.contains(t.as_str()))
            .collect();

        // Gate: if the anti-pattern has distinguishing terms not in the tool's own positive
        // vocabulary, at least one distinguishing term MUST appear in the query!
        if !exclusive.is_empty() {
            let exclusive_hits = exclusive
                .iter()
                .filter(|t| q_terms.iter().any(|qt| qt == t.as_str()))
                .count();
            if exclusive_hits == 0 {
                continue;
            }
        }

        let mut matched_idf = 0.0f64;
        let mut total_idf = 0.0f64;
        for term in phrase_terms {
            let w = index.idf(term).max(0.5);
            total_idf += w;
            if q_terms.iter().any(|qt| qt == term) {
                matched_idf += w;
            }
        }
        let lexical = if total_idf > 1e-9 {
            (matched_idf / total_idf).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dense = cosine_similarity(q_vec, phrase_emb).max(0.0);
        let combined = 0.70 * lexical + 0.30 * dense;
        if combined >= 0.30 && combined > max_penalty {
            max_penalty = combined.clamp(0.0, 1.0);
        }
    }

    max_penalty
}

fn add_field_terms(
    weighted_tf: &mut BTreeMap<String, f64>,
    term_set: &mut BTreeSet<String>,
    text: &str,
    weight: f64,
) {
    for term in tokenize_terms(text) {
        *weighted_tf.entry(term.clone()).or_insert(0.0) += weight;
        term_set.insert(term);
    }
}

fn extract_action_verb(tool_id: &str) -> Option<&str> {
    let name = tool_id.split_once('.').map(|(_, n)| n).unwrap_or(tool_id);
    name.split('_').next().filter(|s| s.len() >= 2)
}

/// Decomposes a multi-step user prompt into distinct intent clauses
/// (splitting on `,`, `;`, ` and `, ` then `, ` after `) while keeping short
/// single-intent phrases merged so single-tool queries yield 1 clause.
pub fn extract_intent_clauses(query: &str) -> Vec<String> {
    // Normalize conjunction delimiters into a single split marker.
    let mut normalized = query.replace([';', ','], "|");
    for conj in [" and then ", " then ", " and ", " after "] {
        normalized = normalized.replace(conj, "|");
    }

    let raw_parts: Vec<String> = normalized
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    if raw_parts.len() <= 1 {
        return vec![query.trim().to_string()];
    }

    // Merge micro-fragments (< 2 domain tokens) back into the preceding clause so
    // noun pairs like "files and folders" do not over-fragment a single action.
    let mut merged: Vec<String> = Vec::new();
    for part in raw_parts {
        let terms = tokenize_query_terms(&part);
        if terms.len() < 2 {
            if let Some(last) = merged.last_mut() {
                last.push(' ');
                last.push_str(&part);
                continue;
            }
        }
        merged.push(part);
    }

    if merged.is_empty() {
        vec![query.trim().to_string()]
    } else {
        merged
    }
}

/// Query-aware tokenizer that normalizes concrete filesystem paths (e.g., `src/main.rs`)
/// and ticket/version literals (e.g., `ORD-4821`, `v2.4.0`) so literal filenames like
/// `main` do not falsely collide with domain concepts like Git branch `main`.
pub fn tokenize_query_terms(query: &str) -> Vec<String> {
    let mut normalized = Vec::new();
    for raw_word in query.split_whitespace() {
        let cleaned = raw_word.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\''));
        if is_file_path_literal(cleaned) {
            normalized.push("file".to_string());
        } else if is_version_or_id_literal(cleaned) {
            continue;
        } else {
            normalized.extend(tokenize_terms(cleaned));
        }
    }
    normalized
}

fn is_file_path_literal(word: &str) -> bool {
    let has_slash = word.contains('/');
    let has_code_ext = [
        ".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".java", ".c", ".cpp", ".h", ".md",
        ".json", ".yaml", ".yml", ".toml", ".sql", ".sh", ".env", ".txt", ".csv",
    ]
    .iter()
    .any(|ext| word.to_ascii_lowercase().ends_with(ext));
    has_code_ext || (has_slash && word.len() >= 4 && !word.starts_with("http"))
}

fn is_version_or_id_literal(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.len() >= 3 && (bytes[0] == b'v' || bytes[0] == b'V') && bytes[1].is_ascii_digit() {
        return true;
    }
    // Patterns like ORD-4821, 2026-Q4, PR-123
    word.contains('-') && word.chars().any(|c| c.is_ascii_digit())
}

pub fn tokenize_terms(text: &str) -> Vec<String> {
    let mut raw_tokens = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_lower && !current.is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            prev_lower = ch.is_ascii_lowercase();
            current.push(ch.to_ascii_lowercase());
        } else {
            if !current.is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            prev_lower = false;
        }
    }
    if !current.is_empty() {
        raw_tokens.push(current);
    }

    raw_tokens
        .into_iter()
        .filter(|t| t.len() >= 2 && !is_stopword(t))
        .map(|t| light_stem(&t))
        .collect()
}

fn light_stem(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }
    if word.ends_with("ies") && word.len() > 4 {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.ends_with("ing") && word.len() > 5 {
        return word[..word.len() - 3].to_string();
    }
    if word.ends_with("ed") && word.len() > 4 && !word.ends_with("eed") {
        return word[..word.len() - 2].to_string();
    }
    if word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
        && word != "k8s"
        && word != "aws"
        && word != "css"
        && word != "dns"
        && word != "tls"
        && word != "ops"
        && word != "fs"
        && word != "os"
        && word != "ls"
    {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "from"
            | "as"
            | "is"
            | "are"
            | "was"
            | "be"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "into"
            | "onto"
            | "can"
            | "will"
            | "should"
            | "would"
            | "could"
            | "need"
            | "please"
            | "use"
            | "using"
            | "used"
            | "when"
            | "where"
            | "what"
            | "which"
            | "how"
            | "about"
            | "all"
            | "any"
            | "not"
            | "dont"
            | "do"
            | "does"
            | "my"
            | "our"
            | "your"
            | "me"
            | "we"
            | "you"
            | "now"
            | "then"
            | "also"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ParamSpec, ParamType, ToolAnnotations, ToolSource};

    #[test]
    fn tokenizer_splits_camel_and_snake_case() {
        let terms = tokenize_terms("createPullRequest git_push k8s");
        assert!(terms.contains(&"create".to_string()));
        assert!(terms.contains(&"pull".to_string()));
        assert!(terms.contains(&"request".to_string()));
        assert!(terms.contains(&"git".to_string()));
        assert!(terms.contains(&"push".to_string()));
        assert!(terms.contains(&"k8s".to_string()));
    }

    #[test]
    fn anti_pattern_suppresses_confusable_sibling() {
        let local_grep = ToolDescriptor::new(
            "code",
            "grep_files",
            "1.0.0",
            "Search local codebase source files for SQL or regex patterns",
            vec![ParamSpec::required("pattern", ParamType::Str, "Regex")],
            "Matches",
            ToolAnnotations::read_only_local(),
            ToolSource::Native,
        )
        .with_synthetic_queries(&["find SQL queries in repository source files"])
        .with_anti_patterns(&["execute live SQL query on postgres database"]);

        let pg_query = ToolDescriptor::new(
            "postgres",
            "query_sql",
            "1.0.0",
            "Execute read-only SQL query against live PostgreSQL database tables",
            vec![ParamSpec::required("sql", ParamType::Str, "SQL statement")],
            "Rows",
            ToolAnnotations::external_read(),
            ToolSource::Mcp {
                server: "postgres".to_string(),
            },
        )
        .with_synthetic_queries(&["run SQL SELECT query against live database"])
        .with_anti_patterns(&["search local codebase source files for text"]);

        let refs = vec![&local_grep, &pg_query];
        let embedder = SubwordHashEmbedder;
        let idx = HybridToolIndex::build(&refs, &embedder, FieldWeights::default());

        let scores = idx.score_all("search local codebase source files for SQL queries", &embedder);
        let s_grep = scores["code.grep_files"].final_score;
        let s_pg = scores["postgres.query_sql"].final_score;
        assert!(
            s_grep > s_pg * 1.5,
            "expected grep ({s_grep:.3}) >> pg ({s_pg:.3})"
        );
    }

    #[test]
    fn shared_noun_anti_pattern_does_not_self_sabotage_own_target_query() {
        let create_pr = ToolDescriptor::new(
            "github",
            "create_pr",
            "1.0.0",
            "Open a new GitHub pull request from a pushed branch",
            vec![ParamSpec::required("title", ParamType::Str, "PR title")],
            "PullRequest",
            ToolAnnotations::external_write(),
            ToolSource::Mcp {
                server: "github".to_string(),
            },
        )
        .with_anti_patterns(&["review pull request", "search existing issues"]);

        let refs = vec![&create_pr];
        let embedder = SubwordHashEmbedder;
        let idx = HybridToolIndex::build(&refs, &embedder, FieldWeights::default());

        // Own query shares "pull request", NOT "review" -> zero self-sabotage!
        let own = idx.score_all("open a github pull request with my fix", &embedder);
        assert!(own["github.create_pr"].anti_penalty < 1e-9);

        // Actual negative trigger contains "review" -> penalized!
        let neg = idx.score_all("review pull request 42 on github", &embedder);
        assert!(neg["github.create_pr"].anti_penalty > 0.5);
    }
}
