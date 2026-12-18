//! Markov-Driven Speculative Read-Only Prefetch Cache (`v0.0.8`, WASM-native core + native async runner).
//!
//! Uses `ToolTransitionGraph::top_successors` to predict likely next read-only tools and
//! execute them concurrently while the LLM is generating tokens, hiding I/O latency cleanly:
//!
//! **Six-Point Speculative Safety Invariant (`is_speculatively_safe`):**
//! A tool `t` may be speculatively prefetched **if and only if**:
//! 1. `t.annotations.read_only == true`
//! 2. `t.annotations.idempotent == true`
//! 3. `!t.annotations.destructive`
//! 4. `t.annotations.output_confidentiality != Confidentiality::Secret`
//! 5. `!graph.is_circuit_open(&t.id)`
//! 6. `policy.evaluate(t, args) == PolicyDecision::Allow`
//!
//! **Write-Epoch Cache Coherence (Zero Stale-Read Bugs):**
//! Every mutating (`!read_only`) tool execution increments `write_epoch`, immediately
//! invalidating all earlier cached reads in O(1) AND discarding any in-flight speculative
//! prefetch that started under an older epoch.

use std::collections::BTreeMap;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

use crate::approval::compute_args_hash;
use crate::graph::ToolTransitionGraph;
use crate::registry::ToolRegistry;
use crate::security::{PolicyDecision, PolicyEngine};
use crate::types::{Confidentiality, JsonValue, ToolDescriptor};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[derive(Debug, Clone, Copy)]
struct PrefetchStamp(Instant);

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl PrefetchStamp {
    fn now() -> Self {
        Self(Instant::now())
    }
    fn elapsed_ms(&self) -> u64 {
        self.0.elapsed().as_millis() as u64
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[derive(Debug, Clone, Copy)]
struct PrefetchStamp;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl PrefetchStamp {
    fn now() -> Self {
        Self
    }
    fn elapsed_ms(&self) -> u64 {
        0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PrefetchConfig {
    pub ttl_ms: u64,
    pub max_entries: usize,
    pub min_markov_prior: f64,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            ttl_ms: 15_000,
            max_entries: 64,
            min_markov_prior: 0.30,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedEntry {
    value: JsonValue,
    epoch: u64,
    exec_ms: f64,
    created: PrefetchStamp,
}

/// Cumulative speculative prefetch telemetry metrics.
#[derive(Debug, Clone, Default)]
pub struct PrefetchStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetched: u64,
    pub invalidations: u64,
    pub discarded_stale_inflight: u64,
    pub rejected_unsafe: u64,
    pub latency_saved_ms: f64,
}

impl PrefetchStats {
    pub fn to_json_value(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("hits".into(), JsonValue::Int(self.hits as i64));
        m.insert("misses".into(), JsonValue::Int(self.misses as i64));
        m.insert("prefetched".into(), JsonValue::Int(self.prefetched as i64));
        m.insert(
            "invalidations".into(),
            JsonValue::Int(self.invalidations as i64),
        );
        m.insert(
            "discarded_stale_inflight".into(),
            JsonValue::Int(self.discarded_stale_inflight as i64),
        );
        m.insert(
            "rejected_unsafe".into(),
            JsonValue::Int(self.rejected_unsafe as i64),
        );
        m.insert(
            "latency_saved_ms".into(),
            JsonValue::Float((self.latency_saved_ms * 100.0).round() / 100.0),
        );
        JsonValue::Object(m)
    }
}

/// Strict 6-point safety gate determining whether `(tool, args)` is eligible for
/// speculative prefetching.
pub fn is_speculatively_safe(
    tool: &ToolDescriptor,
    args: &BTreeMap<String, JsonValue>,
    graph: &ToolTransitionGraph,
    policy: &PolicyEngine,
) -> std::result::Result<(), &'static str> {
    if !tool.annotations.read_only {
        return Err("tool is not read_only");
    }
    if !tool.annotations.idempotent {
        return Err("tool is not idempotent");
    }
    if tool.annotations.destructive {
        return Err("tool is marked destructive");
    }
    if tool.annotations.output_confidentiality == Confidentiality::Secret {
        return Err("tool outputs Secret confidentiality data");
    }
    if graph.is_circuit_open(&tool.id) {
        return Err("circuit breaker is open");
    }
    if policy.evaluate(tool, args) != PolicyDecision::Allow {
        return Err("policy does not unconditionally Allow tool call");
    }
    Ok(())
}

/// TTL-bounded, write-epoch-coherent speculative read-only prefetch cache.
#[derive(Debug, Clone)]
pub struct SpeculativePrefetchCache {
    config: PrefetchConfig,
    write_epoch: u64,
    entries: BTreeMap<String, CachedEntry>,
    pub stats: PrefetchStats,
}

impl Default for SpeculativePrefetchCache {
    fn default() -> Self {
        Self::new(PrefetchConfig::default())
    }
}

impl SpeculativePrefetchCache {
    pub fn new(config: PrefetchConfig) -> Self {
        Self {
            config,
            write_epoch: 1,
            entries: BTreeMap::new(),
            stats: PrefetchStats::default(),
        }
    }

    pub fn write_epoch(&self) -> u64 {
        self.write_epoch
    }

    /// Advances `write_epoch` whenever a mutating (`!read_only`) tool runs,
    /// instantly invalidating all stale cached reads in O(1).
    pub fn on_write_mutation(&mut self) {
        self.write_epoch = self.write_epoch.saturating_add(1);
        if !self.entries.is_empty() {
            self.stats.invalidations += self.entries.len() as u64;
            self.entries.clear();
        }
    }

    /// Predicts top-`k` safe read-only Markov successor tool IDs following `prev_tool`.
    pub fn predict_candidates(
        &self,
        prev_tool: &str,
        graph: &ToolTransitionGraph,
        registry: &ToolRegistry,
        max_k: usize,
    ) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        for (succ_id, prior) in graph.top_successors(prev_tool, max_k * 2) {
            if prior < self.config.min_markov_prior {
                continue;
            }
            let Some(desc) = registry.get(&succ_id) else {
                continue;
            };
            if desc.annotations.read_only
                && desc.annotations.idempotent
                && !desc.annotations.destructive
                && desc.annotations.output_confidentiality != Confidentiality::Secret
                && !graph.is_circuit_open(&desc.id)
            {
                out.push((succ_id, prior));
                if out.len() >= max_k {
                    break;
                }
            }
        }
        out
    }

    /// Stores a completed speculative read result ONLY if `expected_epoch == self.write_epoch`
    /// (prevents concurrent write-vs-prefetch stale ABA races).
    pub fn store_if_current(
        &mut self,
        tool_id: &str,
        canonical_args: &BTreeMap<String, JsonValue>,
        expected_epoch: u64,
        value: JsonValue,
        exec_ms: f64,
    ) -> bool {
        if expected_epoch != self.write_epoch {
            self.stats.discarded_stale_inflight += 1;
            return false;
        }
        if self.entries.len() >= self.config.max_entries {
            if let Some(first_key) = self.entries.keys().next().cloned() {
                self.entries.remove(&first_key);
            }
        }
        let key = compute_args_hash(tool_id, canonical_args);
        self.entries.insert(
            key,
            CachedEntry {
                value,
                epoch: expected_epoch,
                exec_ms,
                created: PrefetchStamp::now(),
            },
        );
        self.stats.prefetched += 1;
        true
    }

    /// Consumes and returns a fresh cached value for `(tool_id, canonical_args)` if its
    /// epoch matches `self.write_epoch` and TTL has not expired.
    pub fn take_if_fresh(
        &mut self,
        tool_id: &str,
        canonical_args: &BTreeMap<String, JsonValue>,
    ) -> Option<(JsonValue, f64)> {
        let key = compute_args_hash(tool_id, canonical_args);
        let Some(entry) = self.entries.remove(&key) else {
            self.stats.misses += 1;
            return None;
        };
        if entry.epoch != self.write_epoch || entry.created.elapsed_ms() > self.config.ttl_ms {
            self.stats.invalidations += 1;
            self.stats.misses += 1;
            return None;
        }
        self.stats.hits += 1;
        self.stats.latency_saved_ms += entry.exec_ms;
        Some((entry.value, entry.exec_ms))
    }

    pub fn record_rejected_unsafe(&mut self) {
        self.stats.rejected_unsafe += 1;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Spawns a non-blocking background speculative read-only execution on native targets,
/// enforcing all 6 safety invariants before spawning and write-epoch coherence on store.
#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_background_prefetch<F>(
    cache: std::sync::Arc<std::sync::Mutex<SpeculativePrefetchCache>>,
    tool: &ToolDescriptor,
    canonical_args: BTreeMap<String, JsonValue>,
    graph: &ToolTransitionGraph,
    policy: &PolicyEngine,
    exec_fn: std::sync::Arc<F>,
) -> std::result::Result<std::thread::JoinHandle<()>, &'static str>
where
    F: Fn(&str, &BTreeMap<String, JsonValue>) -> crate::error::Result<JsonValue>
        + Send
        + Sync
        + 'static,
{
    if let Err(reason) = is_speculatively_safe(tool, &canonical_args, graph, policy) {
        if let Ok(mut g) = cache.lock() {
            g.record_rejected_unsafe();
        }
        return Err(reason);
    }

    let snap_epoch = cache.lock().map(|g| g.write_epoch()).unwrap_or(0);
    let tool_id = tool.id.clone();

    let handle = std::thread::spawn(move || {
        let t0 = Instant::now();
        if let Ok(val) = exec_fn(&tool_id, &canonical_args) {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            if let Ok(mut guard) = cache.lock() {
                guard.store_if_current(&tool_id, &canonical_args, snap_epoch, val, elapsed_ms);
            }
        }
    });
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ParamSpec, ParamType, ToolAnnotations, ToolSource};

    #[test]
    fn prefetch_safety_gate_and_write_epoch_invalidation_work() {
        let mut graph = ToolTransitionGraph::new();
        for _ in 0..5 {
            graph.record_outcome(Some("code.grep"), "fs.read_file", true);
        }
        let policy = PolicyEngine::new(Vec::new(), std::collections::BTreeSet::new());

        let safe_read = ToolDescriptor::new(
            "fs",
            "read_file",
            "1.0.0",
            "Read local file",
            vec![ParamSpec::required("path", ParamType::Str, "Path")],
            "Text",
            ToolAnnotations::read_only_local(),
            ToolSource::Native,
        );
        let secret_read = ToolDescriptor::new(
            "vault",
            "read_secret",
            "1.0.0",
            "Read secret",
            vec![],
            "Secret",
            ToolAnnotations {
                output_confidentiality: Confidentiality::Secret,
                ..ToolAnnotations::read_only_local()
            },
            ToolSource::Native,
        );
        let mutating = ToolDescriptor::new(
            "fs",
            "write_file",
            "1.0.0",
            "Write file",
            vec![],
            "Ok",
            ToolAnnotations::mutating_local(),
            ToolSource::Native,
        );

        let mut args = BTreeMap::new();
        args.insert("path".into(), JsonValue::Str("src/lib.rs".into()));

        assert!(is_speculatively_safe(&safe_read, &args, &graph, &policy).is_ok());
        assert!(is_speculatively_safe(&secret_read, &BTreeMap::new(), &graph, &policy).is_err());
        assert!(is_speculatively_safe(&mutating, &BTreeMap::new(), &graph, &policy).is_err());

        let mut cache = SpeculativePrefetchCache::default();
        let ep = cache.write_epoch();
        assert!(cache.store_if_current(
            "fs.read_file",
            &args,
            ep,
            JsonValue::Str("v1".into()),
            35.0
        ));

        // Mutating write advances epoch -> cached entry invalidated (zero stale reads)!
        cache.on_write_mutation();
        assert!(cache.take_if_fresh("fs.read_file", &args).is_none());

        // Stale in-flight prefetch from old epoch is discarded on store!
        assert!(!cache.store_if_current(
            "fs.read_file",
            &args,
            ep,
            JsonValue::Str("stale_v1".into()),
            35.0
        ));
        assert_eq!(cache.stats.discarded_stale_inflight, 1);
    }
}
