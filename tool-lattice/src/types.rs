use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::crypto::{json_escape, sha256_hex};

/// Minimal deterministic JSON value AST using `BTreeMap` so object keys are
/// always serialized in canonical sorted order (essential for KV-cache stability).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn to_canonical_json(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => b.to_string(),
            Self::Int(n) => n.to_string(),
            Self::Float(x) => {
                if x.is_finite() {
                    let s = format!("{x}");
                    if s.contains('.') || s.contains('e') || s.contains('E') {
                        s
                    } else {
                        format!("{s}.0")
                    }
                } else {
                    "null".to_string()
                }
            }
            Self::Str(s) => json_escape(s),
            Self::Array(items) => {
                let inner: Vec<String> = items.iter().map(Self::to_canonical_json).collect();
                format!("[{}]", inner.join(","))
            }
            Self::Object(map) => {
                let inner: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("{}:{}", json_escape(k), v.to_canonical_json()))
                    .collect();
                format!("{{{}}}", inner.join(","))
            }
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(x) => Some(*x),
            Self::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }
}

/// Approximate BPE token estimator calibrated to real JSON/code/English ratios.
///
/// Punctuation, braces, quotes, and snake_case segments fragment into extra BPE
/// tokens (~3.3 chars/token for verbose JSON vs ~4.0 chars/token for compact prose).
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut tokens = 0usize;
    let mut in_word = false;
    let mut word_len = 0usize;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            in_word = true;
            word_len += 1;
        } else {
            if in_word {
                // Average BPE splits words > 5 chars into subword chunks.
                tokens += word_len.div_ceil(4);
                in_word = false;
                word_len = 0;
            }
            if !ch.is_whitespace() {
                // Structural tokens like `{`, `}`, `"`, `:`, `,`, `_`, `/`
                tokens += 1;
            }
        }
    }
    if in_word {
        tokens += word_len.div_ceil(4);
    }
    tokens.max(1)
}

/// Formal Confidentiality lattice: `Public < Internal < Secret`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Confidentiality {
    Public = 0,
    Internal = 1,
    Secret = 2,
}

impl Confidentiality {
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

/// Formal Integrity lattice: `Untrusted < Verified < Trusted`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Integrity {
    Untrusted = 0,
    Verified = 1,
    Trusted = 2,
}

impl Integrity {
    pub fn meet(self, other: Self) -> Self {
        self.min(other)
    }
}

/// Security label pair `(Confidentiality, Integrity)` forming a product lattice (FIDES/CaMeL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SecurityLabel {
    pub confidentiality: Confidentiality,
    pub integrity: Integrity,
}

impl SecurityLabel {
    pub const TRUSTED_PUBLIC: Self = Self {
        confidentiality: Confidentiality::Public,
        integrity: Integrity::Trusted,
    };

    pub const UNTRUSTED_EXTERNAL: Self = Self {
        confidentiality: Confidentiality::Public,
        integrity: Integrity::Untrusted,
    };

    pub const TRUSTED_SECRET: Self = Self {
        confidentiality: Confidentiality::Secret,
        integrity: Integrity::Trusted,
    };

    /// Combine two inputs: confidentiality rises (`join`), integrity falls (`meet`).
    pub fn combine(self, other: Self) -> Self {
        Self {
            confidentiality: self.confidentiality.join(other.confidentiality),
            integrity: self.integrity.meet(other.integrity),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamType {
    Str,
    Int { min: Option<i64>, max: Option<i64> },
    Float,
    Bool,
    Enum(Vec<String>),
    Path { absolute_only: bool },
    Array(Box<ParamType>),
    Object(Vec<ParamSpec>),
}

impl ParamType {
    pub fn compact_sig(&self) -> String {
        match self {
            Self::Str => "str".to_string(),
            Self::Int {
                min: Some(lo),
                max: Some(hi),
            } => format!("int[{lo}..{hi}]"),
            Self::Int {
                min: Some(lo),
                max: None,
            } => format!("int[{lo}..]"),
            Self::Int {
                min: None,
                max: Some(hi),
            } => format!("int[..{hi}]"),
            Self::Int {
                min: None,
                max: None,
            } => "int".to_string(),
            Self::Float => "f64".to_string(),
            Self::Bool => "bool".to_string(),
            Self::Enum(vals) => vals.join("|"),
            Self::Path { absolute_only } => {
                if *absolute_only {
                    "abs_path".to_string()
                } else {
                    "path".to_string()
                }
            }
            Self::Array(inner) => format!("{}[]", inner.compact_sig()),
            Self::Object(fields) => {
                let parts: Vec<String> = fields.iter().map(ParamSpec::compact_sig).collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }

    pub fn to_json_schema(&self) -> JsonValue {
        let mut map = BTreeMap::new();
        match self {
            Self::Str => {
                map.insert("type".to_string(), JsonValue::Str("string".to_string()));
            }
            Self::Int { min, max } => {
                map.insert("type".to_string(), JsonValue::Str("integer".to_string()));
                if let Some(lo) = min {
                    map.insert("minimum".to_string(), JsonValue::Int(*lo));
                }
                if let Some(hi) = max {
                    map.insert("maximum".to_string(), JsonValue::Int(*hi));
                }
            }
            Self::Float => {
                map.insert("type".to_string(), JsonValue::Str("number".to_string()));
            }
            Self::Bool => {
                map.insert("type".to_string(), JsonValue::Str("boolean".to_string()));
            }
            Self::Enum(vals) => {
                map.insert("type".to_string(), JsonValue::Str("string".to_string()));
                map.insert(
                    "enum".to_string(),
                    JsonValue::Array(vals.iter().cloned().map(JsonValue::Str).collect()),
                );
            }
            Self::Path { absolute_only } => {
                map.insert("type".to_string(), JsonValue::Str("string".to_string()));
                if *absolute_only {
                    map.insert("pattern".to_string(), JsonValue::Str("^/".to_string()));
                }
            }
            Self::Array(inner) => {
                map.insert("type".to_string(), JsonValue::Str("array".to_string()));
                map.insert("items".to_string(), inner.to_json_schema());
            }
            Self::Object(fields) => {
                map.insert("type".to_string(), JsonValue::Str("object".to_string()));
                let mut props = BTreeMap::new();
                let mut req = Vec::new();
                for f in fields {
                    let mut p = match f.param_type.to_json_schema() {
                        JsonValue::Object(m) => m,
                        _ => BTreeMap::new(),
                    };
                    p.insert(
                        "description".to_string(),
                        JsonValue::Str(f.description.clone()),
                    );
                    props.insert(f.name.clone(), JsonValue::Object(p));
                    if f.required {
                        req.push(JsonValue::Str(f.name.clone()));
                    }
                }
                map.insert("properties".to_string(), JsonValue::Object(props));
                if !req.is_empty() {
                    map.insert("required".to_string(), JsonValue::Array(req));
                }
            }
        }
        JsonValue::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    pub name: String,
    pub param_type: ParamType,
    pub required: bool,
    pub default_repr: Option<String>,
    pub description: String,
}

impl ParamSpec {
    pub fn required(name: &str, param_type: ParamType, description: &str) -> Self {
        Self {
            name: name.to_string(),
            param_type,
            required: true,
            default_repr: None,
            description: description.to_string(),
        }
    }

    pub fn optional(
        name: &str,
        param_type: ParamType,
        default_repr: Option<&str>,
        description: &str,
    ) -> Self {
        Self {
            name: name.to_string(),
            param_type,
            required: false,
            default_repr: default_repr.map(str::to_string),
            description: description.to_string(),
        }
    }

    pub fn compact_sig(&self) -> String {
        let opt = if self.required { "" } else { "?" };
        match &self.default_repr {
            Some(def) => format!(
                "{}{}:{}={}",
                self.name,
                opt,
                self.param_type.compact_sig(),
                def
            ),
            None => format!("{}{}:{}", self.name, opt, self.param_type.compact_sig()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolSource {
    Native,
    Mcp { server: String },
    Utcp { endpoint: String },
    Skill { path: String },
    A2a { agent: String },
    Cli { binary: String },
}

impl ToolSource {
    pub fn canonical_tag(&self) -> String {
        match self {
            Self::Native => "native".to_string(),
            Self::Mcp { server } => format!("mcp:{server}"),
            Self::Utcp { endpoint } => format!("utcp:{endpoint}"),
            Self::Skill { path } => format!("skill:{path}"),
            Self::A2a { agent } => format!("a2a:{agent}"),
            Self::Cli { binary } => format!("cli:{binary}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SandboxTier {
    None = 0,
    Isolate = 1,
    Wasi = 2,
    MicroVm = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CostTier {
    Free = 0,
    Low = 1,
    Medium = 2,
    High = 3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolAnnotations {
    pub read_only: bool,
    pub concurrency_safe: bool,
    pub idempotent: bool,
    pub destructive: bool,
    pub external_egress: bool,
    pub cost_tier: CostTier,
    pub sandbox_tier: SandboxTier,
    pub required_scopes: Vec<String>,
    pub min_input_integrity: Integrity,
    pub output_confidentiality: Confidentiality,
    pub output_integrity: Integrity,
}

impl ToolAnnotations {
    pub fn read_only_local() -> Self {
        Self {
            read_only: true,
            concurrency_safe: true,
            idempotent: true,
            destructive: false,
            external_egress: false,
            cost_tier: CostTier::Free,
            sandbox_tier: SandboxTier::None,
            required_scopes: vec!["read:workspace".to_string()],
            min_input_integrity: Integrity::Untrusted,
            output_confidentiality: Confidentiality::Internal,
            output_integrity: Integrity::Verified,
        }
    }

    pub fn mutating_local() -> Self {
        Self {
            read_only: false,
            concurrency_safe: false,
            idempotent: false,
            destructive: false,
            external_egress: false,
            cost_tier: CostTier::Low,
            sandbox_tier: SandboxTier::MicroVm,
            required_scopes: vec!["write:workspace".to_string()],
            min_input_integrity: Integrity::Verified,
            output_confidentiality: Confidentiality::Internal,
            output_integrity: Integrity::Verified,
        }
    }

    pub fn external_read() -> Self {
        Self {
            read_only: true,
            concurrency_safe: true,
            idempotent: true,
            destructive: false,
            external_egress: true,
            cost_tier: CostTier::Low,
            sandbox_tier: SandboxTier::Isolate,
            required_scopes: vec!["read:network".to_string()],
            min_input_integrity: Integrity::Verified,
            output_confidentiality: Confidentiality::Public,
            output_integrity: Integrity::Untrusted,
        }
    }

    pub fn external_write() -> Self {
        Self {
            read_only: false,
            concurrency_safe: false,
            idempotent: false,
            destructive: true,
            external_egress: true,
            cost_tier: CostTier::Medium,
            sandbox_tier: SandboxTier::Isolate,
            required_scopes: vec!["write:external".to_string()],
            min_input_integrity: Integrity::Trusted,
            output_confidentiality: Confidentiality::Internal,
            output_integrity: Integrity::Untrusted,
        }
    }

    pub fn with_scopes(mut self, scopes: &[&str]) -> Self {
        self.required_scopes = scopes.iter().map(|s| (*s).to_string()).collect();
        self
    }
}

/// Normalized universal descriptor for every tool in `ToolLattice`.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDescriptor {
    pub id: String,
    pub version: String,
    pub namespace: String,
    pub name: String,
    pub description: String,
    /// Example natural-language user queries this tool answers (ScaleMCP TDWA).
    pub synthetic_queries: Vec<String>,
    /// Explicit negative routing triggers: "Don't call when..." (OpenAI/Glean anti-misfire).
    pub anti_patterns: Vec<String>,
    pub params: Vec<ParamSpec>,
    pub return_type: String,
    /// Concrete few-shot input examples (Anthropic +18pp complex parameter lift).
    pub input_examples: Vec<BTreeMap<String, JsonValue>>,
    /// Formal logic preconditions required in `WorldState` before execution.
    pub preconditions: Vec<String>,
    /// Formal logic postconditions added to `WorldState` on successful execution.
    pub add_effects: Vec<String>,
    /// Formal logic predicates removed from `WorldState` on successful execution.
    pub del_effects: Vec<String>,
    pub annotations: ToolAnnotations,
    pub source: ToolSource,
    /// Pinned SHA-256 hash over canonical definition (ETDI rug-pull protection).
    pub content_hash: String,
}

impl ToolDescriptor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        namespace: &str,
        name: &str,
        version: &str,
        description: &str,
        params: Vec<ParamSpec>,
        return_type: &str,
        annotations: ToolAnnotations,
        source: ToolSource,
    ) -> Self {
        let id = format!("{namespace}.{name}");
        let mut desc = Self {
            id,
            version: version.to_string(),
            namespace: namespace.to_string(),
            name: name.to_string(),
            description: description.to_string(),
            synthetic_queries: Vec::new(),
            anti_patterns: Vec::new(),
            params,
            return_type: return_type.to_string(),
            input_examples: Vec::new(),
            preconditions: Vec::new(),
            add_effects: Vec::new(),
            del_effects: Vec::new(),
            annotations,
            source,
            content_hash: String::new(),
        };
        desc.recompute_hash();
        desc
    }

    pub fn with_synthetic_queries(mut self, queries: &[&str]) -> Self {
        self.synthetic_queries = queries.iter().map(|s| (*s).to_string()).collect();
        self.recompute_hash();
        self
    }

    pub fn with_anti_patterns(mut self, anti: &[&str]) -> Self {
        self.anti_patterns = anti.iter().map(|s| (*s).to_string()).collect();
        self.recompute_hash();
        self
    }

    pub fn with_preconditions(mut self, pre: &[&str]) -> Self {
        self.preconditions = pre.iter().map(|s| (*s).to_string()).collect();
        self.recompute_hash();
        self
    }

    pub fn with_effects(mut self, add: &[&str], del: &[&str]) -> Self {
        self.add_effects = add.iter().map(|s| (*s).to_string()).collect();
        self.del_effects = del.iter().map(|s| (*s).to_string()).collect();
        self.recompute_hash();
        self
    }

    pub fn with_example(mut self, example: BTreeMap<String, JsonValue>) -> Self {
        self.input_examples.push(example);
        self.recompute_hash();
        self
    }

    /// Standard verbose OpenAI/MCP JSON Schema representation (used for baseline comparison
    /// and canonical content hashing).
    pub fn to_verbose_json_schema(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert("type".to_string(), JsonValue::Str("function".to_string()));

        let mut func = BTreeMap::new();
        func.insert("name".to_string(), JsonValue::Str(self.id.clone()));
        func.insert(
            "description".to_string(),
            JsonValue::Str(self.description.clone()),
        );
        let obj_schema = ParamType::Object(self.params.clone()).to_json_schema();
        func.insert("parameters".to_string(), obj_schema);
        root.insert("function".to_string(), JsonValue::Object(func));

        JsonValue::Object(root).to_canonical_json()
    }

    /// Recomputes deterministic SHA-256 manifest digest (ETDI pinning).
    pub fn recompute_hash(&mut self) {
        let mut canonical = BTreeMap::new();
        canonical.insert("id".to_string(), JsonValue::Str(self.id.clone()));
        canonical.insert("version".to_string(), JsonValue::Str(self.version.clone()));
        canonical.insert(
            "description".to_string(),
            JsonValue::Str(self.description.clone()),
        );
        canonical.insert(
            "source".to_string(),
            JsonValue::Str(self.source.canonical_tag()),
        );
        canonical.insert(
            "parameters".to_string(),
            ParamType::Object(self.params.clone()).to_json_schema(),
        );
        canonical.insert(
            "preconditions".to_string(),
            JsonValue::Array(
                self.preconditions
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        );
        canonical.insert(
            "add_effects".to_string(),
            JsonValue::Array(
                self.add_effects
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        );
        canonical.insert(
            "read_only".to_string(),
            JsonValue::Bool(self.annotations.read_only),
        );
        canonical.insert(
            "destructive".to_string(),
            JsonValue::Bool(self.annotations.destructive),
        );
        canonical.insert(
            "external_egress".to_string(),
            JsonValue::Bool(self.annotations.external_egress),
        );
        self.content_hash = sha256_hex(&JsonValue::Object(canonical).to_canonical_json());
    }

    pub fn verbose_json_tokens(&self) -> usize {
        estimate_tokens(&self.to_verbose_json_schema())
    }
}

/// Symbolic world state used by the formal logic precondition lattice.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorldState {
    pub predicates: BTreeSet<String>,
    pub granted_scopes: BTreeSet<String>,
    pub read_only_mode: bool,
}

impl WorldState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_predicates(mut self, preds: &[&str]) -> Self {
        for p in preds {
            self.predicates.insert((*p).to_string());
        }
        self
    }

    pub fn with_scopes(mut self, scopes: &[&str]) -> Self {
        for s in scopes {
            self.granted_scopes.insert((*s).to_string());
        }
        self
    }

    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only_mode = read_only;
        self
    }

    pub fn has(&self, predicate: &str) -> bool {
        self.predicates.contains(predicate)
    }

    pub fn apply_effects(&mut self, add: &[String], del: &[String]) {
        for d in del {
            self.predicates.remove(d);
        }
        for a in add {
            self.predicates.insert(a.clone());
        }
    }
}

/// Unified model-agnostic context budget.
///
/// Treats 1.5B–8B SLMs and 100B+ LLMs identically through one continuous
/// mathematical capacity model rather than brittle model-specific hacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextBudget {
    /// Total model context window in tokens (e.g., 4096, 8192, 32768, 128000).
    pub window_tokens: usize,
    /// Hard maximum token allocation for the active tool working set.
    pub max_tool_tokens: usize,
    /// Soft Goldilocks lower bound (prevents "too low" under-tooling).
    pub min_tools: usize,
    /// Hard Goldilocks upper bound (prevents "too many" decision paralysis).
    pub max_tools: usize,
}

impl ContextBudget {
    /// Derives a balanced Goldilocks budget purely from the context window size.
    /// Notice: even for 128K+ LLMs, `max_tools` stays bounded in the Goldilocks band
    /// because attention dilution hurts LLMs too (Opus 4: 74% -> 49% at 50+ tools).
    pub fn from_window(window_tokens: usize) -> Self {
        let max_tool_tokens = ((window_tokens as f64) * 0.12).round() as usize;
        let clamped_tokens = max_tool_tokens.clamp(380, 2_400);
        let max_tools = if window_tokens <= 4_096 {
            7
        } else if window_tokens <= 16_384 {
            10
        } else {
            12
        };
        Self {
            window_tokens,
            max_tool_tokens: clamped_tokens,
            min_tools: 1,
            max_tools,
        }
    }

    pub fn slm_4k() -> Self {
        Self::from_window(4_096)
    }

    pub fn slm_8k() -> Self {
        Self::from_window(8_192)
    }

    pub fn llm_128k() -> Self {
        Self::from_window(128_000)
    }
}

impl fmt::Display for ContextBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "win={} max_tool_tok={} band=[{}..{}]",
            self.window_tokens, self.max_tool_tokens, self.min_tools, self.max_tools
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_sorts_keys_deterministically() {
        let mut a = BTreeMap::new();
        a.insert("z".to_string(), JsonValue::Int(1));
        a.insert("a".to_string(), JsonValue::Bool(true));

        let mut b = BTreeMap::new();
        b.insert("a".to_string(), JsonValue::Bool(true));
        b.insert("z".to_string(), JsonValue::Int(1));

        assert_eq!(
            JsonValue::Object(a).to_canonical_json(),
            JsonValue::Object(b).to_canonical_json()
        );
    }

    #[test]
    fn security_label_lattice_combines_monotonically() {
        let combined = SecurityLabel::TRUSTED_SECRET.combine(SecurityLabel::UNTRUSTED_EXTERNAL);
        assert_eq!(combined.confidentiality, Confidentiality::Secret);
        assert_eq!(combined.integrity, Integrity::Untrusted);
    }

    #[test]
    fn context_budget_keeps_both_slm_and_llm_in_goldilocks_band() {
        let slm = ContextBudget::slm_4k();
        let llm = ContextBudget::llm_128k();
        assert!(slm.max_tool_tokens <= 600);
        assert!(llm.max_tools <= 12);
        assert!(slm.min_tools >= 1);
    }
}
