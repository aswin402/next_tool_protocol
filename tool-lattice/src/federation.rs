//! Declarative Multi-Backend Federation (`tool-lattice.json`) & Live Upstream Proxy (`v0.0.7`).
//!
//! Unifies heterogeneous external tool backends behind a single zero-trust `ToolLattice`
//! gateway (`tool-lattice serve --config tool-lattice.json`):
//! - Live OS subprocess **MCP `stdio`** servers (`McpStdioClient`)
//! - Live remote **MCP `2025-03-26` Streamable HTTP (JSON/SSE)** servers (`McpStreamableHttpClient`)
//! - Live **Proxy-Free UTCP** discovery endpoints & direct HTTP/CLI executors (`UtcpExecutor`)
//! - Local **`SKILL.md`** progressive disclosure directories (`SkillCatalog`)
//! - Config-driven monotonic **`PolicyEngine`** rules (`Deny > Ask > Allow`, optional freeze)
//! - Tamper-evident SHA-256 hash-chained **JSONL `AuditLog`** streaming directly to disk
//!
//! Calling `POST /v1/federation/resync` live-refreshes every connected backend and skill
//! directory, immediately quarantining and de-routing any mid-session `ETDI` rug pull.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::audit::{AuditEventKind, AuditLog};
use crate::bench::build_realistic_catalog;
use crate::embedders::SemanticConceptEmbedder;
use crate::error::{LatticeError, Result};
use crate::harness::ToolLattice;
use crate::index::SubwordHashEmbedder;
use crate::json_parse::parse_json;
use crate::mcp::{
    sync_descriptors_into_lattice, McpStdioClient, McpStreamableHttpClient, ProtocolSyncReport,
};
use crate::scheduler::ToolCallRequest;
use crate::security::{ArgPredicate, PolicyEffect, PolicyEngine, PolicyRule};
use crate::server::{ResyncFn, RouterState, ToolDispatchFn};
use crate::skills::SkillCatalog;
use crate::telemetry::OtlpTraceCollector;
use crate::types::{JsonValue, WorldState};
use crate::utcp::{fetch_utcp_manual_http, UtcpExecutor};

#[derive(Debug, Clone)]
pub struct McpStdioBackendConfig {
    pub alias: String,
    pub command: String,
    pub args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct McpHttpBackendConfig {
    pub alias: String,
    pub url: String,
}

#[derive(Debug, Clone)]
pub struct UtcpBackendConfig {
    pub alias: String,
    pub discovery_url: String,
}

/// Declarative gateway configuration parsed from `tool-lattice.json`.
#[derive(Debug, Clone)]
pub struct FederationConfig {
    pub workspace: String,
    pub bind: String,
    pub embedder: String,
    pub audit_log: Option<String>,
    pub otlp_endpoint: Option<String>,
    pub catalog_size: usize,
    pub skills_dirs: Vec<String>,
    pub world_predicates: Vec<String>,
    pub granted_scopes: Vec<String>,
    pub freeze_policy: bool,
    pub policy_rules: Vec<PolicyRule>,
    pub mcp_stdio: Vec<McpStdioBackendConfig>,
    pub mcp_http: Vec<McpHttpBackendConfig>,
    pub utcp: Vec<UtcpBackendConfig>,
}

impl Default for FederationConfig {
    fn default() -> Self {
        Self {
            workspace: ".".to_string(),
            bind: "127.0.0.1:8787".to_string(),
            embedder: "semantic_concept".to_string(),
            audit_log: None,
            otlp_endpoint: None,
            catalog_size: 0,
            skills_dirs: Vec::new(),
            world_predicates: Vec::new(),
            granted_scopes: Vec::new(),
            freeze_policy: true,
            policy_rules: Vec::new(),
            mcp_stdio: Vec::new(),
            mcp_http: Vec::new(),
            utcp: Vec::new(),
        }
    }
}

impl FederationConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| LatticeError::InvalidConfig {
            message: format!("failed to read config '{}': {e}", path.display()),
        })?;
        Self::from_json(&raw)
    }

    pub fn from_json(json_text: &str) -> Result<Self> {
        let parsed = parse_json(json_text)?;
        let root = parsed.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "federation config must be a JSON object".into(),
        })?;

        let mut cfg = Self::default();
        if let Some(ws) = root.get("workspace").and_then(JsonValue::as_str) {
            cfg.workspace = ws.to_string();
        }
        if let Some(bind) = root.get("bind").and_then(JsonValue::as_str) {
            cfg.bind = bind.to_string();
        }
        if let Some(emb) = root.get("embedder").and_then(JsonValue::as_str) {
            cfg.embedder = emb.to_string();
        }
        if let Some(al) = root.get("audit_log").and_then(JsonValue::as_str) {
            if !al.is_empty() {
                cfg.audit_log = Some(al.to_string());
            }
        }
        if let Some(otlp) = root.get("otlp_endpoint").and_then(JsonValue::as_str) {
            if !otlp.is_empty() {
                cfg.otlp_endpoint = Some(otlp.to_string());
            }
        }
        if let Some(n) = root.get("catalog_size").and_then(JsonValue::as_i64) {
            cfg.catalog_size = n.max(0) as usize;
        }
        if let Some(frz) = root.get("freeze_policy").and_then(JsonValue::as_bool) {
            cfg.freeze_policy = frz;
        }
        cfg.skills_dirs = extract_string_array(root.get("skills_dirs"));
        cfg.world_predicates = extract_string_array(root.get("world_predicates"));
        cfg.granted_scopes = extract_string_array(root.get("granted_scopes"));

        if let Some(JsonValue::Array(rules)) = root.get("policy_rules") {
            for r in rules {
                if let Some(obj) = r.as_object() {
                    cfg.policy_rules.push(parse_policy_rule(obj)?);
                }
            }
        }

        if let Some(JsonValue::Array(arr)) = root.get("mcp_stdio") {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let alias = obj
                        .get("alias")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("mcp_stdio")
                        .to_string();
                    let command = obj
                        .get("command")
                        .and_then(JsonValue::as_str)
                        .ok_or_else(|| LatticeError::InvalidConfig {
                            message: format!("mcp_stdio backend '{alias}' missing 'command'"),
                        })?
                        .to_string();
                    let args = extract_string_array(obj.get("args"));
                    cfg.mcp_stdio.push(McpStdioBackendConfig {
                        alias,
                        command,
                        args,
                    });
                }
            }
        }

        if let Some(JsonValue::Array(arr)) = root.get("mcp_http") {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let alias = obj
                        .get("alias")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("mcp_http")
                        .to_string();
                    let url = obj
                        .get("url")
                        .and_then(JsonValue::as_str)
                        .ok_or_else(|| LatticeError::InvalidConfig {
                            message: format!("mcp_http backend '{alias}' missing 'url'"),
                        })?
                        .to_string();
                    cfg.mcp_http.push(McpHttpBackendConfig { alias, url });
                }
            }
        }

        if let Some(JsonValue::Array(arr)) = root.get("utcp") {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let alias = obj
                        .get("alias")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("utcp")
                        .to_string();
                    let discovery_url = obj
                        .get("discovery_url")
                        .and_then(JsonValue::as_str)
                        .ok_or_else(|| LatticeError::InvalidConfig {
                            message: format!("utcp backend '{alias}' missing 'discovery_url'"),
                        })?
                        .to_string();
                    cfg.utcp.push(UtcpBackendConfig {
                        alias,
                        discovery_url,
                    });
                }
            }
        }

        Ok(cfg)
    }
}

fn extract_string_array(val: Option<&JsonValue>) -> Vec<String> {
    match val {
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_policy_rule(obj: &BTreeMap<String, JsonValue>) -> Result<PolicyRule> {
    let name = obj
        .get("name")
        .and_then(JsonValue::as_str)
        .unwrap_or("config-rule")
        .to_string();
    let tool_pattern = obj
        .get("tool_pattern")
        .and_then(JsonValue::as_str)
        .unwrap_or("*")
        .to_string();
    let effect = match obj
        .get("effect")
        .and_then(JsonValue::as_str)
        .unwrap_or("deny")
        .to_ascii_lowercase()
        .as_str()
    {
        "allow" => PolicyEffect::Allow,
        "ask" => PolicyEffect::Ask,
        _ => PolicyEffect::Deny,
    };
    let reason = obj
        .get("reason")
        .and_then(JsonValue::as_str)
        .unwrap_or("configured policy rule")
        .to_string();

    let param_predicate = if let Some(param) = obj.get("param").and_then(JsonValue::as_str) {
        if let Some(subs) = obj.get("forbid_substrings") {
            Some((
                param.to_string(),
                ArgPredicate::ForbidSubstrings(extract_string_array(Some(subs))),
            ))
        } else if let Some(prefixes) = obj.get("path_prefix_allow") {
            Some((
                param.to_string(),
                ArgPredicate::PathPrefixAllow(extract_string_array(Some(prefixes))),
            ))
        } else if let Some(max_v) = obj.get("max_int").and_then(JsonValue::as_i64) {
            Some((param.to_string(), ArgPredicate::MaxInt(max_v)))
        } else {
            obj.get("domain_suffix_allow").map(|doms| {
                (
                    param.to_string(),
                    ArgPredicate::DomainSuffixAllow(extract_string_array(Some(doms))),
                )
            })
        }
    } else {
        None
    };

    Ok(PolicyRule {
        name,
        tool_pattern,
        param_predicate,
        effect,
        reason,
    })
}

#[derive(Debug, Clone)]
enum BackendRoute {
    McpStdio(String),
    McpHttp(String),
    Utcp(String),
}

/// Summary returned after bootstrapping or hot-resyncing all federated backends.
#[derive(Debug, Clone, Default)]
pub struct FederationSyncSummary {
    pub registered: usize,
    pub unchanged: usize,
    pub poisoned: usize,
    pub rug_pulls: usize,
    pub skills_approved: usize,
    pub skills_quarantined: usize,
    pub backends_synced: Vec<String>,
}

impl FederationSyncSummary {
    pub fn to_json_value(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("registered".into(), JsonValue::Int(self.registered as i64));
        m.insert("unchanged".into(), JsonValue::Int(self.unchanged as i64));
        m.insert("poisoned".into(), JsonValue::Int(self.poisoned as i64));
        m.insert("rug_pulls".into(), JsonValue::Int(self.rug_pulls as i64));
        m.insert(
            "skills_approved".into(),
            JsonValue::Int(self.skills_approved as i64),
        );
        m.insert(
            "skills_quarantined".into(),
            JsonValue::Int(self.skills_quarantined as i64),
        );
        m.insert(
            "backends_synced".into(),
            JsonValue::Array(
                self.backends_synced
                    .iter()
                    .map(|b| JsonValue::Str(b.clone()))
                    .collect(),
            ),
        );
        JsonValue::Object(m)
    }
}

/// Live connection pool & route table connecting heterogeneous upstream MCP & UTCP servers.
pub struct FederatedHub {
    mcp_stdio: BTreeMap<String, McpStdioClient>,
    mcp_http: BTreeMap<String, McpStreamableHttpClient>,
    utcp_executors: BTreeMap<String, UtcpExecutor>,
    utcp_urls: BTreeMap<String, String>,
    skills_dirs: Vec<PathBuf>,
    routes: BTreeMap<String, BackendRoute>,
}

impl FederatedHub {
    fn new(skills_dirs: Vec<PathBuf>) -> Self {
        Self {
            mcp_stdio: BTreeMap::new(),
            mcp_http: BTreeMap::new(),
            utcp_executors: BTreeMap::new(),
            utcp_urls: BTreeMap::new(),
            skills_dirs,
            routes: BTreeMap::new(),
        }
    }

    /// Executes a tool call against whichever upstream protocol backend owns `req.tool_id`.
    pub fn dispatch(&mut self, req: &ToolCallRequest) -> Result<JsonValue> {
        let Some(route) = self.routes.get(&req.tool_id).cloned() else {
            // Fallback for built-in/local mock tools not backed by an external protocol server.
            let mut m = BTreeMap::new();
            m.insert("status".into(), JsonValue::Str("ok".into()));
            m.insert("tool_id".into(), JsonValue::Str(req.tool_id.clone()));
            m.insert("args".into(), JsonValue::Object(req.args.clone()));
            return Ok(JsonValue::Object(m));
        };

        match route {
            BackendRoute::McpStdio(alias) => {
                let client =
                    self.mcp_stdio
                        .get_mut(&alias)
                        .ok_or_else(|| LatticeError::ExecutionFailed {
                            tool_id: req.tool_id.clone(),
                            message: format!("mcp_stdio backend '{alias}' disconnected"),
                        })?;
                client.call_tool(&req.tool_id, &req.args)
            }
            BackendRoute::McpHttp(alias) => {
                let client =
                    self.mcp_http
                        .get_mut(&alias)
                        .ok_or_else(|| LatticeError::ExecutionFailed {
                            tool_id: req.tool_id.clone(),
                            message: format!("mcp_http backend '{alias}' unavailable"),
                        })?;
                client.call_tool(&req.tool_id, &req.args)
            }
            BackendRoute::Utcp(alias) => {
                let exec =
                    self.utcp_executors
                        .get(&alias)
                        .ok_or_else(|| LatticeError::ExecutionFailed {
                            tool_id: req.tool_id.clone(),
                            message: format!("utcp backend '{alias}' unavailable"),
                        })?;
                exec.call(&req.tool_id, &req.args).map(|(val, _)| val)
            }
        }
    }

    fn apply_sync_report(
        &mut self,
        backend_label: &str,
        route: BackendRoute,
        rep: ProtocolSyncReport,
        summary: &mut FederationSyncSummary,
        audit: &mut AuditLog,
    ) {
        summary.registered += rep.registered.len();
        summary.unchanged += rep.unchanged.len();
        summary.poisoned += rep.quarantined_poisoned.len();
        summary.rug_pulls += rep.quarantined_rug_pulls.len();
        summary.backends_synced.push(backend_label.to_string());

        for id in &rep.registered {
            self.routes.insert(id.clone(), route.clone());
            audit.record(AuditEventKind::ToolRegistered {
                tool_id: id.clone(),
                content_hash: "etdi-pinned".into(),
                source: backend_label.to_string(),
            });
        }
        for (id, findings) in &rep.quarantined_poisoned {
            self.routes.remove(id);
            audit.record(AuditEventKind::ToolQuarantined {
                tool_id: id.clone(),
                findings: findings.clone(),
            });
        }
        for (id, pinned, live) in &rep.quarantined_rug_pulls {
            self.routes.remove(id);
            audit.record(AuditEventKind::RugPullBlocked {
                tool_id: id.clone(),
                pinned_hash: pinned.clone(),
                live_hash: live.clone(),
            });
        }
        audit.record(AuditEventKind::FederationSynced {
            backend: backend_label.to_string(),
            registered: rep.registered.len(),
            poisoned: rep.quarantined_poisoned.len(),
            rug_pulls: rep.quarantined_rug_pulls.len(),
        });
    }

    /// Re-queries EVERY live MCP `stdio`, MCP HTTP, UTCP backend and `SKILL.md` directory,
    /// enforcing live `MCP-Guard` + `ETDI` SHA-256 rug-pull quarantine & route revocation!
    pub fn resync_all(
        &mut self,
        lattice: &mut ToolLattice,
        skills: &mut SkillCatalog,
        audit: &mut AuditLog,
    ) -> Result<FederationSyncSummary> {
        let mut summary = FederationSyncSummary::default();

        let stdio_aliases: Vec<String> = self.mcp_stdio.keys().cloned().collect();
        for alias in stdio_aliases {
            let tools = match self.mcp_stdio.get_mut(&alias) {
                Some(client) => client.list_tools()?,
                None => continue,
            };
            let rep = sync_descriptors_into_lattice(lattice, tools);
            self.apply_sync_report(
                &format!("mcp_stdio:{alias}"),
                BackendRoute::McpStdio(alias),
                rep,
                &mut summary,
                audit,
            );
        }

        let http_aliases: Vec<String> = self.mcp_http.keys().cloned().collect();
        for alias in http_aliases {
            let tools = match self.mcp_http.get_mut(&alias) {
                Some(client) => client.list_tools()?,
                None => continue,
            };
            let rep = sync_descriptors_into_lattice(lattice, tools);
            self.apply_sync_report(
                &format!("mcp_http:{alias}"),
                BackendRoute::McpHttp(alias),
                rep,
                &mut summary,
                audit,
            );
        }

        let utcp_pairs: Vec<(String, String)> = self
            .utcp_urls
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (alias, url) in utcp_pairs {
            let manual = fetch_utcp_manual_http(&alias, &url)?;
            let mut exec = UtcpExecutor::new();
            let rep = exec.sync_manual(lattice, manual);
            self.utcp_executors.insert(alias.clone(), exec);
            self.apply_sync_report(
                &format!("utcp:{alias}"),
                BackendRoute::Utcp(alias),
                rep,
                &mut summary,
                audit,
            );
        }

        for dir in &self.skills_dirs {
            let load_rep = skills.load_directory(dir, lattice.known_namespaces());
            let _ = skills.sync_into_lattice(lattice);
            summary.skills_approved += load_rep.approved.len();
            summary.skills_quarantined +=
                load_rep.quarantined_poisoned.len() + load_rep.quarantined_drift.len();
            for (id, findings) in load_rep.quarantined_poisoned {
                audit.record(AuditEventKind::SkillQuarantined {
                    slug: id,
                    reason: findings.join("; "),
                });
            }
            for (id, pinned, live) in load_rep.quarantined_drift {
                audit.record(AuditEventKind::RugPullBlocked {
                    tool_id: id,
                    pinned_hash: pinned,
                    live_hash: live,
                });
            }
        }

        lattice.rebuild_index();
        Ok(summary)
    }
}

/// Bootstraps a complete live federated `RouterState` directly from a `FederationConfig`
/// (`tool-lattice.json`), connecting all declared MCP/UTCP upstreams, skills, monotonic
/// policy rules, and hash-chained JSONL audit log.
pub fn bootstrap_router_from_config(
    config: &FederationConfig,
) -> Result<(RouterState, FederationSyncSummary)> {
    let mut lattice = match config.embedder.as_str() {
        "subword" => ToolLattice::new(&config.workspace).with_embedder(Box::new(SubwordHashEmbedder)),
        _ => ToolLattice::new(&config.workspace).with_embedder(Box::new(SemanticConceptEmbedder)),
    };

    if config.catalog_size > 0 {
        for t in build_realistic_catalog(config.catalog_size) {
            let _ = lattice.register_tool(t);
        }
    }

    let granted_set: BTreeSet<String> = config.granted_scopes.iter().cloned().collect();
    let mut policy = PolicyEngine::new(config.policy_rules.clone(), granted_set.clone());
    if config.freeze_policy {
        policy.freeze();
    }
    lattice.policy = policy;

    let mut audit = match &config.audit_log {
        Some(path) => AuditLog::new().with_file_sink(path),
        None => AuditLog::new(),
    };

    let skill_paths: Vec<PathBuf> = config.skills_dirs.iter().map(PathBuf::from).collect();
    let mut hub = FederatedHub::new(skill_paths);
    let mut skills = SkillCatalog::new();

    // Connect all declared MCP stdio subprocesses.
    for s in &config.mcp_stdio {
        let arg_refs: Vec<&str> = s.args.iter().map(String::as_str).collect();
        let mut client = McpStdioClient::spawn(&s.alias, &s.command, &arg_refs)?;
        client.initialize()?;
        hub.mcp_stdio.insert(s.alias.clone(), client);
    }

    // Connect all declared MCP Streamable HTTP servers.
    for h in &config.mcp_http {
        let mut client = McpStreamableHttpClient::new(&h.alias, &h.url);
        client.initialize()?;
        hub.mcp_http.insert(h.alias.clone(), client);
    }

    // Register UTCP discovery URLs.
    for u in &config.utcp {
        hub.utcp_urls
            .insert(u.alias.clone(), u.discovery_url.clone());
    }

    // Initial full zero-trust sync across all connected upstreams & skill directories.
    let summary = hub.resync_all(&mut lattice, &mut skills, &mut audit)?;

    let mut world = WorldState::new();
    for p in &config.world_predicates {
        world.predicates.insert(p.clone());
    }
    world.granted_scopes = granted_set;

    let shared_hub = Arc::new(Mutex::new(hub));
    let hub_for_dispatch = Arc::clone(&shared_hub);
    let dispatcher: ToolDispatchFn = Arc::new(move |req: &ToolCallRequest| {
        let Ok(mut guard) = hub_for_dispatch.lock() else {
            return Err(LatticeError::ExecutionFailed {
                tool_id: req.tool_id.clone(),
                message: "federation hub lock poisoned".into(),
            });
        };
        guard.dispatch(req)
    });

    let hub_for_resync = Arc::clone(&shared_hub);
    let resync_hook: ResyncFn = Arc::new(move |lat, sk, aud| {
        let Ok(mut guard) = hub_for_resync.lock() else {
            return Err(LatticeError::ExecutionFailed {
                tool_id: "federation".into(),
                message: "federation hub lock poisoned".into(),
            });
        };
        let rep = guard.resync_all(lat, sk, aud)?;
        Ok(rep.to_json_value())
    });

    let mut telemetry = OtlpTraceCollector::new("tool-lattice-federated");
    if let Some(ep) = &config.otlp_endpoint {
        telemetry = telemetry.with_endpoint(ep.clone());
    }

    let state = RouterState::new(lattice, skills, world)
        .with_dispatcher(dispatcher)
        .with_audit(audit)
        .with_telemetry(telemetry)
        .with_resync_hook(resync_hook);

    Ok((state, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_declarative_federation_json_with_policy_and_backends() {
        let cfg_json = r#"{
            "workspace": "/tmp/ws",
            "bind": "127.0.0.1:8787",
            "embedder": "semantic_concept",
            "audit_log": "/tmp/audit.jsonl",
            "skills_dirs": ["/tmp/skills"],
            "world_predicates": ["env:network"],
            "granted_scopes": ["read:workspace", "write:workspace"],
            "freeze_policy": true,
            "policy_rules": [
                {"name": "deny-dotenv", "tool_pattern": "*", "param": "path", "forbid_substrings": [".env"], "effect": "deny", "reason": "secrets"}
            ],
            "mcp_stdio": [{"alias": "ws", "command": "/bin/echo", "args": ["ok"]}],
            "mcp_http": [{"alias": "remote", "url": "http://127.0.0.1:9001/mcp"}],
            "utcp": [{"alias": "orders", "discovery_url": "http://127.0.0.1:9002/.well-known/utcp"}]
        }"#;

        let cfg = FederationConfig::from_json(cfg_json).expect("valid federation config");
        assert_eq!(cfg.workspace, "/tmp/ws");
        assert_eq!(cfg.mcp_stdio.len(), 1);
        assert_eq!(cfg.mcp_http.len(), 1);
        assert_eq!(cfg.utcp.len(), 1);
        assert_eq!(cfg.policy_rules.len(), 1);
        assert!(cfg.freeze_policy);
    }
}
