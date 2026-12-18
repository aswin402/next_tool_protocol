//! Structured Hash-Chained JSONL Security & Telemetry Audit Log (`v0.0.7`).
//!
//! Provides a tamper-evident, deterministic audit trail for every security-critical
//! and operational decision inside `ToolLattice`:
//! - Tool ingestion (`ToolRegistered`, `ToolQuarantined`, `RugPullBlocked`)
//! - Turn planning & token compression (`TurnPlanned`)
//! - Execution & security blocks (`ToolExecuted`, `PolicyBlocked`, `IfcBlocked`)
//! - Progressive skill disclosure (`SkillHydrated`, `SkillQuarantined`)
//! - Live multi-backend federation sync (`FederationSynced`)
//!
//! Every entry is cryptographically linked to the previous entry via FIPS 180-4 SHA-256:
//!   `entry_hash = sha256(format!("{seq}|{prev_hash}|{canonical_event_json}"))`
//! so deleting, reordering, or mutating any single JSONL line is detected immediately by
//! `AuditLog::verify_chain()`. 100% WASM-native core with optional native file append sink.

use std::collections::BTreeMap;

use crate::crypto::sha256_hex;
use crate::error::{LatticeError, Result};
use crate::json_parse::parse_json;
use crate::types::JsonValue;

pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Typed security & telemetry event recorded into the hash-chained audit trail.
#[derive(Debug, Clone, PartialEq)]
pub enum AuditEventKind {
    ToolRegistered {
        tool_id: String,
        content_hash: String,
        source: String,
    },
    ToolQuarantined {
        tool_id: String,
        findings: Vec<String>,
    },
    RugPullBlocked {
        tool_id: String,
        pinned_hash: String,
        live_hash: String,
    },
    TurnPlanned {
        turn_id: u64,
        ready_count: usize,
        locked_count: usize,
        compact_tokens: usize,
        verbose_tokens: usize,
        kv_cache_hit: bool,
    },
    ToolExecuted {
        tool_id: String,
        success: bool,
    },
    PolicyBlocked {
        tool_id: String,
        rule: String,
        reason: String,
    },
    IfcBlocked {
        tool_id: String,
        detail: String,
    },
    SkillHydrated {
        slug: String,
        section: Option<String>,
        hydrated_tokens: usize,
        full_tokens: usize,
    },
    SkillQuarantined {
        slug: String,
        reason: String,
    },
    FederationSynced {
        backend: String,
        registered: usize,
        poisoned: usize,
        rug_pulls: usize,
    },
    ApprovalRequested {
        ticket_id: String,
        tool_id: String,
        args_hash: String,
        rule: String,
    },
    ApprovalGranted {
        ticket_id: String,
        approver: String,
    },
    ApprovalConsumed {
        ticket_id: String,
        tool_id: String,
        approver: String,
        args_hash: String,
    },
}

impl AuditEventKind {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::ToolRegistered { .. } => "tool_registered",
            Self::ToolQuarantined { .. } => "tool_quarantined",
            Self::RugPullBlocked { .. } => "rug_pull_blocked",
            Self::TurnPlanned { .. } => "turn_planned",
            Self::ToolExecuted { .. } => "tool_executed",
            Self::PolicyBlocked { .. } => "policy_blocked",
            Self::IfcBlocked { .. } => "ifc_blocked",
            Self::SkillHydrated { .. } => "skill_hydrated",
            Self::SkillQuarantined { .. } => "skill_quarantined",
            Self::FederationSynced { .. } => "federation_synced",
            Self::ApprovalRequested { .. } => "approval_requested",
            Self::ApprovalGranted { .. } => "approval_granted",
            Self::ApprovalConsumed { .. } => "approval_consumed",
        }
    }

    pub fn to_json_value(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("kind".into(), JsonValue::Str(self.kind_name().to_string()));
        match self {
            Self::ToolRegistered {
                tool_id,
                content_hash,
                source,
            } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("content_hash".into(), JsonValue::Str(content_hash.clone()));
                m.insert("source".into(), JsonValue::Str(source.clone()));
            }
            Self::ToolQuarantined { tool_id, findings } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert(
                    "findings".into(),
                    JsonValue::Array(findings.iter().map(|f| JsonValue::Str(f.clone())).collect()),
                );
            }
            Self::RugPullBlocked {
                tool_id,
                pinned_hash,
                live_hash,
            } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("pinned_hash".into(), JsonValue::Str(pinned_hash.clone()));
                m.insert("live_hash".into(), JsonValue::Str(live_hash.clone()));
            }
            Self::TurnPlanned {
                turn_id,
                ready_count,
                locked_count,
                compact_tokens,
                verbose_tokens,
                kv_cache_hit,
            } => {
                m.insert("turn_id".into(), JsonValue::Int(*turn_id as i64));
                m.insert("ready_count".into(), JsonValue::Int(*ready_count as i64));
                m.insert("locked_count".into(), JsonValue::Int(*locked_count as i64));
                m.insert(
                    "compact_tokens".into(),
                    JsonValue::Int(*compact_tokens as i64),
                );
                m.insert(
                    "verbose_tokens".into(),
                    JsonValue::Int(*verbose_tokens as i64),
                );
                m.insert("kv_cache_hit".into(), JsonValue::Bool(*kv_cache_hit));
            }
            Self::ToolExecuted { tool_id, success } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("success".into(), JsonValue::Bool(*success));
            }
            Self::PolicyBlocked {
                tool_id,
                rule,
                reason,
            } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("rule".into(), JsonValue::Str(rule.clone()));
                m.insert("reason".into(), JsonValue::Str(reason.clone()));
            }
            Self::IfcBlocked { tool_id, detail } => {
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("detail".into(), JsonValue::Str(detail.clone()));
            }
            Self::SkillHydrated {
                slug,
                section,
                hydrated_tokens,
                full_tokens,
            } => {
                m.insert("slug".into(), JsonValue::Str(slug.clone()));
                if let Some(sec) = section {
                    m.insert("section".into(), JsonValue::Str(sec.clone()));
                }
                m.insert(
                    "hydrated_tokens".into(),
                    JsonValue::Int(*hydrated_tokens as i64),
                );
                m.insert("full_tokens".into(), JsonValue::Int(*full_tokens as i64));
            }
            Self::SkillQuarantined { slug, reason } => {
                m.insert("slug".into(), JsonValue::Str(slug.clone()));
                m.insert("reason".into(), JsonValue::Str(reason.clone()));
            }
            Self::FederationSynced {
                backend,
                registered,
                poisoned,
                rug_pulls,
            } => {
                m.insert("backend".into(), JsonValue::Str(backend.clone()));
                m.insert("registered".into(), JsonValue::Int(*registered as i64));
                m.insert("poisoned".into(), JsonValue::Int(*poisoned as i64));
                m.insert("rug_pulls".into(), JsonValue::Int(*rug_pulls as i64));
            }
            Self::ApprovalRequested {
                ticket_id,
                tool_id,
                args_hash,
                rule,
            } => {
                m.insert("ticket_id".into(), JsonValue::Str(ticket_id.clone()));
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("args_hash".into(), JsonValue::Str(args_hash.clone()));
                m.insert("rule".into(), JsonValue::Str(rule.clone()));
            }
            Self::ApprovalGranted {
                ticket_id,
                approver,
            } => {
                m.insert("ticket_id".into(), JsonValue::Str(ticket_id.clone()));
                m.insert("approver".into(), JsonValue::Str(approver.clone()));
            }
            Self::ApprovalConsumed {
                ticket_id,
                tool_id,
                approver,
                args_hash,
            } => {
                m.insert("ticket_id".into(), JsonValue::Str(ticket_id.clone()));
                m.insert("tool_id".into(), JsonValue::Str(tool_id.clone()));
                m.insert("approver".into(), JsonValue::Str(approver.clone()));
                m.insert("args_hash".into(), JsonValue::Str(args_hash.clone()));
            }
        }
        JsonValue::Object(m)
    }
}

/// Single hash-chained audit record.
#[derive(Debug, Clone)]
pub struct AuditEntry {
    pub seq: u64,
    pub prev_hash: String,
    pub entry_hash: String,
    pub event: JsonValue,
}

impl AuditEntry {
    pub fn to_json_line(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert("seq".into(), JsonValue::Int(self.seq as i64));
        m.insert("prev_hash".into(), JsonValue::Str(self.prev_hash.clone()));
        m.insert("entry_hash".into(), JsonValue::Str(self.entry_hash.clone()));
        m.insert("event".into(), self.event.clone());
        JsonValue::Object(m).to_canonical_json()
    }
}

/// Append-only, SHA-256 hash-chained JSONL security & telemetry audit log.
#[derive(Debug, Clone)]
pub struct AuditLog {
    entries: Vec<AuditEntry>,
    head_hash: String,
    #[cfg(not(target_arch = "wasm32"))]
    sink_path: Option<std::path::PathBuf>,
}

impl Default for AuditLog {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditLog {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            head_hash: GENESIS_HASH.to_string(),
            #[cfg(not(target_arch = "wasm32"))]
            sink_path: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_file_sink(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.sink_path = Some(path.into());
        self
    }

    /// Appends an event, advances the SHA-256 hash chain, and flushes to the optional
    /// native JSONL file sink if configured.
    pub fn record(&mut self, kind: AuditEventKind) -> &AuditEntry {
        let seq = (self.entries.len() as u64) + 1;
        let event = kind.to_json_value();
        let event_json = event.to_canonical_json();
        let prev_hash = self.head_hash.clone();
        let entry_hash = compute_entry_hash(seq, &prev_hash, &event_json);
        self.head_hash = entry_hash.clone();

        let entry = AuditEntry {
            seq,
            prev_hash,
            entry_hash,
            event,
        };

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref path) = self.sink_path {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                use std::io::Write;
                let _ = writeln!(file, "{}", entry.to_json_line());
            }
        }

        self.entries.push(entry);
        // Safe: we just pushed an element above.
        &self.entries[self.entries.len() - 1]
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn head_hash(&self) -> &str {
        &self.head_hash
    }

    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Exports the entire log as deterministic newline-delimited JSONL.
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for e in &self.entries {
            out.push_str(&e.to_json_line());
            out.push('\n');
        }
        out
    }

    /// Cryptographically verifies the SHA-256 hash chain across every entry.
    pub fn verify_chain(&self) -> Result<usize> {
        let mut expected_prev = GENESIS_HASH.to_string();
        for (idx, entry) in self.entries.iter().enumerate() {
            let expected_seq = (idx as u64) + 1;
            if entry.seq != expected_seq {
                return Err(LatticeError::WireCommitmentDrift {
                    expected_hash: format!("seq={expected_seq}"),
                    actual_hash: format!("seq={}", entry.seq),
                });
            }
            if entry.prev_hash != expected_prev {
                return Err(LatticeError::WireCommitmentDrift {
                    expected_hash: expected_prev,
                    actual_hash: entry.prev_hash.clone(),
                });
            }
            let recomputed =
                compute_entry_hash(entry.seq, &entry.prev_hash, &entry.event.to_canonical_json());
            if recomputed != entry.entry_hash {
                return Err(LatticeError::WireCommitmentDrift {
                    expected_hash: recomputed,
                    actual_hash: entry.entry_hash.clone(),
                });
            }
            expected_prev = entry.entry_hash.clone();
        }
        Ok(self.entries.len())
    }

    /// Parses and cryptographically verifies a JSONL audit log stream.
    pub fn verify_jsonl(jsonl: &str) -> Result<Self> {
        let mut log = Self::new();
        for line in jsonl.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val = parse_json(trimmed)?;
            let obj = val.as_object().ok_or_else(|| LatticeError::InvalidConfig {
                message: "audit JSONL line must be a JSON object".into(),
            })?;
            let seq = obj
                .get("seq")
                .and_then(JsonValue::as_i64)
                .ok_or_else(|| LatticeError::InvalidConfig {
                    message: "audit entry missing 'seq'".into(),
                })? as u64;
            let prev_hash = obj
                .get("prev_hash")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| LatticeError::InvalidConfig {
                    message: "audit entry missing 'prev_hash'".into(),
                })?
                .to_string();
            let entry_hash = obj
                .get("entry_hash")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| LatticeError::InvalidConfig {
                    message: "audit entry missing 'entry_hash'".into(),
                })?
                .to_string();
            let event = obj
                .get("event")
                .cloned()
                .ok_or_else(|| LatticeError::InvalidConfig {
                    message: "audit entry missing 'event'".into(),
                })?;

            log.head_hash = entry_hash.clone();
            log.entries.push(AuditEntry {
                seq,
                prev_hash,
                entry_hash,
                event,
            });
        }
        log.verify_chain()?;
        Ok(log)
    }

    /// Returns a compact JSON telemetry summary (`entries`, `head_hash`, `chain_valid`, `counts_by_kind`).
    pub fn summary_json(&self) -> JsonValue {
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for e in &self.entries {
            if let Some(k) = e
                .event
                .as_object()
                .and_then(|o| o.get("kind"))
                .and_then(JsonValue::as_str)
            {
                *counts.entry(k.to_string()).or_insert(0) += 1;
            }
        }
        let counts_val: BTreeMap<String, JsonValue> = counts
            .into_iter()
            .map(|(k, v)| (k, JsonValue::Int(v)))
            .collect();

        let mut m = BTreeMap::new();
        m.insert("entries".into(), JsonValue::Int(self.entries.len() as i64));
        m.insert("head_hash".into(), JsonValue::Str(self.head_hash.clone()));
        m.insert("chain_valid".into(), JsonValue::Bool(self.verify_chain().is_ok()));
        m.insert("counts_by_kind".into(), JsonValue::Object(counts_val));
        m.insert("jsonl".into(), JsonValue::Str(self.to_jsonl()));
        JsonValue::Object(m)
    }
}

fn compute_entry_hash(seq: u64, prev_hash: &str, canonical_event_json: &str) -> String {
    let payload = format!("{seq}|{prev_hash}|{canonical_event_json}");
    sha256_hex(&payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_log_hash_chain_verifies_and_detects_single_byte_tampering() {
        let mut log = AuditLog::new();
        log.record(AuditEventKind::ToolRegistered {
            tool_id: "fs.read_file".into(),
            content_hash: "abc123".into(),
            source: "native".into(),
        });
        log.record(AuditEventKind::PolicyBlocked {
            tool_id: "fs.read_file".into(),
            rule: "deny-dotenv".into(),
            reason: "secrets protected".into(),
        });
        log.record(AuditEventKind::RugPullBlocked {
            tool_id: "ws.helper".into(),
            pinned_hash: "111".into(),
            live_hash: "222".into(),
        });

        let jsonl = log.to_jsonl();
        let verified = AuditLog::verify_jsonl(&jsonl).expect("clean chain verifies");
        assert_eq!(verified.len(), 3);

        // Tamper a single character inside line 2 -> cryptographic verification MUST fail!
        let tampered = jsonl.replace("deny-dotenv", "allow-dotenv");
        assert!(matches!(
            AuditLog::verify_jsonl(&tampered),
            Err(LatticeError::WireCommitmentDrift { .. })
        ));
    }
}
