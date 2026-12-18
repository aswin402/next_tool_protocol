//! Cryptographic Human-in-the-Loop Approval Kernel (`v0.0.8`, 100% WASM-native).
//!
//! Solves the classic **Approval Replay / Parameter-Swap / TOCTOU** vulnerability
//! in interactive `PolicyDecision::Ask` workflows:
//! 1. **Exact Argument Binding:** Every pending ticket commits to
//!    `args_hash = sha256("{tool_id}|{canonical_args_json}")`. Attempting to reuse
//!    an approved token after modifying even a single character or cent fails immediately.
//! 2. **Single-Use Consumption:** Validating a token atomically transitions
//!    `Approved -> Consumed`, making approval replay attacks structurally impossible.
//! 3. **Strict `Deny > Ask` Dominance:** Approval tokens satisfy ONLY `PolicyDecision::Ask`;
//!    they can NEVER bypass `PolicyDecision::Deny`, missing `MiniScope` capabilities,
//!    or `IfcRuntime` confidentiality/integrity blocks.

use std::collections::BTreeMap;

use crate::crypto::sha256_hex;
use crate::error::{LatticeError, Result};
use crate::types::JsonValue;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalStatus {
    Pending,
    Approved {
        approver: String,
        token_hash: String,
    },
    Denied {
        approver: String,
        reason: String,
    },
    Consumed {
        approver: String,
    },
}

impl ApprovalStatus {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Approved { .. } => "approved",
            Self::Denied { .. } => "denied",
            Self::Consumed { .. } => "consumed",
        }
    }
}

/// Cryptographically argument-bound approval ticket for a `PolicyDecision::Ask` tool call.
#[derive(Debug, Clone)]
pub struct ApprovalTicket {
    pub ticket_id: String,
    pub tool_id: String,
    pub args_hash: String,
    pub rule: String,
    pub reason: String,
    pub status: ApprovalStatus,
}

impl ApprovalTicket {
    pub fn to_json_value(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("ticket_id".into(), JsonValue::Str(self.ticket_id.clone()));
        m.insert("tool_id".into(), JsonValue::Str(self.tool_id.clone()));
        m.insert("args_hash".into(), JsonValue::Str(self.args_hash.clone()));
        m.insert("rule".into(), JsonValue::Str(self.rule.clone()));
        m.insert("reason".into(), JsonValue::Str(self.reason.clone()));
        m.insert(
            "status".into(),
            JsonValue::Str(self.status.label().to_string()),
        );
        match &self.status {
            ApprovalStatus::Approved { approver, .. }
            | ApprovalStatus::Consumed { approver } => {
                m.insert("approver".into(), JsonValue::Str(approver.clone()));
            }
            ApprovalStatus::Denied { approver, reason } => {
                m.insert("approver".into(), JsonValue::Str(approver.clone()));
                m.insert("deny_reason".into(), JsonValue::Str(reason.clone()));
            }
            ApprovalStatus::Pending => {}
        }
        JsonValue::Object(m)
    }
}

/// Receipt returned when a single-use approval token is verified and consumed.
#[derive(Debug, Clone)]
pub struct ApprovalReceipt {
    pub ticket_id: String,
    pub approver: String,
    pub args_hash: String,
}

/// Computes canonical SHA-256 commitment over `(tool_id, canonical_args)`.
pub fn compute_args_hash(tool_id: &str, canonical_args: &BTreeMap<String, JsonValue>) -> String {
    let payload = format!(
        "{tool_id}|{}",
        JsonValue::Object(canonical_args.clone()).to_canonical_json()
    );
    sha256_hex(&payload)
}

/// Deterministic, single-use human-in-the-loop approval store.
#[derive(Debug, Clone, Default)]
pub struct ApprovalStore {
    tickets: BTreeMap<String, ApprovalTicket>,
    token_hash_to_ticket: BTreeMap<String, String>,
    next_seq: u64,
}

impl ApprovalStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a pending approval ticket pinned to `(tool_id, canonical_args)`.
    pub fn request_approval(
        &mut self,
        tool_id: &str,
        canonical_args: &BTreeMap<String, JsonValue>,
        rule: &str,
        reason: &str,
    ) -> ApprovalTicket {
        self.next_seq += 1;
        let args_hash = compute_args_hash(tool_id, canonical_args);
        let short = &args_hash[..10.min(args_hash.len())];
        let ticket_id = format!("apr_{}_{}", self.next_seq, short);

        let ticket = ApprovalTicket {
            ticket_id: ticket_id.clone(),
            tool_id: tool_id.to_string(),
            args_hash,
            rule: rule.to_string(),
            reason: reason.to_string(),
            status: ApprovalStatus::Pending,
        };
        self.tickets.insert(ticket_id, ticket.clone());
        ticket
    }

    /// Approves a pending ticket and mints a single-use cryptographic approval token.
    pub fn approve(&mut self, ticket_id: &str, approver: &str) -> Result<String> {
        let ticket = self
            .tickets
            .get_mut(ticket_id)
            .ok_or_else(|| LatticeError::InvalidConfig {
                message: format!("approval ticket '{ticket_id}' not found"),
            })?;
        if ticket.status != ApprovalStatus::Pending {
            return Err(LatticeError::PolicyDenied {
                tool_id: ticket.tool_id.clone(),
                rule: "approval-state".into(),
                reason: format!(
                    "ticket '{ticket_id}' is already '{}', cannot approve",
                    ticket.status.label()
                ),
            });
        }

        let seed = format!(
            "tl-approve|{}|{}|{}|{}",
            ticket.ticket_id, ticket.tool_id, ticket.args_hash, approver
        );
        let digest = sha256_hex(&seed);
        let token = format!("tl_apr_{}_{}", ticket.ticket_id, &digest[..24]);
        let token_hash = sha256_hex(&token);

        ticket.status = ApprovalStatus::Approved {
            approver: approver.to_string(),
            token_hash: token_hash.clone(),
        };
        self.token_hash_to_ticket
            .insert(token_hash, ticket.ticket_id.clone());
        Ok(token)
    }

    /// Permanently denies a pending approval ticket.
    pub fn deny(&mut self, ticket_id: &str, approver: &str, reason: &str) -> Result<()> {
        let ticket = self
            .tickets
            .get_mut(ticket_id)
            .ok_or_else(|| LatticeError::InvalidConfig {
                message: format!("approval ticket '{ticket_id}' not found"),
            })?;
        if ticket.status != ApprovalStatus::Pending {
            return Err(LatticeError::PolicyDenied {
                tool_id: ticket.tool_id.clone(),
                rule: "approval-state".into(),
                reason: format!(
                    "ticket '{ticket_id}' is already '{}', cannot deny",
                    ticket.status.label()
                ),
            });
        }
        ticket.status = ApprovalStatus::Denied {
            approver: approver.to_string(),
            reason: reason.to_string(),
        };
        Ok(())
    }

    /// Verifies a single-use approval token against `(tool_id, canonical_args)` and
    /// atomically consumes it on success.
    ///
    /// Rejects:
    /// - Unknown/forged tokens
    /// - Already consumed or denied tickets (zero replay)
    /// - Any tool ID or parameter mismatch (zero parameter-swap TOCTOU)
    pub fn verify_and_consume(
        &mut self,
        token: &str,
        tool_id: &str,
        canonical_args: &BTreeMap<String, JsonValue>,
    ) -> Result<ApprovalReceipt> {
        let tok_hash = sha256_hex(token.trim());
        let ticket_id = self
            .token_hash_to_ticket
            .get(&tok_hash)
            .cloned()
            .ok_or_else(|| LatticeError::PolicyDenied {
                tool_id: tool_id.to_string(),
                rule: "approval-invalid".into(),
                reason: "unknown or forged approval token".into(),
            })?;

        let ticket = self
            .tickets
            .get_mut(&ticket_id)
            .ok_or_else(|| LatticeError::PolicyDenied {
                tool_id: tool_id.to_string(),
                rule: "approval-missing".into(),
                reason: "approval ticket missing".into(),
            })?;

        let approver = match &ticket.status {
            ApprovalStatus::Approved { approver, .. } => approver.clone(),
            ApprovalStatus::Consumed { .. } => {
                return Err(LatticeError::PolicyDenied {
                    tool_id: tool_id.to_string(),
                    rule: "approval-replay".into(),
                    reason: format!("approval token for '{ticket_id}' was already consumed"),
                });
            }
            ApprovalStatus::Denied { reason, .. } => {
                return Err(LatticeError::PolicyDenied {
                    tool_id: tool_id.to_string(),
                    rule: "approval-denied".into(),
                    reason: format!("ticket '{ticket_id}' was denied: {reason}"),
                });
            }
            ApprovalStatus::Pending => {
                return Err(LatticeError::PolicyDenied {
                    tool_id: tool_id.to_string(),
                    rule: "approval-pending".into(),
                    reason: format!("ticket '{ticket_id}' is still pending human approval"),
                });
            }
        };

        let live_hash = compute_args_hash(tool_id, canonical_args);
        if ticket.tool_id != tool_id || ticket.args_hash != live_hash {
            return Err(LatticeError::PolicyDenied {
                tool_id: tool_id.to_string(),
                rule: "approval-args-mismatch".into(),
                reason: format!(
                    "approval token '{ticket_id}' is cryptographically pinned to different tool/arguments (parameter-swap blocked)"
                ),
            });
        }

        ticket.status = ApprovalStatus::Consumed {
            approver: approver.clone(),
        };
        Ok(ApprovalReceipt {
            ticket_id,
            approver,
            args_hash: live_hash,
        })
    }

    pub fn get(&self, ticket_id: &str) -> Option<&ApprovalTicket> {
        self.tickets.get(ticket_id)
    }

    pub fn list_json(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .tickets
            .values()
            .map(ApprovalTicket::to_json_value)
            .collect();
        let mut m = BTreeMap::new();
        m.insert("count".into(), JsonValue::Int(items.len() as i64));
        m.insert("tickets".into(), JsonValue::Array(items));
        JsonValue::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_token_blocks_parameter_swap_and_replay_attacks() {
        let mut store = ApprovalStore::new();
        let mut args = BTreeMap::new();
        args.insert("order_id".into(), JsonValue::Str("ORD-100".into()));
        args.insert("amount_cents".into(), JsonValue::Int(2500));

        let ticket = store.request_approval(
            "orders.refund_order",
            &args,
            "default-safe-ask",
            "financial mutation requires human approval",
        );
        let token = store
            .approve(&ticket.ticket_id, "finance-lead@acme.com")
            .expect("approve pending ticket");

        // Attack 1: Parameter-swap tampering (`2500` -> `999999`) -> MUST REJECT!
        let mut tampered = args.clone();
        tampered.insert("amount_cents".into(), JsonValue::Int(999_999));
        assert!(matches!(
            store.verify_and_consume(&token, "orders.refund_order", &tampered),
            Err(LatticeError::PolicyDenied { ref rule, .. }) if rule == "approval-args-mismatch"
        ));

        // Valid execution with exact pinned arguments -> SUCCEEDS!
        let receipt = store
            .verify_and_consume(&token, "orders.refund_order", &args)
            .expect("exact pinned args consume token");
        assert_eq!(receipt.approver, "finance-lead@acme.com");

        // Attack 2: Replay same token a second time -> MUST REJECT!
        assert!(matches!(
            store.verify_and_consume(&token, "orders.refund_order", &args),
            Err(LatticeError::PolicyDenied { ref rule, .. }) if rule == "approval-replay"
        ));
    }
}
