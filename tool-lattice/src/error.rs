use std::fmt;

/// Unified error type for `tool-lattice`.
///
/// Follows zero-unwrap discipline: every failure mode is explicit, typed, and
/// carries actionable recovery guidance suitable for both humans and AI models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LatticeError {
    DuplicateTool {
        id: String,
    },
    ToolNotFound {
        id: String,
    },
    ToolQuarantined {
        id: String,
        reason: String,
    },
    RugPullDetected {
        id: String,
        pinned_hash: String,
        live_hash: String,
    },
    PoisoningDetected {
        id: String,
        findings: Vec<String>,
    },
    PreconditionUnsatisfied {
        tool_id: String,
        missing: Vec<String>,
        suggested_chain: Vec<String>,
    },
    ValidationFailed {
        tool_id: String,
        parameter: String,
        message: String,
        hint: String,
    },
    PolicyDenied {
        tool_id: String,
        rule: String,
        reason: String,
    },
    MonotonicityViolation {
        detail: String,
    },
    InformationFlowViolation {
        tool_id: String,
        detail: String,
    },
    BudgetExceeded {
        required_tokens: usize,
        budget_tokens: usize,
    },
    WireCommitmentDrift {
        expected_hash: String,
        actual_hash: String,
    },
    ExecutionFailed {
        tool_id: String,
        message: String,
    },
    InvalidConfig {
        message: String,
    },
}

impl fmt::Display for LatticeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTool { id } => write!(f, "tool '{id}' is already registered"),
            Self::ToolNotFound { id } => write!(f, "tool '{id}' was not found in registry"),
            Self::ToolQuarantined { id, reason } => {
                write!(f, "tool '{id}' is quarantined: {reason}")
            }
            Self::RugPullDetected {
                id,
                pinned_hash,
                live_hash,
            } => write!(
                f,
                "rug-pull drift on tool '{id}': pinned hash {pinned_hash} != live hash {live_hash}"
            ),
            Self::PoisoningDetected { id, findings } => {
                write!(
                    f,
                    "tool poisoning detected in '{id}': {}",
                    findings.join("; ")
                )
            }
            Self::PreconditionUnsatisfied {
                tool_id,
                missing,
                suggested_chain,
            } => write!(
                f,
                "preconditions unsatisfied for '{tool_id}': missing [{}]; suggested prerequisite chain: [{}]",
                missing.join(", "),
                suggested_chain.join(" -> ")
            ),
            Self::ValidationFailed {
                tool_id,
                parameter,
                message,
                hint,
            } => write!(
                f,
                "invalid argument '{parameter}' for tool '{tool_id}': {message}. Hint: {hint}"
            ),
            Self::PolicyDenied {
                tool_id,
                rule,
                reason,
            } => write!(f, "policy '{rule}' denied '{tool_id}': {reason}"),
            Self::MonotonicityViolation { detail } => {
                write!(f, "monotonic privilege confinement violated: {detail}")
            }
            Self::InformationFlowViolation { tool_id, detail } => {
                write!(f, "IFC security policy blocked '{tool_id}': {detail}")
            }
            Self::BudgetExceeded {
                required_tokens,
                budget_tokens,
            } => write!(
                f,
                "token budget exceeded: required {required_tokens} > budget {budget_tokens}"
            ),
            Self::WireCommitmentDrift {
                expected_hash,
                actual_hash,
            } => write!(
                f,
                "KV-cache wire prefix drift detected: expected {expected_hash}, got {actual_hash}"
            ),
            Self::ExecutionFailed { tool_id, message } => {
                write!(f, "execution of '{tool_id}' failed: {message}")
            }
            Self::InvalidConfig { message } => write!(f, "invalid configuration: {message}"),
        }
    }
}

impl std::error::Error for LatticeError {}

pub type Result<T> = std::result::Result<T, LatticeError>;
