//! A replica's role: which requests it takes.
//!
//! Every replica is built to serve both phases, and its role decides only which requests it
//! admits from its next step on (`replicas.<id>.role`).

use serde::{Deserialize, Serialize};

/// The requests a replica takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Only prompts.
    Prefill,
    /// Only token generation.
    Decode,
    /// Both.
    Mixed,
}

impl Role {
    /// Whether the replica computes prompts.
    pub fn prefills(self) -> bool {
        matches!(self, Role::Prefill | Role::Mixed)
    }

    /// Whether the replica generates tokens.
    pub fn decodes(self) -> bool {
        matches!(self, Role::Decode | Role::Mixed)
    }
}
