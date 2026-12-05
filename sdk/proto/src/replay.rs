//! Shared in-memory replay batch types recorded from real traffic for pre-switch verification
//! (`Sanitizer`).
//!
//! Pure host-RAM value types exchanged between the leader daemon's `ReplayBuffer` and the
//! `Sanitizer` child process (including dedicated/offloaded verification GPUs). Never persisted
//! to disk, and strictly populated from real served traffic with no synthetic fallback.

use serde::{Deserialize, Serialize};

/// Whether a captured replay step ran as prompt prefill or autoregressive decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayKind {
    Prefill,
    Decode,
}

/// One real request's slice inside a captured [`ReplayBatch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayRow {
    /// Request identifier assigned by the daemon.
    pub request_id: u64,
    /// Prompt and previously generated token IDs committed before the captured step.
    pub prefix_tokens: Vec<u32>,
    /// Token IDs processed during the captured step (prompt chunk or decode input token).
    pub step_tokens: Vec<u32>,
    /// Observed real subsequent tokens (up to `D = 4` steps) available for teacher-forced
    /// follow-up verification when recorded after the step.
    #[serde(default)]
    pub followup_tokens: Vec<u32>,
    /// Sampling seed carried by the request, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Step kind of this row.
    pub kind: ReplayKind,
    /// Whether the originating request carried multimodal inputs (images/video) beyond raw token
    /// IDs, allowing text-only replay filters to exclude multimodal rows cleanly.
    #[serde(default)]
    pub has_multimodal: bool,
}

impl ReplayRow {
    /// Total tokens carried by this row (prefix + captured step + observed follow-up).
    pub fn total_tokens(&self) -> usize {
        self.prefix_tokens
            .len()
            .saturating_add(self.step_tokens.len())
            .saturating_add(self.followup_tokens.len())
    }

    /// Exact host-RAM footprint of this row in bytes (struct size plus token vector payloads).
    pub fn host_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(
            self.total_tokens()
                .saturating_mul(std::mem::size_of::<u32>()),
        )
    }
}

/// One captured batch of real prefill/decode rows recorded by the leader daemon's `ReplayBuffer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayBatch {
    /// Monotonically increasing sequence number assigned when recorded in the ring buffer.
    pub seq: u64,
    /// Real request rows participating in this batch.
    pub rows: Vec<ReplayRow>,
}

impl ReplayBatch {
    /// Total tokens across all rows in this batch.
    pub fn total_tokens(&self) -> usize {
        self.rows
            .iter()
            .fold(0usize, |acc, row| acc.saturating_add(row.total_tokens()))
    }

    /// Maximum single-row token count across all rows in this batch.
    pub fn max_row_tokens(&self) -> usize {
        self.rows
            .iter()
            .map(ReplayRow::total_tokens)
            .max()
            .unwrap_or(0)
    }

    /// Exact host-RAM footprint of this batch in bytes.
    pub fn host_bytes(&self) -> usize {
        self.rows
            .iter()
            .fold(std::mem::size_of::<Self>(), |acc, row| {
                acc.saturating_add(row.host_bytes())
            })
    }

    /// Whether any row in this batch originated from a multimodal request.
    pub fn has_multimodal(&self) -> bool {
        self.rows.iter().any(|row| row.has_multimodal)
    }
}

fn default_true() -> bool {
    true
}

/// Selection bounds applied by `ReplayBuffer::snapshot` when assembling batches for `Sanitizer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFilter {
    /// Maximum total tokens summed across all returned batches (`sanitizer_config.replay_tokens`).
    pub max_total_tokens: usize,
    /// Optional upper bound on any single row's total token length (bounded by `Sanitizer`
    /// `memory_limit` / KV capacity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_row_tokens: Option<usize>,
    /// Maximum number of batches to return.
    pub max_batches: usize,
    /// Exclude rows carrying multimodal inputs so text-only token replay never omits visual
    /// conditioning (defaults to `true`).
    #[serde(default = "default_true")]
    pub exclude_multimodal: bool,
}

impl Default for ReplayFilter {
    fn default() -> Self {
        Self {
            max_total_tokens: 8192,
            max_row_tokens: None,
            max_batches: 16,
            exclude_multimodal: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_types_round_trip_and_report_exact_host_bytes() {
        let row = ReplayRow {
            request_id: 7,
            prefix_tokens: vec![1, 2, 3, 4],
            step_tokens: vec![5],
            followup_tokens: vec![6, 7, 8, 9],
            seed: Some(42),
            kind: ReplayKind::Decode,
            has_multimodal: false,
        };
        assert_eq!(row.total_tokens(), 9);
        assert_eq!(
            row.host_bytes(),
            std::mem::size_of::<ReplayRow>() + 9 * std::mem::size_of::<u32>()
        );

        let batch = ReplayBatch {
            seq: 11,
            rows: vec![row],
        };
        assert_eq!(batch.total_tokens(), 9);
        assert_eq!(batch.max_row_tokens(), 9);
        assert!(!batch.has_multimodal());

        let json = serde_json::to_string(&batch).unwrap();
        let decoded: ReplayBatch = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, batch);

        let filter: ReplayFilter =
            serde_json::from_str(r#"{"max_total_tokens":4096,"max_batches":8}"#).unwrap();
        assert!(filter.exclude_multimodal);
        assert_eq!(filter.max_row_tokens, None);
    }
}
