//! Shared in-memory replay batch types recorded from real traffic for pre-switch verification
//! (`Sanitizer`).
//!
//! Pure host-RAM value types exchanged between the leader daemon's `ReplayBuffer` and the
//! `Sanitizer` child process (including dedicated/offloaded verification GPUs). Never persisted
//! to disk, and strictly populated from real served traffic with no synthetic fallback.

use serde::{Deserialize, Serialize};

/// The halves a self-calibration splits a replayed batch into (`B/2 + B/2`).
const CALIBRATION_HALVES: usize = 2;

/// The rows each half of a self-calibration holds in a batch the natural-noise bound is designed
/// for: with two, the largest divergence between the halves rests on more than one row.
const MIN_ROWS_PER_HALF: usize = 2;

/// The rows (real requests) of a replayed batch the sanitizer's natural-noise bound is
/// designed to be calibrated on. The bound is a multiple of the largest divergence between the
/// halves of a batch, and a batch of fewer rows makes that maximum an under-sampled estimate that
/// a single row's near-tie position can decide. The daemon's `ReplayBuffer` hands a verification
/// batches of this many rows first; a verification that could calibrate only on fewer rows still
/// runs and states so ([`calibration_statement`]).
pub const TARGET_CALIBRATION_ROWS: usize = CALIBRATION_HALVES * MIN_ROWS_PER_HALF;

/// How a verification's verdict and an update's report state the rows its natural-noise bound was
/// calibrated on. `rows` is the number of real requests in the widest real batch the calibration
/// split, and `placements` the rows that batch was replayed in: the sanitizer places fewer real
/// requests than [`TARGET_CALIBRATION_ROWS`] again, at other positions within the batch, until
/// the batch is that wide when the deployment's decode steps hold that many rows. A batch replayed
/// in fewer rows than that makes the bound a few-sample estimate, which the statement says.
pub fn calibration_statement(rows: u64, placements: u64) -> String {
    let requests = if rows == 1 { "request" } else { "requests" };
    if placements < TARGET_CALIBRATION_ROWS as u64 {
        format!(
            "calibration used only {rows} real {requests} in {placements} batch rows, fewer than \
             the {TARGET_CALIBRATION_ROWS} rows the bound is designed for, so this bound is a \
             few-sample estimate"
        )
    } else if rows < placements {
        format!(
            "calibration used {rows} real {requests} placed in {placements} batch rows, the \
             width the bound is designed for"
        )
    } else {
        format!("calibration used {rows} rows (real requests)")
    }
}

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
    /// Optional upper bound on any single row's total token length (the model's context
    /// length and its follow-up tokens).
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

    #[test]
    fn a_calibration_on_fewer_rows_than_the_bound_is_designed_for_states_it() {
        let few = calibration_statement(1, 1);
        assert!(few.contains("only 1 real request in 1 batch rows"), "{few}");
        assert!(few.contains("fewer than the 4 rows"), "{few}");

        let three = calibration_statement(3, 3);
        assert!(three.contains("only 3 real requests"), "{three}");
        assert!(three.contains("few-sample estimate"), "{three}");

        let placed = calibration_statement(1, TARGET_CALIBRATION_ROWS as u64);
        assert!(
            placed.contains("1 real request placed in 4 batch rows"),
            "{placed}"
        );
        assert!(!placed.contains("few-sample"), "{placed}");

        let enough = calibration_statement(TARGET_CALIBRATION_ROWS as u64, 4);
        assert!(enough.contains("4 rows"), "{enough}");
        assert!(!enough.contains("fewer than"), "{enough}");
    }
}
