//! Committing a sampling step's accepted tokens into the request slots' state.
//!
//! Once a step's tokens are chosen, one launch folds them into the slots: the next input token, the
//! continuation and stop predicate, the three lengths a slot tracks, and the penalty counts that bias
//! later sampling. The state is the worker's — `ops` names it and writes it, allocates nothing and
//! keeps nothing.
//!
//! ```text
//! decode    verified += 1                            logical += 1   sampling += 1
//! verify    verified  = visible + points              logical  = host_logical + points
//!                                                     sampling = host_sampling + points
//! explicit  verified  = host cache length             logical, sampling from the host columns
//! count     nothing but the penalty add below          (a verification's accepted drafts)
//! all       future[slot, 0] = token;  predicate[slot] = continuation;
//!           penalties[slot, token] += valid · active   (for the rows that count penalties)
//! ```
//!
//! The rows come from the step's `[8, capacity]` i32 column table — slot, mode, task, the host cache
//! length, host logical and sampling positions, the verification base visible length and whether the
//! row counts penalties. Slots are unique within a step, so each row's reads and writes of its slot
//! need no ordering; the penalty accumulation is an atomic add, as an indexed accumulation is.
//!
//! **Two sentinels make a row inert, and they are what lets a warm batch be recorded.** A row whose
//! *task* is `-1` samples nothing: its token-state stores and its penalty add are skipped, and the
//! per-task views are not read (the loads are masked off). A row whose *slot* is `-1` has no
//! destination at all: **every store into the slot state is skipped**, including the three lengths
//! this operator maintains. So `count` may be the bucket's whole row count with padding rows staged
//! as `slot = task = -1`, and the launch changes nothing — which is how a warmup capture can record
//! the serving graph without advancing a slot's counts or its positions.
//!
//! The masked-by-slot rule is deliberate: a length stored under the row mask rather than under
//! `slot >= 0` would make a padded row write `state[-1]`, which a CUDA launch turns into a write
//! outside the tensor. The sentinel is honoured here on every store, and the
//! registry states it.


use crate::Op;
use crate::operand::Operand;

/// The arguments of `slot_commit`.
///
/// The per-task columns are indexed by each row's task; the state tensors are indexed by its slot.
///
/// A sampled token is a row of `penalties`, so the operator installs only a token that is one: a
/// value at or above the vocabulary writes no next input column, no predicate and no
/// penalty weight, and leaves the slot's token state as it was. A sampler can return such a value
/// (an `argmax` over a row with no numeric value returns the row's width), and installing it would
/// hand the next step an id the embedding cannot address and land a count in the next slot's row.
/// Whether the batch is served is the caller's decision, taken where the tokens are read back.
#[derive(Clone, ops::Args)]
#[listed]
pub struct CommitArgs {
    /// `[COMMIT_FIELDS, capacity]` of the index type (i32): the step's commit rows, unit-strided
    /// within a field.
    pub columns: Operand,
    /// `[tasks]` of the index type: the sampled token of each task.
    pub tokens: Operand,
    /// `[tasks]` i32, i64 or u8: whether the task's sample is valid.
    pub valid: Operand,
    /// `[tasks]` i32, i64 or u8: whether the task is active in this step.
    pub active: Operand,
    /// `[tasks]` u8: whether the task continues.
    pub continuation: Operand,
    /// `[tasks]` of the index type: the accepted span's length per task.
    pub points: Operand,
    /// `[slots, width]` of the index type: the next input token goes to column 0.
    #[written]
    pub future: Operand,
    /// `[slots]` u8: receives the continuation predicate.
    #[written]
    pub predicates: Operand,
    /// `[slots]` of the index type: the slot's logical position.
    #[written]
    pub logical: Operand,
    /// `[slots]` of the index type: the slot's sampling position.
    #[written]
    pub sampling: Operand,
    /// `[slots]` i32: the slot's verified length.
    #[written]
    pub verified: Operand,
    /// `[slots, vocabulary]` i32: accumulates the accepted tokens' penalty weights.
    #[written]
    pub penalties: Operand,
    /// The step's commit rows.
    pub count: u64,
}

/// Apply a sampling step's commit rows to the slots' state.
pub struct SlotCommit;

impl Op for SlotCommit {
    const NAME: &'static str = "slot_commit";

    type Args<'a> = CommitArgs;
}

/// The arguments of `verify_commit`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct VerifyCommitArgs {
    pub columns: Operand,
    pub commit_mask: Operand,
    pub firsts: Operand,
    pub committed: Operand,
    pub ids: Operand,
    pub valid: Operand,
    pub active: Operand,
    pub continuation: Operand,
    pub points: Operand,
    pub call_slots: Operand,
    pub prop_tokens: Operand,
    pub prop_parents: Operand,
    pub token_frames: Operand,
    pub state_frames: Operand,
    #[written]
    pub future: Operand,
    #[written]
    pub future_parents: Operand,
    #[written]
    pub predicates: Operand,
    #[written]
    pub logical: Operand,
    #[written]
    pub sampling: Operand,
    #[written]
    pub verified: Operand,
    #[written]
    pub penalties: Operand,
    #[written]
    pub agreed_out: Operand,
    #[written]
    pub last_out: Operand,
    #[written]
    pub logical_out: Operand,
    #[written]
    pub sampling_out: Operand,
    #[written]
    pub from_frames: Operand,
    #[written]
    pub from_first: Operand,
    #[written]
    pub into_first: Operand,
    pub rows: u64,
    pub drafts: u64,
    pub frames: u64,
    pub write_proposal: u64,
}

/// Fused verification epilogue: commit verified tokens, install proposals, prepare state-frame
/// indices, and gather updated slot positions in a single launch.
pub struct VerifyCommit;

impl Op for VerifyCommit {
    const NAME: &'static str = "verify_commit";

    type Args<'a> = VerifyCommitArgs;
}
