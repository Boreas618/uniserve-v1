//! What a policy decides: the output of one step, and the victims of a shortage.

use serde::{Deserialize, Serialize};

use crate::ids::{BlockId, PhaseId, RequestId};
use crate::view::BlockView;

/// One step's decision (design §4.4). The mechanism executes the entries in
/// order.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DispatchOutput {
    /// Waiting requests to admit, in order. The mechanism admits each; the
    /// first one it cannot place and the ones after it stay waiting.
    pub admit: Vec<RequestId>,
    /// Waiting requests to reject as over capacity.
    pub reject: Vec<RequestId>,
    /// This step's work, in the order it runs: which request, which phase, how
    /// many tokens. A prefill phase's token count is its chunk size, so a
    /// policy that sizes chunks by decode latency or batches by SLO does it in
    /// this one decision.
    pub work: Vec<Work>,
    /// Device pages to write to the host KV cache beyond the mechanism's own
    /// write policy, in order. The mechanism offers each page named to the
    /// host once: a page already on the host or being written there, or one
    /// whose last write stored nothing while nothing that could change that
    /// has happened since, is skipped. A page is named in the step it should
    /// be written, not again in every step after it.
    pub offload: Vec<BlockId>,
    /// Requests whose prefix hit to deepen through KV storage, in order. The
    /// mechanism deepens only by at least [`crate::Limits::prefetch_min_tokens`].
    pub prefetch: Vec<RequestId>,
    /// Requests whose draft cache to refill, in order.
    pub refill: Vec<RequestId>,
}

/// One piece of this step's work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Work {
    pub request: RequestId,
    pub phase: PhaseId,
    /// Tokens the phase is to run: a prefill chunk's size, a decode step's
    /// token count, a denoising step's latent units. The mechanism charges it
    /// against the step's token budget and the phase's class.
    pub tokens: u32,
}

/// What earlier steps submitted and the mechanism has not completed.
///
/// A batch is one numerical call on one block, so a policy cannot derive these
/// counts from its own dispatched work alone. They are not spent out of this
/// step's token and call budgets — those are per step — but they are how many
/// prefill batches the step already has outstanding, which a policy's prefill
/// window bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inflight {
    /// Batches submitted and not yet complete.
    pub batches: u32,
    /// Those of them carrying prefill work.
    pub prefill_batches: u32,
}

/// The room this step has left (design §4.4).
///
/// The policy emits a `DispatchOutput` that fits it; a dispatch output over the step's token, call,
/// graph-tier or slot limits is a policy failure, and a dispatch output whose work does
/// not fit the free KV units after `preempt` leaves that work to the next step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Room {
    /// The step number this room belongs to.
    pub step: u64,
    /// Free device KV cache units.
    pub kv_units: u64,
    /// Free request slots.
    pub slots: usize,
    /// This step's token cap (the deployment's `max_num_batched_tokens`, clamped to the
    /// captured graphs' ceiling). It is the step's own budget: work submitted in earlier steps
    /// was charged to those steps.
    pub token_budget: u32,
    /// This step's call cap (`scheduler_config.max_batch`, clamped likewise).
    pub call_budget: usize,
    /// The most prompt tokens one request prefills in this step
    /// (`scheduler_config.chunked_prefill_size`, at most `token_budget`).
    pub chunk_tokens: u32,
    /// The captured graph tiers, in tokens, ascending.
    pub graph_tiers: Vec<u32>,
    /// The KV page size in tokens, so a policy can clip a prefill chunk at a
    /// page boundary.
    pub page_tokens: u32,
    /// While an epoch warms, the tokens that may still newly write the prefix
    /// cache; `None` outside warming.
    pub prefill_tokens: Option<u32>,
    /// Work submitted by earlier steps and still in flight.
    pub inflight: Inflight,
    /// The device KV cache's total units, so a policy can reject a request
    /// whose worst-case reservation can never fit.
    pub capacity_units: u64,
}

/// Which storage is short.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Storage {
    /// Device KV cache units.
    KvUnits,
    /// Device units of recurrent-state checkpoints, one checkpoint a unit, in a region of their
    /// own: the shortage's blocks are the cached checkpoints, which a checkpoint no request holds
    /// relieves, and a running request's end frees those it holds.
    StateUnits,
    /// Host KV page pool.
    HostPages,
    /// Encoder cache.
    EncoderEntries,
}

/// A shortage the mechanism asks the policy to relieve (design §4.4, `specs/design.md` §5.3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shortage {
    pub kind: Storage,
    /// Units, pages or entries needed.
    pub need: u64,
    /// The shared blocks of the short storage that no request holds, the ones a shortage may
    /// take, with their last reads and positions: what a policy orders when it names blocks. The
    /// base states the least recently read of them, at least `need` and [`SHORTAGE_BLOCKS`] when
    /// it holds as many, so that the message stays within a call's fuel however large the
    /// cache.
    pub blocks: Vec<BlockView>,
}

/// The fewest blocks a shortage states when the storage holds as many that no request holds.
pub const SHORTAGE_BLOCKS: usize = 1024;

impl Shortage {
    /// The shared blocks of the short storage that no request holds.
    pub fn blocks(&self) -> &[BlockView] {
        &self.blocks
    }
}

/// What the mechanism gives up, in the order the policy returns them, until there is room
/// (`specs/design.md` §5.3).
///
/// A request gives up its private blocks and continues later from its shared ones: it ends as
/// `Migratable`, and the frontend resubmits it with the tokens it generated. A block is reclaimed
/// when no request holds it; one that a request holds, or that names nothing, is skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Victim {
    Request(RequestId),
    Block(BlockId),
}

impl Victim {
    /// The block a victim names, if it is one.
    pub fn block(self) -> Option<BlockId> {
        match self {
            Victim::Block(block) => Some(block),
            Victim::Request(_) => None,
        }
    }
}
