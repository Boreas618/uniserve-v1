//! Context layer state machine.
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`) and
//! aligned 1:1 with `tools/verification/context-layer/model/Contexts.tla` and
//! `tools/verification/context-layer/properties/ContextSafety.tla`. Every context a model
//! declares (`Append` with optional `window`, `by_content`, `ahead` and `after`, or `Overwrite`
//! with copy-on-write private values and block-boundary snapshots) is managed uniformly by
//! declaration with zero model-specific or modality-specific branches.
//!
//! The layer speaks positions only: per request its committed positions, its in-flight
//! reservations (`bound + ahead`), its publish rules and its keys. The buffer pool owns pages,
//! frames, capacity and the identities of the blocks it names (`Input::Learned`); a reservation
//! is performed as a buffer-pool grow and answered by `Placed` or `Short`.
//!
//! Safety properties proved unbounded in Verus across every transition (`Contexts::take`):
//! - C1 (`coherent`): every private position through `DevN(r)` of a running request holds the
//!   content computed from `DevRec(r)` (through the token after it, with `after`), and every
//!   shared block it maps is the block under the digest of its own key (H1).
//! - C2 (`retained`): every committed position within a context's `window` remains mapped.
//! - C3 (`keyed`): every shared block holds the content its key names; keys of a context with
//!   `after` cover `k·B + after` tokens.
//! - C4 (`snapshotted`): every snapshot key names a prefix some request committed.
//! - C5 (`isolated`): a position not private to its request holds nothing the request wrote,
//!   and a shared block a request holds is one its group knows.
//! - C6 (`placement`): a step runs only over positions the buffer pool placed.
//! - C7 (`spec_handoff_keeps`): moving a running request between groups preserves its state and `n`.
//! - C8 (`spec_fault_keeps`): a lost step costs a running request only its own positions unless a
//!   forwarded step overwrote an `Overwrite` context in place.
//! - C9 (`reserved`): every position in `(n[r], Upper(r) + ahead]` is private to `r`.
//! - C10 (`published`): every shared prefix or snapshot block names a committed prefix in `ever`;
//!   no `ahead` position is published.
//! - C11 (`spec_recorded`): a request's token record grows monotonically by appending committed
//!   tokens.
//! - C12 (`released`): a request holds private positions only through its reservation, and none
//!   once it is not running.
//! - C13 (`filled`): private positions past `DevN(r)` remain blank until the device writes them.
//! - C14 (`windowed`): every appended shared block a running request maps lies within the
//!   context's sliding window.
//! - C15 (`salt_isolated`): every shared block a running request holds, an appended block or a
//!   snapshot of an overwritten context, is named by the digest of the request's own key for it,
//!   chained from its isolation key: requests of different salts share no block.
//! - C16 (`tier_inv`): a block the host tier holds holds what its key names, and a prefix or
//!   snapshot key there names a committed prefix; a tier block counts in a group only once the
//!   pool loaded it there (`Input::Load`), and admission looks prefixes up in the group alone.
//!   The tier gains a block by this layer's `Store` or `Demote`, or by the pool stating that its
//!   tier holds one another scheduler stored (`Input::TierLearned`), which counts as the
//!   layer's own once loaded.

mod keys;
mod machine;
mod ops_admit;
mod ops_basic;
mod ops_commit;
mod ops_fault;
mod ops_forward;
mod ops_move;
mod ops_reserve;
mod ops_tier;
mod safety;
mod spec;
#[cfg(test)]
mod tests;
mod types;

pub use keys::Chained;
pub use ops_tier::{passes, prefix_hit_depth};
#[cfg(verus_keep_ghost)]
pub use spec::*;
pub use types::*;
