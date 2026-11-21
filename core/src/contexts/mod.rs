//! Context layer state machine.
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`) and
//! aligned 1:1 with `tools/verification/context-layer/model/Contexts.tla` and
//! `tools/verification/context-layer/properties/ContextSafety.tla`. Every context a model
//! declares (`Append` with optional `window` and `by_content`, or `Overwrite` with copy-on-write
//! live storage and block-boundary snapshots) is managed uniformly by declaration with zero
//! model-specific or modality-specific branches.
//!
//! Safety properties proved unbounded in Verus across every transition (`Machine::take`) and
//! checked at runtime by [`Contexts::check`]:
//! - C1 (`coherent`): every position through `DevN(r)` of a running request's contexts holds the
//!   content computed from `DevRec(r)` (or own token for `by_content`) under the current version.
//! - C2 (`retained`): every committed position within a context's `window` remains mapped.
//! - C3 (`keyed`): every shared block carries a valid key matching its stored content.
//! - C4 (`snapshotted`): every snapshot key names a prefix some request actually committed.
//! - C5 (`isolated`): every private block belongs to at most one request and one context slot.
//! - C6 (`bounded`): free-block counts and per-group block counts stay within group capacities.
//! - C7 (`spec_handoff_keeps`): moving a running request between groups preserves its state and `n`.
//! - C8 (`spec_fault_keeps`): a lost step costs a running request only its own positions unless a
//!   forwarded step overwrote an `Overwrite` context in place.
//! - C9 (`reserved`): every position in `(n[r], Upper(r)]` maps to a private block owned by `r`.
//! - C10 (`published`): every shared prefix or snapshot block names a committed prefix in `ever`.
//! - C11 (`spec_recorded`): a request's token record grows monotonically by appending committed tokens.
//! - C12 (`released`): every non-running request holds no steps in flight and no private blocks.

#![allow(
    clippy::implicit_saturating_sub,
    clippy::question_mark,
    clippy::vec_init_then_push
)]
#![cfg_attr(not(verus_keep_ghost), allow(unused_variables))]

mod machine;
mod ops_basic;
mod ops_commit;
mod ops_fault_move;
mod ops_step;
mod proofs;
mod spec;
#[cfg(test)]
mod tests;
mod types;

#[cfg(verus_keep_ghost)]
pub use proofs::*;
#[cfg(verus_keep_ghost)]
pub use spec::*;
pub use types::*;
