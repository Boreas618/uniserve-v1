//! Shared scheduler types: executor contract, outputs, bound/reclaim outcomes, errors, step
//! budgets, clock abstraction, and doorbell forwarding.

mod budget;
mod doorbell;
mod error;
mod protocol;

#[cfg(test)]
pub(crate) mod tests;

pub(crate) use budget::Budget;
pub(super) use budget::unix_secs;
pub use budget::{Ceilings, Clock, ceilings};
pub(super) use doorbell::Relay;
pub(super) use error::storage_error;
pub use error::{BatchFailure, Error, FailureSource, Fault};
pub use protocol::{
    BoundMode, Bounded, ChunkHolders, DemotedUnheld, Executor, ExpandFlightId, GraphLimits, Handed,
    KeepFailure, Mapping, ModelCheckpoint, Output, Refusal, Reservations, SegmentHolders,
    StoreLoss, TailState,
};
pub(super) use protocol::{GrowItem, migratable, owner_of, stamps_of};
