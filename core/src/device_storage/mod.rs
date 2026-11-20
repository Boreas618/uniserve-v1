//! Pure Storage Server device-storage state machine (`specs/core.md` §6.2, §7).
//!
//! Models deployments, claims, epochs, read-only and exclusive retained tensors, storages,
//! per-(deployment, GPU) quotas with worker and Transfer Server reservations, shoot-downs for
//! claim takeover and exclusive writer fencing, and restart handover — matching
//! `tools/verification/device-storage/model/DeviceStorage.tla` and `StorageSafety.tla`.
//!
//! Verified in place by Verus (`verus!`) with zero `assume`, `admit`, `external_body`, or `unsafe`:
//! - Internal state uses `Vec`-backed unique-key structures and [`FifoQueue`] (no `BTreeMap`,
//!   `BTreeSet`, or `VecDeque` inside [`DeviceStorage`]).
//! - 1-to-1 TLA+ action specifications (`spec_head_connect` .. `spec_ts_reset`, plus Transfer
//!   Server task and handover actions in `spec_next`).
//! - Proofs of initiation (`spec_init ==> spec_inv`), induction (`spec_inv && spec_next ==> spec_inv'`),
//!   all safety properties S1–S6 (`QuotaBound`, `Scoped` & `OneWriter`, `HandsOver` & `ReservedLive`,
//!   `TaskEnd`, `Retired`, `PriorityOrder`), and refinement of every [`DeviceStorage::take`] call
//!   to `spec_next` (or stuttering on `Refused` / disabled environment notification).


mod ops;
mod spec;
#[cfg(test)]
mod tests;
mod types;

#[cfg(verus_keep_ghost)]
pub use ops::*;
pub use spec::*;
pub use types::*;
