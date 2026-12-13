//! The Storage Server's device storage: the only ledger of the GPU storage it holds.
//!
//! Models deployments, claims and epochs; read-only and exclusive tensors, packed at offsets in
//! the storages the server's allocator created for them; per-(deployment, GPU) quotas counting
//! every storage at the size its allocator observed, the processes' and the Transfer Server's
//! reservations and what a lost process leaves for its relaunch; the fences of the writers a
//! claim or a write supersedes; weight moves between GPUs and host storage; the buffer pool
//! sessions an engine opens under its deployment's claim; and the image that carries all of it
//! across an exec of the server's process. It matches
//! `tools/verification/device-storage/model/DeviceStorage.tla` and `StorageSafety.tla`.
//!
//! The representation keeps every input O(1) amortized in the number of tensors ([`ledger`]).
//! Verified in place by Verus (`verus!`) with zero `assume`, `admit`, `external_body`, or
//! `unsafe`: every [`DeviceStorage::take`] is a step of `spec_next` named by its input (or a
//! refusal that changes nothing), its outputs are the ones that step allows, and the inductive
//! invariant `spec_inv` with the safety properties S1–S6 holds after it.
//!
//! # Effects only from accepted inputs
//!
//! Every effect a backend makes for the ledger is an output only the machine constructs: a fence
//! ([`Kill`]), an allocation ([`Allocate`]), a weight move's copy ([`Move`]), a session's opening
//! or closing ([`Open`], [`Close`]), a storage's release ([`Release`]) and a mapping
//! ([`Grant`], [`Granting`]). Their fields are private and none is `Clone`, and each response is
//! made by consuming the output it answers ([`Kill::exited`], [`Allocate::done`],
//! [`Move::done`], [`Open::refused`], [`Close::closed`]). A backend therefore cannot report the
//! size of an allocation it was not asked for, or report one twice:
//!
//! ```compile_fail,E0451
//! use hlse_core::device_storage::{Allocated, Input};
//! let forged = Input::Allocated(Allocated { storage: 1, bytes: Some(1) });
//! ```
//!
//! Nor can it end a fence it did not start:
//!
//! ```compile_fail,E0451
//! use hlse_core::device_storage::{Fenced, Input};
//! let forged = Input::Fenced(Fenced { proc_id: 1, exited: true });
//! ```
//!
//! Nor answer one allocation twice:
//!
//! ```compile_fail,E0382
//! use hlse_core::device_storage::Allocate;
//! fn answer(allocate: Allocate) {
//!     let _ = allocate.done(4096);
//!     let _ = allocate.done(4096);
//! }
//! ```
//!
//! # Driving the machine
//!
//! A backend carries each output out and feeds back what happened ([`crate::machine::run`]).
//! Here an allocator that makes every storage a page larger than asked: the quota counts the
//! size it made.
//!
//! ```
//! use std::collections::VecDeque;
//!
//! use hlse_core::device_storage::{DeviceStorage, Input, Output, ProcIdentity};
//! use hlse_core::machine::{self, Backend};
//!
//! struct Allocator {
//!     inputs: VecDeque<Input>,
//!     granted: Vec<u64>,
//! }
//!
//! impl Backend<DeviceStorage> for Allocator {
//!     fn perform(&mut self, output: Output) {
//!         match output {
//!             Output::Allocate(allocate) => {
//!                 let made = allocate.bytes() + 4096;
//!                 self.inputs.push_front(allocate.done(made));
//!             }
//!             Output::Granting(granting) => self.granted.push(granting.bytes()),
//!             _ => {}
//!         }
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.inputs.pop_front()
//!     }
//! }
//!
//! let identity = ProcIdentity { deployment: 1, scope: 1, generation: 1 };
//! let mut backend = Allocator {
//!     inputs: VecDeque::from([
//!         Input::HeadConnect { head: 1, deployment: 1 },
//!         Input::Claim { head: 1, claimant: 0, scopes: vec![1], epoch: 1, retire: vec![], secret: 7 },
//!         Input::LaunchProc { proc_id: 10, identity, epoch: 1, token: Some(7) },
//!         Input::ConnectProc { proc_id: 10 },
//!         Input::Allocate { proc_id: 10, location: 0, bytes: 100, tag: 1 },
//!     ]),
//!     granted: Vec::new(),
//! };
//! let mut storage = DeviceStorage::new(vec![0]);
//! machine::run(&mut storage, &mut backend);
//!
//! assert_eq!(backend.granted, vec![4196]);
//! assert_eq!(storage.quota(1, 0).storages, 4196);
//! ```

mod actions;
mod claims;
mod credit;
mod derivations;
mod handover;
mod image;
mod ledger;
mod moves;
mod ops;
mod procs;
mod queries;
mod reclaim;
mod reclaim_control;
#[cfg(verus_keep_ghost)]
pub mod refinement;
mod retention;
mod sessions;
#[cfg(verus_keep_ghost)]
mod spec;
#[cfg(not(verus_keep_ghost))]
mod spec {
    /// Erased placeholders for `Ghost<...>` helper signatures outside Verus.
    pub(crate) struct SpecProc;
    pub(crate) struct SpecDeviceStorage;
}
mod tensors;
#[cfg(test)]
mod tests;
#[cfg(verus_keep_ghost)]
mod transfer_spec;
mod types;

pub use credit::{
    Credit, CreditBook, CreditImage, CreditInput, CreditOutput, DeploymentEpochs, EpochDelta,
    GivenUp, Handover, HandoverEndReason,
};
pub use handover::{
    Answer, Decision, HandoverBook, HandoverInput, HandoverOutput, Holder, ReleaseStep, RequestKey,
};
#[cfg(verus_keep_ghost)]
pub use image::image_state;
#[cfg(verus_keep_ghost)]
pub use ledger::*;
#[cfg(verus_keep_ghost)]
pub use ops::*;
pub use queries::{DeviceUsage, QuotaUsage};
pub use reclaim::{
    OverrunEntry, PendingEntry, PendingId, ReclaimDemand, ReclaimImage, ReclaimInput,
    ReclaimOutput, ReclaimQueue, ReclaimRefusal, WindowOwner,
};
pub use reclaim_control::{ReclaimCoordinator, ReclaimCoordinatorImage, ReclaimEvent, ReclaimStep};
#[cfg(verus_keep_ghost)]
pub use spec::*;
pub use types::*;
