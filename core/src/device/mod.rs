//! `DeviceModel`: the device interface between the core and its backends, as a machine.
//!
//! A backend's device work is a sequence of *uses* of named ranges on streams. A stream runs its
//! items (uses, *points* recorded on it, waits on another stream's point) in the order they were
//! issued; the device passes them one by one ([`DeviceInput::Pass`]) and never passes a wait
//! whose point it has not passed. The host knows that a use ended only by *observing* a point
//! that covers it ([`DeviceInput::Observe`]): one recorded after it on its stream, or after a
//! wait of that stream that covers it.
//!
//! The machine takes the interface's operations as inputs and refuses each one whose rule does
//! not hold, leaving its state as it was and stating the rule ([`Rule`]) as its output:
//!
//! - completion: a rank reports batches ended ([`DeviceInput::Report`]) only when every use of
//!   them on that rank was observed;
//! - order: a use of a range that a use on another stream touches, one of the two writing, is
//!   issued only once that use ended, is covered by a wait of the issuing stream, or belongs to a
//!   batch its rank reported ended (the buffer pool's stamps);
//! - lease: a use of a directly addressed range holds a live lease of the range's mapping, a
//!   lease returns only once every use that held it ended, and an owner unmaps a range only
//!   while no lease of it is live;
//! - address: a range is mapped again only once it was unmapped;
//! - truth: nothing but an observed point makes a use ended;
//! - contents: a use reads a range only once a write that fills it was issued since it was mapped
//!   or placed;
//! - tables: a device-table entry names only a held arena unit; a step reads the entries written on
//!   its stream when it runs; a unit is given back only once no entry names it and every
//!   table-reading step issued while one did ended; a unit is grown again only while no entry names
//!   it.
//!
//! Index-addressed ranges (pages reached through device tables) take no lease: the stamps of the
//! buffer pool protect them, which the order and tables rules state.
//!
//! The machine is `Device.tla` (`tools/verification/device/`), one `spec fn` per action, and
//! Verus proves in place that every input keeps the inductive invariant ([`Machine::inv`]),
//! which implies what the device then does: no use the device has not passed names an unmapped
//! or remapped range, every use of a reported batch was passed, of two conflicting uses on two
//! streams the later passes only after the earlier, every passed read reads a passed filling
//! write, and no passed table-reading step sees an entry naming an unheld or regrown unit
//! ([`lemma_inv_implies_device`]).
//!
//! Backends can drive this machine both offline (replaying recorded device traces) and online
//! via `backends/platform/src/{ledger,trace}.rs` (`Mode::Report` / `Mode::Enforce`), refusing the
//! first operation whose rule does not hold.

#[cfg(verus_keep_ghost)]
mod invariants;
mod ops;
#[cfg(verus_keep_ghost)]
mod proofs;
#[cfg(all(test, not(verus_keep_ghost)))]
mod tests;
mod types;

#[cfg(verus_keep_ghost)]
pub use invariants::{conflict, ended, horizon_at, point_passed, spec_max, tbl_at, use_passed};
#[cfg(verus_keep_ghost)]
pub use proofs::lemma_inv_implies_device;
pub use types::{
    DeviceInput, DeviceModel, DeviceOutput, Item, LeaseRecord, Mapping, PointRecord, PointView,
    RangeRecord, Rule, TableSlot, TableWrite, UnitRecord, UseRecord,
};
