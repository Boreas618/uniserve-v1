//! The core of HLSE: the state the base holds and the checks that guard it.
//!
//! A line of code belongs here when it is a transition of a machine that holds state
//! (connections, request records, memory) or joins the layers (the scheduler, the registry, the
//! update), or when it is the check that turns what a package returned or called into an input of
//! such a machine. Everything else is a package (logic, in an instance of the deployment's
//! module) or a backend (native code that calls the operating system, a driver or a vendor
//! library).
//!
//! The crate depends only on Verus's verification crates (`vstd`, `verus_builtin`,
//! `verus_builtin_macros`), whose macros erase ghost specifications during standard `cargo` builds
//! with zero runtime overhead. It has no `unsafe`, starts no thread, reads no clock and opens
//! nothing. Time, a backend's completion and a package's checked value all arrive as inputs
//! ([`Machine::take`]); everything a machine wants done leaves as an output ([`Machine::next`]).
//! One process's trace is therefore the sequence of its machines' inputs, and a replay of it is
//! deterministic ([`machine::replay`]).

#![forbid(unsafe_code)]

pub mod buffer_pool;
pub mod collections;
pub mod connections;
pub mod contexts;
pub mod decision;
pub mod device;
pub mod device_storage;
pub mod dual_pool;
pub mod epoch;
pub mod executor;
pub mod expert_union;
pub mod fault;
pub mod handles;
pub mod handoff;
#[cfg(any(test, feature = "verification"))]
pub mod harness;
pub mod key;
pub mod ledger;
pub mod machine;
pub mod pool_gate;
pub mod reclaim;
pub mod region_book;
pub mod regions;
pub mod registry;
#[cfg(any(test, feature = "verification"))]
pub mod replay;
pub mod requests;
pub mod revisions;
pub mod sanitizer;
pub mod scheduler;
pub mod serving;
pub mod sha256;
pub mod shortage_relief;
pub mod standby;
pub mod storage;
pub mod store_pacing;
pub mod succession;
pub mod transfer_context;
pub mod transfer_plan;
pub mod updater;

pub mod graph_lease;

pub use buffer_pool::BufferPool;
pub use connections::Connections;
pub use contexts::Contexts;
pub use decision::{Brand, Candidates, Pick};
pub use device::DeviceModel;
pub use device_storage::DeviceStorage;
pub use dual_pool::DualPool;
pub use epoch::EpochControl;
pub use expert_union::ExpertUnion;
pub use fault::Fault;
pub use handles::{Access, Extent, Handle, HandleInfo, Handles};
pub use key::Key;
pub use ledger::Lifetime;
pub use machine::{Backend, Machine};
pub use pool_gate::PoolGate;
pub use reclaim::ReclaimControl;
pub use region_book::RegionBook;
pub use regions::AddressSpace;
pub use registry::{Binding, Registry};
pub use requests::Requests;
pub use revisions::Revisions;
pub use scheduler::Scheduler;
pub use serving::Serving;
pub use shortage_relief::ShortageRelief;
pub use standby::Standbys;
pub use storage::Sharing;
pub use store_pacing::StorePacing;
pub use succession::Succession;
pub use transfer_context::TransferContext;
pub use updater::Updater;
