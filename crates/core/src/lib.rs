//! The core of UniServe: the state the base holds and the checks that guard it.
//!
//! A line of code belongs here when it is a transition of a machine that holds state
//! (connections, request records, memory) or joins the layers (the scheduler, the registry, the
//! update), or when it is the check that turns what a package returned or called into an input of
//! such a machine. Everything else is a package (logic, in an instance of the deployment's
//! module) or a backend (native code that calls the operating system, a driver or a vendor
//! library).
//!
//! The crate depends on nothing, has no `unsafe`, starts no thread, reads no clock and opens
//! nothing. Time, a backend's completion and a package's checked value all arrive as inputs
//! ([`Machine::take`]); everything a machine wants done leaves as an output ([`Machine::next`]).
//! One process's trace is therefore the sequence of its machines' inputs, and a replay of it is
//! deterministic ([`machine::replay`]).

#![forbid(unsafe_code)]

pub mod fault;
pub mod handles;
pub mod machine;
pub mod registry;

pub use fault::Fault;
pub use handles::{Access, Handle, Handles};
pub use machine::Machine;
pub use registry::{Binding, Registry};
