//! Reads profiling evidence (`docs/admin.md`, Observation): a deployment's `span`
//! events through its admin socket, as one Perfetto trace; an Nsight Systems
//! export and a cProfile capture, as advisory execution hints. The
//! `hlse-profile` executable is its command line.

pub mod admin;
pub mod calls;
pub mod nsys;
pub(crate) mod perfetto;
pub mod timeline;
