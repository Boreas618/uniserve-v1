//! The interface between the deployment and its programs: the program SDK.
//!
//! A policy package's programs are crates compiled to wasm32 modules, each run by a host in its
//! own instance. This crate is compiled into every program and into every host, so both sides
//! are built from the same types and the same wire format.
//!
//! # Programs
//!
//! Every program implements [`program::Program`] (`new`, `step`) and exports itself with
//! [`export!`]; [`program`] states the exports, the host functions and the call convention, and
//! [`prelude`] is what a program crate starts from. The input and output of the KV program, the
//! Storage Servers' handoff paths and tiering moves, are [`kv`]; a replica's role is
//! [`routing::Role`].
//!
//! # Request processing
//!
//! The messages between the leader daemon and the built-in processor ([`processing`]): a
//! family's declaration, its binding to a checkpoint, a chat request's render, a completion's
//! parse and a video family's rules.
//!

pub mod abi;
pub mod kv;
pub mod prelude;
pub mod processing;
pub mod program;
pub mod routing;
pub mod time;
pub mod wire;

pub use time::{Duration, Nanos};
