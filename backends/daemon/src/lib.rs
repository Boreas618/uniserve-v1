//! The daemon: the state-holding OS/supervision process of one node of a deployment
//! (`hlse serve`).
//!
//! Every node runs one daemon; the leader is node rank 0. Every daemon supervises the engine
//! processes of its node, serves the node's storage server and claims (`supervision`), holds
//! OS client sockets & shared-memory byte buffers (`connections` over `hlse_core::Connections`),
//! and maintains the observation time-series store (`observation`). All protocol logic (HTTP,
//! OpenAI, SQL, Dynamo, KV events, OTLP, Prometheus, Processors) executes outside the daemon in
//! wasm packages (`packages/*`).

#![forbid(unsafe_code)]

mod clock;
pub mod config;
pub mod connections;
pub mod engine;
pub mod epoch;
mod leader;
pub mod media;
pub(crate) mod node;
pub mod observation;
pub mod package;
pub mod supervision;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod updates;

pub use crate::leader::{AdapterSelection, Leader, experts, replay_buffer, standby, wal};
pub use crate::node::{serve, succession};
pub use crate::supervision::gpus::Devices;
pub use crate::supervision::lease::DEFAULT_NODE_LEASE;
pub use crate::supervision::{Daemon, DaemonOptions, JOIN_TIMEOUT, JOIN_WAIT};
