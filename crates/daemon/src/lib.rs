//! The daemon: the state-holding process of one node of a deployment
//! (`uniserve serve`, `specs/design.md` §11).
//!
//! Every node runs one daemon; the leader is the node the deployment is
//! started on (node rank 0). Every daemon supervises the engine process of its
//! node, serves the node's storage on a thread of its own and holds the
//! deployment's claim there (`supervision`).
//! The leader also serves the deployment's model through its API server.
//!
//! Its modules are strictly layered with no top-level cycles:
//!
//! - `config`: the serving option tree (`config::Config`);
//! - `package`, `epoch`: deployment policy packages, revisions, traces, and epoch records;
//! - `engine`: starting the engine process and the client of the request interface it serves;
//! - `api`: the model assets, input/output processing, tokenizers, and OpenAI wire protocol;
//! - `observation`: the deployment's observation store, probes, and Prometheus exposition;
//! - `controllers`: deployment module controllers tuning options over the observation store;
//! - `supervision`: node supervision, process links, and storage claims;
//! - `updates`: epoch/generation update phase machine, trial observer, and transfer throttling;
//! - `leader`: the served model (`Leader`), replicas, migration, routing schedule, and standbys;
//! - `sidecar`: the deployment's registration in Dynamo;
//! - `http`: the HTTP router, handlers, middleware, connection framing, and command socket;
//! - `node`: the node runtime (`serve`, `exec`), status sampling, and policy convergence.

pub mod api;
pub mod config;
pub(crate) mod controllers;
pub mod engine;
pub mod epoch;
pub mod http;
mod leader;
pub(crate) mod node;
pub mod observation;
pub mod package;
pub(crate) mod sidecar;
pub mod supervision;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod updates;

pub use crate::leader::{Leader, Task, experts, migration, standby};
pub use crate::node::{exec, serve};
pub use crate::supervision::{Daemon, DaemonOptions, JOIN_TIMEOUT};
