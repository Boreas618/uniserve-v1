//! The daemon: the state-holding process of one node of a deployment
//! (`uniserve serve`, `specs/design.md` §11).
//!
//! Every node runs one daemon; the leader is the node the deployment is
//! started on (node rank 0). Every daemon supervises the engine process of its
//! node, serves the node's storage on a thread of its own and holds the
//! deployment's claim there (`supervision`).
//! The leader also serves the deployment's model through its API server.
//! Its modules are layered, each using only those below it, but for the
//! route handlers of `api::openai`, which reach the served model through
//! the leader and the daemon's connections (`http::served`):
//!
//! - `http`: the HTTP server, its router, middleware and listener, and the
//!   connection that writes every response body (`api::body`);
//! - [`Leader`]: the served model, which carries every request through its
//!   input processing (`api::input`), the engine process and its output
//!   processing (`api::output`);
//! - `api`: the API server: the OpenAI-compatible routes, input and output
//!   processing, tokenizers and the wire protocol;
//! - `migration`: moving token requests between engines with the tokens
//!   they generated, behind one stream of events per request
//!   (`api::events::Events`);
//! - `engine`: starting the engine process and the client of the request
//!   interface it serves;
//! - `config`: the serving option tree (`config::Config`);
//! - `observation`: the deployment's observation store, the `stats` and
//!   `events` tables queried with SQL, and its writers (`observation::record`);
//! - `controllers`: the controllers the deployment's module registers, which the leader calls
//!   every period and whose returned options it submits as updates;
//! - `schedule`: the deployment's schedule on the leader's request path, which routes each new
//!   request to the replicas that compute its prompt and generate its tokens;
//! - `probes`: the probes of the functions the daemon calls, the built-in request probes and
//!   the deployment module's, whose metrics become the deployment's time series;
//! - `exec`: the daemon executes its next image in place, keeping its process id and
//!   every connection, record and block;
//! - `sidecar`: the deployment's registration in Dynamo, whose frontends and planner reach
//!   its replicas as workers.

pub mod api;
pub mod config;
pub(crate) mod controllers;
pub mod engine;
pub mod epoch;
pub mod exec;
pub mod experts;
pub mod http;
mod interference;
mod leader;
pub mod migration;
pub mod observation;
pub mod observe;
pub mod package;
pub(crate) mod probes;
pub(crate) mod schedule;
pub(crate) mod sidecar;
pub mod standby;
pub(crate) mod status;
pub mod supervision;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod updates;

pub use crate::http::serve;
pub use crate::leader::{Leader, Task};
pub use crate::supervision::{Daemon, DaemonOptions, JOIN_TIMEOUT};
