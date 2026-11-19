//! The built-in endpoints of the OpenAI API, each a [`Handler`](uniserve::handler::Handler) at
//! its path.
//!
//! The base keeps the connections, HTTP and the request records; these handlers are the API's
//! side: which paths exist, how a request's body becomes a request the base computes, and how
//! its outputs become OpenAI's response documents and server-sent events. A deployment covers
//! any of them by registering its own handler at the same path, or at a longer one; a
//! deployment's handler may wrap one of these, as `tests/deployments/qwen3-echo` wraps
//! [`ChatCompletions`].
//!
//! - `POST /v1/chat/completions`: [`ChatCompletions`];
//! - `GET /v1/models`: [`Models`].

mod chat;
mod error;
mod models;

pub use chat::ChatCompletions;
pub use error::failure;
pub use models::Models;

/// Registers every endpoint at its path.
pub fn register() {
    uniserve::register::handler("/v1/chat/completions", ChatCompletions);
    uniserve::register::handler("/v1/models", Models);
}
