//! The built-in endpoints of the OpenAI API, each a [`Handler`](hlse::handler::Handler) at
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
//! - `POST /v1/completions`: [`Completions`];
//! - `GET /v1/models`: [`Models`];
//! - `/v1/videos` and every path below it (`/v1/videos/sync`, `/v1/videos/{id}`,
//!   `/v1/videos/{id}/content`): [`Videos`];
//! - `GET /v1/capabilities`: [`Capabilities`].

mod chat;
mod completions;
mod error;
mod generate;
mod models;
mod response;
mod stop;
mod videos;

pub use chat::ChatCompletions;
pub use completions::Completions;
pub use error::failure;
pub use models::Models;
pub use response::reply_only;
pub use videos::{Capabilities, Videos};

/// Shared [`hlse::handler::Declaration`] for OpenAI `/v1/*` HTTP endpoints requiring Bearer API
/// key authentication when `server_config.api_key` is configured.
pub(crate) fn api_declaration() -> hlse::handler::Declaration {
    hlse::handler::Declaration {
        auth: hlse::handler::AuthScope::ApiKey,
        auth_prefixes: vec!["/v1".to_owned()],
        ..hlse::handler::Declaration::default()
    }
}

/// Registers every endpoint at its path.
pub fn register() {
    hlse::register::protocol::handler("/v1/chat/completions", ChatCompletions);
    hlse::register::protocol::handler("/v1/completions", Completions);
    hlse::register::protocol::handler("/v1/models", Models);
    hlse::register::protocol::handler("/v1/videos", Videos);
    hlse::register::protocol::handler("/v1/capabilities", Capabilities);
}
