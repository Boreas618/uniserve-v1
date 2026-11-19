//! The handler interface: how a request enters and how its output leaves.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::interface;
use crate::request::Request;

/// HTTP as a handler sees it. The connection, its parsing and its writes stay in the base.
pub mod http {
    use serde::{Deserialize, Serialize};

    /// One HTTP request.
    #[derive(Debug, Serialize, Deserialize)]
    pub struct Request {
        pub(crate) path: String,
        pub(crate) body: Vec<u8>,
    }

    impl Request {
        /// The request to `path` with `body`.
        pub fn new(path: impl Into<String>, body: Vec<u8>) -> Self {
            Self {
                path: path.into(),
                body,
            }
        }

        /// The request's path, which is also the key its handler is registered at.
        pub fn path(&self) -> &str {
            &self.path
        }

        /// The request's body.
        pub fn body(&self) -> &[u8] {
            &self.body
        }
    }
}

/// An endpoint of the API, registered at its path (`uniserve::register::handler`).
///
/// The base keeps the connection: it reads an HTTP request to a path the deployment registers
/// a handler at, has `accept` turn it into a new request ([`Request::chat`]), records and
/// computes it as any chat request, and while the request generates calls `respond` with the
/// completion so far. The bytes `respond` returns are the response body so far: each call
/// returns the previous call's bytes extended, and the base writes the difference.
#[interface]
pub trait Handler {
    /// Turns an HTTP request into a new inference request, which the base records.
    fn accept(&self, http: &http::Request) -> Result<Request>;

    /// The response body for `request` while it generates: everything `completion` holds so
    /// far, the previous call's bytes extended.
    fn respond(&self, request: &Request, completion: &Completion) -> Vec<u8>;
}

/// A chat conversation.
#[derive(Debug, Serialize, Deserialize)]
pub struct Messages {
    pub(crate) json: Vec<u8>,
}

/// What a model generated for one request so far: its text, and whether generation ended.
#[derive(Debug, Serialize, Deserialize)]
pub struct Completion {
    pub(crate) text: String,
    pub(crate) finished: bool,
}

/// The model-specific side of a chat endpoint, registered at the model's architecture: an
/// interface the endpoint's package declares and model packages implement.
///
/// The base renders every chat request of the architecture with `render` and tokenizes the
/// prompt it returns. While the response streams it calls `parse` on everything generated so far
/// and sends what the message gained since the previous call; a parse holds back what it cannot
/// decide yet (the start of a delimiter) until a later call, or the last one, whose completion
/// is finished.
#[interface]
pub trait Processor {
    /// Renders a conversation as the model's prompt.
    fn render(&self, messages: &Messages) -> String;

    /// Parses a completion into the message the API returns, as JSON: an object of
    /// `content`, `reasoning_content` and `tool_calls` (each `{"function": {"name",
    /// "arguments"}}`), as OpenAI's chat completion message states them. Each call returns the
    /// previous call's message extended: the base sends the difference.
    fn parse(&self, completion: &Completion) -> Vec<u8>;
}

impl Messages {
    /// The conversation `json`: the request's `messages` and `tools`, as the client sent them,
    /// with the template arguments the deployment and the request state
    /// (`chat_template_kwargs`).
    pub fn new(json: Vec<u8>) -> Self {
        Self { json }
    }

    /// The conversation as the client sent it.
    pub fn json(&self) -> &[u8] {
        &self.json
    }
}

impl Completion {
    /// The completion `text`; `finished` once generation ended.
    pub fn new(text: impl Into<String>, finished: bool) -> Self {
        Self {
            text: text.into(),
            finished,
        }
    }

    /// The text generated so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether generation ended: nothing follows the text.
    pub fn finished(&self) -> bool {
        self.finished
    }
}
