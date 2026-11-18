//! The handler interface: how a request enters and how its output leaves.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::interface;
use crate::model::Outputs;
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

/// An endpoint of the API, registered at its path.
#[interface]
pub trait Handler {
    /// Turns an HTTP request into an inference request, which the base records.
    fn accept(&self, http: &http::Request) -> Result<Request>;

    /// Turns a step's outputs for `request` into bytes of the response.
    fn respond(&self, request: &Request, outputs: &Outputs) -> Vec<u8>;
}

/// A chat conversation.
#[derive(Debug, Serialize, Deserialize)]
pub struct Messages {
    pub(crate) json: Vec<u8>,
}

/// What a model generated for one request.
#[derive(Debug, Serialize, Deserialize)]
pub struct Completion {
    pub(crate) text: String,
}

/// The model-specific side of a chat endpoint, registered at the model's architecture: an
/// interface the endpoint's package declares and model packages implement.
#[interface]
pub trait Processor {
    /// Renders a conversation as the model's prompt.
    fn render(&self, messages: &Messages) -> String;

    /// Parses a completion into the message the API returns, as JSON.
    fn parse(&self, completion: &Completion) -> Vec<u8>;
}

impl Messages {
    /// The conversation `json` a client sent.
    pub fn new(json: Vec<u8>) -> Self {
        Self { json }
    }

    /// The conversation as the client sent it.
    pub fn json(&self) -> &[u8] {
        &self.json
    }
}

impl Completion {
    /// The completion `text`.
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }

    /// The generated text.
    pub fn text(&self) -> &str {
        &self.text
    }
}
