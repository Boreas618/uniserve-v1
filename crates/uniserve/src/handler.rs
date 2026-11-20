//! The handler interface: how a request enters and how its output leaves.
//!
//! The base keeps the connections and HTTP: it reads an HTTP request, hands it to the handler
//! registered at the most specific path covering the request's path (a deployment's handler
//! covers a built-in one at the same path), and writes what the handler responds. Every endpoint
//! of the API is a handler; the built-in package `openai` registers today's endpoints.

use serde::{Deserialize, Serialize};

use crate::interface;
use crate::request::Request;

/// HTTP as a handler sees it. The connection, its parsing and its writes stay in the base.
pub mod http {
    use serde::{Deserialize, Serialize};

    /// One HTTP request: its method, path, headers and whole body.
    #[derive(Debug, Serialize, Deserialize)]
    pub struct Request {
        pub(crate) method: String,
        pub(crate) path: String,
        pub(crate) headers: Vec<(String, String)>,
        pub(crate) body: Vec<u8>,
    }

    impl Request {
        /// The request `method path` with `headers` and `body`. Header names are lowercase, as
        /// HTTP/2 writes them.
        pub fn new(
            method: impl Into<String>,
            path: impl Into<String>,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
        ) -> Self {
            Self {
                method: method.into(),
                path: path.into(),
                headers,
                body,
            }
        }

        /// The request's method (`GET`, `POST`, `DELETE`).
        pub fn method(&self) -> &str {
            &self.method
        }

        /// The request's path, below the path its handler is registered at.
        pub fn path(&self) -> &str {
            &self.path
        }

        /// The request's headers, in order.
        pub fn headers(&self) -> &[(String, String)] {
            &self.headers
        }

        /// The value of the header `name` (lowercase), when the request states it.
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(header, _)| header == name)
                .map(|(_, value)| value.as_str())
        }

        /// The request's body.
        pub fn body(&self) -> &[u8] {
            &self.body
        }
    }

    /// What a handler responds: a status, headers and body bytes.
    #[derive(Debug, Default, Serialize, Deserialize)]
    pub struct Response {
        pub(crate) status: u16,
        pub(crate) headers: Vec<(String, String)>,
        pub(crate) body: Vec<u8>,
    }

    impl Response {
        /// A response of status `status`, with no header and an empty body.
        pub fn new(status: u16) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: Vec::new(),
            }
        }

        /// The response with the header `name: value` added.
        #[must_use]
        pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
            self.headers.push((name.into(), value.into()));
            self
        }

        /// The response with `body` as its body.
        #[must_use]
        pub fn body(mut self, body: Vec<u8>) -> Self {
            self.body = body;
            self
        }

        /// The response's status.
        pub fn status(&self) -> u16 {
            self.status
        }

        /// The response's headers, in order.
        pub fn headers(&self) -> &[(String, String)] {
            &self.headers
        }

        /// The response's body bytes.
        pub fn bytes(&self) -> &[u8] {
            &self.body
        }

        /// The response's body, taken.
        pub fn into_body(self) -> Vec<u8> {
            self.body
        }
    }
}

/// An endpoint of the API, registered at its path (`uniserve::register::handler`).
///
/// `accept` turns an HTTP request into a new request, which the base records and computes, or
/// into the whole response when the HTTP request computes nothing (a listing, a refusal). While
/// the request computes, the base calls `respond` with what the request produced since the
/// previous call, and writes what it returns:
///
/// - a streamed request ([`Request::streamed`]) is responded to once at once, with no outputs,
///   and then once for each step's outputs; the first call's status and headers are the
///   response's head, and every call's body is appended to the body;
/// - any other request is responded to once, when it ends, with every output it produced: that
///   call's response is the whole response.
///
/// A handler keeps nothing between calls: what it needs of its request at a later call it stores
/// with the request when it accepts it ([`Request::with_extra`]) and reads back
/// ([`Request::extra`]).
#[interface]
pub trait Handler {
    /// The request an HTTP request makes, or the response itself when it computes nothing.
    fn accept(&self, http: &http::Request) -> Result<Request, http::Response>;

    /// The response `outputs` add for `request`: its head and body at the first call, the body
    /// bytes to append at a later one.
    fn respond(&self, request: &Request, outputs: &[Output]) -> http::Response;
}

/// What a request produced, in the order it produced it: the outputs of each step, as the base
/// processed them from the step's tokens (detokenized, and parsed by the model's [`Processor`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Output {
    /// The request began computing: its prompt's tokens, and when the request asked for them the
    /// log probabilities of each prompt position after the first, which nothing precedes.
    Prompt {
        token_ids: Vec<u32>,
        logprobs: Option<Vec<Vec<Logprob>>>,
    },
    /// Visible text the message gained.
    Text(String),
    /// Reasoning text the message gained.
    Reasoning(String),
    /// A tool call opened, with its index among the request's calls, its identifier and the
    /// function it calls.
    ToolCall {
        index: u32,
        id: String,
        name: String,
    },
    /// The arguments of the tool call `index` gained `text`.
    Arguments { index: u32, text: String },
    /// The tokens of one step, after the outputs their text made: their identifiers, their
    /// log probabilities when the request asked for them (each position's candidates, the
    /// sampled token first), and whether they belong to the message's reasoning, in a reasoning
    /// block or opening or closing one.
    Tokens {
        ids: Vec<u32>,
        logprobs: Option<Vec<Vec<Logprob>>>,
        reasoning: bool,
    },
    /// The request finished.
    Finished {
        /// Why, in vLLM's words: `stop`, `length`, `abort`, `repetition`, `cache_capacity`.
        reason: String,
        /// The stop token or string that matched, when one did.
        stop: Option<Stop>,
        /// The tool calls the message made.
        tool_calls: u32,
        /// What the request consumed and produced.
        usage: Usage,
    },
    /// The request failed or was refused; nothing follows.
    Failed(Failure),
    /// The record of a request the base keeps (a background request): when it is created,
    /// retrieved, listed or cancelled.
    Job(Box<Job>),
    /// The request's media, `length` bytes of `content_type`, which the base writes as the
    /// response's body after the bytes the handler responds with.
    Media { content_type: String, length: u64 },
}

/// The record the base keeps of a background request, a video generation: what OpenAI's video
/// object states of it. Timestamps are Unix seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    /// The served model's name.
    pub model: String,
    pub created_at: u64,
    pub completed_at: Option<u64>,
    /// Set with `completed_at`, to the base's retention after it.
    pub expires_at: Option<u64>,
    /// The duration of the frames generated, `num_frames` at `fps`, as a decimal string.
    pub seconds: String,
    pub num_frames: u32,
    pub fps: u32,
    /// The generated raster, `WxH` in pixels.
    pub size: String,
    pub status: JobStatus,
    /// The phase of the model's pipeline the engine last reported, while the job runs.
    pub phase: Option<String>,
    /// Completed inference steps; `total_steps` once it completed.
    pub completed_steps: u32,
    pub total_steps: u32,
    /// Seconds from its scheduling until it completed.
    pub inference_time_s: Option<f64>,
    /// Seconds each phase of its generation lasted, by phase.
    pub stage_durations: Option<std::collections::BTreeMap<String, f64>>,
    /// Why it failed, for a failed job.
    pub error: Option<Failure>,
}

/// Where a job is: `queued` when it is created, `in_progress` from the engine's first report
/// on, and `completed` or `failed` once it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
}

/// One candidate token at a position and its log probability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Logprob {
    pub token_id: u32,
    /// The token decoded alone.
    pub token: String,
    pub logprob: f32,
}

/// The stop condition that ended a request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Stop {
    /// A stop token, by its identifier.
    Token(u32),
    /// A stop string.
    Text(String),
}

/// What a finished request consumed and produced, in tokens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    /// The tokens generated: visible text and reasoning alike.
    pub completion_tokens: u32,
    /// Of the prompt's, those its admission found cached and did not compute.
    pub cached_tokens: u32,
}

/// Why the base failed or refused a request: an HTTP status, a stable code (`invalid_request_error`,
/// `model_not_found`, `server_overloaded`, `server_error`), the text a client reads, and the
/// request's parameter at fault when one is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub param: Option<String>,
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

/// The names a request may name the served model by: the served model name first, then the
/// name of each LoRA adapter the workers hold.
pub fn models() -> Vec<String> {
    crate::base::models()
}

/// What the base serves a video model with, as JSON: the model's video rules (`video`) and the
/// retention of background requests (`video_jobs`: `max_retained_bytes`, `retention_seconds`);
/// empty for a deployment whose model generates no video.
pub fn capabilities() -> Vec<u8> {
    crate::base::capabilities()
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
