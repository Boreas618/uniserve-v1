//! A request, as packages see it: a read-only view of the record the base holds.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::base::{self, RequestField};
use crate::time::Instant;

/// A group: one data-parallel copy of the model's ranks.
pub type GroupId = usize;

/// What a handler asks of the base for an HTTP request: a new request to compute, or an
/// operation on the record of a background request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Action {
    /// A chat completion request in OpenAI's schema.
    Chat(Vec<u8>),
    /// A video request, of its media type.
    Video { content_type: String, body: Vec<u8> },
    /// The record of a background request.
    Retrieve(String),
    /// The records of every background request.
    List,
    /// A background request cancelled and its record removed.
    Cancel(String),
    /// A background request's media.
    Content(String),
    /// A direct wire-byte reply computed by the handler without scheduling model execution
    /// (e.g. `/health`, `/v1/models`, `/metrics`, `/admin/query`, or a protocol refusal).
    Reply(Vec<u8>),
}

/// What a request computes next: a function of the model and the tokens that wait for it. How
/// many of them a step computes is the schedule's decision.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Call {
    function: Cow<'static, str>,
    tokens: u32,
}

impl Call {
    /// `tokens` tokens waiting for the model's function `function`.
    pub fn new(function: &'static str, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed(function),
            tokens,
        }
    }

    /// `tokens` tokens waiting for the function named `function`, a name the base read.
    pub fn named(function: String, tokens: u32) -> Self {
        Self {
            function: Cow::Owned(function),
            tokens,
        }
    }

    /// The same tokens for another function of the model.
    pub fn function(&self, function: &'static str) -> Self {
        Self {
            function: Cow::Borrowed(function),
            tokens: self.tokens,
        }
    }

    /// The function the call names.
    pub fn name(&self) -> &str {
        &self.function
    }

    /// The tokens that wait.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
}

/// The identifier of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// A request. The record itself (its inputs, the tokens it generated, its seed) stays in the
/// base; these methods read it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub(crate) id: RequestId,
    pub(crate) group: Option<GroupId>,
    /// What a handler asks of the base; `None` for the view of a request the base already
    /// records.
    #[serde(default)]
    pub(crate) action: Option<Action>,
    /// Whether the handler that accepted the request responds to each step's outputs as they
    /// come rather than once at its end.
    #[serde(default)]
    pub(crate) streamed: bool,
    /// Whether the base computes the request apart from its connection and keeps its record.
    #[serde(default)]
    pub(crate) background: bool,
    /// The extra fields the handler that accepted the request stored with it.
    #[serde(default)]
    pub(crate) extras: Vec<(String, String)>,
}

impl Request {
    /// The view of request `id`, which group `group` computes: what the base hands a package.
    pub fn new(id: RequestId, group: Option<GroupId>) -> Self {
        Self {
            id,
            group,
            action: None,
            streamed: false,
            background: false,
            extras: Vec::new(),
        }
    }

    /// A request asking `action` of the base.
    fn asking(action: Action) -> Self {
        Self {
            action: Some(action),
            ..Self::new(RequestId(0), None)
        }
    }

    /// A new request, as a handler's `accept` returns it: `body` is a chat completion request in
    /// OpenAI's schema (`messages`, `max_tokens`, the sampling fields, `logprobs`), which the
    /// base parses into the request's record and computes as any chat request.
    pub fn chat(body: Vec<u8>) -> Self {
        Self::asking(Action::Chat(body))
    }

    /// A new video generation: `body` is a video request (`model`, `prompt`, `size`, `seconds`,
    /// `input_references`, ...) of the media type `content_type`, JSON or a
    /// `multipart/form-data` form of text parts, which the base parses and computes.
    pub fn video(content_type: impl Into<String>, body: Vec<u8>) -> Self {
        Self::asking(Action::Video {
            content_type: content_type.into(),
            body,
        })
    }

    /// The record of the background request `id`.
    pub fn retrieve(id: impl Into<String>) -> Self {
        Self::asking(Action::Retrieve(id.into()))
    }

    /// The records of every background request the base keeps.
    pub fn list() -> Self {
        Self::asking(Action::List)
    }

    /// The background request `id` cancelled and its record removed.
    pub fn cancel(id: impl Into<String>) -> Self {
        Self::asking(Action::Cancel(id.into()))
    }

    /// The media the background request `id` generated.
    pub fn content(id: impl Into<String>) -> Self {
        Self::asking(Action::Content(id.into()))
    }

    /// A complete wire-byte reply produced directly by `Handler::accept` (no model compute).
    pub fn reply(bytes: Vec<u8>) -> Self {
        Self::asking(Action::Reply(bytes))
    }

    /// The request, computed apart from its connection: the base keeps its record, which
    /// [`Self::retrieve`] reads, and responds once at once with it.
    #[must_use]
    pub fn background(mut self) -> Self {
        self.background = true;
        self
    }

    /// The request, responded to as each step produces outputs rather than once at its end
    /// ([`Handler`](crate::handler::Handler)).
    #[must_use]
    pub fn streamed(mut self) -> Self {
        self.streamed = true;
        self
    }

    /// The request with the extra field `name` set to `value`, which the handler reads back
    /// with [`Self::extra`] when it responds.
    #[must_use]
    pub fn with_extra(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extras.push((name.into(), value.into()));
        self
    }

    /// What the handler asked of the base; `None` for a request the base already records.
    pub fn action(&self) -> Option<&Action> {
        self.action.as_ref()
    }

    /// Whether the base computes the request apart from its connection.
    pub fn is_background(&self) -> bool {
        self.background
    }

    /// Whether the handler responds to the request's outputs as each step produces them.
    pub fn is_streamed(&self) -> bool {
        self.streamed
    }

    /// The request without the body it stated: what the base hands the handler back at each
    /// response, its action's kind and extra fields kept.
    #[must_use]
    pub fn accepted(mut self) -> Self {
        if let Some(Action::Chat(body) | Action::Video { body, .. }) = &mut self.action {
            body.clear();
        }
        self
    }

    /// The request's identifier.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The priority the client stated; lower is served first.
    pub fn priority(&self) -> i32 {
        base::request_field(self.id.0, RequestField::Priority) as i64 as i32
    }

    /// When the request arrived.
    pub fn arrived_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::ArrivedAt))
    }

    /// When the request last emitted output, or when it arrived if it has emitted none.
    pub fn emitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::EmittedAt))
    }

    /// The tokens the request has generated.
    pub fn generated(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Generated) as u32
    }

    /// The tokens of the request's prompt.
    pub fn prompt(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Prompt) as u32
    }

    /// When the request was admitted, its first step computed; when it arrived if it waits.
    pub fn admitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::AdmittedAt))
    }

    /// The tokens waiting to be computed by the function `Model::next` named for the request.
    pub fn pending(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Pending) as u32
    }

    /// The group that holds the request's private contexts; `None` for a waiting request.
    pub fn group(&self) -> Option<GroupId> {
        self.group
    }

    /// An extra field the handler stored with the request from what the client sent (a session, a
    /// branch of an agent's context, a field of the response it writes); `None` when the handler
    /// stored none under `name`.
    pub fn extra(&self, name: &str) -> Option<String> {
        match self.extras.iter().find(|(field, _)| field == name) {
            Some((_, value)) => Some(value.clone()),
            None if self.extras.is_empty() => base::request_extra(self.id.0, name),
            None => None,
        }
    }

    /// The output named `name` of the request's last step, as the model's function stated it
    /// with [`Outputs::with`](crate::model::Outputs::with); empty when the step stated none.
    pub fn output(&self, name: &str) -> Vec<f32> {
        base::request_output(self.id.0, name)
    }
}
