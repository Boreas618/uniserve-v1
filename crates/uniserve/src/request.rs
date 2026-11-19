//! A request, as packages see it: a read-only view of the record the base holds.

use serde::{Deserialize, Serialize};

use crate::base::{self, RequestField};
use crate::schedule::GroupId;
use crate::time::Instant;

/// The identifier of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// A request. The record itself (its inputs, the tokens it generated, its seed) stays in the
/// base; these methods read it.
#[derive(Debug, Serialize, Deserialize)]
pub struct Request {
    pub(crate) id: RequestId,
    pub(crate) group: Option<GroupId>,
    /// A new request's parsed request as a handler states it: a chat completion request in
    /// OpenAI's schema; `None` for the view of a request the base already records.
    #[serde(default)]
    pub(crate) chat: Option<Vec<u8>>,
    /// Whether the handler that accepted the request responds to each step's outputs as they
    /// come rather than once at its end.
    #[serde(default)]
    pub(crate) streamed: bool,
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
            chat: None,
            streamed: false,
            extras: Vec::new(),
        }
    }

    /// A new request, as a handler's `accept` returns it: `body` is a chat completion request in
    /// OpenAI's schema (`messages`, `max_tokens`, the sampling fields, `logprobs`), which the
    /// base parses into the request's record and computes as any chat request.
    pub fn chat(body: Vec<u8>) -> Self {
        Self {
            id: RequestId(0),
            group: None,
            chat: Some(body),
            streamed: false,
            extras: Vec::new(),
        }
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

    /// The chat completion request a handler stated for a new request; `None` for a request
    /// the base already records.
    pub fn body(&self) -> Option<&[u8]> {
        self.chat.as_deref()
    }

    /// Whether the handler responds to the request's outputs as each step produces them.
    pub fn is_streamed(&self) -> bool {
        self.streamed
    }

    /// The request without its stated chat completion request: what the base hands the
    /// handler back at each response, its extra fields kept.
    #[must_use]
    pub fn accepted(mut self) -> Self {
        self.chat = None;
        self
    }

    /// The request's identifier.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The priority the client stated; lower is served first.
    pub fn priority(&self) -> i32 {
        base::request_field(self, RequestField::Priority) as i64 as i32
    }

    /// When the request arrived.
    pub fn arrived_at(&self) -> Instant {
        base::instant(base::request_field(self, RequestField::ArrivedAt))
    }

    /// When the request last emitted output, or when it arrived if it has emitted none.
    pub fn emitted_at(&self) -> Instant {
        base::instant(base::request_field(self, RequestField::EmittedAt))
    }

    /// The tokens the request has generated.
    pub fn generated(&self) -> u32 {
        base::request_field(self, RequestField::Generated) as u32
    }

    /// The tokens of the request's prompt.
    pub fn prompt(&self) -> u32 {
        base::request_field(self, RequestField::Prompt) as u32
    }

    /// When the request was admitted, its first step computed; when it arrived if it waits.
    pub fn admitted_at(&self) -> Instant {
        base::instant(base::request_field(self, RequestField::AdmittedAt))
    }

    /// The tokens waiting to be computed by the function `Model::next` named for the request.
    pub fn pending(&self) -> u32 {
        base::request_field(self, RequestField::Pending) as u32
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
            None if self.extras.is_empty() => base::request_extra(self, name),
            None => None,
        }
    }

    /// The output named `name` of the request's last step, as the model's function stated it
    /// with [`Outputs::with`](crate::model::Outputs::with); empty when the step stated none.
    pub fn output(&self, name: &str) -> Vec<f32> {
        base::request_output(self, name)
    }
}
