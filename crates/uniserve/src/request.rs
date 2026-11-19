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
}

impl Request {
    /// The view of request `id`, which group `group` computes: what the base hands a package.
    pub fn new(id: RequestId, group: Option<GroupId>) -> Self {
        Self {
            id,
            group,
            chat: None,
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
        }
    }

    /// The chat completion request a handler stated for a new request; `None` for a request
    /// the base already records.
    pub fn body(&self) -> Option<&[u8]> {
        self.chat.as_deref()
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
    /// branch of an agent's context); `None` when the handler stored none under `name`.
    pub fn extra(&self, name: &str) -> Option<String> {
        base::request_extra(self, name)
    }

    /// The output named `name` of the request's last step, as the model's function stated it
    /// with [`Outputs::with`](crate::model::Outputs::with); empty when the step stated none.
    pub fn output(&self, name: &str) -> Vec<f32> {
        base::request_output(self, name)
    }
}
