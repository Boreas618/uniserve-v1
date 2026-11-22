//! A request, as packages see it: a read-only view of the record the base holds.

use std::borrow::Cow;
use std::sync::OnceLock;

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
    /// A text completion request in OpenAI's schema (`/v1/completions`): a prompt of text or of
    /// token identifiers, which the base computes as it computes a chat request's rendered
    /// prompt.
    Completion(Vec<u8>),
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
    /// A subscription to the events the observation store appends (a publish-subscribe
    /// subscription): the base writes `head`, the response's head, at once, then reads the
    /// events appended after the event `after` (`0` for the oldest the store keeps), of the
    /// kinds `kinds` (every kind when empty), in batches as they are appended, and calls the
    /// handler's `respond` once for each batch, which it reads through
    /// [`base::observation_events`]. The base writes each response's bytes, and the
    /// subscription lasts until the client closes its connection or a response finishes.
    Subscribe {
        head: Vec<u8>,
        after: u64,
        kinds: Vec<String>,
    },
}

/// What a request runs next (`Model::next`): a function of the model and the most positions it
/// may commit. How many of them a step computes is the schedule's decision; the base reserves
/// cache for the bound before it issues the step and gives back what the step did not commit
/// when its results arrive.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Forward {
    function: Cow<'static, str>,
    positions: u32,
}

impl Forward {
    /// At most `positions` positions of the model's function `function`.
    pub fn new(function: &'static str, positions: u32) -> Self {
        Self {
            function: Cow::Borrowed(function),
            positions,
        }
    }

    /// At most `positions` positions of the function named `function`, a name the base read.
    pub fn named(function: String, positions: u32) -> Self {
        Self {
            function: Cow::Owned(function),
            positions,
        }
    }

    /// The function the request runs.
    pub fn function(&self) -> &str {
        &self.function
    }

    /// The most positions it may commit.
    pub fn positions(&self) -> u32 {
        self.positions
    }
}

/// The identifier of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// Lazy guest-side cache for request metadata that is immutable for the life of a request.
///
/// Mutable per-step fields (`generated`, `pending`, `computed`, `in_flight`, `emitted_at`,
/// `admitted_at`) are never cached here so callers always observe live host state.
#[derive(Debug, Default)]
struct ImmutableFields {
    priority: OnceLock<i32>,
    arrived_at: OnceLock<Instant>,
    prompt: OnceLock<u32>,
}

impl Clone for ImmutableFields {
    fn clone(&self) -> Self {
        let cloned = Self::default();
        if let Some(&priority) = self.priority.get() {
            let _ = cloned.priority.set(priority);
        }
        if let Some(&arrived_at) = self.arrived_at.get() {
            let _ = cloned.arrived_at.set(arrived_at);
        }
        if let Some(&prompt) = self.prompt.get() {
            let _ = cloned.prompt.set(prompt);
        }
        cloned
    }
}

/// A request. The record itself (its inputs, the tokens it generated, its seed) stays in the
/// base; these methods read it.
///
/// A request's progress (its length, the token it continues from, the tokens proposed for it)
/// lives on the device, where every step reads and advances it ([`crate::progress`]). The host
/// learns a step's results after the step: [`Self::computed`] counts the positions whose results
/// reached the host and [`Self::in_flight`] the positions the steps still on the device may
/// commit at most, so a decision taken over them waits for no step.
///
/// The base serves the fields from the view of the question it asks. In `Model::next`'s view
/// `computed`, `in_flight`, `prompt`, `generated`, `priority`, `arrived_at` and `extra` are the
/// request's as the question was asked, and `pending` is 0. In a schedule's view (`pick`,
/// `preempt`) every field is served.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
    /// The protocol state the handler's last response kept ([`Response::state`]).
    ///
    /// [`Response::state`]: crate::handler::Response::state
    #[serde(default)]
    pub(crate) state: Vec<u8>,
    /// Lazily populated immutable metadata (`priority`, `arrived_at`, `prompt`), omitted on the
    /// wire to preserve identical postcard/JSON layout.
    #[serde(skip)]
    cached: ImmutableFields,
}

impl PartialEq for Request {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.group == other.group
            && self.action == other.action
            && self.streamed == other.streamed
            && self.background == other.background
            && self.extras == other.extras
            && self.state == other.state
    }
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
            state: Vec::new(),
            cached: ImmutableFields::default(),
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

    /// A new text completion, as a handler's `accept` returns it: `body` is a completion request
    /// in OpenAI's schema (`prompt` as text or token identifiers, `max_tokens`, the sampling
    /// fields, `logprobs`, `echo`), which the base parses into the request's record without a
    /// chat template and computes as any chat request.
    pub fn completion(body: Vec<u8>) -> Self {
        Self::asking(Action::Completion(body))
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

    /// A subscription to the events the observation store appends after the event `after`, of
    /// the kinds `kinds` (every kind when empty), whose response starts with `head`
    /// ([`Action::Subscribe`]).
    pub fn subscribe(head: Vec<u8>, after: u64, kinds: Vec<String>) -> Self {
        Self::asking(Action::Subscribe { head, after, kinds })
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

    /// The request as its handler's next call sees it: with `state`, what the handler's last
    /// response kept ([`Response::state`]). The base, which holds the request between the
    /// handler's calls, keeps it so.
    ///
    /// [`Response::state`]: crate::handler::Response::state
    pub fn keep(&mut self, state: Vec<u8>) {
        self.state = state;
    }

    /// The protocol state the handler's last response for this request kept
    /// ([`Response::state`]); empty before its first response.
    ///
    /// [`Response::state`]: crate::handler::Response::state
    pub fn state(&self) -> &[u8] {
        &self.state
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

    /// The request without the body it stated (or, for a subscription, the head the base
    /// already wrote): what the base hands the handler back at each response, its action's kind
    /// and extra fields kept.
    #[must_use]
    pub fn accepted(mut self) -> Self {
        if let Some(
            Action::Chat(body)
            | Action::Completion(body)
            | Action::Video { body, .. }
            | Action::Subscribe { head: body, .. },
        ) = &mut self.action
        {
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
        *self
            .cached
            .priority
            .get_or_init(|| base::request_field(self.id.0, RequestField::Priority) as i64 as i32)
    }

    /// When the request arrived.
    pub fn arrived_at(&self) -> Instant {
        *self.cached.arrived_at.get_or_init(|| {
            Instant::from_nanos(base::request_field(self.id.0, RequestField::ArrivedAt))
        })
    }

    /// When the request last emitted output, or when it arrived if it has emitted none.
    pub fn emitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::EmittedAt))
    }

    /// The tokens the request generated, as far as the host knows: those of the steps whose
    /// results reached it.
    pub fn generated(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Generated) as u32
    }

    /// The prompt's positions, the rows of its images included.
    pub fn prompt(&self) -> u32 {
        *self
            .cached
            .prompt
            .get_or_init(|| base::request_field(self.id.0, RequestField::Prompt) as u32)
    }

    /// When the request was admitted, its first step computed; when it arrived if it waits.
    pub fn admitted_at(&self) -> Instant {
        Instant::from_nanos(base::request_field(self.id.0, RequestField::AdmittedAt))
    }

    /// The positions `Model::next` stated for the request's next step
    /// ([`Forward::positions`]), at most `max_model_len − (computed + in_flight)`: what a schedule
    /// may grant the request in one step.
    ///
    /// Served in a schedule's view only: 0 in `Model::next`'s view, and for a request whose
    /// `next` the base has not asked or the model has not answered.
    pub fn pending(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Pending) as u32
    }

    /// The positions whose results reached the host: what the steps that landed committed of the
    /// request. A request's progress lives on the device ([`crate::progress`]), so this lags the
    /// device by the steps still on it. Served in every view.
    pub fn computed(&self) -> u32 {
        base::request_field(self.id.0, RequestField::Computed) as u32
    }

    /// The positions the request's steps still on the device may commit at most: the sum of
    /// their bounds. A step adds its bound when it is issued and gives back what it did not
    /// commit when its results arrive. Served in every view.
    pub fn in_flight(&self) -> u32 {
        base::request_field(self.id.0, RequestField::InFlight) as u32
    }

    /// Whether the base has started the admission of this waiting request: it is placing the
    /// request's memory, a round whose responses arrive in later steps. Such a request is still
    /// one of `Queue::waiting` (naming it in a batch continues its admission), but it is past
    /// rejection: `Schedule::reject` may not name it. `false` for a running request.
    pub fn admitting(&self) -> bool {
        base::request_field(self.id.0, RequestField::Admitting) != 0
    }

    /// The prompt positions no step was issued for: `prompt − (computed + in_flight)`, 0 once
    /// every prompt position is computed or in flight. What a model's `next` reads to choose a
    /// prompt chunk or a generating step: the prompt is the client's and known on the host, so
    /// the choice waits for no step.
    pub fn unissued(&self) -> u32 {
        self.prompt()
            .saturating_sub(self.computed().saturating_add(self.in_flight()))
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::abi;
    use crate::base::test_objects::{Dispatcher, scope};
    use crate::interface::output;

    struct CountingRequestStore {
        calls: Arc<[AtomicU32; 7]>,
        generated: Arc<AtomicU32>,
        pending: Arc<AtomicU32>,
    }

    impl Dispatcher for CountingRequestStore {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> crate::Result<Vec<u8>> {
            assert_eq!(interface, "RequestStore");
            assert_eq!(method, 0);
            let (_request_id, field): (u64, u32) = abi::decode(input)?;
            self.calls[field as usize].fetch_add(1, Ordering::Relaxed);
            let value: u64 = match field {
                0 => (-5i64) as u64,                                                // priority
                1 => 1_234_567,                                                     // arrived_at
                2 => 2_000_000 + u64::from(self.generated.load(Ordering::Relaxed)), // emitted_at
                3 => u64::from(self.generated.load(Ordering::Relaxed)),             // generated
                4 => u64::from(self.pending.load(Ordering::Relaxed)),               // pending
                5 => 512,                                                           // prompt
                6 => 1_500_000 + u64::from(self.generated.load(Ordering::Relaxed)), // admitted_at
                _ => 0,
            };
            output(&value)
        }

        fn startup(&mut self, interface: &str) -> crate::Result<u32> {
            assert_eq!(interface, "RequestStore");
            Ok(1)
        }
    }

    #[test]
    fn immutable_fields_cache_while_mutable_fields_read_live() {
        let calls = Arc::new(std::array::from_fn(|_| AtomicU32::new(0)));
        let generated = Arc::new(AtomicU32::new(1));
        let pending = Arc::new(AtomicU32::new(8));

        let _ = scope(
            Box::new(CountingRequestStore {
                calls: Arc::clone(&calls),
                generated: Arc::clone(&generated),
                pending: Arc::clone(&pending),
            }),
            || {
                let req = Request::new(RequestId(9), Some(0));
                let unqueried = Request::new(RequestId(9), Some(0));

                // Immutable fields cross once and cache.
                assert_eq!(req.priority(), -5);
                assert_eq!(req.priority(), -5);
                assert_eq!(req.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(req.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(req.prompt(), 512);
                assert_eq!(req.prompt(), 512);

                // PartialEq ignores guest cache state.
                assert_eq!(req, unqueried);

                // Mutable fields always observe updated host values.
                assert_eq!(req.generated(), 1);
                assert_eq!(req.pending(), 8);
                assert_eq!(req.emitted_at(), Instant::from_nanos(2_000_001));
                assert_eq!(req.admitted_at(), Instant::from_nanos(1_500_001));

                generated.store(2, Ordering::Relaxed);
                pending.store(1, Ordering::Relaxed);

                assert_eq!(req.generated(), 2);
                assert_eq!(req.pending(), 1);
                assert_eq!(req.emitted_at(), Instant::from_nanos(2_000_002));
                assert_eq!(req.admitted_at(), Instant::from_nanos(1_500_002));

                // Cloning preserves immutable cached entries without extra boundary crossings.
                let cloned = req.clone();
                assert_eq!(cloned.priority(), -5);
                assert_eq!(cloned.arrived_at(), Instant::from_nanos(1_234_567));
                assert_eq!(cloned.prompt(), 512);

                // Wire encoding skips the cache and round-trips cleanly.
                let wire = abi::encode(&req).unwrap();
                let decoded: Request = abi::decode(&wire).unwrap();
                assert_eq!(decoded, req);
            },
        );

        assert_eq!(calls[0].load(Ordering::Relaxed), 1, "priority cached");
        assert_eq!(calls[1].load(Ordering::Relaxed), 1, "arrived_at cached");
        assert_eq!(calls[2].load(Ordering::Relaxed), 2, "emitted_at live");
        assert_eq!(calls[3].load(Ordering::Relaxed), 2, "generated live");
        assert_eq!(calls[4].load(Ordering::Relaxed), 2, "pending live");
        assert_eq!(calls[5].load(Ordering::Relaxed), 1, "prompt cached");
        assert_eq!(calls[6].load(Ordering::Relaxed), 2, "admitted_at live");
    }

    /// Serves a request of a fixed prompt whose `computed` and `in_flight` the test moves.
    struct Progress {
        prompt: u32,
        computed: Arc<AtomicU32>,
        in_flight: Arc<AtomicU32>,
    }

    impl Dispatcher for Progress {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> crate::Result<Vec<u8>> {
            assert_eq!((interface, method), ("RequestStore", 0));
            let (_request, field): (u64, u32) = abi::decode(input)?;
            let value = match field {
                5 => self.prompt,
                7 => self.computed.load(Ordering::Relaxed),
                8 => self.in_flight.load(Ordering::Relaxed),
                other => panic!("the request's unissued prompt reads no field {other}"),
            };
            output(&u64::from(value))
        }

        fn startup(&mut self, interface: &str) -> crate::Result<u32> {
            assert_eq!(interface, "RequestStore");
            Ok(1)
        }
    }

    #[test]
    fn the_unissued_prompt_is_what_no_step_computed_or_holds_and_never_below_zero() {
        let computed = Arc::new(AtomicU32::new(0));
        let in_flight = Arc::new(AtomicU32::new(0));
        let dispatcher = Progress {
            prompt: 512,
            computed: Arc::clone(&computed),
            in_flight: Arc::clone(&in_flight),
        };

        let _ = scope(Box::new(dispatcher), || {
            let request = Request::new(RequestId(3), Some(0));
            assert_eq!(request.unissued(), 512);

            // A chunk in flight and one landed both count as issued.
            computed.store(128, Ordering::Relaxed);
            in_flight.store(256, Ordering::Relaxed);
            assert_eq!(request.unissued(), 128);

            // A generating step's bound reaches past the prompt: nothing of it is unissued.
            computed.store(512, Ordering::Relaxed);
            in_flight.store(4, Ordering::Relaxed);
            assert_eq!(request.unissued(), 0);

            // The sum saturates rather than wrapping past `u32::MAX`.
            computed.store(u32::MAX, Ordering::Relaxed);
            in_flight.store(1, Ordering::Relaxed);
            assert_eq!(request.unissued(), 0);
        });
    }
}
