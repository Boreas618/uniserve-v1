//! Response formatting: the session a request's events are formatted under between the daemon
//! and any serving engine ([`ChatFormatSession`]), and the outputs a protocol handler renders
//! from them (text, log-probabilities, the parsed message and the finish).

mod choice;
mod content;
mod decode;
mod logprobs;
mod probe;

use hlse::handler::{Output, Usage};
use proto::request::{Event, wire};
use serde::{Deserialize, Serialize};
use service::span::{self, Stage};

use crate::package::processor::Modules;

use self::choice::{BufferedChoice, StreamedChoice};
use super::{ChatEngine, LoweredChatRequest};

pub(super) use self::choice::{Ended, finished_output};
pub(super) use self::logprobs::chars;

#[cfg(test)]
pub(super) use self::content::ProcessorBinding;
#[cfg(test)]
pub(super) use self::decode::{DecodeStep, SpecialTokens, StreamingWindow};
#[cfg(test)]
pub(super) use self::logprobs::{LogprobPolicy, TokenNaming};
#[cfg(test)]
pub(super) use self::probe::{Admission, ProbeClock};

/// Protocol-handler dispatch state shared across every choice of one HTTP request.
///
/// Owns `request.keep(reply.state)` synchronization so every `Handler::respond` invocation
/// automatically persists the handler's continuation state back into the session.
#[derive(Debug, Serialize, Deserialize)]
struct HandlerEnvelope {
    key: String,
    request: hlse::request::Request,
    /// The trace id the request's spans name, 0 for an untraced request.
    #[serde(default)]
    trace: u64,
}

impl HandlerEnvelope {
    fn new(key: String, request: hlse::request::Request, trace: u64) -> Self {
        Self {
            key,
            request: request.accepted(),
            trace,
        }
    }

    fn trace(&self) -> u64 {
        self.trace
    }

    /// Emits a streamed connection keep-alive (`Output::Idle`) without an `Assemble` span.
    fn respond_idle<F>(&mut self, respond_fn: &mut F) -> Result<Vec<u8>, String>
    where
        F: FnMut(
            &str,
            &hlse::request::Request,
            &[Output],
        ) -> Result<hlse::handler::Response, String>,
    {
        let reply = respond_fn(&self.key, &self.request, &[Output::Idle])?;
        self.request.keep(reply.state);
        Ok(reply.bytes)
    }

    /// Assembles `outputs` through `respond_fn` inside a `Stage::Assemble` span, persists the
    /// handler's returned continuation state, and returns `(wire_bytes, handler_finished)`.
    fn respond_assembled<F>(
        &mut self,
        respond_fn: &mut F,
        outputs: &[Output],
    ) -> Result<(Vec<u8>, bool), String>
    where
        F: FnMut(
            &str,
            &hlse::request::Request,
            &[Output],
        ) -> Result<hlse::handler::Response, String>,
    {
        let _assemble = span::request(Stage::Assemble, self.trace);
        let reply = respond_fn(&self.key, &self.request, outputs)?;
        // The handler's next call, on whichever instance serves it, reads back what this one
        // kept: the session holds the request's protocol state between calls.
        self.request.keep(reply.state);
        Ok((reply.bytes, reply.finished))
    }
}

/// Per-choice formatting state, separated at the type level by response delivery mode.
///
/// Choice indices correspond directly to slice positions (`0..choices.len()`), eliminating
/// recursive session nesting and duplicate per-choice handler envelopes.
#[derive(Debug, Serialize, Deserialize)]
enum Delivery {
    Streamed(Vec<StreamedChoice>),
    Buffered(Vec<BufferedChoice>),
}

/// Self-contained opaque chat formatting state carried between the daemon and any serving engine
/// across `HandleBytes` and `FormatEvents`, surviving mid-stream epoch switches without pinning
/// per-request state to one engine process.
///
/// The session stays O(1) in prompt size for ordinary requests: `handler.request` is stripped of
/// its raw HTTP body via `Request::accepted()`, streaming choices compact decoded tokens to a
/// bounded rolling context window, and pending prompt payloads are dropped once `Output::Prompt`
/// has been emitted.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ChatFormatSession {
    handler: HandlerEnvelope,
    delivery: Delivery,
    /// The ID the request runs under, which the response's head states in its `X-Request-Id`
    /// (`server_config.request_id_headers`, `handlers::with_request_id`); `None` when the
    /// listener states none.
    #[serde(default)]
    pub(crate) request_id: Option<String>,
}

impl ChatFormatSession {
    /// Combines the first choice's session with the remaining choices' sessions, in index order,
    /// under the first session's shared handler envelope.
    pub(crate) fn response(mut first: Self, others: Vec<Self>) -> Self {
        match &mut first.delivery {
            Delivery::Streamed(choices) => {
                for other in others {
                    match other.delivery {
                        Delivery::Streamed(more) => choices.extend(more),
                        Delivery::Buffered(_) => {
                            debug_assert!(false, "cannot combine streamed and buffered choices");
                        }
                    }
                }
            }
            Delivery::Buffered(choices) => {
                for other in others {
                    match other.delivery {
                        Delivery::Buffered(more) => choices.extend(more),
                        Delivery::Streamed(_) => {
                            debug_assert!(false, "cannot combine buffered and streamed choices");
                        }
                    }
                }
            }
        }
        first
    }

    /// Initializes a new opaque single-choice formatting session from a lowered chat request.
    pub(crate) fn new(
        handler_key: String,
        handler_request: hlse::request::Request,
        lowered: &LoweredChatRequest,
        probe_request_id: u64,
        arrived_at: u64,
    ) -> Self {
        let delivery = if handler_request.is_streamed() {
            Delivery::Streamed(vec![StreamedChoice::new(
                lowered,
                probe_request_id,
                arrived_at,
            )])
        } else {
            Delivery::Buffered(vec![BufferedChoice::new(
                lowered,
                probe_request_id,
                arrived_at,
            )])
        };
        Self {
            handler: HandlerEnvelope::new(handler_key, handler_request, lowered.generation.trace),
            delivery,
            request_id: None,
        }
    }

    /// Binds the processor generation for any chat-message choice whose binding is unset, carries
    /// a different SDK ABI identity than this engine's (`hlse::abi::IDENTITY`), or is an unstamped
    /// binding naming an incompatible predecessor. Such migrated continuation sessions switch
    /// immediately to `target` without compiling or opening incompatible predecessor modules.
    pub(crate) fn bind_modules(
        &mut self,
        target: &Modules,
        incompatible_predecessor: Option<&Modules>,
    ) {
        match &mut self.delivery {
            Delivery::Streamed(choices) => {
                for choice in choices {
                    choice.bind_modules(target, incompatible_predecessor);
                }
            }
            Delivery::Buffered(choices) => {
                for choice in choices {
                    choice.bind_modules(target, incompatible_predecessor);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn handler_parts(&self) -> (String, hlse::request::Request) {
        (self.handler.key.clone(), self.handler.request.clone())
    }

    #[cfg(test)]
    pub(super) fn choice_processor(&self, choice: usize) -> Option<&ProcessorBinding> {
        match &self.delivery {
            Delivery::Streamed(choices) => choices.get(choice).and_then(StreamedChoice::processor),
            Delivery::Buffered(choices) => choices.get(choice).and_then(BufferedChoice::processor),
        }
    }

    #[cfg(test)]
    pub(super) fn set_choice_processor(&mut self, choice: usize, binding: ProcessorBinding) {
        match &mut self.delivery {
            Delivery::Streamed(choices) => {
                if let Some(target) = choices.get_mut(choice) {
                    target.set_processor(binding);
                }
            }
            Delivery::Buffered(choices) => {
                if let Some(target) = choices.get_mut(choice) {
                    target.set_processor(binding);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn choice_finished(&self, choice: usize) -> bool {
        match &self.delivery {
            Delivery::Streamed(choices) => {
                choices.get(choice).is_some_and(StreamedChoice::is_finished)
            }
            Delivery::Buffered(choices) => {
                choices.get(choice).is_some_and(BufferedChoice::is_finished)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn choice_prompt_emitted(&self, choice: usize) -> bool {
        match &self.delivery {
            Delivery::Streamed(choices) => choices
                .get(choice)
                .is_some_and(StreamedChoice::prompt_emitted),
            Delivery::Buffered(choices) => {
                choices.get(choice).is_some_and(BufferedChoice::is_finished)
            }
        }
    }
}

/// Result of applying a batch of timestamped scheduler events to a [`ChatFormatSession`]:
/// the wire bytes and whether the response ended (every choice finished, the handler ended
/// early, or the request failed).
#[derive(Default)]
pub(crate) struct FormattedBatch {
    pub(crate) response: Vec<u8>,
    pub(crate) finished: bool,
    pub(crate) failed: bool,
    pub(crate) samples: Vec<wire::ProbeSample>,
}

impl ChatEngine {
    /// Applies a batch of timestamped scheduler `events`, each of a choice of the request, to
    /// `session`, closing `Handler::respond` probe spans synchronously and formatting outbound
    /// wire bytes through `respond_fn`.
    ///
    /// A streamed response responds with each choice's steps as they come, under the choice's
    /// index when the request has several, and ends with [`Output::Done`] once its last choice
    /// finished; a response that does not stream responds once every choice finished, with each
    /// choice's outputs in index order. Any choice's failure fails the request.
    ///
    /// Taking a callback instead of a pre-locked `&mut HandlerHost` lets tokenization, stop-string
    /// matching, and reasoning/tool parsing execute concurrently across worker threads while only
    /// serializing the short wasm `Handler::respond` call.
    pub(crate) fn format_events<F>(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        probing: Option<&crate::probes::Probing>,
        mut respond_fn: F,
        events: Vec<(u32, u64, Event)>,
    ) -> Result<FormattedBatch, String>
    where
        F: FnMut(
            &str,
            &hlse::request::Request,
            &[Output],
        ) -> Result<hlse::handler::Response, String>,
    {
        let mut batch = FormattedBatch::default();

        match &mut session.delivery {
            Delivery::Streamed(choices) => {
                // No event for a streamed response: it waited `server_config.stream_keep_alive`
                // since its last bytes, and its handler keeps the connection alive (`Output::Idle`).
                if events.is_empty() {
                    batch.response = session.handler.respond_idle(&mut respond_fn)?;
                    return Ok(batch);
                }

                let several = choices.len() > 1;
                let mut remaining = events.into_iter().peekable();
                while !batch.finished
                    && let Some((choice, at_ns, first)) = remaining.next()
                {
                    let run = take_choice_run(choice, at_ns, first, &mut remaining);
                    let target = choice_mut(choices, choice)?;

                    let detokenize = span::request(Stage::Detokenize, session.handler.trace());
                    let calls = target.apply_events(self, fallback, probing, run, &mut batch)?;
                    drop(detokenize);

                    for mut outputs in calls {
                        let failed = outputs
                            .iter()
                            .any(|output| matches!(output, Output::Failed(_)));
                        if several && !failed {
                            outputs.insert(0, Output::Choice(choice));
                        }
                        let finished = outputs
                            .iter()
                            .any(|output| matches!(output, Output::Finished { .. }));
                        if finished
                            && let Some(usage) =
                                aggregate_usage(choices, StreamedChoice::accumulate_usage)
                        {
                            outputs.push(Output::Done(usage));
                            batch.finished = true;
                        }
                        if failed {
                            batch.finished = true;
                            batch.failed = true;
                        }
                        let (bytes, handler_finished) = session
                            .handler
                            .respond_assembled(&mut respond_fn, &outputs)?;
                        batch.response.extend_from_slice(&bytes);
                        if handler_finished {
                            batch.finished = true;
                        }
                        if batch.finished || failed {
                            break;
                        }
                    }
                }
            }
            Delivery::Buffered(choices) => {
                let several = choices.len() > 1;
                let mut remaining = events.into_iter().peekable();
                while !batch.finished
                    && let Some((choice, at_ns, first)) = remaining.next()
                {
                    let run = take_choice_run(choice, at_ns, first, &mut remaining);
                    let target = choice_mut(choices, choice)?;

                    let detokenize = span::request(Stage::Detokenize, session.handler.trace());
                    let calls = target.apply_events(probing, run, &mut batch);
                    drop(detokenize);

                    for outputs in calls {
                        let failed = outputs
                            .iter()
                            .any(|output| matches!(output, Output::Failed(_)));
                        if failed {
                            batch.finished = true;
                            batch.failed = true;
                        }
                        let (bytes, handler_finished) = session
                            .handler
                            .respond_assembled(&mut respond_fn, &outputs)?;
                        batch.response.extend_from_slice(&bytes);
                        if handler_finished {
                            batch.finished = true;
                        }
                        if batch.finished || failed {
                            break;
                        }
                    }
                }

                // A response that does not stream emits every choice's outputs at once once every
                // choice has finished.
                if !batch.finished
                    && let Some(usage) = aggregate_usage(choices, BufferedChoice::accumulate_usage)
                {
                    let detokenize = span::request(Stage::Detokenize, session.handler.trace());
                    let mut outputs = Vec::new();
                    for (index, sub) in choices.iter().enumerate() {
                        if several {
                            outputs.push(Output::Choice(u32::try_from(index).unwrap_or(u32::MAX)));
                        }
                        outputs.extend(sub.build_outputs(self, fallback));
                    }
                    outputs.push(Output::Done(usage));
                    drop(detokenize);

                    let (bytes, _) = session
                        .handler
                        .respond_assembled(&mut respond_fn, &outputs)?;
                    batch.response.extend_from_slice(&bytes);
                    batch.finished = true;
                    batch.failed = outputs
                        .iter()
                        .any(|output| matches!(output, Output::Failed(_)));
                }
            }
        }

        Ok(batch)
    }
}

/// Moves the run of consecutive events belonging to `choice` out of `remaining` without cloning.
fn take_choice_run(
    choice: u32,
    at_ns: u64,
    first: Event,
    remaining: &mut std::iter::Peekable<std::vec::IntoIter<(u32, u64, Event)>>,
) -> Vec<(u64, Event)> {
    let mut run = vec![(at_ns, first)];
    while remaining.peek().is_some_and(|(of, ..)| *of == choice) {
        if let Some((_, at_ns, event)) = remaining.next() {
            run.push((at_ns, event));
        }
    }
    run
}

fn choice_mut<C>(choices: &mut [C], choice: u32) -> Result<&mut C, String> {
    let index = usize::try_from(choice).unwrap_or(usize::MAX);
    choices
        .get_mut(index)
        .ok_or_else(|| format!("the request has no choice {choice}"))
}

/// Aggregates total request usage across all `choices` once every choice has finished; returns
/// `None` while any choice is still running.
fn aggregate_usage<C>(
    choices: &[C],
    accumulate: impl Fn(&C, &mut Usage) -> Option<()>,
) -> Option<Usage> {
    let mut usage = Usage::default();
    for choice in choices {
        accumulate(choice, &mut usage)?;
    }
    Some(usage)
}
