//! The API's endpoints: every path is served by the handler registered at the most specific path
//! covering it (`uniserve::handler::Handler`, `specs/design.md` §4.2, §4.3 steps 1 and 5). The
//! built-in package `openai` registers the OpenAI endpoints; the deployment's module covers any
//! of them, or adds its own, by registering a handler at the same path or a longer one.
//!
//! The base keeps the connection, HTTP, the request record and the streaming: a request's path,
//! method, headers and body go to the handler's `accept`, which returns either the whole
//! response or a new request, stated as a chat completion request in OpenAI's schema. The base
//! parses that request, renders it with the model's processor, records and computes it, and
//! processes the engine's events into the handler's [`Output`]s (detokenized, parsed by the
//! processor). A streamed request's handler is called at once for the head and then with each
//! step's outputs; any other request's handler is called once, when the request ends, with all
//! of them ([`Handled`]). A request the base refuses before it computes is answered with the
//! base's error document; a path no handler covers is not found.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use anyhow::Context as _;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use proto::handoff;
use proto::handoff::stream::Application;
use thiserror_ext::AsReport as _;
use tracing::error;
use uniserve::handler::{Failure, Logprob, Output, Stop, Usage, http};
use uniserve::request::Action;
use validator::Validate as _;

use crate::api::body::{Document, Opening, Session, Step};
use crate::api::events::{Events, Next as EventStep, Stats};
use crate::api::input::Processor;
use crate::api::openai::{ApiError, RequestId, Trace};
use crate::api::output::chat::AssistantBlockKind;
use crate::api::output::{OutputProcessor, RequestOutput, finish_reason_name};
use crate::api::processing::Processors;
use crate::api::protocol::ChatCompletionRequest;
use crate::http::middleware::{ConcurrencyLimit, guard_body};
use crate::http::state::AppState;
use crate::leader::Task;

pub(crate) mod run;
mod video;
pub(crate) mod video_jobs;

use video_jobs::VideoJobs;

/// Serves a request at the path of the handler that covers it.
pub(crate) async fn serve(
    State(app): State<Arc<AppState>>,
    parts: axum::http::request::Parts,
    body: Bytes,
) -> Response {
    let axum::http::request::Parts {
        method,
        uri,
        headers,
        extensions,
        ..
    } = parts;
    let (Some(RequestId(base_id)), Some(&Trace(trace))) = (
        extensions.get::<RequestId>().cloned(),
        extensions.get::<Trace>(),
    ) else {
        return ApiError::server_error("the request was not given its identity").into_response();
    };
    let limit = extensions.get::<ConcurrencyLimit>();
    let jobs = extensions.get::<Arc<VideoJobs>>();

    // The request's receipt ends with its body read; its latencies count from here.
    service::span::end(service::span::Stage::Receive, trace);
    let arrived = std::time::Instant::now();

    let path = uri.path().to_owned();
    let processors = app.leader.processors();
    if !processors.handles(&path) {
        return ApiError::not_found(
            "route_not_found",
            format!("no route serves {method} {path}"),
        )
        .into_response();
    }

    // The handler reads the request's identifier as a header, beside the client's own.
    let mut stated: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| *name != "x-request-id")
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect();
    stated.push(("x-request-id".to_owned(), base_id.clone()));
    let http = http::Request::new(method.as_str(), path.clone(), stated, body.to_vec());
    let models = std::iter::once(app.leader.served_model_name().to_string())
        .chain(app.leader.adapter_names())
        .collect();
    let videos = app
        .leader
        .supported_tasks()
        .contains(&Task::VideoGeneration);
    let capabilities = match jobs.filter(|_| videos) {
        Some(jobs) => serde_json::json!({
            "video": app.leader.processor().video_capabilities(),
            "video_jobs": jobs.capabilities(),
        })
        .to_string()
        .into_bytes(),
        None => Vec::new(),
    };

    // The handler's calls run in the registry, one at a time, off the runtime's threads.
    let accepting = Arc::clone(&processors);
    let handled = path.clone();
    let accepted = tokio::task::spawn_blocking(move || {
        accepting.accept(&handled, &http, models, capabilities)
    })
    .await;
    let request = match accepted {
        Ok(Ok(Ok(request))) => request,
        Ok(Ok(Err(response))) => return response_of(response),
        Ok(Err(error)) => return ApiError::server_error(error.to_string()).into_response(),
        Err(error) => {
            return ApiError::server_error(format!(
                "the handler of {path} did not return: {error}"
            ))
            .into_response();
        }
    };

    // A chat request is served by a model that generates tokens, every other action by one
    // that generates video.
    let (stated, task) = match request.action() {
        Some(Action::Chat(stated)) => (Some(stated.clone()), Task::Generate),
        Some(_) => (None, Task::VideoGeneration),
        None => {
            return ApiError::server_error(format!(
                "the handler of {path} returned a request that asks nothing of the base"
            ))
            .into_response();
        }
    };
    let (true, Some(jobs)) = (app.leader.supported_tasks().contains(&task), jobs) else {
        return ApiError::not_found(
            "route_not_found",
            format!("no route serves {method} {path}"),
        )
        .into_response();
    };

    // A request that computes while its connection waits holds a permit of the in-flight limit
    // until its body is dropped.
    let computes = matches!(
        request.action(),
        Some(Action::Chat(_) | Action::Video { .. })
    ) && !request.is_background();
    let permit = match limit.filter(|_| computes) {
        Some(limit) => match limit.permit() {
            Some(permit) => Some(permit),
            None => {
                return limit.shed(|message| {
                    ApiError::service_unavailable("server_overloaded", message).into_response()
                });
            }
        },
        None => None,
    };
    let Some(stated) = stated else {
        let response = video::serve(&app, jobs, &processors, &path, &base_id, trace, request).await;
        return guard_body(response, permit);
    };
    let chat = match parse(&stated, trace) {
        Ok(chat) => chat,
        Err(error) => return error.into_response(),
    };

    // A request names the served model, or a loaded LoRA adapter, which it then computes with.
    let adapter = app.leader.adapter(&chat.model);
    let (events, output) = match app
        .leader
        .generate(base_id.clone(), chat, adapter, trace, arrived)
        .await
    {
        Ok(generation) => generation,
        Err(error) => return error.into_response(),
    };

    let request = request.accepted();
    let (response, opening, first) = if request.is_streamed() {
        // A streamed response's head goes out at once: the handler's response to no outputs.
        let head = match processors.respond(&path, &request, &[]) {
            Ok(head) => head,
            Err(error) => return ApiError::server_error(error.to_string()).into_response(),
        };
        let events = is_event_stream(head.headers());
        let (status, headers) = head_of(&head);
        let mut response = Response::new(Body::empty());
        *response.status_mut() = status;
        response.headers_mut().extend(headers);
        let opening = Some(Bytes::from(head.into_body())).filter(|body| !body.is_empty());
        (response, Opening::Streamed { keep_alive: events }, opening)
    } else {
        // The head is held until the request ends, when the handler's one response states it.
        let response = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::empty())
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        (response, Opening::Held, None)
    };

    let event_stream = matches!(opening, Opening::Streamed { keep_alive: true });
    let session = Handled::new(
        processors,
        path,
        request,
        events,
        output,
        event_stream,
        first,
    );
    let mut response = response;
    match crate::http::state::attach_session(
        &app,
        &mut response,
        Box::new(session),
        opening,
        base_id,
    ) {
        Ok(()) => guard_body(response, permit),
        Err(error) => error.into_response(),
    }
}

/// Parses and validates the chat completion request a handler stated.
fn parse(stated: &[u8], trace: u64) -> Result<ChatCompletionRequest, ApiError> {
    service::span::begin(service::span::Stage::Parse, trace);
    let parsed = serde_json::from_slice::<ChatCompletionRequest>(stated)
        .map_err(|error| {
            ApiError::json_parse_error(format!("Failed to parse the request body as JSON: {error}"))
        })
        .and_then(|chat| {
            chat.validate()
                .map_err(|errors| ApiError::invalid_request(errors.to_string(), None))?;
            Ok(chat)
        });
    service::span::end(service::span::Stage::Parse, trace);
    parsed
}

/// Whether a response's headers state a server-sent event stream, which a comment keeps alive.
fn is_event_stream(headers: &[(String, String)]) -> bool {
    headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("content-type") && value.starts_with("text/event-stream")
    })
}

/// The status and headers a handler responded, as the connection writes them; a header that is
/// not one is left out.
pub(super) fn head_of(response: &http::Response) -> (StatusCode, Vec<(HeaderName, HeaderValue)>) {
    let status =
        StatusCode::from_u16(response.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let headers = response
        .headers()
        .iter()
        .filter_map(|(name, value)| {
            Some((
                HeaderName::from_bytes(name.as_bytes()).ok()?,
                HeaderValue::from_str(value).ok()?,
            ))
        })
        .collect();
    (status, headers)
}

/// A handler's whole response as the connection writes it.
pub(super) fn response_of(response: http::Response) -> Response {
    let (status, headers) = head_of(&response);
    let mut written = Response::new(Body::from(response.into_body()));
    *written.status_mut() = status;
    written.headers_mut().extend(headers);
    written
}

/// The failure a handler is told of for `error`.
pub(super) fn failure(error: &ApiError) -> Failure {
    let document = error.to_error_response();
    Failure {
        status: error.status_code().as_u16(),
        code: error.code().to_owned(),
        message: document.error.message,
        param: document.error.param,
    }
}

/// The candidates of one position, as a handler reads them.
fn candidates(position: &handoff::DecodedPositionLogprobs) -> Vec<Logprob> {
    position
        .entries
        .iter()
        .map(|entry| Logprob {
            token_id: entry.token_id,
            token: entry.token.clone(),
            logprob: entry.logprob,
        })
        .collect()
}

/// One response a handler writes from its request's outputs, driven one engine event at a time
/// so that an exec can take it over at an event boundary.
///
/// Its state is what the next image goes on writing from: the output processor's (the
/// incremental decoder, the parsers, the assembled blocks, the timings), the outputs a response
/// that does not stream holds for its handler, and the request's identity in the engine with the
/// event position this process consumed. The next image takes the request's engine stream over
/// from that position (`uniserve.request.Command.Takeover`) instead of submitting it again, so no
/// token is computed twice.
pub(crate) struct Handled {
    processors: Arc<Processors>,
    /// The path of the handler that writes the response.
    path: String,
    /// The request as the handler accepted it.
    request: uniserve::request::Request,
    events: Box<dyn Events>,
    output: OutputProcessor,
    /// The outputs of a response that does not stream, given to its handler when it ends.
    held: Vec<Output>,
    /// Whether the message has a reasoning block open, and whether the current step's text
    /// opened, extended or closed one: the step's tokens belong to the reasoning.
    reasoning: bool,
    touched: bool,
    /// The tool calls the message opened.
    tool_calls: u32,
    /// Whether the body is server-sent events.
    event_stream: bool,
    /// The body bytes of a streamed response's head, written before any output's.
    opening: Option<Bytes>,
    /// Whether the response ended: its request's end or failure was responded to.
    ended: bool,
}

impl Handled {
    /// The response the handler at `path` writes for `request`, whose engine events arrive on
    /// `events` and are processed by `output`.
    pub(crate) fn new(
        processors: Arc<Processors>,
        path: String,
        request: uniserve::request::Request,
        events: Box<dyn Events>,
        output: OutputProcessor,
        event_stream: bool,
        opening: Option<Bytes>,
    ) -> Self {
        Self {
            processors,
            path,
            request,
            events,
            output,
            held: Vec::new(),
            reasoning: false,
            touched: false,
            tool_calls: 0,
            event_stream,
            opening,
            ended: false,
        }
    }

    /// Continues the response `state` describes, whose engine events arrive on `events`, taken
    /// over from the process that consumed them: its output processor is rebuilt on this
    /// image's `processor` (its tokenizer, and its binding in the same processing program,
    /// where the parsers are restored), its handler is the one `processors` has at the
    /// response's path.
    ///
    /// # Errors
    ///
    /// Fails when the state leaves a part out, or a part does not decode or restore.
    pub(crate) fn resume(
        state: &handoff::Handled,
        processors: Arc<Processors>,
        processor: &Processor,
        events: Box<dyn Events>,
        stats: Box<dyn Stats>,
    ) -> anyhow::Result<Self> {
        let lowering = state
            .lowering
            .as_ref()
            .context("an adopted response states no lowering")?;
        let decode = state
            .decode
            .as_ref()
            .context("an adopted response states no decoder state")?;
        let parsers = state
            .processor
            .as_ref()
            .context("an adopted response states no parser state")?;
        let assembly = state
            .assembly
            .as_ref()
            .context("an adopted response states no assembly")?;

        let session = processor
            .resume_session(parsers)
            .context("resuming the parser session")?;
        let output = OutputProcessor::resume(
            processor.tokenizer(),
            session,
            lowering,
            decode,
            assembly,
            stats,
        )
        .context("resuming the output processor")?;
        let request = uniserve::abi::decode(&state.accepted)
            .map_err(|error| anyhow::anyhow!("reading the adopted response's request: {error}"))?;
        let held = uniserve::abi::decode(&state.outputs)
            .map_err(|error| anyhow::anyhow!("reading the adopted response's outputs: {error}"))?;

        Ok(Self {
            processors,
            path: state.path.clone(),
            request,
            events,
            output,
            held,
            // The open block and the tool calls are the assembly's.
            reasoning: assembly
                .text_block
                .as_ref()
                .is_some_and(|block| block.reasoning),
            touched: false,
            tool_calls: u32::try_from(assembly.next_tool_call_index).unwrap_or(u32::MAX),
            event_stream: state.events,
            opening: None,
            ended: false,
        })
    }

    /// The handler's output for one output of the request's processing; `None` for one a
    /// handler is not told of.
    fn convert(&mut self, output: RequestOutput) -> Option<Output> {
        match output {
            RequestOutput::Accepted {
                prompt_token_ids,
                prompt_logprobs,
            } => Some(Output::Prompt {
                token_ids: prompt_token_ids.to_vec(),
                logprobs: prompt_logprobs
                    .map(|logprobs| logprobs.scored_positions.iter().map(candidates).collect()),
            }),
            RequestOutput::TextDelta { text } => Some(Output::Text(text)),
            RequestOutput::ReasoningDelta { text } => {
                self.touched = true;
                Some(Output::Reasoning(text))
            }
            RequestOutput::OutputBlockStart { kind, .. } => {
                if matches!(kind, AssistantBlockKind::Reasoning) {
                    self.reasoning = true;
                    self.touched = true;
                }
                None
            }
            RequestOutput::OutputBlockEnd { .. } => {
                // Every block ends after its own start: an open reasoning block is this one.
                if self.reasoning {
                    self.reasoning = false;
                    self.touched = true;
                }
                None
            }
            RequestOutput::ToolCallStart { index, id, name } => {
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                self.tool_calls = self.tool_calls.max(index.saturating_add(1));
                Some(Output::ToolCall { index, id, name })
            }
            RequestOutput::ToolCallArgumentsDelta { index, delta } => Some(Output::Arguments {
                index: u32::try_from(index).unwrap_or(u32::MAX),
                text: delta,
            }),
            RequestOutput::TokenDelta {
                token_ids,
                logprobs,
            } => {
                let reasoning = self.touched || self.reasoning;
                self.touched = false;
                Some(Output::Tokens {
                    ids: token_ids,
                    logprobs: logprobs
                        .map(|logprobs| logprobs.positions.iter().map(candidates).collect()),
                    reasoning,
                })
            }
            RequestOutput::Finished {
                reason,
                stop_reason,
                usage,
            } => Some(Output::Finished {
                reason: finish_reason_name(&reason).to_owned(),
                stop: stop_reason.map(|stop| match stop {
                    proto::request::StopReason::Token(id) => Stop::Token(id),
                    proto::request::StopReason::String(text) => Stop::Text(text),
                }),
                tool_calls: self.tool_calls,
                usage: Usage {
                    prompt_tokens: usage.prompt_tokens,
                    completion_tokens: usage.output_tokens,
                    cached_tokens: usage.cached_tokens,
                },
            }),
            RequestOutput::Rejected { kind, message } => {
                Some(Output::Failed(failure(&ApiError::rejected(kind, message))))
            }
            RequestOutput::Failed { message } => {
                // The failure's detail is logged, not returned to the client.
                error!(%message, path = %self.path, "a request failed");
                Some(Output::Failed(failure(&ApiError::server_error(
                    "Internal server error",
                ))))
            }
            RequestOutput::Scheduled { .. }
            | RequestOutput::ToolCallEnd { .. }
            | RequestOutput::MediaProgress { .. }
            | RequestOutput::Artifact(_) => None,
        }
    }

    /// The step `outputs` make: for a streamed response, the body bytes the handler adds; for
    /// one that does not stream, nothing until the request ended, then the handler's document.
    fn respond(&mut self, outputs: Vec<Output>) -> Step {
        let ends = outputs
            .iter()
            .any(|output| matches!(output, Output::Finished { .. } | Output::Failed(_)));
        if ends {
            self.ended = true;
        }

        if self.request.is_streamed() {
            if outputs.is_empty() {
                return Step::Frames(Vec::new());
            }
            return match self.processors.respond(&self.path, &self.request, &outputs) {
                Ok(response) => Step::Frames(vec![Bytes::from(response.into_body())]),
                Err(error) => {
                    // A streamed body that its handler cannot go on writing ends where it is.
                    error!(error = %error.as_report(), path = %self.path, "a handler failed");
                    self.ended = true;
                    Step::Ended
                }
            };
        }

        self.held.extend(outputs);
        if !self.ended {
            return Step::Frames(Vec::new());
        }
        let held = std::mem::take(&mut self.held);
        match self.processors.respond(&self.path, &self.request, &held) {
            Ok(response) => {
                let (status, headers) = head_of(&response);
                Step::Document(Document {
                    status,
                    headers,
                    body: vec![Bytes::from(response.into_body())],
                })
            }
            Err(error) => Step::Document(ApiError::server_error(error.to_string()).to_document()),
        }
    }

    /// The step the request's failure ends the response with.
    fn failed(&mut self, error: &ApiError) -> Step {
        self.respond(vec![Output::Failed(failure(error))])
    }
}

/// The request's identity in the engine that serves it, as an adopted state carries it; empty
/// once the request ended or was passed on.
fn engine_request_id(events: &dyn Events) -> String {
    events
        .engine_request_id()
        .map(|id| id.0.to_string())
        .unwrap_or_default()
}

impl Session for Handled {
    fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        if let Some(opening) = self.opening.take() {
            return Poll::Ready(Step::Frames(vec![opening]));
        }
        loop {
            if self.ended {
                return Poll::Ready(Step::Ended);
            }
            let event = match self.events.poll_step(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(EventStep::Migrate) => return Poll::Ready(Step::Migrate),
                Poll::Ready(EventStep::Ended) => {
                    // The engine stream ends only after the terminal event, which the decoder
                    // checks: one that ends before it dropped the request, and the response
                    // fails rather than stop mid-document. The engine's own log has the reason;
                    // this names the request and the engine, so the two logs read together.
                    error!(
                        replica = self.output.engine(),
                        engine_request_id = engine_request_id(self.events.as_ref()),
                        "an engine ended a response before its terminal event"
                    );
                    return Poll::Ready(self.failed(&ApiError::server_error(
                        "the response ended before its terminal output",
                    )));
                }
                Poll::Ready(EventStep::Event(event)) => event,
            };

            let produced = match self.output.push(event, self.events.as_mut()) {
                Ok(produced) => produced,
                Err(error) => {
                    error!(error = %error.as_report(), "a response's output processing failed");
                    return Poll::Ready(
                        self.failed(&ApiError::server_error("Internal server error")),
                    );
                }
            };
            let trace = self.output.trace();
            // Assembling the outputs into the handler's response.
            let _assemble = (trace != 0 && !produced.is_empty())
                .then(|| service::span::enter(service::span::Stage::Assemble, trace));
            let outputs: Vec<Output> = produced
                .into_iter()
                .filter_map(|output| self.convert(output))
                .collect();
            match self.respond(outputs) {
                Step::Frames(frames) if frames.iter().all(Bytes::is_empty) => continue,
                step => return Poll::Ready(step),
            }
        }
    }

    fn migrate(&mut self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            if let Err(event) = self.events.migrate_pending().await {
                error!(?event, "a response's migration failed");
            }
        })
    }

    fn freeze(&mut self) -> Option<Application> {
        // The head's own body bytes are not written yet: nothing to hand over goes before them.
        if self.opening.is_some() {
            return None;
        }
        let processor = self.output.parser_state()?;
        let (consumed_events, consumed_tokens) = self.events.progress();
        let accepted = uniserve::abi::encode(&self.request).ok()?;
        let outputs = uniserve::abi::encode(&self.held).ok()?;

        Some(Application::Handled(handoff::Handled {
            request: self.events.record().unwrap_or_default(),
            lowering: Some(self.output.lowering()),
            decode: Some(self.output.decode_state()),
            processor: Some(processor),
            assembly: Some(self.output.assembly()),
            path: self.path.clone(),
            accepted,
            outputs,
            consumed_events,
            consumed_tokens,
            engine_request_id: engine_request_id(self.events.as_ref()),
            engine_replica: self.output.engine(),
            acknowledgement: self.events.acknowledgement(),
            events: self.event_stream,
        }))
    }

    fn abort(&mut self) {
        self.output.abandoned();
        self.events.cancel();
    }

    fn detach(&mut self) {
        self.output.adopted();
        self.events.hand_over();
    }

    fn trace(&self) -> Option<u64> {
        Some(self.output.trace()).filter(|&trace| trace != 0)
    }
}

#[cfg(test)]
mod tests {
    use proto::request::{Event, TokenLogprob};
    use serde_json::{Value, json};

    use super::*;
    use crate::api::processing::Session as Instance;
    use crate::api::test_support::{ChannelEvents, Unrecorded, chat_request, processors};

    /// Drives a body to its end as its connection does and returns what it wrote, or the
    /// document a held head states.
    async fn responded(run: &mut impl Session) -> Result<Vec<u8>, Document> {
        let mut bytes = Vec::new();
        loop {
            match std::future::poll_fn(|cx| run.poll_step(cx)).await {
                Step::Frames(frames) => frames
                    .iter()
                    .for_each(|frame| bytes.extend_from_slice(frame)),
                Step::Migrate => run.migrate().await,
                Step::Ended => return Ok(bytes),
                Step::Document(document) => return Err(document),
            }
        }
    }

    /// Decode options that skip special tokens and state no stop string.
    fn decode() -> handoff::TextDecode {
        handoff::TextDecode {
            skip_special_tokens: true,
            ..Default::default()
        }
    }

    /// The response of the built-in chat endpoint to the request `body` states (its
    /// `messages` and `model` stated here), whose prompt is `p`, parsed in `parser`, its instance
    /// of the processing program, over the engine events `events`, its request recorded by
    /// `stats`.
    fn run(
        parser: Instance,
        body: Value,
        events: Box<dyn Events>,
        stats: Box<dyn Stats>,
    ) -> Handled {
        let logprobs = body["logprobs"].as_bool().unwrap_or(false);
        let lowering = handoff::Lowering {
            prompt_token_ids: vec![u32::from(b'p')],
            decode_options: Some(decode()),
            prompt_logprobs: false,
            logprobs,
            request_id: "r".to_owned(),
        };
        let output = OutputProcessor::new(
            crate::api::test_support::configured_tokenizer(),
            lowering,
            parser,
            7,
            stats,
        )
        .unwrap();

        let mut body = body;
        body["model"] = json!("model");
        body["messages"] = json!([{"role": "user", "content": "p"}]);
        let processors = processors();
        let request = chat_request(&processors, body);
        let streamed = request.is_streamed();
        Handled::new(
            processors,
            "/v1/chat/completions".to_owned(),
            request,
            events,
            output,
            streamed,
            None,
        )
    }

    /// The records of no daemon.
    fn unrecorded() -> Box<dyn Stats> {
        Box::new(Unrecorded(std::time::Instant::now()))
    }

    /// The one JSON document a request that does not stream responds with over `events`, or
    /// the status of a failure.
    async fn document(
        parser: Instance,
        body: Value,
        events: Box<dyn Events>,
    ) -> Result<Value, StatusCode> {
        let mut handled = run(parser, body, events, unrecorded());
        let Err(document) = responded(&mut handled).await else {
            panic!("a response that does not stream is one document");
        };
        if document.status != StatusCode::OK {
            return Err(document.status);
        }
        Ok(serde_json::from_slice(&document.body.concat()).unwrap())
    }

    /// The server-sent events of a streamed response over `events`, as text.
    async fn stream(parser: Instance, body: Value, events: Box<dyn Events>) -> String {
        let mut body = body;
        body["stream"] = json!(true);
        let mut handled = run(parser, body, events, unrecorded());
        let Ok(bytes) = responded(&mut handled).await else {
            panic!("a streamed response writes its events");
        };
        String::from_utf8(bytes).unwrap()
    }

    /// The chunks of a streamed response's text.
    fn chunks(text: &str) -> Vec<Value> {
        text.split("\n\n")
            .filter_map(|event| event.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect()
    }

    /// An engine stream of `events` after the request's scheduling, which found nothing cached.
    fn engine_events(events: impl IntoIterator<Item = Event>) -> Box<dyn Events> {
        admitted(0, events)
    }

    /// An engine stream of `events` after the request's scheduling, whose admission found
    /// `cached_tokens` of its prompt cached.
    fn admitted(cached_tokens: usize, events: impl IntoIterator<Item = Event>) -> Box<dyn Events> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(Event::Scheduled {
            queued_at: 1.0,
            scheduled_at: 2.0,
            cached_tokens,
        })
        .unwrap();
        for event in events {
            tx.send(event).unwrap();
        }
        Box::new(ChannelEvents::new(rx))
    }

    fn text_token(byte: u8) -> Event {
        Event::TextToken {
            id: u32::from(byte),
            logprob: None,
        }
    }

    fn finished(reason: proto::request::FinishReason, completion_tokens: usize) -> Event {
        Event::Finished {
            reason,
            stop_reason: None,
            prompt_tokens: 1,
            completion_tokens,
        }
    }

    /// The text of a document's message, empty when it has none.
    fn content(document: &Value) -> &str {
        document["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
    }

    /// The parser of a request whose text passes as content.
    fn plain() -> Instance {
        crate::api::test_support::session()
    }

    /// A generated token's logprob reaches the document beside its text, and a request cut at
    /// its token limit finishes with `length`.
    #[tokio::test]
    async fn a_document_carries_each_tokens_logprob() {
        let events = engine_events([
            text_token(b'a'),
            Event::TokenLogprobs {
                id: u32::from(b'a'),
                candidates: vec![TokenLogprob {
                    token_id: u32::from(b'a'),
                    logprob: -0.25,
                    rank: 3,
                }],
            },
            finished(proto::request::FinishReason::MaxTokens, 1),
        ]);
        let document = document(plain(), json!({"logprobs": true}), events)
            .await
            .unwrap();

        assert_eq!(content(&document), "a");
        assert_eq!(document["object"], "chat.completion");
        assert_eq!(document["id"], "chatcmpl-r");
        assert_eq!(document["model"], "model");
        let token = &document["choices"][0]["logprobs"]["content"][0];
        assert_eq!(token["token"], "a");
        assert_eq!(token["logprob"], -0.25);
        assert_eq!(document["choices"][0]["finish_reason"], "length");
        assert_eq!(document["usage"]["completion_tokens"], 1);
    }

    /// The prompt tokens the request's first admission found cached are its usage's
    /// `prompt_tokens_details.cached_tokens`, in a document and in the usage chunk of a stream
    /// that asks for usage; a later admission of the request (after a preemption) does not
    /// replace them.
    #[tokio::test]
    async fn usage_reports_the_cached_tokens_of_the_first_admission() {
        let events = || {
            admitted(
                3,
                [
                    text_token(b'a'),
                    Event::Scheduled {
                        queued_at: 3.0,
                        scheduled_at: 4.0,
                        cached_tokens: 7,
                    },
                    text_token(b'b'),
                    finished(proto::request::FinishReason::MaxTokens, 2),
                ],
            )
        };
        let document = document(plain(), json!({}), events()).await.unwrap();
        assert_eq!(document["usage"]["prompt_tokens"], 1);
        assert_eq!(
            document["usage"]["prompt_tokens_details"]["cached_tokens"],
            3
        );

        let body = json!({"stream_options": {"include_usage": true}});
        let text = stream(plain(), body, events()).await;
        let usage: Vec<Value> = chunks(&text)
            .into_iter()
            .filter_map(|chunk| chunk.get("usage").cloned())
            .collect();
        let [usage] = &usage[..] else {
            panic!("one usage chunk: {text}");
        };
        assert_eq!(usage["completion_tokens"], 2);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 3);
    }

    /// A streamed response opens with the assistant's role, carries the text in content deltas
    /// of `chat.completion.chunk`s, and ends with the finish reason and `[DONE]`.
    #[tokio::test]
    async fn a_stream_is_openai_chunks() {
        let events = engine_events([
            text_token(b'h'),
            text_token(b'i'),
            finished(proto::request::FinishReason::Eos, 2),
        ]);
        let text = stream(plain(), json!({}), events).await;
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        let chunks = chunks(&text);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk["object"] == "chat.completion.chunk")
        );
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let content: String = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(content, "hi");
        let last = chunks.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
    }

    /// A request that finishes without publishing a text token (the engine withholds an EOS or
    /// excluded stop token) responds with no text: the prompt seeds decoding only.
    #[tokio::test]
    async fn a_request_without_generated_tokens_has_no_text() {
        let events = engine_events([finished(proto::request::FinishReason::Eos, 1)]);
        let document = document(plain(), json!({}), events).await.unwrap();

        assert_eq!(content(&document), "");
        assert_eq!(document["choices"][0]["finish_reason"], "stop");
    }

    /// An engine failure of a running request (`Error`, or `ArtifactUnavailable` when its
    /// output cannot be delivered) responds with a server error, in the head of a document and
    /// as the error event of a stream.
    #[tokio::test]
    async fn an_engine_failure_is_a_server_error() {
        let failures = || {
            [
                Event::Error {
                    message: "worker call failed".to_string(),
                },
                Event::ArtifactUnavailable {
                    message: "worker call failed".to_string(),
                },
            ]
        };
        for failure in failures() {
            let events = engine_events([text_token(b'a'), failure]);
            let status = document(plain(), json!({}), events).await.unwrap_err();
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        }
        for failure in failures() {
            let events = engine_events([text_token(b'a'), failure]);
            let text = stream(plain(), json!({}), events).await;
            assert!(
                text.contains(r#""type":"server_error""#) && text.ends_with("data: [DONE]\n\n"),
                "{text}"
            );
        }
    }

    /// An engine rejection of a request that does not stream is the status of its document:
    /// its head waits for the request's result.
    #[tokio::test]
    async fn a_rejected_document_states_its_rejection_in_the_head() {
        let events = engine_events([Event::Rejected {
            kind: proto::request::RejectionKind::Invalid,
            message: "the prompt does not fit".to_owned(),
        }]);
        let status = document(plain(), json!({}), events).await.unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    /// The finish reason of every request a daemon's store records, in the order they were
    /// recorded.
    async fn recorded_reasons(recorder: &crate::observation::record::Recorder) -> Vec<Value> {
        let rows = recorder
            .store()
            .query(
                "SELECT fields['finish_reason'] AS finish_reason FROM events \
                 WHERE kind = 'request' ORDER BY time",
            )
            .await
            .unwrap()
            .json()
            .unwrap();
        let rows: Vec<Value> = serde_json::from_slice(&rows).unwrap();
        rows.into_iter()
            .map(|row| row["finish_reason"].clone())
            .collect()
    }

    /// A request is counted once, by the daemon that ends it. A streamed response the next
    /// image took over (`detach`) records nothing in the daemon that passed it on, and the
    /// next's recorder of it counts it with the finish reason it ends with there; a response
    /// whose client left (`abort`) counts as an abort.
    #[tokio::test]
    async fn a_response_a_successor_took_over_is_counted_by_the_successor() {
        use crate::observation::record::{Recorder, Request};
        use crate::observation::{Retention, Store, System};

        let daemon = || {
            Recorder::new(
                Store::new(std::sync::Arc::new(System), Retention::default()).unwrap(),
                1,
            )
        };
        let (previous, next) = (daemon(), daemon());
        // A streamed response over `events` whose request `recorder` records.
        let stream = |recorder: &Recorder, events: Box<dyn Events>| {
            let stats = Request::new(recorder.clone(), (0, None), std::time::Instant::now(), None);
            run(plain(), json!({"stream": true}), events, Box::new(stats))
        };
        // Drives `body` to the frames of its first token, the boundary a handoff freezes at.
        async fn first_frames(body: &mut Handled) {
            let step = std::future::poll_fn(|cx| body.poll_step(cx)).await;
            assert!(matches!(step, Step::Frames(_)), "the first token's frames");
        }

        let mut taken = stream(&previous, engine_events([text_token(b'a')]));
        first_frames(&mut taken).await;
        taken.detach();
        drop(taken);
        let mut resumed = stream(
            &next,
            engine_events([
                text_token(b'b'),
                finished(proto::request::FinishReason::Eos, 2),
            ]),
        );
        assert!(responded(&mut resumed).await.is_ok());
        drop(resumed);
        assert_eq!(recorded_reasons(&previous).await, Vec::<Value>::new());
        assert_eq!(recorded_reasons(&next).await, vec![Value::from("stop")]);

        let mut left = stream(&previous, engine_events([text_token(b'a')]));
        first_frames(&mut left).await;
        left.abort();
        drop(left);
        assert_eq!(
            recorded_reasons(&previous).await,
            vec![Value::from("abort")]
        );
    }

    /// A response that does not stream, frozen at a boundary and taken over, ends with the
    /// document of every output, those before the freeze and those after.
    #[tokio::test]
    async fn a_document_taken_over_holds_the_outputs_of_both_sides() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        for event in [
            Event::Scheduled {
                queued_at: 1.0,
                scheduled_at: 2.0,
                cached_tokens: 0,
            },
            text_token(b'a'),
        ] {
            tx.send(event).unwrap();
        }
        let mut previous = run(
            plain(),
            json!({}),
            Box::new(ChannelEvents::new(rx)),
            unrecorded(),
        );
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(previous.poll_step(&mut cx), Poll::Pending));
        let Some(Application::Handled(state)) = previous.freeze() else {
            panic!("a document in flight states itself");
        };

        let processor = crate::test_support::served_engine(crate::test_support::CHAT).processor();
        let events = engine_events([
            text_token(b'b'),
            finished(proto::request::FinishReason::Eos, 2),
        ]);
        let mut next = Handled::resume(
            &state,
            crate::api::test_support::processors(),
            &processor,
            events,
            unrecorded(),
        )
        .unwrap();
        let Err(document) = responded(&mut next).await else {
            panic!("the taken-over response is one document");
        };
        let document: Value = serde_json::from_slice(&document.body.concat()).unwrap();
        assert_eq!(content(&document), "ab");
        assert_eq!(document["id"], "chatcmpl-r");
    }

    /// The parser of a request that may call the tool `lookup`, written as function and
    /// parameter tags.
    fn lookup_parser() -> Instance {
        let lookup = scheduling::processing::Tool::Function {
            function: scheduling::processing::Function {
                name: "lookup".to_owned(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
                }),
                strict: None,
            },
        };
        crate::api::test_support::session_of(crate::api::test_support::TAGS, Some(vec![lookup]))
    }

    /// The engine events of a model that writes `text` one token a character and then stops.
    fn generated(text: &str) -> Box<dyn Events> {
        let tokens = text.bytes().map(text_token);
        let finish = finished(proto::request::FinishReason::Eos, text.len());
        engine_events(tokens.chain(std::iter::once(finish)))
    }

    /// A response of text and two tool calls, as a model writes them.
    const TWO_CALLS: &str = "On it.<tool_call>\n<function=lookup>\n<parameter=q>\nrust\n</parameter>\n\
                             <parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>\
                             <tool_call>\n<function=lookup>\n<parameter=q>\ngo\n</parameter>\n\
                             </function>\n</tool_call>";

    /// A streamed response carries each tool call in the OpenAI chunk shape: the call's index
    /// on every delta, its id, type and function name once with empty arguments, then its
    /// arguments in increments; several calls follow one another by index, and the stream
    /// finishes with `tool_calls`.
    #[tokio::test]
    async fn a_stream_carries_tool_calls_as_openai_deltas() {
        let text = stream(lookup_parser(), json!({}), generated(TWO_CALLS)).await;
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        let mut content = String::new();
        // Per call index: the ids, the names, and the concatenated arguments.
        let mut calls: Vec<(Vec<String>, Vec<String>, String)> = Vec::new();
        let mut finish_reason = None;
        for chunk in &chunks(&text) {
            let choice = &chunk["choices"][0];
            if let Some(text) = choice["delta"]["content"].as_str() {
                content.push_str(text);
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish_reason = Some(reason.to_owned());
            }
            for delta in choice["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
            {
                let index = delta["index"]
                    .as_u64()
                    .expect("every delta states its index") as usize;
                if calls.len() <= index {
                    calls.resize_with(index + 1, Default::default);
                }
                let (ids, names, arguments) = &mut calls[index];
                if let Some(id) = delta["id"].as_str() {
                    assert_eq!(delta["type"], "function");
                    ids.push(id.to_owned());
                }
                if let Some(name) = delta["function"]["name"].as_str() {
                    // The delta that names the call opens its arguments empty.
                    assert_eq!(delta["function"]["arguments"], "");
                    names.push(name.to_owned());
                }
                arguments.push_str(delta["function"]["arguments"].as_str().unwrap_or_default());
            }
        }

        assert_eq!(content, "On it.");
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(calls.len(), 2);
        for (ids, names, _) in &calls {
            assert_eq!(ids.len(), 1, "a call states its id once");
            assert!(ids[0].starts_with("call_"));
            assert_eq!(names, &["lookup"], "a call states its name once");
        }
        assert_ne!(calls[0].0, calls[1].0);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].2).unwrap(),
            json!({"q": "rust", "limit": 2})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].2).unwrap(),
            json!({"q": "go"})
        );
    }

    /// The same response responded as one document lists both calls in its message, with their
    /// arguments as JSON text, beside the text before them.
    #[tokio::test]
    async fn a_document_lists_every_tool_call() {
        let document = document(lookup_parser(), json!({}), generated(TWO_CALLS))
            .await
            .unwrap();

        let choice = &document["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], "On it.");
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        let arguments = |call: &Value| -> Value {
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap()
        };
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "lookup");
        assert_eq!(arguments(&calls[0]), json!({"q": "rust", "limit": 2}));
        assert_eq!(arguments(&calls[1]), json!({"q": "go"}));
    }
}
