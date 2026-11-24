//! `POST /v1/chat/completions`: OpenAI's chat completion, streamed as server-sent events or
//! responded as one document.
//!
//! `accept` reads what the response needs of the request (its model, the response fields it
//! asks for) and translates OpenAI's chat completion schema into the base's typed generation
//! ([`Generate`](evoserve::request::Generate)): its conversation, which the base renders with
//! the model's processor, tokenizes and computes, and its sampling parameters. `respond` writes the
//! outputs: one step's at a time as `chat.completion.chunk` events, or every output at once as
//! one `chat.completion`.
//!
//! A step's outputs are its text, reasoning and tool-call deltas, then its tokens. With
//! logprobs or token identifiers asked for, a step's deltas and its tokens' metadata are one
//! chunk; otherwise each delta is a chunk. With reasoning hidden (`include_reasoning: false`),
//! the metadata of a step whose tokens belong to the reasoning is left out with the reasoning,
//! and a document with reasoning carries no token metadata at all.

use std::borrow::Cow;
use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use evoserve::handler::{
    Failure, Handler, Logprob, Output, Response, Stop, Usage, generation_config, http, models,
};
use evoserve::request::Request;

use crate::error::{document, failure, refusal};
use crate::generate;
use crate::response::{
    CompletionUsage, DONE, UNLIKELY_LOGPROB, accepted, continuing, event, failed, kept, now_nanos,
    response_id, stop_reason, stored, stream_head, wire,
};
use crate::stop::{
    StopCriteria, TextStopBuffer, cut_at_stop, find_stop_string, match_stop_token,
    merge_generation_defaults,
};

/// The chat completion endpoint.
pub struct ChatCompletions;

/// The extra field of a request that holds its [`Fields`].
const FIELDS: &str = "openai.chat";

/// What a response states of its request, read once when the request is accepted.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Fields {
    /// The response's identifier, `chatcmpl-` and the request's.
    id: String,
    /// The model the request named, which the response names back.
    model: String,
    /// When the response was created, in seconds since the UNIX epoch; every chunk repeats it.
    created: u64,
    /// Whether the client asked for server-sent events (`stream: true`).
    #[serde(default)]
    stream: bool,
    /// Whether a streamed response ends with a usage chunk.
    include_usage: bool,
    /// Whether generated-token logprobs are listed, and how many candidates of a position.
    logprobs: bool,
    top_logprobs: u32,
    /// Whether prompt logprobs are listed (a document only).
    prompt_logprobs: bool,
    /// Whether the message's reasoning is shown.
    include_reasoning: bool,
    /// Whether token identifiers are listed.
    return_token_ids: bool,
    /// Protocol-level stop criteria (`stop`, `stop_token_ids`, `include_stop_str_in_output`,
    /// `min_tokens`).
    #[serde(default)]
    stop: StopCriteria,
}

impl Fields {
    /// The fields of the chat completion request `body`, named `id`, created at `created`.
    fn of(body: &Value, id: String, created: u64, stream: bool, stop: StopCriteria) -> Self {
        let flag = |name: &str| body.get(name).and_then(Value::as_bool);

        Self {
            id,
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            created,
            stream,
            include_usage: body
                .pointer("/stream_options/include_usage")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            logprobs: flag("logprobs").unwrap_or(false),
            top_logprobs: body
                .get("top_logprobs")
                .and_then(Value::as_u64)
                .map_or(0, |count| u32::try_from(count).unwrap_or(u32::MAX)),
            prompt_logprobs: body
                .get("prompt_logprobs")
                .is_some_and(|value| !value.is_null()),
            include_reasoning: flag("include_reasoning").unwrap_or(true),
            return_token_ids: flag("return_token_ids").unwrap_or(false),
            stop,
        }
    }

    /// The fields `request` was accepted with.
    fn read(request: &Request) -> Result<Self, Failure> {
        accepted(request, FIELDS)
    }

    /// Whether the outbound wire format is SSE chunks rather than a single JSON document.
    fn is_sse(&self, request: &Request) -> bool {
        self.stream || (request.is_streamed() && !self.stop.is_active())
    }
}

/// Per-request incremental state for requests with active protocol stop conditions: the
/// request's protocol state, which each response keeps ([`Response::state`]) and the next reads
/// back ([`Request::state`]), so the base, not this handler's instance, holds it between steps.
#[derive(Default, Serialize, Deserialize)]
struct ChatStopState {
    prompt_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    tool_calls: u32,
    content_buf: TextStopBuffer,
    reasoning_buf: TextStopBuffer,
    /// Accumulated raw outputs for non-streaming requests that check stop criteria step-by-step.
    outputs: Vec<Output>,
    /// Accumulated visible text for non-streaming stop-string matching.
    content: String,
    /// Accumulated reasoning text for non-streaming stop-string matching.
    reasoning: String,
}

impl ChatCompletions {
    /// Parses one HTTP request into a chat completion [`Request`] or immediate HTTP refusal.
    pub fn accept_http(&self, http: &http::Request) -> Result<Request, http::Response> {
        let served = models();
        let defaults = generation_config();
        self.accept_http_with_defaults(http, &served, &defaults, now_nanos())
    }

    #[cfg(test)]
    fn accept_http_with(
        &self,
        http: &http::Request,
        served_models: &[String],
        now_ns: u64,
    ) -> Result<Request, http::Response> {
        self.accept_http_with_defaults(http, served_models, &[], now_ns)
    }

    fn accept_http_with_defaults(
        &self,
        http: &http::Request,
        served_models: &[String],
        generation_defaults: &[u8],
        now_ns: u64,
    ) -> Result<Request, http::Response> {
        if http.method() != "POST" {
            return Err(failure(&refusal(
                405,
                "method_not_allowed",
                format!("{} {} is not served", http.method(), http.path()),
            )));
        }

        // A body that is not JSON, or not a chat completion request, is refused here; a request
        // the model cannot compute (its context, its vocabulary, the candidates its workers
        // compute) is refused by the base.
        let mut body: Value = serde_json::from_slice(http.body()).map_err(|error| {
            failure(&refusal(
                400,
                "json_parse_error",
                format!("Failed to parse the request body as JSON: {error}"),
            ))
        })?;

        // A request names the served model or a LoRA adapter the workers hold.
        if let Some(model) = body.get("model").and_then(Value::as_str)
            && !served_models.iter().any(|name| name == model)
        {
            return Err(failure(&Failure {
                status: 404,
                code: "model_not_found".to_owned(),
                message: format!("The model `{model}` does not exist."),
                param: Some("model".to_owned()),
            }));
        }

        let stop = StopCriteria::parse(&body)?;
        merge_generation_defaults(&mut body, generation_defaults, true);

        let id = response_id("chatcmpl", &[http.header("x-request-id")], now_ns);
        let created = now_ns / 1_000_000_000;
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let incremental = stream || stop.is_active();
        let fields = Fields::of(&body, id, created, stream, stop);

        let generate = generate::chat(&body).map_err(|refused| failure(&refused))?;
        let request = Request::generate(generate).with_extra(
            FIELDS,
            stored(&fields).map_err(|refused| failure(&refused))?,
        );
        Ok(if incremental {
            request.streamed()
        } else {
            request
        })
    }

    /// Formats `outputs` for `request` as an HTTP response (head/chunk for streamed, full document
    /// otherwise).
    pub fn respond_http(&self, request: &Request, outputs: &[Output]) -> http::Response {
        let fields = match Fields::read(request) {
            Ok(fields) => fields,
            Err(refused) => return failure(&refused),
        };

        if !fields.is_sse(request) {
            return completion(&fields, outputs);
        }

        // A streamed response's head goes out before any output.
        if outputs.is_empty() {
            return stream_head();
        }

        let mut body = Vec::new();
        for chunk in chunks(&fields, outputs) {
            match chunk {
                Event::Chunk(chunk) => {
                    event(&mut body, &serde_json::to_vec(&chunk).unwrap_or_default())
                }
                Event::Failed(failed) => {
                    event(&mut body, &document(&failed));
                    body.extend_from_slice(DONE);
                }
                Event::Done => body.extend_from_slice(DONE),
            }
        }
        http::Response::new(200).body(body)
    }

    /// Responds to one step of a request with active stop criteria, continuing from the
    /// [`ChatStopState`] its last response kept and keeping the updated state until the
    /// response finishes.
    fn respond_with_stop(
        &self,
        request: &Request,
        fields: &Fields,
        outputs: &[Output],
    ) -> Response {
        let is_sse = fields.is_sse(request);
        if outputs.is_empty() {
            let head = if is_sse {
                Response::more(stream_head().to_http1_stream_head())
            } else {
                Response::more(Vec::new())
            };
            return head.keeping(request.state().to_vec());
        }

        // A state this handler cannot read fails the request as a failed step would.
        let (mut state, outputs) = match kept::<ChatStopState>(request) {
            Ok(state) => (state, Cow::Borrowed(outputs)),
            Err(failure) => (
                ChatStopState::default(),
                Cow::Owned(vec![Output::Failed(failure)]),
            ),
        };
        let outputs = outputs.as_ref();

        if !is_sse {
            let mut matched: Option<Stop> = None;
            let mut terminal = false;

            for output in outputs {
                match output {
                    Output::Prompt {
                        token_ids,
                        prompt_tokens,
                        cached_tokens,
                        ..
                    } => {
                        state.prompt_tokens = (*prompt_tokens)
                            .max(u32::try_from(token_ids.len()).unwrap_or(u32::MAX));
                        state.cached_tokens = *cached_tokens;
                        state.outputs.push(output.clone());
                    }
                    Output::Text(delta) => {
                        state.content.push_str(delta);
                        state.outputs.push(output.clone());
                    }
                    Output::Reasoning(delta) => {
                        state.reasoning.push_str(delta);
                        state.outputs.push(output.clone());
                    }
                    Output::ToolCall { .. } => {
                        state.tool_calls = state.tool_calls.saturating_add(1);
                        state.outputs.push(output.clone());
                    }
                    Output::Tokens { ids, .. } => {
                        let step_before = state.generated_tokens;
                        if matched.is_none()
                            && let Some((stop, kept)) =
                                match_stop_token(step_before, ids, &fields.stop)
                        {
                            state.generated_tokens =
                                step_before.saturating_add(u32::try_from(kept).unwrap_or(u32::MAX));
                            matched = Some(stop);
                        } else {
                            state.generated_tokens = state
                                .generated_tokens
                                .saturating_add(u32::try_from(ids.len()).unwrap_or(u32::MAX));
                        }
                        state.outputs.push(output.clone());
                    }
                    Output::Done(_) | Output::Failed(_) => {
                        terminal = true;
                        state.outputs.push(output.clone());
                    }
                    other => state.outputs.push(other.clone()),
                }
            }

            if matched.is_none()
                && state.generated_tokens > fields.stop.min_tokens
                && !fields.stop.strings.is_empty()
            {
                if let Some((stop, offset)) = find_stop_string(&state.content, &fields.stop.strings)
                {
                    cut_at_stop(&mut state.content, &stop, offset, fields.stop.include_stop);
                    matched = Some(Stop::Text(stop));
                } else if let Some((stop, offset)) =
                    find_stop_string(&state.reasoning, &fields.stop.strings)
                {
                    cut_at_stop(
                        &mut state.reasoning,
                        &stop,
                        offset,
                        fields.stop.include_stop,
                    );
                    matched = Some(Stop::Text(stop));
                }
            }

            if let Some(stop) = matched {
                let mut acc = state;
                let mut rebuilt = Vec::new();
                for output in acc.outputs {
                    match output {
                        Output::Text(_)
                        | Output::Reasoning(_)
                        | Output::Finished { .. }
                        | Output::Done(_) => {}
                        other => rebuilt.push(other),
                    }
                }
                if !acc.reasoning.is_empty() {
                    rebuilt.push(Output::Reasoning(std::mem::take(&mut acc.reasoning)));
                }
                if !acc.content.is_empty() {
                    rebuilt.push(Output::Text(std::mem::take(&mut acc.content)));
                }
                let usage = Usage {
                    prompt_tokens: acc.prompt_tokens,
                    completion_tokens: acc.generated_tokens,
                    cached_tokens: acc.cached_tokens,
                };
                rebuilt.push(Output::Finished {
                    reason: "stop".to_owned(),
                    stop: Some(stop),
                    tool_calls: acc.tool_calls,
                    usage: usage.clone(),
                });
                rebuilt.push(Output::Done(usage));
                return Response::finished(completion(fields, &rebuilt).to_http1_bytes());
            }

            if terminal {
                return Response::finished(completion(fields, &state.outputs).to_http1_bytes());
            }
            return continuing(Response::more(Vec::new()), &state, is_sse);
        }

        // SSE streaming with active stop criteria.
        let step_tokens: u32 = outputs
            .iter()
            .filter_map(|o| match o {
                Output::Tokens { ids, .. } => Some(u32::try_from(ids.len()).unwrap_or(u32::MAX)),
                _ => None,
            })
            .fold(0u32, u32::saturating_add);
        let projected_total = state.generated_tokens.saturating_add(step_tokens);

        let mut filtered = Vec::with_capacity(outputs.len());
        let mut matched: Option<Stop> = None;
        let mut ended = false;

        for output in outputs {
            match output {
                Output::Prompt {
                    token_ids,
                    prompt_tokens,
                    cached_tokens,
                    ..
                } => {
                    state.prompt_tokens = (*prompt_tokens)
                        .max(u32::try_from(token_ids.len()).unwrap_or(u32::MAX));
                    state.cached_tokens = *cached_tokens;
                    filtered.push(output.clone());
                }
                Output::Text(delta) => {
                    if matched.is_none() {
                        let (safe, hit) =
                            state
                                .content_buf
                                .push(delta, projected_total, &fields.stop);
                        if !safe.is_empty() {
                            filtered.push(Output::Text(safe));
                        }
                        if hit.is_some() {
                            matched = hit;
                        }
                    }
                }
                Output::Reasoning(delta) => {
                    if matched.is_none() {
                        let (safe, hit) =
                            state
                                .reasoning_buf
                                .push(delta, projected_total, &fields.stop);
                        if !safe.is_empty() {
                            filtered.push(Output::Reasoning(safe));
                        }
                        if hit.is_some() {
                            matched = hit;
                        }
                    }
                }
                Output::ToolCall { .. } => {
                    state.tool_calls = state.tool_calls.saturating_add(1);
                    filtered.push(output.clone());
                }
                Output::Tokens { ids, .. } => {
                    let before = state.generated_tokens;
                    if matched.is_none()
                        && let Some((stop, kept)) = match_stop_token(before, ids, &fields.stop)
                    {
                        state.generated_tokens =
                            before.saturating_add(u32::try_from(kept).unwrap_or(u32::MAX));
                        if !fields.stop.include_stop {
                            state.content_buf.clear();
                            state.reasoning_buf.clear();
                        }
                        matched = Some(stop);
                    } else {
                        state.generated_tokens = before
                            .saturating_add(u32::try_from(ids.len()).unwrap_or(u32::MAX));
                    }
                    filtered.push(output.clone());
                }
                Output::Finished { .. } => {
                    if matched.is_none() {
                        let tail_r = state.reasoning_buf.flush();
                        if !tail_r.is_empty() {
                            filtered.push(Output::Reasoning(tail_r));
                        }
                        let tail_c = state.content_buf.flush();
                        if !tail_c.is_empty() {
                            filtered.push(Output::Text(tail_c));
                        }
                        filtered.push(output.clone());
                    }
                }
                Output::Done(_) => {
                    ended = true;
                    if matched.is_none() {
                        filtered.push(output.clone());
                    }
                }
                Output::Failed(_) => {
                    ended = true;
                    filtered.push(output.clone());
                }
                other => filtered.push(other.clone()),
            }
        }

        if let Some(stop) = matched {
            let usage = Usage {
                prompt_tokens: state.prompt_tokens,
                completion_tokens: state.generated_tokens,
                cached_tokens: state.cached_tokens,
            };
            filtered.push(Output::Finished {
                reason: "stop".to_owned(),
                stop: Some(stop),
                tool_calls: state.tool_calls,
                usage: usage.clone(),
            });
            filtered.push(Output::Done(usage));
            ended = true;
        }

        let mut body = Vec::new();
        for chunk in chunks(fields, &filtered) {
            match chunk {
                Event::Chunk(chunk) => {
                    event(&mut body, &serde_json::to_vec(&chunk).unwrap_or_default())
                }
                Event::Failed(failed) => {
                    event(&mut body, &document(&failed));
                    body.extend_from_slice(DONE);
                }
                Event::Done => body.extend_from_slice(DONE),
            }
        }
        let mut bytes = http::encode_chunk(&body);
        if ended {
            bytes.extend_from_slice(http::FINAL_CHUNK);
            return Response::finished(bytes);
        }
        continuing(Response::more(bytes), &state, is_sse)
    }
}

impl Handler for ChatCompletions {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let request = match self.accept_http(&http) {
            Ok(request) => request,
            Err(response) => Request::reply(response.to_http1_bytes()),
        };
        Ok(Some((consumed, request)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> Response {
        if let Some(evoserve::request::Action::Reply(bytes)) = request.action() {
            return Response::finished(bytes.clone());
        }
        let fields = match Fields::read(request) {
            Ok(fields) => fields,
            Err(refused) => return failed(&refused, request.is_streamed() && !outputs.is_empty()),
        };
        if fields.stop.is_active() {
            return self.respond_with_stop(request, &fields, outputs);
        }
        wire(request, outputs, &self.respond_http(request, outputs))
    }
}

/// One server-sent event of a streamed response.
enum Event {
    Chunk(ChatCompletionChunk),
    /// The request failed: its error document, then the end.
    Failed(Failure),
    /// The terminal `[DONE]`.
    Done,
}

/// The chunks one step's `outputs` make.
fn chunks(fields: &Fields, outputs: &[Output]) -> Vec<Event> {
    // With token metadata asked for, a step's deltas wait for its tokens, so one chunk carries
    // both.
    let merged = fields.logprobs || fields.return_token_ids;
    let mut pending = ChoiceDelta::default();
    let mut events = Vec::new();

    let emit = |events: &mut Vec<Event>, delta: ChoiceDelta| {
        events.push(Event::Chunk(ChatCompletionChunk::new(
            fields,
            vec![ChunkChoice {
                delta,
                ..ChunkChoice::default()
            }],
        )));
    };

    for output in outputs {
        match output {
            Output::Prompt { token_ids, .. } => {
                let mut chunk = ChatCompletionChunk::new(
                    fields,
                    vec![ChunkChoice {
                        delta: ChoiceDelta {
                            role: Some("assistant"),
                            ..ChoiceDelta::default()
                        },
                        ..ChunkChoice::default()
                    }],
                );
                if fields.return_token_ids {
                    chunk.prompt_token_ids = Some(token_ids.clone());
                }
                events.push(Event::Chunk(chunk));
            }
            Output::Text(text) if !text.is_empty() => {
                let delta = ChoiceDelta {
                    content: Some(text.clone()),
                    ..ChoiceDelta::default()
                };
                if merged {
                    pending.extend(delta)
                } else {
                    emit(&mut events, delta)
                }
            }
            Output::Reasoning(text) if fields.include_reasoning && !text.is_empty() => {
                let delta = ChoiceDelta {
                    reasoning: Some(text.clone()),
                    ..ChoiceDelta::default()
                };
                if merged {
                    pending.extend(delta)
                } else {
                    emit(&mut events, delta)
                }
            }
            Output::ToolCall { index, id, name } => {
                let delta = ChoiceDelta {
                    tool_calls: Some(vec![ChoiceDeltaToolCall::opened(*index, id, name)]),
                    ..ChoiceDelta::default()
                };
                if merged {
                    pending.extend(delta)
                } else {
                    emit(&mut events, delta)
                }
            }
            Output::Arguments { index, text } => {
                let delta = ChoiceDelta {
                    tool_calls: Some(vec![ChoiceDeltaToolCall::arguments(*index, text)]),
                    ..ChoiceDelta::default()
                };
                if merged {
                    pending.extend(delta)
                } else {
                    emit(&mut events, delta)
                }
            }
            Output::Tokens {
                ids,
                logprobs,
                reasoning,
                ..
            } => {
                // The metadata of hidden reasoning is hidden with it.
                let shown = fields.include_reasoning || !reasoning;
                let logprobs = logprobs
                    .as_ref()
                    .filter(|_| shown && fields.logprobs)
                    .map(|positions| content(positions, fields));
                let token_ids = Some(ids.clone())
                    .filter(|ids| shown && fields.return_token_ids && !ids.is_empty());

                if merged {
                    let delta = std::mem::take(&mut pending);
                    if !delta.is_empty() || logprobs.is_some() || token_ids.is_some() {
                        events.push(Event::Chunk(ChatCompletionChunk::new(
                            fields,
                            vec![ChunkChoice {
                                delta,
                                logprobs,
                                token_ids,
                                ..ChunkChoice::default()
                            }],
                        )));
                    }
                } else if let Some(logprobs) = logprobs {
                    events.push(Event::Chunk(ChatCompletionChunk::new(
                        fields,
                        vec![ChunkChoice {
                            logprobs: Some(logprobs),
                            ..ChunkChoice::default()
                        }],
                    )));
                }
            }
            Output::Finished {
                reason,
                stop,
                tool_calls,
                ..
            } => {
                // What the end flushed after the last tokens goes before the finish.
                let delta = std::mem::take(&mut pending);
                if !delta.is_empty() {
                    emit(&mut events, delta);
                }
                events.push(Event::Chunk(ChatCompletionChunk::new(
                    fields,
                    vec![ChunkChoice {
                        finish_reason: Some(finish_reason(reason, *tool_calls)),
                        stop_reason: stop.as_ref().map(stop_reason),
                        ..ChunkChoice::default()
                    }],
                )));
            }
            // The request's end: its usage (`stream_options.include_usage`), then `[DONE]`.
            Output::Done(usage) => {
                if fields.include_usage {
                    let mut chunk = ChatCompletionChunk::new(fields, Vec::new());
                    chunk.usage = Some(CompletionUsage::of(usage));
                    events.push(Event::Chunk(chunk));
                }
                events.push(Event::Done);
            }
            Output::Failed(failed) => events.push(Event::Failed(failed.clone())),
            // A chat completion is one choice and has no record or media; text left empty adds
            // nothing.
            Output::Choice(_)
            | Output::Text(_)
            | Output::Reasoning(_)
            | Output::Job(_)
            | Output::Media { .. } => {}
        }
    }
    events
}

/// The one document of a response that does not stream, from every output of its request.
fn completion(fields: &Fields, outputs: &[Output]) -> http::Response {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<ChatCompletionMessageToolCall> = Vec::new();
    let mut prompt_token_ids = Vec::new();
    let mut prompt_logprobs = None;
    let mut token_ids = Vec::new();
    let mut positions: Option<Vec<Vec<Logprob>>> = None;
    let mut finished = None;
    let mut usage = None;

    for output in outputs {
        match output {
            Output::Prompt {
                token_ids,
                logprobs,
                ..
            } => {
                prompt_token_ids.clone_from(token_ids);
                prompt_logprobs.clone_from(logprobs);
            }
            Output::Text(delta) => text.push_str(delta),
            Output::Reasoning(delta) => reasoning.push_str(delta),
            Output::ToolCall { id, name, .. } => calls.push(ChatCompletionMessageToolCall {
                id: id.clone(),
                kind: "function",
                function: Function {
                    name: name.clone(),
                    arguments: Some(String::new()),
                },
            }),
            Output::Arguments { index, text } => {
                if let Some(call) = usize::try_from(*index)
                    .ok()
                    .and_then(|index| calls.get_mut(index))
                    && let Some(arguments) = call.function.arguments.as_mut()
                {
                    arguments.push_str(text);
                }
            }
            Output::Tokens { ids, logprobs, .. } => {
                token_ids.extend_from_slice(ids);
                if let Some(logprobs) = logprobs {
                    positions
                        .get_or_insert_with(Vec::new)
                        .extend(logprobs.iter().cloned());
                }
            }
            Output::Finished {
                reason,
                stop,
                tool_calls,
                ..
            } => finished = Some((reason, stop, *tool_calls)),
            Output::Done(total) => usage = Some(total),
            Output::Failed(failed) => return failure(failed),
            Output::Choice(_) | Output::Job(_) | Output::Media { .. } => {}
        }
    }

    let (Some((reason, stop, tool_calls)), Some(usage)) = (finished, usage) else {
        return failure(&refusal(
            500,
            "server_error",
            "the chat completion ended before its terminal output",
        ));
    };

    // Token metadata covers every generated token: with reasoning hidden, a message that has
    // reasoning lists none of it rather than expose the reasoning's tokens.
    let shown = fields.include_reasoning || reasoning.is_empty();
    let logprobs = match (fields.logprobs && shown, positions) {
        (false, _) => None,
        (true, Some(positions)) => Some(content(&positions, fields)),
        (true, None) => {
            return failure(&refusal(
                500,
                "server_error",
                "the chat completion asked for logprobs and generation returned none",
            ));
        }
    };
    let prompt_logprobs = match (fields.prompt_logprobs, prompt_logprobs) {
        (false, _) => None,
        (true, Some(positions)) => Some(prompt_maps(&positions)),
        (true, None) => {
            return failure(&refusal(
                500,
                "server_error",
                "the chat completion asked for prompt_logprobs and generation returned none",
            ));
        }
    };

    let document = ChatCompletion {
        id: fields.id.clone(),
        object: "chat.completion",
        created: fields.created,
        model: fields.model.clone(),
        choices: vec![Choice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant",
                content: Some(text).filter(|text| !text.is_empty()),
                tool_calls: Some(calls).filter(|calls| !calls.is_empty()),
                reasoning: Some(reasoning)
                    .filter(|text| fields.include_reasoning && !text.is_empty()),
            },
            logprobs,
            finish_reason: Some(finish_reason(reason, tool_calls)),
            stop_reason: stop.as_ref().map(stop_reason),
            token_ids: (fields.return_token_ids && shown).then_some(token_ids),
        }],
        usage: Some(CompletionUsage::of(usage)),
        prompt_logprobs,
        prompt_token_ids: fields.return_token_ids.then_some(prompt_token_ids),
    };

    http::Response::new(200)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&document).unwrap_or_default())
}

/// The `finish_reason` of a choice that ended for `reason` (vLLM's name) after `tool_calls`
/// calls: a model that stopped after calling tools ends with `tool_calls`.
fn finish_reason(reason: &str, tool_calls: u32) -> &'static str {
    match reason {
        "stop" | "repetition" if tool_calls > 0 => "tool_calls",
        "stop" | "repetition" => "stop",
        "length" => "length",
        "abort" => "abort",
        "cache_capacity" => "cache_capacity",
        _ => "error",
    }
}

/// The `logprobs` of generated positions: each the sampled token (its first candidate) and the
/// first `top_logprobs` candidates, the sampled token first, as vLLM's chat response lists them.
fn content(positions: &[Vec<Logprob>], fields: &Fields) -> ChoiceLogprobs {
    let limit = usize::try_from(fields.top_logprobs).unwrap_or(usize::MAX);
    let content = positions
        .iter()
        .filter_map(|candidates| {
            let sampled = candidates.first()?;
            let text = sampled.token.clone();
            Some(ChatCompletionTokenLogprob {
                bytes: Some(text.as_bytes().to_vec()),
                token: text,
                logprob: sampled.logprob.max(UNLIKELY_LOGPROB),
                top_logprobs: candidates
                    .iter()
                    .take(limit)
                    .map(|candidate| {
                        let text = candidate.token.clone();
                        TopLogprob {
                            bytes: Some(text.as_bytes().to_vec()),
                            token: text,
                            logprob: candidate.logprob.max(UNLIKELY_LOGPROB),
                        }
                    })
                    .collect(),
            })
        })
        .collect();

    ChoiceLogprobs {
        content: Some(content),
    }
}

/// The `prompt_logprobs` of a document: `null` for the first prompt token, which nothing
/// precedes, then each scored position's candidates by token.
fn prompt_maps(positions: &[Vec<Logprob>]) -> Vec<Option<HashMap<String, f32>>> {
    std::iter::once(None)
        .chain(positions.iter().map(|candidates| {
            Some(
                candidates
                    .iter()
                    .map(|candidate| {
                        (
                            candidate.token.clone(),
                            candidate.logprob.max(UNLIKELY_LOGPROB),
                        )
                    })
                    .collect(),
            )
        }))
        .collect()
}

/// `chat.completion.chunk`.
#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_token_ids: Option<Vec<u32>>,
}

impl ChatCompletionChunk {
    fn new(fields: &Fields, choices: Vec<ChunkChoice>) -> Self {
        Self {
            id: fields.id.clone(),
            object: "chat.completion.chunk",
            created: fields.created,
            model: fields.model.clone(),
            choices,
            usage: None,
            prompt_token_ids: None,
        }
    }
}

/// One choice of a chunk.
#[derive(Default, Serialize)]
struct ChunkChoice {
    index: u32,
    delta: ChoiceDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<Vec<u32>>,
}

/// What a chunk adds to the message.
#[derive(Default, Serialize)]
struct ChoiceDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChoiceDeltaToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
}

impl ChoiceDelta {
    fn is_empty(&self) -> bool {
        self.content.is_none() && self.reasoning.is_none() && self.tool_calls.is_none()
    }

    /// `other` appended to this delta.
    fn extend(&mut self, other: Self) {
        let append = |slot: &mut Option<String>, text: Option<String>| {
            if let Some(text) = text {
                slot.get_or_insert_with(String::new).push_str(&text);
            }
        };
        append(&mut self.content, other.content);
        append(&mut self.reasoning, other.reasoning);
        if let Some(calls) = other.tool_calls {
            self.tool_calls.get_or_insert_with(Vec::new).extend(calls);
        }
    }
}

/// A tool call's part of a chunk.
#[derive(Serialize)]
struct ChoiceDeltaToolCall {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    function: ChoiceDeltaToolCallFunction,
}

impl ChoiceDeltaToolCall {
    /// The call `index` opening: its name and empty arguments, as OpenAI's first chunk of a call
    /// states them, so a client that concatenates `arguments` has a string to start from.
    fn opened(index: u32, id: &str, name: &str) -> Self {
        Self {
            index,
            id: Some(id.to_owned()),
            kind: Some("function"),
            function: ChoiceDeltaToolCallFunction {
                name: Some(name.to_owned()),
                arguments: Some(String::new()),
            },
        }
    }

    /// The arguments of call `index` gaining `text`.
    fn arguments(index: u32, text: &str) -> Self {
        Self {
            index,
            id: None,
            kind: None,
            function: ChoiceDeltaToolCallFunction {
                name: None,
                arguments: Some(text.to_owned()),
            },
        }
    }
}

#[derive(Serialize)]
struct ChoiceDeltaToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}

/// `chat.completion`.
#[derive(Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_logprobs: Option<Vec<Option<HashMap<String, f32>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_token_ids: Option<Vec<u32>>,
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: ChatCompletionMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<Vec<u32>>,
}

#[derive(Serialize)]
struct ChatCompletionMessage {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChatCompletionMessageToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
}

#[derive(Serialize)]
struct ChatCompletionMessageToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: Function,
}

#[derive(Serialize)]
struct Function {
    name: String,
    arguments: Option<String>,
}

#[derive(Serialize)]
struct ChoiceLogprobs {
    content: Option<Vec<ChatCompletionTokenLogprob>>,
}

#[derive(Serialize)]
struct ChatCompletionTokenLogprob {
    token: String,
    logprob: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    bytes: Option<Vec<u8>>,
    top_logprobs: Vec<TopLogprob>,
}

#[derive(Serialize)]
struct TopLogprob {
    token: String,
    logprob: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    bytes: Option<Vec<u8>>,
}

#[cfg(test)]
mod tests {
    use evoserve::handler::Usage;
    use evoserve::request::TokenBound;

    use super::*;

    fn chat_http_request(headers: Vec<(String, String)>, stream: bool) -> http::Request {
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        })
        .to_string()
        .into_bytes();
        http::Request::new("POST", "/v1/chat/completions", headers, body)
    }

    fn finished_outputs(text: &str) -> Vec<Output> {
        let usage = Usage {
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
        };
        vec![
            Output::Text(text.to_owned()),
            Output::Finished {
                reason: "stop".to_owned(),
                stop: None,
                tool_calls: 0,
                usage: usage.clone(),
            },
            Output::Done(usage),
        ]
    }

    /// Responds to one step of `request` as the base does: the request holds the state its last
    /// response kept, and keeps the one this response states.
    fn step(request: &mut Request, outputs: &[Output]) -> Response {
        let response = ChatCompletions.respond(request, outputs);
        request.keep(response.state.clone());
        response
    }

    fn http_json_body(wire: &[u8]) -> Value {
        let split = wire
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response separator");
        serde_json::from_slice(&wire[split + 4..]).expect("JSON response body")
    }

    #[test]
    fn missing_or_empty_request_id_generates_unique_non_empty_completion_ids() {
        let served = vec!["qwen3-test".to_owned()];

        let req1 = ChatCompletions
            .accept_http_with(
                &chat_http_request(Vec::new(), false),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept without x-request-id");
        let req2 = ChatCompletions
            .accept_http_with(
                &chat_http_request(vec![("x-request-id".to_owned(), "   ".to_owned())], false),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept with blank x-request-id");

        let body1 = http_json_body(&ChatCompletions.respond(&req1, &finished_outputs("one")).bytes);
        let body2 = http_json_body(&ChatCompletions.respond(&req2, &finished_outputs("two")).bytes);

        let id1 = body1["id"].as_str().expect("string completion id");
        let id2 = body2["id"].as_str().expect("string completion id");
        assert!(
            id1.starts_with("chatcmpl-") && id1.len() > "chatcmpl-".len(),
            "{id1}"
        );
        assert!(
            id2.starts_with("chatcmpl-") && id2.len() > "chatcmpl-".len(),
            "{id2}"
        );
        assert_ne!(id1, id2, "consecutive generated IDs must be unique");
    }

    #[test]
    fn explicit_request_id_is_preserved_in_document_and_stream_chunks() {
        let served = vec!["qwen3-test".to_owned()];
        let headers = vec![("x-request-id".to_owned(), "req-42".to_owned())];

        let doc_req = ChatCompletions
            .accept_http_with(
                &chat_http_request(headers.clone(), false),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept document");
        let doc_resp = ChatCompletions.respond(&doc_req, &finished_outputs("ok"));
        assert!(doc_resp.finished);
        let doc_body = http_json_body(&doc_resp.bytes);
        assert_eq!(doc_body["id"], "chatcmpl-req-42");

        let stream_req = ChatCompletions
            .accept_http_with(
                &chat_http_request(headers, true),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept stream");
        let chunk_resp = ChatCompletions.respond(&stream_req, &finished_outputs("ok"));
        assert!(chunk_resp.finished);
        let chunk_text = String::from_utf8(chunk_resp.bytes).expect("UTF-8 SSE stream");
        assert!(
            chunk_text.contains("\"id\":\"chatcmpl-req-42\""),
            "streamed chunks must carry completion id: {chunk_text}"
        );
    }

    #[test]
    fn stop_string_holds_partial_prefix_and_finishes_stream_when_matched() {
        let served = vec!["qwen3-test".to_owned()];
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stop": ["END"],
        })
        .to_string()
        .into_bytes();
        let mut req = ChatCompletions
            .accept_http_with(
                &http::Request::new("POST", "/v1/chat/completions", Vec::new(), body),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept stop stream");
        assert!(req.is_streamed());

        let head = step(&mut req, &[]);
        assert!(!head.finished);

        // Partial prefix "EN" is held back while "hel" is emitted.
        let step1 = step(
            &mut req,
            &[
                Output::Prompt {
                    token_ids: vec![1, 2],
                    logprobs: None,
                    echo: None,
                    prompt_tokens: 2,
                    cached_tokens: 1,
                },
                Output::Text("helEN".to_owned()),
                Output::Tokens {
                    ids: vec![10, 11],
                    logprobs: None,
                    reasoning: false,
                    offset: 0,
                },
            ],
        );
        assert!(!step1.finished);
        let s1 = String::from_utf8(step1.bytes).unwrap();
        assert!(s1.contains("\"content\":\"hel\""), "{s1}");
        assert!(!s1.contains("EN"), "{s1}");

        // Completing "D!" matches "END" and ends the stream immediately.
        let step2 = step(
            &mut req,
            &[
                Output::Text("D!".to_owned()),
                Output::Tokens {
                    ids: vec![12],
                    logprobs: None,
                    reasoning: false,
                    offset: 0,
                },
            ],
        );
        assert!(step2.finished);
        let s2 = String::from_utf8(step2.bytes).unwrap();
        assert!(s2.contains("\"finish_reason\":\"stop\""), "{s2}");
        assert!(s2.contains("\"stop_reason\":\"END\""), "{s2}");
        assert!(s2.contains("data: [DONE]"), "{s2}");
        assert!(
            !s2.contains("\"content\":"),
            "stop string excluded from content delta by default: {s2}"
        );
    }

    /// Each request's stop state is its own, whatever identifier its client states: two
    /// requests that state one `x-request-id` answer each with its own text, and a request's
    /// steps continue from what its own earlier steps kept.
    #[test]
    fn requests_of_one_request_id_keep_their_own_stop_state() {
        let served = vec!["qwen3-test".to_owned()];
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["ZZZ"],
        })
        .to_string()
        .into_bytes();
        let headers = vec![("x-request-id".to_owned(), "shared".to_owned())];
        let request = |now_ns| {
            ChatCompletions
                .accept_http_with(
                    &http::Request::new(
                        "POST",
                        "/v1/chat/completions",
                        headers.clone(),
                        body.clone(),
                    ),
                    &served,
                    now_ns,
                )
                .expect("accept")
        };
        let mut first = request(1_700_000_000_000_000_000);
        let mut second = request(1_700_000_000_000_000_001);

        let pending = step(&mut first, &[Output::Text("first's ".to_owned())]);
        assert!(!pending.finished);
        assert!(pending.bytes.is_empty(), "a document waits for its end");

        let done = step(&mut second, &finished_outputs("second's"));
        assert!(done.finished);
        let document = http_json_body(&done.bytes);
        assert_eq!(document["choices"][0]["message"]["content"], "second's");

        let done = step(&mut first, &finished_outputs("end"));
        assert!(done.finished);
        let document = http_json_body(&done.bytes);
        assert_eq!(document["id"], "chatcmpl-shared");
        assert_eq!(document["choices"][0]["message"]["content"], "first's end");
    }

    /// A stop string the steps' texts complete together ends the document at it: the text
    /// before it, `stop` as the reason and the string as the stop.
    #[test]
    fn a_stop_string_across_steps_ends_the_document_before_it() {
        let served = vec!["qwen3-test".to_owned()];
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"],
        })
        .to_string()
        .into_bytes();
        let mut req = ChatCompletions
            .accept_http_with(
                &http::Request::new("POST", "/v1/chat/completions", Vec::new(), body),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");
        let tokens = |ids: Vec<u32>| Output::Tokens {
            ids,
            logprobs: None,
            reasoning: false,
            offset: 0,
        };

        let first = step(
            &mut req,
            &[Output::Text("hello EN".to_owned()), tokens(vec![1, 2])],
        );
        assert!(!first.finished);

        let done = step(
            &mut req,
            &[Output::Text("D world".to_owned()), tokens(vec![3, 4])],
        );
        assert!(done.finished);
        let document = http_json_body(&done.bytes);
        let choice = &document["choices"][0];
        assert_eq!(choice["message"]["content"], "hello ");
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["stop_reason"], "END");
        assert_eq!(document["usage"]["completion_tokens"], 4);
    }

    /// The checkpoint's `max_new_tokens` reaches the base as the default bound of a request
    /// whose client states none, never as a bound the client stated; its sampling defaults fill
    /// what the client leaves out.
    #[test]
    fn generation_max_new_tokens_is_stated_as_the_default_bound() {
        let served = vec!["qwen3-test".to_owned()];
        let defaults = br#"{"temperature": 0.6, "max_new_tokens": 512}"#;
        let body_of = |body: Value| {
            let request = ChatCompletions
                .accept_http_with_defaults(
                    &http::Request::new(
                        "POST",
                        "/v1/chat/completions",
                        Vec::new(),
                        body.to_string().into_bytes(),
                    ),
                    &served,
                    defaults,
                    1_700_000_000_000_000_000,
                )
                .expect("accept");
            let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
                panic!("a generation");
            };
            generate.params.clone()
        };
        let messages = serde_json::json!([{"role": "user", "content": "hi"}]);

        let unbounded = body_of(serde_json::json!({"model": "qwen3-test", "messages": messages}));
        assert_eq!(unbounded.max_tokens, TokenBound::Room { cap: Some(512) });
        assert_eq!(unbounded.temperature, 0.6);

        let bounded = body_of(serde_json::json!({
            "model": "qwen3-test",
            "messages": messages,
            "max_tokens": 8,
            "temperature": 0.2,
        }));
        assert_eq!(bounded.max_tokens, TokenBound::Stated(8));
        assert_eq!(bounded.temperature, 0.2);
    }

    /// A step whose request holds a state this handler cannot read fails the response rather
    /// than continue from it.
    #[test]
    fn a_state_that_does_not_decode_fails_the_response() {
        let served = vec!["qwen3-test".to_owned()];
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"],
        })
        .to_string()
        .into_bytes();
        let mut req = ChatCompletions
            .accept_http_with(
                &http::Request::new("POST", "/v1/chat/completions", Vec::new(), body),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");
        req.keep(vec![0xff; 3]);

        let response = step(&mut req, &[Output::Text("hello".to_owned())]);
        assert!(response.finished);
        let text = String::from_utf8(response.bytes).expect("UTF-8 response");
        assert!(text.starts_with("HTTP/1.1 500 "), "{text}");
        assert!(text.contains("protocol state"), "{text}");
    }

    #[test]
    fn response_fields_that_do_not_decode_fail_the_response() {
        let request = Request::generate(evoserve::request::Generate::new(
            Vec::new(),
            evoserve::request::SamplingParams::default(),
        ))
        .with_extra(FIELDS, "not the fields");

        let response = ChatCompletions.respond(&request, &[Output::Text("hello".to_owned())]);
        assert!(response.finished);
        let text = String::from_utf8(response.bytes).expect("UTF-8 response");
        assert!(text.starts_with("HTTP/1.1 500 "), "{text}");
        assert!(text.contains("response fields"), "{text}");
    }
}
