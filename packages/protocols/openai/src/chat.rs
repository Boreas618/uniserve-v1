//! `POST /v1/chat/completions`: OpenAI's chat completion, streamed as server-sent events or
//! responded as one document.
//!
//! `accept` reads what the response needs of the request (its model, the response fields it
//! asks for) and states the request to the base as it came, in OpenAI's chat completion schema,
//! which the base parses, renders with the model's processor and computes. `respond` writes the
//! outputs: one step's at a time as `chat.completion.chunk` events, or every output at once as
//! one `chat.completion`.
//!
//! A step's outputs are its text, reasoning and tool-call deltas, then its tokens. With
//! logprobs or token identifiers asked for, a step's deltas and its tokens' metadata are one
//! chunk; otherwise each delta is a chunk. With reasoning hidden (`include_reasoning: false`),
//! the metadata of a step whose tokens belong to the reasoning is left out with the reasoning,
//! and a document with reasoning carries no token metadata at all.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use uniserve::handler::{Failure, Handler, Logprob, Output, Stop, Usage, http, models};
use uniserve::request::Request;
#[cfg(target_arch = "wasm32")]
use uniserve::time::Instant;

use crate::error::{document, failure, refusal};

/// Monotonic per-instance sequence mixed with the wall-clock timestamp so generated completion IDs
/// stay unique even when multiple requests arrive within the same nanosecond.
static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_nanos() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        Instant::now().as_nanos()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
    }
}

/// Builds the OpenAI `chatcmpl-...` identifier from a non-empty `x-request-id` header or, when
/// absent/empty, generates a unique non-empty wasm32-safe identifier.
fn completion_id(header: Option<&str>, now_ns: u64) -> String {
    if let Some(req_id) = header.map(str::trim).filter(|id| !id.is_empty()) {
        return format!("chatcmpl-{req_id}");
    }
    let seq = COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{now_ns:016x}{seq:08x}")
}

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
    /// Whether a streamed response ends with a usage chunk.
    include_usage: bool,
    /// Whether generated-token logprobs are listed, and how many candidates of a position.
    logprobs: bool,
    top_logprobs: u32,
    /// Whether prompt logprobs are listed (a document only).
    prompt_logprobs: bool,
    /// Whether the message's reasoning is shown.
    include_reasoning: bool,
    /// Whether token identifiers are listed, and whether a token is written as its identifier.
    return_token_ids: bool,
    return_tokens_as_token_ids: bool,
}

impl Fields {
    /// The fields of the chat completion request `body`, named `id`, created at `created`.
    fn of(body: &Value, id: String, created: u64) -> Self {
        let flag = |name: &str| body.get(name).and_then(Value::as_bool);

        Self {
            id,
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            created,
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
            return_tokens_as_token_ids: flag("return_tokens_as_token_ids").unwrap_or(false),
        }
    }

    /// The fields `request` was accepted with.
    fn read(request: &Request) -> Self {
        request
            .extra(FIELDS)
            .and_then(|fields| serde_json::from_str(&fields).ok())
            .unwrap_or_default()
    }
}

impl ChatCompletions {
    /// Parses one HTTP request into a chat completion [`Request`] or immediate HTTP refusal.
    pub fn accept_http(&self, http: &http::Request) -> Result<Request, http::Response> {
        let served = models();
        self.accept_http_with(http, &served, now_nanos())
    }

    fn accept_http_with(
        &self,
        http: &http::Request,
        served_models: &[String],
        now_ns: u64,
    ) -> Result<Request, http::Response> {
        if http.method() != "POST" {
            return Err(failure(&refusal(
                405,
                "method_not_allowed",
                format!("{} {} is not served", http.method(), http.path()),
            )));
        }

        // A body that is not JSON is refused here; one that is JSON but not a chat completion
        // request is refused by the base, which parses the schema.
        let body: Value = serde_json::from_slice(http.body()).map_err(|error| {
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

        let id = completion_id(http.header("x-request-id"), now_ns);
        let created = now_ns / 1_000_000_000;
        let fields = Fields::of(&body, id, created);
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

        let request = Request::chat(http.body().to_vec())
            .with_extra(FIELDS, serde_json::to_string(&fields).unwrap_or_default());
        Ok(if stream { request.streamed() } else { request })
    }

    /// Formats `outputs` for `request` as an HTTP response (head/chunk for streamed, full document
    /// otherwise).
    pub fn respond_http(&self, request: &Request, outputs: &[Output]) -> http::Response {
        let fields = Fields::read(request);

        if !request.is_streamed() {
            return completion(&fields, outputs);
        }

        // A streamed response's head goes out before any output.
        if outputs.is_empty() {
            return http::Response::new(200)
                .header("content-type", "text/event-stream")
                .header("cache-control", "no-cache")
                .header("connection", "keep-alive");
        }

        let mut body = Vec::new();
        for chunk in chunks(&fields, outputs) {
            match chunk {
                Event::Chunk(chunk) => {
                    event(&mut body, &serde_json::to_vec(&chunk).unwrap_or_default())
                }
                Event::Failed(failed) => {
                    event(&mut body, &document(&failed));
                    body.extend_from_slice(b"data: [DONE]\n\n");
                }
                Event::Done => body.extend_from_slice(b"data: [DONE]\n\n"),
            }
        }
        http::Response::new(200).body(body)
    }
}

impl Handler for ChatCompletions {
    fn accept(&self, bytes: &[u8]) -> uniserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let request = match self.accept_http(&http) {
            Ok(request) => request,
            Err(response) => Request::reply(response.to_http1_bytes()),
        };
        Ok(Some((consumed, request)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> Vec<u8> {
        if let Some(uniserve::request::Action::Reply(bytes)) = request.action() {
            return bytes.clone();
        }
        let response = self.respond_http(request, outputs);
        if !request.is_streamed() {
            return response.to_http1_bytes();
        }
        if outputs.is_empty() {
            return response.to_http1_stream_head();
        }
        let mut wire = http::encode_chunk(response.bytes());
        let done = outputs
            .iter()
            .any(|output| matches!(output, Output::Finished { .. } | Output::Failed(_)));
        if done {
            wire.extend_from_slice(http::FINAL_CHUNK);
        }
        wire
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

/// Appends `payload` as a server-sent `data:` event. A JSON payload holds no raw line break,
/// but one is escaped all the same, so a payload is always one event.
fn event(body: &mut Vec<u8>, payload: &[u8]) {
    body.extend_from_slice(b"data: ");
    for &byte in payload {
        match byte {
            b'\n' => body.extend_from_slice(b"\\n"),
            b'\r' => body.extend_from_slice(b"\\r"),
            other => body.push(other),
        }
    }
    body.extend_from_slice(b"\n\n");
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
                usage,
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
                if fields.include_usage {
                    let mut chunk = ChatCompletionChunk::new(fields, Vec::new());
                    chunk.usage = Some(CompletionUsage::of(usage));
                    events.push(Event::Chunk(chunk));
                }
                events.push(Event::Done);
            }
            Output::Failed(failed) => events.push(Event::Failed(failed.clone())),
            // A chat completion has no record or media; text left empty adds nothing.
            Output::Text(_) | Output::Reasoning(_) | Output::Job(_) | Output::Media { .. } => {}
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

    for output in outputs {
        match output {
            Output::Prompt {
                token_ids,
                logprobs,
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
                usage,
            } => finished = Some((reason, stop, *tool_calls, usage)),
            Output::Failed(failed) => return failure(failed),
            Output::Job(_) | Output::Media { .. } => {}
        }
    }

    let Some((reason, stop, tool_calls, usage)) = finished else {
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
        (true, Some(positions)) => Some(prompt_maps(&positions, fields)),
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

/// The `stop_reason` of a choice: the stop token's identifier or the stop string.
fn stop_reason(stop: &Stop) -> Value {
    match stop {
        Stop::Token(id) => Value::from(*id),
        Stop::Text(text) => Value::from(text.clone()),
    }
}

/// The log probability a response states for a token too unlikely to state: JSON has no
/// `-inf`, and OpenAI's chat completions document `-9999.0` for a very unlikely token.
const UNLIKELY_LOGPROB: f32 = -9999.0;

/// A token as a logprob lists it: its text, or `token_id:<id>` when the request asks.
fn token(candidate: &Logprob, fields: &Fields) -> String {
    if fields.return_tokens_as_token_ids {
        format!("token_id:{}", candidate.token_id)
    } else {
        candidate.token.clone()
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
            let text = token(sampled, fields);
            Some(ChatCompletionTokenLogprob {
                bytes: Some(text.as_bytes().to_vec()),
                token: text,
                logprob: sampled.logprob.max(UNLIKELY_LOGPROB),
                top_logprobs: candidates
                    .iter()
                    .take(limit)
                    .map(|candidate| {
                        let text = token(candidate, fields);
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
fn prompt_maps(positions: &[Vec<Logprob>], fields: &Fields) -> Vec<Option<HashMap<String, f32>>> {
    std::iter::once(None)
        .chain(positions.iter().map(|candidates| {
            Some(
                candidates
                    .iter()
                    .map(|candidate| {
                        (
                            token(candidate, fields),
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

/// OpenAI's `usage`.
#[derive(Serialize)]
struct CompletionUsage {
    prompt_tokens: u32,
    total_tokens: u32,
    completion_tokens: u32,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: u32,
}

impl CompletionUsage {
    fn of(usage: &Usage) -> Self {
        Self {
            prompt_tokens: usage.prompt_tokens,
            // The sum of two counts can exceed a `u32`.
            total_tokens: usage.prompt_tokens.saturating_add(usage.completion_tokens),
            completion_tokens: usage.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: usage.cached_tokens,
            },
        }
    }
}

#[cfg(test)]
mod tests {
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
        vec![
            Output::Text(text.to_owned()),
            Output::Finished {
                reason: "stop".to_owned(),
                stop: None,
                tool_calls: 0,
                usage: Usage {
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                },
            },
        ]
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
            .accept_http_with(&chat_http_request(Vec::new(), false), &served, 1_700_000_000_000_000_000)
            .expect("accept without x-request-id");
        let req2 = ChatCompletions
            .accept_http_with(
                &chat_http_request(vec![("x-request-id".to_owned(), "   ".to_owned())], false),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept with blank x-request-id");

        let body1 = http_json_body(&ChatCompletions.respond(&req1, &finished_outputs("one")));
        let body2 = http_json_body(&ChatCompletions.respond(&req2, &finished_outputs("two")));

        let id1 = body1["id"].as_str().expect("string completion id");
        let id2 = body2["id"].as_str().expect("string completion id");
        assert!(id1.starts_with("chatcmpl-") && id1.len() > "chatcmpl-".len(), "{id1}");
        assert!(id2.starts_with("chatcmpl-") && id2.len() > "chatcmpl-".len(), "{id2}");
        assert_ne!(id1, id2, "consecutive generated IDs must be unique");
    }

    #[test]
    fn explicit_request_id_is_preserved_in_document_and_stream_chunks() {
        let served = vec!["qwen3-test".to_owned()];
        let headers = vec![("x-request-id".to_owned(), "req-42".to_owned())];

        let doc_req = ChatCompletions
            .accept_http_with(&chat_http_request(headers.clone(), false), &served, 1_700_000_000_000_000_000)
            .expect("accept document");
        let doc_body = http_json_body(&ChatCompletions.respond(&doc_req, &finished_outputs("ok")));
        assert_eq!(doc_body["id"], "chatcmpl-req-42");

        let stream_req = ChatCompletions
            .accept_http_with(&chat_http_request(headers, true), &served, 1_700_000_000_000_000_000)
            .expect("accept stream");
        let chunk_wire = ChatCompletions.respond(&stream_req, &finished_outputs("ok"));
        let chunk_text = String::from_utf8(chunk_wire).expect("UTF-8 SSE stream");
        assert!(
            chunk_text.contains("\"id\":\"chatcmpl-req-42\""),
            "streamed chunks must carry completion id: {chunk_text}"
        );
    }
}
