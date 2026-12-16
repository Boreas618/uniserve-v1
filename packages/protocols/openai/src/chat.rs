//! `POST /v1/chat/completions`: OpenAI's chat completion, streamed as server-sent events or
//! responded as one document.
//!
//! `accept` reads what the response needs of the request (its model, the response fields it
//! asks for) and translates OpenAI's chat completion schema into the base's typed generation
//! ([`Generate`](hlse::request::Generate)): its conversation, which the base renders with
//! the model's processor, tokenizes and computes, and its sampling parameters. `respond` writes the
//! outputs: one step's at a time as `chat.completion.chunk` events, or every output at once as
//! one `chat.completion`.
//!
//! A step's outputs are its text, reasoning and tool-call deltas, then its tokens. With
//! logprobs or token identifiers asked for, a step's deltas and its tokens' metadata are one
//! chunk; otherwise each delta is a chunk. With reasoning hidden (`include_reasoning: false`),
//! the metadata of a step whose tokens belong to the reasoning is left out with the reasoning,
//! and a document with reasoning carries no token metadata at all.

use std::collections::{BTreeMap, HashMap};

use hlse::handler::{Failure, Handler, Logprob, Output, Response, generation_config, http, models};
use hlse::request::{Generate, Request};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{failure, refusal};
use crate::generate;
use crate::response::{
    CompletionUsage, DONE, UNLIKELY_LOGPROB, accept_http_bytes, json_response, now_nanos,
    parse_post_json, resolve_response_id, sse_failure, sse_json, stated_response_id, stop_reason,
};
use crate::stop::{self, GenerationFields, StopCriteria, merge_generation_defaults};

/// The chat completion endpoint.
pub struct ChatCompletions;

/// What a response states of its request, read once when the request is accepted.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Fields {
    /// The response's identifier, `chatcmpl-` and the request's (empty until resolved from the
    /// host-assigned [`hlse::request::RequestId`] when the client stated none).
    #[serde(default)]
    id: String,
    /// The model the request named, which the response names back.
    model: String,
    /// When the response was created, in seconds since the UNIX epoch; every chunk repeats it.
    created: u64,
    /// Exact nanosecond creation timestamp used to format fallback response IDs without global
    /// mutable sequence state.
    #[serde(default)]
    created_ns: u64,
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
    /// Number of choices (`n`), at least 1.
    #[serde(default = "default_one")]
    n: u32,
    /// Whether multiple tool calls may be returned in one turn (`parallel_tool_calls`).
    #[serde(default = "default_true")]
    parallel_tool_calls: bool,
    /// Protocol-level stop criteria (`stop`, `stop_token_ids`, `include_stop_str_in_output`,
    /// `min_tokens`).
    #[serde(default)]
    stop: StopCriteria,
}

fn default_one() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

impl Fields {
    /// The fields of the validated chat completion request `body` / `generate`, named `id`,
    /// created at `created_ns`.
    fn of(
        body: &Value,
        generate: &Generate,
        id: String,
        created_ns: u64,
        stream: bool,
        stop: StopCriteria,
    ) -> Self {
        let flag = |name: &str| body.get(name).and_then(Value::as_bool);

        Self {
            id,
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            created: created_ns / 1_000_000_000,
            created_ns,
            stream,
            include_usage: body
                .pointer("/stream_options/include_usage")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            logprobs: generate.params.logprobs.is_some(),
            top_logprobs: generate.params.logprobs.unwrap_or(0),
            prompt_logprobs: generate.params.prompt_logprobs.is_some(),
            include_reasoning: flag("include_reasoning").unwrap_or(true),
            return_token_ids: generate.return_token_ids,
            n: generate.params.n.max(1),
            parallel_tool_calls: flag("parallel_tool_calls").unwrap_or(true),
            stop,
        }
    }
}

impl GenerationFields for Fields {
    const PRESERVE_CHOICE: bool = true;

    fn stream(&self) -> bool {
        self.stream
    }

    fn stop(&self) -> &StopCriteria {
        &self.stop
    }

    fn total_choices(&self) -> u32 {
        self.n.max(1)
    }

    fn resolve_id(&mut self, request_id: u64) {
        resolve_response_id("chatcmpl", &mut self.id, self.created_ns, request_id);
    }

    fn completion(&self, outputs: &[Output]) -> http::Response {
        completion(self, outputs)
    }

    fn render_sse(&self, outputs: &[Output]) -> Vec<u8> {
        render_sse(self, outputs)
    }
}

/// Renders one step's chat outputs into an SSE payload body.
fn render_sse(fields: &Fields, outputs: &[Output]) -> Vec<u8> {
    let mut body = Vec::new();
    for chunk in chunks(fields, outputs) {
        match chunk {
            Event::Chunk(chunk) => sse_json(&mut body, &chunk),
            Event::Failed(failed) => sse_failure(&mut body, &failed),
            Event::Done => body.extend_from_slice(DONE),
        }
    }
    body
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
        // A body that is not JSON, or not a chat completion request, is refused here; a request
        // the model cannot compute (its context, its vocabulary, the candidates its workers
        // compute) is refused by the base.
        let mut body = parse_post_json(http, served_models)?;

        let stop = StopCriteria::parse(&body)?;
        merge_generation_defaults(&mut body, generation_defaults, true);

        let id = stated_response_id(
            "chatcmpl",
            &[
                http.header("x-request-id"),
                body.get("request_id").and_then(Value::as_str),
            ],
        );
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let incremental = stream || stop.is_active();
        let generate = generate::chat(&body).map_err(|refused| failure(&refused))?;
        let fields = Fields::of(&body, &generate, id, now_ns, stream, stop);
        stop::accept_generate(generate, &fields, incremental)
    }
}

impl Handler for ChatCompletions {
    fn declare(&self) -> hlse::handler::Declaration {
        crate::api_declaration()
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        accept_http_bytes(bytes, |http| self.accept_http(http))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> Response {
        stop::respond::<Fields>(request, outputs)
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

/// Maps a delta-producing output (`Text`, `Reasoning`, `ToolCall`, `Arguments`) into a
/// [`ChoiceDelta`], returning `None` for empty or hidden outputs.
fn delta_of(
    output: &Output,
    include_reasoning: bool,
    parallel_tool_calls: bool,
) -> Option<ChoiceDelta> {
    match output {
        Output::Text(text) if !text.is_empty() => Some(ChoiceDelta {
            content: Some(text.clone()),
            ..ChoiceDelta::default()
        }),
        Output::Reasoning(text) if include_reasoning && !text.is_empty() => Some(ChoiceDelta {
            reasoning: Some(text.clone()),
            ..ChoiceDelta::default()
        }),
        Output::ToolCall { index, id, name } if parallel_tool_calls || *index == 0 => {
            Some(ChoiceDelta {
                tool_calls: Some(vec![ChoiceDeltaToolCall::opened(*index, id, name)]),
                ..ChoiceDelta::default()
            })
        }
        Output::Arguments { index, text } if parallel_tool_calls || *index == 0 => {
            Some(ChoiceDelta {
                tool_calls: Some(vec![ChoiceDeltaToolCall::arguments(*index, text)]),
                ..ChoiceDelta::default()
            })
        }
        _ => None,
    }
}

/// Builds a token-metadata SSE chunk for `Output::Tokens`, merging any pending step deltas when
/// `merged` is enabled.
fn tokens_chunk(
    fields: &Fields,
    choice_index: u32,
    merged: bool,
    pending: &mut ChoiceDelta,
    ids: &[u32],
    logprobs: Option<&[Vec<Logprob>]>,
    reasoning: bool,
) -> Option<ChatCompletionChunk> {
    // The metadata of hidden reasoning is hidden with it.
    let shown = fields.include_reasoning || !reasoning;
    let logprobs = logprobs
        .filter(|_| shown && fields.logprobs)
        .map(|positions| content(positions, fields));
    let token_ids = (shown && fields.return_token_ids && !ids.is_empty()).then(|| ids.to_vec());

    if merged {
        let delta = std::mem::take(pending);
        if delta.is_empty() && logprobs.is_none() && token_ids.is_none() {
            return None;
        }
        return Some(ChatCompletionChunk::new(
            fields,
            vec![ChunkChoice {
                index: choice_index,
                delta,
                logprobs,
                token_ids,
                ..ChunkChoice::default()
            }],
        ));
    }

    logprobs.map(|logprobs| {
        ChatCompletionChunk::new(
            fields,
            vec![ChunkChoice {
                index: choice_index,
                logprobs: Some(logprobs),
                ..ChunkChoice::default()
            }],
        )
    })
}

/// The chunks one step's `outputs` make.
fn chunks(fields: &Fields, outputs: &[Output]) -> Vec<Event> {
    // With token metadata asked for, a step's deltas wait for its tokens, so one chunk carries
    // both.
    let merged = fields.logprobs || fields.return_token_ids;
    let mut current_choice: u32 = 0;
    let mut pending: BTreeMap<u32, ChoiceDelta> = BTreeMap::new();
    let mut events = Vec::new();

    let emit = |events: &mut Vec<Event>, index: u32, delta: ChoiceDelta| {
        events.push(Event::Chunk(ChatCompletionChunk::new(
            fields,
            vec![ChunkChoice {
                index,
                delta,
                ..ChunkChoice::default()
            }],
        )));
    };

    for output in outputs {
        if let Some(delta) = delta_of(output, fields.include_reasoning, fields.parallel_tool_calls)
        {
            if merged {
                pending.entry(current_choice).or_default().extend(delta);
            } else {
                emit(&mut events, current_choice, delta);
            }
            continue;
        }
        match output {
            Output::Choice(idx) => {
                current_choice = *idx;
            }
            Output::Prompt { token_ids, .. } => {
                let mut chunk = ChatCompletionChunk::new(
                    fields,
                    vec![ChunkChoice {
                        index: current_choice,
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
            Output::Tokens {
                ids,
                logprobs,
                reasoning,
                ..
            } => {
                let entry = pending.entry(current_choice).or_default();
                if let Some(chunk) = tokens_chunk(
                    fields,
                    current_choice,
                    merged,
                    entry,
                    ids,
                    logprobs.as_deref(),
                    *reasoning,
                ) {
                    events.push(Event::Chunk(chunk));
                }
            }
            Output::Finished {
                reason,
                stop,
                tool_calls,
                ..
            } => {
                // What the end flushed after the last tokens goes before the finish.
                let delta = pending.remove(&current_choice).unwrap_or_default();
                if !delta.is_empty() {
                    emit(&mut events, current_choice, delta);
                }
                let effective_calls = if fields.parallel_tool_calls {
                    *tool_calls
                } else {
                    (*tool_calls).min(1)
                };
                events.push(Event::Chunk(ChatCompletionChunk::new(
                    fields,
                    vec![ChunkChoice {
                        index: current_choice,
                        finish_reason: Some(finish_reason(reason, effective_calls)),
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
            Output::Text(_)
            | Output::Reasoning(_)
            | Output::ToolCall { .. }
            | Output::Arguments { .. }
            | Output::Job(_)
            | Output::Media { .. }
            | Output::Idle => {}
        }
    }
    events
}

/// Accumulated fields of one choice in a non-streaming chat completion.
#[derive(Default)]
struct GatheredChoice<'a> {
    text: String,
    reasoning: String,
    calls: Vec<ChatCompletionMessageToolCall>,
    token_ids: Vec<u32>,
    positions: Option<Vec<Vec<Logprob>>>,
    saw_hidden_reasoning_tokens: bool,
    finished: Option<(&'a str, &'a Option<hlse::handler::Stop>, u32)>,
}

/// Accumulated non-streaming chat completion across all `n` choices.
#[derive(Default)]
struct GatheredChat<'a> {
    choices: BTreeMap<u32, GatheredChoice<'a>>,
    prompt_token_ids: Vec<u32>,
    prompt_logprobs: Option<Vec<Vec<Logprob>>>,
    usage: Option<&'a hlse::handler::Usage>,
}

impl<'a> GatheredChat<'a> {
    fn collect(outputs: &'a [Output], fields: &Fields) -> Result<Self, &'a Failure> {
        let mut g = Self::default();
        let mut current: u32 = 0;
        for output in outputs {
            match output {
                Output::Choice(idx) => current = *idx,
                Output::Prompt {
                    token_ids,
                    logprobs,
                    ..
                } => {
                    if g.prompt_token_ids.is_empty() {
                        g.prompt_token_ids.clone_from(token_ids);
                    }
                    if g.prompt_logprobs.is_none() {
                        g.prompt_logprobs.clone_from(logprobs);
                    }
                    g.choices.entry(current).or_default();
                }
                Output::Text(delta) => g.choices.entry(current).or_default().text.push_str(delta),
                Output::Reasoning(delta) => g
                    .choices
                    .entry(current)
                    .or_default()
                    .reasoning
                    .push_str(delta),
                Output::ToolCall { index, id, name } => {
                    if fields.parallel_tool_calls || *index == 0 {
                        g.choices.entry(current).or_default().calls.push(
                            ChatCompletionMessageToolCall {
                                id: id.clone(),
                                kind: "function",
                                function: Function {
                                    name: name.clone(),
                                    arguments: Some(String::new()),
                                },
                            },
                        );
                    }
                }
                Output::Arguments { index, text } => {
                    if (fields.parallel_tool_calls || *index == 0)
                        && let Some(choice) = g.choices.get_mut(&current)
                        && let Some(call) = usize::try_from(*index)
                            .ok()
                            .and_then(|idx| choice.calls.get_mut(idx))
                        && let Some(arguments) = call.function.arguments.as_mut()
                    {
                        arguments.push_str(text);
                    }
                }
                Output::Tokens {
                    ids,
                    logprobs,
                    reasoning,
                    ..
                } => {
                    let choice = g.choices.entry(current).or_default();
                    if fields.include_reasoning || !*reasoning {
                        choice.token_ids.extend_from_slice(ids);
                        if let Some(logprobs) = logprobs {
                            choice
                                .positions
                                .get_or_insert_with(Vec::new)
                                .extend(logprobs.iter().cloned());
                        }
                    } else {
                        choice.saw_hidden_reasoning_tokens = true;
                    }
                }
                Output::Finished {
                    reason,
                    stop,
                    tool_calls,
                    ..
                } => {
                    let effective = if fields.parallel_tool_calls {
                        *tool_calls
                    } else {
                        (*tool_calls).min(1)
                    };
                    g.choices.entry(current).or_default().finished =
                        Some((reason, stop, effective));
                }
                Output::Done(total) => g.usage = Some(total),
                Output::Failed(failed) => return Err(failed),
                Output::Job(_) | Output::Media { .. } | Output::Idle => {}
            }
        }
        Ok(g)
    }
}

/// The one document of a response that does not stream, from every output of its request.
fn completion(fields: &Fields, outputs: &[Output]) -> http::Response {
    let g = match GatheredChat::collect(outputs, fields) {
        Ok(gathered) => gathered,
        Err(failed) => return failure(failed),
    };

    let Some(usage) = g.usage else {
        return failure(&refusal(
            500,
            "server_error",
            "the chat completion ended before its terminal output",
        ));
    };
    if g.choices.is_empty() {
        return failure(&refusal(
            500,
            "server_error",
            "the chat completion ended before its terminal output",
        ));
    }

    let prompt_logprobs = match (fields.prompt_logprobs, g.prompt_logprobs) {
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

    let mut choices = Vec::with_capacity(g.choices.len());
    for (index, ch) in g.choices {
        let Some((reason, stop, tool_calls)) = ch.finished else {
            return failure(&refusal(
                500,
                "server_error",
                "the chat completion ended before its terminal output",
            ));
        };

        // Visible tokens always keep their logprobs even when `include_reasoning` is false;
        // only reasoning-tagged `Output::Tokens` are excluded.
        let logprobs = match (fields.logprobs, ch.positions) {
            (false, _) => None,
            (true, Some(positions)) => Some(content(&positions, fields)),
            (true, None) if ch.saw_hidden_reasoning_tokens || ch.token_ids.is_empty() => {
                Some(ChoiceLogprobs {
                    content: Some(Vec::new()),
                })
            }
            (true, None) => {
                return failure(&refusal(
                    500,
                    "server_error",
                    "the chat completion asked for logprobs and generation returned none",
                ));
            }
        };

        choices.push(Choice {
            index,
            message: ChatCompletionMessage {
                role: "assistant",
                content: Some(ch.text).filter(|text| !text.is_empty()),
                tool_calls: Some(ch.calls).filter(|calls| !calls.is_empty()),
                reasoning: Some(ch.reasoning)
                    .filter(|text| fields.include_reasoning && !text.is_empty()),
            },
            logprobs,
            finish_reason: Some(finish_reason(reason, tool_calls)),
            stop_reason: stop.as_ref().map(stop_reason),
            token_ids: fields.return_token_ids.then_some(ch.token_ids),
        });
    }

    let document = ChatCompletion {
        id: fields.id.clone(),
        object: "chat.completion",
        created: fields.created,
        model: fields.model.clone(),
        choices,
        usage: Some(CompletionUsage::of(usage)),
        prompt_logprobs,
        prompt_token_ids: fields.return_token_ids.then_some(g.prompt_token_ids),
    };

    json_response(&document)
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
    /// Required by the OpenAI schema (`string | null`): always serialized, `null` when absent.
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
    use hlse::handler::Usage;
    use hlse::request::TokenBound;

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
        let assigned = |req: &Request, id: u64| {
            let mut assigned = Request::new(hlse::request::RequestId(id), None);
            assigned.keep(req.state().to_vec());
            assigned
        };
        let req1 = assigned(&req1, 1);
        let req2 = assigned(&req2, 2);

        let body1 = http_json_body(
            &ChatCompletions
                .respond(&req1, &finished_outputs("one"))
                .bytes,
        );
        let body2 = http_json_body(
            &ChatCompletions
                .respond(&req2, &finished_outputs("two"))
                .bytes,
        );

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

    /// A streamed completion that produced nothing for the deployment's keep-alive
    /// (`Output::Idle`) writes an event stream comment line, one HTTP chunk, and continues.
    #[test]
    fn an_idle_stream_writes_a_comment_line_and_continues() {
        let served = vec!["qwen3-test".to_owned()];
        let mut request = ChatCompletions
            .accept_http_with(
                &chat_http_request(Vec::new(), true),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept stream");
        step(&mut request, &[]);

        let idle = step(&mut request, &[Output::Idle]);
        assert!(!idle.finished);
        assert_eq!(idle.bytes, b"3\r\n:\n\n\r\n");

        let done = step(&mut request, &finished_outputs("ok"));
        assert!(done.finished);
        let text = String::from_utf8(done.bytes).expect("UTF-8 SSE stream");
        assert!(text.contains("\"content\":\"ok\""), "{text}");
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
            let Some(hlse::request::Action::Generate(generate)) = request.action() else {
                panic!("a generation");
            };
            generate.params.clone()
        };
        let messages = serde_json::json!([{"role": "user", "content": "hi"}]);

        let unbounded = body_of(serde_json::json!({"model": "qwen3-test", "messages": messages}));
        assert_eq!(
            unbounded.max_tokens,
            TokenBound::Remaining { cap: Some(512) }
        );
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
        assert!(text.contains("server_error"), "{text}");
        assert!(text.contains("protocol state"), "{text}");
    }

    #[test]
    fn response_fields_that_do_not_decode_fail_the_response() {
        let mut request = Request::generate(hlse::request::Generate::new(
            Vec::new(),
            hlse::request::SamplingParams::default(),
        ));
        request.keep(b"not the fields".to_vec());

        let response = ChatCompletions.respond(&request, &[Output::Text("hello".to_owned())]);
        assert!(response.finished);
        let text = String::from_utf8(response.bytes).expect("UTF-8 response");
        assert!(text.starts_with("HTTP/1.1 500 "), "{text}");
        assert!(text.contains("protocol state"), "{text}");
    }

    #[test]
    fn accepted_chat_request_leaves_extras_empty() {
        let served = vec!["qwen3-test".to_owned()];
        let req = ChatCompletions
            .accept_http_with(
                &chat_http_request(Vec::new(), true),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");
        assert!(
            req.extras().is_empty(),
            "built-in OpenAI handler must keep internal fields in Request::state, not extras: {:?}",
            req.extras()
        );
        assert!(!req.state().is_empty());
    }

    #[test]
    fn unknown_fields_and_invalid_stream_options_are_refused_with_400() {
        let served = vec!["qwen3-test".to_owned()];
        let post = |body: Value| {
            ChatCompletions.accept_http_with(
                &http::Request::new(
                    "POST",
                    "/v1/chat/completions",
                    Vec::new(),
                    body.to_string().into_bytes(),
                ),
                &served,
                1_700_000_000_000_000_000,
            )
        };

        // Unknown field is strictly rejected (never silently swallowed with 200).
        let unknown = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "unknown_bogus_field": 123,
        }))
        .expect_err("unknown field must be refused");
        assert_eq!(unknown.status(), 400);

        // `stream_options` without `stream: true` is rejected.
        let bad_stream_opts = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream_options": {"include_usage": true},
        }))
        .expect_err("stream_options without stream=true must be refused");
        assert_eq!(bad_stream_opts.status(), 400);

        // `top_logprobs` with `logprobs: false` is rejected.
        let bad_lp = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": false,
            "top_logprobs": 3,
        }))
        .expect_err("top_logprobs with logprobs=false must be refused");
        assert_eq!(bad_lp.status(), 400);

        // OpenAI standard `store` field: `false` and `null` are accepted (stateless server),
        // while `true` and non-boolean values are refused with HTTP 400.
        post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "store": false,
        }))
        .expect("store: false must be accepted");

        post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "store": null,
        }))
        .expect("store: null must be accepted");

        let bad_store = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "store": true,
        }))
        .expect_err("store: true must be refused");
        assert_eq!(bad_store.status(), 400);
        let bad_store_body: Value = serde_json::from_slice(bad_store.bytes()).unwrap();
        assert_eq!(bad_store_body["error"]["type"], "invalid_request_error");
        assert_eq!(bad_store_body["error"]["param"], "store");

        let bad_store_type = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "store": "false",
        }))
        .expect_err("non-boolean store must be refused");
        assert_eq!(bad_store_type.status(), 400);
    }

    #[test]
    fn chat_accepts_n_constraints_truncation_and_negative_one_top_logprobs() {
        let served = vec!["qwen3-test".to_owned()];
        let post = |body: Value| {
            ChatCompletions
                .accept_http_with(
                    &http::Request::new(
                        "POST",
                        "/v1/chat/completions",
                        Vec::new(),
                        body.to_string().into_bytes(),
                    ),
                    &served,
                    1_700_000_000_000_000_000,
                )
                .expect("accept")
        };

        // `n: 2`, `top_logprobs: -1` (must stay u32::MAX, NOT 0), `truncate_prompt_tokens`,
        // `response_format: json_schema`.
        let req = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "logprobs": true,
            "top_logprobs": -1,
            "truncate_prompt_tokens": 512,
            "truncation_side": "left",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ans",
                    "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
                }
            }
        }));
        let Some(hlse::request::Action::Generate(generate)) = req.action() else {
            panic!("expected Generate");
        };
        assert_eq!(generate.params.n, 2);
        assert_eq!(generate.params.logprobs, Some(u32::MAX));
        assert_eq!(
            generate.params.truncate_prompt_tokens,
            Some(hlse::request::Truncation::Tokens(512))
        );
        assert_eq!(
            generate.params.truncation_side,
            Some(hlse::request::TruncationSide::Left)
        );
        assert!(matches!(
            generate.params.constraint,
            Some(hlse::request::Constraint::JsonSchema(_))
        ));
        let fields = Fields::read(&req).unwrap();
        assert!(fields.logprobs);
        assert_eq!(fields.top_logprobs, u32::MAX);
        assert_eq!(fields.n, 2);

        // `tool_choice: "required"` with `parallel_tool_calls: false` lowers to ToolCall constraint.
        let tc = post(serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            "tool_choice": "required",
            "parallel_tool_calls": false,
        }));
        let Some(hlse::request::Action::Generate(generate)) = tc.action() else {
            panic!("expected Generate");
        };
        assert_eq!(
            generate.params.constraint,
            Some(hlse::request::Constraint::ToolCall {
                name: None,
                parallel: false,
            })
        );
    }

    #[test]
    fn chat_n_choices_include_reasoning_false_logprobs_and_explicit_null_content() {
        let served = vec!["qwen3-test".to_owned()];
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "logprobs": true,
            "top_logprobs": 1,
            "include_reasoning": false,
            "return_token_ids": true,
        });
        let req = ChatCompletions
            .accept_http_with(
                &http::Request::new(
                    "POST",
                    "/v1/chat/completions",
                    Vec::new(),
                    body.to_string().into_bytes(),
                ),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");

        let usage = Usage {
            prompt_tokens: 3,
            completion_tokens: 4,
            cached_tokens: 0,
        };
        let lp = |id: u32, tok: &str| {
            vec![Logprob {
                token_id: id,
                token: tok.to_owned(),
                logprob: -0.1,
                rank: 1,
            }]
        };
        let outputs = vec![
            Output::Choice(0),
            Output::Reasoning("hidden thought".to_owned()),
            Output::Tokens {
                ids: vec![10],
                logprobs: Some(vec![lp(10, "thought")]),
                reasoning: true,
                offset: 0,
            },
            Output::Text("visible".to_owned()),
            Output::Tokens {
                ids: vec![11],
                logprobs: Some(vec![lp(11, "visible")]),
                reasoning: false,
                offset: 7,
            },
            Output::Finished {
                reason: "stop".to_owned(),
                stop: None,
                tool_calls: 0,
                usage: usage.clone(),
            },
            Output::Choice(1),
            Output::ToolCall {
                index: 0,
                id: "call_1".to_owned(),
                name: "ping".to_owned(),
            },
            Output::Arguments {
                index: 0,
                text: "{}".to_owned(),
            },
            Output::Tokens {
                ids: vec![12],
                logprobs: Some(vec![lp(12, "ping")]),
                reasoning: false,
                offset: 0,
            },
            Output::Finished {
                reason: "stop".to_owned(),
                stop: None,
                tool_calls: 1,
                usage: usage.clone(),
            },
            Output::Done(usage),
        ];

        let resp = ChatCompletions.respond(&req, &outputs);
        let doc = http_json_body(&resp.bytes);
        let choices = doc["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2);

        // Choice 0: reasoning hidden, visible content AND its logprobs + token_ids preserved!
        assert_eq!(choices[0]["message"]["content"], "visible");
        assert!(choices[0]["message"].get("reasoning").is_none());
        let lp_content = choices[0]["logprobs"]["content"].as_array().unwrap();
        assert_eq!(lp_content.len(), 1);
        assert_eq!(lp_content[0]["token"], "visible");
        assert_eq!(choices[0]["token_ids"], serde_json::json!([11]));

        // Choice 1: tool-call-only message explicitly serializes `"content": null`.
        let msg1 = choices[1]["message"].as_object().unwrap();
        assert!(msg1.contains_key("content"), "content key must exist");
        assert!(msg1["content"].is_null());
        assert_eq!(choices[1]["finish_reason"], "tool_calls");
    }

    #[test]
    fn stop_token_ids_never_leaks_stop_text_or_post_stop_tokens_and_logprobs() {
        let served = vec!["qwen3-test".to_owned()];
        let lp = |id: u32, tok: &str| {
            vec![Logprob {
                token_id: id,
                token: tok.to_owned(),
                logprob: -0.2,
                rank: 1,
            }]
        };

        // 1. Streaming: stop_token_ids=99 in a multi-token step [10("ok"), 99("<STOP>"), 11("leak")]
        let body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stop_token_ids": [99],
            "logprobs": true,
            "return_token_ids": true,
        });
        let mut req = ChatCompletions
            .accept_http_with(
                &http::Request::new(
                    "POST",
                    "/v1/chat/completions",
                    Vec::new(),
                    body.to_string().into_bytes(),
                ),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");
        step(&mut req, &[]);

        let s1 = step(
            &mut req,
            &[
                Output::Text("ok<STOP>leak".to_owned()),
                Output::Tokens {
                    ids: vec![10, 99, 11],
                    logprobs: Some(vec![lp(10, "ok"), lp(99, "<STOP>"), lp(11, "leak")]),
                    reasoning: false,
                    offset: 0,
                },
            ],
        );
        assert!(s1.finished, "must stop immediately on stop_token_ids");
        let wire = String::from_utf8(s1.bytes).unwrap();
        assert!(wire.contains("\"content\":\"ok\""), "{wire}");
        assert!(!wire.contains("<STOP>"), "stop token text leaked: {wire}");
        assert!(!wire.contains("leak"), "post-stop text leaked: {wire}");
        assert!(
            wire.contains("\"token_ids\":[10]"),
            "extra token_ids leaked: {wire}"
        );
        assert!(wire.contains("\"stop_reason\":99"), "{wire}");

        // 2. Document mode: stop string trims out-of-bounds token_ids and logprobs.
        let doc_body = serde_json::json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"],
            "logprobs": true,
            "return_token_ids": true,
        });
        let mut doc_req = ChatCompletions
            .accept_http_with(
                &http::Request::new(
                    "POST",
                    "/v1/chat/completions",
                    Vec::new(),
                    doc_body.to_string().into_bytes(),
                ),
                &served,
                1_700_000_000_000_000_000,
            )
            .expect("accept");
        let done = step(
            &mut doc_req,
            &[
                Output::Text("hi END tail".to_owned()),
                Output::Tokens {
                    ids: vec![1, 2, 3],
                    logprobs: Some(vec![lp(1, "hi "), lp(2, "END"), lp(3, " tail")]),
                    reasoning: false,
                    offset: 0,
                },
            ],
        );
        assert!(done.finished);
        let doc = http_json_body(&done.bytes);
        assert_eq!(doc["choices"][0]["message"]["content"], "hi ");
        assert_eq!(doc["choices"][0]["token_ids"], serde_json::json!([1]));
        let lps = doc["choices"][0]["logprobs"]["content"].as_array().unwrap();
        assert_eq!(lps.len(), 1);
        assert_eq!(lps[0]["token"], "hi ");
    }

    #[test]
    fn error_types_map_http_status_codes_accurately() {
        let check = |status: u16, expected_type: &str| {
            let resp = failure(&Failure {
                status,
                code: "test".to_owned(),
                message: "msg".to_owned(),
                param: None,
            });
            let body: Value = serde_json::from_slice(resp.bytes()).unwrap();
            assert_eq!(body["error"]["type"], expected_type, "status={status}");
        };
        check(400, "invalid_request_error");
        check(401, "authentication_error");
        check(403, "permission_error");
        check(404, "not_found_error");
        check(405, "method_not_allowed_error");
        check(409, "conflict_error");
        check(429, "rate_limit_error");
        check(500, "server_error");
        check(503, "service_unavailable_error");
        check(504, "timeout");
    }
}
