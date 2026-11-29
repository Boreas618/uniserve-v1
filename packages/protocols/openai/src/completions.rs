//! `POST /v1/completions`: OpenAI's text completion, as vLLM serves it, streamed as server-sent
//! events or responded as one document.
//!
//! `accept` reads what the response needs of the request (its model, `echo`, `logprobs`, the
//! response fields it asks for) and translates OpenAI's completion schema into the base's typed
//! generation ([`Generate`](evoserve::request::Generate)): the base tokenizes a text prompt
//! without a chat template, takes a prompt of token identifiers as it is, and computes it as any
//! chat request. `respond` writes the outputs:
//! each step's as one `text_completion` chunk, or every output at once as one `text_completion`
//! document.
//!
//! A request of `P` prompts (`prompt` as a list of texts or of token lists) and `n` samples has
//! `P · n` choices, choice `prompt · n + sample`, each computed as a request of its own: a
//! stream interleaves their chunks as their steps come, a document lists them in index order,
//! and the usage counts each prompt's tokens once and every choice's generated tokens.
//!
//! A request that leaves `max_tokens` out generates at most 16 tokens a choice, OpenAI's default
//! for the endpoint, which `accept` states to the base; a stated `null` leaves each choice bounded
//! by the room the context leaves, and a bound the context cannot hold is refused.
//!
//! A choice's text is its generated text, after the prompt's text when the request echoes its
//! prompt; with `echo` and `max_tokens: 0` it is the prompt's alone. `logprobs: k` lists each
//! position of that text by its token, the token's log probability and its `k + 1` most likely
//! candidates (the token itself first), with each token's offset among the listed tokens' texts;
//! an echoed prompt's first position, which nothing precedes, lists no log probability.

use evoserve::handler::{
    Echo, Failure, Handler, Logprob, Output, Response, Stop, Usage, generation_config, http, models,
};
use evoserve::request::Request;
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};

use crate::error::{document, failure, refusal};
use crate::generate;
use crate::response::{
    CompletionUsage, DONE, UNLIKELY_LOGPROB, accepted, event, failed, now_nanos, parse_post_json,
    response_id, stop_reason, stored, stream_head, wire,
};
use crate::stop::{StopCriteria, merge_generation_defaults, state_completion_max_tokens};

/// The text completion endpoint.
pub struct Completions;

/// The extra field of a request that holds its [`Fields`].
const FIELDS: &str = "openai.completion";

/// The `object` of a completion's document and of each of its chunks.
const OBJECT: &str = "text_completion";

fn default_one() -> u32 {
    1
}

/// What a response states of its request, read once when the request is accepted.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Fields {
    /// The response's identifier, `cmpl-` and the request's.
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
    /// The candidates listed beside each listed token, when the request lists logprobs.
    logprobs: Option<u32>,
    /// Whether the response holds the echoed prompt alone (`echo` with `max_tokens: 0`): the
    /// one token the request computes is neither in its text nor among its listed tokens.
    echo_only: bool,
    /// Whether token identifiers are listed.
    return_token_ids: bool,
    /// Total choices (`prompts * n`) expected for this completion request.
    #[serde(default = "default_one")]
    total_choices: u32,
    /// Protocol-level stop criteria (`stop`, `stop_token_ids`, `include_stop_str_in_output`,
    /// `min_tokens`).
    #[serde(default)]
    stop: StopCriteria,
}

impl Fields {
    /// The fields of the completion request `body`, named `id`, created at `created`.
    fn of(body: &Value, id: String, created: u64, stream: bool, stop: StopCriteria) -> Self {
        let flag = |name: &str| body.get(name).and_then(Value::as_bool).unwrap_or(false);
        let prompts: u32 = match body.get("prompt") {
            Some(Value::Array(items)) if !items.is_empty() => {
                if items.first().is_some_and(Value::is_number) {
                    1
                } else {
                    u32::try_from(items.len()).unwrap_or(u32::MAX)
                }
            }
            _ => 1,
        };
        let n = body
            .get("n")
            .and_then(Value::as_u64)
            .map_or(1, |v| u32::try_from(v).unwrap_or(u32::MAX).max(1));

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
            // A count of -1 or below is the base's to refuse.
            logprobs: body
                .get("logprobs")
                .and_then(Value::as_u64)
                .map(|count| u32::try_from(count).unwrap_or(u32::MAX)),
            echo_only: flag("echo") && body.get("max_tokens").and_then(Value::as_i64) == Some(0),
            return_token_ids: flag("return_token_ids"),
            total_choices: prompts.saturating_mul(n).max(1),
            stop,
        }
    }

    /// The fields `request` was accepted with.
    fn read(request: &Request) -> Result<Self, Failure> {
        accepted(request, FIELDS)
    }

    fn is_sse(&self, request: &Request) -> bool {
        self.stream || (request.is_streamed() && !self.stop.is_active())
    }

    fn has_stop(&self) -> bool {
        self.stop.is_active()
    }

    fn has_logprobs(&self) -> bool {
        self.logprobs.is_some()
    }

    /// Responds to one step of a request with active stop criteria through the shared stop filter.
    fn respond_with_stop(&self, request: &Request, outputs: &[Output]) -> Response {
        let is_sse = self.is_sse(request);
        self.stop.respond(
            request,
            outputs,
            is_sse,
            self.total_choices,
            true,
            |out| completion(self, out),
            |out| render_sse(self, out),
        )
    }
}

/// Renders one step's completion outputs into an SSE payload body.
fn render_sse(fields: &Fields, outputs: &[Output]) -> Vec<u8> {
    let split = Split::of(outputs);
    let mut body = Vec::new();
    if let Some(failed) = split.failed {
        event(&mut body, &document(failed));
        body.extend_from_slice(DONE);
        return body;
    }

    // Each choice's step is a chunk of its own, in the order the steps came.
    for (index, gathered) in &split.choices {
        if !gathered.states_anything() {
            continue;
        }
        let chunk = CompletionStreamResponse {
            id: &fields.id,
            object: OBJECT,
            created: fields.created,
            model: &fields.model,
            choices: vec![CompletionStreamChoice {
                index: *index,
                text: gathered.text(fields),
                logprobs: gathered.logprobs(fields),
                finish_reason: gathered.finished.map(|(reason, _)| reason),
                stop_reason: gathered
                    .finished
                    .and_then(|(_, stop)| stop.map(stop_reason)),
                prompt_token_ids: gathered
                    .prompt_ids
                    .filter(|_| fields.return_token_ids)
                    .map(<[u32]>::to_vec),
                token_ids: fields.return_token_ids.then(|| gathered.ids.clone()),
            }],
        };
        event(&mut body, &serde_json::to_vec(&chunk).unwrap_or_default());
    }

    // The end, once every choice finished: the usage chunk
    // (`stream_options.include_usage`), then `[DONE]`.
    if let Some(usage) = split.done {
        if fields.include_usage {
            let chunk = json!({
                "id": fields.id,
                "object": OBJECT,
                "created": fields.created,
                "model": fields.model,
                "choices": [],
                "usage": CompletionUsage::of(usage),
            });
            event(&mut body, chunk.to_string().as_bytes());
        }
        body.extend_from_slice(DONE);
    }
    body
}

impl Completions {
    /// Parses one HTTP request into a completion [`Request`] or immediate HTTP refusal.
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
        // A body that is not JSON is refused here; one that is JSON but not a completion
        // request is refused by the base, which parses the schema.
        let mut body = parse_post_json(http, served_models)?;

        let stop = StopCriteria::parse(&body)?;
        state_completion_max_tokens(&mut body);
        merge_generation_defaults(&mut body, generation_defaults, false);

        // vLLM names a completion by the `x-request-id` header, else by the `request_id` its
        // body states.
        let stated = [
            http.header("x-request-id"),
            body.get("request_id").and_then(Value::as_str),
        ];
        let id = response_id("cmpl", &stated, now_ns);
        let created = now_ns / 1_000_000_000;
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let incremental = stream || stop.is_active();
        let fields = Fields::of(&body, id, created, stream, stop);

        let generate = generate::completion(&body).map_err(|refused| failure(&refused))?;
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

    /// Formats `outputs` for `request` as an HTTP response: the head or one step's chunk of a
    /// streamed response, the whole document otherwise.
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

        http::Response::new(200).body(render_sse(&fields, outputs))
    }
}

impl Handler for Completions {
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
        if fields.has_stop() {
            return fields.respond_with_stop(request, outputs);
        }
        wire(request, outputs, &self.respond_http(request, outputs))
    }
}

/// Outputs as their choices state them: each choice's outputs gathered, in the order the
/// choices first appear, the request's usage once it ended, and its failure.
struct Split<'a> {
    choices: Vec<(u32, Gathered<'a>)>,
    done: Option<&'a Usage>,
    failed: Option<&'a Failure>,
}

impl<'a> Split<'a> {
    fn of(outputs: &'a [Output]) -> Self {
        let mut split = Self {
            choices: Vec::new(),
            done: None,
            failed: None,
        };
        // Outputs before any `Choice` are choice 0's.
        let mut current = 0;
        for output in outputs {
            match output {
                Output::Choice(index) => current = *index,
                Output::Done(usage) => split.done = Some(usage),
                Output::Failed(failed) => split.failed = Some(failed),
                output => {
                    let position = match split
                        .choices
                        .iter()
                        .position(|(index, _)| *index == current)
                    {
                        Some(position) => position,
                        None => {
                            split.choices.push((current, Gathered::default()));
                            split.choices.len() - 1
                        }
                    };
                    split.choices[position].1.gather(output);
                }
            }
        }
        split
    }
}

/// What outputs state of one choice: every output of it for a document, or one step's for a
/// chunk.
#[derive(Default)]
struct Gathered<'a> {
    /// The prompt's tokens, when the outputs began the request.
    prompt_ids: Option<&'a [u32]>,
    /// The scores of the prompt's positions after the first, when the request computed them.
    prompt_scores: Option<&'a [Vec<Logprob>]>,
    /// What an echo prepends.
    echo: Option<&'a Echo>,
    /// The generated text.
    text: String,
    /// The generated tokens.
    ids: Vec<u32>,
    /// The generated positions' candidates, the sampled token first.
    positions: Vec<&'a [Logprob]>,
    /// The offset of the first generated token's text among the listed tokens' texts.
    offset: Option<u32>,
    /// How the choice finished: its reason and its stop.
    finished: Option<(&'a str, Option<&'a Stop>)>,
}

impl<'a> Gathered<'a> {
    /// Gathers one of the choice's outputs.
    fn gather(&mut self, output: &'a Output) {
        match output {
            Output::Prompt {
                token_ids,
                logprobs,
                echo,
                ..
            } => {
                self.prompt_ids = Some(token_ids);
                self.prompt_scores = logprobs.as_deref();
                self.echo = echo.as_ref();
            }
            Output::Text(text) => self.text.push_str(text),
            Output::Tokens {
                ids,
                logprobs,
                offset,
                ..
            } => {
                self.ids.extend_from_slice(ids);
                if let Some(positions) = logprobs {
                    self.offset.get_or_insert(*offset);
                    self.positions.extend(positions.iter().map(Vec::as_slice));
                }
            }
            Output::Finished { reason, stop, .. } => self.finished = Some((reason, stop.as_ref())),
            // The request's own outputs are split off before a choice gathers; a completion's
            // text is parsed into no reasoning or tool calls, and it holds no record or media.
            Output::Choice(_)
            | Output::Done(_)
            | Output::Failed(_)
            | Output::Reasoning(_)
            | Output::ToolCall { .. }
            | Output::Arguments { .. }
            | Output::Job(_)
            | Output::Media { .. } => {}
        }
    }

    /// Whether a chunk of these outputs states anything: the prompt it began with, tokens, or
    /// the end.
    fn states_anything(&self) -> bool {
        self.prompt_ids.is_some() || !self.ids.is_empty() || self.finished.is_some()
    }

    /// The choice's text: the echoed prompt's, then the generated text unless the response
    /// holds the prompt alone.
    fn text(&self, fields: &Fields) -> String {
        let mut text = self.echo.map(|echo| echo.text.clone()).unwrap_or_default();
        if !fields.echo_only {
            text.push_str(&self.text);
        }
        text
    }

    /// The choice's `logprobs`, when the request lists them: the echoed prompt's positions from
    /// offset 0, then the generated ones from the offset the base counted.
    fn logprobs(&self, fields: &Fields) -> Option<CompletionLogProbs> {
        let count = fields.logprobs?;
        let limit = usize::try_from(count)
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        let mut listed = CompletionLogProbs::default();

        if let Some(echo) = self.echo {
            let mut offset = 0;
            for (position, token) in echo.tokens.iter().enumerate() {
                let candidates = position
                    .checked_sub(1)
                    .and_then(|scored| self.prompt_scores?.get(scored))
                    .map(Vec::as_slice);
                listed.push(token.clone(), candidates, limit, &mut offset);
            }
        }
        if !fields.echo_only {
            let mut offset = self.offset.unwrap_or(0);
            for candidates in &self.positions {
                let Some(sampled) = candidates.first() else {
                    continue;
                };
                listed.push(sampled.token.clone(), Some(candidates), limit, &mut offset);
            }
        }
        Some(listed)
    }

    /// The choice's `prompt_logprobs`, as vLLM's completion choice states them: `null` for the
    /// first position, then each scored position's candidates by token identifier.
    fn prompt_logprobs(&self) -> Option<Vec<Option<Map<String, Value>>>> {
        let scores = self.prompt_scores?;
        Some(
            std::iter::once(None)
                .chain(scores.iter().map(|candidates| {
                    Some(
                        candidates
                            .iter()
                            .map(|candidate| {
                                let score = json!({
                                    "logprob": candidate.logprob.max(UNLIKELY_LOGPROB),
                                    "rank": candidate.rank,
                                    "decoded_token": candidate.token,
                                });
                                (candidate.token_id.to_string(), score)
                            })
                            .collect(),
                    )
                }))
                .collect(),
        )
    }
}

/// The one document of a response that does not stream, from every output of its request:
/// its choices in index order, and the usage over them.
fn completion(fields: &Fields, outputs: &[Output]) -> http::Response {
    let mut split = Split::of(outputs);
    if let Some(failed) = split.failed {
        return failure(failed);
    }
    let ended = |message: &str| failure(&refusal(500, "server_error", message.to_owned()));
    let Some(usage) = split.done else {
        return ended("the completion ended before its terminal output");
    };
    split.choices.sort_by_key(|(index, _)| *index);

    let mut choices = Vec::with_capacity(split.choices.len());
    for (index, gathered) in &split.choices {
        let Some((reason, stop)) = gathered.finished else {
            return ended("a choice of the completion ended before it finished");
        };
        if fields.has_logprobs() && gathered.offset.is_none() && !gathered.ids.is_empty() {
            return ended("the completion asked for logprobs and generation returned none");
        }
        choices.push(CompletionChoice {
            index: *index,
            text: gathered.text(fields),
            logprobs: gathered.logprobs(fields),
            finish_reason: reason,
            stop_reason: stop.map(stop_reason),
            token_ids: fields.return_token_ids.then(|| gathered.ids.clone()),
            prompt_logprobs: gathered.prompt_logprobs(),
            prompt_token_ids: gathered
                .prompt_ids
                .filter(|_| fields.return_token_ids)
                .map(<[u32]>::to_vec),
        });
    }

    let document = CompletionResponse {
        id: &fields.id,
        object: OBJECT,
        created: fields.created,
        model: &fields.model,
        choices,
        usage: CompletionUsage::of(usage),
    };

    http::Response::new(200)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&document).unwrap_or_default())
}

/// `text_completion`, as vLLM's `CompletionResponse` names its fields.
#[derive(Serialize)]
struct CompletionResponse<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<CompletionChoice<'a>>,
    usage: CompletionUsage,
}

/// One choice of a document, as vLLM's `CompletionResponseChoice` names its fields; a field the
/// request did not ask for is `null`.
#[derive(Serialize)]
struct CompletionChoice<'a> {
    index: u32,
    text: String,
    logprobs: Option<CompletionLogProbs>,
    finish_reason: &'a str,
    stop_reason: Option<Value>,
    token_ids: Option<Vec<u32>>,
    prompt_logprobs: Option<Vec<Option<Map<String, Value>>>>,
    prompt_token_ids: Option<Vec<u32>>,
}

/// One chunk of a streamed response, as vLLM's `CompletionStreamResponse` names its fields.
#[derive(Serialize)]
struct CompletionStreamResponse<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<CompletionStreamChoice<'a>>,
}

/// One choice of a chunk, as vLLM's `CompletionResponseStreamChoice` names its fields.
#[derive(Serialize)]
struct CompletionStreamChoice<'a> {
    index: u32,
    text: String,
    logprobs: Option<CompletionLogProbs>,
    finish_reason: Option<&'a str>,
    stop_reason: Option<Value>,
    prompt_token_ids: Option<Vec<u32>>,
    token_ids: Option<Vec<u32>>,
}

/// A completion's `logprobs`, as vLLM's `CompletionLogProbs` lists them: for each listed token
/// its text's offset among the listed tokens' texts (in characters), its log probability
/// (`null` for an echoed prompt's first token), its name, and its most likely candidates.
#[derive(Default, Serialize)]
struct CompletionLogProbs {
    text_offset: Vec<u32>,
    token_logprobs: Vec<Option<f32>>,
    tokens: Vec<String>,
    top_logprobs: Vec<Option<TopLogprobs>>,
}

impl CompletionLogProbs {
    /// Lists `token`, at `offset`, which it advances past the token's text, with the first
    /// `limit` of its position's `candidates` (the token itself first), none for an unscored
    /// position.
    fn push(
        &mut self,
        token: String,
        candidates: Option<&[Logprob]>,
        limit: usize,
        offset: &mut u32,
    ) {
        self.text_offset.push(*offset);
        let length = u32::try_from(token.chars().count()).unwrap_or(u32::MAX);
        *offset = offset.saturating_add(length);
        self.token_logprobs.push(
            candidates
                .and_then(<[Logprob]>::first)
                .map(|sampled| sampled.logprob.max(UNLIKELY_LOGPROB)),
        );
        self.tokens.push(token);
        self.top_logprobs
            .push(candidates.map(|candidates| TopLogprobs::of(candidates, limit)));
    }
}

/// A position's most likely candidates by name, in their order. Two candidates of one name are
/// one entry, at the first one's place with the last one's log probability, as a Python dict
/// built from them is.
struct TopLogprobs(Vec<(String, f32)>);

impl TopLogprobs {
    fn of(candidates: &[Logprob], limit: usize) -> Self {
        let mut entries: Vec<(String, f32)> = Vec::new();
        for candidate in candidates.iter().take(limit) {
            let logprob = candidate.logprob.max(UNLIKELY_LOGPROB);
            match entries
                .iter_mut()
                .find(|(name, _)| *name == candidate.token)
            {
                Some(entry) => entry.1 = logprob,
                None => entries.push((candidate.token.clone(), logprob)),
            }
        }
        Self(entries)
    }
}

impl Serialize for TopLogprobs {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, logprob) in &self.0 {
            map.serialize_entry(name, logprob)?;
        }
        map.end()
    }
}

#[cfg(test)]
mod tests;
