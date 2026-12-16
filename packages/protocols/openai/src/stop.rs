//! Protocol-side stop conditions (`stop`, `stop_token_ids`, `include_stop_str_in_output`,
//! `min_tokens`), their incremental per-request response filter, and checkpoint
//! `generation_config.json` sampling defaults for OpenAI endpoints.

use std::collections::BTreeMap;

use hlse::handler::{Failure, Logprob, Output, Response, Stop, Usage, http};
use hlse::request::Request;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{failure, refusal};
use crate::response::{continuing, failed, immediate_reply, state_of, stream_head, wire};

/// What a streamed response writes when it produced nothing for `server_config.stream_keep_alive`
/// ([`Output::Idle`]): an event stream's comment line (a line that begins with `:`), which a
/// client ignores and a proxy between them sees as traffic.
const KEEP_ALIVE: &[u8] = b":\n\n";

/// Shared HTTP/SSE/stop-criteria dispatch contract implemented by each OpenAI generation
/// endpoint's persisted request fields ([`crate::chat`] and [`crate::completions`]).
pub(crate) trait GenerationFields: Sized + Serialize + DeserializeOwned {
    /// Whether stop-criteria filtering keeps each choice's original choice index.
    const PRESERVE_CHOICE: bool;

    /// Whether the client explicitly asked for SSE streaming (`stream: true`).
    fn stream(&self) -> bool;
    /// Protocol-side stop criteria parsed from the request body.
    fn stop(&self) -> &StopCriteria;
    /// Expected choice count for stop-criteria completion tracking.
    fn total_choices(&self) -> u32;
    /// Fills any client-unstated response ID from the host-assigned monotonic request ID.
    fn resolve_id(&mut self, request_id: u64);
    /// Formats a non-streaming HTTP JSON document from `outputs`.
    fn completion(&self, outputs: &[Output]) -> http::Response;
    /// Formats one step's SSE payload body from `outputs`.
    fn render_sse(&self, outputs: &[Output]) -> Vec<u8>;

    /// Reads these fields from `request`'s persisted [`Request::state`] and binds its
    /// host-assigned request ID when the client did not state one.
    #[cfg(test)]
    fn read(request: &Request) -> Result<Self, Failure> {
        let (mut fields, _): (Self, StopState) = state_of(request)?;
        fields.resolve_id(request.id().0);
        Ok(fields)
    }

    /// Whether the outbound wire format is SSE chunks rather than a single JSON document.
    fn is_sse(&self, request: &Request) -> bool {
        self.stream() || (request.is_streamed() && !self.stop().is_active())
    }
}

/// Builds a generation [`Request`] storing `(fields, StopState::default())` in [`Request::state`].
pub(crate) fn accept_generate<F: GenerationFields>(
    generate: hlse::request::Generate,
    fields: &F,
    incremental: bool,
) -> Result<Request, http::Response> {
    crate::response::build_generate_request(generate, &(fields, StopState::default()), incremental)
}

fn format_http<F: GenerationFields>(
    fields: &F,
    request: &Request,
    outputs: &[Output],
) -> http::Response {
    if !fields.is_sse(request) {
        return fields.completion(outputs);
    }
    // A streamed response's head goes out before any output.
    if outputs.is_empty() {
        return stream_head();
    }
    http::Response::new(200).body(fields.render_sse(outputs))
}

/// Dispatches one generation [`hlse::handler::Handler::respond`] step: immediate
/// [`Action::Reply`] passthrough, protocol-side stop filtering when active, or standard HTTP/SSE
/// wire framing.
pub(crate) fn respond<F: GenerationFields>(request: &Request, outputs: &[Output]) -> Response {
    if let Some(reply) = immediate_reply(request) {
        return reply;
    }
    let (mut fields, mut state): (F, StopState) = match state_of(request) {
        Ok(decoded) => decoded,
        Err(refused) => return failed(&refused, request.is_streamed() && !outputs.is_empty()),
    };
    fields.resolve_id(request.id().0);
    if matches!(outputs, [Output::Idle]) {
        // An event stream keeps its connection alive with a comment line, which its client
        // ignores; a response that is one document says nothing until it completes.
        let bytes = if fields.is_sse(request) {
            http::encode_chunk(KEEP_ALIVE)
        } else {
            Vec::new()
        };
        return Response::more(bytes).keeping(request.state().to_vec());
    }
    if fields.stop().is_active() {
        return fields.stop().respond(&fields, &mut state, request, outputs);
    }
    wire(request, outputs, &format_http(&fields, request, outputs))
}

/// Stop criteria parsed from an OpenAI chat or completion request body.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct StopCriteria {
    /// Stop strings (`stop`: string or array of non-empty strings).
    #[serde(default)]
    strings: Vec<String>,
    /// Stop token identifiers (`stop_token_ids`).
    #[serde(default)]
    token_ids: Vec<u32>,
    /// Whether the matched stop string or stop token is kept in the returned text.
    #[serde(default)]
    include_stop: bool,
    /// Minimum generated tokens before stop strings or stop token identifiers may trigger.
    #[serde(default)]
    min_tokens: u32,
}

impl StopCriteria {
    /// Parses and validates `stop`, `stop_token_ids`, `include_stop_str_in_output`, and
    /// `min_tokens` from `body`.
    pub(crate) fn parse(body: &Value) -> Result<Self, hlse::handler::http::Response> {
        let strings = match body.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let Some(s) = item.as_str() else {
                        return Err(failure(&Failure {
                            status: 400,
                            code: "invalid_request_error".to_owned(),
                            message: "stop must be a string or array of strings".to_owned(),
                            param: Some("stop".to_owned()),
                        }));
                    };
                    out.push(s.to_owned());
                }
                out
            }
            Some(_) => {
                return Err(failure(&Failure {
                    status: 400,
                    code: "invalid_request_error".to_owned(),
                    message: "stop must be a string or array of strings".to_owned(),
                    param: Some("stop".to_owned()),
                }));
            }
        };
        if strings.iter().any(String::is_empty) {
            return Err(failure(&Failure {
                status: 400,
                code: "invalid_request_error".to_owned(),
                message: "stop strings must not be empty".to_owned(),
                param: Some("stop".to_owned()),
            }));
        }

        let token_ids = match body.get("stop_token_ids") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                        return Err(failure(&Failure {
                            status: 400,
                            code: "invalid_request_error".to_owned(),
                            message: "stop_token_ids must be an array of non-negative integers"
                                .to_owned(),
                            param: Some("stop_token_ids".to_owned()),
                        }));
                    };
                    out.push(id);
                }
                out
            }
            Some(_) => {
                return Err(failure(&refusal(
                    400,
                    "invalid_request_error",
                    "stop_token_ids must be an array of non-negative integers".to_owned(),
                )));
            }
        };

        let include_stop = body
            .get("include_stop_str_in_output")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let min_tokens = body
            .get("min_tokens")
            .and_then(Value::as_u64)
            .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));

        Ok(Self {
            strings,
            token_ids,
            include_stop,
            min_tokens,
        })
    }

    /// Whether the request declares any protocol-level stop condition.
    pub(crate) fn is_active(&self) -> bool {
        !self.strings.is_empty() || !self.token_ids.is_empty()
    }

    /// Responds to one step of a request with active stop criteria, continuing from the
    /// [`StopState`] kept on `request` and keeping updated state until the response finishes.
    ///
    /// Both `/v1/chat/completions` (`total_choices = 1`, `emit_choices = false`) and
    /// `/v1/completions` (`total_choices = prompts * n`, `emit_choices = true`) route step-by-step
    /// stop filtering through this single state machine so stop-string cutting, stop-token
    /// counting, usage accumulation, and streaming prefix holdback stay uniform across endpoints.
    fn respond<F: GenerationFields>(
        &self,
        fields: &F,
        state: &mut StopState,
        request: &Request,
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

        let expected_choices = fields.total_choices().max(1) as usize;

        if !is_sse {
            return self.respond_document(
                fields,
                state,
                outputs,
                expected_choices,
                F::PRESERVE_CHOICE,
                |out| fields.completion(out),
            );
        }

        self.respond_stream(fields, state, outputs, expected_choices, |out| {
            fields.render_sse(out)
        })
    }

    fn respond_document<F: GenerationFields>(
        &self,
        fields: &F,
        state: &mut StopState,
        outputs: &[Output],
        expected_choices: usize,
        emit_choices: bool,
        format_document: impl FnOnce(&[Output]) -> http::Response,
    ) -> Response {
        let mut engine_done: Option<Usage> = None;

        // Check accumulated text/reasoning for stop strings once all deltas and token counts for
        // the current choice segment have been applied, cutting both text and accumulated token
        // metadata at the exact stop boundary so post-stop token_ids/logprobs never leak.
        let check_stop_strings = |choice: &mut ChoiceStopState| {
            if choice.stopped
                || choice.generated_tokens <= self.min_tokens
                || self.strings.is_empty()
            {
                return;
            }
            if let Some((stop, offset)) = find_stop_string(&choice.text, &self.strings) {
                let keep = cut_at_stop(&mut choice.text, &stop, offset, self.include_stop);
                trim_choice_tokens(choice, false, keep);
                choice.matched = Some(Stop::Text(stop));
                choice.stopped = true;
            } else if let Some((stop, offset)) = find_stop_string(&choice.reasoning, &self.strings)
            {
                let keep = cut_at_stop(&mut choice.reasoning, &stop, offset, self.include_stop);
                trim_choice_tokens(choice, true, keep);
                choice.matched = Some(Stop::Text(stop));
                choice.stopped = true;
            }
        };

        let mut i = 0;
        while i < outputs.len() {
            match &outputs[i] {
                Output::Choice(idx) => {
                    if let Some(choice) = state.choices.get_mut(&state.current_choice) {
                        check_stop_strings(choice);
                    }
                    state.current_choice = *idx;
                    i += 1;
                }
                Output::Done(usage) => {
                    if let Some(choice) = state.choices.get_mut(&state.current_choice) {
                        check_stop_strings(choice);
                    }
                    engine_done = Some(usage.clone());
                    i += 1;
                }
                Output::Failed(err) => {
                    return failed(err, false);
                }
                _ => {
                    let seg_start = i;
                    while i < outputs.len()
                        && !matches!(
                            outputs[i],
                            Output::Choice(_) | Output::Done(_) | Output::Failed(_)
                        )
                    {
                        i += 1;
                    }
                    let segment = &outputs[seg_start..i];
                    let choice = state.choices.entry(state.current_choice).or_default();
                    if choice.stopped {
                        continue;
                    }
                    // Look ahead for `stop_token_ids` in this segment BEFORE appending `Text` /
                    // `Reasoning`, so a matched stop token never leaks its text or post-stop
                    // `token_ids` / `logprobs`.
                    let token_hit =
                        inspect_segment_stop_token(choice.generated_tokens, segment, self);
                    let text_start = choice.text.len();
                    let reasoning_start = choice.reasoning.len();
                    let mut token_step_emitted = false;

                    for other in segment {
                        if choice.stopped {
                            break;
                        }
                        match other {
                            Output::Prompt {
                                token_ids,
                                prompt_tokens,
                                cached_tokens,
                                ..
                            } => {
                                choice.record_prompt(
                                    token_ids.len(),
                                    *prompt_tokens,
                                    *cached_tokens,
                                );
                                choice.outputs.push(other.clone());
                            }
                            Output::Text(delta) => {
                                let slice = slice_delta_for_hit(delta, token_hit.as_ref());
                                if !slice.is_empty() {
                                    choice.text.push_str(slice);
                                    choice.outputs.push(Output::Text(slice.to_owned()));
                                }
                            }
                            Output::Reasoning(delta) => {
                                let slice = slice_delta_for_hit(delta, token_hit.as_ref());
                                if !slice.is_empty() {
                                    choice.reasoning.push_str(slice);
                                    choice.outputs.push(Output::Reasoning(slice.to_owned()));
                                }
                            }
                            Output::ToolCall { .. } => {
                                choice.tool_calls = choice.tool_calls.saturating_add(1);
                                choice.outputs.push(other.clone());
                            }
                            Output::Tokens {
                                ids,
                                logprobs,
                                reasoning,
                                offset,
                            } => {
                                let before = choice.generated_tokens;
                                if let Some((stop, count)) = match_stop_token(before, ids, self) {
                                    choice.generated_tokens = before
                                        .saturating_add(u32::try_from(count).unwrap_or(u32::MAX));
                                    let kept = if self.include_stop {
                                        count
                                    } else {
                                        count.saturating_sub(1)
                                    };
                                    if kept > 0 {
                                        let trimmed_ids = ids[..kept.min(ids.len())].to_vec();
                                        let trimmed_lp = logprobs
                                            .as_ref()
                                            .map(|rows| rows[..kept.min(rows.len())].to_vec());
                                        let out_idx = choice.outputs.len();
                                        choice.outputs.push(Output::Tokens {
                                            ids: trimmed_ids,
                                            logprobs: trimmed_lp,
                                            reasoning: *reasoning,
                                            offset: *offset,
                                        });
                                        let start_b = if *reasoning {
                                            reasoning_start
                                        } else {
                                            text_start
                                        };
                                        let end_b = if *reasoning {
                                            choice.reasoning.len()
                                        } else {
                                            choice.text.len()
                                        };
                                        choice
                                            .token_spans
                                            .push((*reasoning, out_idx, start_b, end_b));
                                    }
                                    // A stop string that appeared earlier inside the kept prefix
                                    // takes precedence over the later stop token.
                                    check_stop_strings(choice);
                                    if !choice.stopped {
                                        choice.matched = Some(stop);
                                        choice.stopped = true;
                                    }
                                    token_step_emitted = true;
                                } else {
                                    choice.generated_tokens = before.saturating_add(
                                        u32::try_from(ids.len()).unwrap_or(u32::MAX),
                                    );
                                    let out_idx = choice.outputs.len();
                                    choice.outputs.push(other.clone());
                                    let start_b = if *reasoning {
                                        reasoning_start
                                    } else {
                                        text_start
                                    };
                                    let end_b = if *reasoning {
                                        choice.reasoning.len()
                                    } else {
                                        choice.text.len()
                                    };
                                    choice
                                        .token_spans
                                        .push((*reasoning, out_idx, start_b, end_b));
                                }
                            }
                            Output::Finished { .. } => {
                                check_stop_strings(choice);
                                if !choice.stopped {
                                    choice.stopped = true;
                                    choice.outputs.push(other.clone());
                                }
                            }
                            _ => choice.outputs.push(other.clone()),
                        }
                    }
                    if !token_step_emitted {
                        check_stop_strings(choice);
                    }
                }
            }
        }
        if let Some(choice) = state.choices.get_mut(&state.current_choice) {
            check_stop_strings(choice);
        }

        let any_matched = state.any_matched();
        if engine_done.is_some() || (any_matched && state.all_stopped(expected_choices)) {
            let acc = std::mem::take(state);
            let done_usage = if !any_matched && let Some(usage) = engine_done {
                usage
            } else {
                acc.total_usage()
            };
            let mut rebuilt = Vec::new();
            for (index, mut choice) in acc.choices {
                if emit_choices {
                    rebuilt.push(Output::Choice(index));
                }
                if let Some(stop) = choice.matched.take() {
                    let usage = choice.usage();
                    for output in choice.outputs {
                        match output {
                            Output::Text(_)
                            | Output::Reasoning(_)
                            | Output::Finished { .. }
                            | Output::Done(_) => {}
                            other => rebuilt.push(other),
                        }
                    }
                    if !choice.reasoning.is_empty() {
                        rebuilt.push(Output::Reasoning(choice.reasoning));
                    }
                    if !choice.text.is_empty() {
                        rebuilt.push(Output::Text(choice.text));
                    }
                    rebuilt.push(Output::Finished {
                        reason: "stop".to_owned(),
                        stop: Some(stop),
                        tool_calls: choice.tool_calls,
                        usage,
                    });
                } else {
                    rebuilt.extend(choice.outputs);
                }
            }
            rebuilt.push(Output::Done(done_usage));
            return Response::finished(format_document(&rebuilt).to_http1_bytes());
        }

        continuing(Response::more(Vec::new()), &(fields, state), false)
    }

    fn respond_stream<F: GenerationFields>(
        &self,
        fields: &F,
        state: &mut StopState,
        outputs: &[Output],
        expected_choices: usize,
        format_stream_chunk: impl FnOnce(&[Output]) -> Vec<u8>,
    ) -> Response {
        let mut filtered = Vec::with_capacity(outputs.len());
        let mut engine_done: Option<Usage> = None;
        let mut saw_failure = false;

        // Pre-count tokens delivered in this step per choice so TextStopBuffer knows the
        // post-step token count when checking `min_tokens` on text deltas that precede `Tokens`.
        let step_tokens_by_choice: BTreeMap<u32, u32> = {
            let mut counts = BTreeMap::new();
            let mut cur = state.current_choice;
            for output in outputs {
                match output {
                    Output::Choice(idx) => cur = *idx,
                    Output::Tokens { ids, .. } => {
                        let entry = counts.entry(cur).or_insert(0u32);
                        *entry = entry.saturating_add(u32::try_from(ids.len()).unwrap_or(u32::MAX));
                    }
                    _ => {}
                }
            }
            counts
        };

        let flush_newly_matched = |state: &mut StopState, filtered: &mut Vec<Output>| {
            if let Some(choice) = state.choices.get_mut(&state.current_choice)
                && !choice.stopped
                && let Some(stop) = choice.matched.clone()
            {
                choice.stopped = true;
                filtered.push(Output::Finished {
                    reason: "stop".to_owned(),
                    stop: Some(stop),
                    tool_calls: choice.tool_calls,
                    usage: choice.usage(),
                });
            }
        };

        let mut i = 0;
        while i < outputs.len() {
            match &outputs[i] {
                Output::Choice(idx) => {
                    flush_newly_matched(state, &mut filtered);
                    state.current_choice = *idx;
                    filtered.push(Output::Choice(*idx));
                    i += 1;
                }
                Output::Done(usage) => {
                    flush_newly_matched(state, &mut filtered);
                    engine_done = Some(usage.clone());
                    i += 1;
                }
                Output::Failed(_) => {
                    saw_failure = true;
                    filtered.push(outputs[i].clone());
                    i += 1;
                }
                _ => {
                    let seg_start = i;
                    while i < outputs.len()
                        && !matches!(
                            outputs[i],
                            Output::Choice(_) | Output::Done(_) | Output::Failed(_)
                        )
                    {
                        i += 1;
                    }
                    let segment = &outputs[seg_start..i];
                    let cur = state.current_choice;
                    let choice = state.choices.entry(cur).or_default();
                    if choice.stopped {
                        continue;
                    }
                    let projected = choice
                        .generated_tokens
                        .saturating_add(step_tokens_by_choice.get(&cur).copied().unwrap_or(0));

                    // Look ahead for `stop_token_ids` in this segment BEFORE processing
                    // `Output::Text` / `Output::Reasoning` so stop-token text never leaks.
                    let token_hit =
                        inspect_segment_stop_token(choice.generated_tokens, segment, self);
                    let mut text_stop_emitted_bytes: Option<usize> = None;
                    let mut reasoning_stop_emitted_bytes: Option<usize> = None;

                    for other in segment {
                        match other {
                            Output::Prompt {
                                token_ids,
                                prompt_tokens,
                                cached_tokens,
                                ..
                            } => {
                                choice.record_prompt(
                                    token_ids.len(),
                                    *prompt_tokens,
                                    *cached_tokens,
                                );
                                filtered.push(other.clone());
                            }
                            Output::Text(delta) => {
                                if choice.matched.is_none() {
                                    let slice = slice_delta_for_hit(delta, token_hit.as_ref());
                                    if !slice.is_empty() {
                                        let (safe, hit) =
                                            choice.text_buf.push(slice, projected, self);
                                        if !safe.is_empty() {
                                            filtered.push(Output::Text(safe.clone()));
                                        }
                                        if hit.is_some() {
                                            text_stop_emitted_bytes = Some(safe.len());
                                            choice.matched = hit;
                                        }
                                    }
                                }
                            }
                            Output::Reasoning(delta) => {
                                if choice.matched.is_none() {
                                    let slice = slice_delta_for_hit(delta, token_hit.as_ref());
                                    if !slice.is_empty() {
                                        let (safe, hit) =
                                            choice.reasoning_buf.push(slice, projected, self);
                                        if !safe.is_empty() {
                                            filtered.push(Output::Reasoning(safe.clone()));
                                        }
                                        if hit.is_some() {
                                            reasoning_stop_emitted_bytes = Some(safe.len());
                                            choice.matched = hit;
                                        }
                                    }
                                }
                            }
                            Output::ToolCall { .. } => {
                                if choice.matched.is_none() {
                                    choice.tool_calls = choice.tool_calls.saturating_add(1);
                                    filtered.push(other.clone());
                                }
                            }
                            Output::Tokens {
                                ids,
                                logprobs,
                                reasoning,
                                offset,
                            } => {
                                let before = choice.generated_tokens;
                                if choice.matched.is_none()
                                    && let Some((stop, count)) = match_stop_token(before, ids, self)
                                {
                                    choice.generated_tokens = before
                                        .saturating_add(u32::try_from(count).unwrap_or(u32::MAX));
                                    // Flush any previously held non-matching prefix before ending
                                    // on the stop token.
                                    let tail_r = choice.reasoning_buf.flush();
                                    if !tail_r.is_empty() {
                                        filtered.push(Output::Reasoning(tail_r));
                                    }
                                    let tail_c = choice.text_buf.flush();
                                    if !tail_c.is_empty() {
                                        filtered.push(Output::Text(tail_c));
                                    }
                                    let kept = if self.include_stop {
                                        count
                                    } else {
                                        count.saturating_sub(1)
                                    };
                                    if kept > 0 {
                                        filtered.push(Output::Tokens {
                                            ids: ids[..kept.min(ids.len())].to_vec(),
                                            logprobs: logprobs
                                                .as_ref()
                                                .map(|rows| rows[..kept.min(rows.len())].to_vec()),
                                            reasoning: *reasoning,
                                            offset: *offset,
                                        });
                                    }
                                    choice.matched = Some(stop);
                                } else {
                                    choice.generated_tokens = before.saturating_add(
                                        u32::try_from(ids.len()).unwrap_or(u32::MAX),
                                    );
                                    let stop_bytes = if *reasoning {
                                        reasoning_stop_emitted_bytes
                                    } else {
                                        text_stop_emitted_bytes
                                    };
                                    match stop_bytes {
                                        Some(emitted) => {
                                            if let Some(trimmed) = trim_stream_tokens_at_stop(
                                                ids,
                                                logprobs.as_deref(),
                                                *reasoning,
                                                *offset,
                                                emitted,
                                                self.include_stop,
                                            ) {
                                                filtered.push(trimmed);
                                            }
                                        }
                                        None if choice.matched.is_none() => {
                                            filtered.push(other.clone());
                                        }
                                        None => {}
                                    }
                                }
                            }
                            Output::Finished { .. } => {
                                if choice.matched.is_none() {
                                    let tail_r = choice.reasoning_buf.flush();
                                    if !tail_r.is_empty() {
                                        filtered.push(Output::Reasoning(tail_r));
                                    }
                                    let tail_c = choice.text_buf.flush();
                                    if !tail_c.is_empty() {
                                        filtered.push(Output::Text(tail_c));
                                    }
                                    choice.stopped = true;
                                    filtered.push(other.clone());
                                }
                            }
                            _ => {
                                if choice.matched.is_none() {
                                    filtered.push(other.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        flush_newly_matched(state, &mut filtered);

        let any_matched = state.any_matched();
        let ended = saw_failure
            || engine_done.is_some()
            || (any_matched && state.all_stopped(expected_choices));
        if !saw_failure && ended {
            let done_usage = if !any_matched && let Some(usage) = engine_done {
                usage
            } else {
                state.total_usage()
            };
            filtered.push(Output::Done(done_usage));
        }

        let body = format_stream_chunk(&filtered);
        let mut bytes = http::encode_chunk(&body);
        if ended {
            bytes.extend_from_slice(http::FINAL_CHUNK);
            return Response::finished(bytes);
        }
        continuing(Response::more(bytes), &(fields, state), true)
    }
}

/// Per-choice incremental state for requests with active protocol stop conditions.
#[derive(Default, Serialize, Deserialize)]
struct ChoiceStopState {
    prompt_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    tool_calls: u32,
    text_buf: TextStopBuffer,
    reasoning_buf: TextStopBuffer,
    stopped: bool,
    /// Accumulated raw outputs for non-streaming requests checked step by step.
    outputs: Vec<Output>,
    /// Text/reasoning byte bounds `(is_reasoning, outputs_index, start_byte, end_byte)` for each
    /// accumulated `Output::Tokens` entry, used to trim out-of-bounds token metadata on stop.
    #[serde(default)]
    token_spans: Vec<(bool, usize, usize, usize)>,
    /// Accumulated visible text for non-streaming stop-string matching.
    text: String,
    /// Accumulated reasoning text for non-streaming stop-string matching.
    reasoning: String,
    /// Stop criterion matched by this choice, if any.
    matched: Option<Stop>,
}

impl ChoiceStopState {
    fn record_prompt(&mut self, token_count: usize, prompt_tokens: u32, cached_tokens: u32) {
        self.prompt_tokens = prompt_tokens.max(u32::try_from(token_count).unwrap_or(u32::MAX));
        self.cached_tokens = cached_tokens;
    }

    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.generated_tokens,
            cached_tokens: self.cached_tokens,
        }
    }
}

/// Per-request incremental stop state persisted across steps through [`Response::state`] and read
/// back through [`Request::state`].
#[derive(Default, Serialize, Deserialize)]
struct StopState {
    choices: BTreeMap<u32, ChoiceStopState>,
    current_choice: u32,
}

impl StopState {
    fn all_stopped(&self, expected_choices: usize) -> bool {
        self.choices.len() >= expected_choices && self.choices.values().all(|c| c.stopped)
    }

    fn any_matched(&self) -> bool {
        self.choices.values().any(|c| c.matched.is_some())
    }

    fn total_usage(&self) -> Usage {
        let mut usage = Usage::default();
        for choice in self.choices.values() {
            usage.prompt_tokens = usage.prompt_tokens.saturating_add(choice.prompt_tokens);
            usage.cached_tokens = usage.cached_tokens.saturating_add(choice.cached_tokens);
            usage.completion_tokens = usage
                .completion_tokens
                .saturating_add(choice.generated_tokens);
        }
        usage
    }
}

/// Merges unstated sampling defaults from `generation_config.json` into a JSON request object.
///
/// Only fills fields that are absent or `null` in `body`. When `apply_max_new_tokens` is true
/// (chat completions), the checkpoint's `max_new_tokens` is stated as the request's
/// `max_new_tokens` if the client stated neither `max_tokens` nor `max_completion_tokens`: a
/// default the room the context leaves caps ([`TokenBound::Remaining`]), unlike a bound the client
/// states, which the base refuses when the context cannot hold it.
///
/// [`TokenBound::Remaining`]: hlse::request::TokenBound::Remaining
pub(crate) fn merge_generation_defaults(
    body: &mut Value,
    generation_config: &[u8],
    apply_max_new_tokens: bool,
) {
    if generation_config.is_empty() {
        return;
    }
    let Ok(Value::Object(cfg)) = serde_json::from_slice::<Value>(generation_config) else {
        return;
    };
    let Some(map) = body.as_object_mut() else {
        return;
    };

    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
    ] {
        if is_unset(map, key)
            && let Some(val) = cfg.get(key)
            && !val.is_null()
        {
            map.insert(key.to_owned(), val.clone());
        }
    }
    if apply_max_new_tokens
        && is_unset(map, "max_tokens")
        && is_unset(map, "max_completion_tokens")
        && is_unset(map, "max_new_tokens")
        && let Some(val) = cfg.get("max_new_tokens")
        && !val.is_null()
    {
        map.insert("max_new_tokens".to_owned(), val.clone());
    }
}

/// The `max_tokens` OpenAI's text completion endpoint takes for a request that leaves the field
/// out (a stated `null` leaves the completion bounded by the context alone, as vLLM reads it).
pub(crate) const DEFAULT_COMPLETION_MAX_TOKENS: u32 = 16;

/// States OpenAI's default `max_tokens` ([`DEFAULT_COMPLETION_MAX_TOKENS`]) in a completion
/// request `body` that leaves the field out.
pub(crate) fn state_completion_max_tokens(body: &mut Value) {
    let Some(map) = body.as_object_mut() else {
        return;
    };
    if !map.contains_key("max_tokens") {
        map.insert(
            "max_tokens".to_owned(),
            Value::from(DEFAULT_COMPLETION_MAX_TOKENS),
        );
    }
}

fn is_unset(map: &Map<String, Value>, key: &str) -> bool {
    matches!(map.get(key), None | Some(Value::Null))
}

/// Finds the earliest occurrence of any stop string in `text`.
fn find_stop_string(text: &str, stops: &[String]) -> Option<(String, usize)> {
    if stops.is_empty() {
        return None;
    }
    stops
        .iter()
        .filter_map(|stop| {
            text.find(stop.as_str())
                .map(|offset| (stop.clone(), offset))
        })
        .min_by_key(|(_, offset)| *offset)
}

/// Byte length of the longest trailing suffix of `text` that is a proper prefix of any stop
/// string in `stops` (so streaming holds it back until later tokens either complete or rule out
/// the match).
fn partial_stop_suffix(text: &str, stops: &[String]) -> usize {
    let mut hold = 0usize;
    for stop in stops {
        let max_prefix = stop.len().saturating_sub(1).min(text.len());
        for k in (1..=max_prefix).rev() {
            if stop.is_char_boundary(k) && text.ends_with(&stop[..k]) {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

/// Cuts `text` at `(stop, offset)`, keeping or dropping `stop` according to `include_stop`, and
/// returns the retained byte length.
fn cut_at_stop(text: &mut String, stop: &str, offset: usize, include_stop: bool) -> usize {
    let keep = if include_stop {
        offset.saturating_add(stop.len())
    } else {
        offset
    };
    let clamped = text.floor_char_boundary(keep.min(text.len()));
    text.truncate(clamped);
    clamped
}

/// Lookahead result when a step's `Output::Tokens` triggers `stop_token_ids`.
struct SegmentTokenHit {
    /// Kept prefix byte length for the step's text delta (`None` means keep full delta).
    kept_text_bytes: Option<usize>,
}

/// Inspects a single choice segment's `Output::Tokens` before processing its `Text`/`Reasoning`
/// deltas so a matched stop token never leaks its text.
fn inspect_segment_stop_token(
    before_tokens: u32,
    segment: &[Output],
    criteria: &StopCriteria,
) -> Option<SegmentTokenHit> {
    if criteria.token_ids.is_empty() {
        return None;
    }
    for output in segment {
        if let Output::Tokens { ids, logprobs, .. } = output
            && let Some((_, count)) = match_stop_token(before_tokens, ids, criteria)
        {
            let kept = if criteria.include_stop {
                count
            } else {
                count.saturating_sub(1)
            };
            let kept_text_bytes = if kept == 0 {
                Some(0)
            } else if kept >= ids.len() {
                None
            } else {
                logprobs.as_ref().map(|rows| {
                    rows[..kept.min(rows.len())]
                        .iter()
                        .filter_map(|row| row.first())
                        .map(|lp| lp.token.len())
                        .sum()
                })
            };
            return Some(SegmentTokenHit { kept_text_bytes });
        }
    }
    None
}

/// Trims `delta` to the kept text prefix when `hit` indicates a stop token fired in this step.
fn slice_delta_for_hit<'a>(delta: &'a str, hit: Option<&SegmentTokenHit>) -> &'a str {
    match hit.and_then(|h| h.kept_text_bytes) {
        None => delta,
        Some(0) => "",
        Some(limit) => {
            let clamped = delta.floor_char_boundary(limit.min(delta.len()));
            &delta[..clamped]
        }
    }
}

/// Trims accumulated `Output::Tokens` in a non-streaming `choice` after a stop string cut
/// `text` or `reasoning` to `keep_bytes`, preventing out-of-bounds `token_ids` and `logprobs`.
fn trim_choice_tokens(choice: &mut ChoiceStopState, is_reasoning: bool, keep_bytes: usize) {
    let mut cumulative_lp_bytes = 0usize;
    for &(span_reasoning, out_idx, start_b, _end_b) in &choice.token_spans {
        if span_reasoning != is_reasoning {
            continue;
        }
        let Some(Output::Tokens { ids, logprobs, .. }) = choice.outputs.get_mut(out_idx) else {
            continue;
        };
        if let Some(rows) = logprobs.as_mut() {
            let mut keep = 0usize;
            for row in rows.iter() {
                let tok_len = row.first().map_or(0, |lp| lp.token.len());
                if cumulative_lp_bytes < keep_bytes {
                    keep += 1;
                }
                cumulative_lp_bytes = cumulative_lp_bytes.saturating_add(tok_len);
            }
            ids.truncate(keep.min(ids.len()));
            rows.truncate(keep.min(rows.len()));
        } else if start_b >= keep_bytes {
            ids.clear();
        }
    }
}

/// Trims a streamed step's `Output::Tokens` when a stop string matched during the same step.
fn trim_stream_tokens_at_stop(
    ids: &[u32],
    logprobs: Option<&[Vec<Logprob>]>,
    reasoning: bool,
    offset: u32,
    emitted_bytes: usize,
    include_stop: bool,
) -> Option<Output> {
    if let Some(rows) = logprobs {
        let mut seen = 0usize;
        let mut keep = 0usize;
        for row in rows {
            let tok_len = row.first().map_or(0, |lp| lp.token.len());
            if seen < emitted_bytes {
                keep += 1;
            }
            seen = seen.saturating_add(tok_len);
        }
        if keep == 0 {
            return None;
        }
        return Some(Output::Tokens {
            ids: ids[..keep.min(ids.len())].to_vec(),
            logprobs: Some(rows[..keep.min(rows.len())].to_vec()),
            reasoning,
            offset,
        });
    }
    if emitted_bytes == 0 && !include_stop {
        return None;
    }
    Some(Output::Tokens {
        ids: ids.to_vec(),
        logprobs: None,
        reasoning,
        offset,
    })
}

/// Checks whether any token in `step_ids` (starting at `before_tokens` already generated) triggers
/// `criteria.token_ids` above `criteria.min_tokens`, returning `(stop, tokens_count_at_match)`.
fn match_stop_token(
    before_tokens: u32,
    step_ids: &[u32],
    criteria: &StopCriteria,
) -> Option<(Stop, usize)> {
    if criteria.token_ids.is_empty() {
        return None;
    }
    for (idx, &id) in step_ids.iter().enumerate() {
        let total = before_tokens.saturating_add(u32::try_from(idx + 1).unwrap_or(u32::MAX));
        if total > criteria.min_tokens && criteria.token_ids.contains(&id) {
            return Some((Stop::Token(id), idx + 1));
        }
    }
    None
}

/// Incremental text-buffer filter for one streamed field (`content` or `reasoning`): holds back
/// trailing partial stop-string prefixes until a stop matches, is ruled out, or the choice ends.
/// It is part of a request's protocol state, which the base holds between the handler's calls.
#[derive(Default, Serialize, Deserialize)]
struct TextStopBuffer {
    pending: String,
}

impl TextStopBuffer {
    /// Feeds `delta` into the buffer given the total generated tokens after this step.
    /// Returns `(emitted_safe_text, matched_stop)`.
    fn push(
        &mut self,
        delta: &str,
        total_tokens: u32,
        criteria: &StopCriteria,
    ) -> (String, Option<Stop>) {
        self.pending.push_str(delta);
        if criteria.strings.is_empty() {
            return (std::mem::take(&mut self.pending), None);
        }
        if total_tokens > criteria.min_tokens
            && let Some((stop, offset)) = find_stop_string(&self.pending, &criteria.strings)
        {
            let mut text = std::mem::take(&mut self.pending);
            cut_at_stop(&mut text, &stop, offset, criteria.include_stop);
            return (text, Some(Stop::Text(stop)));
        }
        if total_tokens >= criteria.min_tokens {
            let hold = partial_stop_suffix(&self.pending, &criteria.strings);
            let keep = self
                .pending
                .floor_char_boundary(self.pending.len().saturating_sub(hold));
            let emit = self.pending[..keep].to_owned();
            self.pending.drain(..keep);
            (emit, None)
        } else {
            (std::mem::take(&mut self.pending), None)
        }
    }

    /// Flushes any held-back suffix when generation finishes without matching a stop string.
    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}
