//! Per-choice formatting state machines for streamed and buffered (non-streaming) responses.

use hlse::handler::{Echo, Failure, Output, Stop, Usage};
use proto::request::{
    Event, FinishReason, PositionLogprobs, RejectionKind, StopReason, TokenLogprob,
};
use serde::{Deserialize, Serialize};

use crate::package::processor::Modules;
use crate::probes::Probing;

use super::super::{ChatEngine, CompletedChat, LoweredChatRequest};
use super::FormattedBatch;
#[cfg(test)]
use super::content::ProcessorBinding;
use super::content::{ContentKind, StreamContent};
use super::decode::{SpecialTokens, StreamingWindow};
use super::logprobs::{LogprobPolicy, StoredLogprob, chars};
use super::probe::ProbeClock;

/// How a choice ended, retained until every choice of its request has finished.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) struct Ended {
    pub(in super::super) reason: FinishReason,
    pub(in super::super) stop_reason: Option<StopReason>,
    pub(in super::super) prompt_tokens: usize,
    pub(in super::super) completion_tokens: usize,
}

/// The `Output::Finished` of a choice that ended as `ended`, with `tool_calls` calls and
/// `cached_tokens` of its prompt cached: why it finished in vLLM's words, the stop that ended it,
/// and its usage.
pub(in super::super) fn finished_output(
    ended: &Ended,
    tool_calls: u32,
    cached_tokens: u32,
) -> Output {
    let reason = match ended.reason {
        FinishReason::Completed | FinishReason::Eos | FinishReason::Stop => "stop",
        FinishReason::MaxTokens => "length",
        FinishReason::Cancelled | FinishReason::Aborted => "abort",
        FinishReason::Repetition => "repetition",
        FinishReason::CacheCapacity => "cache_capacity",
        FinishReason::Error => "error",
    };
    let stop = match ended.stop_reason.clone() {
        Some(StopReason::Token(id)) => Some(Stop::Token(id)),
        Some(StopReason::String(text)) => Some(Stop::Text(text)),
        None => None,
    };
    Output::Finished {
        reason: reason.to_owned(),
        stop,
        tool_calls,
        usage: Usage {
            prompt_tokens: u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX),
            completion_tokens: u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX),
            cached_tokens,
        },
    }
}

/// Whether a choice's prompt tokens count toward the request's aggregate usage.
///
/// For `n > 1` samples of one prompt, only the first sample (`sample == 0`) is [`Self::Counted`]
/// so each prompt's tokens and cached hits count once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum PromptAccounting {
    Counted,
    Shared,
}

impl PromptAccounting {
    pub(super) fn from_counts_prompt(counts: bool) -> Self {
        if counts { Self::Counted } else { Self::Shared }
    }

    pub(super) fn accumulate(self, usage: &mut Usage, ended: &Ended, cached_tokens: u32) {
        if matches!(self, Self::Counted) {
            usage.prompt_tokens = usage
                .prompt_tokens
                .saturating_add(u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX));
            usage.cached_tokens = usage.cached_tokens.saturating_add(cached_tokens);
        }
        let generated = u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX);
        usage.completion_tokens = usage.completion_tokens.saturating_add(generated);
    }
}

/// Prompt payloads held until `Output::Prompt` is emitted (first streamed step or final buffered
/// render).
#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct PendingPrompt {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    logprobs: Vec<Vec<StoredLogprob>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    echo: Option<String>,
}

impl PendingPrompt {
    fn from_lowered(lowered: &LoweredChatRequest) -> Self {
        // An echo lists the prompt's tokens, as `return_token_ids` does.
        let ids = if lowered.return_token_ids || lowered.echo.is_some() {
            lowered.generation.prompt_token_ids.clone()
        } else {
            Vec::new()
        };
        Self {
            ids,
            logprobs: Vec::new(),
            echo: lowered.echo.clone(),
        }
    }

    fn push_logprobs(&mut self, positions: &[PositionLogprobs]) {
        for pos in positions {
            self.logprobs
                .push(pos.entries.iter().map(StoredLogprob::from).collect());
        }
    }

    /// Consumes this prompt into `Output::Prompt` plus the number of listed token characters
    /// contributed by any echoed prompt tokens.
    fn into_output(
        self,
        engine: &ChatEngine,
        logprobs: LogprobPolicy,
        prompt_len: u32,
        cached_tokens: u32,
    ) -> (Output, u32) {
        let echo = self.echo.map(|text| Echo {
            text,
            tokens: logprobs.echo_tokens(engine, &self.ids),
        });
        let echoed_chars = echo.as_ref().map_or(0, |echo| chars(&echo.tokens));
        let prompt_logprobs = logprobs.decode_prompt(engine, &self.logprobs);
        (
            Output::Prompt {
                token_ids: self.ids,
                logprobs: prompt_logprobs,
                echo,
                prompt_tokens: prompt_len,
                cached_tokens,
            },
            echoed_chars,
        )
    }

    fn wire_logprobs(&self) -> Vec<PositionLogprobs> {
        self.logprobs
            .iter()
            .map(|entries| PositionLogprobs {
                entries: entries.iter().map(TokenLogprob::from).collect(),
            })
            .collect()
    }
}

/// Lifecycle of a streamed choice's prompt payload: once emitted, prompt token IDs, prompt
/// logprobs, and echo text are dropped from the session so later IPC frames never carry them.
#[derive(Debug, Serialize, Deserialize)]
enum PromptState {
    Pending(PendingPrompt),
    Emitted,
}

impl PromptState {
    fn push_logprobs(&mut self, positions: &[PositionLogprobs]) {
        if let Self::Pending(prompt) = self {
            prompt.push_logprobs(positions);
        }
    }

    /// Transitions `Pending -> Emitted` at most once, returning `(Output::Prompt, echoed_chars)`.
    fn take_output(
        &mut self,
        engine: &ChatEngine,
        logprobs: LogprobPolicy,
        prompt_len: u32,
        cached_tokens: u32,
    ) -> Option<(Output, u32)> {
        match std::mem::replace(self, Self::Emitted) {
            Self::Pending(prompt) => {
                Some(prompt.into_output(engine, logprobs, prompt_len, cached_tokens))
            }
            Self::Emitted => None,
        }
    }
}

/// Incremental formatting state owned by a streamed choice while it is still generating.
#[derive(Debug, Serialize, Deserialize)]
struct ActiveStream {
    prompt: PromptState,
    window: StreamingWindow,
    content: StreamContent,
    /// Character offset of listed token names emitted so far (`Output::Tokens::offset`).
    #[serde(default)]
    listed_chars: u32,
}

/// Lifecycle of a streamed choice: holds incremental decode/parse state while generating, then
/// drops all streaming buffers and retains only [`Ended`] once finished.
#[derive(Debug, Serialize, Deserialize)]
enum StreamState {
    Active(Box<ActiveStream>),
    Finished(Ended),
}

/// One choice of a streamed response.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct StreamedChoice {
    prompt_len: u32,
    prompt_accounting: PromptAccounting,
    logprobs: LogprobPolicy,
    special_tokens: SpecialTokens,
    /// Stop token identifiers that must not be coalesced with neighboring tokens in a single
    /// decoded step so the protocol handler can drop or keep the stop token cleanly.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    stop_token_ids: Vec<u32>,
    #[serde(default)]
    min_tokens: usize,
    timing: ProbeClock,
    state: StreamState,
}

impl StreamedChoice {
    pub(super) fn new(
        lowered: &LoweredChatRequest,
        probe_request_id: u64,
        arrived_at: u64,
    ) -> Self {
        let prompt_len =
            u32::try_from(lowered.generation.prompt_token_ids.len()).unwrap_or(u32::MAX);
        Self {
            prompt_len,
            prompt_accounting: PromptAccounting::from_counts_prompt(lowered.counts_prompt),
            logprobs: LogprobPolicy::new(
                lowered.return_logprobs,
                lowered.return_prompt_logprobs,
                lowered.tokens_by_id,
            ),
            special_tokens: SpecialTokens::from_lowered(
                lowered.skip_special_tokens,
                &lowered.delimiters,
            ),
            stop_token_ids: lowered.generation.sampling.stop_token_ids.clone(),
            min_tokens: lowered.generation.sampling.min_tokens,
            timing: ProbeClock::new(probe_request_id, lowered.generation.priority, arrived_at),
            state: StreamState::Active(Box::new(ActiveStream {
                prompt: PromptState::Pending(PendingPrompt::from_lowered(lowered)),
                window: StreamingWindow::default(),
                content: StreamContent::from_lowered(lowered),
                listed_chars: 0,
            })),
        }
    }

    pub(super) fn bind_modules(
        &mut self,
        target: &Modules,
        incompatible_predecessor: Option<&Modules>,
    ) {
        if let StreamState::Active(active) = &mut self.state {
            active.content.rebind(target, incompatible_predecessor);
        }
    }

    /// Accumulates this choice's finished usage into `usage`, returning `None` if still active.
    pub(super) fn accumulate_usage(&self, usage: &mut Usage) -> Option<()> {
        let StreamState::Finished(ended) = &self.state else {
            return None;
        };
        self.prompt_accounting
            .accumulate(usage, ended, self.timing.cached_tokens());
        Some(())
    }

    /// Applies one choice's scheduler `events`, returning the `Output` batches for each handler
    /// `respond` call (coalesced streamed steps, terminal finish, or immediate failure).
    pub(super) fn apply_events(
        &mut self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        probing: Option<&Probing>,
        events: Vec<(u64, Event)>,
        batch: &mut FormattedBatch,
    ) -> Result<Vec<Vec<Output>>, String> {
        let mut calls = Vec::new();
        // Outputs of a token run immediately followed by a non-error `Finished` in the same batch:
        // merged into one handler `respond` call as one engine step produced them.
        let mut pending: Vec<Output> = Vec::new();

        let mut i = 0;
        while i < events.len() {
            let (at_ns, event) = &events[i];
            let at_ns = *at_ns;
            match event {
                Event::Scheduled { cached_tokens, .. } => {
                    self.timing.record_scheduled(at_ns, *cached_tokens);
                }
                Event::PromptLogprobs { positions } => {
                    if let StreamState::Active(active) = &mut self.state {
                        active.prompt.push_logprobs(positions);
                    }
                }
                Event::TextToken { .. } => {
                    let StreamState::Active(active) = &mut self.state else {
                        i += 1;
                        continue;
                    };
                    // Coalesce consecutive `TextToken` (+ paired `TokenLogprobs`) events that
                    // arrived together (e.g. from one speculative verification step) into a single
                    // detokenize + parse + wasm `respond` call and a single `Handler::respond`
                    // probe span while preserving exact TTFT, ITL, and stop-string semantics.
                    let mut run_tokens: Vec<u32> = Vec::new();
                    let mut run_logprobs: Vec<Vec<StoredLogprob>> = Vec::new();
                    let mut last_tok_ns = at_ns;
                    while let Some((tok_ns, Event::TextToken { id: token, logprob })) =
                        events.get(i)
                    {
                        let token = *token;
                        let is_stop_token = !self.stop_token_ids.is_empty()
                            && active.window.total_tokens() >= self.min_tokens
                            && self.stop_token_ids.contains(&token);
                        // Do not coalesce a stop token with preceding tokens so the handler
                        // sees the stop token in isolation and can suppress its decoded text.
                        if is_stop_token && !run_tokens.is_empty() {
                            i -= 1;
                            break;
                        }
                        last_tok_ns = *tok_ns;
                        active.window.push(token);
                        run_tokens.push(token);
                        if let Some(fallback_lp) = self.logprobs.fallback_entry(token, *logprob) {
                            run_logprobs.push(fallback_lp);
                        }
                        // Coalesce immediately following `TokenLogprobs` for the same token so
                        // streamed SSE chunks carry both delta and logprobs in one event.
                        if let Some((
                            _,
                            Event::TokenLogprobs {
                                id: lid,
                                candidates,
                            },
                        )) = events.get(i + 1)
                            && *lid == token
                        {
                            i += 1;
                            if self.logprobs.wants_generated() {
                                let stored: Vec<StoredLogprob> =
                                    candidates.iter().map(StoredLogprob::from).collect();
                                if let Some(last) = run_logprobs.last_mut() {
                                    *last = stored;
                                } else {
                                    run_logprobs.push(stored);
                                }
                            }
                        }

                        if is_stop_token
                            || !matches!(events.get(i + 1), Some((_, Event::TextToken { .. })))
                        {
                            break;
                        }
                        i += 1;
                    }

                    if !run_tokens.is_empty() {
                        let generated =
                            u32::try_from(active.window.total_tokens()).unwrap_or(u32::MAX);
                        self.timing.close_token_span(
                            probing,
                            self.prompt_len,
                            generated,
                            last_tok_ns,
                            run_tokens.clone(),
                        );

                        let step_outputs =
                            self.emit_step(engine, fallback, run_tokens, run_logprobs)?;
                        let ends = matches!(
                            events.get(i + 1),
                            Some((_, Event::Finished { reason, .. }))
                                if *reason != FinishReason::Error
                        );
                        if ends {
                            pending = step_outputs;
                        } else {
                            calls.push(step_outputs);
                        }
                    }
                }
                Event::Finished {
                    reason,
                    stop_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    if *reason == FinishReason::Error {
                        calls.push(failure(
                            500,
                            "server_error",
                            "engine execution failed".to_owned(),
                        ));
                        return Ok(calls);
                    }
                    if matches!(self.state, StreamState::Finished(_)) {
                        i += 1;
                        continue;
                    }

                    let ended = Ended {
                        reason: reason.clone(),
                        stop_reason: stop_reason.clone(),
                        prompt_tokens: *prompt_tokens,
                        completion_tokens: *completion_tokens,
                    };
                    let end_samples = self.timing.close_finish_span(probing, &ended, at_ns);
                    batch.samples.extend(end_samples);

                    let cached = self.timing.cached_tokens();
                    let mut final_outputs = std::mem::take(&mut pending);
                    let tool_calls = match std::mem::replace(
                        &mut self.state,
                        StreamState::Finished(ended.clone()),
                    ) {
                        StreamState::Active(mut active) => {
                            if let Some((prompt_out, echoed)) = active.prompt.take_output(
                                engine,
                                self.logprobs,
                                self.prompt_len,
                                cached,
                            ) {
                                active.listed_chars = active.listed_chars.saturating_add(echoed);
                                final_outputs.push(prompt_out);
                            }
                            let step = active.window.advance(engine, &self.special_tokens, true);
                            let (deltas, _) = active
                                .content
                                .apply_decode_step(engine, fallback, step, true)?;
                            final_outputs.extend(deltas);
                            active.content.emitted_tool_count()
                        }
                        StreamState::Finished(_) => 0,
                    };
                    final_outputs.push(finished_output(&ended, tool_calls, cached));
                    calls.push(final_outputs);
                }
                Event::Rejected { kind, message } => {
                    calls.push(rejection_failure(kind, message.clone()));
                    return Ok(calls);
                }
                Event::Error { message } => {
                    calls.push(failure(500, "server_error", message.clone()));
                    return Ok(calls);
                }
                _ => {}
            }
            i += 1;
        }
        Ok(calls)
    }

    /// Formats one coalesced streamed step: pending `Output::Prompt` on the first step, text /
    /// reasoning / tool deltas, and `Output::Tokens` with decoded logprobs and character offset.
    fn emit_step(
        &mut self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        run_tokens: Vec<u32>,
        run_logprobs: Vec<Vec<StoredLogprob>>,
    ) -> Result<Vec<Output>, String> {
        let StreamState::Active(active) = &mut self.state else {
            return Ok(Vec::new());
        };
        let mut outputs = Vec::new();
        // A streamed response states its prompt with its first tokens so the first event a client
        // reads is its first token's.
        if let Some((prompt_out, echoed)) = active.prompt.take_output(
            engine,
            self.logprobs,
            self.prompt_len,
            self.timing.cached_tokens(),
        ) {
            active.listed_chars = active.listed_chars.saturating_add(echoed);
            outputs.push(prompt_out);
        }

        let step = active.window.advance(engine, &self.special_tokens, false);
        let (deltas, in_reasoning) = active
            .content
            .apply_decode_step(engine, fallback, step, false)?;
        outputs.extend(deltas);

        let token_logprobs = self.logprobs.decode_generated(engine, &run_logprobs);
        // A listed position names its sampled token first.
        let offset = active.listed_chars;
        if let Some(rows) = &token_logprobs {
            let names: Vec<String> = rows
                .iter()
                .filter_map(|row| row.first().map(|sampled| sampled.token.clone()))
                .collect();
            active.listed_chars = active.listed_chars.saturating_add(chars(&names));
        }
        outputs.push(Output::Tokens {
            ids: run_tokens,
            logprobs: token_logprobs,
            reasoning: in_reasoning,
            offset,
        });
        Ok(outputs)
    }

    #[cfg(test)]
    pub(super) fn processor(&self) -> Option<&ProcessorBinding> {
        match &self.state {
            StreamState::Active(active) => active.content.processor(),
            StreamState::Finished(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn set_processor(&mut self, binding: ProcessorBinding) {
        if let StreamState::Active(active) = &mut self.state {
            active.content.set_processor(binding);
        }
    }

    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        matches!(self.state, StreamState::Finished(_))
    }

    #[cfg(test)]
    pub(super) fn prompt_emitted(&self) -> bool {
        match &self.state {
            StreamState::Active(active) => matches!(active.prompt, PromptState::Emitted),
            StreamState::Finished(_) => true,
        }
    }
}

/// Accumulated generated tokens and paired candidate logprobs for a buffered choice.
#[derive(Debug, Default, Serialize, Deserialize)]
struct TokenBuffer {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    token_logprobs: Vec<Vec<StoredLogprob>>,
}

impl TokenBuffer {
    fn push_token(&mut self, token: u32, logprob: Option<f32>, policy: LogprobPolicy) {
        self.tokens.push(token);
        if let Some(entry) = policy.fallback_entry(token, logprob) {
            self.token_logprobs.push(entry);
        }
    }

    fn record_logprobs(&mut self, token: u32, candidates: &[TokenLogprob], policy: LogprobPolicy) {
        if !policy.wants_generated() {
            return;
        }
        let stored: Vec<StoredLogprob> = candidates.iter().map(StoredLogprob::from).collect();
        if self.tokens.last().copied() == Some(token)
            && let Some(last) = self.token_logprobs.last_mut()
        {
            *last = stored;
        } else {
            self.token_logprobs.push(stored);
        }
    }

    fn len(&self) -> usize {
        self.tokens.len()
    }

    fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn wire_logprobs(&self) -> Vec<Vec<TokenLogprob>> {
        self.token_logprobs
            .iter()
            .map(|row| row.iter().map(TokenLogprob::from).collect())
            .collect()
    }
}

/// Lifecycle of a buffered (non-streaming) choice.
#[derive(Debug, Serialize, Deserialize)]
enum BufferedState {
    Collecting,
    Finished(Ended),
}

/// One choice of a buffered (non-streaming) response: accumulates all tokens and logprobs until
/// every choice of its request has finished, then formats once in index order.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct BufferedChoice {
    prompt_len: u32,
    prompt_accounting: PromptAccounting,
    logprobs: LogprobPolicy,
    special_tokens: SpecialTokens,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    stop_token_ids: Vec<u32>,
    #[serde(default)]
    include_stop_str_in_output: bool,
    #[serde(default)]
    min_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stopped_by_token: Option<u32>,
    content: ContentKind,
    timing: ProbeClock,
    prompt: PendingPrompt,
    generated: TokenBuffer,
    state: BufferedState,
}

impl BufferedChoice {
    pub(super) fn new(
        lowered: &LoweredChatRequest,
        probe_request_id: u64,
        arrived_at: u64,
    ) -> Self {
        let prompt_len =
            u32::try_from(lowered.generation.prompt_token_ids.len()).unwrap_or(u32::MAX);
        Self {
            prompt_len,
            prompt_accounting: PromptAccounting::from_counts_prompt(lowered.counts_prompt),
            logprobs: LogprobPolicy::new(
                lowered.return_logprobs,
                lowered.return_prompt_logprobs,
                lowered.tokens_by_id,
            ),
            special_tokens: SpecialTokens::from_lowered(
                lowered.skip_special_tokens,
                &lowered.delimiters,
            ),
            stop_token_ids: lowered.generation.sampling.stop_token_ids.clone(),
            include_stop_str_in_output: lowered.generation.sampling.include_stop_str_in_output,
            min_tokens: lowered.generation.sampling.min_tokens,
            stopped_by_token: None,
            content: ContentKind::from_lowered(lowered),
            timing: ProbeClock::new(probe_request_id, lowered.generation.priority, arrived_at),
            prompt: PendingPrompt::from_lowered(lowered),
            generated: TokenBuffer::default(),
            state: BufferedState::Collecting,
        }
    }

    pub(super) fn bind_modules(
        &mut self,
        target: &Modules,
        incompatible_predecessor: Option<&Modules>,
    ) {
        self.content.rebind(target, incompatible_predecessor);
    }

    /// Accumulates this choice's finished usage into `usage`, returning `None` if still active.
    pub(super) fn accumulate_usage(&self, usage: &mut Usage) -> Option<()> {
        let BufferedState::Finished(ended) = &self.state else {
            return None;
        };
        self.prompt_accounting
            .accumulate(usage, ended, self.timing.cached_tokens());
        Some(())
    }

    /// Accumulates one choice's scheduler `events`, returning immediate failure outputs only if
    /// the choice failed or was rejected.
    pub(super) fn apply_events(
        &mut self,
        probing: Option<&Probing>,
        events: Vec<(u64, Event)>,
        batch: &mut FormattedBatch,
    ) -> Vec<Vec<Output>> {
        let mut calls = Vec::new();
        let mut i = 0;
        while i < events.len() {
            let (at_ns, event) = &events[i];
            let at_ns = *at_ns;
            match event {
                Event::Scheduled { cached_tokens, .. } => {
                    self.timing.record_scheduled(at_ns, *cached_tokens);
                }
                Event::PromptLogprobs { positions } => {
                    if matches!(self.state, BufferedState::Collecting) {
                        self.prompt.push_logprobs(positions);
                    }
                }
                Event::TextToken { id: token, logprob } => {
                    if !matches!(self.state, BufferedState::Collecting)
                        || self.stopped_by_token.is_some()
                    {
                        i += 1;
                        continue;
                    }
                    let token = *token;
                    let is_stop_token = !self.stop_token_ids.is_empty()
                        && self.generated.len() >= self.min_tokens
                        && self.stop_token_ids.contains(&token);
                    let keep_token = !is_stop_token || self.include_stop_str_in_output;
                    if keep_token {
                        self.generated.push_token(token, *logprob, self.logprobs);
                    }
                    // Pair immediately following `TokenLogprobs` for the same token.
                    if let Some((
                        _,
                        Event::TokenLogprobs {
                            id: lid,
                            candidates,
                        },
                    )) = events.get(i + 1)
                        && *lid == token
                    {
                        i += 1;
                        if keep_token {
                            self.generated
                                .record_logprobs(token, candidates, self.logprobs);
                        }
                    }
                    if is_stop_token {
                        self.stopped_by_token = Some(token);
                    }
                    if keep_token {
                        // A non-streaming choice receives its whole response in one batch once it
                        // ended, so each token closes its own probe span at the timestamp it
                        // reached the daemon to preserve TTFT and ITL measurements.
                        let generated = u32::try_from(self.generated.len()).unwrap_or(u32::MAX);
                        self.timing.close_token_span(
                            probing,
                            self.prompt_len,
                            generated,
                            at_ns,
                            vec![token],
                        );
                    }
                }
                Event::TokenLogprobs {
                    id: token,
                    candidates,
                } => {
                    if matches!(self.state, BufferedState::Collecting)
                        && self.stopped_by_token.is_none()
                    {
                        self.generated
                            .record_logprobs(*token, candidates, self.logprobs);
                    }
                }
                Event::Finished {
                    reason,
                    stop_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    if *reason == FinishReason::Error {
                        calls.push(failure(
                            500,
                            "server_error",
                            "engine execution failed".to_owned(),
                        ));
                        return calls;
                    }
                    if matches!(self.state, BufferedState::Finished(_)) {
                        i += 1;
                        continue;
                    }
                    let (final_reason, final_stop, final_completion_tokens) =
                        if let Some(stop_tok) = self.stopped_by_token {
                            (
                                FinishReason::Stop,
                                Some(StopReason::Token(stop_tok)),
                                self.generated.len(),
                            )
                        } else {
                            (reason.clone(), stop_reason.clone(), *completion_tokens)
                        };
                    let ended = Ended {
                        reason: final_reason,
                        stop_reason: final_stop,
                        prompt_tokens: *prompt_tokens,
                        completion_tokens: final_completion_tokens,
                    };
                    let end_samples = self.timing.close_finish_span(probing, &ended, at_ns);
                    batch.samples.extend(end_samples);
                    self.state = BufferedState::Finished(ended);
                }
                Event::Rejected { kind, message } => {
                    calls.push(rejection_failure(kind, message.clone()));
                    return calls;
                }
                Event::Error { message } => {
                    calls.push(failure(500, "server_error", message.clone()));
                    return calls;
                }
                _ => {}
            }
            i += 1;
        }
        calls
    }

    /// Renders every output of this finished buffered choice via [`ChatEngine::build_outputs`].
    pub(super) fn build_outputs(
        &self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
    ) -> Vec<Output> {
        let BufferedState::Finished(ended) = &self.state else {
            return Vec::new();
        };
        let token_logprobs = self.generated.wire_logprobs();
        let prompt_logprobs = self.prompt.wire_logprobs();
        let (skip_special_tokens, delimiters) = self.special_tokens.as_decode_args();
        let (message, reasoning, modules, tools) = match &self.content {
            ContentKind::PlainText => (false, false, None, None),
            ContentKind::ChatMessage(spec) => (
                true,
                spec.starts_in_reasoning(),
                spec.modules(),
                spec.tools(),
            ),
        };
        engine.build_outputs(
            CompletedChat {
                prompt_ids: &self.prompt.ids,
                reasoning,
                modules,
                tokens: self.generated.tokens(),
                token_logprobs: &token_logprobs,
                prompt_logprobs: &prompt_logprobs,
                return_logprobs: self.logprobs.wants_generated(),
                return_prompt_logprobs: self.logprobs.wants_prompt(),
                skip_special_tokens,
                delimiters,
                tools,
                reason: ended.reason.clone(),
                stop_reason: ended.stop_reason.clone(),
                prompt_tokens: ended.prompt_tokens,
                completion_tokens: ended.completion_tokens,
                cached_tokens: self.timing.cached_tokens(),
                message,
                echo: self.prompt.echo.as_deref(),
                tokens_by_id: self.logprobs.tokens_by_id(),
            },
            fallback,
        )
    }

    #[cfg(test)]
    pub(super) fn processor(&self) -> Option<&ProcessorBinding> {
        self.content.processor()
    }

    #[cfg(test)]
    pub(super) fn set_processor(&mut self, binding: ProcessorBinding) {
        self.content.set_processor(binding);
    }

    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        matches!(self.state, BufferedState::Finished(_))
    }
}

fn failure(status: u16, code: &str, message: String) -> Vec<Output> {
    vec![Output::Failed(Failure {
        status,
        code: code.to_owned(),
        message,
        param: None,
    })]
}

fn rejection_failure(kind: &RejectionKind, message: String) -> Vec<Output> {
    let (status, code) = match kind {
        RejectionKind::Invalid => (400, "invalid_request_error"),
        RejectionKind::Overloaded => (503, "server_overloaded"),
        RejectionKind::Rejected => (503, "request_rejected"),
    };
    failure(status, code, message)
}
