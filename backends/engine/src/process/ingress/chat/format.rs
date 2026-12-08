//! Response formatting: the session a request's events are formatted under between the daemon
//! and any serving engine ([`ChatFormatSession`]), and the outputs a protocol handler renders
//! from them (text, log-probabilities, the parsed message and the finish).

use hlse::handler::{Echo, Failure, Logprob, Output, Stop, Usage};
use hlse::processor::Completion;
use proto::request::{
    Event, FinishReason, PositionLogprobs, RejectionKind, StopReason, TokenLogprob, wire,
};
use serde::{Deserialize, Serialize};
use service::span::{self, Stage};

use crate::package::processor::Modules;

use super::{ChatEngine, CompletedChat, LoweredChatRequest, default_true, next_tool_call_id};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredLogprob {
    token_id: u32,
    logprob: f32,
    rank: u32,
}

impl From<&TokenLogprob> for StoredLogprob {
    fn from(entry: &TokenLogprob) -> Self {
        Self {
            token_id: entry.token_id,
            logprob: entry.logprob,
            rank: entry.rank,
        }
    }
}

impl From<&StoredLogprob> for TokenLogprob {
    fn from(entry: &StoredLogprob) -> Self {
        Self {
            token_id: entry.token_id,
            logprob: entry.logprob,
            rank: entry.rank,
        }
    }
}

/// Self-contained opaque chat formatting state carried between the daemon and any serving engine
/// across `HandleBytes` and `FormatEvents`, surviving mid-stream epoch switches without pinning
/// per-request state to one engine process.
///
/// The session stays O(1) in prompt size for ordinary requests: `handler_request` is stripped of
/// its raw HTTP body via `Request::accepted()`, the processor's statement of the prompt is one flag
/// (`reasoning`), and `prompt_ids` is populated only when the caller requested `return_token_ids`
/// (and cleared once streamed `Output::Prompt` has been emitted).
///
/// `handler_request` also holds the protocol state the handler's last `respond` kept
/// (`Request::state`), so each call continues from the request's own earlier calls whichever
/// handler instance, or engine process, serves it.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ChatFormatSession {
    pub(super) handler_key: String,
    pub(super) handler_request: hlse::request::Request,
    pub(super) prompt_len: u32,
    /// Whether the completion begins inside the message's reasoning.
    #[serde(default)]
    pub(super) reasoning: bool,
    /// The generation whose processor rendered the prompt and parses the completion.
    #[serde(default)]
    pub(super) modules: Option<Modules>,
    /// The SDK ABI identity (`hlse::abi::IDENTITY`) of the engine build that created or last
    /// rebound this session; `None` for sessions serialized by an earlier build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) abi_identity: Option<String>,
    pub(super) prompt_ids: Vec<u32>,
    pub(super) tokens: Vec<u32>,
    token_logprobs: Vec<Vec<StoredLogprob>>,
    prompt_logprobs: Vec<Vec<StoredLogprob>>,
    cached_tokens: u32,
    scheduled_once: bool,
    prompt_emitted: bool,
    return_logprobs: bool,
    return_prompt_logprobs: bool,
    skip_special_tokens: bool,
    /// The special tokens every decode of the session keeps for the processor's parse
    /// ([`LoweredChatRequest::delimiters`]). The session carries them, so every engine that
    /// formats it decodes alike; a session that states none (one of a completion, or one an
    /// earlier build encoded) decodes as the request asks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    delimiters: Vec<u32>,
    /// The tools the model may call, as a JSON array.
    #[serde(default)]
    tools: Option<String>,
    streamed: bool,
    priority: i32,
    probe_request_id: u64,
    arrived_at: u64,
    admitted_at: Option<u64>,
    emitted_at: u64,
    emitted_reasoning_len: usize,
    emitted_content_len: usize,
    emitted_tools: Vec<(String, usize)>,
    /// Number of leading tokens already incrementally decoded and trimmed from `tokens` during
    /// streaming so `tokens` stays O(1) instead of growing with generation length.
    #[serde(default)]
    trimmed_tokens: usize,
    /// Number of leading tokens in `tokens` already incrementally decoded during streaming.
    #[serde(default)]
    decoded_prefix_tokens: usize,
    /// Accumulated decoded prefix for `tokens[..decoded_prefix_tokens]` when `message == true`.
    #[serde(default)]
    decoded_text: String,
    /// Whether the generated text is parsed into a chat message: a chat message opens (its role)
    /// once the request is scheduled, while a completion's text first responds with its first
    /// tokens. A session an earlier build encoded is a chat's.
    #[serde(default = "default_true")]
    message: bool,
    /// The prompt's text the response echoes, until it was emitted.
    #[serde(default)]
    echo: Option<String>,
    /// Whether listed tokens are named by their identifiers (`return_tokens_as_token_ids`).
    #[serde(default)]
    tokens_by_id: bool,
    /// The characters of the token names listed so far (`Output::Tokens::offset`).
    #[serde(default)]
    listed_chars: u32,
    /// The choice of the response the session formats, `prompt * n + sample`.
    #[serde(default)]
    choice: u32,
    /// Whether the choice's prompt counts toward the request's usage: the choice of its prompt's
    /// first sample, so each prompt's tokens count once.
    #[serde(default = "default_true")]
    counts_prompt: bool,
    /// How the choice ended, once it did.
    #[serde(default)]
    ended: Option<Ended>,
    /// The response's further choices, after the first, which this session (the first's) holds
    /// for a request of several (a completion of several prompts or samples).
    #[serde(default)]
    others: Vec<ChatFormatSession>,
    /// The trace id the request's spans name, 0 for a request nothing traces.
    #[serde(default)]
    trace: u64,
    /// The ID the request runs under, which the response's head states in its `X-Request-Id`
    /// (`server_config.request_id_headers`, `handlers::with_request_id`); `None` when the
    /// listener states none.
    #[serde(default)]
    pub(crate) request_id: Option<String>,
}

impl ChatFormatSession {
    /// The formatting session of the response to one request whose choices' sessions are
    /// `first` and `others`, in index order: the first choice's, holding the others'.
    pub(crate) fn response(mut first: Self, others: Vec<Self>) -> Self {
        first.choice = 0;
        first.others = others
            .into_iter()
            .zip(1..)
            .map(|(mut session, choice)| {
                session.choice = choice;
                session
            })
            .collect();
        first
    }

    /// Initializes a new opaque formatting session from a lowered chat request.
    pub(crate) fn new(
        handler_key: String,
        handler_request: hlse::request::Request,
        lowered: &LoweredChatRequest,
        probe_request_id: u64,
        arrived_at: u64,
    ) -> Self {
        let streamed = handler_request.is_streamed();
        let prompt_len =
            u32::try_from(lowered.generation.prompt_token_ids.len()).unwrap_or(u32::MAX);
        // An echo lists the prompt's tokens, as `return_token_ids` does.
        let prompt_ids = if lowered.return_token_ids || lowered.echo.is_some() {
            lowered.generation.prompt_token_ids.clone()
        } else {
            Vec::new()
        };
        Self {
            handler_key,
            streamed,
            handler_request: handler_request.accepted(),
            prompt_len,
            reasoning: lowered.reasoning,
            modules: Some(lowered.modules.clone()),
            abi_identity: Some(hlse::abi::IDENTITY.to_owned()),
            prompt_ids,
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            cached_tokens: 0,
            scheduled_once: false,
            prompt_emitted: false,
            return_logprobs: lowered.return_logprobs,
            return_prompt_logprobs: lowered.return_prompt_logprobs,
            skip_special_tokens: lowered.skip_special_tokens,
            delimiters: lowered.delimiters.clone(),
            tools: lowered.tools.clone(),
            priority: lowered.generation.priority,
            probe_request_id,
            arrived_at,
            admitted_at: None,
            emitted_at: arrived_at,
            emitted_reasoning_len: 0,
            emitted_content_len: 0,
            emitted_tools: Vec::new(),
            trimmed_tokens: 0,
            decoded_prefix_tokens: 0,
            decoded_text: String::new(),
            message: lowered.message,
            echo: lowered.echo.clone(),
            tokens_by_id: lowered.tokens_by_id,
            listed_chars: 0,
            choice: 0,
            counts_prompt: lowered.counts_prompt,
            ended: None,
            others: Vec::new(),
            trace: lowered.generation.trace,
            request_id: None,
        }
    }

    /// Binds the processor generation for any choice whose session either omits one, carries a
    /// different SDK ABI identity than this engine's (`hlse::abi::IDENTITY`), or names a
    /// predecessor generation whose SDK ABI identity did not match this engine's. Such migrated
    /// continuation sessions switch immediately to `target` (this engine's already-loaded
    /// processor) without compiling or opening incompatible predecessor modules.
    pub(crate) fn bind_modules(
        &mut self,
        target: &Modules,
        incompatible_predecessor: Option<&Modules>,
    ) {
        let incompatible_abi = self
            .abi_identity
            .as_deref()
            .is_some_and(|id| id != hlse::abi::IDENTITY);
        let legacy_incompatible = self.abi_identity.is_none()
            && incompatible_predecessor
                .is_some_and(|predecessor| self.modules.as_ref() == Some(predecessor));
        if self.modules.is_none() || incompatible_abi || legacy_incompatible {
            self.modules = Some(target.clone());
            self.abi_identity = Some(hlse::abi::IDENTITY.to_owned());
        }
        for other in &mut self.others {
            other.bind_modules(target, incompatible_predecessor);
        }
    }

    /// Total number of tokens generated so far, including any leading prefix trimmed after
    /// incremental streaming decode.
    fn total_tokens(&self) -> usize {
        self.trimmed_tokens.saturating_add(self.tokens.len())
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
    /// The name a listed token goes by: `token_id:<id>` when the request names tokens by their
    /// identifiers, its text decoded alone otherwise.
    pub(super) fn token_name(&self, token_id: u32, by_id: bool) -> String {
        if by_id {
            format!("token_id:{token_id}")
        } else {
            self.decode_single_token(token_id)
        }
    }

    fn decode_single_token(&self, token_id: u32) -> String {
        if let Some(tokenizer) = &self.tokenizer {
            // Decode each logprob candidate individually with `skip_special_tokens = false` so
            // special tokens keep their literal representation and never collide as empty keys.
            tokenizer
                .decode(&[token_id], false, &[])
                .unwrap_or_else(|_| format!("token_id:{token_id}"))
        } else {
            u8::try_from(token_id)
                .map(|b| String::from_utf8_lossy(&[b]).into_owned())
                .unwrap_or_else(|_| format!("token_id:{token_id}"))
        }
    }

    pub(super) fn decode_candidates(&self, entries: &[TokenLogprob], by_id: bool) -> Vec<Logprob> {
        entries
            .iter()
            .map(|entry| Logprob {
                token_id: entry.token_id,
                token: self.token_name(entry.token_id, by_id),
                logprob: entry.logprob,
                rank: entry.rank,
            })
            .collect()
    }

    /// The `Output::Prompt` a streamed `session` states with its first output: the prompt's
    /// tokens when the request lists them, and its echo with the prompt's scores. The session
    /// gives up the prompt's tokens and text once stated, so it never carries a long prompt
    /// through later formatting, and counts the echoed tokens' names among the listed tokens.
    fn prompt_output(&self, session: &mut ChatFormatSession) -> Output {
        session.prompt_emitted = true;
        let token_ids = std::mem::take(&mut session.prompt_ids);
        let by_id = session.tokens_by_id;
        let echo = session.echo.take().map(|text| Echo {
            text,
            tokens: if session.return_logprobs {
                token_ids
                    .iter()
                    .map(|&id| self.token_name(id, by_id))
                    .collect()
            } else {
                Vec::new()
            },
        });
        if let Some(echo) = &echo {
            session.listed_chars = session.listed_chars.saturating_add(chars(&echo.tokens));
        }

        let scores = std::mem::take(&mut session.prompt_logprobs);
        let logprobs = session.return_prompt_logprobs.then(|| {
            scores
                .iter()
                .map(|row| {
                    let entries: Vec<TokenLogprob> = row.iter().map(TokenLogprob::from).collect();
                    self.decode_candidates(&entries, by_id)
                })
                .collect()
        });
        Output::Prompt {
            token_ids,
            logprobs,
            echo,
            prompt_tokens: session.prompt_len,
            cached_tokens: session.cached_tokens,
        }
    }

    /// The message `text` parses into: for a chat message, the processor of the generation
    /// `modules` names parses it, from the region the prompt ended in and against the tools
    /// the model may call (`prompt`); text that is no message (a completion's) is its content
    /// alone. A text still generating (`finished` false) holds back what a later token may turn
    /// into a delimiter.
    pub(super) fn parse_message(
        &self,
        modules: Option<&Modules>,
        fallback: Option<&Modules>,
        (reasoning, tools): (bool, Option<&str>),
        text: &str,
        message: bool,
        finished: bool,
    ) -> Result<ParsedMessage, String> {
        if !message {
            return Ok(ParsedMessage {
                content: text.to_owned(),
                ..ParsedMessage::default()
            });
        }
        let modules = modules
            .or(fallback)
            .ok_or("the request names no processor of its message")?;
        let completion =
            Completion::new(text, finished, reasoning).with_tools(tools.map(str::to_owned));
        let json = self.processors.parse(modules, fallback, &completion)?;
        ParsedMessage::read(&json)
    }

    /// Decodes `session.tokens` into the prefix safe to emit during streaming: holds back any
    /// trailing U+FFFD (incomplete multi-byte UTF-8) until `finished`.
    fn safe_streaming_text(&self, session: &ChatFormatSession, finished: bool) -> String {
        let mut text = self.decode_tokens(
            &session.tokens,
            session.skip_special_tokens,
            &session.delimiters,
        );
        if !finished {
            while text.ends_with('\u{FFFD}') {
                text.pop();
            }
        }
        text
    }

    /// Incrementally decodes newly appended `session.tokens` in O(1) time per step using a
    /// bounded BPE prefix context window, holding back incomplete trailing UTF-8 sequences until
    /// `finished`. Falls back to full-sequence decoding if a migrated session has uninitialized
    /// prefix state or if a tokenizer rewrites characters across the context window. Every decode
    /// keeps the session's delimiters as the full decode does, so the increments concatenate to
    /// the full decode's text.
    fn advance_streaming_outputs(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        finished: bool,
    ) -> Result<(Vec<Output>, bool), String> {
        const CONTEXT_TOKENS: usize = 6;

        let migrated_mid_stream = session.decoded_prefix_tokens == 0
            && (session.emitted_content_len > 0
                || session.emitted_reasoning_len > 0
                || !session.emitted_tools.is_empty());
        if migrated_mid_stream {
            let safe = self.safe_streaming_text(session, finished);
            return self.diff_streaming_outputs(session, fallback, &safe, finished);
        }

        let prev_len = session
            .decoded_prefix_tokens
            .saturating_sub(session.trimmed_tokens);
        let total_len = session.tokens.len();
        if total_len > prev_len {
            let read_start = prev_len.saturating_sub(CONTEXT_TOKENS);
            let prev_ctx = if prev_len > read_start {
                self.decode_tokens(
                    &session.tokens[read_start..prev_len],
                    session.skip_special_tokens,
                    &session.delimiters,
                )
            } else {
                String::new()
            };

            // Find the furthest token boundary `target_len` in `min_target..=total_len` whose
            // decoded text does not end in an incomplete UTF-8 replacement char (`!finished`).
            // Bounding the lookback keeps streaming decode O(1) even if a model emits consecutive
            // invalid UTF-8 byte tokens.
            const MAX_UTF8_LOOKBACK: usize = 8;
            let min_target = total_len.saturating_sub(MAX_UTF8_LOOKBACK).max(prev_len);
            let mut target_len = total_len;
            let mut full_ctx = self.decode_tokens(
                &session.tokens[read_start..target_len],
                session.skip_special_tokens,
                &session.delimiters,
            );
            if !finished {
                while target_len > min_target && full_ctx.ends_with('\u{FFFD}') {
                    target_len -= 1;
                    if target_len == prev_len {
                        full_ctx = prev_ctx.clone();
                        break;
                    }
                    full_ctx = self.decode_tokens(
                        &session.tokens[read_start..target_len],
                        session.skip_special_tokens,
                        &session.delimiters,
                    );
                }
                if full_ctx.ends_with('\u{FFFD}')
                    && target_len == min_target
                    && min_target > prev_len
                {
                    target_len = prev_len;
                    full_ctx = prev_ctx.clone();
                }
            }

            if target_len > prev_len {
                let delta = match full_ctx.strip_prefix(&prev_ctx) {
                    Some(delta) => delta.to_owned(),
                    None if session.trimmed_tokens == 0 => {
                        // Tokenizer rewrote characters across the context boundary before any
                        // prefix trimming: fall back to full decode and resync the prefix cursor.
                        let safe = self.safe_streaming_text(session, finished);
                        if session.message {
                            session.decoded_text = safe.clone();
                            session.decoded_prefix_tokens = total_len;
                        }
                        return self.diff_streaming_outputs(session, fallback, &safe, finished);
                    }
                    None => {
                        // Prefix tokens older than the rolling window were already emitted;
                        // decode the newly ready slice directly as fallback.
                        self.decode_tokens(
                            &session.tokens[prev_len..target_len],
                            session.skip_special_tokens,
                            &session.delimiters,
                        )
                    }
                };
                session.decoded_prefix_tokens = session.trimmed_tokens.saturating_add(target_len);
                // Compact already-decoded streaming tokens down to the rolling BPE context window
                // so `session.tokens` stays O(1) across arbitrarily long streams.
                if session.streamed {
                    let drop_count = target_len.saturating_sub(CONTEXT_TOKENS);
                    if drop_count > 0 {
                        session.tokens.drain(..drop_count);
                        session.trimmed_tokens = session.trimmed_tokens.saturating_add(drop_count);
                    }
                }
                if !session.message {
                    session.emitted_content_len += delta.len();
                    let out = if delta.is_empty() {
                        Vec::new()
                    } else {
                        vec![Output::Text(delta)]
                    };
                    return Ok((out, false));
                }
                session.decoded_text.push_str(&delta);
            } else if !session.message {
                return Ok((Vec::new(), false));
            }
        } else if !session.message {
            return Ok((Vec::new(), false));
        }

        // Chat (`message == true`): parse the incrementally maintained decoded prefix.
        let text = std::mem::take(&mut session.decoded_text);
        let result = self.diff_streaming_outputs(session, fallback, &text, finished);
        session.decoded_text = text;
        result
    }

    /// Computes incremental `Output` deltas from `safe_text` against the bytes already emitted by
    /// `session`, returning `(outputs, added_reasoning)`.
    fn diff_streaming_outputs(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        safe_text: &str,
        finished: bool,
    ) -> Result<(Vec<Output>, bool), String> {
        let ParsedMessage {
            reasoning,
            content,
            tool_calls: tools,
        } = self.parse_message(
            session.modules.as_ref(),
            fallback,
            (session.reasoning, session.tools.as_deref()),
            safe_text,
            session.message,
            finished,
        )?;

        let mut out = Vec::new();
        let mut added_reasoning = false;
        if reasoning.len() > session.emitted_reasoning_len {
            let start = reasoning.floor_char_boundary(session.emitted_reasoning_len);
            let delta = &reasoning[start..];
            if !delta.is_empty() {
                out.push(Output::Reasoning(delta.to_owned()));
                added_reasoning = true;
            }
            session.emitted_reasoning_len = reasoning.len();
        }
        if content.len() > session.emitted_content_len {
            let start = content.floor_char_boundary(session.emitted_content_len);
            let delta = &content[start..];
            if !delta.is_empty() {
                out.push(Output::Text(delta.to_owned()));
            }
            session.emitted_content_len = content.len();
        }
        for (idx, (name, args)) in tools.into_iter().enumerate() {
            if idx >= session.emitted_tools.len() {
                let id = next_tool_call_id();
                out.push(Output::ToolCall {
                    index: u32::try_from(idx).unwrap_or(u32::MAX),
                    id: id.clone(),
                    name,
                });
                session.emitted_tools.push((id, 0));
            }
            let emitted_args = session.emitted_tools[idx].1;
            if args.len() > emitted_args {
                let start = args.floor_char_boundary(emitted_args);
                let delta = &args[start..];
                if !delta.is_empty() {
                    out.push(Output::Arguments {
                        index: u32::try_from(idx).unwrap_or(u32::MAX),
                        text: delta.to_owned(),
                    });
                }
                session.emitted_tools[idx].1 = args.len();
            }
        }
        Ok((out, added_reasoning))
    }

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

        // No event for a streamed response: it waited `server_config.stream_keep_alive` since
        // its last bytes, and its handler keeps the connection alive ([`Output::Idle`]).
        if events.is_empty() && session.streamed {
            let reply = respond_fn(
                &session.handler_key,
                &session.handler_request,
                &[Output::Idle],
            )?;
            session.handler_request.keep(reply.state);
            batch.response = reply.bytes;
            return Ok(batch);
        }

        let mut others = std::mem::take(&mut session.others);
        let several = !others.is_empty();

        let mut remaining = events.into_iter().peekable();
        while !batch.finished
            && let Some((choice, at_ns, first)) = remaining.next()
        {
            // Move the run of consecutive events of `choice` by ownership without cloning.
            let mut run = vec![(at_ns, first)];
            while remaining.peek().is_some_and(|(of, ..)| *of == choice) {
                if let Some((_, at_ns, event)) = remaining.next() {
                    run.push((at_ns, event));
                }
            }

            // The run's tokens decoded and parsed into the choice's outputs.
            let detokenize = span::request(Stage::Detokenize, session.trace);
            let calls = match choice {
                0 => self.format_choice(session, fallback, probing, run, &mut batch)?,
                choice => {
                    let index = usize::try_from(choice - 1).unwrap_or(usize::MAX);
                    let sub = others
                        .get_mut(index)
                        .ok_or_else(|| format!("the request has no choice {choice}"))?;
                    self.format_choice(sub, fallback, probing, run, &mut batch)?
                }
            };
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
                if finished && let Some(usage) = request_usage(session, &others) {
                    outputs.push(Output::Done(usage));
                    batch.finished = true;
                }
                if failed {
                    batch.finished = true;
                    batch.failed = true;
                }
                let assemble = span::request(Stage::Assemble, session.trace);
                let reply = respond_fn(&session.handler_key, &session.handler_request, &outputs)?;
                drop(assemble);
                // The handler's next call, on whichever instance serves it, reads back what this
                // one kept: the session holds the request's protocol state between calls.
                session.handler_request.keep(reply.state);
                batch.response.extend_from_slice(&reply.bytes);
                if reply.finished {
                    batch.finished = true;
                }
                if batch.finished || failed {
                    break;
                }
            }
        }

        // A response that does not stream is every choice's outputs at once.
        if !session.streamed
            && !batch.finished
            && let Some(usage) = request_usage(session, &others)
        {
            let mut outputs = Vec::new();
            for sub in std::iter::once(&*session).chain(others.iter()) {
                if several {
                    outputs.push(Output::Choice(sub.choice));
                }
                outputs.extend(self.choice_outputs(sub, fallback));
            }
            outputs.push(Output::Done(usage));
            let assemble = span::request(Stage::Assemble, session.trace);
            let reply = respond_fn(&session.handler_key, &session.handler_request, &outputs)?;
            drop(assemble);
            session.handler_request.keep(reply.state);
            batch.response.extend_from_slice(&reply.bytes);
            batch.finished = true;
            batch.failed = outputs
                .iter()
                .any(|output| matches!(output, Output::Failed(_)));
        }

        session.others = others;
        Ok(batch)
    }

    /// Applies one choice's `events` to its `session`, returning the outputs of each `respond`
    /// call they make: each streamed step's, the choice's end, or its failure.
    fn format_choice(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        probing: Option<&crate::probes::Probing>,
        events: Vec<(u64, Event)>,
        batch: &mut FormattedBatch,
    ) -> Result<Vec<Vec<Output>>, String> {
        let mut calls = Vec::new();
        let failure = |status: u16, code: &str, message: String| {
            vec![Output::Failed(Failure {
                status,
                code: code.to_owned(),
                message,
                param: None,
            })]
        };

        // The outputs of a token run the choice's end follows in this batch: they and the end
        // respond as one, as one engine step produced them.
        let mut pending: Vec<Output> = Vec::new();

        let mut i = 0;
        while i < events.len() {
            let (at_ns, event) = &events[i];
            let at_ns = *at_ns;
            match event {
                Event::Scheduled { cached_tokens, .. } => {
                    if !session.scheduled_once {
                        session.cached_tokens = u32::try_from(*cached_tokens).unwrap_or(u32::MAX);
                        session.scheduled_once = true;
                        session.admitted_at.get_or_insert(at_ns);
                    }
                }
                Event::PromptLogprobs { positions } => {
                    for pos in positions {
                        session
                            .prompt_logprobs
                            .push(pos.entries.iter().map(StoredLogprob::from).collect());
                    }
                }
                Event::TextToken { .. } => {
                    // Coalesce consecutive `TextToken` (+ paired `TokenLogprobs`) events that
                    // arrived together (e.g. from one speculative verification step) into a single
                    // detokenize + parse + wasm `respond` call and a single `Handler::respond`
                    // probe span while preserving exact TTFT, ITL, and stop-string semantics.
                    let mut run_tokens: Vec<u32> = Vec::new();
                    let logprob_start = session.token_logprobs.len();
                    let mut last_tok_ns = at_ns;
                    while let Some((tok_ns, Event::TextToken { id: token, logprob })) =
                        events.get(i)
                    {
                        last_tok_ns = *tok_ns;
                        let token = *token;
                        session.tokens.push(token);
                        run_tokens.push(token);
                        if session.return_logprobs {
                            let fallback = logprob.map_or_else(Vec::new, |lp| {
                                vec![StoredLogprob {
                                    token_id: token,
                                    logprob: lp,
                                    rank: 1,
                                }]
                            });
                            session.token_logprobs.push(fallback);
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
                            let stored: Vec<StoredLogprob> =
                                candidates.iter().map(StoredLogprob::from).collect();
                            if let Some(last) = session.token_logprobs.last_mut() {
                                *last = stored;
                            } else {
                                session.token_logprobs.push(stored);
                            }
                        }

                        // A streamed session's batch is one engine step of the choice, as the
                        // daemon reads it from the engine's frame of the step; a session that does not stream receives its whole
                        // response in one batch once it ended, so each of its tokens is a run of
                        // its own and its spans keep the times its tokens reached the daemon:
                        // coalescing them would close one span at the last token, measuring the
                        // first token's time as the response's end and no inter-token latency.
                        if !session.streamed
                            || !matches!(events.get(i + 1), Some((_, Event::TextToken { .. })))
                        {
                            break;
                        }
                        i += 1;
                    }

                    // Close one coalesced `Handler::respond` probe span (`TTFT` / `ITL`) per step,
                    // on the probe thread's request lane, which observes every such span once, so
                    // the response never waits on probe work: the first token's span as every
                    // later one. The span holds the times its tokens
                    // reached the handler, so what the probes measure does not depend on when
                    // the probe thread closes it; its samples reach the daemon with the
                    // scheduler's next statistics.
                    if !run_tokens.is_empty() {
                        let admitted_at = session.admitted_at.unwrap_or(session.arrived_at);
                        let generated = u32::try_from(session.total_tokens()).unwrap_or(u32::MAX);
                        crate::process::ingress::handlers::close_respond_span_async(
                            probing,
                            crate::process::ingress::handlers::RespondSpan {
                                request_id: session.probe_request_id,
                                priority: session.priority,
                                arrived_at: session.arrived_at,
                                admitted_at,
                                emitted_at: session.emitted_at,
                                end_ns: last_tok_ns,
                                prompt: session.prompt_len,
                                generated,
                                pending: 1,
                                tokens: run_tokens.clone(),
                            },
                        );
                        session.emitted_at = last_tok_ns;
                    }

                    if session.streamed && !run_tokens.is_empty() {
                        let step_outputs =
                            self.step_outputs(session, fallback, run_tokens, logprob_start)?;
                        let ends = matches!(
                            events.get(i + 1),
                            Some((_, Event::Finished { reason, .. })) if *reason != FinishReason::Error
                        );
                        if ends {
                            pending = step_outputs;
                        } else {
                            calls.push(step_outputs);
                        }
                    }
                }
                Event::TokenLogprobs {
                    id: token,
                    candidates,
                } => {
                    let stored: Vec<StoredLogprob> =
                        candidates.iter().map(StoredLogprob::from).collect();
                    if session.tokens.last().copied() == Some(*token)
                        && let Some(last) = session.token_logprobs.last_mut()
                    {
                        *last = stored;
                    } else {
                        session.token_logprobs.push(stored);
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
                    let ended = Ended {
                        reason: reason.clone(),
                        stop_reason: stop_reason.clone(),
                        prompt_tokens: *prompt_tokens,
                        completion_tokens: *completion_tokens,
                    };

                    let admitted_at = session.admitted_at.unwrap_or(session.arrived_at);
                    let end_samples = crate::process::ingress::handlers::close_respond_span_sync(
                        probing,
                        crate::process::ingress::handlers::RespondSpan {
                            request_id: session.probe_request_id,
                            priority: session.priority,
                            arrived_at: session.arrived_at,
                            admitted_at,
                            emitted_at: session.emitted_at,
                            end_ns: at_ns,
                            prompt: u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX),
                            generated: u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX),
                            pending: 0,
                            tokens: Vec::new(),
                        },
                    );
                    batch.samples.extend(end_samples);

                    // A streamed choice states what its end flushed with its finish; one that
                    // does not stream responds with its request's other choices once they
                    // finished.
                    if session.streamed {
                        let mut final_outputs = std::mem::take(&mut pending);
                        if !session.prompt_emitted {
                            final_outputs.push(self.prompt_output(session));
                        }
                        let (deltas, _) =
                            self.advance_streaming_outputs(session, fallback, true)?;
                        final_outputs.extend(deltas);
                        final_outputs.push(self.finished_output(
                            session,
                            &ended,
                            u32::try_from(session.emitted_tools.len()).unwrap_or(u32::MAX),
                        ));
                        calls.push(final_outputs);
                    }
                    session.ended = Some(ended);
                }
                Event::Rejected { kind, message } => {
                    let (status, code) = match kind {
                        RejectionKind::Invalid => (400, "invalid_request_error"),
                        RejectionKind::Overloaded => (503, "server_overloaded"),
                        RejectionKind::Rejected => (503, "request_rejected"),
                    };
                    calls.push(failure(status, code, message.clone()));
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

    /// The outputs of one streamed step of `session`: its prompt with its first step, the text
    /// its tokens `run` added, and the tokens with their logprobs (those `session` stored from
    /// `logprob_start` on), counted among the listed tokens.
    fn step_outputs(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        run: Vec<u32>,
        logprob_start: usize,
    ) -> Result<Vec<Output>, String> {
        let mut outputs = Vec::new();
        // A streamed response states its prompt with its first tokens: the request has
        // computed its prompt once it generates, so the first event a client reads is its
        // first token's.
        if !session.prompt_emitted {
            outputs.push(self.prompt_output(session));
        }
        let (deltas, in_reasoning) = self.advance_streaming_outputs(session, fallback, false)?;
        outputs.extend(deltas);

        let by_id = session.tokens_by_id;
        let token_logprobs: Option<Vec<Vec<Logprob>>> = session.return_logprobs.then(|| {
            session.token_logprobs[logprob_start..]
                .iter()
                .map(|row| {
                    let entries: Vec<TokenLogprob> = row.iter().map(TokenLogprob::from).collect();
                    self.decode_candidates(&entries, by_id)
                })
                .collect()
        });
        // Streaming never re-reads already-emitted logprobs: drop them immediately so
        // `ChatFormatSession` does not grow quadratically across IPC.
        session.token_logprobs.clear();
        // A listed position names its sampled token first.
        let offset = session.listed_chars;
        if let Some(rows) = &token_logprobs {
            let names: Vec<String> = rows
                .iter()
                .filter_map(|row| row.first().map(|sampled| sampled.token.clone()))
                .collect();
            session.listed_chars = session.listed_chars.saturating_add(chars(&names));
        }
        outputs.push(Output::Tokens {
            ids: run,
            logprobs: token_logprobs,
            reasoning: in_reasoning,
            offset,
        });
        Ok(outputs)
    }

    /// Every output of a choice that does not stream, once it ended: [`Self::build_outputs`]
    /// over what its session kept.
    fn choice_outputs(
        &self,
        session: &ChatFormatSession,
        fallback: Option<&Modules>,
    ) -> Vec<Output> {
        let Some(ended) = &session.ended else {
            return Vec::new();
        };
        let token_logprobs: Vec<Vec<TokenLogprob>> = session
            .token_logprobs
            .iter()
            .map(|row| row.iter().map(TokenLogprob::from).collect())
            .collect();
        let prompt_logprobs: Vec<PositionLogprobs> = session
            .prompt_logprobs
            .iter()
            .map(|entries| PositionLogprobs {
                entries: entries.iter().map(TokenLogprob::from).collect(),
            })
            .collect();
        self.build_outputs(
            CompletedChat {
                prompt_ids: &session.prompt_ids,
                reasoning: session.reasoning,
                modules: session.modules.as_ref(),
                tokens: &session.tokens,
                token_logprobs: &token_logprobs,
                prompt_logprobs: &prompt_logprobs,
                return_logprobs: session.return_logprobs,
                return_prompt_logprobs: session.return_prompt_logprobs,
                skip_special_tokens: session.skip_special_tokens,
                delimiters: &session.delimiters,
                tools: session.tools.as_deref(),
                reason: ended.reason.clone(),
                stop_reason: ended.stop_reason.clone(),
                prompt_tokens: ended.prompt_tokens,
                completion_tokens: ended.completion_tokens,
                cached_tokens: session.cached_tokens,
                message: session.message,
                echo: session.echo.as_deref(),
                tokens_by_id: session.tokens_by_id,
            },
            fallback,
        )
    }

    /// The `Output::Finished` of a choice that ended as `ended`, with `tool_calls` calls.
    fn finished_output(
        &self,
        session: &ChatFormatSession,
        ended: &Ended,
        tool_calls: u32,
    ) -> Output {
        finished_output(ended, tool_calls, session.cached_tokens)
    }
}

/// How a choice ended, which its session keeps until every choice of its request ended.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Ended {
    pub(super) reason: FinishReason,
    pub(super) stop_reason: Option<StopReason>,
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
}

/// The `Output::Finished` of a choice that ended as `ended`, with `tool_calls` calls and
/// `cached_tokens` of its prompt cached: why it finished in vLLM's words, the stop that ended it,
/// and its usage.
pub(super) fn finished_output(ended: &Ended, tool_calls: u32, cached_tokens: u32) -> Output {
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

/// What the request of `first` and `others`, its choices, consumed and produced once every
/// choice ended: each prompt's tokens and its cached tokens once (the choice of its first
/// sample), and every choice's generated tokens; `None` while a choice runs.
fn request_usage(first: &ChatFormatSession, others: &[ChatFormatSession]) -> Option<Usage> {
    let mut usage = Usage::default();
    for choice in std::iter::once(first).chain(others) {
        let ended = choice.ended.as_ref()?;
        if choice.counts_prompt {
            usage.prompt_tokens = usage
                .prompt_tokens
                .saturating_add(u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX));
            usage.cached_tokens = usage.cached_tokens.saturating_add(choice.cached_tokens);
        }
        let generated = u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX);
        usage.completion_tokens = usage.completion_tokens.saturating_add(generated);
    }
    Some(usage)
}

/// The message a processor parsed a completion into (`hlse::processor::Processor::parse`):
/// its reasoning, its visible text, and each tool call's function and arguments.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ParsedMessage {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) tool_calls: Vec<(String, String)>,
}

impl ParsedMessage {
    /// The message of the JSON a processor returns: OpenAI's chat completion message, of
    /// `content`, `reasoning_content` and `tool_calls`, each a `{"function": {"name",
    /// "arguments"}}`.
    fn read(json: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Message {
            content: Option<String>,
            reasoning_content: Option<String>,
            #[serde(default)]
            tool_calls: Vec<Call>,
        }
        #[derive(Deserialize)]
        struct Call {
            function: Function,
        }
        #[derive(Deserialize)]
        struct Function {
            name: String,
            #[serde(default)]
            arguments: String,
        }

        let message: Message = serde_json::from_slice(json)
            .map_err(|error| format!("the processor parsed no message: {error}"))?;
        Ok(Self {
            reasoning: message.reasoning_content.unwrap_or_default(),
            content: message.content.unwrap_or_default(),
            tool_calls: message
                .tool_calls
                .into_iter()
                .map(|call| (call.function.name, call.function.arguments))
                .collect(),
        })
    }
}

/// The characters (Unicode scalar values) of `names`, as vLLM's `text_offset` counts a token's
/// text (Python's `len`).
pub(super) fn chars(names: &[String]) -> u32 {
    let count: usize = names.iter().map(|name| name.chars().count()).sum();
    u32::try_from(count).unwrap_or(u32::MAX)
}
