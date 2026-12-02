//! Chat request preprocessing and response postprocessing for engine-hosted HTTP `Handler`s.
//!
//! [`ChatEngine`] holds what the base serves every model's requests with: the checkpoint's Hugging
//! Face tokenizer (`tokenizer.json` plus any declared tokens in `tokenizer_config.json`), its
//! sampling defaults and end-of-sequence tokens (`generation_config.json`), and the multimodal
//! image processor. What depends on the model, how a conversation becomes its prompt and how its
//! completion becomes a message, is the model package's `Processor`, which a chat request is
//! rendered by and its response parsed by ([`Processors`]).
//!
//! Checkpoints without a `tokenizer.json` (such as synthetic unit-test fixtures) still construct a
//! [`ChatEngine`]: direct `prompt_token_ids` requests succeed, while requests that require
//! tokenization return a 400 [`Failure`].

use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::io::Cursor;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use evoserve::handler::{Echo, Failure, Logprob, Output, Stop, Usage};
use evoserve::processor::{Completion, Messages, Piece, Prompt};
use evoserve::request::{Generate, Prompt as RequestPrompt, TokenBound, Truncation};
use indexmap::IndexMap;
use proto::request::{
    CachePolicy, Event, FinishReason, GenerationLimits, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, MultimodalInputs, PositionLogprobs, RejectionKind, RequestId,
    SamplingParams, StopReason, TokenLogprob, wire,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use service::span::{self, Stage};
use tokenizers::{AddedToken, Model as _, Tokenizer};

use crate::package::processor::{Modules, Processors};

/// Fallback context length used only when neither `EngineConfig::model.max_model_len` nor
/// `config.json` specifies one (e.g. synthetic test checkpoints).
const FALLBACK_MAX_MODEL_LEN: u32 = 4096;

/// Monotonic counter used for request seeds and OpenAI tool-call identifiers (`call_...`).
static COUNTER: AtomicU64 = AtomicU64::new(1);

/// Loaded Hugging Face tokenizer.
struct LoadedTokenizer {
    inner: Tokenizer,
    /// `inner` with its special tokens left unmatched (`encode_special_tokens`), which tokenizes
    /// ordinary text ([`Piece::Text`]): the text of a special token in it is text, while the
    /// added tokens that are not special still match, as a SentencePiece model's user-defined
    /// pieces do. Made at the first ordinary text, so a deployment whose processor states none
    /// holds one tokenizer.
    plain: OnceLock<Tokenizer>,
    /// The identifiers a decode that skips special tokens drops: every identifier whose token
    /// is the text of a special token, as `tokenizers` decides it by the token's text.
    specials: HashSet<u32>,
}

impl LoadedTokenizer {
    /// Loads `tokenizer.json` from `checkpoint_dir` and merges any tokens declared in
    /// `tokenizer_config.json` that are not already present in the definition.
    fn load(checkpoint_dir: &Path, tokenizer_config_text: Option<&str>) -> Result<Self, String> {
        let path = checkpoint_dir.join("tokenizer.json");
        let mut inner = Tokenizer::from_file(&path)
            .map_err(|err| format!("loading {}: {err}", path.display()))?;

        if let Some(text) = tokenizer_config_text
            && let Ok(declared) = serde_json::from_str::<DeclaredTokens>(text)
        {
            register_declared_tokens(&mut inner, declared);
        }

        Ok(Self::of(inner))
    }

    /// The tokenizer `inner`, with the identifiers of its special tokens.
    fn of(inner: Tokenizer) -> Self {
        let specials = inner
            .get_added_tokens_decoder()
            .into_values()
            .filter(|token| token.special)
            .flat_map(|token| Self::named(&inner, &token.content))
            .collect();
        Self {
            inner,
            plain: OnceLock::new(),
            specials,
        }
    }

    /// Every identifier whose token is `text`: the added token's and the model vocabulary's,
    /// which a vocabulary may state apart.
    fn named(inner: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = [inner.token_to_id(text), inner.get_model().token_to_id(text)]
            .into_iter()
            .flatten()
            .collect();
        ids.dedup();
        ids
    }

    /// The identifiers a decode keeps for `text`, a delimiter a processor parses
    /// (`Processor::delimiters`), where the request skips special tokens: those of the special
    /// token `text` is, and none for a text that is no special token, which decodes whatever the
    /// request asks.
    fn delimiter(&self, text: &str) -> Vec<u32> {
        if self.inner.get_added_vocabulary().is_special_token(text) {
            Self::named(&self.inner, text)
        } else {
            Vec::new()
        }
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        self.inner
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| format!("tokenizer encoding failed: {err}"))
    }

    /// The identifiers of the ordinary text `text`, tokenized without matching special tokens
    /// and without the tokenizer's added beginning or end.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        let plain = self.plain.get_or_init(|| {
            let mut plain = self.inner.clone();
            plain.set_encode_special_tokens(true);
            plain
        });
        plain
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| format!("tokenizer encoding failed: {err}"))
    }

    /// The identifier of the special token whose text is `text`; `None` when `text` is no special
    /// token of the tokenizer.
    fn special(&self, text: &str) -> Option<u32> {
        self.inner
            .get_added_vocabulary()
            .is_special_token(text)
            .then(|| self.inner.token_to_id(text))
            .flatten()
    }

    /// The text of `ids`. A decode that skips special tokens still keeps `kept`, identifiers of
    /// special tokens a processor parses as delimiters ([`Self::delimiter`]): the other special
    /// tokens are taken out before the rest decodes with every token, which is the skipping
    /// decode itself where nothing is kept, since `tokenizers` drops special tokens before its
    /// decoder joins the rest.
    fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
        kept: &[u32],
    ) -> Result<String, String> {
        let decoded = if skip_special_tokens && !kept.is_empty() {
            let ids: Vec<u32> = ids
                .iter()
                .copied()
                .filter(|id| kept.contains(id) || !self.specials.contains(id))
                .collect();
            self.inner.decode(&ids, false)
        } else {
            self.inner.decode(ids, skip_special_tokens)
        };
        decoded.map_err(|err| format!("tokenizer decoding failed: {err}"))
    }

    #[cfg(test)]
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The largest identifier the vocabulary, added tokens included, names a token by.
    fn max_token_id(&self) -> Option<u32> {
        self.inner.get_vocab(true).into_values().max()
    }
}

/// Checkpoint-bound chat preprocessor and output decoder cached on `MainProcess`.
pub(super) struct ChatEngine {
    tokenizer: Option<LoadedTokenizer>,
    tokenizer_error: Option<String>,
    /// The model packages' processors of the checkpoint, by the generation that registers them.
    processors: Processors,
    /// Raw bytes of `generation_config.json` (empty when absent), exposed to protocol `Handler`s
    /// through `HandlerHostObject::generation_config`.
    generation_config: Vec<u8>,
    max_model_len: u32,
    /// The largest token identifier a prompt may state: the larger of the tokenizer's largest
    /// and the model's last embedding row (`vocab_size - 1`); `None` when the checkpoint states
    /// neither.
    max_token_id: Option<u32>,
    /// The side the tokenizer truncates a prompt from (`tokenizer_config.json`).
    truncation_side: Option<TruncationSide>,
}

/// Lowered chat or completion request ready for scheduler admission, plus the metadata needed to
/// decode its emitted tokens, logprobs, and structured reasoning/tool calls.
pub(super) struct LoweredChatRequest {
    pub(super) generation: GenerationRequest,
    pub(super) skip_special_tokens: bool,
    pub(super) return_logprobs: bool,
    pub(super) return_prompt_logprobs: bool,
    pub(super) return_token_ids: bool,
    /// The tools the model may call, as the JSON array the request states them in; `None` when
    /// it may call none.
    pub(super) tools: Option<String>,
    /// Whether the completion begins inside the message's reasoning, as the processor's render
    /// stated it.
    pub(super) reasoning: bool,
    /// The generation whose processor rendered the prompt, which parses its completion.
    pub(super) modules: Modules,
    /// Whether the generated text is parsed into a chat message (reasoning, content and tool
    /// calls); a completion's text is responded as it was generated.
    pub(super) message: bool,
    /// The special tokens the generated text keeps for the processor's parse where the request
    /// skips special tokens ([`ChatEngine::delimiters`]); none for a text that is no message.
    pub(super) delimiters: Vec<u32>,
    /// The prompt's text a completion that echoes its prompt prepends to its output.
    pub(super) echo: Option<String>,
    /// Whether a listed token is named `token_id:<id>` rather than by its text
    /// (`return_tokens_as_token_ids`).
    pub(super) tokens_by_id: bool,
    /// Whether the request's usage counts this prompt's tokens: every choice's but the second
    /// and later samples of one prompt, so a prompt counts once.
    pub(super) counts_prompt: bool,
}

/// Collected scheduler events for a finished `HandlerCompute` request, handed to
/// [`ChatEngine::build_outputs`].
pub(super) struct CompletedChat<'a> {
    pub(super) prompt_ids: &'a [u32],
    /// Whether the completion begins inside the message's reasoning
    /// ([`LoweredChatRequest::reasoning`]).
    pub(super) reasoning: bool,
    /// The generation whose processor parses the completion ([`LoweredChatRequest::modules`]),
    /// which a completion that is no message names none of.
    pub(super) modules: Option<&'a Modules>,
    pub(super) tokens: &'a [u32],
    pub(super) token_logprobs: &'a [Vec<TokenLogprob>],
    pub(super) prompt_logprobs: &'a [PositionLogprobs],
    pub(super) return_logprobs: bool,
    pub(super) return_prompt_logprobs: bool,
    pub(super) skip_special_tokens: bool,
    /// The special tokens the text keeps for the parse ([`LoweredChatRequest::delimiters`]).
    pub(super) delimiters: &'a [u32],
    pub(super) tools: Option<&'a str>,
    pub(super) reason: FinishReason,
    pub(super) stop_reason: Option<StopReason>,
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) cached_tokens: u32,
    /// Whether the text is parsed into a chat message ([`LoweredChatRequest::message`]).
    pub(super) message: bool,
    /// The prompt's text the response echoes ([`LoweredChatRequest::echo`]).
    pub(super) echo: Option<&'a str>,
    /// Whether listed tokens are named by their identifiers ([`LoweredChatRequest::tokens_by_id`]).
    pub(super) tokens_by_id: bool,
}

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
pub(super) struct ChatFormatSession {
    pub(super) handler_key: String,
    pub(super) handler_request: evoserve::request::Request,
    pub(super) prompt_len: u32,
    /// Whether the completion begins inside the message's reasoning.
    #[serde(default)]
    pub(super) reasoning: bool,
    /// The generation whose processor rendered the prompt and parses the completion.
    #[serde(default)]
    pub(super) modules: Option<Modules>,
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
}

impl ChatFormatSession {
    /// The formatting session of the response to one request whose choices' sessions are
    /// `first` and `others`, in index order: the first choice's, holding the others'.
    pub(super) fn response(mut first: Self, others: Vec<Self>) -> Self {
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
    pub(super) fn new(
        handler_key: String,
        handler_request: evoserve::request::Request,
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
        }
    }

    /// Binds `modules` as the processor generation for any choice whose session did not carry one
    /// (for instance, an in-flight session migrated from an engine build before processor
    /// generations were serialized on sessions).
    pub(super) fn bind_default_modules(&mut self, modules: &Modules) {
        if self.modules.is_none() {
            self.modules = Some(modules.clone());
        }
        for other in &mut self.others {
            other.bind_default_modules(modules);
        }
    }
}

/// Result of applying a batch of timestamped scheduler events to a [`ChatFormatSession`]:
/// the wire bytes and whether the response ended (every choice finished, the handler ended
/// early, or the request failed).
#[derive(Default)]
pub(super) struct FormattedBatch {
    pub(super) response: Vec<u8>,
    pub(super) finished: bool,
    pub(super) failed: bool,
    pub(super) samples: Vec<wire::ProbeSample>,
}

impl ChatEngine {
    /// Raw bytes of `generation_config.json` (empty when absent) exposed to protocol `Handler`s.
    pub(super) fn generation_config(&self) -> &[u8] {
        &self.generation_config
    }
    /// The checkpoint's model processors, which lower video requests too
    /// (`process::video::lower`), and the longest prompt the deployment admits.
    pub(super) fn media(&self) -> (&Processors, u32) {
        (&self.processors, self.max_model_len)
    }

    /// Validates that any processor registered in `(builtins, package)` for this checkpoint opens
    /// cleanly (used before installing a program swap).
    pub(super) fn check_processor(
        &self,
        builtins: &registry::Module,
        package: Option<&registry::Module>,
    ) -> Result<(), String> {
        self.processors.check(builtins, package)
    }

    /// Pre-warms the processor pool for `modules` with already-loaded `(builtins, package)`.
    pub(super) fn adopt_processor(
        &self,
        modules: &Modules,
        loaded: (registry::Module, Option<registry::Module>),
    ) {
        self.processors.adopt(modules, loaded);
    }

    /// Loads the tokenizer, generation defaults and multimodal image processor of the checkpoint
    /// at `checkpoint_dir`, beside its model packages' processors, which open as their
    /// generations' requests arrive and read the components an export omits from `base`, the
    /// snapshot of the base release it continues.
    ///
    /// Checkpoints that serve only pre-tokenized `prompt_token_ids` requests may omit
    /// `tokenizer.json`; when `tokenizer.json` is present and unreadable, the load error is
    /// recorded and surfaced to text-tokenizing callers. A deployment that serves `video` lends
    /// its processors the checkpoint's vocabulary ([`Processors::new`]).
    pub(super) fn load(
        checkpoint_dir: &Path,
        base: Option<&Path>,
        video: bool,
        configured_max_model_len: u32,
        _configured_eos: &[u32],
    ) -> Self {
        let config_text = read_optional(checkpoint_dir, CONFIG);
        let tokenizer_config_text = read_optional(checkpoint_dir, TOKENIZER_CONFIG);
        let generation_config = read_optional(checkpoint_dir, GENERATION_CONFIG)
            .map(String::into_bytes)
            .unwrap_or_default();

        // Load tokenizer when `tokenizer.json` is present in the checkpoint.
        let (tokenizer, tokenizer_error) = if checkpoint_dir.join("tokenizer.json").exists() {
            match LoadedTokenizer::load(checkpoint_dir, tokenizer_config_text.as_deref()) {
                Ok(tok) => (Some(tok), None),
                Err(err) => {
                    tracing::error!(error = %err, "failed to load checkpoint tokenizer");
                    (None, Some(err))
                }
            }
        } else {
            (None, None)
        };

        let max_model_len = if configured_max_model_len > 0 {
            configured_max_model_len
        } else {
            config_text
                .as_deref()
                .and_then(read_context_length)
                .unwrap_or(FALLBACK_MAX_MODEL_LEN)
        };

        // vLLM bounds a prompt's token identifiers by the larger of the tokenizer's largest and
        // the model's vocabulary, which may hold rows the tokenizer names no token for.
        let model_max_id = config_text
            .as_deref()
            .and_then(read_vocab_size)
            .and_then(|size| size.checked_sub(1));
        let max_token_id = tokenizer
            .as_ref()
            .and_then(LoadedTokenizer::max_token_id)
            .max(model_max_id);
        let truncation_side = tokenizer_config_text
            .as_deref()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .and_then(|config| config.get("truncation_side").cloned())
            .and_then(|side| serde_json::from_value(side).ok());

        Self {
            tokenizer,
            tokenizer_error,
            processors: Processors::new(checkpoint_dir, base, video),
            generation_config,
            max_model_len,
            max_token_id,
            truncation_side,
        }
    }

    /// The choices of the generation `generate` asks for, each a validated generation request
    /// with what its response is formatted from ([`LoweredChatRequest`]): every prompt rendered
    /// (a conversation, by the processor of the generation `modules`) and tokenized, cut as the
    /// request asks, checked against the model's context and vocabulary, and computed
    /// `params.n` times, choice `prompt · n + sample`. Every sample of a prompt has the same
    /// prompt tokens and cache policy, so the samples after the first find the prompt in the
    /// prefix cache as any request of its prefix does. Each choice's request carries `trace`, the
    /// trace id the daemon gave the request, which names the spans of its rendering and
    /// tokenization (none for 0).
    ///
    /// # Errors
    ///
    /// The refusal of a request whose prompt does not fit the model, whose bound or sampling
    /// the workers cannot compute, or whose resources the deployment does not have, its `param`
    /// naming the field of [`Generate`] it concerns.
    pub(super) fn lower(
        &self,
        modules: &Modules,
        generate: &Generate,
        request_id: RequestId,
        trace: u64,
        limits: Option<&GenerationLimits>,
        fallback_max_logprobs: u32,
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        let params = &generate.params;
        if generate.prompts.is_empty() {
            return Err(invalid_request(
                Some("prompt"),
                "a generation states at least one prompt",
            ));
        }
        if params.n == 0 {
            return Err(invalid_request(Some("n"), "n must be at least 1"));
        }
        let max_logprobs = limits.map_or(fallback_max_logprobs, |l| l.max_logprobs);
        let sampling = self.lower_sampling(params, max_logprobs)?;
        let cache = cache_policy(generate, &sampling);

        let mut choices =
            Vec::with_capacity(generate.prompts.len().saturating_mul(params.n as usize));
        for prompt in &generate.prompts {
            let tokens =
                self.prompt_tokens(modules, prompt, generate, cache.isolation_key, trace)?;

            // An image takes the rows its encoder fills, which count toward the context.
            let image_tokens: u32 = tokens
                .multimodal_inputs
                .images
                .iter()
                .flat_map(|image| &image.encoders)
                .filter_map(|encoder| encoder.num_cache_tokens)
                .sum();
            let prompt_len = u32::try_from(tokens.token_ids.len())
                .unwrap_or(u32::MAX)
                .saturating_add(image_tokens);
            let max_und_tokens = resolve_max_tokens(
                params.max_tokens,
                self.max_model_len,
                prompt_len,
                tokens.param,
            )? as usize;

            for sample in 0..params.n {
                // A stated seed seeds sample `j` with `seed + j`, as vLLM seeds the samples of
                // one prompt; each sample of a request that states none draws its own.
                let mut sampling = sampling.clone();
                if sample > 0 {
                    sampling.seed = Some(params.seed.map_or_else(next_random_seed, |seed| {
                        seed.wrapping_add(u64::from(sample))
                    }));
                }
                let mut lowered = self.lower_choice(
                    Lowering {
                        request_id,
                        trace,
                        prompt_token_ids: tokens.token_ids.clone(),
                        multimodal_inputs: tokens.multimodal_inputs.clone(),
                        sampling,
                        max_und_tokens,
                        cache: cache.clone(),
                        tools: tokens.tools.clone(),
                        reasoning: tokens.reasoning,
                        modules: modules.clone(),
                        message: tokens.message,
                        delimiters: tokens.delimiters.clone(),
                        echo: tokens.echo.clone(),
                    },
                    generate,
                    limits,
                )?;
                lowered.counts_prompt = sample == 0;
                choices.push(lowered);
            }
        }
        Ok(choices)
    }

    /// The tokens of one prompt of `generate`: a conversation rendered by the processor of the
    /// generation `modules` with its image blocks spliced in, or a text tokenized (with the
    /// tokenizer's special tokens when the prompt asks) or token identifiers within the
    /// vocabulary, cut to `truncate_prompt_tokens`; and, when the generation echoes its prompt,
    /// the text its response prepends.
    fn prompt_tokens(
        &self,
        modules: &Modules,
        prompt: &RequestPrompt,
        generate: &Generate,
        isolation_key: Option<u64>,
        trace: u64,
    ) -> Result<PromptTokens, Failure> {
        let params = &generate.params;
        let (token_ids, text) = match prompt {
            RequestPrompt::Chat(messages) => {
                let (token_ids, multimodal_inputs, reasoning) =
                    self.build_prompt(modules, messages, isolation_key, trace)?;
                return Ok(PromptTokens {
                    token_ids,
                    multimodal_inputs,
                    reasoning,
                    tools: conversation_tools(messages)?,
                    message: true,
                    delimiters: self.delimiters(modules)?,
                    echo: None,
                    param: "messages",
                });
            }
            RequestPrompt::Text {
                text,
                add_special_tokens,
            } => {
                let tokenizer = self.require_tokenizer()?;
                let tokenize = span::request(Stage::Tokenize, trace);
                let ids = tokenizer
                    .encode(text, *add_special_tokens)
                    .map_err(|err| invalid_request(Some("prompt"), err))?;
                drop(tokenize);
                (ids, Some(text.as_str()))
            }
            RequestPrompt::Tokens(ids) => (self.vocabulary_ids(ids, "prompt")?, None),
        };
        let token_ids = truncate_prompt(
            token_ids,
            params.truncate_prompt_tokens,
            params.truncation_side,
            self.truncation_side,
            self.max_model_len,
        )?;
        if token_ids.is_empty() {
            return Err(invalid_request(
                Some("prompt"),
                "Either prompt or prompt_embeds must be provided and non-empty.",
            ));
        }

        // The text an echo prepends: the stated text, or the tokens decoded as vLLM detokenizes
        // a token prompt (special tokens kept); empty when the response lists token identifiers
        // in its place (`return_token_ids`).
        let echo = generate.echo.then(|| {
            if generate.return_token_ids {
                String::new()
            } else {
                text.map_or_else(|| self.decode_tokens(&token_ids, false, &[]), str::to_owned)
            }
        });
        Ok(PromptTokens {
            token_ids,
            multimodal_inputs: MultimodalInputs::default(),
            reasoning: false,
            tools: None,
            message: false,
            delimiters: Vec::new(),
            echo,
            param: "prompt",
        })
    }

    /// The generation request of one choice of `generate`, with what its response is formatted
    /// from, and the validation every request passes: its bound, its features against what the
    /// deployment serves, and its resources.
    fn lower_choice(
        &self,
        lowering: Lowering,
        generate: &Generate,
        limits: Option<&GenerationLimits>,
    ) -> Result<LoweredChatRequest, Failure> {
        let Lowering {
            request_id,
            trace,
            prompt_token_ids,
            multimodal_inputs,
            sampling,
            max_und_tokens,
            cache,
            tools,
            reasoning,
            modules,
            message,
            delimiters,
            echo,
        } = lowering;

        if sampling.min_tokens > max_und_tokens {
            return Err(invalid_request(
                Some("min_tokens"),
                format!(
                    "min_tokens ({}) exceeds resolved max_tokens ({max_und_tokens})",
                    sampling.min_tokens
                ),
            ));
        }

        let return_logprobs = sampling.generated_logprobs_requested();
        let return_prompt_logprobs = sampling.prompt_logprobs_requested();

        let generation = GenerationRequest {
            trace,
            request_id,
            prompt_token_ids,
            multimodal_inputs,
            sampling,
            max_und_tokens,
            priority: generate.priority,
            cache,
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        };

        generation
            .validate()
            .map_err(|err| invalid_request(None, err.to_string()))?;

        if let Some(limits) = limits {
            limits
                .covers(generation.required_features())
                .map_err(|missing| {
                    invalid_request(
                        None,
                        format!("this deployment does not support `{}`", missing.name()),
                    )
                })?;
            generation
                .validate_resources(limits)
                .map_err(|err| invalid_request(None, err.to_string()))?;
        }

        Ok(LoweredChatRequest {
            generation,
            skip_special_tokens: generate.params.skip_special_tokens,
            return_logprobs,
            return_prompt_logprobs,
            return_token_ids: generate.return_token_ids,
            tools,
            reasoning,
            modules,
            message,
            delimiters,
            echo,
            tokens_by_id: generate.return_tokens_as_token_ids,
            counts_prompt: true,
        })
    }

    /// `ids` as prompt tokens, refused when one lies outside the vocabulary: above both the
    /// tokenizer's largest identifier and the model's embedding rows, as vLLM bounds them. A
    /// checkpoint that states neither bounds nothing.
    fn vocabulary_ids(&self, ids: &[u32], param: &str) -> Result<Vec<u32>, Failure> {
        match (
            self.max_token_id,
            ids.iter()
                .find(|&&id| self.max_token_id.is_some_and(|max| id > max)),
        ) {
            (Some(_), Some(id)) => Err(invalid_request(
                Some(param),
                format!("Token id {id} is out of vocabulary"),
            )),
            _ => Ok(ids.to_vec()),
        }
    }

    /// The special tokens a message's text keeps for the parse of the processor of the
    /// generation `modules` where its request skips special tokens: the identifiers of the
    /// delimiters the processor declares (`Processor::delimiters`) that are special tokens of the
    /// checkpoint's tokenizer. Resolved once per generation, whose processors' pool keeps them;
    /// none without a tokenizer.
    ///
    /// # Errors
    ///
    /// A processor that does not open or faults, as the render that preceded it would.
    fn delimiters(&self, modules: &Modules) -> Result<Vec<u32>, Failure> {
        let Some(tokenizer) = &self.tokenizer else {
            return Ok(Vec::new());
        };
        self.processors
            .delimiters(modules, |text| tokenizer.delimiter(text))
            .map(|kept| kept.to_vec())
            .map_err(|error| invalid_request(None, error))
    }

    /// Decodes a token sequence into text using the loaded tokenizer, falling back to UTF-8 lossy
    /// bytes only when no tokenizer is available (synthetic test checkpoints). A decode that
    /// skips special tokens keeps those of `kept`, the delimiters the request's processor parses
    /// ([`Self::delimiters`]).
    pub(super) fn decode_tokens(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
        kept: &[u32],
    ) -> String {
        if let Some(tokenizer) = &self.tokenizer {
            tokenizer
                .decode(tokens, skip_special_tokens, kept)
                .unwrap_or_default()
        } else {
            let bytes: Vec<u8> = tokens
                .iter()
                .filter_map(|&id| u8::try_from(id).ok())
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }

    /// Builds the ordered `evoserve::handler::Output` list for a completed generation request:
    /// `Prompt`, optional `Reasoning` / `Text` / `ToolCall` / `Arguments`, `Tokens`, and
    /// `Finished`.
    pub(super) fn build_outputs(
        &self,
        completed: CompletedChat<'_>,
        fallback: Option<&Modules>,
    ) -> Vec<Output> {
        if completed.reason == FinishReason::Error {
            return vec![Output::Failed(Failure {
                status: 500,
                code: "server_error".to_owned(),
                message: "engine execution failed".to_owned(),
                param: None,
            })];
        }

        // 1. Prompt logprobs: `Event::PromptLogprobs` emits positions `1..prompt_len`.
        // `packages/openai/src/chat.rs::prompt_maps` prepends `None` for position 0, so
        // `Output::Prompt.logprobs` carries the scored positions directly (`Some(...)` whenever
        // requested, even if empty for a 1-token prompt).
        let by_id = completed.tokens_by_id;
        let prompt_logprobs = completed.return_prompt_logprobs.then(|| {
            completed
                .prompt_logprobs
                .iter()
                .map(|pos| self.decode_candidates(&pos.entries, by_id))
                .collect::<Vec<_>>()
        });

        // An echo that lists logprobs names every prompt token, which the listed tokens'
        // offsets count before the generated ones.
        let echo = completed.echo.map(|text| Echo {
            text: text.to_owned(),
            tokens: if completed.return_logprobs {
                completed
                    .prompt_ids
                    .iter()
                    .map(|&id| self.token_name(id, by_id))
                    .collect()
            } else {
                Vec::new()
            },
        });
        let offset = echo.as_ref().map_or(0, |echo| chars(&echo.tokens));

        let mut outputs = vec![Output::Prompt {
            token_ids: completed.prompt_ids.to_vec(),
            logprobs: prompt_logprobs,
            echo,
            prompt_tokens: u32::try_from(completed.prompt_tokens).unwrap_or(u32::MAX),
            cached_tokens: completed.cached_tokens,
        }];

        // 2. Decode generated tokens to text, keeping the delimiters the processor parses.
        let decoded_text = self.decode_tokens(
            completed.tokens,
            completed.skip_special_tokens,
            completed.delimiters,
        );

        // 3. Parse reasoning (`<think>...</think>`) and tool calls (`<tool_call>...</tool_call>`).
        let mut tool_calls: u32 = 0;
        let mut has_reasoning = false;

        let parsed = self.parse_message(
            completed.modules,
            fallback,
            (completed.reasoning, completed.tools),
            &decoded_text,
            completed.message,
            true,
        );
        match parsed {
            Ok(message) => {
                if !message.reasoning.is_empty() {
                    has_reasoning = true;
                    outputs.push(Output::Reasoning(message.reasoning));
                }
                if !message.content.is_empty() {
                    outputs.push(Output::Text(message.content));
                }
                for (name, arguments) in message.tool_calls {
                    let index = tool_calls;
                    tool_calls = tool_calls.saturating_add(1);
                    outputs.push(Output::ToolCall {
                        index,
                        id: next_tool_call_id(),
                        name,
                    });
                    if !arguments.is_empty() {
                        outputs.push(Output::Arguments {
                            index,
                            text: arguments,
                        });
                    }
                }
            }
            Err(message) => {
                return vec![Output::Failed(Failure {
                    status: 500,
                    code: "server_error".to_owned(),
                    message,
                    param: None,
                })];
            }
        }

        // 4. Generated tokens & per-position logprobs.
        let token_logprobs = completed.return_logprobs.then(|| {
            completed
                .token_logprobs
                .iter()
                .map(|candidates| self.decode_candidates(candidates, by_id))
                .collect::<Vec<_>>()
        });
        outputs.push(Output::Tokens {
            ids: completed.tokens.to_vec(),
            logprobs: token_logprobs,
            reasoning: has_reasoning,
            offset,
        });

        // 5. Terminal finish reason, stop reason, tool call count, and token usage.
        let ended = Ended {
            reason: completed.reason,
            stop_reason: completed.stop_reason,
            prompt_tokens: completed.prompt_tokens,
            completion_tokens: completed.completion_tokens,
        };
        outputs.push(finished_output(&ended, tool_calls, completed.cached_tokens));

        outputs
    }

    fn require_tokenizer(&self) -> Result<&LoadedTokenizer, Failure> {
        self.tokenizer.as_ref().ok_or_else(|| {
            let detail = self
                .tokenizer_error
                .as_deref()
                .unwrap_or("checkpoint has no tokenizer.json");
            invalid_request(None, format!("cannot tokenize request: {detail}"))
        })
    }

    /// The sampling parameters the workers compute of `params`, its logprob counts validated
    /// against the candidates the workers compute (`max_logprobs`) and its `bad_words`
    /// tokenized.
    fn lower_sampling(
        &self,
        params: &evoserve::request::SamplingParams,
        max_logprobs: u32,
    ) -> Result<SamplingParams, Failure> {
        // A count above the candidates the workers compute is refused; `u32::MAX` asks for
        // every candidate of the vocabulary.
        let candidates = |count: Option<u32>, param: &str| match count {
            None => Ok((false, 0)),
            Some(u32::MAX) => Err(invalid_request(
                Some(param),
                format!(
                    "{param} of -1 asks for every candidate of the vocabulary; this deployment \
                     computes at most {max_logprobs} candidates of a position"
                ),
            )),
            Some(count) if count > max_logprobs => Err(invalid_request(
                Some(param),
                format!(
                    "requested {param} of {count}, which is greater than max allowed: \
                     {max_logprobs}"
                ),
            )),
            Some(count) => Ok((true, count)),
        };
        let (return_logprobs, n_logprobs) = candidates(params.logprobs, "logprobs")?;
        let (return_prompt_logprobs, n_prompt_logprobs) =
            candidates(params.prompt_logprobs, "prompt_logprobs")?;

        // Collect `bad_words_ids` directly and tokenize any string `bad_words`.
        let mut bad_words_ids = params.bad_words_ids.clone();
        if !params.bad_words.is_empty() {
            let tokenizer = self.require_tokenizer()?;
            let mut extra = Vec::with_capacity(params.bad_words.len() * 2);
            for word in &params.bad_words {
                let direct = tokenizer
                    .encode(word, false)
                    .map_err(|err| invalid_request(Some("bad_words"), err))?;
                let spaced = tokenizer
                    .encode(&format!(" {}", word.trim_start()), false)
                    .map_err(|err| invalid_request(Some("bad_words"), err))?;
                extra.push(direct);
                extra.push(spaced);
            }
            extra.retain(|seq| !seq.is_empty());
            extra.sort();
            extra.dedup();
            bad_words_ids.extend(extra);
        }

        let sampling = SamplingParams {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            typical_p: params.typical_p,
            repetition_penalty: params.repetition_penalty,
            frequency_penalty: params.frequency_penalty,
            presence_penalty: params.presence_penalty,
            seed: Some(params.seed.unwrap_or_else(next_random_seed)),
            ignore_eos: params.ignore_eos,
            min_tokens: params.min_tokens as usize,
            logit_bias: params.logit_bias.clone(),
            return_logprobs,
            n_logprobs,
            return_prompt_logprobs,
            n_prompt_logprobs,
            bad_words_ids,
            allowed_token_ids: params.allowed_token_ids.clone(),
            ..SamplingParams::default()
        };

        sampling
            .validate()
            .map_err(|err| invalid_request(None, err.to_string()))?;
        Ok(sampling)
    }

    /// The prompt of the conversation `messages`, which the processor of the generation
    /// `modules` renders: its tokens, the image blocks spliced at each image input's placeholder,
    /// and whether the completion begins inside the message's reasoning.
    ///
    /// Each piece of the prompt is tokenized on its own ([`Piece`]): markup with the tokenizer's
    /// special tokens matched, ordinary text without them, and a special token by its
    /// identifier. An image's block stands at its placeholder in the markup; it takes the rows
    /// the processor sized it to and advances the positions of the text after it by the
    /// processor's stated advance; it carries the container the client sent, which the rank
    /// decodes when it encodes the image, under a digest of those bytes scoped by the request's
    /// `isolation_key`.
    fn build_prompt(
        &self,
        modules: &Modules,
        messages: &Messages,
        isolation_key: Option<u64>,
        trace: u64,
    ) -> Result<(Vec<u32>, MultimodalInputs, bool), Failure> {
        let tokenizer = self.require_tokenizer()?;

        // The processor renders the template; the media it reads meanwhile are `fetch` spans of
        // the request attached to this thread (`crate::package::media`).
        let template = span::request(Stage::Template, trace);
        let Prompt {
            pieces,
            inputs,
            reasoning,
        } = self
            .processors
            .render(modules, messages)
            .map_err(|error| invalid_request(None, error))?
            .map_err(|refusal| invalid_request(refusal.param.as_deref(), refusal.message))?;
        drop(template);

        // A prompt without images is tokenized whole in one stage; one with images is
        // preprocessed, each text between its blocks a tokenization of its own.
        let multimodal = !inputs.is_empty();
        let _stage = span::request(
            if multimodal {
                Stage::Preprocess
            } else {
                Stage::Tokenize
            },
            trace,
        );
        let tokenize = |encode: &dyn Fn() -> Result<Vec<u32>, String>| {
            let _tokenize = multimodal.then(|| span::request(Stage::Tokenize, trace));
            encode().map_err(|err| invalid_request(None, err))
        };

        let mut prompt_token_ids = Vec::new();
        let mut images = Vec::with_capacity(inputs.len());
        let mut inputs = inputs.into_iter().peekable();
        for piece in pieces {
            let text = match piece {
                Piece::Markup(text) => text,
                Piece::Text(text) => {
                    prompt_token_ids.extend(tokenize(&|| tokenizer.encode_text(&text))?);
                    continue;
                }
                Piece::Special(text) => {
                    let id = tokenizer.special(&text).ok_or_else(|| {
                        invalid_request(
                            None,
                            format!(
                                "the prompt names {text:?}, which is no special token of the \
                                 tokenizer"
                            ),
                        )
                    })?;
                    prompt_token_ids.push(id);
                    continue;
                }
            };

            // Splice each image's block at its placeholder: the markup between placeholders is
            // tokenized, and the block takes the rows its image encodes to.
            let mut rest = text.as_str();
            while let Some((before, after)) = inputs
                .peek()
                .and_then(|input| rest.split_once(input.placeholder.as_str()))
            {
                let Some(input) = inputs.next() else { break };
                rest = after;
                if !before.is_empty() {
                    prompt_token_ids.extend(tokenize(&|| tokenizer.encode(before, false))?);
                }

                if input.tokens == 0 {
                    return Err(invalid_request(
                        Some("messages"),
                        "unsupported multimodal content: image_url",
                    ));
                }
                let mut content_digest = storage::key::Digest::new(b"chat-image");
                content_digest.bytes(&input.bytes);
                match isolation_key {
                    Some(key) => {
                        content_digest.number(1);
                        content_digest.number(key);
                    }
                    None => content_digest.number(0),
                }

                images.push(ImageInput {
                    digest: content_digest.finish(),
                    encoded: input.bytes,
                    position: u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX),
                    num_positions: input.positions,
                    encoders: vec![ImageEncoderInput {
                        encoder: ImageEncoder::Vision,
                        num_cache_tokens: Some(input.tokens),
                        max_cache_tokens: None,
                        height: None,
                        width: None,
                    }],
                });
            }
            if !rest.is_empty() {
                prompt_token_ids.extend(tokenize(&|| tokenizer.encode(rest, false))?);
            }
        }
        if inputs.next().is_some() {
            return Err(invalid_request(
                Some("messages"),
                "the prompt renders fewer image placeholders than the request has images",
            ));
        }

        Ok((prompt_token_ids, MultimodalInputs { images }, reasoning))
    }

    /// The name a listed token goes by: `token_id:<id>` when the request names tokens by their
    /// identifiers, its text decoded alone otherwise.
    fn token_name(&self, token_id: u32, by_id: bool) -> String {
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

    fn decode_candidates(&self, entries: &[TokenLogprob], by_id: bool) -> Vec<Logprob> {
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
    fn parse_message(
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

        let prev_len = session.decoded_prefix_tokens;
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
                let Some(delta) = full_ctx.strip_prefix(&prev_ctx) else {
                    // Tokenizer rewrote characters across the context boundary: fall back to full
                    // decode and resync the prefix cursor.
                    let safe = self.safe_streaming_text(session, finished);
                    if session.message {
                        session.decoded_text = safe.clone();
                        session.decoded_prefix_tokens = total_len;
                    }
                    return self.diff_streaming_outputs(session, fallback, &safe, finished);
                };
                session.decoded_prefix_tokens = target_len;
                if !session.message {
                    session.emitted_content_len += delta.len();
                    let out = if delta.is_empty() {
                        Vec::new()
                    } else {
                        vec![Output::Text(delta.to_owned())]
                    };
                    return Ok((out, false));
                }
                session.decoded_text.push_str(delta);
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
    pub(super) fn format_events<F>(
        &self,
        session: &mut ChatFormatSession,
        fallback: Option<&Modules>,
        mut respond_fn: F,
        events: Vec<(u32, u64, Event)>,
    ) -> Result<FormattedBatch, String>
    where
        F: FnMut(
            &str,
            &evoserve::request::Request,
            &[Output],
        ) -> Result<evoserve::handler::Response, String>,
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

        let mut start = 0;
        while start < events.len() && !batch.finished {
            // The run of events of one choice.
            let choice = events[start].0;
            let length = events[start..]
                .iter()
                .take_while(|(of, ..)| *of == choice)
                .count();
            let run: Vec<(u64, Event)> = events[start..start + length]
                .iter()
                .map(|(_, at_ns, event)| (*at_ns, event.clone()))
                .collect();
            start += length;

            // The run's tokens decoded and parsed into the choice's outputs.
            let detokenize = span::request(Stage::Detokenize, session.trace);
            let calls = match choice {
                0 => self.format_choice(session, fallback, run, &mut batch)?,
                choice => {
                    let index = usize::try_from(choice - 1).unwrap_or(usize::MAX);
                    let sub = others
                        .get_mut(index)
                        .ok_or_else(|| format!("the request has no choice {choice}"))?;
                    self.format_choice(sub, fallback, run, &mut batch)?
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

                        // A streamed session's batch holds the events the daemon drained together,
                        // one step's tokens; a session that does not stream receives its whole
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
                        let generated = u32::try_from(session.tokens.len()).unwrap_or(u32::MAX);
                        super::handlers::close_respond_span_async(super::handlers::RespondSpan {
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
                        });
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
                    let end_samples = close_respond_span(
                        session.probe_request_id,
                        session.priority,
                        session.arrived_at,
                        admitted_at,
                        session.emitted_at,
                        at_ns,
                        u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX),
                        u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX),
                        0,
                        Vec::new(),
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
struct Ended {
    reason: FinishReason,
    stop_reason: Option<StopReason>,
    prompt_tokens: usize,
    completion_tokens: usize,
}

/// The `Output::Finished` of a choice that ended as `ended`, with `tool_calls` calls and
/// `cached_tokens` of its prompt cached: why it finished in vLLM's words, the stop that ended it,
/// and its usage.
fn finished_output(ended: &Ended, tool_calls: u32, cached_tokens: u32) -> Output {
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

/// Closes one `Handler::respond` probe span synchronously via [`super::handlers`].
#[expect(clippy::too_many_arguments, reason = "Handler::respond span fields")]
fn close_respond_span(
    request_id: u64,
    priority: i32,
    arrived_at: u64,
    admitted_at: u64,
    emitted_at: u64,
    end_ns: u64,
    prompt: u32,
    generated: u32,
    pending: u32,
    tokens: Vec<u32>,
) -> Vec<wire::ProbeSample> {
    super::handlers::close_respond_span_sync(super::handlers::RespondSpan {
        request_id,
        priority,
        arrived_at,
        admitted_at,
        emitted_at,
        end_ns,
        prompt,
        generated,
        pending,
        tokens,
    })
}

fn read_context_length(config_text: &str) -> Option<u32> {
    let config: Value = serde_json::from_str(config_text).ok()?;
    config
        .get("max_position_embeddings")
        .or_else(|| config.pointer("/text_config/max_position_embeddings"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
}

/// The message a processor parsed a completion into (`evoserve::processor::Processor::parse`):
/// its reasoning, its visible text, and each tool call's function and arguments.
#[derive(Debug, Default, PartialEq, Eq)]
struct ParsedMessage {
    reasoning: String,
    content: String,
    tool_calls: Vec<(String, String)>,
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
fn chars(names: &[String]) -> u32 {
    let count: usize = names.iter().map(|name| name.chars().count()).sum();
    u32::try_from(count).unwrap_or(u32::MAX)
}

fn invalid_request(param: Option<&str>, message: impl Into<String>) -> Failure {
    Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message: message.into(),
        param: param.map(str::to_owned),
    }
}

fn next_random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn next_tool_call_id() -> String {
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut digest = storage::key::Digest::new(b"tool-call-id");
    digest.number(nanos);
    digest.number(seq);
    let hash = digest.finish();
    let mut hex = String::with_capacity(24);
    for byte in &hash[..12] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    format!("call_{hex}")
}

fn read_optional(dir: &Path, name: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(name)).ok()
}

fn read_vocab_size(config_text: &str) -> Option<u32> {
    let config: Value = serde_json::from_str(config_text).ok()?;
    config
        .get("vocab_size")
        .or_else(|| config.pointer("/text_config/vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|size| u32::try_from(size).ok())
}

/// The tokens a request may generate under `bound`, given the room `max_model_len` leaves
/// after its `prompt_len` prompt tokens. A prompt that leaves no room is refused naming its
/// prompt field `prompt_param`, and a stated bound past the room is refused naming its field:
/// nothing is cut short without the client asking.
fn resolve_max_tokens(
    bound: TokenBound,
    max_model_len: u32,
    prompt_len: u32,
    prompt_param: &str,
) -> Result<u32, Failure> {
    let room = max_model_len
        .checked_sub(prompt_len)
        .filter(|&room| room > 0)
        .ok_or_else(|| {
            invalid_request(
                Some(prompt_param),
                format!(
                    "prompt length ({prompt_len}) exceeds or equals max_model_len ({max_model_len})"
                ),
            )
        })?;

    match bound {
        TokenBound::Stated(tokens) if tokens > room => Err(invalid_request(
            Some("max_tokens"),
            format!(
                "'max_tokens' is too large: {tokens}. This model's maximum context length is \
                 {max_model_len} tokens and your request has {prompt_len} input tokens \
                 ({tokens} > {max_model_len} - {prompt_len})."
            ),
        )),
        TokenBound::Stated(tokens) => Ok(tokens),
        TokenBound::Room { cap } => Ok(cap.map_or(room, |cap| cap.min(room))),
    }
}

/// The tools the model may call in the conversation `messages`, as the JSON array it states
/// them in (`tools`); `None` when it states none, and the processor parses no call.
fn conversation_tools(messages: &Messages) -> Result<Option<String>, Failure> {
    let conversation: Value = serde_json::from_slice(messages.json()).map_err(|error| {
        invalid_request(
            Some("messages"),
            format!("the conversation is not JSON: {error}"),
        )
    })?;
    Ok(conversation
        .get("tools")
        .filter(|tools| tools.as_array().is_some_and(|list| !list.is_empty()))
        .map(Value::to_string))
}

/// Registers tokens declared in `tokenizer_config.json` (`added_tokens_decoder`, named special
/// tokens, `extra_special_tokens`, `additional_special_tokens`) when missing from `tokenizer.json`.
fn register_declared_tokens(tokenizer: &mut Tokenizer, declared: DeclaredTokens) {
    let mut registered: HashSet<String> = tokenizer
        .get_added_tokens_decoder()
        .into_values()
        .map(|tok| tok.content)
        .collect();

    // 1. Register any `added_tokens_decoder` entries in ascending ID order.
    let mut decoder_entries: Vec<(u32, DeclaredToken)> = declared
        .added_tokens_decoder
        .into_iter()
        .filter_map(|(id, tok)| id.parse::<u32>().ok().map(|n| (n, tok)))
        .collect();
    decoder_entries.sort_by_key(|(id, _)| *id);
    for (_, tok) in decoder_entries {
        let added = tok.into_added_token(false);
        if registered.insert(added.content.clone()) {
            if added.special {
                tokenizer.add_special_tokens(&[added]);
            } else {
                tokenizer.add_tokens(&[added]);
            }
        }
    }

    // 2. Register named and extra special tokens in transformers 5.x declaration order.
    let named = [
        declared.bos_token,
        declared.eos_token,
        declared.unk_token,
        declared.sep_token,
        declared.pad_token,
        declared.cls_token,
        declared.mask_token,
    ]
    .into_iter()
    .flatten();
    let (model_specific, listed) = match declared.extra_special_tokens {
        Some(ExtraTokens::Named(table)) => (table.into_values().collect(), Vec::new()),
        Some(ExtraTokens::Listed(list)) => (Vec::new(), list),
        None => (Vec::new(), declared.additional_special_tokens),
    };
    for tok in named
        .chain(model_specific)
        .map(|t| t.into_added_token(true))
        .chain(listed.into_iter().map(|t| t.into_added_token(false)))
    {
        if registered.insert(tok.content.clone()) {
            if tok.special {
                tokenizer.add_special_tokens(&[tok]);
            } else {
                tokenizer.add_tokens(&[tok]);
            }
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct DeclaredTokens {
    added_tokens_decoder: HashMap<String, DeclaredToken>,
    bos_token: Option<DeclaredToken>,
    eos_token: Option<DeclaredToken>,
    unk_token: Option<DeclaredToken>,
    sep_token: Option<DeclaredToken>,
    pad_token: Option<DeclaredToken>,
    cls_token: Option<DeclaredToken>,
    mask_token: Option<DeclaredToken>,
    extra_special_tokens: Option<ExtraTokens>,
    additional_special_tokens: Vec<DeclaredToken>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ExtraTokens {
    Listed(Vec<DeclaredToken>),
    Named(IndexMap<String, DeclaredToken>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum DeclaredToken {
    Text(String),
    Token {
        content: String,
        #[serde(default)]
        single_word: bool,
        #[serde(default)]
        lstrip: bool,
        #[serde(default)]
        rstrip: bool,
        normalized: Option<bool>,
        special: Option<bool>,
    },
}

impl DeclaredToken {
    fn into_added_token(self, force_special: bool) -> AddedToken {
        match self {
            Self::Text(content) => AddedToken::from(content, true),
            Self::Token {
                content,
                single_word,
                lstrip,
                rstrip,
                normalized,
                special,
            } => {
                let special = force_special || special.unwrap_or(false);
                AddedToken::from(content, special)
                    .single_word(single_word)
                    .lstrip(lstrip)
                    .rstrip(rstrip)
                    .normalized(normalized.unwrap_or(!special))
            }
        }
    }
}

/// The checkpoint's configuration, which states the model's context and vocabulary.
const CONFIG: &str = "config.json";

/// The tokenizer's metadata beside its definition (`tokenizer.json`).
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

/// The generation defaults a checkpoint may publish.
const GENERATION_CONFIG: &str = "generation_config.json";

fn default_true() -> bool {
    true
}

/// The tokens of one prompt of a generation, with what its choices are formatted from
/// ([`ChatEngine::prompt_tokens`]).
struct PromptTokens {
    token_ids: Vec<u32>,
    multimodal_inputs: MultimodalInputs,
    /// Whether the completion begins inside the message's reasoning.
    reasoning: bool,
    /// The tools the model may call, as a JSON array; `None` when it may call none.
    tools: Option<String>,
    /// Whether the completion is parsed into a chat message.
    message: bool,
    /// The special tokens the completion's text keeps for the processor's parse.
    delimiters: Vec<u32>,
    /// The text an echo of the prompt prepends.
    echo: Option<String>,
    /// The field of the generation a refusal of the prompt's length names.
    param: &'static str,
}

/// What the choices of a generation share of a lowered request, before its generation request is built
/// ([`ChatEngine::lower`]).
struct Lowering {
    request_id: RequestId,
    /// The trace id the daemon gave the request.
    trace: u64,
    prompt_token_ids: Vec<u32>,
    multimodal_inputs: MultimodalInputs,
    sampling: SamplingParams,
    max_und_tokens: usize,
    cache: CachePolicy,
    /// The tools the model may call, as a JSON array.
    tools: Option<String>,
    /// Whether the completion begins inside the message's reasoning.
    reasoning: bool,
    /// The generation whose processor rendered the prompt.
    modules: Modules,
    message: bool,
    delimiters: Vec<u32>,
    echo: Option<String>,
}

/// The cache policy `generate` states (`cache_salt`, `cache_read` and `cache_write`). Prompt
/// logprobs require scoring every prompt token, which a prefix-cache read skips.
fn cache_policy(generate: &Generate, sampling: &SamplingParams) -> CachePolicy {
    let mut cache = CachePolicy {
        isolation_key: storage::key::isolation(generate.cache_salt.as_deref(), None),
        ..CachePolicy::default()
    };
    if let Some(read) = generate.cache_read {
        cache.read = read;
    }
    if let Some(write) = generate.cache_write {
        cache.write = write;
    }
    cache.read &= !sampling.prompt_logprobs_requested();
    cache
}

/// `ids` cut to `truncation` tokens (`Truncation::Context`: the longest prompt `max_model_len`
/// leaves a token of room after), keeping the first ones, or the last ones from the left side
/// (`side`, else the tokenizer's `truncation_side`), as vLLM truncates a prompt.
fn truncate_prompt(
    mut ids: Vec<u32>,
    truncation: Option<Truncation>,
    side: Option<evoserve::request::TruncationSide>,
    tokenizer_side: Option<TruncationSide>,
    max_model_len: u32,
) -> Result<Vec<u32>, Failure> {
    let limit = match truncation {
        None => return Ok(ids),
        Some(Truncation::Context) => max_model_len.saturating_sub(1) as usize,
        Some(Truncation::Tokens(limit)) if limit > max_model_len => {
            return Err(invalid_request(
                Some("truncate_prompt_tokens"),
                format!(
                    "truncate_prompt_tokens={limit} cannot be greater than max_model_len \
                     ({max_model_len}). Please request a smaller truncation size."
                ),
            ));
        }
        Some(Truncation::Tokens(limit)) => limit as usize,
    };
    if limit >= ids.len() {
        return Ok(ids);
    }
    let left = match side {
        Some(side) => side == evoserve::request::TruncationSide::Left,
        None => tokenizer_side == Some(TruncationSide::Left),
    };
    if left {
        ids.drain(..ids.len() - limit);
    } else {
        ids.truncate(limit);
    }
    Ok(ids)
}

/// The side a tokenizer truncates from (`tokenizer_config.json`'s `truncation_side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TruncationSide {
    Left,
    Right,
}

#[cfg(test)]
mod tests {
    use std::fs;

    use base64::Engine as _;
    use serde_json::json;
    use tempfile::tempdir;
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    use super::*;

    /// The generation the tests' requests are processed by: the tree's built-in packages.
    fn modules() -> Modules {
        let builtins = proto::config::Package {
            directory: "packages/builtins".to_owned(),
            digest: "tree".to_owned(),
            kernels: proto::config::Kernels::new(),
        };
        Modules::of(&builtins, None)
    }

    /// The chat engine of the checkpoint at `dir`, its requests processed by the processors the
    /// tree's built-in packages register, which read images through the engine's media backend.
    fn engine(dir: &Path, max_model_len: u32) -> ChatEngine {
        let engine = ChatEngine::load(dir, None, false, max_model_len, &[]);
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        engine
            .processors
            .adopt(&modules(), (builtins.clone(), None));
        engine
    }

    /// Builds a minimal Qwen3-like checkpoint on disk (BPE tokenizer with ChatML / `<think>` /
    /// `<tool_call>` / `<|image_pad|>` tokens, `config.json`, `tokenizer_config.json`,
    /// `chat_template.jinja`, and optional `generation_config.json` / Qwen-VL processor files).
    /// A byte-level BPE tokenizer without merges whose vocabulary is one token per printable
    /// ASCII character, newline and tab, so any such text encodes cleanly, and one per byte-level
    /// character of `characters`.
    fn byte_level_tokenizer(characters: &[&str]) -> Tokenizer {
        let mut vocab: Vocab = Vocab::new();
        let mut next_id = 0_u32;
        vocab.insert("<unk>".to_owned(), next_id);
        next_id += 1;
        for byte in (*b"\n\t").into_iter().chain(32_u8..=126_u8) {
            let ch = if byte == b' ' {
                "Ġ".to_owned()
            } else if byte == b'\n' {
                "Ċ".to_owned()
            } else if byte == b'\t' {
                "ĉ".to_owned()
            } else {
                (byte as char).to_string()
            };
            vocab.insert(ch, next_id);
            next_id += 1;
        }
        for &character in characters {
            vocab.insert(character.to_owned(), next_id);
            next_id += 1;
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
    }

    fn fixture_checkpoint(vision: bool, gen_config: Option<&str>) -> tempfile::TempDir {
        let dir = tempdir().unwrap();

        let mut tokenizer = byte_level_tokenizer(&[]);
        tokenizer.add_special_tokens(&[
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<|vision_start|>", true),
            AddedToken::from("<|vision_end|>", true),
            AddedToken::from("<|image_pad|>", true),
        ]);
        tokenizer.add_tokens(&[
            AddedToken::from("<think>", false),
            AddedToken::from("</think>", false),
            AddedToken::from("<tool_call>", false),
            AddedToken::from("</tool_call>", false),
        ]);
        tokenizer
            .save(dir.path().join("tokenizer.json"), false)
            .unwrap();

        let arch = if vision {
            "Qwen3_5MoeForConditionalGeneration"
        } else {
            "Qwen3ForCausalLM"
        };
        let config = if vision {
            json!({
                "architectures": [arch],
                "text_config": { "max_position_embeddings": 2048 }
            })
        } else {
            json!({
                "architectures": [arch],
                "max_position_embeddings": 1024
            })
        };
        fs::write(dir.path().join("config.json"), config.to_string()).unwrap();

        fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({
                "eos_token": "<|im_end|>",
                "bos_token": "<|endoftext|>"
            })
            .to_string(),
        )
        .unwrap();

        let template = concat!(
            "{%- if tools %}<|im_start|>system\n# Tools\n",
            "{%- for tool in tools %}{{ tool | tojson }}\n{%- endfor %}<|im_end|>\n{%- endif %}",
            "{%- for message in messages %}",
            "<|im_start|>{{ message.role }}\n",
            "{%- if message.content is string %}{{ message.content }}",
            "{%- else %}{%- for part in message.content %}",
            "{%- if part.type == 'text' %}{{ part.text }}",
            "{%- elif part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>",
            "{%- endif %}{%- endfor %}{%- endif %}",
            "{%- if message.reasoning_content is defined and message.reasoning_content %}",
            "<think>{{ message.reasoning_content }}</think>",
            "{%- endif %}",
            "<|im_end|>\n{%- endfor %}",
            "{%- if add_generation_prompt %}<|im_start|>assistant\n",
            "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}",
            "{%- endif %}"
        );
        fs::write(dir.path().join("chat_template.jinja"), template).unwrap();

        if let Some(gc) = gen_config {
            fs::write(dir.path().join("generation_config.json"), gc).unwrap();
        }
        if vision {
            let proc = json!({
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "size": { "shortest_edge": 65536, "longest_edge": 16777216 }
            })
            .to_string();
            fs::write(dir.path().join("preprocessor_config.json"), &proc).unwrap();
            fs::write(dir.path().join("video_preprocessor_config.json"), &proc).unwrap();
        }
        dir
    }

    fn png_data_url(width: u32, height: u32) -> String {
        let img = image::RgbImage::new(width, height);
        let mut bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        )
    }

    /// A chat request's stated bound must fit the context with its prompt, as OpenAI and vLLM
    /// refuse one that cannot; with none stated, the completion takes the room the context
    /// leaves, at most the checkpoint's `max_new_tokens` that the protocol handler states.
    #[test]
    fn chat_token_bounds_fit_the_context_or_are_refused() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let lower = |field: Option<(&str, usize)>| {
            let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
            if let Some((name, tokens)) = field {
                body[name] = json!(tokens);
            }
            lower_chat(&engine, body.to_string().as_bytes(), RequestId(1), None, 20)
        };

        // The fixture's context is 1024 positions.
        let unbounded = lower(None).unwrap();
        let room = 1024 - unbounded.generation.prompt_token_ids.len();
        assert_eq!(unbounded.generation.max_und_tokens, room);

        for name in ["max_tokens", "max_completion_tokens"] {
            let whole = lower(Some((name, room))).unwrap();
            assert_eq!(whole.generation.max_und_tokens, room);

            let refused = lower(Some((name, room + 1)))
                .err()
                .expect("a bound past the room is refused");
            // The engine names the bound by the generation's field, whichever of the protocol's
            // two names the client stated it by.
            assert_eq!(refused.status, 400);
            assert_eq!(refused.param.as_deref(), Some("max_tokens"), "{refused:?}");
        }

        let capped = |tokens| {
            lower(Some(("max_new_tokens", tokens)))
                .unwrap()
                .generation
                .max_und_tokens
        };
        assert_eq!(capped(8), 8);
        assert_eq!(capped(room + 100), room);
    }

    #[test]
    fn sampling_defaults_and_all_parameters_lower_and_validate() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);

        // Unset temperature defaults to 1.0 (OpenAI/vLLM default), max_tokens fills context.
        let default_req = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let lowered = lower_chat(
            &engine,
            &default_req.to_string().into_bytes(),
            RequestId(1),
            None,
            20,
        )
        .expect("lower default request");
        assert_eq!(lowered.generation.sampling.temperature, 1.0);
        assert_eq!(lowered.generation.sampling.top_p, 1.0);
        assert_eq!(lowered.generation.sampling.top_k, 0);
        assert_eq!(lowered.generation.sampling.min_p, 0.0);
        assert_eq!(lowered.generation.sampling.typical_p, 1.0);
        assert_eq!(lowered.generation.sampling.repetition_penalty, 1.0);
        assert_eq!(
            lowered.generation.max_und_tokens,
            1024 - lowered.generation.prompt_token_ids.len()
        );
        assert!(lowered.generation.cache.read);
        assert!(lowered.skip_special_tokens);

        // Explicit full sampling parameters, logprobs, prompt_logprobs, cache_salt.
        let full_req = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "typical_p": 0.95,
            "seed": 42,
            "ignore_eos": true,
            "min_tokens": 2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25,
            "repetition_penalty": 1.1,
            "logit_bias": {"10": 1.5, "2": -2.0},
            "bad_words_ids": [[1, 2]],
            "allowed_token_ids": [1, 2, 3],
            "skip_special_tokens": false,
            "logprobs": true,
            "top_logprobs": 5,
            "prompt_logprobs": 5,
            "priority": -3,
            "cache_salt": "tenant-a"
        });
        let lowered = lower_chat(
            &engine,
            &full_req.to_string().into_bytes(),
            RequestId(2),
            None,
            20,
        )
        .expect("lower full request");
        let s = &lowered.generation.sampling;
        assert_eq!(s.temperature, 0.0);
        assert_eq!(s.top_p, 0.9);
        assert_eq!(s.top_k, 40);
        assert_eq!(s.min_p, 0.05);
        assert_eq!(s.typical_p, 0.95);
        assert_eq!(s.seed, Some(42));
        assert!(s.ignore_eos);
        assert_eq!(s.min_tokens, 2);
        assert_eq!(s.presence_penalty, 0.5);
        assert_eq!(s.frequency_penalty, 0.25);
        assert_eq!(s.repetition_penalty, 1.1);
        assert_eq!(s.logit_bias, vec![(2, -2.0), (10, 1.5)]);
        assert_eq!(s.bad_words_ids, vec![vec![1, 2]]);
        assert_eq!(s.allowed_token_ids, Some(vec![1, 2, 3]));
        assert!(s.return_logprobs);
        assert_eq!(s.n_logprobs, 5);
        assert!(s.return_prompt_logprobs);
        assert_eq!(s.n_prompt_logprobs, 5);
        assert!(!lowered.skip_special_tokens);
        assert_eq!(lowered.generation.priority, -3);
        assert!(lowered.generation.cache.isolation_key.is_some());
        // Prompt logprobs disables prefix-cache reads so every prompt position is scored.
        assert!(!lowered.generation.cache.read);
        assert!(lowered.generation.cache.write);

        // Invalid parameters produce 400 `invalid_request_error` rather than 500 or panicking.
        for bad in [
            json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
            json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 50}),
            json!({"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"abc": 1.0}}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "max_completion_tokens": 2}),
        ] {
            let err = lower_chat(
                &engine,
                &bad.to_string().into_bytes(),
                RequestId(3),
                None,
                20,
            )
            .err()
            .expect("invalid request should fail");
            assert_eq!(err.status, 400, "{bad} -> {err:?}");
            assert_eq!(err.code, "invalid_request_error");
        }
    }

    #[test]
    fn checkpoint_generation_config_defaults_and_bool_prompt_logprobs() {
        use super::super::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(
            false,
            Some(
                r#"{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "eos_token_id": [151645, 151643]}"#,
            ),
        );
        let engine = engine(dir.path(), 0);
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: b"{}".to_vec(),
                stats_json: b"[]".to_vec(),
                events_json: b"[]".to_vec(),
                generation_config: engine.generation_config().to_vec(),
                fetch: None,
            },
        )
        .expect("instantiate HandlerHost");
        let body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "prompt_logprobs": true,
            "top_logprobs": 3
        })
        .to_string();
        let req_wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let AcceptedFrame::Compute { request, .. } = host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
            panic!("expected Action::Generate");
        };
        let lowered = engine
            .lower(&modules(), generate, RequestId(1), 0, None, 20)
            .unwrap()
            .remove(0);
        assert_eq!(lowered.generation.sampling.temperature, 0.6);
        assert_eq!(lowered.generation.sampling.top_p, 0.95);
        assert_eq!(lowered.generation.sampling.top_k, 20);
        assert!(lowered.generation.sampling.return_logprobs);
        assert_eq!(lowered.generation.sampling.n_logprobs, 3);
        assert!(lowered.generation.sampling.return_prompt_logprobs);
        assert_eq!(lowered.generation.sampling.n_prompt_logprobs, 0);
    }

    #[test]
    fn vision_data_url_splices_qwen_vl_image_blocks_with_stable_digest() {
        let dir = fixture_checkpoint(true, None);
        let engine = engine(dir.path(), 0);

        // 672x448 -> 42x28 patches -> 21x14 = 294 merged tokens, 21 positions (matches test_vision_package_http.py).
        let img_url = png_data_url(672, 448);
        let png = base64::engine::general_purpose::STANDARD
            .decode(img_url.trim_start_matches("data:image/png;base64,"))
            .unwrap();
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "What shapes?"}
                ]
            }],
            "max_completion_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let r1 = lower_chat(
            &engine,
            &req.to_string().into_bytes(),
            RequestId(1),
            None,
            20,
        )
        .expect("lower vision request");
        assert_eq!(r1.generation.multimodal_inputs.images.len(), 1);
        let image = &r1.generation.multimodal_inputs.images[0];
        assert_eq!(image.num_positions, 21);
        // The input the image's encode decodes is the container the client sent.
        assert_eq!(image.encoded, png);
        assert_eq!(image.encoders.len(), 1);
        assert_eq!(image.encoders[0].encoder, ImageEncoder::Vision);
        assert_eq!(image.encoders[0].num_cache_tokens, Some(294));
        // `<|image_pad|>` itself is spliced out; the image sits immediately after `<|vision_start|>`.
        let pad_id = engine
            .tokenizer
            .as_ref()
            .unwrap()
            .token_to_id("<|image_pad|>")
            .unwrap();
        assert!(!r1.generation.prompt_token_ids.contains(&pad_id));

        // Sending the identical image again yields the exact same content digest for cache reuse.
        let r2 = lower_chat(
            &engine,
            &req.to_string().into_bytes(),
            RequestId(2),
            None,
            20,
        )
        .expect("lower second vision request");
        assert_eq!(
            r1.generation.multimodal_inputs.images[0].digest,
            r2.generation.multimodal_inputs.images[0].digest
        );
    }

    #[test]
    fn build_outputs_formats_logprobs_reasoning_tool_calls_and_stop_reason() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();

        let prompt_ids = tok
            .encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                false,
            )
            .unwrap();
        let gen_text = "<think>step</think>hello<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}\n</tool_call>";
        let gen_ids = tok.encode(gen_text, false).unwrap();

        let tools = json!([{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }}])
        .to_string();

        let prompt_positions: Vec<PositionLogprobs> = prompt_ids[1..]
            .iter()
            .map(|&id| PositionLogprobs {
                entries: vec![TokenLogprob {
                    token_id: id,
                    logprob: -0.25,
                    rank: 1,
                }],
            })
            .collect();
        let token_positions: Vec<Vec<TokenLogprob>> = gen_ids
            .iter()
            .map(|&id| {
                vec![TokenLogprob {
                    token_id: id,
                    logprob: -0.1,
                    rank: 1,
                }]
            })
            .collect();

        let outputs = engine.build_outputs(
            CompletedChat {
                prompt_ids: &prompt_ids,
                reasoning: false,
                modules: Some(&modules()),
                tokens: &gen_ids,
                token_logprobs: &token_positions,
                prompt_logprobs: &prompt_positions,
                return_logprobs: true,
                return_prompt_logprobs: true,
                skip_special_tokens: true,
                delimiters: &[],
                tools: Some(&tools),
                reason: FinishReason::Stop,
                stop_reason: Some(StopReason::Token(151645)),
                prompt_tokens: prompt_ids.len(),
                completion_tokens: gen_ids.len(),
                cached_tokens: 2,
                message: true,
                echo: None,
                tokens_by_id: false,
            },
            None,
        );

        // Verify Prompt logprobs count matches positions `1..prompt_ids.len()`.
        match &outputs[0] {
            Output::Prompt {
                token_ids,
                logprobs: Some(lp),
                echo: None,
                ..
            } => {
                assert_eq!(token_ids, &prompt_ids);
                assert_eq!(lp.len(), prompt_ids.len() - 1);
            }
            other => panic!("expected Output::Prompt with logprobs, got {other:?}"),
        }

        assert!(
            outputs
                .iter()
                .any(|o| matches!(o, Output::Reasoning(r) if r == "step"))
        );
        assert!(
            outputs
                .iter()
                .any(|o| matches!(o, Output::Text(t) if t == "hello"))
        );
        assert!(outputs.iter().any(
            |o| matches!(o, Output::ToolCall { index: 0, name, .. } if name == "get_weather")
        ));
        assert!(
            outputs
                .iter()
                .any(|o| matches!(o, Output::Arguments { index: 0, text } if text.contains("SF")))
        );
        assert!(outputs.iter().any(|o| matches!(
            o,
            Output::Tokens { ids, logprobs: Some(lp), reasoning: true, .. }
                if ids.len() == gen_ids.len() && lp.len() == gen_ids.len()
        )));
        assert!(outputs.iter().any(|o| matches!(
            o,
            Output::Finished {
                reason,
                stop: Some(Stop::Token(151645)),
                tool_calls: 1,
                usage: Usage { cached_tokens: 2, .. },
            } if reason == "stop"
        )));
    }

    #[test]
    fn missing_tokenizer_allows_token_prompts_and_refuses_messages() {
        let dir = tempdir().unwrap();
        let engine = engine(dir.path(), 128);

        // A completion of token identifiers takes no tokenizer.
        let direct = json!({
            "prompt": [1, 2, 3],
            "max_tokens": 8,
            "temperature": 0.0
        });
        let lowered = lower_completions(
            &engine,
            &direct.to_string().into_bytes(),
            RequestId(1),
            None,
            20,
        )
        .expect("a token prompt works without tokenizer.json");
        assert_eq!(lowered[0].generation.prompt_token_ids, vec![1, 2, 3]);
        assert_eq!(lowered[0].generation.max_und_tokens, 8);

        // A text prompt and a conversation need the tokenizer.
        let text = json!({"prompt": "hi"});
        let err = lower_completions(
            &engine,
            &text.to_string().into_bytes(),
            RequestId(2),
            None,
            20,
        )
        .err()
        .expect("a text prompt fails cleanly when tokenizer.json is absent");
        assert_eq!(err.status, 400);

        let msgs = json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        let err = lower_chat(
            &engine,
            &msgs.to_string().into_bytes(),
            RequestId(2),
            None,
            20,
        )
        .err()
        .expect("messages fails cleanly when tokenizer.json is absent");
        assert_eq!(err.status, 400);
        assert_eq!(err.code, "invalid_request_error");
    }

    /// A choice's outputs as the request's whole response: its finish, then the request's end
    /// with the choice's usage.
    fn ended(mut outputs: Vec<Output>) -> Vec<Output> {
        let usage = outputs.iter().find_map(|output| match output {
            Output::Finished { usage, .. } => Some(usage.clone()),
            _ => None,
        });
        outputs.extend(usage.map(Output::Done));
        outputs
    }

    #[test]
    fn outputs_round_trip_through_openai_wasm_handler_non_stream_and_stream() {
        use super::super::handlers::{HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();

        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: b"{}".to_vec(),
                stats_json: b"[]".to_vec(),
                events_json: b"[]".to_vec(),
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");

        // 1. Non-streaming with `logprobs`, `top_logprobs`, `prompt_logprobs`, and `stop`.
        let body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "stop": " wor",
            "logprobs": true,
            "top_logprobs": 2,
            "prompt_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": false}
        })
        .to_string();
        let req_wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        assert_eq!(key, "/v1/chat/completions");

        let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
        let prompt_ids = &lowered.generation.prompt_token_ids;
        let gen_ids = tok.encode("hello world", false).unwrap();

        let prompt_positions: Vec<PositionLogprobs> = prompt_ids[1..]
            .iter()
            .map(|&id| PositionLogprobs {
                entries: vec![TokenLogprob {
                    token_id: id,
                    logprob: -0.2,
                    rank: 1,
                }],
            })
            .collect();
        let token_positions: Vec<Vec<TokenLogprob>> = gen_ids
            .iter()
            .map(|&id| {
                vec![TokenLogprob {
                    token_id: id,
                    logprob: -0.05,
                    rank: 1,
                }]
            })
            .collect();

        // Stop-string truncation (`" wor"` excluded) happens inside the OpenAI wasm `Handler`.
        let outputs = engine.build_outputs(
            CompletedChat {
                prompt_ids,
                reasoning: false,
                modules: Some(&modules()),
                tokens: &gen_ids,
                token_logprobs: &token_positions,
                prompt_logprobs: &prompt_positions,
                return_logprobs: true,
                return_prompt_logprobs: true,
                skip_special_tokens: true,
                delimiters: &[],
                tools: None,
                reason: FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: prompt_ids.len(),
                completion_tokens: gen_ids.len(),
                cached_tokens: 0,
                message: true,
                echo: None,
                tokens_by_id: false,
            },
            None,
        );
        let http_resp = host.respond(&key, &request, &ended(outputs)).unwrap();
        assert!(http_resp.finished);
        let text = std::str::from_utf8(&http_resp.bytes).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
        let json_body: Value =
            serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(json_body["choices"][0]["message"]["content"], "hello");
        assert_eq!(json_body["choices"][0]["stop_reason"], " wor");
        // Prompt logprobs has `null` at position 0 and maps for positions `1..prompt_ids.len()`.
        let plp = json_body["prompt_logprobs"].as_array().unwrap();
        assert_eq!(plp.len(), prompt_ids.len());
        assert!(plp[0].is_null());
        assert!(plp[1].is_object());
        assert_eq!(
            json_body["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            gen_ids.len()
        );

        // 2. Streaming (`stream: true`) concatenating head (`&[]`) + chunked SSE (`&outputs`).
        let stream_body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": false}
        })
        .to_string();
        let stream_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            stream_body.len(),
            stream_body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(stream_req.as_bytes()).unwrap()
        else {
            panic!("expected streamed Compute frame");
        };
        assert!(request.is_streamed());
        let stream_outputs = engine.build_outputs(
            CompletedChat {
                prompt_ids,
                reasoning: false,
                modules: Some(&modules()),
                tokens: &gen_ids,
                token_logprobs: &[],
                prompt_logprobs: &[],
                return_logprobs: false,
                return_prompt_logprobs: false,
                skip_special_tokens: true,
                delimiters: &[],
                tools: None,
                reason: FinishReason::Eos,
                stop_reason: None,
                prompt_tokens: prompt_ids.len(),
                completion_tokens: gen_ids.len(),
                cached_tokens: 0,
                message: true,
                echo: None,
                tokens_by_id: false,
            },
            None,
        );
        let mut wire = host.respond(&key, &request, &[]).unwrap().bytes;
        wire.extend_from_slice(
            &host
                .respond(&key, &request, &ended(stream_outputs))
                .unwrap()
                .bytes,
        );
        let wire_text = std::str::from_utf8(&wire).unwrap();
        assert!(wire_text.starts_with("HTTP/1.1 200 OK\r\n"), "{wire_text}");
        assert!(wire_text.contains("text/event-stream"), "{wire_text}");
        assert!(
            wire_text.contains("transfer-encoding: chunked"),
            "{wire_text}"
        );
        assert!(wire_text.contains("hello world"), "{wire_text}");
        assert!(wire_text.contains("data: [DONE]\n\n"), "{wire_text}");
        assert!(wire_text.ends_with("0\r\n\r\n"), "{wire_text}");
    }

    #[test]
    fn chat_format_session_stays_small_for_large_prompts_and_coalesces_tokens() {
        use super::super::handlers::{HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 131_072);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: b"{}".to_vec(),
                stats_json: b"[]".to_vec(),
                events_json: b"[]".to_vec(),
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");

        // Build a large (~200 KB) streaming request with a 65K-token prompt.
        let large_ids: Vec<u32> = vec![10; 65_536];
        let body = json!({
            "model": "qwen3-test",
            "prompt": large_ids,
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();
        assert!(body.len() > 150_000);
        let req_wire = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        let lowered = lower_completions(&engine, body.as_bytes(), RequestId(7), None, 20)
            .unwrap()
            .remove(0);
        let mut session = ChatFormatSession::new(key, request, &lowered, 7, 1_000);

        // Encoded session must be O(1) — neither the raw HTTP body nor the 65K prompt_ids
        // should be serialized across FormatEvents IPC.
        let encoded = service::msgpack::encode(&session).unwrap();
        assert!(
            encoded.len() < 2048,
            "ChatFormatSession must stay O(1) for large prompts, got {} bytes",
            encoded.len()
        );

        // Coalesce multiple speculative TextTokens in a single format_events call and verify
        // one handler respond call states the prompt and the whole token run.
        let gen_ids = tok.encode("hello world", false).unwrap();
        assert!(gen_ids.len() >= 2);
        let mut events: Vec<(u32, u64, Event)> = vec![(
            0,
            2_000,
            Event::Scheduled {
                cached_tokens: 0,
                queued_at: 1_000.0,
                scheduled_at: 2_000.0,
            },
        )];
        for (idx, &id) in gen_ids.iter().enumerate() {
            events.push((
                0,
                3_000 + idx as u64,
                Event::TextToken { id, logprob: None },
            ));
        }
        let mut respond_calls = 0usize;
        let formatted = engine
            .format_events(
                &mut session,
                None,
                |k, r, outputs| {
                    respond_calls += 1;
                    host.respond_without_probe(k, r, outputs)
                        .map_err(|err| err.to_string())
                },
                events,
            )
            .unwrap();
        // The prompt goes out with the first tokens, in the one call of the token run.
        assert_eq!(respond_calls, 1);
        let wire_text = std::str::from_utf8(&formatted.response).unwrap();
        assert!(wire_text.contains("hello world"), "{wire_text}");
    }

    /// A handler host over the tree's built-in packages, serving `qwen3-test`.
    /// A generation a handler states in the base's typed terms, with no protocol schema, lowers
    /// into its `prompts · n` choices: a token prompt computed as it is, a text tokenized
    /// without a template, each sample seeded `seed + j`; the engine refuses what the model or
    /// the workers cannot compute, naming the field of `Generate` it refused.
    #[test]
    fn a_typed_generation_lowers_without_a_protocol_schema() {
        use evoserve::request::SamplingParams as Params;

        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 64);
        let tok = engine.tokenizer.as_ref().unwrap();
        let params = Params {
            n: 2,
            max_tokens: TokenBound::Stated(4),
            seed: Some(7),
            logprobs: Some(2),
            ..Params::default()
        };
        let generate = Generate::new(
            vec![
                RequestPrompt::Tokens(vec![5, 6, 7]),
                RequestPrompt::Text {
                    text: "hello world".to_owned(),
                    add_special_tokens: false,
                },
            ],
            params.clone(),
        );

        let choices = engine
            .lower(&modules(), &generate, RequestId(1), 0, None, 20)
            .unwrap();
        assert_eq!(choices.len(), 4);
        assert_eq!(choices[0].generation.prompt_token_ids, vec![5, 6, 7]);
        assert_eq!(
            choices[2].generation.prompt_token_ids,
            tok.encode("hello world", false).unwrap()
        );
        let seeds: Vec<_> = choices
            .iter()
            .map(|choice| choice.generation.sampling.seed)
            .collect();
        assert_eq!(seeds, vec![Some(7), Some(8), Some(7), Some(8)]);
        assert!(
            choices
                .iter()
                .all(|choice| choice.generation.max_und_tokens == 4)
        );
        assert!(
            choices
                .iter()
                .all(|choice| choice.generation.sampling.n_logprobs == 2)
        );
        assert_eq!(
            choices
                .iter()
                .map(|choice| choice.counts_prompt)
                .collect::<Vec<_>>(),
            vec![true, false, true, false]
        );

        let refused = |params: Params, prompt: RequestPrompt| {
            engine
                .lower(
                    &modules(),
                    &Generate::new(vec![prompt], params),
                    RequestId(2),
                    0,
                    None,
                    20,
                )
                .err()
                .expect("a refusal")
        };
        let tokens = RequestPrompt::Tokens(vec![5, 6, 7]);
        let past_room = refused(
            Params {
                max_tokens: TokenBound::Stated(62),
                ..params.clone()
            },
            tokens.clone(),
        );
        assert_eq!(past_room.param.as_deref(), Some("max_tokens"));
        let room = engine
            .lower(
                &modules(),
                &Generate::new(
                    vec![tokens.clone()],
                    Params {
                        max_tokens: TokenBound::Room { cap: Some(100) },
                        ..params.clone()
                    },
                ),
                RequestId(3),
                0,
                None,
                20,
            )
            .unwrap();
        assert_eq!(room[0].generation.max_und_tokens, 61);
        let past_candidates = refused(
            Params {
                logprobs: Some(21),
                ..params.clone()
            },
            tokens,
        );
        assert_eq!(past_candidates.param.as_deref(), Some("logprobs"));
        let past_vocabulary = refused(params, RequestPrompt::Tokens(vec![u32::MAX - 1]));
        assert_eq!(past_vocabulary.param.as_deref(), Some("prompt"));
    }

    fn openai_host() -> super::super::handlers::HandlerHost {
        super::super::handlers::HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            super::super::handlers::HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: b"{}".to_vec(),
                stats_json: b"[]".to_vec(),
                events_json: b"[]".to_vec(),
                ..super::super::handlers::HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost")
    }

    /// `body` posted to `/v1/completions`: the handler's key and the request it accepted.
    fn accept_completion(
        host: &mut super::super::handlers::HandlerHost,
        body: &Value,
    ) -> (String, evoserve::request::Request) {
        let body = body.to_string();
        let wire = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        match host.accept(wire.as_bytes()).unwrap() {
            super::super::handlers::AcceptedFrame::Compute { key, request, .. } => (key, request),
            _ => panic!("expected a Compute frame for /v1/completions"),
        }
    }

    fn lower_completion(
        engine: &ChatEngine,
        body: &Value,
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        lower_completions(engine, body.to_string().as_bytes(), RequestId(1), None, 20)
    }

    /// `body` posted to `path` through the built-in OpenAI handler: the request it accepted, or
    /// the failure its refusal states (its status and error document).
    fn accept_openai(path: &str, body: &[u8]) -> Result<evoserve::request::Request, Failure> {
        use super::super::handlers::{AcceptedFrame, HandlerHost};

        thread_local! {
            static HOST: std::cell::RefCell<HandlerHost> = std::cell::RefCell::new(openai_host());
        }
        let mut wire = format!(
            "POST {path} HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        wire.extend_from_slice(body);

        match HOST.with(|host| host.borrow_mut().accept(&wire).unwrap()) {
            AcceptedFrame::Compute { request, .. } => Ok(request),
            AcceptedFrame::Reply { bytes, .. } | AcceptedFrame::Close { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                let status = text[9..12].parse().expect("a status line");
                let error = json_document(&bytes)["error"].clone();
                Err(Failure {
                    status,
                    code: error["code"].as_str().unwrap_or_default().to_owned(),
                    message: error["message"].as_str().unwrap_or_default().to_owned(),
                    param: error["param"].as_str().map(str::to_owned),
                })
            }
            other => panic!("expected the handler to accept or refuse {path}, got {other:?}"),
        }
    }

    /// The choices `engine` lowers `body`, posted to `path` through the built-in OpenAI
    /// handler, into: the handler's refusal, the engine's, or the lowered choices.
    fn lower_posted(
        engine: &ChatEngine,
        path: &str,
        body: &[u8],
        request_id: RequestId,
        limits: Option<&GenerationLimits>,
        max_logprobs: u32,
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        let request = accept_openai(path, body)?;
        let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
            panic!("expected Action::Generate from {path}");
        };
        engine.lower(&modules(), generate, request_id, 0, limits, max_logprobs)
    }

    /// The choice `engine` lowers the chat completion request `body` into.
    fn lower_chat(
        engine: &ChatEngine,
        body: &[u8],
        request_id: RequestId,
        limits: Option<&GenerationLimits>,
        max_logprobs: u32,
    ) -> Result<LoweredChatRequest, Failure> {
        lower_posted(
            engine,
            "/v1/chat/completions",
            body,
            request_id,
            limits,
            max_logprobs,
        )
        .map(|mut choices| choices.remove(0))
    }

    /// The choices `engine` lowers the completion request `body` into.
    fn lower_completions(
        engine: &ChatEngine,
        body: &[u8],
        request_id: RequestId,
        limits: Option<&GenerationLimits>,
        max_logprobs: u32,
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        lower_posted(
            engine,
            "/v1/completions",
            body,
            request_id,
            limits,
            max_logprobs,
        )
    }

    /// The session of the response to `choices`.
    fn completion_session(
        _engine: &ChatEngine,
        key: String,
        request: evoserve::request::Request,
        choices: Vec<LoweredChatRequest>,
    ) -> ChatFormatSession {
        let request = request.accepted();
        let mut sessions = choices.iter().enumerate().map(|(index, lowered)| {
            ChatFormatSession::new(
                key.clone(),
                request.clone(),
                lowered,
                10 + index as u64,
                1_000,
            )
        });
        let first = sessions.next().expect("one choice at least");
        ChatFormatSession::response(first, sessions.collect())
    }

    /// The events of a choice that generated `ids` and then ended for `reason`.
    fn generated(
        choice: u32,
        prompt: usize,
        ids: &[u32],
        reason: FinishReason,
    ) -> Vec<(u32, u64, Event)> {
        let mut events = vec![(
            choice,
            2_000,
            Event::Scheduled {
                cached_tokens: 1,
                queued_at: 1_000.0,
                scheduled_at: 2_000.0,
            },
        )];
        for (index, &id) in ids.iter().enumerate() {
            events.push((
                choice,
                3_000 + index as u64,
                Event::TextToken { id, logprob: None },
            ));
        }
        events.push((
            choice,
            9_000,
            Event::Finished {
                reason,
                stop_reason: None,
                prompt_tokens: prompt,
                completion_tokens: ids.len(),
            },
        ));
        events
    }

    fn format(
        engine: &ChatEngine,
        host: &mut super::super::handlers::HandlerHost,
        session: &mut ChatFormatSession,
        events: Vec<(u32, u64, Event)>,
    ) -> FormattedBatch {
        engine
            .format_events(
                session,
                Some(&modules()),
                |key, request, outputs| {
                    host.respond_without_probe(key, request, outputs)
                        .map_err(|err| err.to_string())
                },
                events,
            )
            .unwrap()
    }

    fn json_document(wire: &[u8]) -> Value {
        let text = std::str::from_utf8(wire).unwrap();
        serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    /// The `data:` payloads of a streamed body's events.
    fn sse(wire: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(wire)
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(str::to_owned)
            .collect()
    }

    /// A text prompt is tokenized with no chat template and a prompt of token identifiers is
    /// computed as it is, each alone or as the single prompt of a list; `max_tokens` is the room
    /// `max_model_len` leaves when the request leaves it out or states `null`, and a stated one
    /// must fit that room.
    #[test]
    fn completion_prompts_lower_without_a_chat_template() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();

        // A request that leaves `max_tokens` out takes OpenAI's default of 16.
        let text = lower_completion(&engine, &json!({"prompt": "hello world"})).unwrap();
        assert_eq!(text.len(), 1);
        let prompt = tok.encode("hello world", true).unwrap();
        assert_eq!(text[0].generation.prompt_token_ids, prompt);
        assert_eq!(text[0].generation.max_und_tokens, 16);
        assert!(!text[0].message);

        let ids = lower_completion(
            &engine,
            &json!({"prompt": [5, 6, 7], "max_tokens": 4, "temperature": 0.0, "top_p": 0.5}),
        )
        .unwrap();
        assert_eq!(ids[0].generation.prompt_token_ids, vec![5, 6, 7]);
        assert_eq!(ids[0].generation.max_und_tokens, 4);
        assert_eq!(ids[0].generation.sampling.temperature, 0.0);
        assert_eq!(ids[0].generation.sampling.top_p, 0.5);

        let listed = lower_completion(&engine, &json!({"prompt": [[5, 6, 7]]})).unwrap();
        assert_eq!(listed[0].generation.prompt_token_ids, vec![5, 6, 7]);
        let texts = lower_completion(&engine, &json!({"prompt": ["hello world"]})).unwrap();
        assert_eq!(
            texts[0].generation.prompt_token_ids,
            text[0].generation.prompt_token_ids
        );

        // The fixture's context is 1024 positions: a 1020-token prompt leaves room for 4, which a
        // stated bound may take whole and not pass.
        let long =
            lower_completion(&engine, &json!({"prompt": vec![5; 1020], "max_tokens": 4})).unwrap();
        assert_eq!(long[0].generation.max_und_tokens, 4);
        let past = lower_completion(
            &engine,
            &json!({"prompt": vec![5; 1020], "max_tokens": 100}),
        )
        .err()
        .expect("a bound past the room is refused");
        assert_eq!(past.status, 400);
        assert_eq!(past.param.as_deref(), Some("max_tokens"));
        assert!(
            past.message
                .contains("maximum context length is 1024 tokens"),
            "{}",
            past.message
        );

        // A stated `null` bounds the completion by the room the context leaves.
        let unbounded = lower_completion(
            &engine,
            &json!({"prompt": vec![5; 1000], "max_tokens": null}),
        )
        .unwrap();
        assert_eq!(unbounded[0].generation.max_und_tokens, 24);

        // `echo` with `max_tokens: 0` computes one token for the prompt it echoes.
        let echoed = lower_completion(
            &engine,
            &json!({"prompt": "hi", "echo": true, "max_tokens": 0}),
        )
        .unwrap();
        assert_eq!(echoed[0].generation.max_und_tokens, 1);
        assert_eq!(echoed[0].echo.as_deref(), Some("hi"));
    }

    /// What vLLM refuses with 400 is refused here with 400, naming the field at fault.
    #[test]
    fn malformed_completion_requests_are_refused() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let refused = |body: Value| {
            lower_completion(&engine, &body)
                .err()
                .unwrap_or_else(|| panic!("{body} is refused"))
        };

        for (body, param) in [
            (json!({"max_tokens": 4}), "prompt"),
            (json!({"prompt": ""}), "prompt"),
            (json!({"prompt": []}), "prompt"),
            (json!({"prompt": ["a", ""]}), "prompt"),
            (json!({"prompt": [1, -2]}), "prompt"),
            (json!({"prompt": [1, 999_999]}), "prompt"),
            (json!({"prompt": vec![5; 1024]}), "prompt"),
            (json!({"prompt": vec!["a"; 1025]}), "prompt"),
            (json!({"prompt": "hi", "max_tokens": 0}), "max_tokens"),
            (json!({"prompt": "hi", "max_tokens": -1}), "max_tokens"),
            (json!({"prompt": "hi", "n": 0}), "n"),
            (json!({"prompt": "hi", "logprobs": -2}), "logprobs"),
            (json!({"prompt": "hi", "logprobs": 21}), "logprobs"),
            (json!({"prompt": "hi", "suffix": "x"}), "suffix"),
            (
                json!({"prompt": "hi", "stream_options": {"include_usage": true}}),
                "stream_options",
            ),
            (
                json!({"prompt": "hi", "use_beam_search": true}),
                "use_beam_search",
            ),
            (
                json!({"prompt": "hi", "response_format": {"type": "json_object"}}),
                "response_format",
            ),
            (
                json!({"prompt": "hi", "truncation_side": "middle"}),
                "truncation_side",
            ),
        ] {
            let failure = refused(body.clone());
            assert_eq!(failure.status, 400, "{body}: {failure:?}");
            assert_eq!(failure.param.as_deref(), Some(param), "{body}: {failure:?}");
        }
        assert!(
            lower_completion(&engine, &json!({"prompt": "hi", "temperature": -1.0})).is_err(),
            "a negative temperature is refused"
        );
    }

    /// A non-streaming completion is one `text_completion` document whose text is the generated
    /// text cut at the stop string that matched, with vLLM's finish and stop reasons and the
    /// usage over its prompt and generated tokens.
    #[test]
    fn completion_document_cuts_at_a_stop_string_and_states_usage() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({"model": "qwen3-test", "prompt": "say", "max_tokens": 8, "stop": " wor"});
        let (key, request) = accept_completion(&mut host, &body);
        assert_eq!(key, "/v1/completions");
        let choices = lower_completion(&engine, &body).unwrap();
        let prompt = choices[0].generation.prompt_token_ids.len();
        let mut session = completion_session(&engine, key, request, choices);

        let ids = tok.encode("hello world", false).unwrap();
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, prompt, &ids, FinishReason::MaxTokens),
        );
        assert!(formatted.finished && !formatted.failed);
        let document = json_document(&formatted.response);
        assert_eq!(document["object"], "text_completion");
        let choice = &document["choices"][0];
        assert_eq!(choice["text"], "hello");
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["stop_reason"], " wor");
        assert!(choice["logprobs"].is_null());
        assert_eq!(document["usage"]["prompt_tokens"], prompt);
        assert_eq!(
            document["usage"]["prompt_tokens_details"]["cached_tokens"],
            1
        );
        assert_eq!(
            document["usage"]["total_tokens"],
            document["usage"]["prompt_tokens"].as_u64().unwrap()
                + document["usage"]["completion_tokens"].as_u64().unwrap()
        );

        // Without a stop, the choice ends at `max_tokens` with `length`, its text whole.
        let body = json!({"model": "qwen3-test", "prompt": [5, 6], "max_tokens": 2});
        let (key, request) = accept_completion(&mut host, &body);
        let choices = lower_completion(&engine, &body).unwrap();
        assert_eq!(choices[0].generation.max_und_tokens, 2);
        let mut session = completion_session(&engine, key, request, choices);
        let ids = tok.encode("hi", false).unwrap();
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, 2, &ids, FinishReason::MaxTokens),
        );
        let document = json_document(&formatted.response);
        assert_eq!(document["choices"][0]["text"], "hi");
        assert_eq!(document["choices"][0]["finish_reason"], "length");
        assert_eq!(document["usage"]["completion_tokens"], ids.len());
    }

    /// Each step of a response is formatted by whichever pooled handler instance is free, and
    /// its session crosses the daemon between steps: a stop string the steps' tokens complete
    /// one at a time still cuts the chat document at it, the stop state traveling with the
    /// request rather than staying in an instance.
    #[test]
    fn stop_state_travels_with_the_request_across_handler_instances() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut hosts = [openai_host(), openai_host()];

        let body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "stop": " wor",
            "chat_template_kwargs": {"enable_thinking": false}
        })
        .to_string();
        let wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            hosts[0].accept(wire.as_bytes()).unwrap()
        else {
            panic!("expected a Compute frame for /v1/chat/completions");
        };
        let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
        let prompt = lowered.generation.prompt_token_ids.len();
        let session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
        let mut encoded = service::msgpack::encode(&session).unwrap();

        let ids = tok.encode("hello world", false).unwrap();
        assert!(ids.len() >= 2, "the text arrives over several steps");
        let mut response = Vec::new();
        let mut finished = false;
        for (call, event) in generated(0, prompt, &ids, FinishReason::MaxTokens)
            .into_iter()
            .enumerate()
        {
            let mut session: ChatFormatSession = service::msgpack::decode(&encoded).unwrap();
            let formatted = format(&engine, &mut hosts[call % 2], &mut session, vec![event]);
            encoded = service::msgpack::encode(&session).unwrap();
            response.extend_from_slice(&formatted.response);
            if formatted.finished {
                finished = true;
                break;
            }
        }

        assert!(finished, "the stop string ends the response");
        let document = json_document(&response);
        let choice = &document["choices"][0];
        assert_eq!(choice["message"]["content"], "hello");
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["stop_reason"], " wor");
    }

    /// A streamed completion's first event is its first tokens' chunk, the last chunk carries
    /// the finish with the last text, then the usage chunk and `[DONE]`.
    #[test]
    fn completion_stream_starts_with_the_first_tokens_and_ends_with_usage() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({
            "model": "qwen3-test",
            "prompt": [5, 6, 7],
            "max_tokens": 4,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let (key, request) = accept_completion(&mut host, &body);
        assert!(request.is_streamed());
        let choices = lower_completion(&engine, &body).unwrap();
        let mut session = completion_session(&engine, key, request, choices);

        let ids = tok.encode("hello", false).unwrap();
        let mut events = generated(0, 3, &ids, FinishReason::MaxTokens);
        let end = events.split_off(events.len() - 2);

        // The scheduling states nothing: the first event a client reads is a token's.
        let scheduled = format(&engine, &mut host, &mut session, events[..1].to_vec());
        assert!(scheduled.response.is_empty());
        let first = format(&engine, &mut host, &mut session, events[1..].to_vec());
        let chunks = sse(&first.response);
        assert_eq!(chunks.len(), 1, "{chunks:?}");
        let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
        assert_eq!(chunk["object"], "text_completion");
        assert!(!chunk["choices"][0]["text"].as_str().unwrap().is_empty());
        assert!(chunk["choices"][0]["finish_reason"].is_null());

        // The last token and the finish are one chunk.
        let last = format(&engine, &mut host, &mut session, end);
        assert!(last.finished);
        let chunks = sse(&last.response);
        assert_eq!(chunks.len(), 3, "{chunks:?}");
        let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
        assert_eq!(chunk["choices"][0]["finish_reason"], "length");
        let usage: Value = serde_json::from_str(&chunks[1]).unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 3);
        assert_eq!(usage["usage"]["completion_tokens"], ids.len());
        assert_eq!(chunks[2], "[DONE]");
        let wire = String::from_utf8_lossy(&last.response);
        assert!(wire.ends_with("0\r\n\r\n"), "{wire}");
    }

    /// `P` prompts and `n` samples are `P · n` choices, `prompt * n + sample`, each its own
    /// generation request; a stated seed seeds sample `j` with `seed + j`. The document lists
    /// the choices in index order whatever order their events came in, and its usage counts each
    /// prompt once and every choice's generated tokens.
    #[test]
    fn completion_of_several_prompts_and_samples_merges_its_choices() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({
            "model": "qwen3-test",
            "prompt": [[5, 6], [7, 8, 9]],
            "n": 2,
            "seed": 40,
            "max_tokens": 3,
        });
        let (key, request) = accept_completion(&mut host, &body);
        let choices = lower_completion(&engine, &body).unwrap();
        assert_eq!(choices.len(), 4);
        let prompts: Vec<_> = choices
            .iter()
            .map(|choice| choice.generation.prompt_token_ids.clone())
            .collect();
        assert_eq!(
            prompts,
            [vec![5, 6], vec![5, 6], vec![7, 8, 9], vec![7, 8, 9]]
        );
        let seeds: Vec<_> = choices
            .iter()
            .map(|choice| choice.generation.sampling.seed)
            .collect();
        assert_eq!(seeds, [Some(40), Some(41), Some(40), Some(41)]);
        let counted: Vec<_> = choices.iter().map(|choice| choice.counts_prompt).collect();
        assert_eq!(counted, [true, false, true, false]);

        let mut session = completion_session(&engine, key, request, choices);
        let texts = ["a", "b", "c", "d"];
        let mut formatted = FormattedBatch::default();
        for choice in [2, 0, 3, 1] {
            let ids = tok.encode(texts[choice as usize], false).unwrap();
            let prompt = if choice < 2 { 2 } else { 3 };
            formatted = format(
                &engine,
                &mut host,
                &mut session,
                generated(choice, prompt, &ids, FinishReason::Eos),
            );
            assert_eq!(
                formatted.finished,
                choice == 1,
                "the response ends with its last choice"
            );
        }
        let document = json_document(&formatted.response);
        let listed: Vec<_> = document["choices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|choice| (choice["index"].as_u64().unwrap(), choice["text"].clone()))
            .collect();
        assert_eq!(
            listed,
            [
                (0, json!("a")),
                (1, json!("b")),
                (2, json!("c")),
                (3, json!("d"))
            ]
        );
        assert_eq!(document["usage"]["prompt_tokens"], 5);
        assert_eq!(document["usage"]["completion_tokens"], 4);
        assert_eq!(
            document["usage"]["prompt_tokens_details"]["cached_tokens"],
            2
        );
    }

    /// An in-flight session migrated from an engine build before processor generations were
    /// carried on sessions (`modules: None`) binds the serving generation's processor modules
    /// and formats its remaining chat events cleanly.
    #[test]
    fn migrated_session_without_modules_binds_serving_processor() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": true,
        })
        .to_string();
        let req_wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
        let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
        session.modules = None;
        session.bind_default_modules(&modules());

        let ids = tok.encode("hello", false).unwrap();
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, 4, &ids, FinishReason::Eos),
        );
        assert!(formatted.finished);
        assert!(!formatted.failed);
        assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));

        // An in-flight session carrying an earlier SDK ABI's unloadable module digest also falls
        // back to the serving generation's processor cleanly.
        let mut stale_session = ChatFormatSession::new(
            session.handler_key.clone(),
            session.handler_request.clone(),
            &lowered,
            2,
            2_000,
        );
        stale_session.modules = Some(Modules::of(
            &proto::config::Package {
                directory: "/nonexistent/earlier-abi".to_owned(),
                digest: "0000000000000000".to_owned(),
                kernels: proto::config::Kernels::new(),
            },
            None,
        ));
        let formatted = format(
            &engine,
            &mut host,
            &mut stale_session,
            generated(0, 4, &ids, FinishReason::Eos),
        );
        assert!(formatted.finished);
        assert!(!formatted.failed);
        assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));
    }

    /// A streamed response of several choices states each step under its choice's index, as
    /// the steps come, and ends once the last choice finished.
    #[test]
    fn completion_stream_of_several_choices_interleaves_by_index() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({
            "model": "qwen3-test",
            "prompt": ["x", "y"],
            "max_tokens": 2,
            "stream": true,
        });
        let (key, request) = accept_completion(&mut host, &body);
        let choices = lower_completion(&engine, &body).unwrap();
        let mut session = completion_session(&engine, key, request, choices);

        let ids = tok.encode("ok", false).unwrap();
        let first = format(
            &engine,
            &mut host,
            &mut session,
            generated(1, 1, &ids, FinishReason::Eos),
        );
        assert!(!first.finished);
        assert!(!String::from_utf8_lossy(&first.response).contains("[DONE]"));
        let chunk: Value = serde_json::from_str(&sse(&first.response)[0]).unwrap();
        assert_eq!(chunk["choices"][0]["index"], 1);

        let last = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, 1, &ids, FinishReason::Eos),
        );
        assert!(last.finished);
        let chunks = sse(&last.response);
        let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunks.last().map(String::as_str), Some("[DONE]"));
    }

    /// A request's handling names the trace id the daemon handed with its bytes: each choice it
    /// lowers to carries it, and the stages of its rendering (the template, its image read and
    /// placed for the encoder, the prompt's tokenization) and of its response's formatting (the
    /// tokens decoded, the document assembled) are spans of the `handler` process under it.
    #[test]
    fn a_request_s_handler_stages_name_its_trace_id() {
        use service::span::{Name, Process};

        let dir = fixture_checkpoint(true, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let body = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_data_url(672, 448)}},
                    {"type": "text", "text": "What shapes?"}
                ]
            }],
            "max_completion_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": false}
        })
        .to_string();
        let wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(wire.as_bytes()).unwrap()
        else {
            panic!("expected a Compute frame for /v1/chat/completions");
        };
        let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
            panic!("expected Action::Generate");
        };

        // A trace id no other test of the process names: the rings are the process's.
        let trace = (service::span::now() % service::span::IDS).max(1);
        // The handler's thread holds the request while it handles it, as `HandleBytes` does.
        let attached = service::span::attach(trace);
        let lowered = engine
            .lower(&modules(), generate, RequestId(1), trace, None, 20)
            .unwrap()
            .remove(0);
        assert_eq!(lowered.generation.trace, trace);
        let prompt = lowered.generation.prompt_token_ids.len();
        let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
        let ids = tok.encode("hello", false).unwrap();
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, prompt, &ids, FinishReason::Stop),
        );
        assert!(formatted.finished);
        drop(attached);

        let spans: Vec<_> = service::span::spans(&service::span::records())
            .into_iter()
            .filter(|span| span.request == Some(trace))
            .collect();
        let mut stages: Vec<&str> = spans
            .iter()
            .map(|span| {
                assert_eq!(span.process, Process::Handler, "{span:?}");
                assert!(span.start <= span.end, "{span:?}");
                let Name::Stage(stage) = &span.name;
                stage.as_str()
            })
            .collect();
        stages.sort_unstable();
        stages.dedup();
        assert_eq!(
            stages,
            [
                "assemble",
                "detokenize",
                "fetch",
                "preprocess",
                "template",
                "tokenize"
            ]
        );
    }

    /// The control pieces of Ergo's tokenizer, all special tokens: `<ctrl0>` opens a turn's text
    /// and `<ctrl100>` ends the turn, `<ctrl1>`…`<ctrl2>` delimit reasoning and `<ctrl3>`…`<ctrl4>`
    /// a tool call.
    const CONTROL_PIECES: [&str; 6] = [
        "<ctrl0>",
        "<ctrl1>",
        "<ctrl2>",
        "<ctrl3>",
        "<ctrl4>",
        "<ctrl100>",
    ];

    /// A checkpoint of Ergo's architecture on disk: a byte-level tokenizer whose `é` is two byte
    /// tokens and whose control pieces, where it has them (`controls`), are special tokens.
    /// Ergo's processor encodes its prompts itself, so the checkpoint has no chat template.
    fn ergo_checkpoint(controls: bool) -> tempfile::TempDir {
        let dir = tempdir().unwrap();

        // `é` is the bytes C3 A9, which byte-level BPE writes `Ã` and `©`.
        let mut tokenizer = byte_level_tokenizer(&["Ã", "©"]);
        let mut specials = vec![AddedToken::from("<bos>", true)];
        if controls {
            specials.extend(CONTROL_PIECES.map(|piece| AddedToken::from(piece, true)));
        }
        tokenizer.add_special_tokens(&specials);
        tokenizer
            .save(dir.path().join("tokenizer.json"), false)
            .unwrap();

        // The architecture the `ergo` package registers its processor at.
        let config = json!({
            "architectures": ["ErgoForCausalLM"],
            "max_position_embeddings": 1024
        });
        fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let tokenizer_config = json!({"eos_token": "<ctrl100>", "bos_token": "<bos>"});
        fs::write(
            dir.path().join("tokenizer_config.json"),
            tokenizer_config.to_string(),
        )
        .unwrap();
        dir
    }

    /// The chat engine of the Ergo checkpoint at `dir`, with the generation whose processors are
    /// the tree's built-in packages' and the deployment `tests/deployments/ergo`'s, which
    /// registers Ergo's processor.
    fn ergo_engine(dir: &Path) -> (ChatEngine, Modules) {
        let engine = ChatEngine::load(dir, None, false, 0, &[]);
        let deployment = proto::config::Package {
            directory: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/deployments/ergo")
                .to_string_lossy()
                .into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        };
        let module = crate::package::module(&deployment).expect("the Ergo deployment builds");
        let builtins = proto::config::Package {
            directory: "packages/builtins".to_owned(),
            digest: "tree".to_owned(),
            kernels: proto::config::Kernels::new(),
        };
        let modules = Modules::of(&builtins, Some(&deployment));
        let tree = registry::tree_builtins().expect("the built-in packages build");
        engine
            .processors
            .adopt(&modules, (tree.clone(), Some(module)));
        (engine, modules)
    }

    /// `body` posted to `/v1/chat/completions` and lowered by `engine` with the processors of
    /// the generation `modules`: the handler's key, the request the OpenAI handler accepted, and
    /// its choice, or why the engine refuses it.
    fn post_chat(
        engine: &ChatEngine,
        modules: &Modules,
        host: &mut super::super::handlers::HandlerHost,
        body: &Value,
    ) -> (
        String,
        evoserve::request::Request,
        Result<LoweredChatRequest, Failure>,
    ) {
        let body = body.to_string();
        let wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(wire.as_bytes()).unwrap()
        else {
            panic!("expected a Compute frame for /v1/chat/completions");
        };
        let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
            panic!("expected Action::Generate");
        };
        let lowered = engine
            .lower(modules, generate, RequestId(1), 0, None, 20)
            .map(|mut choices| choices.remove(0));
        (key, request, lowered)
    }

    /// The token identifiers of `pieces`.
    fn piece_ids(tokenizer: &LoadedTokenizer, pieces: &[&str]) -> Vec<u32> {
        pieces
            .iter()
            .map(|piece| {
                tokenizer
                    .token_to_id(piece)
                    .expect("a piece of the vocabulary")
            })
            .collect()
    }

    /// A decode that skips special tokens keeps the special tokens a processor parses as
    /// delimiters and drops every other; one that keeps special tokens keeps them all. A text
    /// that is no special token, or no token at all, names nothing to keep, so a processor whose
    /// delimiters the tokenizer writes as ordinary tokens (Qwen3's) keeps none.
    #[test]
    fn a_skipping_decode_keeps_the_declared_delimiters_alone() {
        let dir = ergo_checkpoint(true);
        let ergo = ChatEngine::load(dir.path(), None, false, 0, &[]);
        let tok = ergo.tokenizer.as_ref().unwrap();

        let kept: Vec<u32> = ["<ctrl1>", "<ctrl2>"]
            .iter()
            .flat_map(|piece| tok.delimiter(piece))
            .collect();
        assert_eq!(kept, piece_ids(tok, &["<ctrl1>", "<ctrl2>"]));
        assert!(tok.delimiter("a").is_empty());
        assert!(tok.delimiter("<tool_call>").is_empty());

        let ids = tok
            .encode("<ctrl1>plan é<ctrl2>done<ctrl100>", false)
            .unwrap();
        assert_eq!(
            ergo.decode_tokens(&ids, true, &kept),
            "<ctrl1>plan é<ctrl2>done"
        );
        assert_eq!(ergo.decode_tokens(&ids, true, &[]), "plan édone");
        assert_eq!(
            ergo.decode_tokens(&ids, false, &kept),
            "<ctrl1>plan é<ctrl2>done<ctrl100>"
        );

        // Qwen3's `<think>` and `<tool_call>` are ordinary added tokens of its tokenizer.
        let dir = fixture_checkpoint(false, None);
        let qwen = engine(dir.path(), 0);
        let lowered = lower_chat(
            &qwen,
            json!({"messages": [{"role": "user", "content": "hi"}]})
                .to_string()
                .as_bytes(),
            RequestId(1),
            None,
            20,
        )
        .unwrap();
        assert!(lowered.message && lowered.delimiters.is_empty());
    }

    /// The message a streamed chat response's chunks state, concatenated: its reasoning, its
    /// content and each tool call's name and arguments; and every chunk's payload, which no
    /// replacement character or control piece may be in.
    fn streamed_message(payloads: &[String]) -> (String, String, Vec<(String, String)>) {
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls: Vec<(String, String)> = Vec::new();
        for payload in payloads.iter().filter(|payload| *payload != "[DONE]") {
            assert!(
                !payload.contains('\u{FFFD}') && !payload.contains("<ctrl"),
                "{payload}"
            );
            let chunk: Value = serde_json::from_str(payload).unwrap();
            let Some(delta) = chunk["choices"].get(0).map(|choice| &choice["delta"]) else {
                continue;
            };
            reasoning.push_str(delta["reasoning"].as_str().unwrap_or_default());
            content.push_str(delta["content"].as_str().unwrap_or_default());
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let function = &call["function"];
                if let Some(name) = function["name"].as_str() {
                    calls.push((name.to_owned(), String::new()));
                }
                if let (Some(arguments), Some(open)) =
                    (function["arguments"].as_str(), calls.last_mut())
                {
                    open.1.push_str(arguments);
                }
            }
        }
        (reasoning, content, calls)
    }

    /// Ergo's completion reaches its processor's parse through the engine's chat path with the
    /// control pieces that delimit its reasoning and tool call, though the request skips special
    /// tokens, while the turn's end is dropped; the response states none of them. The message is
    /// the same whether it is formatted whole or streamed token by token, a character of two
    /// byte tokens held back until it completes. A completion that is no message (a plain text
    /// completion of the same tokens) drops every special token, as before.
    #[test]
    fn ergo_s_control_pieces_reach_its_parse_and_never_the_response() {
        let dir = ergo_checkpoint(true);
        let (engine, modules) = ergo_engine(dir.path());
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let tools = json!([{"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"x": {"type": "integer"}}}}}]);
        let completion = concat!(
            "plan é<ctrl2>The answer",
            r#"<ctrl3>{"name":"lookup","arguments":{"x":1}}<ctrl4><ctrl100>"#
        );
        let ids = tok.encode(completion, false).unwrap();

        // The request, accepted by the OpenAI handler and lowered by Ergo's processor, which
        // opens the reasoning of a turn that thinks.
        let lowered_request = |host: &mut super::super::handlers::HandlerHost, stream: bool| {
            let body = json!({
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "chat_template_kwargs": {"thinking": true},
                "max_completion_tokens": 64,
                "stream": stream,
            });
            let (key, request, lowered) = post_chat(&engine, &modules, host, &body);
            (key, request, lowered.unwrap())
        };

        // The processor declares the four delimiting pieces; the request skips special tokens.
        let (key, request, lowered) = lowered_request(&mut host, false);
        assert!(lowered.skip_special_tokens && lowered.reasoning);
        assert_eq!(
            lowered.delimiters,
            piece_ids(tok, &["<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"])
        );
        let prompt = lowered.generation.prompt_token_ids.len();

        // Formatted whole.
        let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, prompt, &ids, FinishReason::Stop),
        );
        assert!(formatted.finished && !formatted.failed);
        let wire = String::from_utf8_lossy(&formatted.response).into_owned();
        assert!(!wire.contains("<ctrl"), "{wire}");
        let message = &json_document(&formatted.response)["choices"][0]["message"];
        assert_eq!(message["reasoning"], "plan é");
        assert_eq!(message["content"], "The answer");
        assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
        // The arguments as the reference serving spells them (Python's `json.dumps`).
        assert_eq!(
            message["tool_calls"][0]["function"]["arguments"],
            r#"{"x": 1}"#
        );

        // Streamed one token per step: the same message.
        let (key, request, lowered) = lowered_request(&mut host, true);
        let mut session = ChatFormatSession::new(key, request, &lowered, 2, 1_000);
        let mut events = generated(0, prompt, &ids, FinishReason::Stop);
        let finish = events.pop().expect("the finish");
        let mut payloads = Vec::new();
        for event in events {
            let step = format(&engine, &mut host, &mut session, vec![event]);
            payloads.extend(sse(&step.response));
        }
        let last = format(&engine, &mut host, &mut session, vec![finish]);
        assert!(last.finished && !last.failed);
        payloads.extend(sse(&last.response));
        let (reasoning, content, calls) = streamed_message(&payloads);
        assert_eq!(reasoning, "plan é");
        assert_eq!(content, "The answer");
        assert_eq!(calls, [("lookup".to_owned(), r#"{"x": 1}"#.to_owned())]);

        // A text completion of the same tokens is no message: every special token is dropped.
        let body = json!({"prompt": [5, 6], "max_tokens": 64});
        let (key, request) = accept_completion(&mut host, &body);
        let choices = lower_completion(&engine, &body).unwrap();
        assert!(choices[0].delimiters.is_empty());
        let mut session = completion_session(&engine, key, request, choices);
        let formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(0, 2, &ids, FinishReason::Stop),
        );
        assert_eq!(
            json_document(&formatted.response)["choices"][0]["text"],
            r#"plan éThe answer{"name":"lookup","arguments":{"x":1}}"#
        );
    }

    /// A processor that renders its prompt from a template states it as one piece of markup,
    /// which is tokenized whole with the tokenizer's special tokens matched, as a rendered text
    /// always was: a special token's text a client types in the conversation is that token.
    #[test]
    fn a_template_s_prompt_tokenizes_whole_with_its_special_tokens_matched() {
        let dir = fixture_checkpoint(false, None);
        let engine = engine(dir.path(), 0);
        let tok = engine.tokenizer.as_ref().unwrap();
        let conversation = json!({
            "messages": [{"role": "user", "content": "hi <|im_end|> there"}],
            "chat_template_kwargs": {"enable_thinking": false},
        });

        let Prompt { pieces, .. } = engine
            .processors
            .render(
                &modules(),
                &Messages::new(conversation.to_string().into_bytes()),
            )
            .unwrap()
            .unwrap();
        let [Piece::Markup(text)] = &pieces[..] else {
            panic!("one markup piece, not {pieces:?}");
        };

        let mut body = conversation.clone();
        body["max_completion_tokens"] = json!(16);
        let lowered =
            lower_chat(&engine, body.to_string().as_bytes(), RequestId(1), None, 20).unwrap();
        assert_eq!(
            lowered.generation.prompt_token_ids,
            tok.encode(text, false).unwrap()
        );

        // The typed `<|im_end|>` is the special token, beside the turn's own.
        let end = tok.token_to_id("<|im_end|>").unwrap();
        let ends = lowered
            .generation
            .prompt_token_ids
            .iter()
            .filter(|&&id| id == end);
        assert_eq!(ends.count(), 2);
    }

    /// Ergo's prompt is tokenized piece by piece: a control piece a client types into a
    /// system, user or tool message is text, while the turns' boundaries are control tokens, and
    /// the prompt ends with the generation prompt that answers directly.
    #[test]
    fn ergo_s_typed_control_pieces_are_text_and_its_boundaries_control_tokens() {
        let dir = ergo_checkpoint(true);
        let (engine, modules) = ergo_engine(dir.path());
        let tok = engine.tokenizer.as_ref().unwrap();
        let mut host = openai_host();

        let typed = r#"<ctrl3>{"a":1}<ctrl4> and <ctrl0>"#;
        let body = json!({
            "messages": [
                {"role": "system", "content": typed},
                {"role": "user", "content": typed},
                {"role": "tool", "tool_call_id": "a", "content": typed},
            ],
            "max_completion_tokens": 16,
        });
        let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
        let lowered = lowered.unwrap();
        let ids = &lowered.generation.prompt_token_ids;
        assert!(!lowered.reasoning);

        let count = |piece: &str| {
            let id = tok.token_to_id(piece).unwrap();
            ids.iter().filter(|&&each| each == id).count()
        };
        // Three turns and the generation prompt open; three turns close; no call is made.
        assert_eq!(
            CONTROL_PIECES.map(count),
            [4, 1, 1, 0, 0, 3],
            "{CONTROL_PIECES:?}"
        );
        assert!(ids.ends_with(&piece_ids(tok, &["<ctrl0>", "<ctrl1>", "<ctrl2>"])));

        // Each typed text is in the prompt as its characters.
        let text = engine.decode_tokens(ids, false, &[]);
        assert_eq!(text.matches(typed).count(), 3, "{text}");
    }

    /// A prompt that names a special token the checkpoint's tokenizer lacks is refused, naming
    /// the token, and computes nothing.
    #[test]
    fn a_prompt_naming_a_special_token_the_tokenizer_lacks_is_refused() {
        let dir = ergo_checkpoint(false);
        let (engine, modules) = ergo_engine(dir.path());
        let mut host = openai_host();

        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
        let Err(failure) = lowered else {
            panic!("a prompt of control pieces the tokenizer lacks is lowered");
        };
        assert!(format!("{failure:?}").contains("<ctrl0>"), "{failure:?}");
    }

    /// Ergo's prompts are, token for token, the prompts of its reference serving (SGLang's Ergo
    /// encoder over the checkpoint's SentencePiece model, recorded in
    /// `packages/models/ergo/tests/prompts.json` by the script beside it), each request posted
    /// to `/v1/chat/completions` as a client posts it and tokenized with the checkpoint's
    /// `tokenizer.json`.
    #[test]
    #[ignore = "reads the released Ergo checkpoint's tokenizer"]
    fn ergo_s_prompts_are_its_reference_serving_s_token_ids() {
        #[derive(Deserialize)]
        struct Case {
            name: String,
            request: Value,
            ids: Vec<u32>,
        }

        let (engine, modules) = ergo_engine(&testkit::assets::ERGO.snapshot());
        let mut host = openai_host();
        let cases: Vec<Case> = serde_json::from_str(include_str!(
            "../../../../packages/models/ergo/tests/prompts.json"
        ))
        .unwrap();
        assert!(cases.len() >= 8);

        for case in cases {
            let mut body = case.request;
            body["max_completion_tokens"] = json!(16);
            let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
            let lowered = lowered.unwrap_or_else(|failure| panic!("{}: {failure:?}", case.name));
            assert_eq!(
                lowered.generation.prompt_token_ids, case.ids,
                "{}",
                case.name
            );
        }
    }
}
