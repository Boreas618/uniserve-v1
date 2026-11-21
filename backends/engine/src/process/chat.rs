//! Chat request preprocessing and response postprocessing for engine-hosted HTTP `Handler`s.
//!
//! [`ChatEngine`] lazily loads a checkpoint's Hugging Face tokenizer (`tokenizer.json` plus any
//! declared tokens in `tokenizer_config.json`), Jinja chat template (`chat_template.jinja` or
//! `tokenizer_config.json`), sampling defaults (`generation_config.json`), reasoning/tool-call
//! profile (`processing::Registry`), and multimodal image processor (`processing::ImageProcessor`).
//!
//! Checkpoints without a `tokenizer.json` (such as synthetic unit-test fixtures) still construct a
//! [`ChatEngine`]: direct `prompt_token_ids` requests succeed, while requests that require
//! tokenization or chat template rendering return a 400 [`Failure`].

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use indexmap::IndexMap;
use processing::chat::metadata::{self, GenerationConfig, TokenizerConfig};
use processing::chat::{GenerationPromptMode, HfChatRenderer, MultimodalRenderInfo};
use processing::output::{Delimiters, Options as ParserOptions, Parser};
use processing::protocol::{
    Content, ContentPart, Event as ParsedEvent, Function, FunctionCall, ImageSize, Message, Render,
    SamplingDefaults, Tool, ToolCall,
};
use processing::{
    ChatProfile, ChatTemplate, ImageProcessor, Registry as FamilyRegistry, RootFile, ToolCallFormat,
};
use proto::request::{
    CachePolicy, Event, FinishReason, GenerationLimits, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, MultimodalInputs, PositionLogprobs, RejectionKind, RequestId,
    SamplingParams, StopReason, TokenLogprob, wire,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokenizers::{AddedToken, Tokenizer};
use uniserve::handler::{Echo, Failure, Logprob, Output, Stop, Usage};

/// Fallback context length used only when neither `EngineConfig::model.max_model_len` nor
/// `config.json` specifies one (e.g. synthetic test checkpoints).
const FALLBACK_MAX_MODEL_LEN: u32 = 4096;

/// Default maximum size (20 MB, matching OpenAI's image input limit) for decoded `data:` images.
const MAX_INLINE_IMAGE_BYTES: usize = 20_000_000;

/// Monotonic counter used for request seeds and OpenAI tool-call identifiers (`call_...`).
static COUNTER: AtomicU64 = AtomicU64::new(1);

/// Loaded Hugging Face tokenizer paired with its set of special-token IDs.
struct LoadedTokenizer {
    inner: Tokenizer,
    special_ids: HashSet<u32>,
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

        let special_ids = inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect();

        Ok(Self { inner, special_ids })
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        self.inner
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| format!("tokenizer encoding failed: {err}"))
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|err| format!("tokenizer decoding failed: {err}"))
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The largest identifier the vocabulary, added tokens included, names a token by.
    fn max_token_id(&self) -> Option<u32> {
        self.inner.get_vocab(true).into_values().max()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.special_ids.contains(&token_id)
    }

    /// Returns the suffix of `prompt` starting at its last special token (or the whole prompt if
    /// it contains no special token). This decides whether generation begins inside reasoning.
    fn prompt_tail<'p>(&self, prompt: &'p [u32]) -> &'p [u32] {
        let start = prompt
            .iter()
            .rposition(|id| self.is_special_id(*id))
            .unwrap_or(0);
        &prompt[start..]
    }
}

/// Checkpoint-bound chat preprocessor and output decoder cached on `MainProcess`.
pub(super) struct ChatEngine {
    tokenizer: Option<LoadedTokenizer>,
    tokenizer_error: Option<String>,
    renderer: Option<HfChatRenderer>,
    renderer_error: Option<String>,
    images: Option<Box<dyn ImageProcessor>>,
    profile: Option<ChatProfile>,
    delimiters: Option<Delimiters>,
    sampling_defaults: SamplingDefaults,
    max_model_len: u32,
    primary_eos: Option<u32>,
    eos_token_ids: Vec<u32>,
    /// The largest token identifier a prompt may state: the larger of the tokenizer's largest
    /// and the model's last embedding row (`vocab_size - 1`); `None` when the checkpoint states
    /// neither.
    max_token_id: Option<u32>,
    /// The side the tokenizer truncates a prompt from (`tokenizer_config.json`).
    truncation_side: Option<TruncationSide>,
}

/// Lowered chat or completion request ready for scheduler admission, plus the metadata needed to
/// decode its emitted tokens, logprobs, stop strings, and structured reasoning/tool calls.
pub(super) struct LoweredChatRequest {
    pub(super) generation: GenerationRequest,
    pub(super) skip_special_tokens: bool,
    pub(super) include_stop_str_in_output: bool,
    pub(super) stop_strings: Vec<String>,
    pub(super) min_tokens: usize,
    pub(super) return_logprobs: bool,
    pub(super) return_prompt_logprobs: bool,
    pub(super) return_token_ids: bool,
    pub(super) callable_tools: Option<Vec<Tool>>,
    /// Whether the generated text is parsed into a chat message (reasoning, content and tool
    /// calls); a completion's text is responded as it was generated.
    pub(super) message: bool,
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
    /// Minimal prompt suffix needed to initialize the reasoning parser (`None` falls back to
    /// `prompt_ids`). Keeping this separate lets `ChatFormatSession` omit 128K `prompt_ids`
    /// when the caller did not request `return_token_ids`.
    pub(super) prompt_tail: Option<&'a [u32]>,
    pub(super) tokens: &'a [u32],
    pub(super) token_logprobs: &'a [Vec<TokenLogprob>],
    pub(super) prompt_logprobs: &'a [PositionLogprobs],
    pub(super) return_logprobs: bool,
    pub(super) return_prompt_logprobs: bool,
    pub(super) skip_special_tokens: bool,
    pub(super) include_stop_str_in_output: bool,
    pub(super) matched_stop: Option<&'a (String, usize)>,
    pub(super) callable_tools: Option<&'a [Tool]>,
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
/// its raw HTTP body via `Request::accepted()`, `prompt_tail` stores only the 0–1 delimiter token
/// needed to initialize the reasoning parser, and `prompt_ids` is populated only when the caller
/// requested `return_token_ids` (and cleared once streamed `Output::Prompt` has been emitted).
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct ChatFormatSession {
    pub(super) handler_key: String,
    pub(super) handler_request: uniserve::request::Request,
    pub(super) prompt_len: u32,
    pub(super) prompt_tail: Vec<u32>,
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
    include_stop_str_in_output: bool,
    stop_strings: Vec<String>,
    min_tokens: usize,
    matched_stop: Option<(String, usize)>,
    callable_tools: Option<Vec<Tool>>,
    streamed: bool,
    priority: i32,
    probe_request_id: u64,
    arrived_at: u64,
    admitted_at: Option<u64>,
    emitted_at: u64,
    emitted_reasoning_len: usize,
    emitted_content_len: usize,
    emitted_tools: Vec<(String, usize)>,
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
        handler_request: uniserve::request::Request,
        lowered: &LoweredChatRequest,
        prompt_tail: Vec<u32>,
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
            prompt_tail,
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
            include_stop_str_in_output: lowered.include_stop_str_in_output,
            stop_strings: lowered.stop_strings.clone(),
            min_tokens: lowered.min_tokens,
            matched_stop: None,
            callable_tools: lowered.callable_tools.clone(),
            priority: lowered.generation.priority,
            probe_request_id,
            arrived_at,
            admitted_at: None,
            emitted_at: arrived_at,
            emitted_reasoning_len: 0,
            emitted_content_len: 0,
            emitted_tools: Vec::new(),
            message: lowered.message,
            echo: lowered.echo.clone(),
            tokens_by_id: lowered.tokens_by_id,
            listed_chars: 0,
            choice: 0,
            counts_prompt: lowered.counts_prompt,
            ended: None,
            others: Vec::new(),
        }
    }
}

/// Result of applying a batch of timestamped scheduler events to a [`ChatFormatSession`]:
/// the wire bytes, the stop and acknowledgement of the batch's choice, and whether the response
/// ended (every choice finished, or the request failed).
#[derive(Default)]
pub(super) struct FormattedBatch {
    pub(super) response: Vec<u8>,
    pub(super) stop_matched: bool,
    pub(super) ack_tokens: Option<u32>,
    pub(super) finished: bool,
    pub(super) failed: bool,
    pub(super) samples: Vec<wire::ProbeSample>,
}

impl ChatEngine {
    /// Loads tokenizer, chat template, reasoning/tool profile, and multimodal image processor
    /// assets from `checkpoint_dir`.
    ///
    /// Missing files degrade gracefully so synthetic/dummy checkpoints without `tokenizer.json`
    /// can still serve direct `prompt_token_ids` requests without failing startup.
    pub(super) fn load(
        checkpoint_dir: &Path,
        configured_max_model_len: u32,
        configured_eos: &[u32],
    ) -> Self {
        let config_text = read_optional(checkpoint_dir, RootFile::Config.name());
        let tokenizer_config_text = read_optional(checkpoint_dir, metadata::TOKENIZER_CONFIG);
        let generation_config_text = read_optional(checkpoint_dir, metadata::GENERATION_CONFIG);
        let template_file_text = read_optional(checkpoint_dir, "chat_template.jinja");

        let profile = config_text.as_deref().and_then(resolve_chat_profile);

        // Load tokenizer if `tokenizer.json` is present.
        let (tokenizer, tokenizer_error) = if checkpoint_dir.join("tokenizer.json").exists() {
            match LoadedTokenizer::load(checkpoint_dir, tokenizer_config_text.as_deref()) {
                Ok(tok) => (Some(tok), None),
                Err(err) => {
                    tracing::warn!(error = %err, "failed to load checkpoint tokenizer");
                    (None, Some(err))
                }
            }
        } else {
            (None, None)
        };

        let tokenizer_config: TokenizerConfig = tokenizer_config_text
            .as_deref()
            .and_then(|text| metadata::parse(metadata::TOKENIZER_CONFIG, text).ok())
            .unwrap_or_default();

        let generation_config: Option<GenerationConfig> = generation_config_text
            .as_deref()
            .and_then(|text| metadata::parse(metadata::GENERATION_CONFIG, text).ok());

        let sampling_defaults = generation_config
            .as_ref()
            .map(sampling_defaults_of)
            .unwrap_or_default();

        // Bind the checkpoint's multimodal image processor when declared or present on disk.
        let images = load_image_processor(checkpoint_dir, profile);

        // Resolve chat template source following `transformers` precedence: standalone file first,
        // then `tokenizer_config.json`'s `chat_template` field.
        let template_source = match profile.map(|p| p.checkpoint.chat_template) {
            Some(ChatTemplate::File(name)) => read_optional(checkpoint_dir, name)
                .or(template_file_text)
                .or_else(|| tokenizer_config.chat_template.clone()),
            Some(ChatTemplate::FileOrTokenizerConfig(name)) => read_optional(checkpoint_dir, name)
                .or(template_file_text)
                .or_else(|| tokenizer_config.chat_template.clone()),
            None => template_file_text.or_else(|| tokenizer_config.chat_template.clone()),
        };

        let special_tokens =
            Some(tokenizer_config.special_tokens.clone()).filter(|tokens| !tokens.is_empty());
        let multimodal = images.as_ref().map(|proc| MultimodalRenderInfo {
            placeholder_token: proc.markup().to_owned(),
        });

        let (renderer, renderer_error) = match template_source {
            Some(source) => match HfChatRenderer::new(Some(source), Map::new(), None) {
                Ok(renderer) => (
                    Some(
                        renderer
                            .with_special_tokens(special_tokens)
                            .with_multimodal(multimodal),
                    ),
                    None,
                ),
                Err(err) => {
                    let message = format!("invalid checkpoint chat template: {err}");
                    tracing::warn!(error = %message, "failed to compile checkpoint chat template");
                    (None, Some(message))
                }
            },
            None => (None, None),
        };

        let delimiters = resolve_delimiters(profile, tokenizer.as_ref());

        // Resolve primary and full EOS token sets.
        let primary_eos = tokenizer
            .as_ref()
            .and_then(|tok| {
                tokenizer_config
                    .special_tokens
                    .resolve_eos(|name| tok.token_to_id(name))
            })
            .or_else(|| configured_eos.first().copied());
        let mut eos_set: BTreeSet<u32> = configured_eos.iter().copied().collect();
        if let Some(config_eos) = generation_config
            .as_ref()
            .and_then(|cfg| cfg.eos_token_id.clone())
        {
            eos_set.extend(config_eos.into_set());
        }
        if let Some(primary) = primary_eos {
            eos_set.insert(primary);
        }

        let max_model_len = if configured_max_model_len > 0 {
            configured_max_model_len
        } else {
            config_text
                .as_deref()
                .and_then(|text| read_context_length(text, profile))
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
            renderer,
            renderer_error,
            images,
            profile,
            delimiters,
            sampling_defaults,
            max_model_len,
            primary_eos,
            eos_token_ids: eos_set.into_iter().collect(),
            max_token_id,
            truncation_side,
        }
    }

    /// Parses an OpenAI `/v1/chat/completions` JSON payload into a validated
    /// [`LoweredChatRequest`].
    pub(super) fn lower_request(
        &self,
        body: &[u8],
        request_id: RequestId,
        streamed: bool,
        limits: Option<&GenerationLimits>,
        fallback_max_logprobs: u32,
    ) -> Result<LoweredChatRequest, Failure> {
        let parsed: ChatBody = serde_json::from_slice(body).map_err(|err| {
            invalid_request(None, format!("invalid chat completion request JSON: {err}"))
        })?;

        let stream = streamed || parsed.fields.stream.unwrap_or(false);
        let max_logprobs = limits.map_or(fallback_max_logprobs, |l| l.max_logprobs);

        // Validate `tool_choice` and compute callable tools.
        let callable_tools = resolve_callable_tools(&parsed)?;

        // Validate `max_tokens` / `max_completion_tokens`.
        if parsed.max_tokens.is_some() && parsed.max_completion_tokens.is_some() {
            return Err(invalid_request(
                Some("max_completion_tokens"),
                "cannot specify both `max_tokens` and `max_completion_tokens`",
            ));
        }
        let user_max_tokens = parsed.max_completion_tokens.or(parsed.max_tokens);
        if user_max_tokens == Some(0) {
            return Err(invalid_request(
                Some(if parsed.max_completion_tokens.is_some() {
                    "max_completion_tokens"
                } else {
                    "max_tokens"
                }),
                "max_tokens must be at least 1",
            ));
        }

        // Generated logprobs: `top_logprobs` names the candidate count, and `logprobs` alone
        // lists the sampled token.
        let generated = match (parsed.logprobs, parsed.top_logprobs) {
            (_, Some(count)) => Some((count, "top_logprobs")),
            (true, None) => Some((0, "top_logprobs")),
            (false, None) => None,
        };
        let sampling = self.lower_sampling(
            &parsed.fields,
            generated,
            parsed.prompt_logprobs,
            None,
            stream,
            max_logprobs,
        )?;
        let cache = cache_policy(&parsed.fields, &sampling);

        // Render the conversation and tokenize it.
        let (prompt_token_ids, multimodal_inputs) =
            self.build_prompt(&parsed, callable_tools.clone(), cache.isolation_key)?;

        let image_tokens: u32 = multimodal_inputs
            .images
            .iter()
            .flat_map(|img| &img.encoders)
            .filter_map(|enc| enc.num_cache_tokens)
            .sum();
        let prompt_len = u32::try_from(prompt_token_ids.len())
            .unwrap_or(u32::MAX)
            .saturating_add(image_tokens);
        let max_und_tokens = resolve_max_tokens(
            user_max_tokens,
            self.sampling_defaults.max_output_tokens,
            self.max_model_len,
            prompt_len,
            "messages",
        )? as usize;

        let lowered = self.lower(
            Lowering {
                request_id,
                prompt_token_ids,
                multimodal_inputs,
                sampling,
                max_und_tokens,
                cache,
                callable_tools,
                message: true,
                echo: None,
            },
            &parsed.fields,
            limits,
        )?;

        // Verify that tool schemas compile up front if tool calling is enabled.
        if let (Some(format), Some(tools)) =
            (self.tool_call_format(), lowered.callable_tools.as_deref())
        {
            processing::output::tools::parser(format, tools)
                .map_err(|err| invalid_request(Some("tools"), err.report()))?;
        }
        Ok(lowered)
    }

    /// Parses an OpenAI `/v1/completions` JSON payload into a validated [`LoweredChatRequest`],
    /// as vLLM's completion endpoint reads it: a prompt of text, which the checkpoint's tokenizer
    /// encodes without a chat template, or of token identifiers, which the request computes as
    /// they are; the sampling fields a chat request takes; `max_tokens` (16 when the request
    /// leaves it out, the room the context leaves when it states `null`); `logprobs` as the count of candidates listed beside each sampled token; and
    /// `echo`, which prepends the prompt to the response.
    ///
    /// A request of `P` prompts (a list of texts or of token lists) and `n` samples lowers into
    /// its `P · n` choices, in index order, `prompt * n + sample`.
    pub(super) fn lower_completion(
        &self,
        body: &[u8],
        request_id: RequestId,
        streamed: bool,
        limits: Option<&GenerationLimits>,
        fallback_max_logprobs: u32,
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        let parsed: CompletionBody = serde_json::from_slice(body).map_err(|err| {
            invalid_request(None, format!("invalid completion request JSON: {err}"))
        })?;

        let stream = streamed || parsed.fields.stream.unwrap_or(false);
        let max_logprobs = limits.map_or(fallback_max_logprobs, |l| l.max_logprobs);
        let echo = parsed.echo.unwrap_or(false);
        parsed.refuse_unserved(stream)?;

        // `max_tokens` is 16 when the request leaves it out and unbounded (the room the
        // context leaves) when it states `null`, as vLLM's `CompletionRequest` reads it; 0 only
        // for an echo of the prompt alone, which computes one token and responds with none of it.
        let max_tokens = match parsed.max_tokens {
            None => None,
            Some(count) if count < 0 => {
                return Err(invalid_request(
                    Some("max_tokens"),
                    format!("max_tokens must be at least 1, got {count}."),
                ));
            }
            Some(count) => Some(u32::try_from(count).unwrap_or(u32::MAX)),
        };
        if max_tokens == Some(0) && !echo {
            return Err(invalid_request(
                Some("max_tokens"),
                "max_tokens must be at least 1, got 0.",
            ));
        }

        // `logprobs` lists that many candidates beside each sampled token; an echo scores the
        // prompt's positions with as many, unless `prompt_logprobs` names its own count.
        if let Some(count) = parsed.logprobs
            && count < -1
        {
            return Err(invalid_request(
                Some("logprobs"),
                "`logprobs` must be a positive value or -1.",
            ));
        }
        let generated = parsed.logprobs.map(|count| (count, "logprobs"));
        let echoed_scores = parsed
            .logprobs
            .filter(|_| echo && parsed.prompt_logprobs.is_none())
            .map(|count| parse_logprob_count(count, "logprobs", max_logprobs))
            .transpose()?;
        let sampling = self.lower_sampling(
            &parsed.fields,
            generated,
            parsed.prompt_logprobs.map(BoolOrInt::Int),
            echoed_scores,
            stream,
            max_logprobs,
        )?;
        let cache = cache_policy(&parsed.fields, &sampling);

        // Each prompt is computed `n` times, choice `prompt * n + sample`, every sample of a
        // prompt its own request of the same prompt tokens and cache policy, so the samples
        // after the first find the prompt in the prefix cache as any request of its prefix does.
        let samples = parsed.samples()?;
        let prompts = parsed.prompts()?;
        let mut choices = Vec::with_capacity(prompts.len().saturating_mul(samples as usize));
        for prompt in prompts {
            let (prompt_token_ids, echo) = self.completion_prompt(prompt, &parsed, echo)?;
            let prompt_len = u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX);
            let max_und_tokens = resolve_max_tokens(
                max_tokens.map(|count| count.max(1)),
                None,
                self.max_model_len,
                prompt_len,
                "prompt",
            )? as usize;

            for sample in 0..samples {
                // A stated seed seeds sample `j` with `seed + j`, as vLLM seeds the samples of
                // one prompt; each sample of a request that states none draws its own.
                let mut sampling = sampling.clone();
                if sample > 0 {
                    sampling.seed =
                        Some(parsed.fields.seed.map_or_else(next_random_seed, |seed| {
                            (seed as u64).wrapping_add(u64::from(sample))
                        }));
                }
                let mut lowered = self.lower(
                    Lowering {
                        request_id,
                        prompt_token_ids: prompt_token_ids.clone(),
                        multimodal_inputs: MultimodalInputs::default(),
                        sampling,
                        max_und_tokens,
                        cache: cache.clone(),
                        callable_tools: None,
                        message: false,
                        echo: echo.clone(),
                    },
                    &parsed.fields,
                    limits,
                )?;
                lowered.counts_prompt = sample == 0;
                choices.push(lowered);
            }
        }
        Ok(choices)
    }

    /// The prompt tokens of one prompt of a completion `parsed`: a text tokenized (with the
    /// tokenizer's special tokens unless `add_special_tokens` is false) or token identifiers
    /// within the vocabulary, truncated to `truncate_prompt_tokens`; and, when the request
    /// echoes its prompt, the text its response prepends.
    fn completion_prompt(
        &self,
        prompt: PromptInput<'_>,
        parsed: &CompletionBody,
        echo: bool,
    ) -> Result<(Vec<u32>, Option<String>), Failure> {
        let (prompt_token_ids, text) = match prompt {
            PromptInput::Text(text) => {
                let tokenizer = self.require_tokenizer()?;
                let ids = tokenizer
                    .encode(text, parsed.add_special_tokens.unwrap_or(true))
                    .map_err(|err| invalid_request(Some("prompt"), err))?;
                (ids, Some(text))
            }
            PromptInput::Tokens(ids) => (self.vocabulary_ids(ids, "prompt")?, None),
        };
        let prompt_token_ids = truncate_prompt(
            prompt_token_ids,
            parsed.truncate_prompt_tokens,
            parsed.truncation_side.as_deref(),
            self.truncation_side,
            self.max_model_len,
        )?;
        if prompt_token_ids.is_empty() {
            return Err(invalid_request(
                Some("prompt"),
                "Either prompt or prompt_embeds must be provided and non-empty.",
            ));
        }

        // The text an echo prepends: the stated text, or the tokens decoded as vLLM detokenizes
        // a token prompt (special tokens kept); empty when the response lists token identifiers
        // in its place (`return_token_ids`).
        let echo = echo.then(|| {
            if parsed.fields.return_token_ids.unwrap_or(false) {
                String::new()
            } else {
                text.map_or_else(
                    || self.decode_tokens(&prompt_token_ids, false),
                    str::to_owned,
                )
            }
        });
        Ok((prompt_token_ids, echo))
    }

    /// The generation request of a prompt both endpoints computed, with what its response is
    /// formatted from: the stop tokens and strings, the checkpoint's further EOS tokens, the
    /// request's scheduling and cache policy, and the validation every request passes.
    fn lower(
        &self,
        lowering: Lowering,
        fields: &SamplingFields,
        limits: Option<&GenerationLimits>,
    ) -> Result<LoweredChatRequest, Failure> {
        let Lowering {
            request_id,
            prompt_token_ids,
            multimodal_inputs,
            sampling,
            max_und_tokens,
            cache,
            callable_tools,
            message,
            echo,
        } = lowering;

        // Validate `stop` strings.
        let stop_strings = fields
            .stop
            .as_ref()
            .map(StringOrArray::to_vec)
            .unwrap_or_default();
        if stop_strings.iter().any(String::is_empty) {
            return Err(invalid_request(
                Some("stop"),
                "stop strings must not be empty",
            ));
        }

        if sampling.min_tokens > max_und_tokens {
            return Err(invalid_request(
                Some("min_tokens"),
                format!(
                    "min_tokens ({}) exceeds resolved max_tokens ({max_und_tokens})",
                    sampling.min_tokens
                ),
            ));
        }

        // Append non-primary checkpoint EOS tokens as explicit stop tokens unless `ignore_eos`.
        let mut stop_token_ids = fields.stop_token_ids.clone().unwrap_or_default();
        if !sampling.ignore_eos {
            for &eos_id in &self.eos_token_ids {
                if Some(eos_id) != self.primary_eos && !stop_token_ids.contains(&eos_id) {
                    stop_token_ids.push(eos_id);
                }
            }
        }

        let return_logprobs = sampling.generated_logprobs_requested();
        let return_prompt_logprobs = sampling.prompt_logprobs_requested();
        let min_tokens = sampling.min_tokens;

        let generation = GenerationRequest {
            trace: 0,
            request_id,
            prompt_token_ids,
            multimodal_inputs,
            sampling,
            max_und_tokens,
            stop_strings: stop_strings.clone(),
            stop_token_ids,
            priority: fields.priority.unwrap_or(0),
            cache,
            include_stop_token: fields.include_stop_str_in_output,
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
            skip_special_tokens: fields.skip_special_tokens.unwrap_or(true),
            include_stop_str_in_output: fields.include_stop_str_in_output,
            stop_strings,
            min_tokens,
            return_logprobs,
            return_prompt_logprobs,
            return_token_ids: fields.return_token_ids.unwrap_or(false),
            callable_tools,
            message,
            echo,
            tokens_by_id: fields.return_tokens_as_token_ids.unwrap_or(false),
            counts_prompt: true,
        })
    }

    /// `ids` as prompt tokens, refused when one lies outside the vocabulary: above both the
    /// tokenizer's largest identifier and the model's embedding rows, as vLLM bounds them. A
    /// checkpoint that states neither bounds nothing.
    fn vocabulary_ids(&self, ids: &[i64], param: &str) -> Result<Vec<u32>, Failure> {
        let out_of_vocabulary =
            |id: i64| invalid_request(Some(param), format!("Token id {id} is out of vocabulary"));
        ids.iter()
            .map(|&id| {
                let token = u32::try_from(id).map_err(|_| out_of_vocabulary(id))?;
                match self.max_token_id {
                    Some(max) if token > max => Err(out_of_vocabulary(id)),
                    _ => Ok(token),
                }
            })
            .collect()
    }

    /// Computes the minimal prompt suffix (0 or 1 token) needed to initialize the reasoning
    /// parser on subsequent `FormatEvents` calls without retaining the full prompt token vector.
    pub(super) fn prompt_reasoning_tail(&self, prompt: &[u32]) -> Vec<u32> {
        let Some(delimiters) = self.delimiters else {
            return Vec::new();
        };
        let tail = self
            .tokenizer
            .as_ref()
            .map_or(prompt, |tok| tok.prompt_tail(prompt));
        let opens = tail
            .iter()
            .rev()
            .find_map(|&id| match id {
                id if id == delimiters.open => Some(true),
                id if id == delimiters.close => Some(false),
                _ => None,
            })
            .unwrap_or(false);
        if opens {
            vec![delimiters.open]
        } else {
            Vec::new()
        }
    }

    /// Decodes a token sequence into text using the loaded tokenizer, falling back to UTF-8 lossy
    /// bytes only when no tokenizer is available (synthetic test checkpoints).
    pub(super) fn decode_tokens(&self, tokens: &[u32], skip_special_tokens: bool) -> String {
        if let Some(tokenizer) = &self.tokenizer {
            tokenizer
                .decode(tokens, skip_special_tokens)
                .unwrap_or_default()
        } else {
            let bytes: Vec<u8> = tokens
                .iter()
                .filter_map(|&id| u8::try_from(id).ok())
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }

    /// Checks whether the decoded text of `tokens` matches any configured stop string. Returns
    /// `(stop_string, byte_offset)` for the earliest match.
    pub(super) fn find_stop_string(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
        stop_strings: &[String],
    ) -> Option<(String, usize)> {
        if stop_strings.is_empty() {
            return None;
        }
        let text = self.decode_tokens(tokens, skip_special_tokens);
        stop_strings
            .iter()
            .filter_map(|stop| text.find(stop).map(|offset| (stop.clone(), offset)))
            .min_by_key(|(_, offset)| *offset)
    }

    /// Builds the ordered `uniserve::handler::Output` list for a completed generation request:
    /// `Prompt`, optional `Reasoning` / `Text` / `ToolCall` / `Arguments`, `Tokens`, and
    /// `Finished`.
    pub(super) fn build_outputs(&self, completed: CompletedChat<'_>) -> Vec<Output> {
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
        }];

        // 2. Decode generated tokens to text and apply stop-string truncation if matched.
        let mut decoded_text = self.decode_tokens(completed.tokens, completed.skip_special_tokens);
        if let Some((stop_str, offset)) = completed.matched_stop {
            let keep = if completed.include_stop_str_in_output {
                offset.saturating_add(stop_str.len())
            } else {
                *offset
            };
            let clamped = decoded_text.floor_char_boundary(keep.min(decoded_text.len()));
            decoded_text.truncate(clamped);
        }

        // 3. Parse reasoning (`<think>...</think>`) and tool calls (`<tool_call>...</tool_call>`).
        let mut tool_calls: u32 = 0;
        let mut has_reasoning = false;

        let parse_result = self.parse_assistant_output(
            completed.prompt_tail.unwrap_or(completed.prompt_ids),
            &decoded_text,
            completed.callable_tools,
            completed.message,
        );
        match parse_result {
            Ok(events) => {
                let mut current_tool: Option<u32> = None;
                for ev in events {
                    match ev {
                        ParsedEvent::Reasoning(text) if !text.is_empty() => {
                            has_reasoning = true;
                            outputs.push(Output::Reasoning(text));
                        }
                        ParsedEvent::Content(text) if !text.is_empty() => {
                            outputs.push(Output::Text(text));
                        }
                        ParsedEvent::ToolCall { name } => {
                            let index = tool_calls;
                            tool_calls = tool_calls.saturating_add(1);
                            current_tool = Some(index);
                            outputs.push(Output::ToolCall {
                                index,
                                id: next_tool_call_id(),
                                name,
                            });
                        }
                        ParsedEvent::Arguments(text) => {
                            if let Some(index) = current_tool {
                                outputs.push(Output::Arguments { index, text });
                            }
                        }
                        ParsedEvent::Reasoning(_) | ParsedEvent::Content(_) => {}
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
        outputs.push(finished_output(
            completed.matched_stop,
            &ended,
            completed.tokens.len(),
            tool_calls,
            completed.cached_tokens,
        ));

        outputs
    }

    fn tool_call_format(&self) -> Option<ToolCallFormat> {
        self.profile.and_then(|profile| profile.tool_calls)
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

    /// The sampling parameters of a request's `fields`, its generated logprobs (`generated`, the
    /// candidate count and the field that states it), its prompt logprobs (`prompt`, as the
    /// request states them, else `echoed`, the count an echo scores its prompt with), validated
    /// against the candidates the workers compute (`max_logprobs`).
    fn lower_sampling(
        &self,
        fields: &SamplingFields,
        generated: Option<(i32, &'static str)>,
        prompt: Option<BoolOrInt>,
        echoed: Option<u32>,
        stream: bool,
        max_logprobs: u32,
    ) -> Result<SamplingParams, Failure> {
        // Parse `logit_bias` decimal token-ID keys.
        let mut logit_bias = Vec::new();
        if let Some(map) = &fields.logit_bias {
            for (key, &value) in map {
                let token_id = key.parse::<u32>().map_err(|_| {
                    invalid_request(
                        Some("logit_bias"),
                        format!(
                            "Invalid key in 'logit_bias': '{key}' is not a valid token ID. \
                             Token IDs must be non-negative integers."
                        ),
                    )
                })?;
                logit_bias.push((token_id, value));
            }
            logit_bias.sort_by_key(|(id, _)| *id);
        }

        // Validate and resolve generated logprobs.
        let (return_logprobs, n_logprobs) = match generated {
            Some((count, parameter)) => {
                let n = parse_logprob_count(count, parameter, max_logprobs)?;
                if n > max_logprobs {
                    return Err(invalid_request(
                        Some(parameter),
                        format!(
                            "requested {parameter} of {n}, which is greater than max allowed: \
                             {max_logprobs}"
                        ),
                    ));
                }
                (true, n)
            }
            None => (false, 0),
        };

        // Validate and resolve prompt logprobs (`bool` or `i32`).
        let (return_prompt_logprobs, n_prompt_logprobs) = match prompt {
            None => echoed.map_or((false, 0), |count| (true, count)),
            Some(BoolOrInt::Bool(false)) => (false, 0),
            Some(BoolOrInt::Bool(true)) => {
                if stream {
                    return Err(invalid_request(
                        Some("prompt_logprobs"),
                        "prompt_logprobs are not available when stream=true.",
                    ));
                }
                (true, 0)
            }
            Some(BoolOrInt::Int(count)) => {
                if count < -1 {
                    return Err(invalid_request(
                        Some("prompt_logprobs"),
                        "prompt_logprobs must be a non-negative value or -1.",
                    ));
                }
                if stream && (count > 0 || count == -1) {
                    return Err(invalid_request(
                        Some("prompt_logprobs"),
                        "prompt_logprobs are not available when stream=true.",
                    ));
                }
                if stream {
                    // Streamed `prompt_logprobs: 0` is accepted and dropped (matches vLLM).
                    (false, 0)
                } else {
                    let n = parse_logprob_count(count, "prompt_logprobs", max_logprobs)?;
                    (true, n)
                }
            }
        };
        if return_prompt_logprobs && n_prompt_logprobs > max_logprobs {
            return Err(invalid_request(
                Some("prompt_logprobs"),
                format!(
                    "requested prompt_logprobs of {n_prompt_logprobs}, which is greater than max \
                     allowed: {max_logprobs}"
                ),
            ));
        }

        // Collect `bad_words_ids` directly and tokenize any string `bad_words`.
        let mut bad_words_ids = fields.bad_words_ids.clone().unwrap_or_default();
        if let Some(words) = &fields.bad_words
            && !words.is_empty()
        {
            let tokenizer = self.require_tokenizer()?;
            let mut extra = Vec::with_capacity(words.len() * 2);
            for word in words {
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

        let seed = fields
            .seed
            .map_or_else(next_random_seed, |seed| seed as u64);
        let top_k = match fields.top_k {
            None => self.sampling_defaults.top_k.unwrap_or(0),
            Some(-1) => 0,
            Some(count) => u32::try_from(count).map_err(|_| {
                invalid_request(
                    Some("top_k"),
                    format!("top_k must be -1 (disable), or at least 1, got {count}."),
                )
            })?,
        };

        let sampling = SamplingParams {
            temperature: fields
                .temperature
                .or(self.sampling_defaults.temperature)
                .unwrap_or(1.0),
            top_k,
            top_p: fields.top_p.or(self.sampling_defaults.top_p).unwrap_or(1.0),
            min_p: fields.min_p.or(self.sampling_defaults.min_p).unwrap_or(0.0),
            typical_p: fields.typical_p.unwrap_or(1.0),
            repetition_penalty: fields
                .repetition_penalty
                .or(self.sampling_defaults.repetition_penalty)
                .unwrap_or(1.0),
            frequency_penalty: fields.frequency_penalty.unwrap_or(0.0),
            presence_penalty: fields.presence_penalty.unwrap_or(0.0),
            seed: Some(seed),
            ignore_eos: fields.ignore_eos,
            min_tokens: fields.min_tokens.unwrap_or(0) as usize,
            logit_bias,
            return_logprobs,
            n_logprobs,
            return_prompt_logprobs,
            n_prompt_logprobs,
            bad_words_ids,
            allowed_token_ids: fields.allowed_token_ids.clone(),
            ..SamplingParams::default()
        };

        sampling
            .validate()
            .map_err(|err| invalid_request(None, err.to_string()))?;
        Ok(sampling)
    }

    fn build_prompt(
        &self,
        parsed: &ChatBody,
        callable_tools: Option<Vec<Tool>>,
        isolation_key: Option<u64>,
    ) -> Result<(Vec<u32>, MultimodalInputs), Failure> {
        // A chat request is a conversation, which the chat template renders; a prompt that
        // takes no template is a completion's (`/v1/completions`).
        let raw_messages = parsed
            .messages
            .as_ref()
            .ok_or_else(|| invalid_request(Some("messages"), "request must specify `messages`"))?;
        if raw_messages.is_empty() {
            return Err(invalid_request(
                Some("messages"),
                "chat request must contain at least one message",
            ));
        }

        let tokenizer = self.require_tokenizer()?;
        let renderer = self.renderer.as_ref().ok_or_else(|| {
            let detail = self
                .renderer_error
                .as_deref()
                .unwrap_or("chat template is required but none was found in checkpoint");
            invalid_request(None, detail)
        })?;

        let mode = resolve_generation_prompt_mode(
            parsed.add_generation_prompt,
            parsed.continue_final_message,
        )?;

        let mut messages = Vec::with_capacity(raw_messages.len());
        let mut decoded_images: Vec<DecodedImage> = Vec::new();
        for raw in raw_messages {
            messages.push(convert_message(raw, &mut decoded_images)?);
        }

        let render = Render {
            messages,
            tools: callable_tools,
            template_kwargs: parsed.chat_template_kwargs.clone(),
            reasoning_effort: parsed.reasoning_effort.clone(),
            images: decoded_images
                .iter()
                .map(|img| ImageSize {
                    width: img.width,
                    height: img.height,
                })
                .collect(),
        };

        let rendered = renderer
            .render(&render, mode)
            .map_err(|refusal| invalid_request(refusal.param.as_deref(), refusal.message))?;

        if decoded_images.is_empty() {
            let ids = tokenizer
                .encode(&rendered, false)
                .map_err(|err| invalid_request(None, err))?;
            return Ok((ids, MultimodalInputs::default()));
        }

        // Splice multimodal image blocks at the family's placeholder token (`<|image_pad|>`).
        let img_proc = self.images.as_deref().ok_or_else(|| {
            invalid_request(
                Some("messages"),
                "unsupported multimodal content: image_url",
            )
        })?;

        let pieces: Vec<&str> = rendered.split(img_proc.placeholder()).collect();
        let found = pieces.len().saturating_sub(1);
        if found != decoded_images.len() {
            return Err(invalid_request(
                Some("messages"),
                format!(
                    "the prompt renders {found} image placeholder(s) for {} image(s)",
                    decoded_images.len()
                ),
            ));
        }

        let mut prompt_token_ids = Vec::new();
        let mut inputs = Vec::with_capacity(decoded_images.len());
        let mut images_iter = decoded_images.into_iter();
        for piece in pieces {
            if !piece.is_empty() {
                let ids = tokenizer
                    .encode(piece, false)
                    .map_err(|err| invalid_request(None, err))?;
                prompt_token_ids.extend(ids);
            }
            if let Some(img) = images_iter.next() {
                let block = img_proc
                    .block(img.width, img.height)
                    .map_err(|err| invalid_request(Some("messages"), err))?;

                let mut digest = storage::key::Digest::new(b"chat-image");
                digest.bytes(&img.digest);
                match isolation_key {
                    Some(key) => {
                        digest.number(1);
                        digest.number(key);
                    }
                    None => digest.number(0),
                }

                inputs.push(ImageInput {
                    digest: digest.finish(),
                    encoded: img.bytes,
                    position: u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX),
                    num_positions: block.positions,
                    encoders: vec![ImageEncoderInput {
                        encoder: ImageEncoder::Vision,
                        num_cache_tokens: Some(block.tokens),
                        max_cache_tokens: None,
                        height: None,
                        width: None,
                    }],
                });
            }
        }

        Ok((prompt_token_ids, MultimodalInputs { images: inputs }))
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
                .decode(&[token_id], false)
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

        // A streamed request scores its prompt only for an echo, whose scores the prompt's
        // positions list before the generated ones.
        let scores = std::mem::take(&mut session.prompt_logprobs);
        let logprobs = (echo.is_some() && session.return_prompt_logprobs).then(|| {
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
        }
    }

    /// The events `decoded_text` parses into: a chat message's reasoning, content and tool
    /// calls, or, for text that is no message (a completion's), its content alone.
    fn parse_assistant_output(
        &self,
        prompt_ids: &[u32],
        decoded_text: &str,
        callable_tools: Option<&[Tool]>,
        message: bool,
    ) -> Result<Vec<ParsedEvent>, String> {
        let format = self.tool_call_format();
        let tools = callable_tools.filter(|t| !t.is_empty() && format.is_some());

        if !message || (self.delimiters.is_none() && tools.is_none()) {
            return Ok(if decoded_text.is_empty() {
                Vec::new()
            } else {
                vec![ParsedEvent::Content(decoded_text.to_owned())]
            });
        }

        let tail = self
            .tokenizer
            .as_ref()
            .map_or(prompt_ids, |tok| tok.prompt_tail(prompt_ids));
        let options = ParserOptions {
            reasoning: self.delimiters.is_some(),
            tools: tools.map(<[Tool]>::to_vec),
        };
        let mut parser =
            Parser::new(options, Ok(self.delimiters), format, tail).map_err(|err| err.report())?;
        let mut events = parser.push(decoded_text).map_err(|err| err.report())?;
        events.extend(parser.finish().map_err(|err| err.report())?);
        Ok(events)
    }

    fn parse_assistant_output_incremental(
        &self,
        prompt_ids: &[u32],
        decoded_text: &str,
        callable_tools: Option<&[Tool]>,
        message: bool,
        finished: bool,
    ) -> Result<Vec<ParsedEvent>, String> {
        let format = self.tool_call_format();
        let tools = callable_tools.filter(|t| !t.is_empty() && format.is_some());

        if !message || (self.delimiters.is_none() && tools.is_none()) {
            return Ok(if decoded_text.is_empty() {
                Vec::new()
            } else {
                vec![ParsedEvent::Content(decoded_text.to_owned())]
            });
        }

        let tail = self
            .tokenizer
            .as_ref()
            .map_or(prompt_ids, |tok| tok.prompt_tail(prompt_ids));
        let options = ParserOptions {
            reasoning: self.delimiters.is_some(),
            tools: tools.map(<[Tool]>::to_vec),
        };
        let mut parser =
            Parser::new(options, Ok(self.delimiters), format, tail).map_err(|err| err.report())?;
        let mut events = parser.push(decoded_text).map_err(|err| err.report())?;
        if finished {
            events.extend(parser.finish().map_err(|err| err.report())?);
        }
        Ok(events)
    }

    /// Decodes `session.tokens` into the prefix safe to emit during streaming: holds back any
    /// trailing U+FFFD (incomplete multi-byte UTF-8) and any trailing partial stop-string prefix
    /// until `finished` or a stop-string match settles it.
    fn safe_streaming_text(&self, session: &ChatFormatSession, finished: bool) -> String {
        let mut text = self.decode_tokens(&session.tokens, session.skip_special_tokens);
        if let Some((stop_str, offset)) = &session.matched_stop {
            let keep = if session.include_stop_str_in_output {
                offset.saturating_add(stop_str.len())
            } else {
                *offset
            };
            let clamped = text.floor_char_boundary(keep.min(text.len()));
            text.truncate(clamped);
            return text;
        }
        if !finished {
            while text.ends_with('\u{FFFD}') {
                text.pop();
            }
            if !session.stop_strings.is_empty() && session.tokens.len() >= session.min_tokens {
                let mut hold = 0usize;
                for stop in &session.stop_strings {
                    let max_prefix = stop.len().saturating_sub(1).min(text.len());
                    for k in (1..=max_prefix).rev() {
                        if stop.is_char_boundary(k) && text.ends_with(&stop[..k]) {
                            hold = hold.max(k);
                            break;
                        }
                    }
                }
                if hold > 0 {
                    let keep = text.floor_char_boundary(text.len().saturating_sub(hold));
                    text.truncate(keep);
                }
            }
        }
        text
    }

    /// Computes incremental `Output` deltas from `safe_text` against the bytes already emitted by
    /// `session`, returning `(outputs, added_reasoning)`.
    fn diff_streaming_outputs(
        &self,
        session: &mut ChatFormatSession,
        safe_text: &str,
        finished: bool,
    ) -> Result<(Vec<Output>, bool), String> {
        let events = self.parse_assistant_output_incremental(
            &session.prompt_tail,
            safe_text,
            session.callable_tools.as_deref(),
            session.message,
            finished,
        )?;
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools: Vec<(String, String)> = Vec::new();
        for ev in events {
            match ev {
                ParsedEvent::Reasoning(s) => reasoning.push_str(&s),
                ParsedEvent::Content(s) => content.push_str(&s),
                ParsedEvent::ToolCall { name } => tools.push((name, String::new())),
                ParsedEvent::Arguments(s) => {
                    if let Some((_, args)) = tools.last_mut() {
                        args.push_str(&s);
                    }
                }
            }
        }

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
        mut respond_fn: F,
        events: Vec<(u32, u64, Event)>,
    ) -> Result<FormattedBatch, String>
    where
        F: FnMut(&str, &uniserve::request::Request, &[Output]) -> Result<Vec<u8>, String>,
    {
        let mut batch = FormattedBatch::default();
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

            let calls = match choice {
                0 => self.format_choice(session, run, &mut batch)?,
                choice => {
                    let index = usize::try_from(choice - 1).unwrap_or(usize::MAX);
                    let sub = others
                        .get_mut(index)
                        .ok_or_else(|| format!("the request has no choice {choice}"))?;
                    self.format_choice(sub, run, &mut batch)?
                }
            };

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
                let bytes = respond_fn(&session.handler_key, &session.handler_request, &outputs)?;
                batch.response.extend_from_slice(&bytes);
                if failed {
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
                outputs.extend(self.choice_outputs(sub));
            }
            outputs.push(Output::Done(usage));
            let bytes = respond_fn(&session.handler_key, &session.handler_request, &outputs)?;
            batch.response.extend_from_slice(&bytes);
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
                    // detokenize + parse + wasm `respond` call while preserving exact per-token
                    // probe spans and stop-string semantics.
                    let mut run_tokens: Vec<u32> = Vec::new();
                    let logprob_start = session.token_logprobs.len();
                    while let Some((tok_ns, Event::TextToken { id: token, logprob })) =
                        events.get(i)
                    {
                        let tok_ns = *tok_ns;
                        let token = *token;
                        if session.matched_stop.is_some() {
                            if !matches!(events.get(i + 1), Some((_, Event::TextToken { .. }))) {
                                break;
                            }
                            i += 1;
                            continue;
                        }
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

                        // Close `Handler::respond` token probe span (`TTFT` / `ITL`).
                        let admitted_at = session.admitted_at.unwrap_or(session.arrived_at);
                        let span_samples = close_respond_span(
                            session.probe_request_id,
                            session.priority,
                            session.arrived_at,
                            admitted_at,
                            session.emitted_at,
                            tok_ns,
                            session.prompt_len,
                            u32::try_from(session.tokens.len()).unwrap_or(u32::MAX),
                            1,
                            vec![token],
                        );
                        batch.samples.extend(span_samples);
                        session.emitted_at = tok_ns;

                        // Stop-string matching & prefix acknowledgement.
                        if !session.stop_strings.is_empty() {
                            if session.tokens.len() > session.min_tokens {
                                if let Some(matched) = self.find_stop_string(
                                    &session.tokens,
                                    session.skip_special_tokens,
                                    &session.stop_strings,
                                ) {
                                    session.matched_stop = Some(matched);
                                    batch.stop_matched = true;
                                } else {
                                    batch.ack_tokens = Some(
                                        u32::try_from(session.tokens.len()).unwrap_or(u32::MAX),
                                    );
                                }
                            } else {
                                batch.ack_tokens =
                                    Some(u32::try_from(session.tokens.len()).unwrap_or(u32::MAX));
                            }
                        }

                        if !matches!(events.get(i + 1), Some((_, Event::TextToken { .. }))) {
                            break;
                        }
                        i += 1;
                    }

                    if session.streamed && !run_tokens.is_empty() {
                        let step_outputs = self.step_outputs(session, run_tokens, logprob_start)?;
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
                    if session.matched_stop.is_none() {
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
                        u32::try_from(ended.generated(session)).unwrap_or(u32::MAX),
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
                        let safe = self.safe_streaming_text(session, true);
                        let (deltas, _) = self.diff_streaming_outputs(session, &safe, true)?;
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
        let safe = self.safe_streaming_text(session, false);
        let (deltas, in_reasoning) = self.diff_streaming_outputs(session, &safe, false)?;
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
    fn choice_outputs(&self, session: &ChatFormatSession) -> Vec<Output> {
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
        self.build_outputs(CompletedChat {
            prompt_ids: &session.prompt_ids,
            prompt_tail: Some(&session.prompt_tail),
            tokens: &session.tokens,
            token_logprobs: &token_logprobs,
            prompt_logprobs: &prompt_logprobs,
            return_logprobs: session.return_logprobs,
            return_prompt_logprobs: session.return_prompt_logprobs,
            skip_special_tokens: session.skip_special_tokens,
            include_stop_str_in_output: session.include_stop_str_in_output,
            matched_stop: session.matched_stop.as_ref(),
            callable_tools: session.callable_tools.as_deref(),
            reason: ended.reason.clone(),
            stop_reason: ended.stop_reason.clone(),
            prompt_tokens: ended.prompt_tokens,
            completion_tokens: ended.completion_tokens,
            cached_tokens: session.cached_tokens,
            message: session.message,
            echo: session.echo.as_deref(),
            tokens_by_id: session.tokens_by_id,
        })
    }

    /// The `Output::Finished` of a choice that ended as `ended`, with `tool_calls` calls: a
    /// matched stop string stops it, and its usage counts the tokens up to that stop.
    fn finished_output(
        &self,
        session: &ChatFormatSession,
        ended: &Ended,
        tool_calls: u32,
    ) -> Output {
        finished_output(
            session.matched_stop.as_ref(),
            ended,
            session.tokens.len(),
            tool_calls,
            session.cached_tokens,
        )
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

impl Ended {
    /// The tokens the choice generated: those up to a matched stop string, which ends it before
    /// the engine counted them all.
    fn generated(&self, session: &ChatFormatSession) -> usize {
        if session.matched_stop.is_some() {
            session.tokens.len()
        } else {
            self.completion_tokens
        }
    }
}

/// The `Output::Finished` of a choice that ended as `ended` after `generated` tokens (those
/// before a matched stop string `matched`), with `tool_calls` calls and `cached_tokens` of its
/// prompt cached: why it finished in vLLM's words, the stop that ended it, and its usage.
fn finished_output(
    matched: Option<&(String, usize)>,
    ended: &Ended,
    generated: usize,
    tool_calls: u32,
    cached_tokens: u32,
) -> Output {
    let reason = if matched.is_some() {
        "stop"
    } else {
        match ended.reason {
            FinishReason::Completed | FinishReason::Eos | FinishReason::Stop => "stop",
            FinishReason::MaxTokens => "length",
            FinishReason::Cancelled | FinishReason::Aborted => "abort",
            FinishReason::Repetition => "repetition",
            FinishReason::CacheCapacity => "cache_capacity",
            FinishReason::Error => "error",
        }
    };
    let stop = match (matched, ended.stop_reason.clone()) {
        (Some((text, _)), _) => Some(Stop::Text(text.clone())),
        (None, Some(StopReason::Token(id))) => Some(Stop::Token(id)),
        (None, Some(StopReason::String(text))) => Some(Stop::Text(text)),
        (None, None) => None,
    };
    let completion_tokens = if matched.is_some() {
        generated
    } else {
        ended.completion_tokens
    };
    Output::Finished {
        reason: reason.to_owned(),
        stop,
        tool_calls,
        usage: Usage {
            prompt_tokens: u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX),
            completion_tokens: u32::try_from(completion_tokens).unwrap_or(u32::MAX),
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
        let generated = u32::try_from(ended.generated(choice)).unwrap_or(u32::MAX);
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

/// Decoded inline image ready for prompt splicing.
struct DecodedImage {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    digest: [u8; 32],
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

fn resolve_chat_profile(config_text: &str) -> Option<ChatProfile> {
    FamilyRegistry::builtin().resolve_chat_profile(config_text)
}

fn load_image_processor(
    checkpoint_dir: &Path,
    profile: Option<ChatProfile>,
) -> Option<Box<dyn ImageProcessor>> {
    FamilyRegistry::builtin()
        .bind_image_processor(profile, |name| read_optional(checkpoint_dir, name))
}

fn resolve_delimiters(
    profile: Option<ChatProfile>,
    tokenizer: Option<&LoadedTokenizer>,
) -> Option<Delimiters> {
    let format = profile.and_then(|p| p.reasoning)?;
    let tokenizer = tokenizer?;
    let open = tokenizer.token_to_id(format.open)?;
    let close = tokenizer.token_to_id(format.close)?;
    Some(Delimiters {
        format,
        open,
        close,
    })
}

fn read_context_length(config_text: &str, profile: Option<ChatProfile>) -> Option<u32> {
    let config: Value = serde_json::from_str(config_text).ok()?;
    let lookup = |path: &[&str]| -> Option<u32> {
        path.iter()
            .try_fold(&config, |value, key| value.get(*key))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
    };
    if let Some(profile) = profile
        && let Some(len) = lookup(profile.checkpoint.context_length)
    {
        return Some(len);
    }
    lookup(&["max_position_embeddings"])
        .or_else(|| lookup(&["text_config", "max_position_embeddings"]))
}

/// The rows of the model's embedding the configuration states (`vocab_size`, or its language
/// model's for a checkpoint whose language model is one section of its configuration).
fn read_vocab_size(config_text: &str) -> Option<u32> {
    let config: Value = serde_json::from_str(config_text).ok()?;
    config
        .get("vocab_size")
        .or_else(|| config.pointer("/text_config/vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|size| u32::try_from(size).ok())
}

fn sampling_defaults_of(config: &GenerationConfig) -> SamplingDefaults {
    SamplingDefaults {
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: config.top_k,
        min_p: config.min_p,
        repetition_penalty: config.repetition_penalty,
        max_output_tokens: config.max_new_tokens,
    }
}

fn parse_logprob_count(
    value: i32,
    parameter: &'static str,
    max_logprobs: u32,
) -> Result<u32, Failure> {
    u32::try_from(value).map_err(|_| {
        let message = if value == -1 {
            format!(
                "{parameter} of -1 asks for every candidate of the vocabulary; this deployment \
                 computes at most {max_logprobs} candidates of a position"
            )
        } else {
            format!("{parameter} must be a non-negative value or -1")
        };
        invalid_request(Some(parameter), message)
    })
}

/// The tokens a request may generate: what it asks (`user_max_tokens`, else the checkpoint's
/// `default_max_tokens`), at most the room `max_model_len` leaves after the prompt. A prompt that
/// leaves no room is refused, naming the request's prompt field `prompt_param`.
fn resolve_max_tokens(
    user_max_tokens: Option<u32>,
    default_max_tokens: Option<u32>,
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
    Ok(user_max_tokens
        .or(default_max_tokens)
        .map_or(room, |requested| requested.min(room)))
}

fn resolve_generation_prompt_mode(
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
) -> Result<GenerationPromptMode, Failure> {
    match (add_generation_prompt, continue_final_message) {
        (Some(true), Some(true)) => Err(invalid_request(
            Some("continue_final_message"),
            "cannot set both `add_generation_prompt` and `continue_final_message` to true",
        )),
        (_, Some(true)) => Ok(GenerationPromptMode::ContinueFinalAssistant),
        (Some(false), _) => Ok(GenerationPromptMode::NoGenerationPrompt),
        _ => Ok(GenerationPromptMode::StartNewAssistant),
    }
}

fn resolve_callable_tools(parsed: &ChatBody) -> Result<Option<Vec<Tool>>, Failure> {
    let choice = match &parsed.tool_choice {
        Some(RawToolChoice::Mode(mode)) => match mode.as_str() {
            "auto" => Some(ToolChoiceMode::Auto),
            "none" => Some(ToolChoiceMode::None),
            "required" => {
                return Err(invalid_request(
                    Some("tool_choice"),
                    "tool_choice `required` is not served: it needs constrained decoding, which \
                     this server does not provide. Use `auto` or `none`.",
                ));
            }
            other => {
                return Err(invalid_request(
                    Some("tool_choice"),
                    format!("invalid `tool_choice` {other:?}"),
                ));
            }
        },
        Some(RawToolChoice::Named { kind, function }) => {
            if kind != "function" {
                return Err(invalid_request(
                    Some("tool_choice"),
                    format!("invalid `tool_choice` type {kind:?}"),
                ));
            }
            return Err(invalid_request(
                Some("tool_choice"),
                format!(
                    "tool_choice the function `{}` is not served: it needs constrained decoding, \
                     which this server does not provide. Use `auto` or `none`.",
                    function.name
                ),
            ));
        }
        None => None,
    };

    if matches!(choice, Some(ToolChoiceMode::None)) {
        return Ok(None);
    }

    let tools = parsed
        .tools
        .as_deref()
        .filter(|list| !list.is_empty())
        .map(convert_tools)
        .transpose()?;

    if matches!(choice, Some(ToolChoiceMode::Auto)) && tools.is_none() {
        return Err(invalid_request(
            Some("tool_choice"),
            "`tool_choice` requires non-empty `tools`",
        ));
    }

    Ok(tools)
}

#[derive(Clone, Copy)]
enum ToolChoiceMode {
    Auto,
    None,
}

fn convert_tools(raw_tools: &[RawTool]) -> Result<Vec<Tool>, Failure> {
    raw_tools
        .iter()
        .map(|tool| {
            if tool.kind != "function" {
                return Err(invalid_request(
                    Some("tools"),
                    format!(
                        "unsupported tool type {:?}; only `function` is supported",
                        tool.kind
                    ),
                ));
            }
            Ok(Tool::Function {
                function: Function {
                    name: tool.function.name.clone(),
                    description: tool.function.description.clone(),
                    parameters: tool
                        .function
                        .parameters
                        .clone()
                        .unwrap_or_else(|| serde_json::json!({})),
                    strict: tool.function.strict,
                },
            })
        })
        .collect()
}

fn convert_message(raw: &RawMessage, images: &mut Vec<DecodedImage>) -> Result<Message, Failure> {
    match raw.role.as_str() {
        "system" => {
            let content = raw
                .content
                .as_ref()
                .map(|c| convert_content(c, true, images))
                .transpose()?
                .unwrap_or_else(|| Content::Text(String::new()));
            Ok(Message::System { content })
        }
        "developer" => {
            let content = raw
                .content
                .as_ref()
                .map(|c| convert_content(c, true, images))
                .transpose()?
                .unwrap_or_else(|| Content::Text(String::new()));
            let tools = raw.tools.as_deref().map(convert_tools).transpose()?;
            Ok(Message::Developer { content, tools })
        }
        "user" => {
            let content = raw
                .content
                .as_ref()
                .map(|c| convert_content(c, true, images))
                .transpose()?
                .unwrap_or_else(|| Content::Text(String::new()));
            Ok(Message::User { content })
        }
        "assistant" => {
            let content = raw
                .content
                .as_ref()
                .map(|c| convert_content(c, false, images))
                .transpose()?;
            let reasoning = raw
                .reasoning
                .clone()
                .or_else(|| raw.reasoning_content.clone());
            let mut tool_calls = Vec::new();
            for call in raw.tool_calls.as_deref().unwrap_or_default() {
                if let Some(kind) = &call.kind
                    && kind != "function"
                {
                    return Err(invalid_request(
                        Some("messages"),
                        "Only function tool calls are supported.",
                    ));
                }
                tool_calls.push(ToolCall {
                    id: call.id.clone(),
                    function: FunctionCall {
                        name: call.function.name.clone(),
                        arguments: call.function.arguments.clone(),
                    },
                });
            }
            Ok(Message::Assistant {
                content,
                reasoning,
                tool_calls,
            })
        }
        "tool" => {
            let content = raw
                .content
                .as_ref()
                .map(|c| convert_content(c, true, images))
                .transpose()?
                .unwrap_or_else(|| Content::Text(String::new()));
            let tool_call_id = raw.tool_call_id.clone().ok_or_else(|| {
                invalid_request(Some("messages"), "tool message must specify `tool_call_id`")
            })?;
            Ok(Message::Tool {
                content,
                tool_call_id,
            })
        }
        other => Err(invalid_request(
            Some("messages"),
            format!("unsupported message role {other:?}"),
        )),
    }
}

fn convert_content(
    raw: &RawContent,
    allow_images: bool,
    images: &mut Vec<DecodedImage>,
) -> Result<Content, Failure> {
    match raw {
        RawContent::Text(text) => Ok(Content::Text(text.clone())),
        RawContent::Parts(parts) => {
            let mut converted = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    RawContentPart::Text { text } => {
                        converted.push(ContentPart::Text { text: text.clone() });
                    }
                    RawContentPart::ImageUrl { image_url } => {
                        if !allow_images {
                            return Err(invalid_request(
                                Some("messages"),
                                "Assistant message content must be text.",
                            ));
                        }
                        if let Some(detail) = &image_url.detail
                            && detail != "auto"
                        {
                            return Err(invalid_request(
                                Some("messages"),
                                format!(
                                    "unsupported image detail {detail:?}; only `auto` is supported"
                                ),
                            ));
                        }
                        images.push(decode_image_data_url(&image_url.url)?);
                        converted.push(ContentPart::Image);
                    }
                }
            }
            Ok(Content::Parts(converted))
        }
    }
}

/// Decodes an inline `data:image/...;base64,<payload>` URL and probes its pixel dimensions via the
/// `image` crate (without decoding pixel buffers).
fn decode_image_data_url(url: &str) -> Result<DecodedImage, Failure> {
    let rest = strip_prefix_ignore_ascii_case(url, "data:").ok_or_else(|| {
        invalid_request(
            Some("messages"),
            "unsupported image_url scheme; expected a `data:<type>;base64,<payload>` URL",
        )
    })?;
    let (meta, payload) = rest.split_once(',').ok_or_else(|| {
        invalid_request(
            Some("messages"),
            "a data URL must have the form data:[<type>][;<parameter>];base64,<payload>",
        )
    })?;
    let is_base64 = meta
        .split(';')
        .skip(1)
        .any(|param| param.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err(invalid_request(
            Some("messages"),
            "a data URL image must be base64-encoded (`;base64,`)",
        ));
    }

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|err| {
            invalid_request(
                Some("messages"),
                format!("the data URL payload is not valid standard base64: {err}"),
            )
        })?;
    if bytes.is_empty() {
        return Err(invalid_request(
            Some("messages"),
            "decoded image payload must not be empty",
        ));
    }
    if bytes.len() > MAX_INLINE_IMAGE_BYTES {
        return Err(invalid_request(
            Some("messages"),
            format!("image exceeds the {MAX_INLINE_IMAGE_BYTES}-byte size limit"),
        ));
    }

    let reader = image::ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|err| {
            invalid_request(
                Some("messages"),
                format!("could not determine image format: {err}"),
            )
        })?;
    let (width, height) = reader.into_dimensions().map_err(|err| {
        invalid_request(
            Some("messages"),
            format!("the image cannot be decoded: {err}"),
        )
    })?;

    let mut key = storage::key::Digest::new(b"media");
    key.bytes(&bytes);
    let digest = key.finish();

    Ok(DecodedImage {
        bytes,
        width,
        height,
        digest,
    })
}

fn strip_prefix_ignore_ascii_case<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    let head = input.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &input[prefix.len()..])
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

// ---------------------------------------------------------------------------
// OpenAI `/v1/chat/completions` JSON wire schema
// ---------------------------------------------------------------------------

fn default_true() -> bool {
    true
}

/// The fields chat and completion requests share: sampling, stop conditions, how the response
/// names and lists tokens, and how the request is scheduled and cached.
#[derive(Debug, Deserialize)]
struct SamplingFields {
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Candidates sampling keeps; -1 and 0 keep every candidate, as vLLM reads them.
    top_k: Option<i32>,
    min_p: Option<f32>,
    typical_p: Option<f32>,
    seed: Option<i64>,
    #[serde(default)]
    ignore_eos: bool,
    min_tokens: Option<u32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    logit_bias: Option<HashMap<String, f32>>,
    bad_words: Option<Vec<String>>,
    bad_words_ids: Option<Vec<Vec<u32>>>,
    allowed_token_ids: Option<Vec<u32>>,
    stop: Option<StringOrArray>,
    stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    include_stop_str_in_output: bool,
    skip_special_tokens: Option<bool>,
    return_token_ids: Option<bool>,
    return_tokens_as_token_ids: Option<bool>,
    priority: Option<i32>,
    cache_salt: Option<String>,
    cache: Option<CacheOverride>,
    stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatBody {
    messages: Option<Vec<RawMessage>>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    logprobs: bool,
    top_logprobs: Option<i32>,
    prompt_logprobs: Option<BoolOrInt>,
    tools: Option<Vec<RawTool>>,
    tool_choice: Option<RawToolChoice>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    #[serde(flatten)]
    fields: SamplingFields,
}

// ---------------------------------------------------------------------------
// OpenAI `/v1/completions` JSON wire schema
// ---------------------------------------------------------------------------

/// The `max_tokens` of a completion request that states none, as OpenAI's and vLLM's completion
/// endpoints default it.
const DEFAULT_COMPLETION_MAX_TOKENS: i64 = 16;

fn default_completion_max_tokens() -> Option<i64> {
    Some(DEFAULT_COMPLETION_MAX_TOKENS)
}

/// A completion request's fields, as vLLM's `CompletionRequest` names them.
#[derive(Debug, Deserialize)]
struct CompletionBody {
    prompt: Option<RawPrompt>,
    echo: Option<bool>,
    /// 16 when the request leaves the field out; `None` when it states `null`.
    #[serde(default = "default_completion_max_tokens")]
    max_tokens: Option<i64>,
    n: Option<i64>,
    logprobs: Option<i32>,
    prompt_logprobs: Option<i32>,
    stream_options: Option<StreamOptions>,
    suffix: Option<String>,
    add_special_tokens: Option<bool>,
    truncate_prompt_tokens: Option<i64>,
    truncation_side: Option<String>,
    #[serde(default)]
    use_beam_search: bool,
    prompt_embeds: Option<Value>,
    response_format: Option<Value>,
    structured_outputs: Option<Value>,
    logprob_token_ids: Option<Value>,
    #[serde(flatten)]
    fields: SamplingFields,
}

/// A completion's `prompt`, in each form vLLM takes: text, token identifiers, or a list of
/// either.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawPrompt {
    Text(String),
    Tokens(Vec<i64>),
    Texts(Vec<String>),
    TokenLists(Vec<Vec<i64>>),
}

/// One prompt of a completion request.
enum PromptInput<'a> {
    Text(&'a str),
    Tokens(&'a [i64]),
}

impl PromptInput<'_> {
    fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Tokens(ids) => ids.is_empty(),
        }
    }
}

/// The most prompts a completion request lists, vLLM's `VLLM_MAX_COMPLETION_PROMPTS` default.
const MAX_COMPLETION_PROMPTS: usize = 1024;

/// A completion's `stream_options`: whether a usage chunk ends the stream (read by the endpoint
/// that writes it), and usage in every chunk.
#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
    continuous_usage_stats: Option<bool>,
}

impl CompletionBody {
    /// The request's prompts: its text or token identifiers, or each of a list, at most
    /// [`MAX_COMPLETION_PROMPTS`] of them.
    ///
    /// # Errors
    ///
    /// A request that states no prompt, an empty prompt, or more prompts than the limit.
    fn prompts(&self) -> Result<Vec<PromptInput<'_>>, Failure> {
        let missing = || {
            invalid_request(
                Some("prompt"),
                "Either prompt or prompt_embeds must be provided and non-empty.",
            )
        };
        let prompts: Vec<PromptInput<'_>> = match self.prompt.as_ref().ok_or_else(missing)? {
            RawPrompt::Text(text) => vec![PromptInput::Text(text)],
            RawPrompt::Tokens(ids) => vec![PromptInput::Tokens(ids)],
            RawPrompt::Texts(texts) => texts.iter().map(|text| PromptInput::Text(text)).collect(),
            RawPrompt::TokenLists(lists) => {
                lists.iter().map(|ids| PromptInput::Tokens(ids)).collect()
            }
        };
        if prompts.is_empty() || prompts.iter().any(PromptInput::is_empty) {
            return Err(missing());
        }
        if prompts.len() > MAX_COMPLETION_PROMPTS {
            return Err(invalid_request(
                Some("prompt"),
                format!(
                    "prompt list length {} exceeds the maximum allowed count of \
                     {MAX_COMPLETION_PROMPTS}.",
                    prompts.len()
                ),
            ));
        }
        Ok(prompts)
    }

    /// The samples each prompt is computed for (`n`, 1 when the request states none).
    fn samples(&self) -> Result<u32, Failure> {
        match self.n {
            None => Ok(1),
            Some(n) if n >= 1 => u32::try_from(n)
                .map_err(|_| invalid_request(Some("n"), format!("n of {n} is too large"))),
            Some(n) => Err(invalid_request(
                Some("n"),
                format!("n must be at least 1, got {n}."),
            )),
        }
    }

    /// Refuses what a completion asks for that this server does not compute: beam search, a suffix (no served family renders fill-in-the-middle prompts),
    /// embeddings as the prompt, constrained decoding, logprobs of named tokens, and usage in
    /// every streamed chunk; and `stream_options` without `stream`, as vLLM refuses it.
    fn refuse_unserved(&self, stream: bool) -> Result<(), Failure> {
        // An empty `stream_options` states nothing, as vLLM reads it.
        let stated = self.stream_options.as_ref().is_some_and(|options| {
            options.include_usage.is_some() || options.continuous_usage_stats.is_some()
        });
        if stated && !stream {
            return Err(invalid_request(
                Some("stream_options"),
                "Stream options can only be defined when `stream=True`.",
            ));
        }
        let unserved = |param: &str, message: &str| Err(invalid_request(Some(param), message));
        if self.use_beam_search {
            return unserved("use_beam_search", "beam search is not served");
        }
        if self.suffix.is_some() {
            return unserved(
                "suffix",
                "suffix is only supported for models with FIM completion rendering",
            );
        }
        if self
            .prompt_embeds
            .as_ref()
            .is_some_and(|value| !value.is_null())
        {
            return unserved("prompt_embeds", "prompt_embeds is not served");
        }
        let text_format = self.response_format.as_ref().is_none_or(|format| {
            format.is_null() || format.get("type").and_then(Value::as_str) == Some("text")
        });
        if !text_format
            || self
                .structured_outputs
                .as_ref()
                .is_some_and(|value| !value.is_null())
        {
            return unserved(
                "response_format",
                "structured outputs need constrained decoding, which this server does not \
                 provide",
            );
        }
        if self
            .logprob_token_ids
            .as_ref()
            .is_some_and(|value| !value.is_null())
        {
            return unserved("logprob_token_ids", "logprob_token_ids is not served");
        }
        if self
            .stream_options
            .as_ref()
            .and_then(|options| options.continuous_usage_stats)
            == Some(true)
        {
            return unserved(
                "stream_options",
                "continuous_usage_stats is not served: usage is stated once, after the last \
                 chunk",
            );
        }
        if let Some(side) = self.truncation_side.as_deref()
            && side != "left"
            && side != "right"
        {
            return unserved(
                "truncation_side",
                "`truncation_side` must be either 'left' or 'right'.",
            );
        }
        Ok(())
    }
}

/// What the endpoints share of a lowered request, before its generation request is built
/// ([`ChatEngine::lower`]).
struct Lowering {
    request_id: RequestId,
    prompt_token_ids: Vec<u32>,
    multimodal_inputs: MultimodalInputs,
    sampling: SamplingParams,
    max_und_tokens: usize,
    cache: CachePolicy,
    callable_tools: Option<Vec<Tool>>,
    message: bool,
    echo: Option<String>,
}

/// The cache policy `fields` state (`cache_salt` and the `cache` overrides). Prompt logprobs
/// require scoring every prompt token, which a prefix-cache read skips.
fn cache_policy(fields: &SamplingFields, sampling: &SamplingParams) -> CachePolicy {
    let mut cache = CachePolicy {
        isolation_key: storage::key::isolation(fields.cache_salt.as_deref(), None),
        ..CachePolicy::default()
    };
    if let Some(cache_override) = &fields.cache {
        if let Some(read) = cache_override.read {
            cache.read = read;
        }
        if let Some(write) = cache_override.write {
            cache.write = write;
        }
    }
    cache.read &= !sampling.prompt_logprobs_requested();
    cache
}

/// `ids` cut to `truncate_prompt_tokens` tokens (`-1`: the longest prompt `max_model_len`
/// leaves a token of room after), keeping the first ones, or the last ones from the left side
/// (`truncation_side`, else the tokenizer's `truncation_side`), as vLLM truncates a prompt.
fn truncate_prompt(
    mut ids: Vec<u32>,
    truncate: Option<i64>,
    side: Option<&str>,
    tokenizer_side: Option<TruncationSide>,
    max_model_len: u32,
) -> Result<Vec<u32>, Failure> {
    let Some(limit) = truncate else {
        return Ok(ids);
    };
    let limit = match limit {
        -1 => max_model_len.saturating_sub(1) as usize,
        limit if limit < -1 => {
            return Err(invalid_request(
                Some("truncate_prompt_tokens"),
                "truncate_prompt_tokens must be -1 or non-negative",
            ));
        }
        limit if limit > i64::from(max_model_len) => {
            return Err(invalid_request(
                Some("truncate_prompt_tokens"),
                format!(
                    "truncate_prompt_tokens={limit} cannot be greater than max_model_len \
                     ({max_model_len}). Please request a smaller truncation size."
                ),
            ));
        }
        limit => usize::try_from(limit).unwrap_or(usize::MAX),
    };
    if limit >= ids.len() {
        return Ok(ids);
    }
    let left = match side {
        Some(side) => side == "left",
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

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StringOrArray {
    One(String),
    Many(Vec<String>),
}

impl StringOrArray {
    fn to_vec(&self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s.clone()],
            Self::Many(list) => list.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
enum BoolOrInt {
    Bool(bool),
    Int(i32),
}

#[derive(Debug, Deserialize)]
struct CacheOverride {
    read: Option<bool>,
    write: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawMessage {
    role: String,
    content: Option<RawContent>,
    tool_calls: Option<Vec<RawToolCall>>,
    tool_call_id: Option<String>,
    reasoning: Option<String>,
    reasoning_content: Option<String>,
    tools: Option<Vec<RawTool>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawContent {
    Text(String),
    Parts(Vec<RawContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum RawContentPart {
    Text { text: String },
    ImageUrl { image_url: RawImageUrl },
}

#[derive(Debug, Deserialize)]
struct RawImageUrl {
    url: String,
    detail: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTool {
    #[serde(rename = "type")]
    kind: String,
    function: RawFunction,
}

#[derive(Debug, Deserialize)]
struct RawFunction {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: RawFunctionCall,
}

#[derive(Debug, Deserialize)]
struct RawFunctionCall {
    name: String,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawToolChoice {
    Mode(String),
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: NamedToolFunction,
    },
}

#[derive(Debug, Deserialize)]
struct NamedToolFunction {
    name: String,
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;
    use tempfile::tempdir;
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    use super::*;

    /// Builds a minimal Qwen3-like checkpoint on disk (BPE tokenizer with ChatML / `<think>` /
    /// `<tool_call>` / `<|image_pad|>` tokens, `config.json`, `tokenizer_config.json`,
    /// `chat_template.jinja`, and optional `generation_config.json` / Qwen-VL processor files).
    fn fixture_checkpoint(vision: bool, gen_config: Option<&str>) -> tempfile::TempDir {
        let dir = tempdir().unwrap();

        let mut vocab: Vocab = Vocab::new();
        // Printable ASCII characters + newline/tab so any test string encodes cleanly.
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
        let model = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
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

    #[test]
    fn sampling_defaults_and_all_parameters_lower_and_validate() {
        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);

        // Unset temperature defaults to 1.0 (OpenAI/vLLM default), max_tokens fills context.
        let default_req = json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let lowered = engine
            .lower_request(
                &default_req.to_string().into_bytes(),
                RequestId(1),
                false,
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

        // Explicit full sampling parameters, logprobs, prompt_logprobs, stop, cache_salt.
        let full_req = json!({
            "model": "qwen3",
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
            "stop": ["END", "STOP"],
            "stop_token_ids": [99],
            "include_stop_str_in_output": true,
            "skip_special_tokens": false,
            "logprobs": true,
            "top_logprobs": 5,
            "prompt_logprobs": 5,
            "priority": -3,
            "cache_salt": "tenant-a"
        });
        let lowered = engine
            .lower_request(
                &full_req.to_string().into_bytes(),
                RequestId(2),
                false,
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
        assert_eq!(lowered.generation.stop_strings, vec!["END", "STOP"]);
        assert_eq!(lowered.generation.stop_token_ids, vec![99]);
        assert!(lowered.generation.include_stop_token);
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
            json!({"messages": [{"role": "user", "content": "hi"}], "stop": ""}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "max_completion_tokens": 2}),
        ] {
            let err = engine
                .lower_request(&bad.to_string().into_bytes(), RequestId(3), false, None, 20)
                .err()
                .expect("invalid request should fail");
            assert_eq!(err.status, 400, "{bad} -> {err:?}");
            assert_eq!(err.code, "invalid_request_error");
        }
    }

    #[test]
    fn checkpoint_generation_config_defaults_and_bool_prompt_logprobs() {
        let dir = fixture_checkpoint(
            false,
            Some(
                r#"{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "eos_token_id": [151645, 151643]}"#,
            ),
        );
        let engine = ChatEngine::load(dir.path(), 0, &[]);
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "prompt_logprobs": true,
            "top_logprobs": 3
        });
        let lowered = engine
            .lower_request(&req.to_string().into_bytes(), RequestId(1), false, None, 20)
            .unwrap();
        assert_eq!(lowered.generation.sampling.temperature, 0.6);
        assert_eq!(lowered.generation.sampling.top_p, 0.95);
        assert_eq!(lowered.generation.sampling.top_k, 20);
        assert!(lowered.generation.sampling.return_logprobs);
        assert_eq!(lowered.generation.sampling.n_logprobs, 3);
        assert!(lowered.generation.sampling.return_prompt_logprobs);
        assert_eq!(lowered.generation.sampling.n_prompt_logprobs, 0);
        assert!(lowered.generation.stop_token_ids.contains(&151643));
    }

    #[test]
    fn vision_data_url_splices_qwen_vl_image_blocks_with_stable_digest() {
        let dir = fixture_checkpoint(true, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);

        // 672x448 -> 42x28 patches -> 21x14 = 294 merged tokens, 21 positions (matches test_vision_package_http.py).
        let img_url = png_data_url(672, 448);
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
        let r1 = engine
            .lower_request(&req.to_string().into_bytes(), RequestId(1), false, None, 20)
            .expect("lower vision request");
        assert_eq!(r1.generation.multimodal_inputs.images.len(), 1);
        let image = &r1.generation.multimodal_inputs.images[0];
        assert_eq!(image.num_positions, 21);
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
        let r2 = engine
            .lower_request(&req.to_string().into_bytes(), RequestId(2), false, None, 20)
            .expect("lower second vision request");
        assert_eq!(
            r1.generation.multimodal_inputs.images[0].digest,
            r2.generation.multimodal_inputs.images[0].digest
        );
    }

    #[test]
    fn build_outputs_formats_logprobs_reasoning_tool_calls_and_stop_reason() {
        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
        let tok = engine.tokenizer.as_ref().unwrap();

        let prompt_ids = tok
            .encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                false,
            )
            .unwrap();
        let gen_text = "<think>step</think>hello<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}\n</tool_call>";
        let gen_ids = tok.encode(gen_text, false).unwrap();

        let tools = vec![Tool::Function {
            function: Function {
                name: "get_weather".to_owned(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }),
                strict: None,
            },
        }];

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

        let outputs = engine.build_outputs(CompletedChat {
            prompt_ids: &prompt_ids,
            prompt_tail: None,
            tokens: &gen_ids,
            token_logprobs: &token_positions,
            prompt_logprobs: &prompt_positions,
            return_logprobs: true,
            return_prompt_logprobs: true,
            skip_special_tokens: true,
            include_stop_str_in_output: false,
            matched_stop: None,
            callable_tools: Some(&tools),
            reason: FinishReason::Stop,
            stop_reason: Some(StopReason::Token(151645)),
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 2,
            message: true,
            echo: None,
            tokens_by_id: false,
        });

        // Verify Prompt logprobs count matches positions `1..prompt_ids.len()`.
        match &outputs[0] {
            Output::Prompt {
                token_ids,
                logprobs: Some(lp),
                echo: None,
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
        let engine = ChatEngine::load(dir.path(), 128, &[]);

        // A completion of token identifiers takes no tokenizer.
        let direct = json!({
            "prompt": [1, 2, 3],
            "max_tokens": 8,
            "temperature": 0.0
        });
        let lowered = engine
            .lower_completion(
                &direct.to_string().into_bytes(),
                RequestId(1),
                false,
                None,
                20,
            )
            .expect("a token prompt works without tokenizer.json");
        assert_eq!(lowered[0].generation.prompt_token_ids, vec![1, 2, 3]);
        assert_eq!(lowered[0].generation.max_und_tokens, 8);

        // A text prompt and a conversation need the tokenizer.
        let text = json!({"prompt": "hi"});
        let err = engine
            .lower_completion(
                &text.to_string().into_bytes(),
                RequestId(2),
                false,
                None,
                20,
            )
            .err()
            .expect("a text prompt fails cleanly when tokenizer.json is absent");
        assert_eq!(err.status, 400);

        let msgs = json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        let err = engine
            .lower_request(
                &msgs.to_string().into_bytes(),
                RequestId(2),
                false,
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
        use super::super::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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
            },
        )
        .expect("instantiate HandlerHost");

        // 1. Non-streaming with `logprobs`, `top_logprobs`, and `prompt_logprobs`.
        let body = json!({
            "model": "qwen3-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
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
        let AcceptedFrame::Compute { key, request, .. } = host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        assert_eq!(key, "/v1/chat/completions");

        let lowered = engine
            .lower_request(body.as_bytes(), RequestId(1), false, None, 20)
            .unwrap();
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

        // Test stop-string truncation (`" wor"` excluded).
        let matched = engine
            .find_stop_string(&gen_ids, true, &[" wor".to_owned()])
            .expect("stop string matches");
        let outputs = engine.build_outputs(CompletedChat {
            prompt_ids,
            prompt_tail: None,
            tokens: &gen_ids,
            token_logprobs: &token_positions,
            prompt_logprobs: &prompt_positions,
            return_logprobs: true,
            return_prompt_logprobs: true,
            skip_special_tokens: true,
            include_stop_str_in_output: false,
            matched_stop: Some(&matched),
            callable_tools: None,
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 0,
            message: true,
            echo: None,
            tokens_by_id: false,
        });
        let http_resp = host.respond(&key, &request, &ended(outputs)).unwrap();
        let text = std::str::from_utf8(&http_resp).unwrap();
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
        let AcceptedFrame::Compute { key, request, .. } =
            host.accept(stream_req.as_bytes()).unwrap()
        else {
            panic!("expected streamed Compute frame");
        };
        assert!(request.is_streamed());
        let stream_outputs = engine.build_outputs(CompletedChat {
            prompt_ids,
            prompt_tail: None,
            tokens: &gen_ids,
            token_logprobs: &[],
            prompt_logprobs: &[],
            return_logprobs: false,
            return_prompt_logprobs: false,
            skip_special_tokens: true,
            include_stop_str_in_output: false,
            matched_stop: None,
            callable_tools: None,
            reason: FinishReason::Eos,
            stop_reason: None,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 0,
            message: true,
            echo: None,
            tokens_by_id: false,
        });
        let mut wire = host.respond(&key, &request, &[]).unwrap();
        wire.extend_from_slice(
            &host
                .respond(&key, &request, &ended(stream_outputs))
                .unwrap(),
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
        use super::super::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 131_072, &[]);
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
        let AcceptedFrame::Compute { key, request, .. } = host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        let lowered = engine
            .lower_completion(body.as_bytes(), RequestId(7), true, None, 20)
            .unwrap()
            .remove(0);
        let tail = engine.prompt_reasoning_tail(&lowered.generation.prompt_token_ids);
        let mut session = ChatFormatSession::new(key, request, &lowered, tail, 7, 1_000);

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
            },
        )
        .expect("instantiate HandlerHost")
    }

    /// `body` posted to `/v1/completions`: the handler's key and the request it accepted.
    fn accept_completion(
        host: &mut super::super::handlers::HandlerHost,
        body: &Value,
    ) -> (String, uniserve::request::Request) {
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
        engine.lower_completion(
            body.to_string().as_bytes(),
            RequestId(1),
            body["stream"].as_bool().unwrap_or(false),
            None,
            20,
        )
    }

    /// The session of the response to `choices`.
    fn completion_session(
        engine: &ChatEngine,
        key: String,
        request: uniserve::request::Request,
        choices: Vec<LoweredChatRequest>,
    ) -> ChatFormatSession {
        let request = request.accepted();
        let mut sessions = choices.iter().enumerate().map(|(index, lowered)| {
            let tail = engine.prompt_reasoning_tail(&lowered.generation.prompt_token_ids);
            ChatFormatSession::new(
                key.clone(),
                request.clone(),
                lowered,
                tail,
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
    /// computed as it is, each alone or as the single prompt of a list; `max_tokens` is 16 when
    /// the request leaves it out, the room `max_model_len` leaves when it states `null`, and at
    /// most that room.
    #[test]
    fn completion_prompts_lower_without_a_chat_template() {
        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
        let tok = engine.tokenizer.as_ref().unwrap();

        let text = lower_completion(&engine, &json!({"prompt": "hello world"})).unwrap();
        assert_eq!(text.len(), 1);
        assert_eq!(
            text[0].generation.prompt_token_ids,
            tok.encode("hello world", true).unwrap()
        );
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

        // The fixture's context is 1024 positions: a 1020-token prompt leaves room for 4.
        let long = lower_completion(
            &engine,
            &json!({"prompt": vec![5; 1020], "max_tokens": 100}),
        )
        .unwrap();
        assert_eq!(long[0].generation.max_und_tokens, 4);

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
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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
            (json!({"prompt": "hi", "stop": [""]}), "stop"),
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
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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

    /// A streamed completion's first event is its first tokens' chunk, the last chunk carries
    /// the finish with the last text, then the usage chunk and `[DONE]`.
    #[test]
    fn completion_stream_starts_with_the_first_tokens_and_ends_with_usage() {
        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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

    /// A streamed response of several choices states each step under its choice's index, as
    /// the steps come, and ends once the last choice finished.
    #[test]
    fn completion_stream_of_several_choices_interleaves_by_index() {
        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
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
}
