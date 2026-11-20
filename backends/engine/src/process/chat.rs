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
use uniserve::handler::{Failure, Logprob, Output, Stop, Usage};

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
}

/// Lowered chat request ready for scheduler admission, plus the metadata needed to decode its
/// emitted tokens, logprobs, stop strings, and structured reasoning/tool calls.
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
}

impl ChatFormatSession {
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
        let prompt_ids = if lowered.return_token_ids {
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
        }
    }
}

/// Result of applying a batch of timestamped scheduler events to a [`ChatFormatSession`].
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

        let stream = streamed || parsed.stream;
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

        // Validate `stop` strings.
        let stop_strings = parsed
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

        // Resolve `CachePolicy` from `cache_salt` and optional `cache` overrides.
        let mut cache = CachePolicy {
            isolation_key: storage::key::isolation(parsed.cache_salt.as_deref(), None),
            ..CachePolicy::default()
        };
        if let Some(cache_override) = &parsed.cache {
            if let Some(read) = cache_override.read {
                cache.read = read;
            }
            if let Some(write) = cache_override.write {
                cache.write = write;
            }
        }

        // Lower sampling parameters and validate ranges/limits.
        let sampling = self.lower_sampling(&parsed, stream, max_logprobs)?;
        // Prompt logprobs require scoring every prompt token, which a prefix-cache read skips.
        cache.read &= !sampling.prompt_logprobs_requested();

        // Render and tokenize prompt (messages, direct prompt, or direct prompt_token_ids).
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
        )? as usize;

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
        let mut stop_token_ids = parsed.stop_token_ids.unwrap_or_default();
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
            priority: parsed.priority.unwrap_or(0),
            cache,
            include_stop_token: parsed.include_stop_str_in_output,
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

        // Verify that tool schemas compile up front if tool calling is enabled.
        if let (Some(format), Some(tools)) = (self.tool_call_format(), callable_tools.as_deref()) {
            processing::output::tools::parser(format, tools)
                .map_err(|err| invalid_request(Some("tools"), err.report()))?;
        }

        Ok(LoweredChatRequest {
            generation,
            skip_special_tokens: parsed.skip_special_tokens,
            include_stop_str_in_output: parsed.include_stop_str_in_output,
            stop_strings,
            min_tokens,
            return_logprobs,
            return_prompt_logprobs,
            return_token_ids: parsed.return_token_ids,
            callable_tools,
        })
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
        let prompt_logprobs = completed.return_prompt_logprobs.then(|| {
            completed
                .prompt_logprobs
                .iter()
                .map(|pos| self.decode_candidates(&pos.entries))
                .collect::<Vec<_>>()
        });

        let mut outputs = vec![Output::Prompt {
            token_ids: completed.prompt_ids.to_vec(),
            logprobs: prompt_logprobs,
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
                .map(|candidates| self.decode_candidates(candidates))
                .collect::<Vec<_>>()
        });
        outputs.push(Output::Tokens {
            ids: completed.tokens.to_vec(),
            logprobs: token_logprobs,
            reasoning: has_reasoning,
        });

        // 5. Terminal finish reason, stop reason, tool call count, and token usage.
        let reason_str = if completed.matched_stop.is_some() {
            "stop"
        } else {
            match completed.reason {
                FinishReason::Completed | FinishReason::Eos | FinishReason::Stop => "stop",
                FinishReason::MaxTokens => "length",
                FinishReason::Cancelled | FinishReason::Aborted => "abort",
                FinishReason::Repetition => "repetition",
                FinishReason::CacheCapacity => "cache_capacity",
                FinishReason::Error => "error",
            }
        };
        let stop = match (completed.matched_stop, completed.stop_reason) {
            (Some((stop_str, _)), _) => Some(Stop::Text(stop_str.clone())),
            (None, Some(StopReason::Token(id))) => Some(Stop::Token(id)),
            (None, Some(StopReason::String(text))) => Some(Stop::Text(text)),
            (None, None) => None,
        };
        let completion_tokens = if completed.matched_stop.is_some() {
            completed.tokens.len()
        } else {
            completed.completion_tokens
        };
        outputs.push(Output::Finished {
            reason: reason_str.to_owned(),
            stop,
            tool_calls,
            usage: Usage {
                prompt_tokens: u32::try_from(completed.prompt_tokens).unwrap_or(u32::MAX),
                completion_tokens: u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                cached_tokens: completed.cached_tokens,
            },
        });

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

    fn lower_sampling(
        &self,
        parsed: &ChatBody,
        stream: bool,
        max_logprobs: u32,
    ) -> Result<SamplingParams, Failure> {
        // Parse `logit_bias` decimal token-ID keys.
        let mut logit_bias = Vec::new();
        if let Some(map) = &parsed.logit_bias {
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

        // Validate and resolve generated logprobs (`logprobs` and/or `top_logprobs`).
        let (return_logprobs, n_logprobs) = match (parsed.logprobs, parsed.top_logprobs) {
            (_, Some(count)) => {
                let n = parse_logprob_count(count, "top_logprobs", max_logprobs)?;
                (true, n)
            }
            (true, None) => (true, 0),
            (false, None) => (false, 0),
        };
        if return_logprobs && n_logprobs > max_logprobs {
            return Err(invalid_request(
                Some("top_logprobs"),
                format!(
                    "requested top_logprobs of {n_logprobs}, which is greater than max allowed: \
                     {max_logprobs}"
                ),
            ));
        }

        // Validate and resolve prompt logprobs (`bool` or `i32`).
        let (return_prompt_logprobs, n_prompt_logprobs) = match parsed.prompt_logprobs {
            None | Some(BoolOrInt::Bool(false)) => (false, 0),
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
        let mut bad_words_ids = parsed.bad_words_ids.clone().unwrap_or_default();
        if let Some(words) = &parsed.bad_words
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

        let seed = parsed
            .seed
            .map_or_else(next_random_seed, |seed| seed as u64);

        let sampling = SamplingParams {
            temperature: parsed
                .temperature
                .or(self.sampling_defaults.temperature)
                .unwrap_or(1.0),
            top_k: parsed.top_k.or(self.sampling_defaults.top_k).unwrap_or(0),
            top_p: parsed.top_p.or(self.sampling_defaults.top_p).unwrap_or(1.0),
            min_p: parsed.min_p.or(self.sampling_defaults.min_p).unwrap_or(0.0),
            typical_p: parsed.typical_p.unwrap_or(1.0),
            repetition_penalty: parsed
                .repetition_penalty
                .or(self.sampling_defaults.repetition_penalty)
                .unwrap_or(1.0),
            frequency_penalty: parsed.frequency_penalty.unwrap_or(0.0),
            presence_penalty: parsed.presence_penalty.unwrap_or(0.0),
            seed: Some(seed),
            ignore_eos: parsed.ignore_eos,
            min_tokens: parsed.min_tokens.unwrap_or(0) as usize,
            logit_bias,
            return_logprobs,
            n_logprobs,
            return_prompt_logprobs,
            n_prompt_logprobs,
            bad_words_ids,
            allowed_token_ids: parsed.allowed_token_ids.clone(),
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
        // 1. Direct `prompt_token_ids` bypasses template rendering and tokenization.
        if let Some(ids) = &parsed.prompt_token_ids
            && parsed.messages.is_none()
            && parsed.prompt.is_none()
        {
            if ids.is_empty() {
                return Err(invalid_request(
                    Some("prompt_token_ids"),
                    "prompt_token_ids must not be empty",
                ));
            }
            return Ok((ids.clone(), MultimodalInputs::default()));
        }

        // 2. Direct `prompt` string encodes via the checkpoint tokenizer without a chat template.
        if let Some(prompt) = &parsed.prompt
            && parsed.messages.is_none()
        {
            let tokenizer = self.require_tokenizer()?;
            let ids = tokenizer
                .encode(prompt, false)
                .map_err(|err| invalid_request(Some("prompt"), err))?;
            return Ok((ids, MultimodalInputs::default()));
        }

        // 3. Standard OpenAI `messages` chat conversation.
        let raw_messages = parsed.messages.as_ref().ok_or_else(|| {
            invalid_request(
                Some("messages"),
                "request must specify `messages`, `prompt`, or `prompt_token_ids`",
            )
        })?;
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

    fn decode_candidates(&self, entries: &[TokenLogprob]) -> Vec<Logprob> {
        entries
            .iter()
            .map(|entry| Logprob {
                token_id: entry.token_id,
                token: self.decode_single_token(entry.token_id),
                logprob: entry.logprob,
            })
            .collect()
    }

    fn parse_assistant_output(
        &self,
        prompt_ids: &[u32],
        decoded_text: &str,
        callable_tools: Option<&[Tool]>,
    ) -> Result<Vec<ParsedEvent>, String> {
        let format = self.tool_call_format();
        let tools = callable_tools.filter(|t| !t.is_empty() && format.is_some());

        if self.delimiters.is_none() && tools.is_none() {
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
        finished: bool,
    ) -> Result<Vec<ParsedEvent>, String> {
        let format = self.tool_call_format();
        let tools = callable_tools.filter(|t| !t.is_empty() && format.is_some());

        if self.delimiters.is_none() && tools.is_none() {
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

    /// Applies a batch of timestamped scheduler `events` to `session`, closing `Handler::respond`
    /// probe spans synchronously and formatting outbound wire bytes through `respond_fn`.
    ///
    /// Taking a callback instead of a pre-locked `&mut HandlerHost` lets tokenization, stop-string
    /// matching, and reasoning/tool parsing execute concurrently across worker threads while only
    /// serializing the short wasm `Handler::respond` call.
    pub(super) fn format_events<F>(
        &self,
        session: &mut ChatFormatSession,
        mut respond_fn: F,
        events: Vec<(u64, Event)>,
    ) -> Result<FormattedBatch, String>
    where
        F: FnMut(&str, &uniserve::request::Request, &[Output]) -> Result<Vec<u8>, String>,
    {
        let mut batch = FormattedBatch {
            response: Vec::new(),
            stop_matched: false,
            ack_tokens: None,
            finished: false,
            failed: false,
            samples: Vec::new(),
        };

        let mut respond = |session: &ChatFormatSession,
                           outputs: &[Output],
                           buf: &mut Vec<u8>|
         -> Result<(), String> {
            let bytes = respond_fn(&session.handler_key, &session.handler_request, outputs)?;
            buf.extend_from_slice(&bytes);
            Ok(())
        };

        type RespondFn<'a> =
            &'a mut dyn FnMut(&ChatFormatSession, &[Output], &mut Vec<u8>) -> Result<(), String>;
        let emit_prompt_once = |session: &mut ChatFormatSession,
                                respond: RespondFn<'_>,
                                buf: &mut Vec<u8>|
         -> Result<(), String> {
            if !session.prompt_emitted {
                session.prompt_emitted = true;
                // Take `prompt_ids` so a streamed session never re-serializes 128K prompt IDs
                // after the initial `Output::Prompt` chunk has been emitted.
                let token_ids = std::mem::take(&mut session.prompt_ids);
                respond(
                    session,
                    &[Output::Prompt {
                        token_ids,
                        logprobs: None,
                    }],
                    buf,
                )?;
            }
            Ok(())
        };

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
                    if session.streamed {
                        emit_prompt_once(session, &mut respond, &mut batch.response)?;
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
                        emit_prompt_once(session, &mut respond, &mut batch.response)?;
                        let safe = self.safe_streaming_text(session, false);
                        let (mut step_outputs, in_reasoning) =
                            self.diff_streaming_outputs(session, &safe, false)?;
                        let token_logprobs = session.return_logprobs.then(|| {
                            session.token_logprobs[logprob_start..]
                                .iter()
                                .map(|row| {
                                    let entries: Vec<TokenLogprob> =
                                        row.iter().map(TokenLogprob::from).collect();
                                    self.decode_candidates(&entries)
                                })
                                .collect()
                        });
                        step_outputs.push(Output::Tokens {
                            ids: run_tokens,
                            logprobs: token_logprobs,
                            reasoning: in_reasoning,
                        });
                        respond(session, &step_outputs, &mut batch.response)?;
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
                    let reason = reason.clone();
                    let is_error = reason == FinishReason::Error;
                    let stop_reason = stop_reason.clone();
                    let prompt_tokens = *prompt_tokens;
                    let completion_tokens = *completion_tokens;
                    let effective_completion = if session.matched_stop.is_some() {
                        session.tokens.len()
                    } else {
                        completion_tokens
                    };

                    if !is_error {
                        let admitted_at = session.admitted_at.unwrap_or(session.arrived_at);
                        let end_samples = close_respond_span(
                            session.probe_request_id,
                            session.priority,
                            session.arrived_at,
                            admitted_at,
                            session.emitted_at,
                            at_ns,
                            u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                            u32::try_from(effective_completion).unwrap_or(u32::MAX),
                            0,
                            Vec::new(),
                        );
                        batch.samples.extend(end_samples);
                    }

                    if session.streamed {
                        if reason == FinishReason::Error {
                            respond(
                                session,
                                &[Output::Failed(Failure {
                                    status: 500,
                                    code: "server_error".to_owned(),
                                    message: "engine execution failed".to_owned(),
                                    param: None,
                                })],
                                &mut batch.response,
                            )?;
                        } else {
                            emit_prompt_once(session, &mut respond, &mut batch.response)?;
                            let safe = self.safe_streaming_text(session, true);
                            let (mut final_outputs, _) =
                                self.diff_streaming_outputs(session, &safe, true)?;
                            let reason_str = if session.matched_stop.is_some() {
                                "stop"
                            } else {
                                match reason {
                                    FinishReason::Completed
                                    | FinishReason::Eos
                                    | FinishReason::Stop => "stop",
                                    FinishReason::MaxTokens => "length",
                                    FinishReason::Cancelled | FinishReason::Aborted => "abort",
                                    FinishReason::Repetition => "repetition",
                                    FinishReason::CacheCapacity => "cache_capacity",
                                    FinishReason::Error => "error",
                                }
                            };
                            let stop = match (session.matched_stop.as_ref(), stop_reason) {
                                (Some((stop_str, _)), _) => Some(Stop::Text(stop_str.clone())),
                                (None, Some(StopReason::Token(id))) => Some(Stop::Token(id)),
                                (None, Some(StopReason::String(text))) => Some(Stop::Text(text)),
                                (None, None) => None,
                            };
                            final_outputs.push(Output::Finished {
                                reason: reason_str.to_owned(),
                                stop,
                                tool_calls: u32::try_from(session.emitted_tools.len())
                                    .unwrap_or(u32::MAX),
                                usage: Usage {
                                    prompt_tokens: u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                                    completion_tokens: u32::try_from(effective_completion)
                                        .unwrap_or(u32::MAX),
                                    cached_tokens: session.cached_tokens,
                                },
                            });
                            respond(session, &final_outputs, &mut batch.response)?;
                        }
                    } else {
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
                        let outputs = self.build_outputs(CompletedChat {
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
                            reason,
                            stop_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens: session.cached_tokens,
                        });
                        respond(session, &outputs, &mut batch.response)?;
                    }
                    batch.finished = true;
                    batch.failed = is_error;
                }
                Event::Rejected { kind, message } => {
                    let (status, code) = match kind {
                        RejectionKind::Invalid => (400, "invalid_request_error"),
                        RejectionKind::Overloaded => (503, "server_overloaded"),
                    };
                    respond(
                        session,
                        &[Output::Failed(Failure {
                            status,
                            code: code.to_owned(),
                            message: message.clone(),
                            param: None,
                        })],
                        &mut batch.response,
                    )?;
                    batch.finished = true;
                    batch.failed = true;
                }
                Event::Error { message } => {
                    respond(
                        session,
                        &[Output::Failed(Failure {
                            status: 500,
                            code: "server_error".to_owned(),
                            message: message.clone(),
                            param: None,
                        })],
                        &mut batch.response,
                    )?;
                    batch.finished = true;
                    batch.failed = true;
                }
                _ => {}
            }
            i += 1;
        }
        Ok(batch)
    }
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

fn resolve_max_tokens(
    user_max_tokens: Option<u32>,
    default_max_tokens: Option<u32>,
    max_model_len: u32,
    prompt_len: u32,
) -> Result<u32, Failure> {
    let room = max_model_len
        .checked_sub(prompt_len)
        .filter(|&room| room > 0)
        .ok_or_else(|| {
            invalid_request(
                Some("messages"),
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

#[derive(Debug, Deserialize)]
struct ChatBody {
    messages: Option<Vec<RawMessage>>,
    prompt: Option<String>,
    prompt_token_ids: Option<Vec<u32>>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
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
    #[serde(default = "default_true")]
    skip_special_tokens: bool,
    #[serde(default)]
    logprobs: bool,
    top_logprobs: Option<i32>,
    prompt_logprobs: Option<BoolOrInt>,
    #[serde(default)]
    return_token_ids: bool,
    priority: Option<i32>,
    cache_salt: Option<String>,
    cache: Option<CacheOverride>,
    tools: Option<Vec<RawTool>>,
    tool_choice: Option<RawToolChoice>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    #[serde(default)]
    stream: bool,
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
        });

        // Verify Prompt logprobs count matches positions `1..prompt_ids.len()`.
        match &outputs[0] {
            Output::Prompt {
                token_ids,
                logprobs: Some(lp),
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
            Output::Tokens { ids, logprobs: Some(lp), reasoning: true }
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
    fn missing_tokenizer_allows_prompt_token_ids_and_refuses_messages() {
        let dir = tempdir().unwrap();
        let engine = ChatEngine::load(dir.path(), 128, &[]);

        let direct = json!({
            "prompt_token_ids": [1, 2, 3],
            "max_tokens": 8,
            "temperature": 0.0
        });
        let lowered = engine
            .lower_request(
                &direct.to_string().into_bytes(),
                RequestId(1),
                false,
                None,
                20,
            )
            .expect("prompt_token_ids works without tokenizer.json");
        assert_eq!(lowered.generation.prompt_token_ids, vec![1, 2, 3]);
        assert_eq!(lowered.generation.max_und_tokens, 8);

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

    #[test]
    fn outputs_round_trip_through_openai_wasm_handler_non_stream_and_stream() {
        use super::super::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

        let dir = fixture_checkpoint(false, None);
        let engine = ChatEngine::load(dir.path(), 0, &[]);
        let tok = engine.tokenizer.as_ref().unwrap();

        let mut host = HandlerHost::new(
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
        });
        let http_resp = host.respond(&key, &request, &outputs).unwrap();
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
        });
        let mut wire = host.respond(&key, &request, &[]).unwrap();
        wire.extend_from_slice(&host.respond(&key, &request, &stream_outputs).unwrap());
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
            "prompt_token_ids": large_ids,
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();
        assert!(body.len() > 150_000);
        let req_wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let AcceptedFrame::Compute { key, request, .. } = host.accept(req_wire.as_bytes()).unwrap()
        else {
            panic!("expected Compute frame");
        };
        let lowered = engine
            .lower_request(body.as_bytes(), RequestId(7), true, None, 20)
            .unwrap();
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
        // only one handler respond call is needed for the token run (plus one for Prompt).
        let gen_ids = tok.encode("hello world", false).unwrap();
        assert!(gen_ids.len() >= 2);
        let mut events: Vec<(u64, Event)> = vec![(
            2_000,
            Event::Scheduled {
                cached_tokens: 0,
                queued_at: 1_000.0,
                scheduled_at: 2_000.0,
            },
        )];
        for (idx, &id) in gen_ids.iter().enumerate() {
            events.push((3_000 + idx as u64, Event::TextToken { id, logprob: None }));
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
        // 1 call for Output::Prompt + 1 coalesced call for the entire token run.
        assert_eq!(respond_calls, 2);
        let wire_text = std::str::from_utf8(&formatted.response).unwrap();
        assert!(wire_text.contains("hello world"), "{wire_text}");
    }
}
