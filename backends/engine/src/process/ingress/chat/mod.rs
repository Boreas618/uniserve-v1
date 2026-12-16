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

mod format;
#[cfg(test)]
mod tests;
mod tokenizer;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hlse::handler::{Echo, Failure, Output};
use hlse::processor::{Messages, Prompt, PromptItem};
use hlse::request::{Generate, Prompt as RequestPrompt, TokenBound, Truncation};
use proto::request::{
    CachePolicy, FinishReason, GenerationLimits, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, MAX_REQUEST_EXTRAS, MAX_REQUEST_EXTRAS_BYTES, MultimodalInputs,
    PositionLogprobs, RequestId, SamplingParams, StopReason, TokenLogprob, validate_extras,
};
use serde::Deserialize;
use serde_json::Value;
use service::span::{self, Stage};

use self::format::{Ended, chars, finished_output};
use self::tokenizer::LoadedTokenizer;
use crate::package::processor::{Modules, Processors};

pub(super) use self::format::ChatFormatSession;
pub(crate) use self::tokenizer::load_vocab_index;

/// Monotonic counter used for request seeds and OpenAI tool-call identifiers (`call_...`).
static COUNTER: AtomicU64 = AtomicU64::new(1);

/// Checkpoint-bound chat preprocessor and output decoder cached on `EpochLoop`.
pub(in crate::process) struct ChatEngine {
    tokenizer: Option<LoadedTokenizer>,
    tokenizer_error: Option<String>,
    /// The model packages' processors of the checkpoint, by the generation that registers them.
    processors: Processors,
    /// Raw bytes of `generation_config.json` (empty when absent), exposed to protocol `Handler`s
    /// through `Checkpoint::generation_config`.
    generation_config: Vec<u8>,
    /// Configured or checkpoint-declared context length; `None` when neither `EngineConfig` nor
    /// `config.json` provides one (synthetic fixtures without text lowering).
    max_model_len: Option<u32>,
    /// The largest token identifier a prompt may state: the larger of the tokenizer's largest
    /// and the model's last embedding row (`vocab_size - 1`); `None` when the checkpoint states
    /// neither.
    max_token_id: Option<u32>,
    /// The side the tokenizer truncates a prompt from (`tokenizer_config.json`).
    truncation_side: Option<TruncationSide>,
}

/// Lowered chat or completion request ready for scheduler admission, plus the metadata needed to
/// decode its emitted tokens, logprobs, and structured reasoning/tool calls.
pub(crate) struct LoweredChatRequest {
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

impl ChatEngine {
    /// Raw bytes of `generation_config.json` (empty when absent) exposed to protocol `Handler`s.
    pub(super) fn generation_config(&self) -> &[u8] {
        &self.generation_config
    }
    /// The checkpoint's model processors, which lower video requests too
    /// (`process::video::lower`), and the longest prompt the deployment admits, if configured.
    pub(super) fn media(&self) -> (&Processors, Option<u32>) {
        (&self.processors, self.max_model_len)
    }

    fn require_max_model_len(&self) -> Result<u32, Failure> {
        self.max_model_len.ok_or_else(|| {
            invalid_request(
                None,
                "model context length (`max_model_len`) is not configured and could not be read \
                 from checkpoint config.json",
            )
        })
    }

    /// Validates that any processor registered in `(builtins, package)` for this checkpoint opens
    /// cleanly (used before installing a program swap).
    pub(in crate::process) fn check_processor(
        &self,
        builtins: &registry::Module,
        package: Option<&registry::Module>,
    ) -> Result<(), String> {
        self.processors.check(builtins, package)
    }

    /// Pre-warms the processor pool for `modules` with already-loaded `(builtins, package)`.
    pub(in crate::process) fn adopt_processor(
        &self,
        modules: &Modules,
        loaded: (registry::Module, Option<registry::Module>),
    ) {
        self.processors.adopt(modules, loaded);
    }

    /// Opens the processor `modules` register before a request names it ([`Processors::open`]):
    /// a start opens the one of the modules its predecessor serves, which the requests that
    /// predecessor drains to it name.
    ///
    /// # Errors
    ///
    /// A module that does not load here, or a processor that does not open.
    pub(in crate::process) fn open_processor(&self, modules: &Modules) -> Result<(), String> {
        self.processors.open(modules)
    }

    /// The chat engine of the deployment `config` states: the checkpoint its model reads
    /// (`ranks::read_checkpoint`, with the base release it continues and the weight adapter fused
    /// into it), whether it serves video, its context length and its chat options
    /// ([`Self::load`]). Every engine loads it before it starts serving, its tokenizer read once.
    ///
    /// # Errors
    ///
    /// A checkpoint that does not open, or a weight adapter its fusion refuses (one whose
    /// directory holds no contract of the student it is).
    pub(in crate::process) fn of(
        config: &proto::config::EngineConfig,
        store: std::sync::Arc<crate::stats::Store>,
        egress: std::sync::Arc<dyn registry::Egress>,
    ) -> anyhow::Result<Self> {
        let model = &config.model;
        let checkpoint = crate::process::topology::ranks::read_checkpoint(config)?;
        Ok(Self::load_with_store(
            &checkpoint,
            model.base.as_deref().map(Path::new),
            crate::process::ingress::video::serves(config),
            model.max_model_len,
            &config.chat,
            store,
            egress,
        ))
    }

    /// Loads the tokenizer, generation defaults and multimodal image processor of the checkpoint
    /// at `checkpoint_dir`, beside its model packages' processors, which open as their
    /// generations' requests arrive and read the components an export omits from `base`, the
    /// snapshot of the base release it continues.
    ///
    /// Checkpoints that serve only pre-tokenized `prompt_token_ids` requests may omit
    /// `tokenizer.json`; when `tokenizer.json` is present and unreadable, the load error is
    /// recorded and surfaced to text-tokenizing callers. A deployment that serves `video` lends
    /// its processors the checkpoint's vocabulary ([`Processors::new`]), and every processor
    /// renders and parses as the deployment's `chat` options state.
    #[cfg(test)]
    pub(super) fn load(
        checkpoint_dir: &Path,
        base: Option<&Path>,
        video: bool,
        configured_max_model_len: u32,
        chat: &hlse::processor::ChatOptions,
    ) -> Self {
        Self::load_with_store(
            &weights::Checkpoint::config_only(checkpoint_dir),
            base,
            video,
            configured_max_model_len,
            chat,
            std::sync::Arc::new(crate::stats::Store::new()),
            std::sync::Arc::new(registry::Unreachable),
        )
    }

    /// Loads the chat engine of `checkpoint`, the checkpoint the deployment's model reads: the
    /// tokenizer, generation defaults and configuration of its own directory, and its model
    /// packages' processors, which read its files as the model does ([`Processors::new`]).
    fn load_with_store(
        checkpoint: &weights::Checkpoint,
        base: Option<&Path>,
        video: bool,
        configured_max_model_len: u32,
        chat: &hlse::processor::ChatOptions,
        store: std::sync::Arc<crate::stats::Store>,
        egress: std::sync::Arc<dyn registry::Egress>,
    ) -> Self {
        let checkpoint_dir = checkpoint.root();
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
            Some(configured_max_model_len)
        } else {
            config_text.as_deref().and_then(read_context_length)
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
            processors: Processors::with_store(checkpoint, base, video, chat, store, egress),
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
    /// tokenization (none for 0), plus any validated opaque handler `extras`.
    ///
    /// # Errors
    ///
    /// The refusal of a request whose prompt does not fit the model, whose bound or sampling
    /// the workers cannot compute, or whose resources the deployment does not have, its `param`
    /// naming the field of [`Generate`] it concerns.
    pub(super) fn lower_with_extras(
        &self,
        modules: &Modules,
        generate: &Generate,
        extras: &[(String, String)],
        (request_id, trace): (RequestId, u64),
        (limits, fallback_max_logprobs): (Option<&GenerationLimits>, u32),
    ) -> Result<Vec<LoweredChatRequest>, Failure> {
        let extras = lower_extras(extras)?;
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
        let max_model_len = self.require_max_model_len()?;
        let max_logprobs = limits.map_or(fallback_max_logprobs, |l| l.max_logprobs);
        let sampling = self.lower_sampling(params, max_logprobs)?;
        let cache = cache_policy(generate, &sampling);

        let mut choices =
            Vec::with_capacity(generate.prompts.len().saturating_mul(params.n as usize));
        for prompt in &generate.prompts {
            let tokens = self.prompt_tokens(
                modules,
                prompt,
                generate,
                max_model_len,
                cache.isolation_key,
                trace,
            )?;

            // Compile any structured/tool-call decoding constraint into a byte-level CFG
            // (wrapping with the model's reasoning delimiters when chat reasoning is active).
            let mut prompt_sampling = sampling.clone();
            if let Some(constraint) = &params.constraint {
                prompt_sampling.grammar = Some(self.compile_constraint(
                    modules,
                    constraint,
                    tokens.tools.as_deref(),
                    tokens.reasoning,
                    tokens.message,
                )?);
            }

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
            let max_und_tokens =
                resolve_max_tokens(params.max_tokens, max_model_len, prompt_len, tokens.param)?
                    as usize;

            for sample in 0..params.n {
                // A stated seed seeds sample `j` with `seed + j`, as vLLM seeds the samples of
                // one prompt; each sample of a request that states none draws its own.
                let mut sampling = prompt_sampling.clone();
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
                        extras: extras.clone(),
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
        max_model_len: u32,
        isolation_key: Option<u64>,
        trace: u64,
    ) -> Result<PromptTokens, Failure> {
        let params = &generate.params;
        let (token_ids, text) = match prompt {
            RequestPrompt::Chat(messages) => {
                let (token_ids, multimodal_inputs, reasoning) =
                    self.build_prompt(modules, messages, isolation_key, trace)?;
                let orig_len = token_ids.len();
                let token_ids = if params.truncate_prompt_tokens.is_some() {
                    let truncated = truncate_prompt(
                        token_ids,
                        params.truncate_prompt_tokens,
                        params.truncation_side,
                        self.truncation_side,
                        max_model_len,
                    )?;
                    if !multimodal_inputs.images.is_empty() && truncated.len() < orig_len {
                        return Err(invalid_request(
                            Some("truncate_prompt_tokens"),
                            "truncate_prompt_tokens cannot truncate multimodal prompts containing \
                             images",
                        ));
                    }
                    if truncated.is_empty() {
                        return Err(invalid_request(
                            Some("messages"),
                            "truncated chat prompt is empty",
                        ));
                    }
                    truncated
                } else {
                    token_ids
                };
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
            max_model_len,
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
            extras,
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
            extras,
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

    /// Builds the ordered `hlse::handler::Output` list for a completed generation request:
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
        let mut has_visible = false;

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
                    has_visible = true;
                    outputs.push(Output::Text(message.content));
                }
                for (name, arguments) in message.tool_calls {
                    has_visible = true;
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
        // When a chat completion has both reasoning and visible content/tool calls, split the
        // reasoning prefix from the visible tail so `include_reasoning=false` keeps the visible
        // tokens and logprobs intact instead of dropping all generated tokens.
        let token_logprobs = completed.return_logprobs.then(|| {
            completed
                .token_logprobs
                .iter()
                .map(|candidates| self.decode_candidates(candidates, by_id))
                .collect::<Vec<_>>()
        });
        let reasoning_split = if has_reasoning && has_visible {
            self.find_reasoning_end_token(
                completed.modules.or(fallback),
                completed.tokens,
                completed.skip_special_tokens,
                completed.delimiters,
            )
        } else {
            None
        };
        if let Some(split_at) = reasoning_split
            && split_at > 0
            && split_at < completed.tokens.len()
        {
            let (reasoning_lp, visible_lp) = match token_logprobs {
                Some(mut all) => {
                    let tail = if split_at < all.len() {
                        all.split_off(split_at)
                    } else {
                        Vec::new()
                    };
                    (Some(all), Some(tail))
                }
                None => (None, None),
            };
            let reasoning_chars = reasoning_lp.as_ref().map_or(0, |rows| {
                let names: Vec<String> = rows
                    .iter()
                    .filter_map(|row| row.first().map(|c| c.token.clone()))
                    .collect();
                chars(&names)
            });
            outputs.push(Output::Tokens {
                ids: completed.tokens[..split_at].to_vec(),
                logprobs: reasoning_lp,
                reasoning: true,
                offset,
            });
            outputs.push(Output::Tokens {
                ids: completed.tokens[split_at..].to_vec(),
                logprobs: visible_lp,
                reasoning: false,
                offset: offset.saturating_add(reasoning_chars),
            });
        } else {
            outputs.push(Output::Tokens {
                ids: completed.tokens.to_vec(),
                logprobs: token_logprobs,
                reasoning: has_reasoning && !has_visible,
                offset,
            });
        }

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
        params: &hlse::request::SamplingParams,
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

        let stop_token_ids = self.vocabulary_ids(&params.stop_token_ids, "stop_token_ids")?;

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
            stop_token_ids,
            include_stop_str_in_output: params.include_stop_str_in_output,
            ..SamplingParams::default()
        };

        sampling
            .validate()
            .map_err(|err| invalid_request(None, err.to_string()))?;
        Ok(sampling)
    }

    /// Compiles a request [`hlse::request::Constraint`] into a serialized byte-level
    /// [`crate::grammar::Grammar`] ready for `proto::request::SamplingParams::grammar`.
    fn compile_constraint(
        &self,
        modules: &Modules,
        constraint: &hlse::request::Constraint,
        tools_json: Option<&str>,
        starts_in_reasoning: bool,
        is_chat_message: bool,
    ) -> Result<Vec<u8>, Failure> {
        use hlse::request::Constraint;

        let formats = if is_chat_message {
            self.processors
                .formats(modules)
                .map_err(|err| invalid_request(None, err))?
        } else {
            None
        };

        let (param, base_grammar) = match constraint {
            Constraint::JsonObject => (
                "response_format",
                crate::grammar::compile_json_object()
                    .map_err(|e| invalid_request(Some("response_format"), e.to_string()))?,
            ),
            Constraint::JsonSchema(raw) => {
                let schema: Value = serde_json::from_str(raw).map_err(|e| {
                    invalid_request(
                        Some("response_format"),
                        format!("invalid JSON Schema document: {e}"),
                    )
                })?;
                (
                    "response_format",
                    crate::grammar::compile_json_schema(&schema)
                        .map_err(|e| invalid_request(Some("response_format"), e.to_string()))?,
                )
            }
            Constraint::Regex(pattern) => (
                "structured_outputs",
                crate::grammar::compile_regex(pattern)
                    .map_err(|e| invalid_request(Some("structured_outputs"), e.to_string()))?,
            ),
            Constraint::Choice(choices) => (
                "structured_outputs",
                crate::grammar::compile_choice(choices)
                    .map_err(|e| invalid_request(Some("structured_outputs"), e.to_string()))?,
            ),
            Constraint::ToolCall { name, parallel } => {
                let raw_tools = tools_json.ok_or_else(|| {
                    invalid_request(
                        Some("tool_choice"),
                        "`tool_choice` constraint requires non-empty `tools`",
                    )
                })?;
                let tools = crate::grammar::parse_tools_json(raw_tools)
                    .map_err(|e| invalid_request(Some("tools"), e.to_string()))?;
                let fmt_name = formats
                    .as_ref()
                    .and_then(|f| f.tool_calls.as_deref())
                    .ok_or_else(|| {
                        invalid_request(
                            Some("tool_choice"),
                            "this model declares no tool call format for constrained tool calling",
                        )
                    })?;
                let format =
                    crate::grammar::ToolCallFormat::from_name(fmt_name).ok_or_else(|| {
                        invalid_request(
                            Some("tool_choice"),
                            format!("unsupported tool call format `{fmt_name}`"),
                        )
                    })?;
                let choice = match name {
                    Some(name) => crate::grammar::ToolChoiceConstraint::Named {
                        name: name.clone(),
                        parallel: *parallel,
                    },
                    None => crate::grammar::ToolChoiceConstraint::Required {
                        parallel: *parallel,
                    },
                };
                (
                    "tool_choice",
                    crate::grammar::compile_tool_call(format, &tools, &choice)
                        .map_err(|e| invalid_request(Some("tool_choice"), e.to_string()))?,
                )
            }
        };

        let grammar = if let Some((open, close)) = formats.and_then(|f| f.reasoning)
            && is_chat_message
        {
            base_grammar
                .with_reasoning_prefix(&open, &close, starts_in_reasoning)
                .map_err(|e| invalid_request(Some(param), e.to_string()))?
        } else {
            base_grammar
        };

        rmp_serde::to_vec(&grammar).map_err(|err| {
            invalid_request(
                Some(param),
                format!("failed to serialize compiled grammar: {err}"),
            )
        })
    }

    /// Finds the first token index immediately after the model's reasoning closing delimiter
    /// using binary search in `O(log N)` decodes, so non-streaming `build_outputs` can tag
    /// reasoning and visible tokens separately.
    fn find_reasoning_end_token(
        &self,
        modules: Option<&Modules>,
        tokens: &[u32],
        skip_special_tokens: bool,
        delimiters: &[u32],
    ) -> Option<usize> {
        let close = modules
            .and_then(|m| self.processors.formats(m).ok().flatten())
            .and_then(|f| f.reasoning.map(|(_, close)| close))
            .unwrap_or_else(|| "</think>".to_owned());
        if close.is_empty() || tokens.is_empty() {
            return None;
        }
        let full = self.decode_tokens(tokens, skip_special_tokens, delimiters);
        if !full.contains(&close) {
            return None;
        }
        let mut lo = 1usize;
        let mut hi = tokens.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let prefix = self.decode_tokens(&tokens[..mid], skip_special_tokens, delimiters);
            if prefix.contains(&close) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    }

    /// Builds a [`crate::grammar::VocabIndex`] byte trie from the loaded tokenizer when present.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn vocab_index(
        &self,
        eos_token_ids: &[u32],
        kept_delimiters: &[u32],
    ) -> Option<crate::grammar::VocabIndex> {
        self.tokenizer
            .as_ref()
            .map(|tok| tok.vocab_index(eos_token_ids, kept_delimiters))
    }

    /// The prompt of the conversation `messages`, which the processor of the generation
    /// `modules` renders: its tokens, the image blocks spliced at each image input's placeholder,
    /// and whether the completion begins inside the message's reasoning.
    ///
    /// Each piece of the prompt is tokenized on its own ([`PromptItem`]): markup with the tokenizer's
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
                PromptItem::Markup(text) => text,
                PromptItem::Text(text) => {
                    prompt_token_ids.extend(tokenize(&|| tokenizer.encode_text(&text))?);
                    continue;
                }
                PromptItem::Special(text) => {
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

/// Validates and lowers handler-provided opaque `(key, value)` pairs into a bounded
/// [`BTreeMap`], preserving first-entry lookup semantics ([`hlse::request::Request::extra`]).
fn lower_extras(entries: &[(String, String)]) -> Result<BTreeMap<String, String>, Failure> {
    if entries.len() > MAX_REQUEST_EXTRAS {
        return Err(invalid_request(
            Some("extras"),
            format!(
                "request extras have {} entries, exceeding maximum of {MAX_REQUEST_EXTRAS}",
                entries.len()
            ),
        ));
    }
    let raw_bytes = entries.iter().fold(0usize, |acc, (k, v)| {
        acc.saturating_add(k.len()).saturating_add(v.len())
    });
    if raw_bytes > MAX_REQUEST_EXTRAS_BYTES {
        return Err(invalid_request(
            Some("extras"),
            format!(
                "request extras total {raw_bytes} bytes, exceeding maximum of \
                 {MAX_REQUEST_EXTRAS_BYTES} bytes"
            ),
        ));
    }
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.entry(key.clone()).or_insert_with(|| value.clone());
    }
    validate_extras(&map).map_err(|err| invalid_request(Some("extras"), err.to_string()))?;
    Ok(map)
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
        TokenBound::Remaining { cap } => Ok(cap.map_or(room, |cap| cap.min(room))),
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

/// The checkpoint's configuration, which states the model's context and vocabulary.
const CONFIG: &str = "config.json";

/// The tokenizer's metadata beside its definition (`tokenizer.json`).
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

/// The generation defaults a checkpoint may publish.
const GENERATION_CONFIG: &str = "generation_config.json";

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
    extras: BTreeMap<String, String>,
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
    side: Option<hlse::request::TruncationSide>,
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
        Some(side) => side == hlse::request::TruncationSide::Left,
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
mod extras_tests {
    use super::*;

    #[test]
    fn lower_with_extras_propagates_opaque_extras_and_enforces_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ChatEngine::load(dir.path(), None, false, 128, &Default::default());
        let modules = Modules::of(&proto::config::Package::default(), None);
        let generate = Generate::new(
            vec![RequestPrompt::Tokens(vec![1, 2, 3])],
            hlse::request::SamplingParams::default(),
        );

        // Custom handler attaches opaque metadata via `Request::with_extra`.
        let req = hlse::request::Request::generate(generate.clone())
            .with_extra("tenant_tier", "gold")
            .with_extra("route_group", "1");
        let lowered = engine
            .lower_with_extras(
                &modules,
                &generate,
                req.extras(),
                (RequestId(7), 0),
                (None, 20),
            )
            .expect("valid extras lower cleanly");
        assert_eq!(lowered.len(), 1);
        assert_eq!(
            lowered[0]
                .generation
                .extras
                .get("tenant_tier")
                .map(String::as_str),
            Some("gold")
        );
        assert_eq!(
            lowered[0]
                .generation
                .extras
                .get("route_group")
                .map(String::as_str),
            Some("1")
        );

        // Exactly 32 entries is accepted; 33 entries is refused with HTTP 400.
        let at_entry_limit: Vec<(String, String)> = (0..MAX_REQUEST_EXTRAS)
            .map(|i| (format!("k{i:02}"), "v".to_owned()))
            .collect();
        assert!(
            engine
                .lower_with_extras(
                    &modules,
                    &generate,
                    &at_entry_limit,
                    (RequestId(8), 0),
                    (None, 20),
                )
                .is_ok()
        );
        let mut too_many = at_entry_limit;
        too_many.push(("overflow".to_owned(), "v".to_owned()));
        let err = engine
            .lower_with_extras(
                &modules,
                &generate,
                &too_many,
                (RequestId(9), 0),
                (None, 20),
            )
            .err()
            .expect("33 entries must be refused");
        assert_eq!(err.status, 400);
        assert_eq!(err.code, "invalid_request_error");
        assert_eq!(err.param.as_deref(), Some("extras"));

        // Exactly 4096 bytes is accepted; 4097 bytes is refused with HTTP 400.
        let at_byte_limit = vec![(
            "blob".to_owned(),
            "x".repeat(MAX_REQUEST_EXTRAS_BYTES - "blob".len()),
        )];
        assert!(
            engine
                .lower_with_extras(
                    &modules,
                    &generate,
                    &at_byte_limit,
                    (RequestId(10), 0),
                    (None, 20),
                )
                .is_ok()
        );
        let too_large = vec![(
            "blob".to_owned(),
            "x".repeat(MAX_REQUEST_EXTRAS_BYTES - "blob".len() + 1),
        )];
        let err = engine
            .lower_with_extras(
                &modules,
                &generate,
                &too_large,
                (RequestId(11), 0),
                (None, 20),
            )
            .err()
            .expect("4097 bytes must be refused");
        assert_eq!(err.status, 400);
        assert_eq!(err.code, "invalid_request_error");
        assert_eq!(err.param.as_deref(), Some("extras"));
    }
}
