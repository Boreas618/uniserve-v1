//! OpenAI's chat completion and completion request schemas, translated into the base's typed
//! generation request ([`Generate`]).
//!
//! What a field means in OpenAI's (and vLLM's) schema is decided here: its name and type, the
//! options this server does not compute, the fields that exclude each other, and the protocol's
//! own defaults. What needs the model or the deployment (tokenizing, rendering a conversation,
//! the context and vocabulary bounds, the candidates the workers compute) is the base's, which
//! answers a request it refuses through `respond`.

use std::collections::HashMap;

use evoserve::handler::Failure;
use evoserve::processor::Messages;
use evoserve::request::{Generate, Prompt, SamplingParams, TokenBound, Truncation, TruncationSide};
use serde::Deserialize;
use serde_json::{Map, Value};

/// The most prompts a completion request lists, vLLM's `VLLM_MAX_COMPLETION_PROMPTS` default.
const MAX_COMPLETION_PROMPTS: usize = 1024;

/// A request this endpoint refuses, naming the field `param`.
pub(crate) fn invalid_request(param: Option<&str>, message: impl Into<String>) -> Failure {
    Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message: message.into(),
        param: param.map(str::to_owned),
    }
}

/// The fields chat and completion requests share: sampling, how the response names and lists
/// tokens, and how the request is scheduled and cached.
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
    skip_special_tokens: Option<bool>,
    return_token_ids: Option<bool>,
    return_tokens_as_token_ids: Option<bool>,
    priority: Option<i32>,
    cache_salt: Option<String>,
    cache: Option<CacheOverride>,
    stream: Option<bool>,
}

/// The cache directives a request states beside `cache_salt`.
#[derive(Debug, Deserialize)]
struct CacheOverride {
    read: Option<bool>,
    write: Option<bool>,
}

/// A chat completion request's fields.
#[derive(Debug, Deserialize)]
struct ChatBody {
    /// The conversation as the client sent it, which the model's processor reads.
    messages: Option<Vec<Value>>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    /// The checkpoint's `generation_config.json` `max_new_tokens`, which this endpoint states
    /// for a request whose client states neither `max_tokens` nor `max_completion_tokens`
    /// (`merge_generation_defaults`): it caps the room the context leaves rather than ask for it.
    max_new_tokens: Option<u32>,
    #[serde(default)]
    logprobs: bool,
    top_logprobs: Option<i32>,
    prompt_logprobs: Option<BoolOrInt>,
    /// The tools as the client sent them, which the model's processor reads.
    tools: Option<Vec<Value>>,
    tool_choice: Option<RawToolChoice>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    #[serde(flatten)]
    fields: SamplingFields,
}

/// A completion request's fields, as vLLM's `CompletionRequest` names them.
#[derive(Debug, Deserialize)]
struct CompletionBody {
    prompt: Option<RawPrompt>,
    echo: Option<bool>,
    /// `None` when the request states `null`: the completion takes the room the context leaves.
    /// A request that leaves the field out states OpenAI's default
    /// (`state_completion_max_tokens`).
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

/// A completion's `stream_options`: whether a usage chunk ends the stream (read by the endpoint
/// that writes it), and usage in every chunk.
#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
    continuous_usage_stats: Option<bool>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
enum BoolOrInt {
    Bool(bool),
    Int(i32),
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

/// The generation the chat completion request `body` asks for: its conversation, rendered by
/// the model's processor with the tools the model may call, sampled once.
///
/// # Errors
///
/// A body that is not a chat completion request, or states what this server does not compute.
pub(crate) fn chat(body: &Value) -> Result<Generate, Failure> {
    let parsed: ChatBody = serde_json::from_value(body.clone()).map_err(|err| {
        invalid_request(None, format!("invalid chat completion request JSON: {err}"))
    })?;
    parsed.into_generate()
}

/// The generation the completion request `body` asks for: each prompt, as text the tokenizer
/// encodes without a chat template or as token identifiers, sampled `n` times.
///
/// # Errors
///
/// A body that is not a completion request, or states what this server does not compute.
pub(crate) fn completion(body: &Value) -> Result<Generate, Failure> {
    let parsed: CompletionBody = serde_json::from_value(body.clone())
        .map_err(|err| invalid_request(None, format!("invalid completion request JSON: {err}")))?;
    parsed.into_generate()
}

impl ChatBody {
    fn into_generate(self) -> Result<Generate, Failure> {
        let stream = self.fields.stream.unwrap_or(false);

        let messages = self
            .messages
            .as_ref()
            .ok_or_else(|| invalid_request(Some("messages"), "request must specify `messages`"))?;
        if messages.is_empty() {
            return Err(invalid_request(
                Some("messages"),
                "chat request must contain at least one message",
            ));
        }
        let tools = self.callable_tools()?;

        // `max_tokens` and `max_completion_tokens` name one bound; neither states the checkpoint's
        // default, which the room the context leaves caps.
        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err(invalid_request(
                Some("max_completion_tokens"),
                "cannot specify both `max_tokens` and `max_completion_tokens`",
            ));
        }
        let max_tokens = match (self.max_completion_tokens, self.max_tokens) {
            (Some(0), _) => {
                return Err(invalid_request(
                    Some("max_completion_tokens"),
                    "max_tokens must be at least 1",
                ));
            }
            (None, Some(0)) => {
                return Err(invalid_request(
                    Some("max_tokens"),
                    "max_tokens must be at least 1",
                ));
            }
            (Some(tokens), _) | (None, Some(tokens)) => TokenBound::Stated(tokens),
            (None, None) => TokenBound::Room {
                cap: self.max_new_tokens.filter(|&tokens| tokens > 0),
            },
        };

        // Generated logprobs: `top_logprobs` names the candidate count, and `logprobs` alone lists
        // the sampled token.
        let logprobs = match (self.logprobs, self.top_logprobs) {
            (_, Some(count)) => Some(candidates(count, "top_logprobs")?),
            (true, None) => Some(0),
            (false, None) => None,
        };
        let prompt_logprobs = prompt_candidates(self.prompt_logprobs, stream)?;

        let mut params = sampling(&self.fields)?;
        params.max_tokens = max_tokens;
        params.logprobs = logprobs;
        params.prompt_logprobs = prompt_logprobs;

        // The conversation as the processor renders it: the messages as the client sent them, the
        // callable tools, the template arguments and reasoning effort, and how the prompt ends.
        let mut conversation = serde_json::json!({
            "messages": messages,
            "chat_template_kwargs": self.chat_template_kwargs,
            "reasoning_effort": self.reasoning_effort,
            "add_generation_prompt": self.add_generation_prompt,
            "continue_final_message": self.continue_final_message,
        });
        if let Some(tools) = tools {
            conversation["tools"] = Value::Array(tools);
        }
        let prompt = Prompt::Chat(Messages::new(conversation.to_string().into_bytes()));

        Ok(generation(vec![prompt], params, &self.fields, false))
    }

    /// The tools the model of this chat request may call, as the request states them: none
    /// when `tool_choice` is `none` or the request states none. A choice that needs constrained
    /// decoding is refused.
    fn callable_tools(&self) -> Result<Option<Vec<Value>>, Failure> {
        let auto = match &self.tool_choice {
            Some(RawToolChoice::Mode(mode)) => match mode.as_str() {
                "auto" => true,
                "none" => return Ok(None),
                "required" => {
                    return Err(invalid_request(
                        Some("tool_choice"),
                        "tool_choice `required` is not served: it needs constrained decoding, \
                         which this server does not provide. Use `auto` or `none`.",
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
                        "tool_choice the function `{}` is not served: it needs constrained \
                         decoding, which this server does not provide. Use `auto` or `none`.",
                        function.name
                    ),
                ));
            }
            None => false,
        };

        let tools = self.tools.clone().filter(|list| !list.is_empty());
        if auto && tools.is_none() {
            return Err(invalid_request(
                Some("tool_choice"),
                "`tool_choice` requires non-empty `tools`",
            ));
        }
        Ok(tools)
    }
}

impl CompletionBody {
    fn into_generate(self) -> Result<Generate, Failure> {
        let stream = self.fields.stream.unwrap_or(false);
        let echo = self.echo.unwrap_or(false);
        self.refuse_unserved(stream)?;

        // A stated `max_tokens` must fit the context with the prompt; `null`, the completion takes
        // the room the context leaves. 0 only for an echo of the prompt alone, which computes one
        // token and responds with none of it.
        let max_tokens = match self.max_tokens {
            None => TokenBound::Room { cap: None },
            Some(count) if count < 0 => {
                return Err(invalid_request(
                    Some("max_tokens"),
                    format!("max_tokens must be at least 1, got {count}."),
                ));
            }
            Some(0) if !echo => {
                return Err(invalid_request(
                    Some("max_tokens"),
                    "max_tokens must be at least 1, got 0.",
                ));
            }
            Some(count) => TokenBound::Stated(u32::try_from(count).unwrap_or(u32::MAX).max(1)),
        };

        // `logprobs` lists that many candidates beside each sampled token; an echo scores the
        // prompt's positions with as many, unless `prompt_logprobs` names its own count.
        let logprobs = self
            .logprobs
            .map(|count| candidates(count, "logprobs"))
            .transpose()?;
        let prompt_logprobs = match self.prompt_logprobs {
            Some(count) => prompt_candidates(Some(BoolOrInt::Int(count)), stream)?,
            None if echo => logprobs,
            None => None,
        };

        let samples = match self.n {
            None => 1,
            Some(n) if n >= 1 => u32::try_from(n)
                .map_err(|_| invalid_request(Some("n"), format!("n of {n} is too large")))?,
            Some(n) => {
                return Err(invalid_request(
                    Some("n"),
                    format!("n must be at least 1, got {n}."),
                ));
            }
        };

        let truncate_prompt_tokens = match self.truncate_prompt_tokens {
            None => None,
            Some(-1) => Some(Truncation::Context),
            Some(limit) if limit < -1 => {
                return Err(invalid_request(
                    Some("truncate_prompt_tokens"),
                    "truncate_prompt_tokens must be -1 or non-negative",
                ));
            }
            Some(limit) => Some(Truncation::Tokens(u32::try_from(limit).unwrap_or(u32::MAX))),
        };
        let truncation_side = match self.truncation_side.as_deref() {
            None => None,
            Some("left") => Some(TruncationSide::Left),
            Some("right") => Some(TruncationSide::Right),
            Some(_) => {
                return Err(invalid_request(
                    Some("truncation_side"),
                    "`truncation_side` must be either 'left' or 'right'.",
                ));
            }
        };

        let mut params = sampling(&self.fields)?;
        params.n = samples;
        params.max_tokens = max_tokens;
        params.logprobs = logprobs;
        params.prompt_logprobs = prompt_logprobs;
        params.truncate_prompt_tokens = truncate_prompt_tokens;
        params.truncation_side = truncation_side;

        let prompts = self.prompts()?;
        Ok(generation(prompts, params, &self.fields, echo))
    }
}

/// The generation of `prompts` under `params` with what `fields` state of its response and its
/// scheduling and cache.
fn generation(
    prompts: Vec<Prompt>,
    params: SamplingParams,
    fields: &SamplingFields,
    echo: bool,
) -> Generate {
    let cache = fields.cache.as_ref();
    Generate {
        echo,
        return_token_ids: fields.return_token_ids.unwrap_or(false),
        return_tokens_as_token_ids: fields.return_tokens_as_token_ids.unwrap_or(false),
        priority: fields.priority.unwrap_or(0),
        cache_salt: fields.cache_salt.clone(),
        cache_read: cache.and_then(|cache| cache.read),
        cache_write: cache.and_then(|cache| cache.write),
        ..Generate::new(prompts, params)
    }
}

/// The sampling parameters `fields` state, over vLLM's defaults.
fn sampling(fields: &SamplingFields) -> Result<SamplingParams, Failure> {
    // `logit_bias` keys are decimal token identifiers.
    let mut logit_bias = Vec::new();
    if let Some(map) = &fields.logit_bias {
        for (key, &value) in map {
            let token = key.parse::<u32>().map_err(|_| {
                invalid_request(
                    Some("logit_bias"),
                    format!(
                        "Invalid key in 'logit_bias': '{key}' is not a valid token ID. Token IDs \
                         must be non-negative integers."
                    ),
                )
            })?;
            logit_bias.push((token, value));
        }
        logit_bias.sort_by_key(|(token, _)| *token);
    }

    let top_k = SamplingParams::top_k_of(fields.top_k)
        .map_err(|message| invalid_request(Some("top_k"), message))?;

    let defaults = SamplingParams::default();
    Ok(SamplingParams {
        min_tokens: fields.min_tokens.unwrap_or(0),
        temperature: fields.temperature.unwrap_or(defaults.temperature),
        top_p: fields.top_p.unwrap_or(defaults.top_p),
        top_k,
        min_p: fields.min_p.unwrap_or(defaults.min_p),
        typical_p: fields.typical_p.unwrap_or(defaults.typical_p),
        repetition_penalty: fields
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty),
        frequency_penalty: fields
            .frequency_penalty
            .unwrap_or(defaults.frequency_penalty),
        presence_penalty: fields.presence_penalty.unwrap_or(defaults.presence_penalty),
        // A seed is an integer of 64 bits, its sign reinterpreted as vLLM's numpy seeding does.
        seed: fields.seed.map(|seed| seed as u64),
        ignore_eos: fields.ignore_eos,
        logit_bias,
        bad_words: fields.bad_words.clone().unwrap_or_default(),
        bad_words_ids: fields.bad_words_ids.clone().unwrap_or_default(),
        allowed_token_ids: fields.allowed_token_ids.clone(),
        skip_special_tokens: fields
            .skip_special_tokens
            .unwrap_or(defaults.skip_special_tokens),
        ..defaults
    })
}

/// The candidate count `count` of the field `param`: -1 asks for every candidate of the
/// vocabulary (`u32::MAX`), which the base refuses past what its workers compute.
fn candidates(count: i32, param: &str) -> Result<u32, Failure> {
    match count {
        -1 => Ok(u32::MAX),
        count => u32::try_from(count).map_err(|_| {
            invalid_request(
                Some(param),
                format!("{param} must be a non-negative value or -1"),
            )
        }),
    }
}

/// The prompt candidates `prompt_logprobs` asks for (`true` the scored token alone, a count, or
/// -1 for every candidate); a streamed response lists none, and refuses a request for them.
fn prompt_candidates(stated: Option<BoolOrInt>, stream: bool) -> Result<Option<u32>, Failure> {
    let unavailable = || {
        invalid_request(
            Some("prompt_logprobs"),
            "prompt_logprobs are not available when stream=true.",
        )
    };
    match stated {
        None | Some(BoolOrInt::Bool(false)) => Ok(None),
        Some(BoolOrInt::Bool(true)) if stream => Err(unavailable()),
        Some(BoolOrInt::Bool(true)) => Ok(Some(0)),
        Some(BoolOrInt::Int(count)) if count < -1 => Err(invalid_request(
            Some("prompt_logprobs"),
            "prompt_logprobs must be a non-negative value or -1.",
        )),
        // Streamed `prompt_logprobs: 0` is accepted and dropped, as vLLM drops it.
        Some(BoolOrInt::Int(0)) if stream => Ok(None),
        Some(BoolOrInt::Int(_)) if stream => Err(unavailable()),
        Some(BoolOrInt::Int(count)) => candidates(count, "prompt_logprobs").map(Some),
    }
}

impl CompletionBody {
    /// The request's prompts: its text or token identifiers, or each of a list, at most
    /// [`MAX_COMPLETION_PROMPTS`] of them.
    ///
    /// # Errors
    ///
    /// A request that states no prompt, an empty prompt, a negative token identifier, or more
    /// prompts than the limit.
    fn prompts(&self) -> Result<Vec<Prompt>, Failure> {
        let missing = || {
            invalid_request(
                Some("prompt"),
                "Either prompt or prompt_embeds must be provided and non-empty.",
            )
        };
        let add_special_tokens = self.add_special_tokens.unwrap_or(true);
        let text = |text: &String| Prompt::Text {
            text: text.clone(),
            add_special_tokens,
        };
        let tokens = |ids: &Vec<i64>| -> Result<Prompt, Failure> {
            ids.iter()
                .map(|&id| {
                    u32::try_from(id).map_err(|_| {
                        invalid_request(
                            Some("prompt"),
                            format!("Token id {id} is out of vocabulary"),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Prompt::Tokens)
        };
        let prompts: Vec<Prompt> = match self.prompt.as_ref().ok_or_else(missing)? {
            RawPrompt::Text(prompt) => vec![text(prompt)],
            RawPrompt::Tokens(ids) => vec![tokens(ids)?],
            RawPrompt::Texts(texts) => texts.iter().map(text).collect(),
            RawPrompt::TokenLists(lists) => lists.iter().map(tokens).collect::<Result<_, _>>()?,
        };
        let empty = |prompt: &Prompt| match prompt {
            Prompt::Text { text, .. } => text.is_empty(),
            Prompt::Tokens(ids) => ids.is_empty(),
            Prompt::Chat(_) => false,
        };
        if prompts.is_empty() || prompts.iter().any(empty) {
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

    /// Refuses what a completion asks for that this server does not compute: beam search, a
    /// suffix (no served family renders fill-in-the-middle prompts), embeddings as the prompt,
    /// constrained decoding, logprobs of named tokens, and usage in every streamed chunk; and
    /// `stream_options` without `stream`, as vLLM refuses it.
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
        Ok(())
    }
}
