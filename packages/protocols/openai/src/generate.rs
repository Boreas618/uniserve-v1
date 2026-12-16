//! OpenAI's chat completion and completion request schemas, translated into the base's typed
//! generation request ([`Generate`]).
//!
//! What a field means in OpenAI's (and vLLM's) schema is decided here: its name and type, unknown
//! fields refused strictly (`deny_unknown_fields`), the options this server does not compute, the
//! fields that exclude each other, and the protocol's own defaults. What needs the model or the
//! deployment (tokenizing, rendering a conversation, compiling grammar against the checkpoint's
//! tokenizer/formats, the context and vocabulary bounds, the candidates the workers compute) is
//! the base's, which answers a request it refuses through `respond`.

use std::collections::HashMap;

use hlse::handler::Failure;
use hlse::processor::Messages;
use hlse::request::{
    Constraint, Generate, Prompt, SamplingParams, TokenBound, Truncation, TruncationSide,
};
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

/// The cache directives a request states beside `cache_salt`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheOverride {
    read: Option<bool>,
    write: Option<bool>,
}

/// Borrowed view over the sampling/caching fields shared by [`ChatBody`] and [`CompletionBody`].
///
/// Using an explicit view instead of `#[serde(flatten)]` lets both top-level request structs keep
/// `#[serde(deny_unknown_fields)]` strictly enforced by serde.
struct SharedFields<'a> {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    typical_p: Option<f32>,
    seed: Option<i64>,
    ignore_eos: bool,
    min_tokens: Option<u32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    logit_bias: Option<&'a HashMap<String, f32>>,
    bad_words: Option<&'a Vec<String>>,
    bad_words_ids: Option<&'a Vec<Vec<u32>>>,
    allowed_token_ids: Option<&'a Vec<u32>>,
    skip_special_tokens: Option<bool>,
    return_token_ids: Option<bool>,
    return_tokens_as_token_ids: Option<bool>,
    priority: Option<i32>,
    cache_salt: Option<&'a String>,
    cache: Option<&'a CacheOverride>,
    stop_token_ids: Option<&'a Vec<u32>>,
    include_stop_str_in_output: Option<bool>,
}

/// A chat completion request's fields, strictly rejecting any unknown field with HTTP 400.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatBody {
    #[expect(
        dead_code,
        reason = "validated by parse_post_json and echoed by Fields"
    )]
    model: Option<String>,
    #[expect(dead_code, reason = "read by stated_response_id")]
    request_id: Option<String>,
    /// The conversation as the client sent it, which the model's processor reads.
    messages: Option<Vec<Value>>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    /// The checkpoint's `generation_config.json` `max_new_tokens`, which this endpoint states
    /// for a request whose client states neither `max_tokens` nor `max_completion_tokens`
    /// (`merge_generation_defaults`): it caps the room the context leaves rather than ask for it.
    max_new_tokens: Option<u32>,
    n: Option<i64>,
    logprobs: Option<bool>,
    top_logprobs: Option<i32>,
    prompt_logprobs: Option<BoolOrInt>,
    /// The tools as the client sent them, which the model's processor reads.
    tools: Option<Vec<Value>>,
    tool_choice: Option<RawToolChoice>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<ResponseFormat>,
    structured_outputs: Option<StructuredOutputs>,
    stream_options: Option<StreamOptions>,
    truncate_prompt_tokens: Option<i64>,
    truncation_side: Option<String>,
    #[expect(dead_code, reason = "parsed and validated by StopCriteria::parse")]
    stop: Option<Value>,
    stop_token_ids: Option<Vec<u32>>,
    include_stop_str_in_output: Option<bool>,
    #[expect(dead_code, reason = "read by chat::Fields")]
    include_reasoning: Option<bool>,
    chat_template_kwargs: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    // Shared sampling, caching, and output-metadata fields.
    temperature: Option<f32>,
    top_p: Option<f32>,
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
    /// OpenAI Chat Completions `store` flag: stateless inference accepts `false`/`null` and
    /// refuses `true` with HTTP 400.
    store: Option<bool>,
    stream: Option<bool>,
}

/// A completion request's fields, as vLLM's `CompletionRequest` names them, strictly rejecting
/// unknown fields with HTTP 400.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletionBody {
    #[expect(
        dead_code,
        reason = "validated by parse_post_json and echoed by Fields"
    )]
    model: Option<String>,
    #[expect(dead_code, reason = "read by stated_response_id")]
    request_id: Option<String>,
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
    #[expect(dead_code, reason = "parsed and validated by StopCriteria::parse")]
    stop: Option<Value>,
    stop_token_ids: Option<Vec<u32>>,
    include_stop_str_in_output: Option<bool>,
    #[serde(default)]
    use_beam_search: bool,
    prompt_embeds: Option<Value>,
    response_format: Option<ResponseFormat>,
    structured_outputs: Option<StructuredOutputs>,
    logprob_token_ids: Option<Value>,
    // Shared sampling, caching, and output-metadata fields.
    temperature: Option<f32>,
    top_p: Option<f32>,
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

/// `stream_options`: whether a usage chunk ends the stream, and usage in every chunk.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
struct NamedToolFunction {
    name: String,
}

/// OpenAI `response_format`: `text`, `json_object`, or `json_schema`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    json_schema: Option<JsonSchemaSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonSchemaSpec {
    #[expect(dead_code, reason = "OpenAI json_schema identifier validated on wire")]
    name: String,
    #[expect(dead_code, reason = "OpenAI optional description metadata")]
    description: Option<String>,
    schema: Option<Value>,
    #[expect(dead_code, reason = "grammar always enforces schema strictly")]
    strict: Option<bool>,
}

/// vLLM `structured_outputs` request object (`json`, `regex`, `choice`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StructuredOutputs {
    json: Option<Value>,
    regex: Option<String>,
    choice: Option<Vec<String>>,
}

/// The generation the chat completion request `body` asks for: its conversation, rendered by
/// the model's processor with the tools the model may call, sampled `n` times.
///
/// # Errors
///
/// A body that is not a chat completion request, states unknown fields, or states what this server
/// does not compute.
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
/// A body that is not a completion request, states unknown fields, or states what this server does
/// not compute.
pub(crate) fn completion(body: &Value) -> Result<Generate, Failure> {
    let parsed: CompletionBody = serde_json::from_value(body.clone())
        .map_err(|err| invalid_request(None, format!("invalid completion request JSON: {err}")))?;
    parsed.into_generate()
}

impl ChatBody {
    fn shared(&self) -> SharedFields<'_> {
        SharedFields {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            typical_p: self.typical_p,
            seed: self.seed,
            ignore_eos: self.ignore_eos,
            min_tokens: self.min_tokens,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            logit_bias: self.logit_bias.as_ref(),
            bad_words: self.bad_words.as_ref(),
            bad_words_ids: self.bad_words_ids.as_ref(),
            allowed_token_ids: self.allowed_token_ids.as_ref(),
            skip_special_tokens: self.skip_special_tokens,
            return_token_ids: self.return_token_ids,
            return_tokens_as_token_ids: self.return_tokens_as_token_ids,
            priority: self.priority,
            cache_salt: self.cache_salt.as_ref(),
            cache: self.cache.as_ref(),
            stop_token_ids: self.stop_token_ids.as_ref(),
            include_stop_str_in_output: self.include_stop_str_in_output,
        }
    }

    fn into_generate(self) -> Result<Generate, Failure> {
        if self.store == Some(true) {
            return Err(invalid_request(
                Some("store"),
                "storing chat completions (`store: true`) is not served",
            ));
        }

        let stream = self.stream.unwrap_or(false);
        validate_stream_options(self.stream_options.as_ref(), stream)?;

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

        let parallel_tool_calls = self.parallel_tool_calls.unwrap_or(true);
        let (tools, tool_constraint) = self.callable_tools(parallel_tool_calls)?;
        let format_constraint = resolve_output_constraint(
            self.response_format.as_ref(),
            self.structured_outputs.as_ref(),
        )?;
        let constraint = match (tool_constraint, format_constraint) {
            (Some(_), Some(_)) => {
                return Err(invalid_request(
                    Some("response_format"),
                    "cannot combine constrained `tool_choice` with `response_format` or \
                     `structured_outputs`",
                ));
            }
            (Some(c), None) | (None, Some(c)) => Some(c),
            (None, None) => None,
        };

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
            (None, None) => TokenBound::Remaining {
                cap: self.max_new_tokens.filter(|&tokens| tokens > 0),
            },
        };

        let samples = parse_n(self.n)?;
        let truncate_prompt_tokens = parse_truncation(self.truncate_prompt_tokens)?;
        let truncation_side = parse_truncation_side(self.truncation_side.as_deref())?;

        // Generated logprobs: `top_logprobs` requires `logprobs` not explicitly `false`, and
        // `logprobs: true` alone lists the sampled token (`Some(0)`).
        let logprobs = match (self.logprobs, self.top_logprobs) {
            (Some(false), Some(_)) => {
                return Err(invalid_request(
                    Some("top_logprobs"),
                    "`top_logprobs` cannot be set when `logprobs` is false",
                ));
            }
            (_, Some(count)) => Some(candidates(count, "top_logprobs")?),
            (Some(true), None) => Some(0),
            (Some(false) | None, None) => None,
        };
        let prompt_logprobs = prompt_candidates(self.prompt_logprobs, stream)?;

        let shared = self.shared();
        let mut params = sampling(&shared)?;
        params.n = samples;
        params.max_tokens = max_tokens;
        params.logprobs = logprobs;
        params.prompt_logprobs = prompt_logprobs;
        params.truncate_prompt_tokens = truncate_prompt_tokens;
        params.truncation_side = truncation_side;
        params.constraint = constraint;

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
        if !parallel_tool_calls {
            conversation["parallel_tool_calls"] = Value::Bool(false);
        }
        let prompt = Prompt::Chat(Messages::new(conversation.to_string().into_bytes()));

        Ok(generation(vec![prompt], params, &shared, false))
    }

    /// Resolves `(callable_tools, tool_choice_constraint)` from `tools`, `tool_choice`, and
    /// `parallel_tool_calls`.
    fn callable_tools(
        &self,
        parallel: bool,
    ) -> Result<(Option<Vec<Value>>, Option<Constraint>), Failure> {
        let tools = self.tools.clone().filter(|list| !list.is_empty());
        let require_tools = || {
            tools.clone().ok_or_else(|| {
                invalid_request(
                    Some("tool_choice"),
                    "`tool_choice` requires non-empty `tools`",
                )
            })
        };

        match &self.tool_choice {
            None => Ok((tools, None)),
            Some(RawToolChoice::Mode(mode)) => match mode.as_str() {
                "auto" => Ok((Some(require_tools()?), None)),
                "none" => Ok((None, None)),
                "required" => {
                    let list = require_tools()?;
                    Ok((
                        Some(list),
                        Some(Constraint::ToolCall {
                            name: None,
                            parallel,
                        }),
                    ))
                }
                other => Err(invalid_request(
                    Some("tool_choice"),
                    format!("invalid `tool_choice` {other:?}"),
                )),
            },
            Some(RawToolChoice::Named { kind, function }) => {
                if kind != "function" {
                    return Err(invalid_request(
                        Some("tool_choice"),
                        format!("invalid `tool_choice` type {kind:?}"),
                    ));
                }
                let list = require_tools()?;
                let known = list.iter().any(|t| {
                    t.pointer("/function/name")
                        .and_then(Value::as_str)
                        .is_some_and(|n| n == function.name)
                });
                if !known {
                    return Err(invalid_request(
                        Some("tool_choice"),
                        format!(
                            "tool_choice names function `{}`, which is not declared in `tools`",
                            function.name
                        ),
                    ));
                }
                Ok((
                    Some(list),
                    Some(Constraint::ToolCall {
                        name: Some(function.name.clone()),
                        parallel,
                    }),
                ))
            }
        }
    }
}

impl CompletionBody {
    fn shared(&self) -> SharedFields<'_> {
        SharedFields {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            typical_p: self.typical_p,
            seed: self.seed,
            ignore_eos: self.ignore_eos,
            min_tokens: self.min_tokens,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            logit_bias: self.logit_bias.as_ref(),
            bad_words: self.bad_words.as_ref(),
            bad_words_ids: self.bad_words_ids.as_ref(),
            allowed_token_ids: self.allowed_token_ids.as_ref(),
            skip_special_tokens: self.skip_special_tokens,
            return_token_ids: self.return_token_ids,
            return_tokens_as_token_ids: self.return_tokens_as_token_ids,
            priority: self.priority,
            cache_salt: self.cache_salt.as_ref(),
            cache: self.cache.as_ref(),
            stop_token_ids: self.stop_token_ids.as_ref(),
            include_stop_str_in_output: self.include_stop_str_in_output,
        }
    }

    fn into_generate(self) -> Result<Generate, Failure> {
        let stream = self.stream.unwrap_or(false);
        let echo = self.echo.unwrap_or(false);
        self.refuse_unserved(stream)?;
        let constraint = resolve_output_constraint(
            self.response_format.as_ref(),
            self.structured_outputs.as_ref(),
        )?;

        // A stated `max_tokens` must fit the context with the prompt; `null`, the completion takes
        // the room the context leaves. 0 only for an echo of the prompt alone, which computes one
        // token and responds with none of it.
        let max_tokens = match self.max_tokens {
            None => TokenBound::Remaining { cap: None },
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

        let samples = parse_n(self.n)?;
        let truncate_prompt_tokens = parse_truncation(self.truncate_prompt_tokens)?;
        let truncation_side = parse_truncation_side(self.truncation_side.as_deref())?;

        let shared = self.shared();
        let mut params = sampling(&shared)?;
        params.n = samples;
        params.max_tokens = max_tokens;
        params.logprobs = logprobs;
        params.prompt_logprobs = prompt_logprobs;
        params.truncate_prompt_tokens = truncate_prompt_tokens;
        params.truncation_side = truncation_side;
        params.constraint = constraint;

        let prompts = self.prompts()?;
        Ok(generation(prompts, params, &shared, echo))
    }
}

fn parse_n(stated: Option<i64>) -> Result<u32, Failure> {
    match stated {
        None => Ok(1),
        Some(n) if n >= 1 => u32::try_from(n)
            .map_err(|_| invalid_request(Some("n"), format!("n of {n} is too large"))),
        Some(n) => Err(invalid_request(
            Some("n"),
            format!("n must be at least 1, got {n}."),
        )),
    }
}

fn parse_truncation(stated: Option<i64>) -> Result<Option<Truncation>, Failure> {
    match stated {
        None => Ok(None),
        Some(-1) => Ok(Some(Truncation::Context)),
        Some(limit) if limit < -1 => Err(invalid_request(
            Some("truncate_prompt_tokens"),
            "truncate_prompt_tokens must be -1 or non-negative",
        )),
        Some(limit) => Ok(Some(Truncation::Tokens(
            u32::try_from(limit).unwrap_or(u32::MAX),
        ))),
    }
}

fn parse_truncation_side(stated: Option<&str>) -> Result<Option<TruncationSide>, Failure> {
    match stated {
        None => Ok(None),
        Some("left") => Ok(Some(TruncationSide::Left)),
        Some("right") => Ok(Some(TruncationSide::Right)),
        Some(_) => Err(invalid_request(
            Some("truncation_side"),
            "`truncation_side` must be either 'left' or 'right'.",
        )),
    }
}

fn validate_stream_options(options: Option<&StreamOptions>, stream: bool) -> Result<(), Failure> {
    // An empty `stream_options` states nothing, as vLLM reads it.
    let stated = options
        .is_some_and(|opts| opts.include_usage.is_some() || opts.continuous_usage_stats.is_some());
    if stated && !stream {
        return Err(invalid_request(
            Some("stream_options"),
            "Stream options can only be defined when `stream=True`.",
        ));
    }
    if options.and_then(|opts| opts.continuous_usage_stats) == Some(true) {
        return Err(invalid_request(
            Some("stream_options"),
            "continuous_usage_stats is not served: usage is stated once, after the last chunk",
        ));
    }
    Ok(())
}

/// Validates and lowers `response_format` and `structured_outputs` into a typed [`Constraint`].
fn resolve_output_constraint(
    response_format: Option<&ResponseFormat>,
    structured_outputs: Option<&StructuredOutputs>,
) -> Result<Option<Constraint>, Failure> {
    let from_rf = match response_format {
        None => None,
        Some(rf) => match rf.kind.as_str() {
            "text" => {
                if rf.json_schema.is_some() {
                    return Err(invalid_request(
                        Some("response_format"),
                        "`json_schema` is only valid when `response_format.type` is `json_schema`",
                    ));
                }
                None
            }
            "json_object" => {
                if rf.json_schema.is_some() {
                    return Err(invalid_request(
                        Some("response_format"),
                        "`json_schema` is only valid when `response_format.type` is `json_schema`",
                    ));
                }
                Some(Constraint::JsonObject)
            }
            "json_schema" => {
                let spec = rf.json_schema.as_ref().ok_or_else(|| {
                    invalid_request(
                        Some("response_format"),
                        "`response_format.type = json_schema` requires a `json_schema` object",
                    )
                })?;
                let schema = spec.schema.as_ref().ok_or_else(|| {
                    invalid_request(
                        Some("response_format"),
                        "`response_format.json_schema` must provide `schema`",
                    )
                })?;
                if !schema.is_object() && !schema.is_boolean() {
                    return Err(invalid_request(
                        Some("response_format"),
                        "`response_format.json_schema.schema` must be a JSON object or boolean",
                    ));
                }
                Some(Constraint::JsonSchema(schema.to_string()))
            }
            other => {
                return Err(invalid_request(
                    Some("response_format"),
                    format!(
                        "unsupported `response_format.type` {other:?}; expected `text`, \
                         `json_object`, or `json_schema`"
                    ),
                ));
            }
        },
    };

    let from_so = match structured_outputs {
        None => None,
        Some(so) => {
            let count = usize::from(so.json.is_some())
                + usize::from(so.regex.is_some())
                + usize::from(so.choice.is_some());
            if count > 1 {
                return Err(invalid_request(
                    Some("structured_outputs"),
                    "`structured_outputs` may specify at most one of `json`, `regex`, or `choice`",
                ));
            }
            if let Some(schema) = &so.json {
                if !schema.is_object() && !schema.is_boolean() {
                    return Err(invalid_request(
                        Some("structured_outputs"),
                        "`structured_outputs.json` must be a JSON Schema object or boolean",
                    ));
                }
                Some(Constraint::JsonSchema(schema.to_string()))
            } else if let Some(pattern) = &so.regex {
                Some(Constraint::Regex(pattern.clone()))
            } else if let Some(choices) = &so.choice {
                if choices.is_empty() {
                    return Err(invalid_request(
                        Some("structured_outputs"),
                        "`structured_outputs.choice` must not be empty",
                    ));
                }
                Some(Constraint::Choice(choices.clone()))
            } else {
                None
            }
        }
    };

    match (from_rf, from_so) {
        (Some(_), Some(_)) => Err(invalid_request(
            Some("structured_outputs"),
            "cannot specify both `response_format` and `structured_outputs`",
        )),
        (Some(c), None) | (None, Some(c)) => Ok(Some(c)),
        (None, None) => Ok(None),
    }
}

/// The generation of `prompts` under `params` with what `fields` state of its response and its
/// scheduling and cache.
fn generation(
    prompts: Vec<Prompt>,
    params: SamplingParams,
    fields: &SharedFields<'_>,
    echo: bool,
) -> Generate {
    Generate {
        echo,
        return_token_ids: fields.return_token_ids.unwrap_or(false),
        return_tokens_as_token_ids: fields.return_tokens_as_token_ids.unwrap_or(false),
        priority: fields.priority.unwrap_or(0),
        cache_salt: fields.cache_salt.cloned(),
        cache_read: fields.cache.and_then(|cache| cache.read),
        cache_write: fields.cache.and_then(|cache| cache.write),
        ..Generate::new(prompts, params)
    }
}

/// The sampling parameters `fields` state, over vLLM's defaults.
fn sampling(fields: &SharedFields<'_>) -> Result<SamplingParams, Failure> {
    // `logit_bias` keys are decimal token identifiers.
    let mut logit_bias = Vec::new();
    if let Some(map) = fields.logit_bias {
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
        bad_words: fields.bad_words.cloned().unwrap_or_default(),
        bad_words_ids: fields.bad_words_ids.cloned().unwrap_or_default(),
        allowed_token_ids: fields.allowed_token_ids.cloned(),
        skip_special_tokens: fields
            .skip_special_tokens
            .unwrap_or(defaults.skip_special_tokens),
        stop_token_ids: fields.stop_token_ids.cloned().unwrap_or_default(),
        include_stop_str_in_output: fields.include_stop_str_in_output.unwrap_or(false),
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
    /// logprobs of named tokens, and invalid `stream_options`.
    fn refuse_unserved(&self, stream: bool) -> Result<(), Failure> {
        validate_stream_options(self.stream_options.as_ref(), stream)?;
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
        if self
            .logprob_token_ids
            .as_ref()
            .is_some_and(|value| !value.is_null())
        {
            return unserved("logprob_token_ids", "logprob_token_ids is not served");
        }
        Ok(())
    }
}
