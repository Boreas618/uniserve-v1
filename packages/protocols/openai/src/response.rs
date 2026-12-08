//! What OpenAI's generation endpoints share of their responses: the response's identifier and
//! creation time, the `usage` document, a stop's `stop_reason`, server-sent events, the HTTP
//! framing of a response streamed step by step, and the protocol state a response keeps between
//! its steps.

use hlse::handler::{Failure, Output, Stop, Usage, http};
use hlse::request::{Action, Generate, Request};
use hlse::time::Instant;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::{document, failure, method_not_allowed, refusal};

/// Parses a `POST` JSON request body and validates that any named `model` is served.
///
/// # Errors
///
/// Returns an HTTP `405` for non-POST methods, `400` for invalid JSON, or `404` when `model` is
/// absent from `served_models`.
pub(crate) fn parse_post_json(
    http: &http::Request,
    served_models: &[String],
) -> Result<Value, http::Response> {
    if http.method() != "POST" {
        return Err(method_not_allowed(http));
    }

    let body: Value = serde_json::from_slice(http.body()).map_err(|error| {
        failure(&refusal(
            400,
            "json_parse_error",
            format!("Failed to parse the request body as JSON: {error}"),
        ))
    })?;

    // A request names the served model or a LoRA adapter the workers hold.
    if let Some(model) = body.get("model").and_then(Value::as_str)
        && !served_models.iter().any(|name| name == model)
    {
        return Err(failure(&Failure {
            status: 404,
            code: "model_not_found".to_owned(),
            message: format!("The model `{model}` does not exist."),
            param: Some("model".to_owned()),
        }));
    }

    Ok(body)
}

/// Parses one HTTP/1 request from `bytes`, turning an HTTP refusal into an immediate
/// [`Request::reply`].
pub(crate) fn accept_http_bytes(
    bytes: &[u8],
    accept: impl FnOnce(&http::Request) -> Result<Request, http::Response>,
) -> hlse::Result<Option<(usize, Request)>> {
    let Some((consumed, http)) = http::parse_request(bytes)? else {
        return Ok(None);
    };
    let request = match accept(&http) {
        Ok(request) => request,
        Err(response) => Request::reply(response.to_http1_bytes()),
    };
    Ok(Some((consumed, request)))
}

/// Parses one HTTP/1 request from `bytes` for a stateless endpoint that always answers
/// immediately with a [`Request::reply`].
pub(crate) fn accept_reply_bytes(
    bytes: &[u8],
    reply: impl FnOnce(&http::Request) -> http::Response,
) -> hlse::Result<Option<(usize, Request)>> {
    let Some((consumed, http)) = http::parse_request(bytes)? else {
        return Ok(None);
    };
    Ok(Some((
        consumed,
        Request::reply(reply(&http).to_http1_bytes()),
    )))
}

/// Returns the finished wire response if `request` already carries an immediate [`Action::Reply`].
pub(crate) fn immediate_reply(request: &Request) -> Option<hlse::handler::Response> {
    match request.action() {
        Some(Action::Reply(bytes)) => Some(hlse::handler::Response::finished(bytes.clone())),
        _ => None,
    }
}

/// Finishes a stateless [`Request::reply`] request, returning an empty finished response if no
/// reply payload was stored.
pub fn reply_only(request: &Request) -> hlse::handler::Response {
    immediate_reply(request).unwrap_or_else(|| hlse::handler::Response::finished(Vec::new()))
}

/// Wraps `generate` with its serialized response `fields`, marking the request streamed whenever
/// `incremental` delivery (client SSE or protocol-side stop filtering) is required.
pub(crate) fn build_generate_request<T: Serialize>(
    generate: Generate,
    extra: &str,
    fields: &T,
    incremental: bool,
) -> Result<Request, http::Response> {
    let request =
        Request::generate(generate).with_extra(extra, stored(fields).map_err(|r| failure(&r))?);
    Ok(if incremental {
        request.streamed()
    } else {
        request
    })
}

/// The base's clock now: nanoseconds since the UNIX epoch.
pub(crate) fn now_nanos() -> u64 {
    Instant::now().as_nanos()
}

/// Returns `<prefix>-<id>` when any entry of `stated` (e.g., `x-request-id` header or body
/// `request_id`) is non-empty, else an empty string so [`resolve_response_id`] fills in the
/// host-assigned monotonic [`hlse::request::RequestId`] at response time without process-global
/// mutable state.
pub(crate) fn stated_response_id(prefix: &str, stated: &[Option<&str>]) -> String {
    stated
        .iter()
        .flatten()
        .map(|id| id.trim())
        .find(|id| !id.is_empty())
        .map_or_else(String::new, |id| format!("{prefix}-{id}"))
}

/// Fills an unstated response identifier from `created_ns` and the host-assigned monotonic
/// `request_id` (unique across requests and preserved across dual-process switchover).
pub(crate) fn resolve_response_id(prefix: &str, id: &mut String, created_ns: u64, request_id: u64) {
    if id.is_empty() {
        *id = format!("{prefix}-{created_ns:016x}{request_id:08x}");
    }
}

/// Wraps a JSON-serializable response document in a `200 OK` HTTP response.
pub(crate) fn json_response<T: Serialize>(body: &T) -> http::Response {
    http::Response::new(200)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(body).unwrap_or_default())
}

/// Appends a JSON-serializable payload as one SSE `data:` event to `out`.
pub(crate) fn sse_json<T: Serialize>(out: &mut Vec<u8>, payload: &T) {
    event(out, &serde_json::to_vec(payload).unwrap_or_default());
}

/// Appends a terminal error document and `[DONE]` sentinel to an SSE stream body `out`.
pub(crate) fn sse_failure(out: &mut Vec<u8>, failed: &Failure) {
    event(out, &document(failed));
    out.extend_from_slice(DONE);
}

/// The log probability a response states for a token too unlikely to state: JSON has no
/// `-inf`, and OpenAI and vLLM state `-9999.0` for a very unlikely token.
pub(crate) const UNLIKELY_LOGPROB: f32 = -9999.0;

/// The `stop_reason` of a choice: the stop token's identifier or the stop string.
pub(crate) fn stop_reason(stop: &Stop) -> Value {
    match stop {
        Stop::Token(id) => Value::from(*id),
        Stop::Text(text) => Value::from(text.clone()),
    }
}

/// OpenAI's `usage`, with the prompt tokens the request's admission found cached.
#[derive(Serialize)]
pub(crate) struct CompletionUsage {
    prompt_tokens: u32,
    total_tokens: u32,
    completion_tokens: u32,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: u32,
}

impl CompletionUsage {
    pub(crate) fn of(usage: &Usage) -> Self {
        Self {
            prompt_tokens: usage.prompt_tokens,
            // The sum of two counts can exceed a `u32`.
            total_tokens: usage.prompt_tokens.saturating_add(usage.completion_tokens),
            completion_tokens: usage.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: usage.cached_tokens,
            },
        }
    }
}

/// Appends `payload` as one server-sent event of data alone.
pub(crate) fn event(body: &mut Vec<u8>, payload: &[u8]) {
    http::sse::event(body, None, None, payload);
}

/// The terminal server-sent event of a streamed response.
pub(crate) const DONE: &[u8] = b"data: [DONE]\n\n";

/// The head of a streamed response, sent before any output.
pub(crate) fn stream_head() -> http::Response {
    http::sse::head().header("connection", "keep-alive")
}

/// The wire bytes of `response`, which the endpoint formatted from `outputs` of `request`: one
/// HTTP/1.1 document for a response that does not stream; for a streamed one its head (no
/// outputs yet), then each step's events as one chunk, and the terminal chunk once the request
/// ended (every choice finished) or failed.
pub(crate) fn wire(
    request: &Request,
    outputs: &[Output],
    response: &http::Response,
) -> hlse::handler::Response {
    if !request.is_streamed() {
        return hlse::handler::Response::finished(response.to_http1_bytes());
    }
    if outputs.is_empty() {
        return hlse::handler::Response::more(response.to_http1_stream_head());
    }
    let mut bytes = http::encode_chunk(response.bytes());
    let finished = outputs
        .iter()
        .any(|output| matches!(output, Output::Done(_) | Output::Failed(_)));
    if finished {
        bytes.extend_from_slice(http::FINAL_CHUNK);
        return hlse::handler::Response::finished(bytes);
    }
    hlse::handler::Response::more(bytes)
}

/// The response that fails its request with `failed` and ends it: for a stream whose head went
/// out (`sse`), an error event, `[DONE]` and the terminal chunk; otherwise the error document.
pub(crate) fn failed(failed: &Failure, sse: bool) -> hlse::handler::Response {
    if !sse {
        return hlse::handler::Response::finished(failure(failed).to_http1_bytes());
    }
    let mut body = Vec::new();
    event(&mut body, &document(failed));
    body.extend_from_slice(DONE);
    let mut bytes = http::encode_chunk(&body);
    bytes.extend_from_slice(http::FINAL_CHUNK);
    hlse::handler::Response::finished(bytes)
}

/// The response fields of type `T` that `accept` stored with `request` as its extra field
/// `name`.
///
/// # Errors
///
/// A request that stores none, or fields that do not decode as `T` (a request another handler,
/// or another build of this one, accepted): a server error, rather than a response formatted
/// from defaults that the client did not ask for.
pub(crate) fn accepted<T: DeserializeOwned>(request: &Request, name: &str) -> Result<T, Failure> {
    let stored = request.extra(name).ok_or_else(|| {
        refusal(
            500,
            "server_error",
            format!("the request stores no response fields `{name}`"),
        )
    })?;
    serde_json::from_str(&stored).map_err(|error| {
        refusal(
            500,
            "server_error",
            format!("the request's response fields `{name}` do not decode: {error}"),
        )
    })
}

/// `fields` encoded as the extra field a request stores for [`accepted`].
///
/// # Errors
///
/// Fields that do not encode: a server error.
pub(crate) fn stored<T: Serialize>(fields: &T) -> Result<String, Failure> {
    serde_json::to_string(fields).map_err(|error| {
        refusal(
            500,
            "server_error",
            format!("the response fields do not encode: {error}"),
        )
    })
}

/// The protocol state of type `T` that `request`'s last response kept ([`Request::state`]), or
/// `T::default()` before its first response.
///
/// # Errors
///
/// State that does not decode as `T` (state another handler, or another build of this one, kept
/// before it took the request over) is a server error: the response fails rather than continue
/// from a state it cannot read.
pub(crate) fn kept<T: DeserializeOwned + Default>(request: &Request) -> Result<T, Failure> {
    if request.state().is_empty() {
        return Ok(T::default());
    }
    hlse::abi::decode(request.state()).map_err(|error| {
        refusal(
            500,
            "server_error",
            format!("the response's protocol state does not decode: {error}"),
        )
    })
}

/// `response`, which goes on with further steps, keeping `state` as its request's protocol state
/// for the next step; a state that does not encode fails the request instead (`sse` as for
/// [`failed`]).
pub(crate) fn continuing<T: Serialize>(
    response: hlse::handler::Response,
    state: &T,
    sse: bool,
) -> hlse::handler::Response {
    match hlse::abi::encode(state) {
        Ok(state) => response.keeping(state),
        Err(error) => failed(
            &refusal(
                500,
                "server_error",
                format!("encoding the response's protocol state: {error}"),
            ),
            sse,
        ),
    }
}
