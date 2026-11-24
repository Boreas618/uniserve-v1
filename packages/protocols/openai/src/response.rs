//! What OpenAI's generation endpoints share of their responses: the response's identifier and
//! creation time, the `usage` document, a stop's `stop_reason`, server-sent events, the HTTP
//! framing of a response streamed step by step, and the protocol state a response keeps between
//! its steps.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use evoserve::handler::{Failure, Output, Stop, Usage, http};
use evoserve::request::Request;
use evoserve::time::Instant;

use crate::error::{document, failure, refusal};

/// Monotonic per-instance sequence mixed with the wall-clock timestamp so generated response IDs
/// stay unique even when multiple requests arrive within the same nanosecond.
static RESPONSE_SEQ: AtomicU64 = AtomicU64::new(1);

/// The base's clock now: nanoseconds since the UNIX epoch.
pub(crate) fn now_nanos() -> u64 {
    Instant::now().as_nanos()
}

/// The response identifier `<prefix>-<id>`: `id` is the first non-empty of `stated` (the
/// request's `x-request-id` header, then the identifier its body states), else a unique one
/// generated from `now_ns` and a sequence.
pub(crate) fn response_id(prefix: &str, stated: &[Option<&str>], now_ns: u64) -> String {
    if let Some(id) = stated
        .iter()
        .flatten()
        .map(|id| id.trim())
        .find(|id| !id.is_empty())
    {
        return format!("{prefix}-{id}");
    }
    let seq = RESPONSE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{now_ns:016x}{seq:08x}")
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

/// Appends `payload` as a server-sent `data:` event. A JSON payload holds no raw line break,
/// but one is escaped all the same, so a payload is always one event.
pub(crate) fn event(body: &mut Vec<u8>, payload: &[u8]) {
    body.extend_from_slice(b"data: ");
    for &byte in payload {
        match byte {
            b'\n' => body.extend_from_slice(b"\\n"),
            b'\r' => body.extend_from_slice(b"\\r"),
            other => body.push(other),
        }
    }
    body.extend_from_slice(b"\n\n");
}

/// The terminal server-sent event of a streamed response.
pub(crate) const DONE: &[u8] = b"data: [DONE]\n\n";

/// The head of a streamed response, sent before any output.
pub(crate) fn stream_head() -> http::Response {
    http::Response::new(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("connection", "keep-alive")
}

/// The wire bytes of `response`, which the endpoint formatted from `outputs` of `request`: one
/// HTTP/1.1 document for a response that does not stream; for a streamed one its head (no
/// outputs yet), then each step's events as one chunk, and the terminal chunk once the request
/// ended (every choice finished) or failed.
pub(crate) fn wire(
    request: &Request,
    outputs: &[Output],
    response: &http::Response,
) -> evoserve::handler::Response {
    if !request.is_streamed() {
        return evoserve::handler::Response::finished(response.to_http1_bytes());
    }
    if outputs.is_empty() {
        return evoserve::handler::Response::more(response.to_http1_stream_head());
    }
    let mut bytes = http::encode_chunk(response.bytes());
    let finished = outputs
        .iter()
        .any(|output| matches!(output, Output::Done(_) | Output::Failed(_)));
    if finished {
        bytes.extend_from_slice(http::FINAL_CHUNK);
        return evoserve::handler::Response::finished(bytes);
    }
    evoserve::handler::Response::more(bytes)
}

/// The response that fails its request with `failed` and ends it: for a stream whose head went
/// out (`sse`), an error event, `[DONE]` and the terminal chunk; otherwise the error document.
pub(crate) fn failed(failed: &Failure, sse: bool) -> evoserve::handler::Response {
    if !sse {
        return evoserve::handler::Response::finished(failure(failed).to_http1_bytes());
    }
    let mut body = Vec::new();
    event(&mut body, &document(failed));
    body.extend_from_slice(DONE);
    let mut bytes = http::encode_chunk(&body);
    bytes.extend_from_slice(http::FINAL_CHUNK);
    evoserve::handler::Response::finished(bytes)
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
    evoserve::abi::decode(request.state()).map_err(|error| {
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
    response: evoserve::handler::Response,
    state: &T,
    sse: bool,
) -> evoserve::handler::Response {
    match evoserve::abi::encode(state) {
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
