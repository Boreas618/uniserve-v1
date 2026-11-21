//! What OpenAI's generation endpoints share of their responses: the response's identifier and
//! creation time, the `usage` document, a stop's `stop_reason`, server-sent events, and the
//! HTTP framing of a response streamed step by step.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde_json::Value;
use uniserve::handler::{Output, Stop, Usage, http};
use uniserve::request::Request;
#[cfg(target_arch = "wasm32")]
use uniserve::time::Instant;

/// Monotonic per-instance sequence mixed with the wall-clock timestamp so generated response IDs
/// stay unique even when multiple requests arrive within the same nanosecond.
static RESPONSE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Nanoseconds since the UNIX epoch.
pub(crate) fn now_nanos() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        Instant::now().as_nanos()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
            })
    }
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
) -> uniserve::handler::Response {
    if !request.is_streamed() {
        return uniserve::handler::Response::finished(response.to_http1_bytes());
    }
    if outputs.is_empty() {
        return uniserve::handler::Response::more(response.to_http1_stream_head());
    }
    let mut bytes = http::encode_chunk(response.bytes());
    let finished = outputs
        .iter()
        .any(|output| matches!(output, Output::Done(_) | Output::Failed(_)));
    if finished {
        bytes.extend_from_slice(http::FINAL_CHUNK);
    }
    uniserve::handler::Response { bytes, finished }
}
