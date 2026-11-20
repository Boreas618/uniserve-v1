//! Engine-hosted WebAssembly protocol [`Handler`](uniserve::handler::Handler) runtime.
//!
//! The daemon never executes package code (`wasmtime` is absent from `daemon`). Instead, the
//! daemon accepts OS sockets, buffers raw bytes in shared memory (`Connections` + `ShmBuffer`),
//! and forwards unread bytes to the engine's [`HandlerHost`], which runs `uniserve-builtins`
//! (`packages/http-api`, `packages/openai`, `packages/sql-query`, `packages/telemetry`,
//! `packages/dynamo`) layered under any deployment-supplied protocol package through the single
//! wasm32 [`registry::Registry`].
//!
//! When a deployment's handler traps or faults after commit, [`HandlerHost`] calls
//! `Registry::unregister("Handler", key)` so `uniserve-builtins` takes over immediately without
//! dropping the open connection or losing buffered bytes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use base64::Engine as _;
use proto::request::{
    DiffusionRequest, DiffusionSamplingParams, Request as EngineRequest, RequestId, Trajectory,
    wire,
};
use registry::{Access, Budget, Error as RegistryError, Module, Objects, Registry};
use serde::{Deserialize, Serialize};
use uniserve::handler::{Completion, Failure, Job, JobStatus, Messages, Output};
use uniserve::objects::{HandlerHostObject, ObservationObject};
use uniserve::request::{Action, Request};

/// Interface name of byte-stream protocol handlers.
const INTERFACE: &str = "Handler";

/// Interface name of architecture-keyed request/response processors.
const PROCESSOR_INTERFACE: &str = "Processor";

/// Method indices of `#[interface] pub trait Handler` (`uniserve::handler`).
const ACCEPT: u32 = 0;
const RESPOND: u32 = 1;

/// Method indices of `#[interface] pub trait Processor` (`uniserve::handler`).
const PROCESSOR_RENDER: u32 = 0;
const PROCESSOR_PARSE: u32 = 1;

/// Binary magic prefix distinguishing internal engine-to-daemon video dispatch envelopes from
/// HTTP/1.1 wire bytes returned by `HandleBytes`.
pub(crate) const VIDEO_DISPATCH_MAGIC: &[u8] = b"\0UNISERVE_VIDEO_OP\0";

/// Monotonic generator for video job IDs and default seeds.
static VIDEO_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Shared metadata served to wasm `Handler` packages via `HandlerHostObject` and
/// `ObservationObject`.
#[derive(Clone, Debug, Default)]
pub struct HandlerContext {
    pub models: Vec<String>,
    pub capabilities: Vec<u8>,
    pub stats_json: Vec<u8>,
    pub events_json: Vec<u8>,
}

/// Lock-free snapshot container shared between [`HandlerHost`] and its wasm host objects.
#[derive(Clone)]
struct SharedContext(Arc<ArcSwap<HandlerContext>>);

impl HandlerHostObject for SharedContext {
    fn models(&self) -> Vec<String> {
        self.0.load().models.clone()
    }

    fn capabilities(&self) -> Vec<u8> {
        let ctx = self.0.load();
        effective_capabilities_bytes(&ctx.capabilities)
    }
}

impl ObservationObject for SharedContext {
    fn stats_snapshot(&self, names: &[String]) -> uniserve::Result<Vec<u8>> {
        let ctx = self.0.load();
        if ctx.stats_json.is_empty() {
            return Ok(b"[]".to_vec());
        }
        if names.is_empty() {
            return Ok(ctx.stats_json.clone());
        }
        Ok(filter_stats_json(&ctx.stats_json, names))
    }

    fn events_snapshot(
        &self,
        kinds: &[String],
        after_id: u64,
        limit: u32,
    ) -> uniserve::Result<Vec<u8>> {
        let ctx = self.0.load();
        if ctx.events_json.is_empty() {
            return Ok(b"[]".to_vec());
        }
        if kinds.is_empty() && after_id == 0 && limit == 0 {
            return Ok(ctx.events_json.clone());
        }
        Ok(filter_events_json(&ctx.events_json, kinds, after_id, limit))
    }
}

/// Metadata snapshot of one tracked video job passed from the daemon bridge inside
/// `HandlerContext.capabilities` so wasm `openai::Videos` can format list/retrieve/cancel/content
/// responses directly inside `HandleBytes`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct BridgeVideoJob {
    job: Job,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    content_length: Option<u64>,
}

/// Daemon video bridge payload optionally embedded in `HandlerContext.capabilities` under
/// `"video_bridge"` on `/v1/videos*` and `/v1/capabilities` traffic.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct VideoBridgeContext {
    serves_video: bool,
    #[serde(default)]
    model: String,
    #[serde(default)]
    sizes: Vec<String>,
    #[serde(default)]
    max_seconds: Option<f64>,
    #[serde(default)]
    fps: Option<u32>,
    #[serde(default)]
    denoise_steps: Option<u32>,
    #[serde(default)]
    video_denoiser_b64: Option<String>,
    #[serde(default)]
    jobs: Vec<BridgeVideoJob>,
}

/// Internal engine-to-daemon action envelope produced when `HandlerHost` accepts a `/v1/videos*`
/// operation on behalf of the daemon bridge (`serve.rs`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum VideoDispatch {
    /// Submit a lowered `DiffusionRequest` (sync or background video job).
    Submit {
        background: bool,
        job: Box<Job>,
        diffusion_request: Vec<u8>,
        queued_response: Vec<u8>,
        close_after: bool,
    },
    /// Cancel/delete an existing background video job and reply with `response`.
    Cancel {
        id: String,
        response: Vec<u8>,
        close_after: bool,
    },
    /// Stream a completed job's `MappedMedia` after writing the wasm-formatted HTTP `head`.
    Content {
        id: String,
        head: Vec<u8>,
        close_after: bool,
    },
}

/// Resolves the public `capabilities()` bytes seen by `openai::Capabilities`:
/// - When no `video_bridge` envelope is present, returns `raw` unchanged (preserving direct unit
///   test fixtures and custom deployment capabilities).
/// - When `video_bridge.serves_video == false`, returns empty bytes so `GET /v1/capabilities`
///   responds with 404 on chat deployments.
/// - When `video_bridge.serves_video == true`, populates `"video"` from the denoiser description
///   (if present) or serving config alongside `"video_jobs"`.
fn effective_capabilities_bytes(raw: &[u8]) -> Vec<u8> {
    if raw.is_empty() {
        return Vec::new();
    }
    let Ok(mut doc) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return raw.to_vec();
    };
    let Some(obj) = doc.as_object_mut() else {
        return raw.to_vec();
    };
    let Some(bridge_val) = obj.remove("video_bridge") else {
        return raw.to_vec();
    };
    let Ok(bridge) = serde_json::from_value::<VideoBridgeContext>(bridge_val) else {
        return Vec::new();
    };
    if !bridge.serves_video {
        return Vec::new();
    }
    if !obj.contains_key("video") {
        obj.insert("video".to_owned(), build_video_capabilities(&bridge));
    }
    serde_json::to_vec(&doc).unwrap_or_default()
}

fn build_video_capabilities(bridge: &VideoBridgeContext) -> serde_json::Value {
    let denoiser = bridge
        .video_denoiser_b64
        .as_deref()
        .and_then(|b64| base64::engine::general_purpose::STANDARD.decode(b64).ok())
        .and_then(|bytes| processing::minimax_h3::DenoiserInfo::decode(&bytes).ok());

    let sizes: Vec<String> = if let Some(info) = &denoiser {
        info.resolutions
            .iter()
            .map(|r| format!("{}x{}", r.resolution.width, r.resolution.height))
            .collect()
    } else if !bridge.sizes.is_empty() {
        bridge.sizes.clone()
    } else {
        vec!["1344x768".to_owned(), "768x1344".to_owned()]
    };
    let tasks: Vec<&str> = match &denoiser {
        Some(info) => info.tasks.iter().map(|t| t.as_str()).collect(),
        None => vec!["t2va"],
    };
    let max_seconds = bridge
        .max_seconds
        .unwrap_or(processing::minimax_h3::MAX_SECONDS);
    let fps = bridge.fps.unwrap_or(processing::minimax_h3::FPS);
    let denoise_steps = denoiser
        .as_ref()
        .map(processing::minimax_h3::DenoiserInfo::denoise_steps)
        .or(bridge.denoise_steps)
        .unwrap_or(8);

    serde_json::json!({
        "tasks": tasks,
        "sizes": sizes,
        "fps": fps,
        "min_seconds": processing::minimax_h3::MIN_SECONDS,
        "max_seconds": max_seconds,
        "num_inference_steps": denoise_steps,
    })
}

fn extract_video_bridge(raw: &[u8]) -> Option<VideoBridgeContext> {
    if raw.is_empty() {
        return None;
    }
    let doc = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
    let bridge = doc.get("video_bridge")?.clone();
    serde_json::from_value::<VideoBridgeContext>(bridge).ok()
}

fn encode_video_dispatch(dispatch: &VideoDispatch) -> Vec<u8> {
    let mut out = Vec::from(VIDEO_DISPATCH_MAGIC);
    if let Ok(payload) = serde_json::to_vec(dispatch) {
        out.extend_from_slice(&payload);
    }
    out
}

/// Request timing and token record closed as a `Handler::respond` probe span.
#[derive(Clone, Debug)]
pub(crate) struct RespondSpan {
    pub(crate) request_id: u64,
    pub(crate) priority: i32,
    pub(crate) arrived_at: u64,
    pub(crate) admitted_at: u64,
    pub(crate) emitted_at: u64,
    pub(crate) end_ns: u64,
    pub(crate) prompt: u32,
    pub(crate) generated: u32,
    pub(crate) pending: u32,
    pub(crate) tokens: Vec<u32>,
}

/// Closes one `Handler::respond` probe span synchronously on the engine's probe thread and converts
/// its emitted samples into wire `ProbeSample`s for the daemon's observation store.
pub(crate) fn close_respond_span_sync(span: RespondSpan) -> Vec<wire::ProbeSample> {
    if !crate::probes::attached("Handler::respond") {
        return Vec::new();
    }
    let closed = build_respond_closed(span);
    crate::probes::close_sync(closed)
        .into_iter()
        .map(|sample| wire::ProbeSample {
            kind: sample.kind as u32,
            name: sample.name,
            labels: sample.labels.into_iter().collect(),
            value: sample.value,
        })
        .collect()
}

fn build_respond_closed(span: RespondSpan) -> registry::Closed {
    let mut closed = registry::Closed::new(
        uniserve::probe::Function::new("Handler::respond", false),
        span.end_ns,
        span.end_ns,
        0,
    );
    closed.request = Some(span.request_id);
    closed.tokens = span.tokens;
    closed.records = vec![registry::Record {
        id: span.request_id,
        priority: span.priority,
        arrived_at: span.arrived_at,
        admitted_at: span.admitted_at,
        emitted_at: span.emitted_at,
        prompt: span.prompt,
        generated: span.generated,
        pending: span.pending,
    }];
    closed
}

/// Closes `Handler::respond` probe spans inferred directly from `outputs` when a caller invokes
/// [`HandlerHost::respond`] directly outside `ChatEngine::format_events`.
fn emit_respond_spans_for_outputs(request: &Request, outputs: &[Output]) {
    if !crate::probes::attached("Handler::respond") {
        return;
    }
    let now = crate::probes::now();
    let request_id = request.id().0.max(1);
    let mut prompt = 0u32;
    let mut token_ids = Vec::new();
    let mut finished_usage = None;

    for output in outputs {
        match output {
            Output::Prompt { token_ids: ids, .. } => {
                prompt = u32::try_from(ids.len()).unwrap_or(u32::MAX);
            }
            Output::Tokens { ids, .. } => token_ids.extend_from_slice(ids),
            Output::Finished { usage, .. } => finished_usage = Some(usage),
            _ => {}
        }
    }

    if !token_ids.is_empty() {
        let generated = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
        crate::probes::close(build_respond_closed(RespondSpan {
            request_id,
            priority: 0,
            arrived_at: now,
            admitted_at: now,
            emitted_at: now,
            end_ns: now,
            prompt,
            generated,
            pending: u32::from(finished_usage.is_none()),
            tokens: token_ids,
        }));
    }

    if let Some(usage) = finished_usage {
        crate::probes::close(build_respond_closed(RespondSpan {
            request_id,
            priority: 0,
            arrived_at: now,
            admitted_at: now,
            emitted_at: now,
            end_ns: now,
            prompt: usage.prompt_tokens,
            generated: usage.completion_tokens,
            pending: 0,
            tokens: Vec::new(),
        }));
    }
}

/// Detects Dynamo's length-prefixed binary request-plane framing (`[u16 BE path_len][path]...`)
/// so Dynamo frames arriving on the root listener can dispatch directly to `"/dynamo"` without
/// conflicting with HTTP/1.1 framing.
fn looks_like_dynamo_frame(bytes: &[u8]) -> bool {
    if bytes.len() < 2 {
        return false;
    }
    // HTTP methods start with printable ASCII (>= 0x20), whereas a big-endian path_len <= 512
    // starts with 0x00, 0x01, or 0x02.
    let path_len = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    if path_len == 0 || path_len > 512 {
        return false;
    }
    if bytes.len() < 2 + path_len {
        return bytes[0] <= 2;
    }
    std::str::from_utf8(&bytes[2..2 + path_len])
        .is_ok_and(|path| !path.is_empty() && path.contains("dynamo"))
}

/// Filters a serialized `stats` JSON array in native Rust before crossing into wasm linear memory,
/// keeping only rows whose `"name"` appears in `names`.
fn filter_stats_json(data: &[u8], names: &[String]) -> Vec<u8> {
    let Ok(rows) = serde_json::from_slice::<Vec<serde_json::Value>>(data) else {
        return data.to_vec();
    };
    let filtered: Vec<serde_json::Value> = rows
        .into_iter()
        .filter(|row| {
            row.get("name")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|name| names.iter().any(|want| want == name))
        })
        .collect();
    serde_json::to_vec(&filtered).unwrap_or_else(|_| b"[]".to_vec())
}

/// Filters a serialized `events` JSON array in native Rust by `after_id`, `kinds`, and `limit`
/// before crossing into wasm linear memory.
fn filter_events_json(data: &[u8], kinds: &[String], after_id: u64, limit: u32) -> Vec<u8> {
    let Ok(rows) = serde_json::from_slice::<Vec<serde_json::Value>>(data) else {
        return data.to_vec();
    };
    let iter = rows.into_iter().filter(|row| {
        if after_id > 0 {
            let id = row
                .get("id")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            if id <= after_id {
                return false;
            }
        }
        if !kinds.is_empty() {
            let matches_kind = row
                .get("kind")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|kind| kinds.iter().any(|want| want == kind));
            if !matches_kind {
                return false;
            }
        }
        true
    });
    let filtered: Vec<serde_json::Value> = if limit > 0 {
        iter.take(limit as usize).collect()
    } else {
        iter.collect()
    };
    serde_json::to_vec(&filtered).unwrap_or_else(|_| b"[]".to_vec())
}

/// Default maximum HTTP request header block size (64 KiB).
const DEFAULT_MAX_HEAD_BYTES: usize = 64 * 1024;

/// Per-request listener, authentication, and HTTP framing policy enforced by [`HandlerHost`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestPolicy {
    /// Whether the connection arrived on the local admin Unix socket (`ADMIN_LISTENER`).
    /// When `false`, `/admin` and `/admin/*` paths are rejected with `404 Not Found`.
    pub is_admin: bool,
    /// Optional Bearer token required on `/v1/*` endpoints (`server_config.api_key`).
    pub api_key: Option<String>,
    /// Maximum permitted HTTP request body size in bytes (`0` disables the body size cap).
    pub max_request_body: usize,
    /// Maximum permitted HTTP request header block size in bytes (`0` uses 64 KiB default).
    pub max_request_head: usize,
}

impl Default for RequestPolicy {
    fn default() -> Self {
        Self {
            is_admin: true,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
        }
    }
}

/// Outcome of passing raw connection bytes through [`HandlerHost::accept`].
#[derive(Debug)]
pub enum AcceptedFrame {
    /// Incomplete wire frame; keep buffering inbound bytes.
    NeedMore,
    /// Immediate wire reply (e.g., `/health`, `/version`, `/v1/models`, `/metrics`, `/admin/query`,
    /// or a 4xx/401/404 response) that keeps the connection open.
    Reply { consumed: usize, bytes: Vec<u8> },
    /// Immediate wire reply followed by closing the connection (e.g., malformed HTTP `400`,
    /// oversized headers `431`, oversized payload `413`, or a response carrying `connection: close`).
    Close { consumed: usize, bytes: Vec<u8> },
    /// Complete compute request parsed from `bytes[..consumed]`; caller runs inference and passes
    /// emitted [`Output`]s to [`HandlerHost::respond`] using `key`.
    Compute {
        consumed: usize,
        key: String,
        request: Request,
    },
}

fn is_admin_path(path: &str) -> bool {
    path == "/admin" || path.starts_with("/admin/")
}

fn requires_api_key(path: &str) -> bool {
    path == "/v1" || path.starts_with("/v1/")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        diff |= lhs ^ rhs;
    }
    diff == 0
}

fn is_http_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn validate_request_line(line: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(line)
        .map_err(|error| format!("HTTP request line is not UTF-8: {error}"))?;
    let mut parts = text.split(' ');
    let method = parts
        .next()
        .filter(|part| !part.is_empty() && part.bytes().all(is_http_token))
        .ok_or_else(|| "invalid HTTP method".to_owned())?;
    let target = parts
        .next()
        .filter(|part| !part.is_empty() && !part.bytes().any(|b| b.is_ascii_control()))
        .ok_or_else(|| "invalid HTTP request target".to_owned())?;
    let version = parts
        .next()
        .ok_or_else(|| "missing HTTP version".to_owned())?;
    if parts.next().is_some() || !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(format!("unsupported HTTP version {version:?}"));
    }
    let _ = (method, target);
    Ok(())
}

/// Inspects raw HTTP headers before full body buffering to catch malformed headers, invalid
/// `Content-Length`, oversized declared bodies, and chunked transfer encoding early.
fn inspect_headers(head: &str) -> Result<(Option<usize>, bool), String> {
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| "empty HTTP request line".to_owned())?;
    validate_request_line(request_line.as_bytes())?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| format!("malformed HTTP header {line:?}"))?;
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() || !trimmed_name.bytes().all(is_http_token) {
            return Err(format!("invalid HTTP header name {name:?}"));
        }
        let trimmed_value = value.trim();
        if trimmed_name.eq_ignore_ascii_case("content-length") {
            let parsed: usize = trimmed_value
                .parse()
                .map_err(|error| format!("invalid Content-Length {trimmed_value:?}: {error}"))?;
            if let Some(prev) = content_length
                && prev != parsed
            {
                return Err("conflicting Content-Length headers".to_owned());
            }
            content_length = Some(parsed);
        } else if trimmed_name.eq_ignore_ascii_case("transfer-encoding")
            && trimmed_value.to_ascii_lowercase().contains("chunked")
        {
            chunked = true;
        }
    }
    Ok((content_length, chunked))
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => uniserve::handler::http::reason_phrase(status),
    }
}

fn http_error_response(status: u16, code: &str, message: &str, close: bool) -> Vec<u8> {
    let error_type = match status {
        401 => "authentication_error",
        500..=599 => "server_error",
        _ => "invalid_request_error",
    };
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "param": serde_json::Value::Null,
            "code": code,
        }
    })
    .to_string();
    let close_hdr = if close { "connection: close\r\n" } else { "" };
    format!(
        "HTTP/1.1 {status} {}\r\ncontent-type: application/json\r\n{close_hdr}content-length: {}\r\n\r\n{body}",
        reason_phrase(status),
        body.len(),
    )
    .into_bytes()
}

fn response_requests_close(wire: &[u8]) -> bool {
    let head_len = wire
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(wire.len());
    let Ok(head) = std::str::from_utf8(&wire[..head_len]) else {
        return false;
    };
    head.split("\r\n").skip(1).any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.trim().eq_ignore_ascii_case("connection")
                && value
                    .split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("close"))
        })
    })
}

/// Extracts the normalized request path from an HTTP/1.x request line (`METHOD /path?q HTTP/1.1\r\n`)
/// when the first line is complete. Returns `None` if `\r\n` has not arrived yet or `bytes` does
/// not begin with an HTTP request line whose target starts with `/`.
fn extract_http_path(bytes: &[u8]) -> Option<&str> {
    let line_end = bytes.windows(2).position(|window| window == b"\r\n")?;
    let line = std::str::from_utf8(&bytes[..line_end]).ok()?;
    let mut parts = line.split_whitespace();
    let _method = parts.next()?;
    let target = parts.next()?;
    let version = parts.next()?;
    if !version.starts_with("HTTP/") || !target.starts_with('/') {
        return None;
    }
    let path = target.split_once('?').map_or(target, |(path, _)| path);
    (!path.is_empty()).then_some(path)
}

/// Engine-hosted wasm protocol handler registry.
pub struct HandlerHost {
    registry: Registry,
    context: Arc<ArcSwap<HandlerContext>>,
    key: String,
    has_root_deployment_override: bool,
    unregistered: usize,
}

impl HandlerHost {
    /// Opens a handler host serving `key` (typically `"/"` for HTTP/1.1) over `uniserve-builtins`
    /// and an optional deployment `module`.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if `uniserve-builtins` or `module` fails to instantiate.
    pub fn new(
        module: Option<&Module>,
        key: impl Into<String>,
        context: HandlerContext,
    ) -> registry::Result<Self> {
        let shared = Arc::new(ArcSwap::from_pointee(context));
        let mut objects = Objects::new();
        objects.register_service::<dyn HandlerHostObject>(
            Box::new(SharedContext(Arc::clone(&shared))),
            Access::Read,
        );
        objects.register_service::<dyn ObservationObject>(
            Box::new(SharedContext(Arc::clone(&shared))),
            Access::Read,
        );
        let registry = Registry::with_builtins(module, objects, Budget::MODEL)?;
        let has_root_deployment_override = registry.resolves_in_deployment(INTERFACE, "/");
        Ok(Self {
            registry,
            context: shared,
            key: key.into(),
            has_root_deployment_override,
            unregistered: 0,
        })
    }

    /// Updates the served models, capabilities, or observation snapshots visible to handlers
    /// without acquiring any lock on the host-object read path.
    pub fn set_context(&self, context: HandlerContext) {
        self.context.store(Arc::new(context));
    }

    /// Number of times a faulting deployment handler or processor was unregistered back to
    /// `uniserve-builtins`.
    pub fn unregistered_count(&self) -> usize {
        self.unregistered
    }

    /// Whether a `Processor` implementation is registered for checkpoint `architecture`.
    pub fn has_processor(&self, architecture: &str) -> bool {
        self.registry.resolves(PROCESSOR_INTERFACE, architecture)
    }

    /// Renders chat/prompt `messages` through the wasm `Processor` registered for `architecture`,
    /// falling back to `uniserve-builtins` if a deployment override faults.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if no processor is registered or the fallback itself faults.
    pub fn render_processor(
        &mut self,
        architecture: &str,
        messages: &Messages,
    ) -> registry::Result<String> {
        match self.call_processor_render(architecture, messages) {
            Ok(rendered) => Ok(rendered),
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self
                    .registry
                    .resolves_in_deployment(PROCESSOR_INTERFACE, architecture) =>
            {
                if self.registry.unregister(PROCESSOR_INTERFACE, architecture) {
                    self.unregistered += 1;
                    self.call_processor_render(architecture, messages)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Parses generated `completion` text through the wasm `Processor` registered for
    /// `architecture`, falling back to `uniserve-builtins` if a deployment override faults.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if no processor is registered or the fallback itself faults.
    pub fn parse_processor(
        &mut self,
        architecture: &str,
        completion: &Completion,
    ) -> registry::Result<Vec<u8>> {
        match self.call_processor_parse(architecture, completion) {
            Ok(parsed) => Ok(parsed),
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self
                    .registry
                    .resolves_in_deployment(PROCESSOR_INTERFACE, architecture) =>
            {
                if self.registry.unregister(PROCESSOR_INTERFACE, architecture) {
                    self.unregistered += 1;
                    self.call_processor_parse(architecture, completion)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Resolves which registered `Handler` key handles `bytes`: if `bytes` begins with a complete
    /// HTTP request line whose path is covered by a registered handler (e.g. a deployment override
    /// at `/v1/echo` or `/v1/chat/completions`, or a built-in route such as `/v1/models`,
    /// `/v1/videos*`, `/metrics`, `/admin/query`), dispatches to that path; otherwise falls back
    /// to `self.key` (typically `"/"`, where `http-api` serves `/health`, `/version`, and 404s).
    fn resolve_key(&self, bytes: &[u8]) -> String {
        if let Some(path) = extract_http_path(bytes) {
            return self.resolve_key_for(path, true);
        }
        self.key.clone()
    }

    fn resolve_key_for(&self, path: &str, is_admin: bool) -> String {
        if (!is_admin && is_admin_path(path)) || !self.registry.resolves(INTERFACE, path) {
            return self.key.clone();
        }
        path.to_owned()
    }

    /// Feeds unread connection `bytes` into `Handler::accept` using default (unrestricted admin)
    /// policy.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the underlying handler itself refuses the frame or fails.
    pub fn accept(&mut self, bytes: &[u8]) -> registry::Result<AcceptedFrame> {
        self.accept_with(bytes, &RequestPolicy::default())
    }

    /// Feeds unread connection `bytes` into `Handler::accept` under `policy`, enforcing HTTP/1.1
    /// framing, header/body size limits, listener isolation for `/admin/*`, and Bearer API-key
    /// authentication for `/v1/*` before dispatching to any built-in or deployment handler.
    ///
    /// If a deployment override traps or faults, it is unregistered so the underlying built-in
    /// handler processes the same buffered bytes without failing the connection.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the underlying handler itself refuses the frame or fails.
    pub fn accept_with(
        &mut self,
        bytes: &[u8],
        policy: &RequestPolicy,
    ) -> registry::Result<AcceptedFrame> {
        if self.key == "/" && !self.has_root_deployment_override {
            if looks_like_dynamo_frame(bytes) && self.registry.resolves(INTERFACE, "/dynamo") {
                return self.dispatch_accept("/dynamo", bytes, false);
            }
            return self.accept_http_guarded(bytes, policy);
        }
        let key = self.resolve_key(bytes);
        self.dispatch_accept(&key, bytes, false)
    }

    fn accept_http_guarded(
        &mut self,
        bytes: &[u8],
        policy: &RequestPolicy,
    ) -> registry::Result<AcceptedFrame> {
        if bytes.is_empty() {
            return Ok(AcceptedFrame::NeedMore);
        }
        let head_limit = if policy.max_request_head > 0 {
            policy.max_request_head
        } else {
            DEFAULT_MAX_HEAD_BYTES
        };

        let Some(head_len) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            if bytes.len() > head_limit {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(
                        431,
                        "request_header_fields_too_large",
                        "HTTP request headers exceed maximum size",
                        true,
                    ),
                });
            }
            if let Some(nl) = bytes.iter().position(|&b| b == b'\n') {
                if nl == 0 || bytes[nl - 1] != b'\r' {
                    return Ok(AcceptedFrame::Close {
                        consumed: 0,
                        bytes: http_error_response(
                            400,
                            "bad_request",
                            "malformed HTTP request line",
                            true,
                        ),
                    });
                }
                if let Err(msg) = validate_request_line(&bytes[..nl - 1]) {
                    return Ok(AcceptedFrame::Close {
                        consumed: 0,
                        bytes: http_error_response(400, "bad_request", &msg, true),
                    });
                }
            }
            return Ok(AcceptedFrame::NeedMore);
        };

        if head_len > head_limit {
            return Ok(AcceptedFrame::Close {
                consumed: 0,
                bytes: http_error_response(
                    431,
                    "request_header_fields_too_large",
                    "HTTP request headers exceed maximum size",
                    true,
                ),
            });
        }
        let head_str = match std::str::from_utf8(&bytes[..head_len]) {
            Ok(head) => head,
            Err(error) => {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(
                        400,
                        "bad_request",
                        &format!("HTTP headers are not UTF-8: {error}"),
                        true,
                    ),
                });
            }
        };
        let (declared_length, chunked) = match inspect_headers(head_str) {
            Ok(pair) => pair,
            Err(msg) => {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(400, "bad_request", &msg, true),
                });
            }
        };
        if policy.max_request_body > 0 {
            if let Some(len) = declared_length
                && len > policy.max_request_body
            {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(
                        413,
                        "payload_too_large",
                        &format!(
                            "Request body exceeds maximum size of {} bytes",
                            policy.max_request_body
                        ),
                        true,
                    ),
                });
            }
            let raw_body_len = bytes.len().saturating_sub(head_len + 4);
            let chunked_cap = policy
                .max_request_body
                .saturating_add(policy.max_request_body / 8)
                .saturating_add(4096);
            if chunked && raw_body_len > chunked_cap {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(
                        413,
                        "payload_too_large",
                        &format!(
                            "Request body exceeds maximum size of {} bytes",
                            policy.max_request_body
                        ),
                        true,
                    ),
                });
            }
        }

        let (consumed, req) = match uniserve::handler::http::parse_request(bytes) {
            Ok(Some(pair)) => pair,
            Ok(None) => return Ok(AcceptedFrame::NeedMore),
            Err(error) => {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: http_error_response(400, "bad_request", &error.to_string(), true),
                });
            }
        };
        if policy.max_request_body > 0 && req.body().len() > policy.max_request_body {
            return Ok(AcceptedFrame::Close {
                consumed: 0,
                bytes: http_error_response(
                    413,
                    "payload_too_large",
                    &format!(
                        "Request body exceeds maximum size of {} bytes",
                        policy.max_request_body
                    ),
                    true,
                ),
            });
        }

        let client_close = req.header("connection").is_some_and(|value| {
            value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("close"))
        });
        let path = req.path_only();

        // Listener isolation: `/admin` and `/admin/*` are served exclusively on `ADMIN_LISTENER`.
        if !policy.is_admin && is_admin_path(path) {
            let reply = http_error_response(
                404,
                "route_not_found",
                &format!("no route serves {} {path}", req.method()),
                client_close,
            );
            return Ok(if client_close {
                AcceptedFrame::Close {
                    consumed,
                    bytes: reply,
                }
            } else {
                AcceptedFrame::Reply {
                    consumed,
                    bytes: reply,
                }
            });
        }

        // Bearer authentication on `/v1/*` routes runs before path-key dispatch so neither direct
        // built-in routes nor deployment overrides can bypass `server_config.api_key`.
        if let Some(expected) = policy.api_key.as_deref().filter(|key| !key.is_empty())
            && requires_api_key(path)
        {
            let authorized = req
                .header("authorization")
                .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
                .is_some_and(|token| constant_time_eq(token.as_bytes(), expected.as_bytes()));
            if !authorized {
                let reply = http_error_response(
                    401,
                    "invalid_api_key",
                    "Incorrect or missing API key",
                    client_close,
                );
                return Ok(if client_close {
                    AcceptedFrame::Close {
                        consumed,
                        bytes: reply,
                    }
                } else {
                    AcceptedFrame::Reply {
                        consumed,
                        bytes: reply,
                    }
                });
            }
        }

        let key = self.resolve_key_for(path, policy.is_admin);
        self.dispatch_accept(&key, &bytes[..consumed], client_close)
    }

    fn dispatch_accept(
        &mut self,
        key: &str,
        bytes: &[u8],
        client_close: bool,
    ) -> registry::Result<AcceptedFrame> {
        let result = self.call_accept(key, bytes);
        let accepted = match result {
            Ok(ok) => ok,
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self.registry.resolves_in_deployment(INTERFACE, key) =>
            {
                if self.registry.unregister(INTERFACE, key) {
                    self.unregistered += 1;
                    if key == "/" {
                        self.has_root_deployment_override =
                            self.registry.resolves_in_deployment(INTERFACE, "/");
                    }
                    self.call_accept(key, bytes)?
                } else {
                    return Err(err);
                }
            }
            Err(err) => return Err(err),
        };

        let Some((consumed, request)) = accepted else {
            return Ok(AcceptedFrame::NeedMore);
        };
        if let Some(Action::Reply(reply)) = request.action() {
            let reply_bytes = reply.clone();
            if client_close || response_requests_close(&reply_bytes) {
                return Ok(AcceptedFrame::Close {
                    consumed,
                    bytes: reply_bytes,
                });
            }
            return Ok(AcceptedFrame::Reply {
                consumed,
                bytes: reply_bytes,
            });
        }

        // When invoked via the daemon's video bridge, resolve `/v1/videos*` actions directly
        // through wasm `openai::Videos::respond` (or emit a `VideoDispatch` envelope for `serve.rs`
        // to submit `Request::Diffusion`, cancel a running job, or stream `MappedMedia`).
        if matches!(
            request.action(),
            Some(
                Action::Video { .. }
                    | Action::List
                    | Action::Retrieve(_)
                    | Action::Cancel(_)
                    | Action::Content(_)
            )
        ) {
            let ctx = self.context.load();
            if let Some(bridge) = extract_video_bridge(&ctx.capabilities) {
                return self.handle_video_action(key, consumed, &request, &bridge, client_close);
            }
        }

        Ok(AcceptedFrame::Compute {
            consumed,
            key: key.to_owned(),
            request,
        })
    }

    fn handle_video_action(
        &mut self,
        key: &str,
        consumed: usize,
        request: &Request,
        bridge: &VideoBridgeContext,
        client_close: bool,
    ) -> registry::Result<AcceptedFrame> {
        let reply_frame = |bytes: Vec<u8>| {
            if client_close || response_requests_close(&bytes) {
                AcceptedFrame::Close { consumed, bytes }
            } else {
                AcceptedFrame::Reply { consumed, bytes }
            }
        };

        if !bridge.serves_video {
            let wire = self.respond_without_probe(
                key,
                request,
                &[Output::Failed(Failure {
                    status: 404,
                    code: "route_not_found".to_owned(),
                    message: "this deployment does not serve video generation".to_owned(),
                    param: None,
                })],
            )?;
            return Ok(reply_frame(wire));
        }

        match request.action() {
            Some(Action::List) => {
                let outputs: Vec<Output> = bridge
                    .jobs
                    .iter()
                    .map(|entry| Output::Job(Box::new(entry.job.clone())))
                    .collect();
                let wire = self.respond_without_probe(key, request, &outputs)?;
                Ok(reply_frame(wire))
            }
            Some(Action::Retrieve(id)) => {
                let outputs = match bridge.jobs.iter().find(|entry| entry.job.id == *id) {
                    Some(entry) => vec![Output::Job(Box::new(entry.job.clone()))],
                    None => vec![Output::Failed(Failure {
                        status: 404,
                        code: "video_not_found".to_owned(),
                        message: format!("video job {id:?} was not found"),
                        param: Some("video_id".to_owned()),
                    })],
                };
                let wire = self.respond_without_probe(key, request, &outputs)?;
                Ok(reply_frame(wire))
            }
            Some(Action::Cancel(id)) => {
                let Some(entry) = bridge.jobs.iter().find(|entry| entry.job.id == *id) else {
                    let wire = self.respond_without_probe(
                        key,
                        request,
                        &[Output::Failed(Failure {
                            status: 404,
                            code: "video_not_found".to_owned(),
                            message: format!("video job {id:?} was not found"),
                            param: Some("video_id".to_owned()),
                        })],
                    )?;
                    return Ok(reply_frame(wire));
                };
                let response = self.respond_without_probe(
                    key,
                    request,
                    &[Output::Job(Box::new(entry.job.clone()))],
                )?;
                let close_after = client_close || response_requests_close(&response);
                Ok(AcceptedFrame::Reply {
                    consumed,
                    bytes: encode_video_dispatch(&VideoDispatch::Cancel {
                        id: id.clone(),
                        response,
                        close_after,
                    }),
                })
            }
            Some(Action::Content(id)) => {
                let Some(entry) = bridge.jobs.iter().find(|entry| entry.job.id == *id) else {
                    let wire = self.respond_without_probe(
                        key,
                        request,
                        &[Output::Failed(Failure {
                            status: 404,
                            code: "video_not_found".to_owned(),
                            message: format!("video job {id:?} was not found"),
                            param: Some("video_id".to_owned()),
                        })],
                    )?;
                    return Ok(reply_frame(wire));
                };
                let (Some(content_type), Some(length)) =
                    (entry.content_type.as_ref(), entry.content_length)
                else {
                    let (status, code, message) = match entry.job.status {
                        JobStatus::Failed => (
                            409,
                            "video_failed",
                            entry
                                .job
                                .error
                                .as_ref()
                                .map_or_else(
                                    || format!("video job {id:?} failed"),
                                    |err| err.message.clone(),
                                ),
                        ),
                        _ => (
                            409,
                            "video_not_ready",
                            format!("video job {id:?} is not completed yet"),
                        ),
                    };
                    let wire = self.respond_without_probe(
                        key,
                        request,
                        &[Output::Failed(Failure {
                            status,
                            code: code.to_owned(),
                            message,
                            param: Some("video_id".to_owned()),
                        })],
                    )?;
                    return Ok(reply_frame(wire));
                };
                let head = self.respond_without_probe(
                    key,
                    request,
                    &[
                        Output::Job(Box::new(entry.job.clone())),
                        Output::Media {
                            content_type: content_type.clone(),
                            length,
                        },
                    ],
                )?;
                let close_after = client_close || response_requests_close(&head);
                Ok(AcceptedFrame::Reply {
                    consumed,
                    bytes: encode_video_dispatch(&VideoDispatch::Content {
                        id: id.clone(),
                        head,
                        close_after,
                    }),
                })
            }
            Some(Action::Video { content_type, body }) => {
                match lower_video_request(content_type, body, bridge) {
                    Ok((job, diffusion)) => {
                        let accepted_req = request.clone().accepted();
                        let queued_response = if request.is_background() {
                            self.respond_without_probe(
                                key,
                                &accepted_req,
                                &[Output::Job(Box::new(job.clone()))],
                            )?
                        } else {
                            Vec::new()
                        };
                        let wire_req = EngineRequest::Diffusion(Box::new(diffusion)).encode_wire();
                        let close_after = client_close
                            || (!queued_response.is_empty()
                                && response_requests_close(&queued_response));
                        Ok(AcceptedFrame::Reply {
                            consumed,
                            bytes: encode_video_dispatch(&VideoDispatch::Submit {
                                background: request.is_background(),
                                job: Box::new(job),
                                diffusion_request: wire_req,
                                queued_response,
                                close_after,
                            }),
                        })
                    }
                    Err(failure) => {
                        let wire = self.respond_without_probe(
                            key,
                            request,
                            &[Output::Failed(failure)],
                        )?;
                        Ok(reply_frame(wire))
                    }
                }
            }
            _ => Ok(AcceptedFrame::Compute {
                consumed,
                key: key.to_owned(),
                request: request.clone(),
            }),
        }
    }

    /// Formats `outputs` for `request` into outbound wire bytes via `Handler::respond` at `key`
    /// and closes `Handler::respond` probe spans for token/finished outputs so `request-probes`
    /// observes every response path.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the handler traps without a fallback registration.
    pub fn respond(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Vec<u8>> {
        let bytes = self.respond_without_probe(key, request, outputs)?;
        emit_respond_spans_for_outputs(request, outputs);
        Ok(bytes)
    }

    /// Formats `outputs` for `request` without emitting an automatic `Handler::respond` probe
    /// span. Used by `ChatEngine::format_events`, which closes exact per-token and completion
    /// spans synchronously via [`close_respond_span_sync`].
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the handler traps without a fallback registration.
    pub(crate) fn respond_without_probe(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Vec<u8>> {
        let result = self.call_respond(key, request, outputs);
        match result {
            Ok(bytes) => Ok(bytes),
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self.registry.resolves_in_deployment(INTERFACE, key) =>
            {
                if self.registry.unregister(INTERFACE, key) {
                    self.unregistered += 1;
                    if key == "/" {
                        self.has_root_deployment_override =
                            self.registry.resolves_in_deployment(INTERFACE, "/");
                    }
                    self.call_respond(key, request, outputs)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    fn call_accept(&mut self, key: &str, bytes: &[u8]) -> registry::Result<Option<(usize, Request)>> {
        self.registry.call(INTERFACE, key, ACCEPT, &(bytes,))
    }

    fn call_respond(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Vec<u8>> {
        self.registry
            .call(INTERFACE, key, RESPOND, &(request, outputs))
    }

    fn call_processor_render(
        &mut self,
        architecture: &str,
        messages: &Messages,
    ) -> registry::Result<String> {
        self.registry
            .call(PROCESSOR_INTERFACE, architecture, PROCESSOR_RENDER, &(messages,))
    }

    fn call_processor_parse(
        &mut self,
        architecture: &str,
        completion: &Completion,
    ) -> registry::Result<Vec<u8>> {
        self.registry.call(
            PROCESSOR_INTERFACE,
            architecture,
            PROCESSOR_PARSE,
            &(completion,),
        )
    }
}

/// Parses a JSON or `multipart/form-data` `/v1/videos*` body, validates its parameters against
/// the deployment's video configuration/denoiser rules, and lowers it to a [`DiffusionRequest`]
/// plus its initial OpenAI [`Job`] record.
fn lower_video_request(
    content_type: &str,
    body: &[u8],
    bridge: &VideoBridgeContext,
) -> Result<(Job, DiffusionRequest), Failure> {
    let invalid = |param: Option<&str>, message: String| Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message,
        param: param.map(str::to_owned),
    };

    let doc: serde_json::Value = if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        parse_multipart_video_form(content_type, body)
            .map_err(|msg| invalid(None, msg))?
    } else {
        serde_json::from_slice(body)
            .map_err(|err| invalid(None, format!("invalid JSON video request body: {err}")))?
    };
    let obj = doc
        .as_object()
        .ok_or_else(|| invalid(None, "video request body must be a JSON object".to_owned()))?;

    let prompt = obj
        .get("prompt")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| invalid(Some("prompt"), "prompt must be a non-empty string".to_owned()))?;

    if obj.get("negative_prompt").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            Some("negative_prompt"),
            "negative_prompt is not supported on this distilled schedule".to_owned(),
        ));
    }
    if obj.get("guidance_scale").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            Some("guidance_scale"),
            "guidance_scale is not supported on this distilled schedule".to_owned(),
        ));
    }

    let denoiser = bridge
        .video_denoiser_b64
        .as_deref()
        .and_then(|b64| base64::engine::general_purpose::STANDARD.decode(b64).ok())
        .and_then(|bytes| processing::minimax_h3::DenoiserInfo::decode(&bytes).ok());

    let served_sizes: Vec<(u32, u32)> = if let Some(info) = &denoiser {
        info.resolutions
            .iter()
            .map(|r| (r.resolution.width, r.resolution.height))
            .collect()
    } else {
        bridge
            .sizes
            .iter()
            .filter_map(|s| parse_size_str(s))
            .collect()
    };

    let (width, height) = match obj.get("size").and_then(serde_json::Value::as_str) {
        Some(raw_size) => {
            let parsed = parse_size_str(raw_size).ok_or_else(|| {
                invalid(
                    Some("size"),
                    format!("size must be WxH positive integers, got {raw_size:?}"),
                )
            })?;
            if !served_sizes.is_empty() && !served_sizes.contains(&parsed) {
                let allowed: Vec<String> = served_sizes
                    .iter()
                    .map(|(w, h)| format!("{w}x{h}"))
                    .collect();
                return Err(invalid(
                    Some("size"),
                    format!(
                        "{raw_size} is not served; this deployment serves {}",
                        allowed.join(", ")
                    ),
                ));
            }
            parsed
        }
        None => served_sizes.first().copied().unwrap_or((1344, 768)),
    };

    let default_fps = bridge.fps.unwrap_or(processing::minimax_h3::FPS);
    let fps = match obj.get("fps").and_then(json_as_u32) {
        Some(value) if value != default_fps => {
            return Err(invalid(
                Some("fps"),
                format!("this deployment generates {default_fps} frames per second"),
            ));
        }
        Some(value) => value,
        None => default_fps,
    };

    let max_seconds = bridge
        .max_seconds
        .unwrap_or(processing::minimax_h3::MAX_SECONDS);
    let total_steps = denoiser
        .as_ref()
        .map(processing::minimax_h3::DenoiserInfo::denoise_steps)
        .or(bridge.denoise_steps)
        .unwrap_or(8);

    if let Some(steps) = obj.get("num_inference_steps").and_then(json_as_u32)
        && steps != total_steps
    {
        return Err(invalid(
            Some("num_inference_steps"),
            format!("this deployment's schedule runs {total_steps} denoiser evaluations"),
        ));
    }

    let num_frames = if let Some(frames) = obj.get("num_frames").and_then(json_as_u32) {
        if !processing::minimax_h3::FRAMES.is_legal(frames) {
            return Err(invalid(
                Some("num_frames"),
                format!("{frames} is not a legal frame count (must satisfy 17n + 5 >= 22)"),
            ));
        }
        let max_frames =
            processing::minimax_h3::FRAMES.align_up(processing::requested_frames(max_seconds, fps));
        if frames > max_frames {
            return Err(invalid(
                Some("num_frames"),
                format!("num_frames {frames} exceeds maximum {max_frames} for {max_seconds}s"),
            ));
        }
        frames
    } else {
        let seconds = obj
            .get("seconds")
            .and_then(json_as_f64)
            .unwrap_or_else(|| processing::minimax_h3::MIN_SECONDS.min(max_seconds));
        if !seconds.is_finite() || seconds <= 0.0 || seconds > max_seconds {
            return Err(invalid(
                Some("seconds"),
                format!("seconds must be positive and at most {max_seconds}, got {seconds}"),
            ));
        }
        processing::minimax_h3::FRAMES.align_up(processing::requested_frames(seconds, fps))
    };

    let seed = obj
        .get("seed")
        .and_then(json_as_u64)
        .unwrap_or_else(next_video_seed);
    let prompt_token_ids: Vec<u32> = prompt
        .bytes()
        .map(|byte| u32::from(byte).saturating_add(1))
        .collect();
    let conditioning = proto::video::Conditions {
        conditions: Vec::new(),
        prompt_tokens: u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX),
        vision_spans: Vec::new(),
    }
    .encode();
    let video_units = processing::minimax_h3::FRAMES.units(num_frames).max(1);

    let diffusion = DiffusionRequest {
        request_id: RequestId(0),
        trace: 0,
        prompt_token_ids,
        conditioning,
        conditions: Vec::new(),
        media: Vec::new(),
        priority: 0,
        sampling: DiffusionSamplingParams {
            num_frames,
            video_units,
            seed,
            width,
            height,
            condition_rows: 0,
        },
        trajectory: Trajectory::default(),
        encoder_inputs: None,
    };
    diffusion
        .validate()
        .map_err(|err| invalid(None, err.to_string()))?;

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = VIDEO_COUNTER.fetch_add(1, Ordering::Relaxed);
    let model = obj
        .get("model")
        .and_then(serde_json::Value::as_str)
        .filter(|m| !m.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| bridge.model.clone());
    let job = Job {
        id: format!("video_{now_secs}_{seq:04x}"),
        model,
        created_at: now_secs,
        completed_at: None,
        expires_at: None,
        seconds: format!("{:.2}", f64::from(num_frames) / f64::from(fps)),
        num_frames,
        fps,
        size: format!("{width}x{height}"),
        status: JobStatus::Queued,
        phase: Some("queued".to_owned()),
        completed_steps: 0,
        total_steps,
        inference_time_s: None,
        stage_durations: None,
        error: None,
    };
    Ok((job, diffusion))
}

fn parse_size_str(raw: &str) -> Option<(u32, u32)> {
    let (w, h) = raw.split_once('x').or_else(|| raw.split_once('X'))?;
    let width: u32 = w.trim().parse().ok()?;
    let height: u32 = h.trim().parse().ok()?;
    (width > 0 && height > 0).then_some((width, height))
}

fn json_as_u32(val: &serde_json::Value) -> Option<u32> {
    val.as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u32>().ok()))
}

fn json_as_u64(val: &serde_json::Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_i64().and_then(|v| u64::try_from(v).ok()))
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn json_as_f64(val: &serde_json::Value) -> Option<f64> {
    val.as_f64()
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

fn next_video_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = VIDEO_COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn parse_multipart_video_form(
    content_type: &str,
    body: &[u8],
) -> Result<serde_json::Value, String> {
    let boundary = content_type
        .split(';')
        .skip(1)
        .find_map(|param| {
            let (k, v) = param.trim().split_once('=')?;
            k.trim()
                .eq_ignore_ascii_case("boundary")
                .then(|| v.trim().trim_matches('"'))
        })
        .filter(|b| !b.is_empty())
        .ok_or_else(|| "multipart/form-data request is missing boundary".to_owned())?;

    let delimiter = format!("--{boundary}");
    let text = std::str::from_utf8(body)
        .map_err(|err| format!("multipart/form-data body is not UTF-8: {err}"))?;
    let mut map = serde_json::Map::new();
    for part in text.split(&delimiter).skip(1) {
        let part = part.strip_prefix("\r\n").unwrap_or(part);
        if part.starts_with("--") || part.is_empty() {
            continue;
        }
        let Some((headers, value)) = part.split_once("\r\n\r\n") else {
            continue;
        };
        let value = value.strip_suffix("\r\n").unwrap_or(value);
        let name = headers.split("\r\n").find_map(|line| {
            let (hname, hval) = line.split_once(':')?;
            if !hname.trim().eq_ignore_ascii_case("content-disposition") {
                return None;
            }
            hval.split(';').find_map(|item| {
                let (k, v) = item.trim().split_once('=')?;
                (k.trim() == "name").then(|| v.trim().trim_matches('"').to_owned())
            })
        });
        if let Some(name) = name {
            map.insert(name, serde_json::Value::String(value.to_owned()));
        }
    }
    Ok(serde_json::Value::Object(map))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_http_path_strips_query_and_handles_incomplete_lines() {
        assert_eq!(
            extract_http_path(b"POST /v1/echo?x=1&y=2 HTTP/1.1\r\nHost: local\r\n\r\n"),
            Some("/v1/echo")
        );
        assert_eq!(
            extract_http_path(b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\n\r\n"),
            Some("/admin/query")
        );
        assert_eq!(
            extract_http_path(b"GET /health HTTP/1.1\r\n"),
            Some("/health")
        );
        // Incomplete request line (no CRLF yet) falls back cleanly.
        assert_eq!(extract_http_path(b"POST /v1/echo HTTP/1.1"), None);
        // Non-HTTP wire payloads fall back cleanly.
        assert_eq!(extract_http_path(b"\x00\x01\x02\r\n"), None);
        assert_eq!(extract_http_path(b"PING foo BAR\r\n"), None);
    }

    #[test]
    fn handler_host_dispatches_builtin_routes_by_path_with_root_fallback() {
        let mut host = HandlerHost::new(
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: br#"{"video":{},"video_jobs":{}}"#.to_vec(),
                stats_json: br#"[]"#.to_vec(),
                events_json: br#"[]"#.to_vec(),
            },
        )
        .expect("instantiate HandlerHost");

        // Paths covered directly in `uniserve-builtins` resolve to their exact path key.
        assert_eq!(
            host.resolve_key(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n"),
            "/v1/chat/completions"
        );
        assert_eq!(
            host.resolve_key(b"GET /v1/models HTTP/1.1\r\n\r\n"),
            "/v1/models"
        );
        assert_eq!(
            host.resolve_key(b"POST /v1/videos/sync HTTP/1.1\r\n\r\n"),
            "/v1/videos/sync"
        );
        assert_eq!(
            host.resolve_key(b"GET /v1/capabilities HTTP/1.1\r\n\r\n"),
            "/v1/capabilities"
        );
        assert_eq!(
            host.resolve_key(b"GET /metrics HTTP/1.1\r\n\r\n"),
            "/metrics"
        );
        assert_eq!(
            host.resolve_key(b"GET /admin/query?q=SHOW%20TABLES HTTP/1.1\r\n\r\n"),
            "/admin/query"
        );

        // Paths served by root `http-api` (`/health`, `/version`, unknown 404) fall back to `/`.
        assert_eq!(host.resolve_key(b"GET /health HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /version HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /v1/unknown HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /hea"), "/");

        // Verify live responses for root fallback and direct paths.
        match host
            .accept(b"GET /version HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("\"version\""), "{text}");
            }
            other => panic!("expected /version reply, got {other:?}"),
        }

        match host
            .accept(b"GET /v1/unknown HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 404 Not Found\r\n"), "{text}");
            }
            other => panic!("expected 404 reply, got {other:?}"),
        }

        let body = br#"{"model":"qwen3-test","messages":[{"role":"user","content":"hi"}]}"#;
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            std::str::from_utf8(body).unwrap()
        );
        match host.accept(chat_req.as_bytes()).unwrap() {
            AcceptedFrame::Compute { key, consumed, .. } => {
                assert_eq!(key, "/v1/chat/completions");
                assert_eq!(consumed, chat_req.len());
            }
            other => panic!("expected Compute frame, got {other:?}"),
        }
    }

    #[test]
    fn observation_snapshot_filters_stats_by_name_and_events_by_kind_id_limit() {
        let stats = br#"[
            {"time":1,"name":"uniserve_requests_admitted_total","labels":{},"value":1.0,"revision":1},
            {"time":2,"name":"uniserve_requests_running","labels":{},"value":0.0,"revision":1},
            {"time":3,"name":"uniserve_requests_admitted_total","labels":{},"value":2.0,"revision":2}
        ]"#;
        let filtered_stats = filter_stats_json(stats, &["uniserve_requests_admitted_total".into()]);
        let parsed: Vec<serde_json::Value> = serde_json::from_slice(&filtered_stats).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(
            parsed
                .iter()
                .all(|r| r["name"] == "uniserve_requests_admitted_total")
        );

        let events = br#"[
            {"id":1,"time":10,"kind":"request","labels":{},"fields":{},"revision":1},
            {"id":2,"time":20,"kind":"log","labels":{},"fields":{},"revision":1},
            {"id":3,"time":30,"kind":"request","labels":{},"fields":{},"revision":1},
            {"id":4,"time":40,"kind":"request","labels":{},"fields":{},"revision":1}
        ]"#;
        let filtered_events = filter_events_json(events, &["request".into()], 1, 1);
        let parsed_ev: Vec<serde_json::Value> = serde_json::from_slice(&filtered_events).unwrap();
        assert_eq!(parsed_ev.len(), 1);
        assert_eq!(parsed_ev[0]["id"], 3);
    }

    #[test]
    fn request_policy_isolates_admin_enforces_api_key_limits_and_rejects_malformed_http() {
        let mut host = HandlerHost::new(
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: br#"{"video":{},"video_jobs":{}}"#.to_vec(),
                stats_json: br#"[{"time":1,"name":"request_success_total","instrument":"counter","labels":{},"value":7.0,"histogram":null,"revision":1}]"#.to_vec(),
                events_json: br#"[{"id":1,"time":10,"kind":"step","labels":{},"fields":{},"revision":1}]"#.to_vec(),
            },
        )
        .expect("instantiate HandlerHost");

        let public_policy = RequestPolicy {
            is_admin: false,
            api_key: Some("top-secret".to_owned()),
            max_request_body: 128,
            max_request_head: 1024,
        };
        let admin_policy = RequestPolicy {
            is_admin: true,
            api_key: Some("top-secret".to_owned()),
            max_request_body: 128,
            max_request_head: 1024,
        };

        // 1. Listener isolation: `/admin/query` is 404 on public listener, 200 on admin listener.
        let sql_body = b"SELECT name, value FROM stats";
        let sql_req = format!(
            "POST /admin/query HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            sql_body.len(),
            std::str::from_utf8(sql_body).unwrap()
        );
        match host.accept_with(sql_req.as_bytes(), &public_policy).unwrap() {
            AcceptedFrame::Reply { consumed, bytes } => {
                assert_eq!(consumed, sql_req.len());
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 404 Not Found\r\n"), "{text}");
            }
            other => panic!("expected 404 on public /admin/query, got {other:?}"),
        }
        match host.accept_with(sql_req.as_bytes(), &admin_policy).unwrap() {
            AcceptedFrame::Reply { consumed, bytes } => {
                assert_eq!(consumed, sql_req.len());
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("request_success_total"), "{text}");
            }
            other => panic!("expected 200 on admin /admin/query, got {other:?}"),
        }

        // 2. API key enforcement on `/v1/*` routes (both direct built-in paths and chat compute),
        //    while `/health` and `/metrics` remain accessible without a key.
        match host
            .accept_with(b"GET /v1/models HTTP/1.1\r\nHost: local\r\n\r\n", &public_policy)
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{text}");
            }
            other => panic!("expected 401 for missing api_key on /v1/models, got {other:?}"),
        }
        match host
            .accept_with(
                b"GET /v1/models HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer wrong\r\n\r\n",
                &public_policy,
            )
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{text}");
            }
            other => panic!("expected 401 for wrong api_key, got {other:?}"),
        }
        match host
            .accept_with(
                b"GET /v1/models HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer top-secret\r\n\r\n",
                &public_policy,
            )
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("qwen3-test"), "{text}");
            }
            other => panic!("expected 200 for valid Bearer token, got {other:?}"),
        }
        let chat_body = br#"{"model":"qwen3-test","messages":[{"role":"user","content":"hi"}]}"#;
        let chat_no_auth = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            chat_body.len(),
            std::str::from_utf8(chat_body).unwrap()
        );
        match host.accept_with(chat_no_auth.as_bytes(), &public_policy).unwrap() {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{text}");
            }
            other => panic!("expected 401 for unauthenticated chat, got {other:?}"),
        }
        for open_req in [
            b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n".as_slice(),
            b"GET /metrics HTTP/1.1\r\nHost: local\r\n\r\n".as_slice(),
        ] {
            match host.accept_with(open_req, &public_policy).unwrap() {
                AcceptedFrame::Reply { bytes, .. } => {
                    let text = String::from_utf8_lossy(&bytes);
                    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                }
                other => panic!("expected 200 on unauthenticated probe route, got {other:?}"),
            }
        }

        // 3. Malformed HTTP returns `AcceptedFrame::Close` with 400 Bad Request + connection: close.
        for bad in [
            b"GARBAGE\r\n".as_slice(),
            b"GARBAGE\r\n\r\n".as_slice(),
            b"GET /health HTTP/9.9\r\n\r\n".as_slice(),
            b"GET /health HTTP/1.1\r\nBrokenHeaderNoColon\r\n\r\n".as_slice(),
            b"POST /health HTTP/1.1\r\nContent-Length: abc\r\n\r\n".as_slice(),
        ] {
            match host.accept_with(bad, &public_policy).unwrap() {
                AcceptedFrame::Close { consumed, bytes } => {
                    assert_eq!(consumed, 0);
                    let text = String::from_utf8_lossy(&bytes);
                    assert!(
                        text.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                        "expected 400 for {bad:?}, got:\n{text}"
                    );
                    assert!(text.contains("connection: close"), "{text}");
                }
                other => panic!("expected Close(400) for {bad:?}, got {other:?}"),
            }
        }

        // 4. Oversized body (declared Content-Length > max_request_body) returns Close(413)
        //    immediately even before body bytes arrive.
        let huge_req = b"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer top-secret\r\nContent-Length: 9999\r\n\r\n";
        match host.accept_with(huge_req, &public_policy).unwrap() {
            AcceptedFrame::Close { consumed, bytes } => {
                assert_eq!(consumed, 0);
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"), "{text}");
                assert!(text.contains("connection: close"), "{text}");
            }
            other => panic!("expected Close(413) for oversized Content-Length, got {other:?}"),
        }
    }

    #[test]
    fn handler_host_closes_respond_spans_for_request_probes() {
        crate::probes::start(None);
        assert!(
            crate::probes::attached("Handler::respond"),
            "request-probes must attach to Handler::respond"
        );

        let samples_first = close_respond_span_sync(RespondSpan {
            request_id: 42,
            priority: 0,
            arrived_at: 1_000_000,
            admitted_at: 2_000_000,
            emitted_at: 1_000_000,
            end_ns: 10_000_000,
            prompt: 8,
            generated: 1,
            pending: 1,
            tokens: vec![99],
        });
        assert!(
            samples_first
                .iter()
                .any(|s| s.name == "time_to_first_token_seconds"),
            "expected TTFT sample, got {samples_first:?}"
        );

        let samples_done = close_respond_span_sync(RespondSpan {
            request_id: 42,
            priority: 0,
            arrived_at: 1_000_000,
            admitted_at: 2_000_000,
            emitted_at: 10_000_000,
            end_ns: 20_000_000,
            prompt: 8,
            generated: 1,
            pending: 0,
            tokens: Vec::new(),
        });
        assert!(
            samples_done
                .iter()
                .any(|s| s.name == "request_success_total"),
            "expected request_success_total sample, got {samples_done:?}"
        );
        assert!(
            samples_done
                .iter()
                .any(|s| s.name == "e2e_request_latency_seconds"),
            "expected e2e_request_latency_seconds sample, got {samples_done:?}"
        );
    }

    #[test]
    fn handler_host_dispatches_dynamo_frames_and_builtin_processors() {
        let mut host = HandlerHost::new(None, "/", HandlerContext::default())
            .expect("instantiate HandlerHost");

        // Built-in `Processor` registrations are callable by checkpoint architecture.
        assert!(host.has_processor("Qwen3ForCausalLM"));
        assert!(host.has_processor("MiniMaxH3ModularPipeline"));
        let messages = Messages::new(
            serde_json::json!({
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"enable_thinking": false}
            })
            .to_string()
            .into_bytes(),
        );
        let rendered = host
            .render_processor("Qwen3ForCausalLM", &messages)
            .expect("QwenProcessor renders prompt");
        assert!(rendered.contains("<|im_start|>user\nhello<|im_end|>"), "{rendered}");

        let completion = Completion::new("<think>step</think>\nworld".to_owned(), true);
        let parsed_bytes = host
            .parse_processor("Qwen3ForCausalLM", &completion)
            .expect("QwenProcessor parses completion");
        let parsed: serde_json::Value = serde_json::from_slice(&parsed_bytes).unwrap();
        assert_eq!(parsed["reasoning_content"], "step");
        assert_eq!(parsed["content"], "world");

        // Binary Dynamo request-plane frame routes through `/dynamo` automatically.
        let control = serde_json::json!({
            "id": "ctx-9",
            "payload_codec": "json",
            "connection_info": {"transport": "tcp_server", "info": "{}"}
        });
        let body = serde_json::json!({
            "token_ids": [10, 20, 30],
            "stop_conditions": {"max_tokens": 4}
        });
        let ctrl_bytes = serde_json::to_vec(&control).unwrap();
        let body_bytes = serde_json::to_vec(&body).unwrap();
        let mut two_part = Vec::new();
        two_part.extend_from_slice(&(ctrl_bytes.len() as u64).to_be_bytes());
        two_part.extend_from_slice(&(body_bytes.len() as u64).to_be_bytes());
        two_part.extend_from_slice(&0u64.to_be_bytes());
        two_part.extend_from_slice(&ctrl_bytes);
        two_part.extend_from_slice(&body_bytes);

        let path = b"1/dynamo/backend/generate";
        let hdrs = b"{}";
        let mut frame = Vec::new();
        frame.extend_from_slice(&(path.len() as u16).to_be_bytes());
        frame.extend_from_slice(path);
        frame.extend_from_slice(&(hdrs.len() as u16).to_be_bytes());
        frame.extend_from_slice(hdrs);
        frame.extend_from_slice(&(two_part.len() as u32).to_be_bytes());
        frame.extend_from_slice(&two_part);

        match host.accept(&frame).expect("accept Dynamo frame") {
            AcceptedFrame::Compute {
                consumed,
                key,
                request,
            } => {
                assert_eq!(consumed, frame.len());
                assert_eq!(key, "/dynamo");
                assert!(request.is_streamed());
                let Some(Action::Chat(chat_body)) = request.action() else {
                    panic!("expected Action::Chat from DynamoHandler");
                };
                let doc: serde_json::Value = serde_json::from_slice(chat_body).unwrap();
                assert_eq!(doc["prompt_token_ids"], serde_json::json!([10, 20, 30]));
            }
            other => panic!("expected Compute from Dynamo frame, got {other:?}"),
        }
    }

    #[test]
    fn handler_host_wires_video_endpoints_and_capabilities_through_openai_wasm() {
        let existing_job = Job {
            id: "video_job_1".to_owned(),
            model: "minimax-h3".to_owned(),
            created_at: 1_700_000_000,
            completed_at: Some(1_700_000_012),
            expires_at: Some(1_700_003_612),
            seconds: "5.17".to_owned(),
            num_frames: 124,
            fps: 24,
            size: "1344x768".to_owned(),
            status: JobStatus::Completed,
            phase: None,
            completed_steps: 8,
            total_steps: 8,
            inference_time_s: Some(11.2),
            stage_durations: None,
            error: None,
        };
        let video_caps = serde_json::json!({
            "video_jobs": {"retention_seconds": 3600, "max_bytes": 1_073_741_824u64},
            "video_bridge": {
                "serves_video": true,
                "model": "minimax-h3",
                "sizes": ["1344x768", "768x1344"],
                "max_seconds": 15.0,
                "fps": 24,
                "denoise_steps": 8,
                "jobs": [{
                    "job": existing_job,
                    "content_type": "video/mp4",
                    "content_length": 4096
                }]
            }
        });
        let mut host = HandlerHost::new(
            None,
            "/",
            HandlerContext {
                models: vec!["minimax-h3".to_owned()],
                capabilities: serde_json::to_vec(&video_caps).unwrap(),
                stats_json: Vec::new(),
                events_json: Vec::new(),
            },
        )
        .expect("instantiate HandlerHost");

        // 1. GET /v1/capabilities returns 200 with model + video + video_jobs.
        match host
            .accept(b"GET /v1/capabilities HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("\"minimax-h3\""), "{text}");
                assert!(text.contains("\"video_jobs\""), "{text}");
            }
            other => panic!("expected 200 capabilities, got {other:?}"),
        }

        // 2. GET /v1/videos and GET /v1/videos/video_job_1 format directly via wasm Videos.
        match host
            .accept(b"GET /v1/videos HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("\"video_job_1\""), "{text}");
            }
            other => panic!("expected 200 list, got {other:?}"),
        }

        match host
            .accept(b"GET /v1/videos/video_job_1 HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("\"completed\""), "{text}");
            }
            other => panic!("expected 200 retrieve, got {other:?}"),
        }

        // 3. POST /v1/videos/video_job_1/cancel emits VideoDispatch::Cancel with deleted JSON.
        match host
            .accept(b"POST /v1/videos/video_job_1/cancel HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let payload = bytes
                    .strip_prefix(VIDEO_DISPATCH_MAGIC)
                    .expect("expected VideoDispatch envelope");
                let dispatch: VideoDispatch = serde_json::from_slice(payload).unwrap();
                match dispatch {
                    VideoDispatch::Cancel { id, response, .. } => {
                        assert_eq!(id, "video_job_1");
                        let text = String::from_utf8(response).unwrap();
                        assert!(text.contains("\"deleted\":true"), "{text}");
                    }
                    other => panic!("expected Cancel dispatch, got {other:?}"),
                }
            }
            other => panic!("expected Reply cancel dispatch, got {other:?}"),
        }

        // 4. GET /v1/videos/video_job_1/content emits VideoDispatch::Content with exact Content-Length.
        match host
            .accept(b"GET /v1/videos/video_job_1/content HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let payload = bytes
                    .strip_prefix(VIDEO_DISPATCH_MAGIC)
                    .expect("expected VideoDispatch envelope");
                let dispatch: VideoDispatch = serde_json::from_slice(payload).unwrap();
                match dispatch {
                    VideoDispatch::Content { id, head, .. } => {
                        assert_eq!(id, "video_job_1");
                        let text = String::from_utf8(head).unwrap();
                        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                        assert!(text.contains("content-type: video/mp4\r\n"), "{text}");
                        assert!(text.contains("content-length: 4096\r\n"), "{text}");
                    }
                    other => panic!("expected Content dispatch, got {other:?}"),
                }
            }
            other => panic!("expected Reply content dispatch, got {other:?}"),
        }

        // 5. POST /v1/videos and POST /v1/videos/sync lower to valid DiffusionRequest dispatches.
        let body =
            br#"{"prompt":"ocean waves at sunset","seconds":5,"size":"1344x768","seed":42}"#;
        let expected_tokens: Vec<u32> = "ocean waves at sunset"
            .bytes()
            .map(|byte| u32::from(byte) + 1)
            .collect();
        let expected_wire = EngineRequest::Diffusion(Box::new(DiffusionRequest {
            request_id: RequestId(0),
            trace: 0,
            conditioning: proto::video::Conditions {
                conditions: Vec::new(),
                prompt_tokens: u32::try_from(expected_tokens.len()).unwrap(),
                vision_spans: Vec::new(),
            }
            .encode(),
            prompt_token_ids: expected_tokens,
            conditions: Vec::new(),
            media: Vec::new(),
            priority: 0,
            sampling: DiffusionSamplingParams {
                num_frames: 124,
                video_units: processing::minimax_h3::FRAMES.units(124).max(1),
                seed: 42,
                width: 1344,
                height: 768,
                condition_rows: 0,
            },
            trajectory: Trajectory::default(),
            encoder_inputs: None,
        }))
        .encode_wire();
        for (path, expect_bg) in [("/v1/videos", true), ("/v1/videos/sync", false)] {
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                std::str::from_utf8(body).unwrap()
            );
            match host.accept(req.as_bytes()).unwrap() {
                AcceptedFrame::Reply { bytes, .. } => {
                    let payload = bytes
                        .strip_prefix(VIDEO_DISPATCH_MAGIC)
                        .expect("expected VideoDispatch envelope");
                    let dispatch: VideoDispatch = serde_json::from_slice(payload).unwrap();
                    match dispatch {
                        VideoDispatch::Submit {
                            background,
                            job,
                            diffusion_request,
                            queued_response,
                            ..
                        } => {
                            assert_eq!(background, expect_bg);
                            assert_eq!(job.size, "1344x768");
                            assert_eq!(job.num_frames, 124);
                            assert_eq!(diffusion_request, expected_wire);
                            if expect_bg {
                                let text = String::from_utf8(queued_response).unwrap();
                                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                                assert!(text.contains("\"queued\""), "{text}");
                            }
                        }
                        other => panic!("expected Submit dispatch, got {other:?}"),
                    }
                }
                other => panic!("expected Reply submit dispatch for {path}, got {other:?}"),
            }
        }
    }
}
