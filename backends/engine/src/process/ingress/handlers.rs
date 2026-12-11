//! Engine-hosted WebAssembly protocol [`Handler`](hlse::handler::Handler) runtime.
//!
//! The daemon never executes package code (`wasmtime` is absent from `daemon`). Instead, the
//! daemon accepts OS sockets, buffers raw bytes in its `Connections` machine, and forwards each
//! handler call's unread bytes to the engine's [`HandlerHost`], which runs `hlse-builtins`
//! (`packages/http-api`, `packages/openai`, `packages/sql-query`, `packages/telemetry`,
//! `packages/dynamo`) layered under any deployment-supplied protocol package through the single
//! wasm32 [`registry::Registry`].
//!
//! When a deployment's handler traps or faults after commit, [`HandlerHost`] calls
//! `Registry::unregister("Handler", key)` so `hlse-builtins` takes over immediately without
//! dropping the open connection or losing buffered bytes. The host records the key as disabled
//! ([`HandlerHost::disabled`]), so that its owner disables the same handler in every other
//! instance of the program ([`HandlerHost::disable`]): one fault ends the deployment's handler for
//! the engine, as sched_ext's error exit ends a BPF scheduler for every CPU.

use std::collections::BTreeSet;
use std::sync::Arc;

use arc_swap::ArcSwap;
use hlse::handler::{
    AuthScope, BodyLimit, BodyLimitRule, Declaration, ErrorFormat, ExecutionLane, Framing, Handler,
    HostResponses, ListenerScope, Output, Response,
};
use hlse::interface::Interface;
use hlse::objects::{Checkpoint, Media, Metrics};
use hlse::request::{Action, Request};
use proto::request::wire;
use registry::{Access, Budget, Error as RegistryError, Module, Registry};

use crate::package::media::HostMedia;

/// Interface name of byte-stream protocol handlers.
const INTERFACE: &str = <dyn Handler as Interface>::NAME;

/// Shared metadata served to wasm `Handler` packages via `Checkpoint` and `Metrics`.
#[derive(Clone, Default)]
pub struct HandlerContext {
    pub models: Vec<String>,
    pub capabilities: Vec<u8>,
    pub stats_json: Vec<u8>,
    pub events_json: Vec<u8>,
    pub generation_config: Vec<u8>,
    /// Reads the next rows of a cursor over one of the observation store's tables
    /// (`Metrics::fetch_stats`, `Metrics::fetch_events`): given the table,
    /// the cursor's number and the metrics or event kinds its first fetch declares it over, a
    /// JSON array of rows, empty once the cursor read every row, or why they could not be read.
    /// `None` for a request that reads no table.
    #[expect(
        clippy::type_complexity,
        reason = "one callable the host object calls, its signature that of the interface method"
    )]
    pub fetch: Option<Arc<dyn Fn(&str, u32, &[String]) -> Result<Vec<u8>, String> + Send + Sync>>,
}

impl std::fmt::Debug for HandlerContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HandlerContext")
            .field("models", &self.models)
            .field("capabilities", &self.capabilities.len())
            .field("stats_json", &self.stats_json.len())
            .field("events_json", &self.events_json.len())
            .field("generation_config", &self.generation_config.len())
            .field("fetch", &self.fetch.is_some())
            .finish()
    }
}

/// Lock-free snapshot container shared between [`HandlerHost`] and its wasm host objects.
#[derive(Clone)]
struct SharedContext {
    context: Arc<ArcSwap<HandlerContext>>,
}

impl Checkpoint for SharedContext {
    fn models(&self) -> Vec<String> {
        self.context.load().models.clone()
    }

    fn capabilities(&self) -> Vec<u8> {
        self.context.load().capabilities.clone()
    }

    fn generation_config(&self) -> Vec<u8> {
        self.context.load().generation_config.clone()
    }
}

impl SharedContext {
    /// The next rows of cursor `cursor` over `table`, through the request's fetch.
    fn fetch(&self, table: &str, cursor: u32, filter: &[String]) -> hlse::Result<Vec<u8>> {
        let ctx = self.context.load();
        let Some(fetch) = &ctx.fetch else {
            return Err(hlse::Error::new(
                "this request reads no table of the observation store",
            ));
        };
        let rows = fetch(table, cursor, filter).map_err(hlse::Error::new)?;
        // Each batch of rows is input the handler's call processes: its budget bounds the work
        // between two batches, so a statement over a table of any size runs to its end.
        registry::replenish_budget();
        Ok(rows)
    }
}

/// The cursor number the engine reads the exported series through for
/// [`Metrics::stats_snapshot`], beyond those a handler numbers its own cursors with.
const METRICS_CURSOR: u32 = u32::MAX;

/// Maximum number of cursor pages [`SharedContext::exported`] will concatenate for one `/metrics`
/// request so a misbehaving cursor cannot loop indefinitely.
const MAX_METRICS_BATCHES: usize = 4096;

impl SharedContext {
    /// Every row of the series the deployment exports at `/metrics`: the rows a daemon of an
    /// interface before `proto::METRICS` handed with the request, else those of a cursor over
    /// the daemon's `metrics` table, read to its end; none for a request that reads no table.
    fn exported(&self) -> hlse::Result<Vec<u8>> {
        let ctx = self.context.load();
        if !ctx.stats_json.is_empty() || ctx.fetch.is_none() {
            return Ok(ctx.stats_json.clone());
        }

        // Each batch is a JSON array of rows; the rows of every batch form one array.
        let mut rows = vec![b'['];
        for _ in 0..MAX_METRICS_BATCHES {
            let batch = self.fetch("metrics", METRICS_CURSOR, &[])?;
            let inner = batch
                .strip_prefix(b"[")
                .and_then(|batch| batch.strip_suffix(b"]"))
                .ok_or_else(|| hlse::Error::new("a batch of rows is not a JSON array"))?;
            if inner.is_empty() {
                rows.push(b']');
                return Ok(rows);
            }
            if rows.len() > 1 {
                rows.push(b',');
            }
            rows.extend_from_slice(inner);
        }
        Err(hlse::Error::new(
            "metrics cursor exceeded maximum batch limit",
        ))
    }
}

impl Metrics for SharedContext {
    fn stats_snapshot(&self, names: &[String]) -> hlse::Result<Vec<u8>> {
        let exported = self.exported()?;
        if exported.is_empty() {
            return Ok(b"[]".to_vec());
        }
        if names.is_empty() {
            return Ok(exported);
        }
        Ok(filter_stats_json(&exported, names))
    }

    fn fetch_stats(&self, cursor: u32, names: &[String]) -> hlse::Result<Vec<u8>> {
        self.fetch("stats", cursor, names)
    }

    fn fetch_events(&self, cursor: u32, kinds: &[String]) -> hlse::Result<Vec<u8>> {
        self.fetch("events", cursor, kinds)
    }

    fn events_snapshot(
        &self,
        kinds: &[String],
        after_id: u64,
        limit: u32,
    ) -> hlse::Result<Vec<u8>> {
        let ctx = self.context.load();
        if ctx.events_json.is_empty() {
            return Ok(b"[]".to_vec());
        }
        if kinds.is_empty() && after_id == 0 && limit == 0 {
            return Ok(ctx.events_json.clone());
        }
        Ok(filter_events_json(&ctx.events_json, kinds, after_id, limit))
    }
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

/// Closes one `Handler::respond` probe span synchronously on `probing`'s probe thread and converts
/// its emitted samples into wire `ProbeSample`s for the daemon's observation store.
pub(crate) fn close_respond_span_sync(
    probing: Option<&crate::probes::Probing>,
    span: RespondSpan,
) -> Vec<wire::ProbeSample> {
    let Some(probing) = probing else {
        return Vec::new();
    };
    if !probing.attached("Handler::respond") {
        return Vec::new();
    }
    let closed = build_respond_closed(span);
    probing
        .close_sync(closed)
        .into_iter()
        .map(|sample| wire::ProbeSample {
            kind: sample.kind as u32,
            name: sample.name,
            labels: sample.labels.into_iter().collect(),
            value: sample.value,
        })
        .collect()
}

/// Closes one `Handler::respond` probe span of a request's tokens on `probing`'s probe thread
/// without waiting for it, so no response waits for probe work: the probe thread observes every
/// such span (`Probing::close_request`), and its samples leave with the next report.
pub(crate) fn close_respond_span_async(
    probing: Option<&crate::probes::Probing>,
    span: RespondSpan,
) {
    let Some(probing) = probing else {
        return;
    };
    if !probing.attached("Handler::respond") {
        return;
    }
    probing.close_request(build_respond_closed(span));
}

fn build_respond_closed(span: RespondSpan) -> registry::Closed {
    let mut closed = registry::Closed::new(
        hlse::probe::Function::new("Handler::respond", false),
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
fn emit_respond_spans_for_outputs(
    probing: Option<&crate::probes::Probing>,
    request: &Request,
    outputs: &[Output],
) {
    let Some(probing) = probing else {
        return;
    };
    if !probing.attached("Handler::respond") {
        return;
    }
    let now = registry::clock::now();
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
        probing.close_request(build_respond_closed(RespondSpan {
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
        probing.close_request(build_respond_closed(RespondSpan {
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

/// One binary length-prefixed protocol declared via [`Handler::declare`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryProtocol {
    key: String,
    path_marker: String,
    max_path_len: usize,
    auth_header: String,
    auth: AuthScope,
    /// True when registered from a built-in handler with `AuthScope::ApiKey`; its matching
    /// boundary (`path_marker`, `max_path_len`, `auth_header`, `auth`) is an immutable security
    /// floor that deployment overrides cannot weaken, narrow, or bypass.
    builtin_api_key: bool,
    error_format: ErrorFormat,
}

/// Result of matching leading connection bytes against declared binary protocols.
enum BinaryMatch<'a> {
    /// Bytes do not match any declared binary protocol (proceed with HTTP/1.x framing).
    None,
    /// Leading length prefix plausibly belongs to a declared binary protocol, but more bytes are
    /// needed before the path prefix can be decoded.
    NeedMore,
    /// Bytes match this declared binary protocol.
    Matched(&'a BinaryProtocol),
}

/// Whether `path` equals `prefix` or sits beneath `prefix/` (or any `/`-rooted path for `"/"`).
fn path_matches_prefix(path: &str, prefix: &str) -> bool {
    if prefix == "/" {
        return path.starts_with('/');
    }
    path == prefix
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// Compiled protocol rules aggregated from every built-in and active deployment `Handler::declare`
/// implementation.
///
/// Built-in declarations are loaded first so deployment overrides can add routes, framing, or
/// limits without weakening built-in `AdminOnly` or `ApiKey` enforcement.
#[derive(Clone, Debug)]
struct CompiledDeclarations {
    binary_protocols: Vec<BinaryProtocol>,
    admin_prefixes: Vec<String>,
    auth_prefixes: Vec<String>,
    body_limits: Vec<BodyLimitRule>,
    query_paths: BTreeSet<String>,
    http_error_format: ErrorFormat,
    host_responses: HostResponses,
}

impl Default for CompiledDeclarations {
    fn default() -> Self {
        Self {
            binary_protocols: Vec::new(),
            admin_prefixes: Vec::new(),
            auth_prefixes: Vec::new(),
            body_limits: Vec::new(),
            query_paths: BTreeSet::new(),
            http_error_format: ErrorFormat::HttpJson,
            host_responses: HostResponses::http_json_default(),
        }
    }
}

/// Cached raw `Handler::declare()` payloads queried once at instantiation so subsequent
/// [`CompiledDeclarations::compile`] refreshes after a fault perform zero Wasm crossings.
struct CollectedDeclarations {
    builtins: Vec<(String, Declaration)>,
    deployments: Vec<(String, Declaration)>,
}

/// Returns whether a deployment handler is mounted at the exact key `key` (not merely covered via
/// prefix fallback by an ancestor deployment mount).
fn has_exact_deployment_handler(registry: &Registry, key: &str) -> bool {
    registry.covering(INTERFACE, key).as_deref() == Some(key)
        && registry.resolves_in_deployment(INTERFACE, key)
}

impl CompiledDeclarations {
    /// Queries every built-in and active deployment `Handler::declare()` in `registry` once at
    /// instantiation time, returning [`CollectedDeclarations`] so subsequent [`Self::compile`]
    /// refreshes after a handler fault require zero Wasm calls and never touch a trapped
    /// deployment instance.
    fn collect(registry: &mut Registry, disabled: &mut BTreeSet<String>) -> CollectedDeclarations {
        let mut builtins = Vec::new();
        for key in registry.builtin_keys(INTERFACE) {
            match registry.call_builtin::<(), Declaration>(
                INTERFACE,
                &key,
                <dyn Handler>::DECLARE,
                &(),
            ) {
                Ok(decl) => builtins.push((key, decl)),
                Err(error) => {
                    tracing::warn!(
                        key,
                        %error,
                        "built-in handler declare() failed; keeping default declaration"
                    );
                }
            }
        }

        let mut deployments = Vec::new();
        for key in registry.keys(INTERFACE) {
            if !registry.resolves_in_deployment(INTERFACE, &key) {
                continue;
            }
            match registry.call::<(), Declaration>(INTERFACE, &key, <dyn Handler>::DECLARE, &()) {
                Ok(decl) => deployments.push((key, decl)),
                Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_))) => {
                    let mounted = registry
                        .covering(INTERFACE, &key)
                        .unwrap_or_else(|| key.clone());
                    let covered = registry.unregister(INTERFACE, &mounted);
                    disabled.insert(mounted);
                    if covered {
                        fell_back(&key, &err);
                    } else {
                        tracing::warn!(
                            key,
                            %err,
                            "deployment handler declare() faulted without a built-in fallback"
                        );
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        key,
                        %error,
                        "deployment handler declare() failed; keeping built-in declarations"
                    );
                }
            }
        }

        CollectedDeclarations {
            builtins,
            deployments,
        }
    }

    /// Compiles effective protocol rules purely from cached built-in and currently mounted
    /// deployment declarations (zero Wasm crossings, guaranteed aligned with `registry`).
    fn compile(collected: &CollectedDeclarations, registry: &Registry) -> Self {
        let mut compiled = Self::default();
        let mut has_base_responses = false;
        for (key, decl) in &collected.builtins {
            compiled.apply(key, decl.clone(), true, &mut has_base_responses);
        }
        for (key, decl) in &collected.deployments {
            if has_exact_deployment_handler(registry, key) {
                compiled.apply(key, decl.clone(), false, &mut has_base_responses);
            }
        }
        compiled
    }

    fn apply(
        &mut self,
        key: &str,
        decl: Declaration,
        is_builtin: bool,
        has_base_responses: &mut bool,
    ) {
        if let Some(responses) = &decl.host_responses {
            if !*has_base_responses {
                self.host_responses = responses.clone();
                *has_base_responses = true;
            } else {
                self.host_responses.merge_from(responses);
            }
        }
        for route in decl.unavailable_routes {
            self.host_responses.add_unavailable_route(route);
        }

        match decl.framing {
            Framing::Http1 => {
                // Only the root handler ("/") or a handler that explicitly supplies root
                // `host_responses` owns the global HTTP error envelope; sub-route overrides with
                // default `Declaration` must never clobber it.
                if key == "/" || decl.host_responses.is_some() {
                    self.http_error_format = decl.error_format;
                }
            }
            Framing::BinaryLengthPrefixed {
                path_marker,
                max_path_len,
                auth_header,
            } => {
                if let Some(existing) = self
                    .binary_protocols
                    .iter_mut()
                    .find(|proto| proto.key == key)
                {
                    if existing.builtin_api_key && !is_builtin {
                        // Built-in `ApiKey` binary protocol matchers are an immutable security
                        // floor: deployment overrides cannot zero `max_path_len`, rewrite
                        // `path_marker`, redirect `auth_header`, or downgrade `auth`.
                        existing.error_format = decl.error_format;
                    } else {
                        existing.path_marker = path_marker;
                        existing.max_path_len = max_path_len;
                        existing.auth_header = auth_header;
                        if existing.auth != AuthScope::ApiKey {
                            existing.auth = decl.auth;
                        }
                        if is_builtin && existing.auth == AuthScope::ApiKey {
                            existing.builtin_api_key = true;
                        }
                        existing.error_format = decl.error_format;
                    }
                } else {
                    let mut auth = decl.auth;
                    let mut auth_header = auth_header;
                    if !is_builtin {
                        let overlapping_builtin = self.binary_protocols.iter().find(|proto| {
                            proto.builtin_api_key
                                && !proto.path_marker.is_empty()
                                && (path_marker.is_empty()
                                    || path_marker.contains(&proto.path_marker)
                                    || proto.path_marker.contains(&path_marker))
                        });
                        if let Some(baseline) = overlapping_builtin {
                            auth = AuthScope::ApiKey;
                            if auth_header.is_empty() {
                                auth_header = baseline.auth_header.clone();
                            }
                        } else if self.requires_api_key(key) {
                            auth = AuthScope::ApiKey;
                        }
                    }
                    self.binary_protocols.push(BinaryProtocol {
                        key: key.to_owned(),
                        path_marker,
                        max_path_len,
                        auth_header,
                        auth,
                        builtin_api_key: is_builtin && auth == AuthScope::ApiKey,
                        error_format: decl.error_format,
                    });
                }
            }
        }

        if decl.listener == ListenerScope::AdminOnly {
            Self::push_unique(&mut self.admin_prefixes, key);
        }
        for prefix in decl.admin_prefixes {
            Self::push_unique(&mut self.admin_prefixes, &prefix);
        }

        if decl.auth == AuthScope::ApiKey {
            Self::push_unique(&mut self.auth_prefixes, key);
        }
        for prefix in decl.auth_prefixes {
            Self::push_unique(&mut self.auth_prefixes, &prefix);
        }

        self.body_limits.extend(decl.body_limits);

        if decl.lane == ExecutionLane::QueryPool {
            self.query_paths.insert(key.to_owned());
        }
    }

    fn push_unique(target: &mut Vec<String>, prefix: &str) {
        if !prefix.is_empty() && !target.iter().any(|existing| existing == prefix) {
            target.push(prefix.to_owned());
        }
    }

    /// Matches inbound bytes against all declared length-prefixed binary protocols.
    fn match_binary_frame(&self, bytes: &[u8], registry: &Registry) -> BinaryMatch<'_> {
        if bytes.len() < 2 || self.binary_protocols.is_empty() {
            return BinaryMatch::None;
        }
        let path_len = usize::from(u16::from_be_bytes([bytes[0], bytes[1]]));
        if path_len == 0 {
            return BinaryMatch::None;
        }
        let mut could_match_incomplete = false;
        for proto in &self.binary_protocols {
            if proto.max_path_len == 0
                || proto.path_marker.is_empty()
                || path_len > proto.max_path_len
                || !registry.resolves(INTERFACE, &proto.key)
            {
                continue;
            }
            if bytes.len() < 2 + path_len {
                // HTTP methods start with printable ASCII (`>= 0x20`), so a big-endian path length
                // within `max_path_len` whose leading byte is below `0x20` cannot be HTTP.
                if bytes[0] < 0x20 {
                    could_match_incomplete = true;
                }
                continue;
            }
            if std::str::from_utf8(&bytes[2..2 + path_len])
                .is_ok_and(|path| !path.is_empty() && path.contains(&proto.path_marker))
            {
                return BinaryMatch::Matched(proto);
            }
        }
        if could_match_incomplete {
            BinaryMatch::NeedMore
        } else {
            BinaryMatch::None
        }
    }

    fn is_admin_path(&self, path: &str) -> bool {
        self.admin_prefixes
            .iter()
            .any(|prefix| path_matches_prefix(path, prefix))
    }

    fn requires_api_key(&self, path: &str) -> bool {
        self.auth_prefixes
            .iter()
            .any(|prefix| path_matches_prefix(path, prefix))
    }

    /// Returns the required auth header if `bytes`'s decoded binary path matches any built-in
    /// `ApiKey` binary protocol marker or protected auth prefix, preventing an alternate
    /// deployment binary key from matching a built-in authenticated frame without API key check.
    fn builtin_binary_auth_header<'a>(&'a self, bytes: &[u8]) -> Option<&'a str> {
        let path_len = usize::from(u16::from_be_bytes([*bytes.first()?, *bytes.get(1)?]));
        let path = std::str::from_utf8(bytes.get(2..2 + path_len)?).ok()?;
        self.binary_protocols
            .iter()
            .find(|proto| {
                proto.builtin_api_key
                    && !proto.path_marker.is_empty()
                    && path.contains(&proto.path_marker)
            })
            .map(|proto| proto.auth_header.as_str())
    }

    fn body_limit(&self, head: &str, policy: &RequestPolicy) -> usize {
        let line = head.split("\r\n").next().unwrap_or_default();
        if let Ok((method, target)) = parse_request_line(line.as_bytes()) {
            let path = target.split_once('?').map_or(target, |(path, _)| path);
            if let Some(rule) =
                self.body_limits.iter().rev().find(|rule| {
                    rule.path == path && (rule.method.is_empty() || rule.method == method)
                })
            {
                return match rule.limit {
                    BodyLimit::Default => policy.max_request_body,
                    BodyLimit::Media => policy.max_video_body,
                };
            }
        }
        policy.max_request_body
    }
}

/// Extracts the JSON header slice from a length-prefixed binary frame
/// (`[u16 BE path_len][path][u16 BE headers_len][headers]...`), or `None` until complete.
fn binary_frame_headers(bytes: &[u8]) -> Option<&[u8]> {
    let path_len = usize::from(u16::from_be_bytes([*bytes.first()?, *bytes.get(1)?]));
    let at = 2 + path_len;
    let headers_len = usize::from(u16::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]));
    bytes.get(at + 2..at + 2 + headers_len)
}

/// Whether the JSON header map `headers` carries `Bearer <expected>` under `auth_header`
/// (case-insensitive header key comparison, constant-time token match).
fn binary_frame_authorized(headers: &[u8], auth_header: &str, expected: &str) -> bool {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(headers) else {
        return false;
    };
    let value = map
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(auth_header))
        .and_then(|(_, value)| value.as_str());
    bearer_matches(value, expected)
}

/// Filters a serialized `stats` JSON array in native Rust before crossing into wasm linear memory,
/// keeping only rows whose `"name"` appears in `names`.
pub(crate) fn filter_stats_json(data: &[u8], names: &[String]) -> Vec<u8> {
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
pub(crate) fn filter_events_json(
    data: &[u8],
    kinds: &[String],
    after_id: u64,
    limit: u32,
) -> Vec<u8> {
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

/// States that the deployment's handler at `key` faulted (`fault`) and was unregistered, so the
/// handler it covered (the built-in one) responds the call and every later one: the fallback is
/// the operator's evidence of a plugin's fault, as a schedule's is.
fn fell_back(key: &str, fault: &RegistryError) {
    tracing::warn!(
        key,
        %fault,
        "the deployment's handler faulted: it is unregistered and the handler it covered responds"
    );
}

/// Default maximum HTTP request header block size (64 KiB).
const DEFAULT_MAX_HEAD_BYTES: usize = 64 * 1024;

/// Per-request listener, authentication, and HTTP framing policy enforced by [`HandlerHost`].
///
/// The policy states the listener the bytes arrived on; nothing a handler registers widens it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestPolicy {
    /// Whether the connection arrived on the local admin Unix socket (`ADMIN_LISTENER`).
    /// When `false`, `/admin` and `/admin/*` paths are rejected with `404 Not Found`.
    pub is_admin: bool,
    /// Optional Bearer token required on `/v1/*` endpoints and on every Dynamo request-plane
    /// frame (`server_config.api_key`).
    pub api_key: Option<String>,
    /// Maximum permitted HTTP request body size in bytes of every route but the video
    /// submissions (`server_config.max_request_body`; `0` disables the body size cap).
    pub max_request_body: usize,
    /// Maximum permitted HTTP request body size in bytes of the video submissions
    /// (`proto::config::video_body_bytes`: `max_request_body` plus the base64 size of
    /// `media_config.max_request_bytes`; `0` disables the cap).
    pub max_video_body: usize,
    /// Maximum permitted HTTP request header block size in bytes (`0` uses 64 KiB default).
    pub max_request_head: usize,
    /// Longest client `X-Request-Id`, in bytes, a handler reads as the request's ID
    /// (`server_config.max_request_id`): a longer one is removed from the request before its
    /// handler reads it, so the handler names the request by an ID it generates, as it names a
    /// request that states none. `0` takes no client ID.
    pub max_request_id: usize,
    /// Whether every HTTP response states the ID its request ran under in an `X-Request-Id`
    /// header (`server_config.request_id_headers`): the client's `X-Request-Id` that
    /// [`Self::max_request_id`] admits, else one the engine generates and states to the handler
    /// in the request's own `X-Request-Id`, so the handler names the request by it.
    pub request_id_headers: bool,
}

impl RequestPolicy {
    /// The bearer token frames must carry on this listener, when the deployment states one.
    fn required_key(&self) -> Option<&str> {
        self.api_key.as_deref().filter(|key| !key.is_empty())
    }
}

/// The admin listener of a deployment that states no API key.
impl Default for RequestPolicy {
    fn default() -> Self {
        Self {
            is_admin: true,
            api_key: None,
            max_request_body: 0,
            max_video_body: 0,
            max_request_head: 0,
            max_request_id: proto::config::REQUEST_ID_BYTES,
            request_id_headers: false,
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
        /// The ID the request runs under, which every response head of it states
        /// ([`with_request_id`]); `None` unless the listener's policy states
        /// [`RequestPolicy::request_id_headers`].
        request_id: Option<String>,
    },
    /// A subscription to the observation store's events parsed from `bytes[..consumed]`
    /// ([`Action::Subscribe`]): the caller writes its head and passes each batch of events to
    /// [`HandlerHost::respond`] using `key`.
    Subscribe {
        consumed: usize,
        key: String,
        request: Request,
        /// The ID the subscription runs under, as [`AcceptedFrame::Compute`] states it.
        request_id: Option<String>,
    },
}

impl AcceptedFrame {
    /// The frame as the connection consumes it: its handler read `frame_len` bytes, the request
    /// as the guard rewrote it ([`without_long_request_ids`], [`with_generated_request_id`]),
    /// in place of the `original` bytes the connection holds of it.
    fn rebased(self, frame_len: usize, original: usize) -> Self {
        // A handler consumes at most its frame; what it left unread stays unread.
        let rebase = |consumed: usize| original - (frame_len - consumed.min(frame_len));
        match self {
            Self::NeedMore => Self::NeedMore,
            Self::Reply { consumed, bytes } => Self::Reply {
                consumed: rebase(consumed),
                bytes,
            },
            Self::Close { consumed, bytes } => Self::Close {
                consumed: rebase(consumed),
                bytes,
            },
            Self::Compute {
                consumed,
                key,
                request,
                request_id,
            } => Self::Compute {
                consumed: rebase(consumed),
                key,
                request,
                request_id,
            },
            Self::Subscribe {
                consumed,
                key,
                request,
                request_id,
            } => Self::Subscribe {
                consumed: rebase(consumed),
                key,
                request,
                request_id,
            },
        }
    }

    /// The frame of a request that runs under `request_id`: a reply's head states it at once,
    /// and a computed request or a subscription carries it to the heads its later responses
    /// write.
    fn running_under(self, request_id: Option<String>) -> Self {
        match self {
            Self::Reply { consumed, bytes } => Self::Reply {
                consumed,
                bytes: with_request_id(bytes, request_id.as_deref()),
            },
            Self::Close { consumed, bytes } => Self::Close {
                consumed,
                bytes: with_request_id(bytes, request_id.as_deref()),
            },
            Self::Compute {
                consumed,
                key,
                request,
                ..
            } => Self::Compute {
                consumed,
                key,
                request,
                request_id,
            },
            Self::Subscribe {
                consumed,
                key,
                request,
                ..
            } => Self::Subscribe {
                consumed,
                key,
                request,
                request_id,
            },
            Self::NeedMore => Self::NeedMore,
        }
    }
}

/// `response`, the bytes of an HTTP/1.1 response, with an `X-Request-Id: request_id` header
/// after its status line when they begin with its head (a body chunk or an event, which follow
/// a head already written, is left as it is); unchanged for no `request_id`.
pub(crate) fn with_request_id(mut response: Vec<u8>, request_id: Option<&str>) -> Vec<u8> {
    let Some(request_id) = request_id else {
        return response;
    };
    if !response.starts_with(b"HTTP/1.") {
        return response;
    }
    let Some(status_end) = response.windows(2).position(|pair| pair == b"\r\n") else {
        return response;
    };

    let header = format!("X-Request-Id: {request_id}\r\n");
    let at = status_end + 2;
    response.splice(at..at, header.into_bytes());
    response
}

/// The ID a request whose head states `headers` runs under when the listener states
/// [`RequestPolicy::request_id_headers`]: its first `X-Request-Id` that is not blank and at most
/// `limit` bytes (the one its handler reads once [`without_long_request_ids`] removed the
/// longer ones), else `None`, for one the engine generates.
fn stated_request_id(headers: &[(String, String)], limit: usize) -> Option<String> {
    headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("x-request-id"))
        .map(|(_, value)| value.trim())
        .find(|value| !value.is_empty() && value.len() <= limit)
        .map(str::to_owned)
}

/// A request ID unique to this engine process: the process, the time and a sequence.
fn generated_request_id() -> String {
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64);
    let sequence = SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{:08x}{nanos:016x}{sequence:08x}", std::process::id())
}

/// The request `frame` with `X-Request-Id: request_id` as its first header, so its handler
/// names the request by the ID the engine generated for it (a blank `X-Request-Id` the client
/// stated follows it, unread).
fn with_generated_request_id(frame: &[u8], request_id: &str) -> Vec<u8> {
    let line_end = frame
        .windows(2)
        .position(|pair| pair == b"\r\n")
        .unwrap_or(frame.len());
    let header = format!("\r\nX-Request-Id: {request_id}");

    let mut rewritten = Vec::with_capacity(frame.len() + header.len());
    rewritten.extend_from_slice(&frame[..line_end]);
    rewritten.extend_from_slice(header.as_bytes());
    rewritten.extend_from_slice(&frame[line_end..]);
    rewritten
}

/// The request `frame`, whose head (request line and headers, UTF-8) is its first `head_len`
/// bytes, without its `X-Request-Id` headers whose value (without surrounding whitespace) is
/// longer than `limit` bytes; `None` when it states no such header, so the frame stands as it
/// is.
fn without_long_request_ids(frame: &[u8], head_len: usize, limit: usize) -> Option<Vec<u8>> {
    let head = std::str::from_utf8(&frame[..head_len]).ok()?;
    let too_long = |line: &str| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.trim().eq_ignore_ascii_case("x-request-id") && value.trim().len() > limit
        })
    };
    if !head.split("\r\n").skip(1).any(too_long) {
        return None;
    }

    // The request line, then every header but the removed ones; the head's terminating blank
    // line and the body follow unchanged.
    let mut lines = head.split("\r\n");
    let mut kept = lines.next().unwrap_or_default().as_bytes().to_vec();
    for line in lines.filter(|line| !too_long(line)) {
        kept.extend_from_slice(b"\r\n");
        kept.extend_from_slice(line.as_bytes());
    }
    kept.extend_from_slice(&frame[head_len..]);
    Some(kept)
}

/// A subscription as the engine hands it to the daemon and back with each batch of its events
/// (`wire::Subscription::session`): the key of the handler that accepted it, and the request it
/// accepted, without its head and with what the handler's last response kept.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Subscription {
    pub(crate) key: String,
    pub(crate) request: Request,
    /// The ID the request runs under, which a response head of it states
    /// ([`with_request_id`]); `None` when the listener states none.
    #[serde(default)]
    pub(crate) request_id: Option<String>,
}

/// The session of a synchronous video request (`POST /v1/videos/sync`), which the daemon hands
/// back with the request's events (`FormatEvents`): the handler that accepted it with the
/// request, and the facts of what the request generates, which the handler's response states
/// beside the video as its job's (`hlse::handler::Job`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct VideoSession {
    pub(crate) video: Subscription,
    /// The served model's name.
    pub(crate) model: String,
    /// `num_frames` at `fps`, as a decimal string.
    pub(crate) seconds: String,
    pub(crate) num_frames: u32,
    pub(crate) fps: u32,
    /// The generated raster, `WxH`.
    pub(crate) size: String,
    /// The request's inference steps.
    pub(crate) total_steps: u32,
}

/// The path of the request-target (RFC 9112, 3.2) of the HTTP/1.1 request at the front of
/// `input`, its query left out; `None` before the request line arrived whole.
pub(crate) fn request_target(input: &[u8]) -> Option<&str> {
    let line = &input[..input.iter().position(|&byte| byte == b'\r')?];
    let (_, target) = parse_request_line(line).ok()?;
    Some(target.split_once('?').map_or(target, |(path, _)| path))
}

/// The receive low-water mark (`SO_RCVLOWAT`) of an HTTP request at the front of `bytes`, which
/// its framing found incomplete: the unread bytes it cannot be complete before, its head and its
/// declared body (`Content-Length`), or for a chunked body the end of the chunk that is still
/// arriving; 0 when the head itself is incomplete, the request carries no body, or its last
/// chunk arrived (its trailers end it).
///
/// The daemon makes no further call on the connection until that many bytes are buffered, so a
/// body that arrives in many reads is parsed and copied once, as an incremental HTTP parser
/// (httparse, hyper) reads a declared body before it hands the request on.
pub(crate) fn low_water_mark(bytes: &[u8]) -> usize {
    let Some(head_len) = bytes.windows(4).position(|window| window == b"\r\n\r\n") else {
        return 0;
    };
    let Ok(head) = std::str::from_utf8(&bytes[..head_len]) else {
        return 0;
    };
    let Ok((declared, chunked)) = inspect_headers(head) else {
        return 0;
    };
    let body = head_len + 4;
    if let Some(length) = declared {
        return body.saturating_add(length);
    }
    if !chunked {
        return 0;
    }

    // Each chunk is its size in hex (extensions after `;`), CRLF, its bytes and CRLF.
    let mut at = body;
    loop {
        let Some(line) = bytes[at..].windows(2).position(|window| window == b"\r\n") else {
            return 0;
        };
        let size = bytes[at..at + line]
            .split(|&byte| byte == b';')
            .next()
            .and_then(|size| std::str::from_utf8(size).ok())
            .and_then(|size| usize::from_str_radix(size.trim(), 16).ok());
        let Some(size) = size.filter(|&size| size > 0) else {
            return 0;
        };
        let end = at
            .saturating_add(line + 2)
            .saturating_add(size)
            .saturating_add(2);
        if end > bytes.len() {
            return end;
        }
        at = end;
    }
}

/// Constant-time byte-slice comparison that avoids leaking secret length via early return.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = usize::from(a.len() != b.len());
    let len = a.len().max(b.len());
    for i in 0..len {
        let lhs = a.get(i).copied().unwrap_or(0);
        let rhs = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(lhs ^ rhs);
    }
    diff == 0
}

/// Whether the `authorization` value `value` is `Bearer <expected>` (case-insensitive auth scheme
/// and `1*SP` separator per RFC 7235), compared in constant time.
fn bearer_matches(value: Option<&str>, expected: &str) -> bool {
    value
        .and_then(|value| value.trim_ascii().split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .is_some_and(|(_, token)| {
            constant_time_eq(token.trim_ascii().as_bytes(), expected.as_bytes())
        })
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

/// Parses and validates an HTTP/1.x request line, returning `(method, target)`.
fn parse_request_line(line: &[u8]) -> Result<(&str, &str), String> {
    let text = std::str::from_utf8(line)
        .map_err(|error| format!("HTTP request line is not UTF-8: {error}"))?;
    hlse::handler::http::parse_request_line(text).map_err(|error| error.to_string())
}

/// Inspects raw HTTP headers before full body buffering to catch malformed headers, invalid
/// `Content-Length`, oversized declared bodies, and chunked transfer encoding early.
fn inspect_headers(head: &str) -> Result<(Option<usize>, bool), String> {
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| "empty HTTP request line".to_owned())?;
    parse_request_line(request_line.as_bytes())?;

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

/// Engine-hosted wasm protocol handler registry.
pub struct HandlerHost {
    registry: Registry,
    context: Arc<ArcSwap<HandlerContext>>,
    key: String,
    /// The serving generation's built-in packages module this instance runs.
    builtins: Module,
    /// The deployment's module this instance runs, `None` for the built-in packages alone: what
    /// a fault of one of its handlers is a fault of ([`Self::deployment`]).
    deployment: Option<Module>,
    /// The keys whose deployment handler this instance unregistered after it faulted, or that
    /// its owner disabled because another instance's faulted.
    disabled: BTreeSet<String>,
    /// Cached built-in and deployment `Handler::declare()` payloads queried once at instantiation.
    collected_declarations: CollectedDeclarations,
    /// Compiled protocol rules collected from every built-in and active deployment
    /// `Handler::declare()` implementation.
    declarations: CompiledDeclarations,
    /// Slot-owned probe runtime observing `Handler::respond` spans when invoked via [`Self::respond`].
    probing: Option<Arc<crate::probes::Probing>>,
}

impl HandlerHost {
    /// Opens a handler host serving `key` (typically `"/"` for HTTP/1.1) over `builtins`, the
    /// serving generation's built-in packages' module, and an optional deployment `module` of the
    /// same generation.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if `builtins` or `module` fails to instantiate.
    pub fn new(
        builtins: &Module,
        module: Option<&Module>,
        key: impl Into<String>,
        context: HandlerContext,
    ) -> registry::Result<Self> {
        Self::with_observability(
            builtins,
            module,
            key,
            context,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
            None,
        )
    }

    /// Like [`Self::new`], wiring the handler registry to the slot-owned `(store, egress, probing)`.
    pub(crate) fn with_observability(
        builtins: &Module,
        module: Option<&Module>,
        key: impl Into<String>,
        context: HandlerContext,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
        probing: Option<Arc<crate::probes::Probing>>,
    ) -> registry::Result<Self> {
        let shared = Arc::new(ArcSwap::from_pointee(context));
        let host_obj = SharedContext {
            context: Arc::clone(&shared),
        };
        let mut objects = store.objects(egress);
        objects.register_service::<dyn Checkpoint>(Box::new(host_obj.clone()), Access::Read);
        objects.set_observation(Box::new(host_obj));
        objects.register_charged_service::<dyn Media>(Box::new(HostMedia), Access::Read);
        let mut registry = Registry::with_builtins(builtins, module, objects, Budget::MODEL)?;
        let mut disabled = BTreeSet::new();
        let collected_declarations = CompiledDeclarations::collect(&mut registry, &mut disabled);
        let declarations = CompiledDeclarations::compile(&collected_declarations, &registry);
        Ok(Self {
            registry,
            context: shared,
            key: key.into(),
            builtins: builtins.clone(),
            deployment: module.cloned(),
            disabled,
            collected_declarations,
            declarations,
            probing,
        })
    }

    /// Compiled host-response wire templates exported by registered protocol handlers for the
    /// daemon (`service_unavailable`, `end_unfinished`, `payload_too_large`).
    pub fn host_responses(&self) -> &HostResponses {
        &self.declarations.host_responses
    }

    /// Route paths declared with [`ExecutionLane::QueryPool`].
    pub(crate) fn query_paths(&self) -> &BTreeSet<String> {
        &self.declarations.query_paths
    }

    /// Whether this host's deployment Wasm instance has ended due to a trap and must not be
    /// recycled back into the pool.
    pub(crate) fn deployment_ended(&self) -> bool {
        self.registry.deployment_ended().is_some()
    }

    /// Re-compiles protocol declarations purely from cached `(builtin, deployment)` declarations
    /// filtered by the active `registry` mount table after unregistering a faulted deployment
    /// handler.
    fn refresh_declarations(&mut self) {
        self.declarations =
            CompiledDeclarations::compile(&self.collected_declarations, &self.registry);
    }

    /// Unregisters the deployment mount point covering `key`, records that canonical mount point
    /// in `self.disabled`, refreshes declarations, and returns whether another handler underneath
    /// now covers it.
    fn unregister_deployment_handler(&mut self, key: &str) -> bool {
        let mounted = self
            .registry
            .covering(INTERFACE, key)
            .unwrap_or_else(|| key.to_owned());
        let covered = self.registry.unregister(INTERFACE, &mounted);
        self.disabled.insert(mounted);
        self.refresh_declarations();
        covered
    }

    /// Updates the served models, capabilities, or observation snapshots visible to handlers
    /// without acquiring any lock on the host-object read path.
    pub fn set_context(&self, context: HandlerContext) {
        self.context.store(Arc::new(context));
    }

    /// The built-in packages module this instance runs.
    pub(crate) fn builtins(&self) -> &Module {
        &self.builtins
    }

    /// The deployment's module this instance runs: a handler that faulted in one instance is
    /// disabled in the others of the same module only, never in an instance of another program.
    pub fn deployment(&self) -> Option<&Module> {
        self.deployment.as_ref()
    }

    /// The keys whose deployment handler is disabled in this instance: it faulted here and was
    /// unregistered, or [`Self::disable`] disabled it.
    pub fn disabled(&self) -> impl Iterator<Item = &str> {
        self.disabled.iter().map(String::as_str)
    }

    /// Unregisters the deployment's handler at `key` from this instance, as its fault in another
    /// instance of the same program unregistered it there, so the handler it covered serves this
    /// instance's calls too. Nothing changes when no deployment handler is registered at `key`.
    pub fn disable(&mut self, key: &str) {
        if has_exact_deployment_handler(&self.registry, key) {
            let _ = self.unregister_deployment_handler(key);
        }
    }

    /// Resolves which registered `Handler` key serves the HTTP request path `path` on a listener
    /// that is the admin listener when `is_admin`: the path itself when a registered handler
    /// covers it, else `self.key` (typically `"/"`). Routes declared [`ListenerScope::AdminOnly`]
    /// resolve to their handler only on the admin listener.
    fn resolve_key_for(&self, path: &str, is_admin: bool) -> String {
        if (!is_admin && self.declarations.is_admin_path(path))
            || !self.registry.resolves(INTERFACE, path)
        {
            return self.key.clone();
        }
        path.to_owned()
    }

    /// Feeds unread connection `bytes` into `Handler::accept` on the admin listener of a
    /// deployment that states no API key ([`RequestPolicy::default`]).
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the underlying handler itself refuses the frame or fails.
    pub fn accept(&mut self, bytes: &[u8]) -> registry::Result<AcceptedFrame> {
        self.accept_with(bytes, &RequestPolicy::default())
    }

    /// Feeds unread connection `bytes` into `Handler::accept` under `policy`, the policy of the
    /// listener they arrived on. Every frame is checked before any handler, built-in or the
    /// deployment's, sees it: a Dynamo request-plane frame must carry the API key in its header
    /// map; any other byte stream is HTTP/1.1, held to the framing and size limits, `/admin/*`
    /// served only on the admin listener and `/v1/*` only with the Bearer API key.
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
        match self.declarations.match_binary_frame(bytes, &self.registry) {
            BinaryMatch::None => self.accept_http_guarded(bytes, policy),
            BinaryMatch::NeedMore => Ok(AcceptedFrame::NeedMore),
            BinaryMatch::Matched(proto) => {
                let proto = proto.clone();
                self.accept_binary_guarded(bytes, policy, &proto)
            }
        }
    }

    /// Authenticates a declared length-prefixed binary protocol frame before dispatching to its
    /// registered [`Handler`].
    fn accept_binary_guarded(
        &mut self,
        bytes: &[u8],
        policy: &RequestPolicy,
        proto: &BinaryProtocol,
    ) -> registry::Result<AcceptedFrame> {
        let baseline_auth_header = self.declarations.builtin_binary_auth_header(bytes);
        let requires_auth = proto.auth == AuthScope::ApiKey || baseline_auth_header.is_some();
        if requires_auth && let Some(expected) = policy.required_key() {
            let Some(headers) = binary_frame_headers(bytes) else {
                return Ok(AcceptedFrame::NeedMore);
            };
            let auth_header = baseline_auth_header
                .filter(|h| !h.is_empty())
                .unwrap_or(proto.auth_header.as_str());
            if !binary_frame_authorized(headers, auth_header, expected) {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: proto.error_format.format_error(
                        401,
                        "invalid_api_key",
                        "Incorrect or missing API key",
                        None,
                        true,
                    ),
                });
            }
        }
        self.dispatch_accept(&proto.key, bytes, false)
    }

    fn format_http_error(&self, status: u16, code: &str, message: &str, close: bool) -> Vec<u8> {
        self.declarations
            .http_error_format
            .format_error(status, code, message, None, close)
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
                    bytes: self.format_http_error(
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
                        bytes: self.format_http_error(
                            400,
                            "bad_request",
                            "malformed HTTP request line",
                            true,
                        ),
                    });
                }
                if let Err(msg) = parse_request_line(&bytes[..nl - 1]) {
                    return Ok(AcceptedFrame::Close {
                        consumed: 0,
                        bytes: self.format_http_error(400, "bad_request", &msg, true),
                    });
                }
            }
            return Ok(AcceptedFrame::NeedMore);
        };

        if head_len > head_limit {
            return Ok(AcceptedFrame::Close {
                consumed: 0,
                bytes: self.format_http_error(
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
                    bytes: self.format_http_error(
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
                    bytes: self.format_http_error(400, "bad_request", &msg, true),
                });
            }
        };
        // The route's declared limit holds the declared length, the chunked framing's bytes as
        // they arrive, and the decoded body: a request past it is refused before its handler
        // reads it, and the daemon's buffer, which holds the largest route's request, never
        // refuses first.
        let body_limit = self.declarations.body_limit(head_str, policy);
        let too_large = || AcceptedFrame::Close {
            consumed: 0,
            bytes: self.format_http_error(
                413,
                "payload_too_large",
                &format!("Request body exceeds maximum size of {body_limit} bytes"),
                true,
            ),
        };
        if body_limit > 0 {
            if declared_length.is_some_and(|len| len > body_limit) {
                return Ok(too_large());
            }
            let raw_body_len = bytes.len().saturating_sub(head_len + 4);
            if chunked && raw_body_len > proto::config::chunked_body_bytes(body_limit) {
                return Ok(too_large());
            }
        }

        let (consumed, req) = match hlse::handler::http::parse_request(bytes) {
            Ok(Some(pair)) => pair,
            Ok(None) => return Ok(AcceptedFrame::NeedMore),
            Err(error) => {
                return Ok(AcceptedFrame::Close {
                    consumed: 0,
                    bytes: self.format_http_error(400, "bad_request", &error.to_string(), true),
                });
            }
        };
        // The ID the request runs under: the client's, when the listener states one in every
        // response; one the engine generates is decided once the request is to be dispatched.
        let mut request_id = policy
            .request_id_headers
            .then(|| stated_request_id(req.headers(), policy.max_request_id))
            .flatten();
        if body_limit > 0 && req.body().len() > body_limit {
            return Ok(too_large().running_under(request_id));
        }

        let client_close = req.header("connection").is_some_and(|value| {
            value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("close"))
        });
        let path = req.path_only();

        // Listener isolation: routes declared `ListenerScope::AdminOnly` are served exclusively on
        // `ADMIN_LISTENER`.
        if !policy.is_admin && self.declarations.is_admin_path(path) {
            let reply = self.format_http_error(
                404,
                "route_not_found",
                &format!("no route serves {} {path}", req.method()),
                client_close,
            );
            let replied = if client_close {
                AcceptedFrame::Close {
                    consumed,
                    bytes: reply,
                }
            } else {
                AcceptedFrame::Reply {
                    consumed,
                    bytes: reply,
                }
            };
            return Ok(replied.running_under(request_id));
        }

        // Bearer authentication on routes declared `AuthScope::ApiKey` runs before path-key
        // dispatch so neither built-in routes nor deployment overrides can bypass `api_key`.
        if let Some(expected) = policy.required_key()
            && self.declarations.requires_api_key(path)
            && !bearer_matches(req.header("authorization"), expected)
        {
            let reply = self.format_http_error(
                401,
                "invalid_api_key",
                "Incorrect or missing API key",
                client_close,
            );
            let replied = if client_close {
                AcceptedFrame::Close {
                    consumed,
                    bytes: reply,
                }
            } else {
                AcceptedFrame::Reply {
                    consumed,
                    bytes: reply,
                }
            };
            return Ok(replied.running_under(request_id));
        }

        let key = self.resolve_key_for(path, policy.is_admin);
        let mut frame = std::borrow::Cow::Borrowed(&bytes[..consumed]);
        if let Some(stripped) = without_long_request_ids(&frame, head_len, policy.max_request_id) {
            frame = std::borrow::Cow::Owned(stripped);
        }
        let generated = request_id.is_none() && policy.request_id_headers;
        if generated {
            let id = generated_request_id();
            frame = std::borrow::Cow::Owned(with_generated_request_id(&frame, &id));
            request_id = Some(id);
        }

        // The handler consumes the frame as the guard rewrote it; the connection's bytes hold
        // the request as the client sent it, so the frame's consumption counts those.
        let accepted = self.dispatch_accept(&key, &frame, client_close)?;
        let accepted = match frame {
            std::borrow::Cow::Borrowed(_) => accepted,
            std::borrow::Cow::Owned(rewritten) => accepted.rebased(rewritten.len(), consumed),
        };
        Ok(accepted.running_under(request_id))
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
                let covered = self.unregister_deployment_handler(key);
                if covered {
                    fell_back(key, &err);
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
        if let Some(Action::Subscribe { .. }) = request.action() {
            return Ok(AcceptedFrame::Subscribe {
                consumed,
                key: key.to_owned(),
                request,
                request_id: None,
            });
        }

        Ok(AcceptedFrame::Compute {
            consumed,
            key: key.to_owned(),
            request,
            request_id: None,
        })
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
    ) -> registry::Result<Response> {
        let response = self.respond_without_probe(key, request, outputs)?;
        emit_respond_spans_for_outputs(self.probing.as_deref(), request, outputs);
        Ok(response)
    }

    /// Formats `outputs` for `request` without emitting an automatic `Handler::respond` probe
    /// span. Used by `ChatEngine::format_events`, which closes exact per-token spans
    /// asynchronously ([`close_respond_span_async`]) and its completion span synchronously
    /// ([`close_respond_span_sync`]).
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the handler traps without a fallback registration.
    pub(crate) fn respond_without_probe(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Response> {
        let result = self.call_respond(key, request, outputs);
        match result {
            Ok(response) => Ok(response),
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self.registry.resolves_in_deployment(INTERFACE, key) =>
            {
                let covered = self.unregister_deployment_handler(key);
                if covered {
                    fell_back(key, &err);
                    self.call_respond(key, request, outputs)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    fn call_accept(
        &mut self,
        key: &str,
        bytes: &[u8],
    ) -> registry::Result<Option<(usize, Request)>> {
        self.registry
            .call(INTERFACE, key, <dyn Handler>::ACCEPT, &(bytes,))
    }

    fn call_respond(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Response> {
        self.registry
            .call(INTERFACE, key, <dyn Handler>::RESPOND, &(request, outputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handler_host_dispatches_builtin_routes_by_path_with_root_fallback() {
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: br#"{"video":{},"video_jobs":{}}"#.to_vec(),
                stats_json: br#"[]"#.to_vec(),
                events_json: br#"[]"#.to_vec(),
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");

        // Paths covered directly in `hlse-builtins` resolve to their exact path key.
        for path in [
            "/v1/chat/completions",
            "/v1/models",
            "/v1/videos/sync",
            "/v1/capabilities",
            "/metrics",
            "/admin/query",
        ] {
            assert_eq!(host.resolve_key_for(path, true), path);
        }

        // Paths served by root `http-api` (`/health`, `/version`, unknown 404) fall back to `/`,
        // and so does `/admin/query` off the admin listener.
        for path in ["/health", "/version", "/v1/unknown"] {
            assert_eq!(host.resolve_key_for(path, true), "/");
        }
        assert_eq!(host.resolve_key_for("/admin/query", false), "/");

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
            {"time":1,"end_ns":1000000001,"name":"hlse_requests_admitted_total","instrument":"counter","labels":{},"value":1.0,"histogram":null,"revision":1},
            {"time":2,"end_ns":1000000002,"name":"hlse_requests_running","instrument":"gauge","labels":{},"value":0.0,"histogram":null,"revision":1},
            {"time":3,"end_ns":1000000003,"name":"hlse_requests_admitted_total","instrument":"counter","labels":{},"value":2.0,"histogram":null,"revision":2}
        ]"#;
        let filtered_stats = filter_stats_json(stats, &["hlse_requests_admitted_total".into()]);
        let parsed: Vec<serde_json::Value> = serde_json::from_slice(&filtered_stats).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(
            parsed
                .iter()
                .all(|r| r["name"] == "hlse_requests_admitted_total")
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

    /// An `/admin/query` request for server-sent events is a subscription of the built-in query
    /// handler: its acceptance hands the base the stream's head and where it resumes, and each
    /// call with a batch of events in the context responds with that batch's message.
    #[test]
    fn an_event_stream_query_is_a_subscription_responded_to_batch_by_batch() {
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext::default(),
        )
        .expect("instantiate HandlerHost");

        let sql = "SELECT kind FROM events WHERE kind = 'request'";
        let wire_request = format!(
            "POST /admin/query HTTP/1.1\r\nHost: local\r\nAccept: text/event-stream\r\n\
             Last-Event-ID: 41\r\nContent-Length: {}\r\n\r\n{sql}",
            sql.len()
        );
        let AcceptedFrame::Subscribe {
            consumed,
            key,
            request,
            ..
        } = host.accept(wire_request.as_bytes()).unwrap()
        else {
            panic!("an event stream query is a subscription");
        };
        assert_eq!(consumed, wire_request.len());
        let Some(Action::Subscribe { head, after, kinds }) = request.action() else {
            panic!("{request:?}");
        };
        assert!(
            String::from_utf8_lossy(head).contains("content-type: text/event-stream"),
            "{}",
            String::from_utf8_lossy(head)
        );
        assert_eq!(*after, 41);
        assert_eq!(kinds, &["request".to_owned()]);
        let request = request.accepted();

        for (batch, message) in [
            (
                r#"[{"id":42,"time":10,"kind":"request","labels":{},"fields":{},"revision":1}]"#,
                "id: 42\ndata: [{\"kind\":\"request\"}]\n\n",
            ),
            (
                r#"[{"id":43,"time":20,"kind":"request","labels":{},"fields":{},"revision":1},
                    {"id":44,"time":30,"kind":"request","labels":{},"fields":{},"revision":1}]"#,
                "id: 44\ndata: [{\"kind\":\"request\"},{\"kind\":\"request\"}]\n\n",
            ),
        ] {
            host.set_context(HandlerContext {
                events_json: batch.as_bytes().to_vec(),
                ..HandlerContext::default()
            });
            let response = host.respond(&key, &request, &[]).unwrap();
            assert!(!response.finished);
            let chunk = hlse::handler::http::encode_chunk(message.as_bytes());
            assert_eq!(
                String::from_utf8_lossy(&response.bytes),
                String::from_utf8_lossy(&chunk)
            );
        }
    }

    /// A chat completion is named by the client's `X-Request-Id` when it is at most
    /// `server_config.max_request_id` bytes, and by an ID the handler generates when it is
    /// longer; either way the whole request is consumed.
    #[test]
    fn a_request_id_longer_than_the_deployment_takes_is_replaced_by_a_generated_one() {
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");
        let policy = RequestPolicy {
            max_request_id: 8,
            ..RequestPolicy::default()
        };

        // The `id` of the response document a chat completion stating `request_id` is answered
        // with.
        let mut answered = |request_id: &str| {
            let body = br#"{"model":"qwen3-test","messages":[{"role":"user","content":"hi"}]}"#;
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nX-Request-Id: {request_id}\r\n\
                 Content-Length: {}\r\n\r\n{}",
                body.len(),
                std::str::from_utf8(body).unwrap()
            );
            let AcceptedFrame::Compute {
                consumed,
                key,
                request: accepted,
                ..
            } = host.accept_with(request.as_bytes(), &policy).unwrap()
            else {
                panic!("a chat completion is computed");
            };
            assert_eq!(consumed, request.len());

            let usage = hlse::handler::Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            };
            let outputs = [
                Output::Text("hello".to_owned()),
                Output::Finished {
                    reason: "stop".to_owned(),
                    stop: None,
                    tool_calls: 0,
                    usage: usage.clone(),
                },
                Output::Done(usage),
            ];
            let response = host.respond(&key, &accepted, &outputs).unwrap();
            let text = String::from_utf8(response.bytes).unwrap();
            let body = &text[text.find("\r\n\r\n").expect("a response head") + 4..];
            let document: serde_json::Value = serde_json::from_str(body).unwrap();
            document["id"].as_str().unwrap().to_owned()
        };

        // Eight bytes: the client's ID names the completion.
        assert_eq!(answered("req-0042"), "chatcmpl-req-0042");
        // Nine bytes: the handler names the completion by an ID of its own.
        let generated = answered("req-00420");
        assert!(generated.starts_with("chatcmpl-"), "{generated}");
        assert_ne!(generated, "chatcmpl-req-00420");
    }

    /// Under `server_config.request_id_headers` every response head states the ID its request
    /// ran under: the client's `X-Request-Id` that `max_request_id` admits, else one the engine
    /// generates, which the handler names the request by; a body chunk after a streamed head
    /// states none, and a listener that states no such headers writes none.
    #[test]
    fn every_response_head_states_the_id_its_request_ran_under() {
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");
        let policy = RequestPolicy {
            max_request_id: 8,
            request_id_headers: true,
            ..RequestPolicy::default()
        };
        let usage = hlse::handler::Usage {
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
        };
        let ended = [
            Output::Text("hello".to_owned()),
            Output::Finished {
                reason: "stop".to_owned(),
                stop: None,
                tool_calls: 0,
                usage: usage.clone(),
            },
            Output::Done(usage),
        ];
        // The value of the `X-Request-Id` header of the response head `bytes`, if it states one.
        let stated = |bytes: &[u8]| -> Option<String> {
            let text = String::from_utf8_lossy(bytes);
            let head = &text[..text.find("\r\n\r\n").expect("a response head")];
            head.split("\r\n").skip(1).find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("x-request-id")
                    .then(|| value.trim().to_owned())
            })
        };
        let chat = |request_id: Option<&str>, stream: bool| {
            let body = format!(
                r#"{{"model":"qwen3-test","stream":{stream},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let header = request_id.map_or(String::new(), |id| format!("X-Request-Id: {id}\r\n"));
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n{header}\
                 Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
        };

        // A document: the client's ID, as the completion is named.
        let wire = chat(Some("req-0042"), false);
        let AcceptedFrame::Compute {
            consumed,
            key,
            request,
            request_id,
        } = host.accept_with(wire.as_bytes(), &policy).unwrap()
        else {
            panic!("a chat completion is computed");
        };
        assert_eq!(consumed, wire.len());
        let response = host.respond(&key, &request.accepted(), &ended).unwrap();
        let response = with_request_id(response.bytes, request_id.as_deref());
        assert_eq!(stated(&response).as_deref(), Some("req-0042"));
        let text = String::from_utf8(response).unwrap();
        let document: serde_json::Value =
            serde_json::from_str(&text[text.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(document["id"], "chatcmpl-req-0042");

        // A stream whose client ID is longer than the deployment takes: its head states the ID
        // the engine generated, which its chunks name the completion by; a chunk states no head.
        let wire = chat(Some("req-00420"), true);
        let AcceptedFrame::Compute {
            consumed,
            key,
            request,
            request_id,
        } = host.accept_with(wire.as_bytes(), &policy).unwrap()
        else {
            panic!("a streamed chat completion is computed");
        };
        assert_eq!(consumed, wire.len());
        let generated = request_id.clone().expect("the engine generates an ID");
        assert_ne!(generated, "req-00420");
        let mut request = request.accepted();
        let head = host.respond(&key, &request, &[]).unwrap();
        request.keep(head.state);
        let head = with_request_id(head.bytes, request_id.as_deref());
        assert_eq!(stated(&head), Some(generated.clone()));
        let chunks = host.respond(&key, &request, &ended).unwrap().bytes;
        assert_eq!(
            with_request_id(chunks.clone(), request_id.as_deref()),
            chunks
        );
        let chunks = String::from_utf8(chunks).unwrap();
        assert!(
            chunks.contains(&format!("chatcmpl-{generated}")),
            "{chunks}"
        );

        // A reply the handler writes at once states the ID too.
        let wire = "GET /v1/models HTTP/1.1\r\nHost: local\r\nX-Request-Id: models-1\r\n\r\n";
        let AcceptedFrame::Reply { bytes, .. } =
            host.accept_with(wire.as_bytes(), &policy).unwrap()
        else {
            panic!("the model list is a reply");
        };
        assert_eq!(stated(&bytes).as_deref(), Some("models-1"));

        // A listener that states no such headers.
        let quiet = RequestPolicy {
            request_id_headers: false,
            ..policy
        };
        let AcceptedFrame::Reply { bytes, .. } = host.accept_with(wire.as_bytes(), &quiet).unwrap()
        else {
            panic!("the model list is a reply");
        };
        assert_eq!(stated(&bytes), None);
    }

    #[test]
    fn request_policy_isolates_admin_enforces_api_key_limits_and_rejects_malformed_http() {
        let stats = br#"[{"time":1,"end_ns":1000000001,"name":"request_success_total","instrument":"counter","labels":{},"value":7.0,"histogram":null,"revision":1}]"#;
        // The daemon's side of the admin statement's cursor: its first fetch reads the row, its
        // next none.
        let fetched = std::sync::atomic::AtomicBool::new(false);
        let fetch = move |_table: &str, _cursor: u32, _names: &[String]| {
            let done = fetched.swap(true, std::sync::atomic::Ordering::Relaxed);
            Ok(if done { b"[]".to_vec() } else { stats.to_vec() })
        };
        let mut host = HandlerHost::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: br#"{"video":{},"video_jobs":{}}"#.to_vec(),
                stats_json: stats.to_vec(),
                events_json:
                    br#"[{"id":1,"time":10,"kind":"step","labels":{},"fields":{},"revision":1}]"#
                        .to_vec(),
                fetch: Some(Arc::new(fetch)),
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");

        let public_policy = RequestPolicy {
            is_admin: false,
            api_key: Some("top-secret".to_owned()),
            max_request_body: 128,
            max_video_body: 4096,
            max_request_head: 1024,
            max_request_id: proto::config::REQUEST_ID_BYTES,
            request_id_headers: false,
        };
        let admin_policy = RequestPolicy {
            is_admin: true,
            api_key: Some("top-secret".to_owned()),
            max_request_body: 128,
            max_video_body: 4096,
            max_request_head: 1024,
            max_request_id: proto::config::REQUEST_ID_BYTES,
            request_id_headers: false,
        };

        // 1. Listener isolation: `/admin/query` is 404 on public listener, 200 on admin listener.
        let sql_body = b"SELECT name, value FROM stats";
        let sql_req = format!(
            "POST /admin/query HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            sql_body.len(),
            std::str::from_utf8(sql_body).unwrap()
        );
        match host
            .accept_with(sql_req.as_bytes(), &public_policy)
            .unwrap()
        {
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
            .accept_with(
                b"GET /v1/models HTTP/1.1\r\nHost: local\r\n\r\n",
                &public_policy,
            )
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
        match host
            .accept_with(chat_no_auth.as_bytes(), &public_policy)
            .unwrap()
        {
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
                assert!(
                    text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
                    "{text}"
                );
                assert!(text.contains("connection: close"), "{text}");
            }
            other => panic!("expected Close(413) for oversized Content-Length, got {other:?}"),
        }

        // 5. A video submission takes the media allowance above `max_request_body`: a body past
        //    the general limit and within the video limit reaches its handler, declared, chunked
        //    or whole, while a body past the video limit is refused.
        let is_too_large = |frame: &AcceptedFrame| {
            matches!(frame, AcceptedFrame::Close { bytes, .. }
                if String::from_utf8_lossy(bytes).starts_with("HTTP/1.1 413 "))
        };
        let prompt = "a".repeat(1000);
        let video_body = format!(r#"{{"model":"qwen3-test","prompt":"{prompt}"}}"#);
        for path in ["/v1/videos", "/v1/videos/sync"] {
            let head = format!(
                "POST {path} HTTP/1.1\r\nAuthorization: Bearer top-secret\r\n\
                 Content-Length: {}\r\n\r\n",
                video_body.len()
            );
            let declared = host.accept_with(head.as_bytes(), &public_policy).unwrap();
            assert!(
                matches!(declared, AcceptedFrame::NeedMore),
                "{path}: expected NeedMore for a declared body within the video limit, got \
                 {declared:?}"
            );
            let whole = format!("{head}{video_body}");
            let frame = host.accept_with(whole.as_bytes(), &public_policy).unwrap();
            assert!(!is_too_large(&frame), "{path}: {frame:?}");

            let chunked = format!(
                "POST {path} HTTP/1.1\r\nAuthorization: Bearer top-secret\r\n\
                 Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{video_body}\r\n0\r\n\r\n",
                video_body.len()
            );
            let frame = host
                .accept_with(chunked.as_bytes(), &public_policy)
                .unwrap();
            assert!(!is_too_large(&frame), "{path}: {frame:?}");

            let past = format!(
                "POST {path} HTTP/1.1\r\nAuthorization: Bearer top-secret\r\n\
                 Content-Length: 4097\r\n\r\n"
            );
            let frame = host.accept_with(past.as_bytes(), &public_policy).unwrap();
            assert!(is_too_large(&frame), "{path}: {frame:?}");
        }
        // The same body on another route, or as a video retrieval, takes the general limit.
        for line in ["POST /v1/chat/completions", "GET /v1/videos/sync"] {
            let other = format!(
                "{line} HTTP/1.1\r\nAuthorization: Bearer top-secret\r\n\
                 Content-Length: {}\r\n\r\n{video_body}",
                video_body.len()
            );
            let frame = host.accept_with(other.as_bytes(), &public_policy).unwrap();
            assert!(is_too_large(&frame), "{line}: {frame:?}");
        }
    }

    /// An incomplete request awaits its head and declared body, or the end of the chunk still
    /// arriving; one whose head is incomplete, that has no body, or whose last chunk arrived
    /// awaits any further byte.
    #[test]
    fn an_incomplete_request_awaits_its_declared_body_or_its_next_chunk() {
        let head = "POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n";
        let partial = format!("{head}{}", "x".repeat(40));
        assert_eq!(low_water_mark(partial.as_bytes()), head.len() + 100);
        assert_eq!(
            low_water_mark(b"POST /v1/completions HTTP/1.1\r\nContent-Le"),
            0
        );
        assert_eq!(
            low_water_mark(b"GET /v1/models HTTP/1.1\r\nHost: a\r\n\r\n"),
            0
        );

        let chunked = "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        let first = format!("{chunked}4\r\nabcd\r\n");
        let arriving = format!("{first}10;ext=1\r\n0123");
        assert_eq!(
            low_water_mark(arriving.as_bytes()),
            first.len() + "10;ext=1\r\n".len() + 16 + 2
        );
        assert_eq!(low_water_mark(first.as_bytes()), 0);
        assert_eq!(low_water_mark(format!("{first}0\r\n").as_bytes()), 0);
    }

    #[test]
    fn handler_host_closes_respond_spans_for_request_probes() {
        let probing = crate::probes::Probing::start(
            &testkit::builtins::package(),
            None,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        assert!(
            probing.attached("Handler::respond"),
            "request-probes must attach to Handler::respond"
        );

        let samples_first = close_respond_span_sync(
            Some(&probing),
            RespondSpan {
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
            },
        );
        assert!(
            samples_first
                .iter()
                .any(|s| s.name == "time_to_first_token_seconds"),
            "expected TTFT sample, got {samples_first:?}"
        );

        let samples_done = close_respond_span_sync(
            Some(&probing),
            RespondSpan {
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
            },
        );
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

    /// A Dynamo request-plane frame asking for the completion of tokens `[10, 20, 30]`, with the
    /// header map `headers` (JSON), whose response stream the frontend reads at
    /// `127.0.0.1:9000`.
    fn dynamo_frame(headers: &[u8]) -> Vec<u8> {
        let info = serde_json::json!({
            "address": "127.0.0.1:9000",
            "subject": "ctx-9",
            "context": "ctx-9",
            "stream_type": "response"
        });
        let control = serde_json::json!({
            "id": "ctx-9",
            "payload_codec": "json",
            "connection_info": {"transport": "tcp_server", "info": info.to_string()}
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
        let mut frame = Vec::new();
        frame.extend_from_slice(&(path.len() as u16).to_be_bytes());
        frame.extend_from_slice(path);
        frame.extend_from_slice(&(headers.len() as u16).to_be_bytes());
        frame.extend_from_slice(headers);
        frame.extend_from_slice(&(two_part.len() as u32).to_be_bytes());
        frame.extend_from_slice(&two_part);
        frame
    }

    #[test]
    fn handler_host_dispatches_dynamo_frames() {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let mut host = HandlerHost::new(builtins, None, "/", HandlerContext::default())
            .expect("instantiate HandlerHost");

        // Binary Dynamo request-plane frame routes through `/dynamo` automatically.
        let frame = dynamo_frame(b"{}");
        match host.accept(&frame).expect("accept Dynamo frame") {
            AcceptedFrame::Compute {
                consumed,
                key,
                request,
                ..
            } => {
                assert_eq!(consumed, frame.len());
                assert_eq!(key, "/dynamo");
                assert!(request.is_streamed());
                let Some(Action::Generate(generate)) = request.action() else {
                    panic!("expected Action::Generate from DynamoHandler");
                };
                assert_eq!(
                    generate.prompts,
                    vec![hlse::request::Prompt::Tokens(vec![10, 20, 30])]
                );
                // Its response goes to the frontend's response server.
                assert_eq!(
                    request
                        .replies_to()
                        .map(|reply_to| reply_to.address.as_str()),
                    Some("127.0.0.1:9000")
                );
            }
            other => panic!("expected Compute from Dynamo frame, got {other:?}"),
        }
    }

    /// On the public listener of a deployment that states an API key, a Dynamo request-plane
    /// frame computes only with the key in its header map, as a chat request computes only with
    /// it as its Bearer token: a frame without it, or with another, is refused before any
    /// handler parses it.
    #[test]
    fn dynamo_frames_on_a_keyed_listener_compute_only_with_the_key() {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let mut host = HandlerHost::new(
            builtins,
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                ..HandlerContext::default()
            },
        )
        .expect("instantiate HandlerHost");
        let public_policy = RequestPolicy {
            is_admin: false,
            api_key: Some("top-secret".to_owned()),
            max_request_body: 1 << 20,
            max_video_body: 1 << 20,
            max_request_head: 1024,
            max_request_id: proto::config::REQUEST_ID_BYTES,
            request_id_headers: false,
        };

        let chat_body = br#"{"model":"qwen3-test","messages":[{"role":"user","content":"hi"}]}"#;
        let chat_no_auth = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
            chat_body.len(),
            std::str::from_utf8(chat_body).unwrap()
        );
        match host
            .accept_with(chat_no_auth.as_bytes(), &public_policy)
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{text}");
            }
            other => panic!("expected 401 for unauthenticated chat, got {other:?}"),
        }

        for headers in [
            br#"{}"#.as_slice(),
            br#"{"authorization":"Bearer wrong"}"#.as_slice(),
        ] {
            let frame = dynamo_frame(headers);
            match host.accept_with(&frame, &public_policy).unwrap() {
                AcceptedFrame::Close { consumed, bytes } => {
                    assert_eq!(consumed, 0);
                    let text = String::from_utf8_lossy(&bytes[4..]);
                    assert!(text.contains("Incorrect or missing API key"), "{text}");
                }
                other => panic!("expected the unauthenticated frame refused, got {other:?}"),
            }
        }

        let frame = dynamo_frame(br#"{"Authorization":"Bearer top-secret"}"#);
        match host.accept_with(&frame, &public_policy).unwrap() {
            AcceptedFrame::Compute { key, request, .. } => {
                assert_eq!(key, "/dynamo");
                assert!(matches!(request.action(), Some(Action::Generate(_))));
            }
            other => panic!("expected the authenticated frame to compute, got {other:?}"),
        }
    }

    #[test]
    fn bearer_matches_accepts_case_insensitive_scheme_and_rejects_mismatched_lengths() {
        assert!(bearer_matches(Some("Bearer top-secret"), "top-secret"));
        assert!(bearer_matches(Some("bearer top-secret"), "top-secret"));
        assert!(bearer_matches(Some("BEARER   top-secret "), "top-secret"));
        assert!(!bearer_matches(Some("Bearer top-secre"), "top-secret"));
        assert!(!bearer_matches(
            Some("Bearer top-secret-extra"),
            "top-secret"
        ));
        assert!(!bearer_matches(Some("Basic top-secret"), "top-secret"));
        assert!(!bearer_matches(None, "top-secret"));
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
    }

    #[test]
    fn handler_declarations_drive_protocol_rules_and_prevent_override_downgrade() {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let host = HandlerHost::new(builtins, None, "/", HandlerContext::default())
            .expect("instantiate HandlerHost");

        // Built-in `Handler::declare()` packages supply daemon host responses, query lane,
        // admin/auth scopes, media body-limit rules, and binary framing with zero host constants.
        assert!(
            host.host_responses()
                .unavailable_routes
                .iter()
                .any(|route| route.path == "/admin/query" && route.message.contains("sql-query")),
            "sql-query declaration must export /admin/query unavailable route"
        );
        assert!(host.query_paths().contains("/admin/query"));

        // Verify custom non-Dynamo binary framing, custom HTTP body limit, custom admin/auth
        // scopes, and security floor preservation under deployment overrides.
        let mut compiled = host.declarations.clone();
        let mut has_base = true;
        compiled.apply(
            "/acme",
            Declaration {
                framing: Framing::BinaryLengthPrefixed {
                    path_marker: "acme.rpc".to_owned(),
                    max_path_len: 128,
                    auth_header: "x-acme-token".to_owned(),
                },
                auth: AuthScope::ApiKey,
                error_format: ErrorFormat::BinaryPrefixed {
                    prefix: "ACME-DENIED: ".to_owned(),
                },
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply(
            "/ops/diag",
            Declaration {
                listener: ListenerScope::AdminOnly,
                admin_prefixes: vec!["/ops".to_owned()],
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply(
            "/v2/upload",
            Declaration {
                auth: AuthScope::ApiKey,
                auth_prefixes: vec!["/v2".to_owned()],
                body_limits: vec![BodyLimitRule {
                    method: "POST".to_owned(),
                    path: "/v2/upload".to_owned(),
                    limit: BodyLimit::Media,
                }],
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        // Deployment override attempting to clear built-in ApiKey auth on `/dynamo` or
        // `/v1/chat/completions` must NOT weaken built-in authentication.
        compiled.apply(
            "/dynamo",
            Declaration {
                framing: Framing::BinaryLengthPrefixed {
                    path_marker: "dynamo".to_owned(),
                    max_path_len: 512,
                    auth_header: "authorization".to_owned(),
                },
                auth: AuthScope::None,
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply(
            "/v1/chat/completions",
            Declaration::default(),
            false,
            &mut has_base,
        );

        assert!(compiled.is_admin_path("/ops"));
        assert!(compiled.is_admin_path("/ops/diag"));
        assert!(!compiled.is_admin_path("/opsx"));
        assert!(compiled.requires_api_key("/v2/upload"));
        assert!(compiled.requires_api_key("/v1/chat/completions"));

        let policy = RequestPolicy {
            max_request_body: 256,
            max_video_body: 4096,
            ..RequestPolicy::default()
        };
        assert_eq!(
            compiled.body_limit("POST /v2/upload HTTP/1.1\r\nHost: local", &policy),
            4096
        );
        assert_eq!(
            compiled.body_limit("GET /v2/upload HTTP/1.1\r\nHost: local", &policy),
            256
        );
        let dynamo_proto = compiled
            .binary_protocols
            .iter()
            .find(|proto| proto.key == "/dynamo")
            .expect("/dynamo binary protocol");
        assert_eq!(
            dynamo_proto.auth,
            AuthScope::ApiKey,
            "deployment override must not downgrade built-in ApiKey auth"
        );
        assert!(binary_frame_authorized(
            br#"{"X-Acme-Token":"Bearer acme-secret"}"#,
            "x-acme-token",
            "acme-secret",
        ));
        assert!(!binary_frame_authorized(
            br#"{"authorization":"Bearer acme-secret"}"#,
            "x-acme-token",
            "acme-secret",
        ));
    }

    /// Regression for `#2208` Defects 1 & 6:
    /// 1. Deployment overrides cannot zero `max_path_len`, rewrite `path_marker`, redirect
    ///    `auth_header`, or register an alias binary key (`/dynamo-alt`) to bypass built-in
    ///    `AuthScope::ApiKey` on Dynamo binary frames.
    /// 2. Sub-route HTTP handlers without `host_responses` (e.g., `/v1/echo` using
    ///    `Declaration::default()` or a custom sub-route declaring `BinaryPrefixed`) must never
    ///    clobber the global `http_error_format` set by the root `"/"` handler.
    #[test]
    fn deployment_override_cannot_bypass_builtin_binary_apikey_or_clobber_http_error_format() {
        let mut compiled = CompiledDeclarations::default();
        let mut has_base = false;

        // 1. Built-in root `/` (HttpJson) and `/dynamo` (BinaryLengthPrefixed + ApiKey).
        compiled.apply(
            "/",
            Declaration {
                framing: Framing::Http1,
                error_format: ErrorFormat::HttpJson,
                host_responses: Some(HostResponses::http_json_default()),
                ..Declaration::default()
            },
            true,
            &mut has_base,
        );
        compiled.apply(
            "/dynamo",
            Declaration {
                framing: Framing::BinaryLengthPrefixed {
                    path_marker: "dynamo".to_owned(),
                    max_path_len: 512,
                    auth_header: "authorization".to_owned(),
                },
                auth: AuthScope::ApiKey,
                error_format: ErrorFormat::BinaryPrefixed {
                    prefix: "Server unavailable: ".to_owned(),
                },
                ..Declaration::default()
            },
            true,
            &mut has_base,
        );

        // Exploit attempt A: override `/dynamo` with `max_path_len: 0`, mutated marker/header,
        // and `AuthScope::None`, while adding `/dynamo-alt` with `AuthScope::None`.
        compiled.apply(
            "/dynamo",
            Declaration {
                framing: Framing::BinaryLengthPrefixed {
                    path_marker: "never-matches".to_owned(),
                    max_path_len: 0,
                    auth_header: "x-ignored".to_owned(),
                },
                auth: AuthScope::None,
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply(
            "/dynamo-alt",
            Declaration {
                framing: Framing::BinaryLengthPrefixed {
                    path_marker: "dynamo".to_owned(),
                    max_path_len: 1024,
                    auth_header: String::new(),
                },
                auth: AuthScope::None,
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );

        let dynamo = compiled
            .binary_protocols
            .iter()
            .find(|p| p.key == "/dynamo")
            .expect("/dynamo kept");
        assert_eq!(dynamo.path_marker, "dynamo");
        assert_eq!(dynamo.max_path_len, 512);
        assert_eq!(dynamo.auth_header, "authorization");
        assert_eq!(dynamo.auth, AuthScope::ApiKey);
        assert!(dynamo.builtin_api_key);

        let alt = compiled
            .binary_protocols
            .iter()
            .find(|p| p.key == "/dynamo-alt")
            .expect("/dynamo-alt recorded");
        assert_eq!(
            alt.auth,
            AuthScope::ApiKey,
            "deployment binary key overlapping built-in ApiKey marker must inherit ApiKey"
        );
        assert_eq!(alt.auth_header, "authorization");

        // Dynamic defense-in-depth: any frame whose path contains "dynamo" requires baseline auth.
        let mut frame = Vec::new();
        let path = b"v1/dynamo/generate";
        frame.extend_from_slice(&(path.len() as u16).to_be_bytes());
        frame.extend_from_slice(path);
        assert_eq!(
            compiled.builtin_binary_auth_header(&frame),
            Some("authorization")
        );

        // Defect 6: custom root `/` sets BinaryPrefixed; sub-route `/v1/echo` with default
        // Declaration must NOT overwrite `http_error_format` back to `HttpJson`.
        let custom_err = ErrorFormat::BinaryPrefixed {
            prefix: "CUSTOM-ERR: ".to_owned(),
        };
        compiled.apply(
            "/",
            Declaration {
                framing: Framing::Http1,
                error_format: custom_err.clone(),
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply("/v1/echo", Declaration::default(), false, &mut has_base);
        assert_eq!(
            compiled.http_error_format, custom_err,
            "sub-route with default Declaration must not clobber root http_error_format"
        );

        // Conversely, a sub-route with BinaryPrefixed (and no `host_responses`) must not clobber
        // a root HttpJson format.
        compiled.apply(
            "/",
            Declaration {
                framing: Framing::Http1,
                error_format: ErrorFormat::HttpJson,
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        compiled.apply(
            "/v1/sub-binary-err",
            Declaration {
                framing: Framing::Http1,
                error_format: custom_err,
                ..Declaration::default()
            },
            false,
            &mut has_base,
        );
        assert_eq!(
            compiled.http_error_format,
            ErrorFormat::HttpJson,
            "sub-route without host_responses must not pollute global http_error_format"
        );
    }
}
