//! The HTTP server: router assembly, listeners, connection framing, and OpenAI-compatible
//! request handlers.
//!
//! Each API path is served by the handler that covers it (`handlers`: the built-in package
//! `openai` and the deployment's module), wrapped in the middleware of `middleware`.

pub(crate) mod admin;
pub mod command;
pub(crate) mod conn;
pub(crate) mod handlers;
pub(crate) mod handoff;
pub(crate) mod listener;
pub(crate) mod middleware;
pub(crate) mod state;
pub(crate) mod stream;

use std::sync::Arc;

use anyhow::{Context as _, Result};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::{Next, from_fn};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};

use crate::config::{MediaConfig, ServerConfig};
use crate::http::handlers::video_jobs::VideoJobs;
use crate::http::middleware::ConcurrencyLimit;
use crate::leader::{Leader, Task};
use crate::observation::record::Recorder;

/// The HTTP body limit of the video submission routes, in bytes.
///
/// A `data:` URI carries its media base64 encoded, four bytes per three, so
/// the limit is the server's body limit (`server_config.max_request_body`,
/// which holds the request's own fields) plus `media.max_request_bytes` of
/// encoded media, when the deployment states a request total.
pub(crate) fn video_body_limit(media: &MediaConfig, server: &ServerConfig) -> usize {
    let encoded = media.max_request_bytes.map_or(0, |total| {
        usize::try_from(total.div_ceil(3) * 4).unwrap_or(usize::MAX)
    });
    server.max_request_body.saturating_add(encoded)
}

/// The log targets of the HTTP stack this module serves and fetches with, whose level
/// `--log-level-http` sets: the server (`axum` over `hyper`, `tower_http`'s trace layer) and the
/// client the API fetches media with (`reqwest` over `hyper` and, for HTTP/2, `h2`). Each is a
/// target prefix, so a library's submodules follow it.
pub const LOG_TARGETS: &[&str] = &["axum", "hyper", "hyper_util", "h2", "tower_http", "reqwest"];

/// What a daemon reports of itself ([`service::Readiness`]): to the descriptor its caller passed
/// (`--ready-fd`), once its listeners are bound and once it serves.
pub(crate) struct Ready {
    /// The caller's descriptor, until the daemon serves.
    fd: Option<service::ReadyFd>,
    instance: std::path::PathBuf,
    endpoints: service::Endpoints,
}

impl Ready {
    /// The reports of a daemon whose instance directory is `instance`, to `fd` when its caller
    /// passed one.
    pub(crate) fn new(fd: Option<service::ReadyFd>, instance: &std::path::Path) -> Self {
        Self {
            fd,
            instance: instance.to_owned(),
            endpoints: service::Endpoints::default(),
        }
    }

    /// Sets the client, admin, and optional join endpoints reported by the daemon.
    pub(crate) fn set_endpoints(
        &mut self,
        client: Option<service::Endpoint>,
        admin: Option<service::Endpoint>,
        join: Option<service::Endpoint>,
    ) {
        self.endpoints.client = client;
        self.endpoints.admin = admin;
        self.endpoints.join = join;
    }

    /// Sets the join listener endpoint reported by the leader daemon.
    pub(crate) fn set_join_endpoint(&mut self, join: service::Endpoint) {
        self.endpoints.join = Some(join);
    }

    /// The record of `state`.
    pub(crate) fn record(&self, state: service::State) -> service::Readiness {
        service::Readiness::of_process(
            state,
            Some(self.instance.clone()),
            self.endpoints.clone(),
            (),
        )
    }

    /// Reports `state`; the descriptor closes once the daemon serves.
    pub(crate) fn report(&mut self, state: service::State) {
        let record = self.record(state);
        info!(state = ?state, endpoints = ?record.endpoints, instance = %self.instance.display(), "readiness");
        if let Some(fd) = &mut self.fd
            && let Err(error) = fd.report(&record)
        {
            warn!(%error, "the caller did not take the readiness record");
        }
        if state == service::State::Serving {
            self.fd = None;
        }
    }

    /// Adds the endpoints of the storage server of `deployment` on this node, as the server
    /// published them, once the node started it.
    pub(crate) fn add_storage(&mut self, deployment: &str) {
        let running = service::RuntimeDirectory::of_user()
            .and_then(|runtime| storage::socket(&runtime, deployment))
            .and_then(|socket| service::host::running::<storage::Settings>(&socket));
        match running {
            Ok(Some(record)) => {
                self.endpoints.storage = record.endpoints.storage;
                self.endpoints.peer = record.endpoints.peer;
            }
            Ok(None) => {}
            Err(error) => warn!(%error, "the deployment's storage server's record is unreadable"),
        }
    }
}

/// The instance directory of a daemon of this process, in the user's runtime directory.
///
/// # Errors
///
/// Fails when the user has no runtime directory or the directory cannot be created.
pub(crate) fn create_instance() -> Result<service::Instance> {
    let runtime =
        service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
    service::Instance::create(&runtime, "daemon")
        .context("creating the daemon's instance directory")
}

/// Assembles the router of the tasks `engine` serves, whose handoffable responses register with
/// `handoff`, recording HTTP and exposition metrics into `recorder`.
pub(crate) fn router(
    engine: Arc<Leader>,
    jobs: Arc<VideoJobs>,
    recorder: Recorder,
    server: &ServerConfig,
    video_body_limit: usize,
    handoff: Arc<handoff::Handoff>,
) -> Router {
    let limit = server
        .max_concurrent_requests
        .map(|limit| ConcurrencyLimit::new(limit, server.retry_after));

    let app = state::AppState::shared(
        Arc::clone(&engine),
        Arc::clone(&handoff),
        server.stream_keep_alive,
    );
    let mut handled = Router::new()
        .fallback(handlers::serve)
        .with_state(Arc::clone(&app))
        .layer(axum::Extension(Arc::clone(&jobs)));
    if let Some(limit) = &limit {
        handled = handled.layer(axum::Extension(limit.clone()));
    }
    if engine.supported_tasks().contains(&Task::VideoGeneration) {
        handled = handled.layer(DefaultBodyLimit::max(video_body_limit));
    }
    if let Some(timeout) = server.request_timeout {
        handled = handled.layer(from_fn(move |request: Request, next: Next| {
            middleware::enforce_timeout(timeout, request, next)
        }));
    }
    let handlers = Arc::clone(&engine);
    let metrics_recorder = recorder.clone();
    handled = handled.layer(from_fn(move |request: Request, next: Next| {
        let path = handlers
            .processors()
            .covering(request.uri().path())
            .unwrap_or_else(|| "unmatched".to_owned());
        middleware::record_http_metrics(metrics_recorder.clone(), path, request, next)
    }));
    if let Some(key) = &server.api_key {
        let key: Arc<str> = Arc::from(key.as_str());
        handled = handled.layer(from_fn(move |request: Request, next: Next| {
            middleware::require_api_key(Arc::clone(&key), request, next)
        }));
    }
    let mut authenticated = Router::new()
        .route("/version", get(version))
        .route("/metrics", get(metrics).with_state(recorder));
    if let Some(key) = &server.api_key {
        let key: Arc<str> = Arc::from(key.as_str());
        authenticated = authenticated.layer(from_fn(move |request: Request, next: Next| {
            middleware::require_api_key(Arc::clone(&key), request, next)
        }));
    }

    let request_id_headers = server.request_id_headers;
    let max_request_id = server.max_request_id;
    Router::new()
        .route("/health", get(health))
        .with_state(engine)
        .merge(authenticated)
        .fallback_service(handled)
        .layer(DefaultBodyLimit::max(server.max_request_body))
        .layer(TraceLayer::new_for_http())
        .layer(from_fn(move |request: Request, next: Next| {
            middleware::resolve_request_id(request_id_headers, max_request_id, request, next)
        }))
}

/// Responds with `200 OK` while any scheduler is alive (`Leader::is_healthy`),
/// then `503 Service Unavailable`.
async fn health(State(engine): State<Arc<Leader>>) -> StatusCode {
    if engine.is_healthy() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

/// The deployment's time series in Prometheus' text exposition format.
async fn metrics(State(recorder): State<Recorder>) -> Response {
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        crate::observation::prometheus::exposition(recorder.store()),
    )
        .into_response()
}

/// Returns the UniServe distribution version, the Cargo workspace version fixed at compile time.
async fn version() -> Json<serde_json::Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    use axum::body::Body;
    use axum::http::Request;
    use serde_json::{Value, json};
    use tower::ServiceExt as _;

    use super::*;
    use crate::config::Config;
    use crate::test_support::{
        SERVED_MODEL, engine_of, post_json, router, router_with, send, served_engine, text_fake,
    };

    fn get_request(path: &str) -> Request<Body> {
        Request::builder().uri(path).body(Body::empty()).unwrap()
    }

    fn chat_body(tokens: u32, stream: bool) -> Value {
        json!({
            "model": SERVED_MODEL,
            "messages": [{"role": "user", "content": "prompt"}],
            "max_completion_tokens": tokens,
            "temperature": 0,
            "allowed_token_ids": [u32::from(b'a')],
            "stream": stream,
        })
    }

    async fn take(
        leader: &Leader,
        change: impl FnOnce(&mut Config),
    ) -> Result<(), crate::updates::UpdateError> {
        let replica = Arc::clone(&leader.replicas()[0]);
        let current = replica.config();
        let mut target = current.clone();
        change(&mut target);
        let changes = proto::reload::changes(Some(&current), &target);
        let engine =
            crate::config::engine_config(&Config::default()).expect("the configuration resolves");
        Box::pin(replica.take(&current, target, &changes, engine, None, 2))
            .await
            .map(drop)
    }

    #[tokio::test]
    async fn paused_holds_new_requests_until_a_change_clears_it() {
        let leader = Arc::new(served_engine(crate::test_support::CHAT));
        let app = router(Arc::clone(&leader));
        take(&leader, |config| config.paused = true).await.unwrap();

        let waiting = tokio::spawn({
            let app = app.clone();
            async move {
                send(
                    &app,
                    post_json("/v1/chat/completions", &chat_body(2, false)),
                )
                .await
            }
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while leader.held() != 1 {
            assert!(Instant::now() < deadline, "the held request is not counted");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!waiting.is_finished(), "a paused deployment holds requests");

        take(&leader, |config| config.paused = false).await.unwrap();
        let (status, _, _) = waiting.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(leader.held(), 0);
    }

    #[tokio::test]
    async fn asleep_holds_requests_and_an_engine_that_does_not_sleep_fails_by_name() {
        let leader = Arc::new(served_engine(crate::test_support::CHAT));
        let app = router(Arc::clone(&leader));
        let error = take(&leader, |config| config.asleep = true)
            .await
            .unwrap_err();
        assert!(
            format!("{:#}", anyhow::Error::from(error)).contains("the engine did not sleep"),
            "the refusal names the sleep"
        );
        assert!(leader.paused(), "a deployment put to sleep holds requests");

        let waiting = tokio::spawn({
            let app = app.clone();
            async move {
                send(
                    &app,
                    post_json("/v1/chat/completions", &chat_body(2, false)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !waiting.is_finished(),
            "a deployment put to sleep holds requests"
        );

        let replica = Arc::clone(&leader.replicas()[0]);
        let mut asleep = replica.config();
        asleep.asleep = true;
        replica.set_config(asleep);
        let error = take(&leader, |config| config.asleep = false)
            .await
            .unwrap_err();
        assert!(
            format!("{:#}", anyhow::Error::from(error)).contains("the engine did not wake"),
            "the refusal names the wake"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !waiting.is_finished(),
            "the requests wait while the engine did not wake"
        );
        waiting.abort();
    }

    #[tokio::test]
    async fn the_api_is_renamed_from_the_next_request_on() {
        let leader = Arc::new(served_engine(crate::test_support::CHAT));
        let app = router(Arc::clone(&leader));
        leader.rename("renamed");

        let (status, _, _) = send(
            &app,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let mut request = chat_body(2, false);
        request["model"] = json!("renamed");
        let (status, _, body) = send(&app, post_json("/v1/chat/completions", &request)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (_, _, body) = send(&app, get_request("/v1/models")).await;
        assert_eq!(body["data"][0]["id"], json!("renamed"), "{body}");
    }

    fn adapter_checkpoint() -> tempfile::TempDir {
        let directory = tempfile::tempdir().expect("an adapter directory");
        let mut header =
            r#"{"lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.to_owned();
        header.push_str(&" ".repeat(header.len().next_multiple_of(8) - header.len()));

        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&1.0_f32.to_le_bytes());
        std::fs::write(directory.path().join("adapter_model.safetensors"), file)
            .expect("an adapter checkpoint");
        directory
    }

    #[tokio::test]
    async fn held_adapters_are_served_under_their_names_until_removed() {
        let leader = Arc::new(served_engine(crate::test_support::CHAT));
        let app = router(Arc::clone(&leader));
        let checkpoint = adapter_checkpoint();
        let path = checkpoint.path().to_str().unwrap().to_owned();
        let adapters = std::collections::BTreeMap::from([("tuned".to_owned(), path)]);
        leader.hold_adapters(&adapters).await.unwrap();
        leader.hold_adapters(&adapters).await.unwrap();

        let (_, _, body) = send(&app, get_request("/v1/models")).await;
        let names: Vec<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec![SERVED_MODEL, "tuned"]);
        let mut request = chat_body(2, false);
        request["model"] = json!("tuned");
        let (status, _, body) = send(&app, post_json("/v1/chat/completions", &request)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(
            body["error"]["type"],
            json!("invalid_request_error"),
            "{body}"
        );

        leader
            .hold_adapters(&std::collections::BTreeMap::new())
            .await
            .unwrap();
        let (status, _, _) = send(&app, post_json("/v1/chat/completions", &request)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn a_request_is_processed_by_the_processor_that_serves_when_it_arrives() {
        let leader = Arc::new(served_engine(crate::test_support::CHAT));
        let app = router(Arc::clone(&leader));
        let prompt_tokens = || async {
            let (status, _, body) = send(
                &app,
                post_json("/v1/chat/completions", &chat_body(2, false)),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            body["usage"]["prompt_tokens"].as_u64().unwrap()
        };
        let before = prompt_tokens().await;

        let limits = leader.replicas()[0]
            .client()
            .expect("the replica serves")
            .capabilities()
            .limits;
        let doubled = scheduling::processing::Bind {
            family: crate::test_support::CHAT.to_owned(),
            files: crate::api::test_support::chat_files(
                "ChatForCausalLM",
                "{{ messages[0].content }}{{ messages[0].content }}",
            ),
            ..scheduling::processing::Bind::default()
        };
        let processors = crate::api::test_support::processors();
        let binding = processors
            .bind(
                doubled,
                crate::api::test_support::configured_tokenizer(),
                None,
            )
            .unwrap();
        let repeating = crate::api::input::Processor::new(
            crate::test_support::test_model(crate::test_support::CHAT),
            crate::api::test_support::configured_tokenizer(),
            binding,
            None,
            limits,
        )
        .unwrap();
        let (former, former_processors) = leader.process_with(Arc::new(repeating), processors);
        assert_eq!(prompt_tokens().await, 2 * before);

        leader.process_with(former, former_processors);
        assert_eq!(prompt_tokens().await, before);
    }

    #[test]
    fn a_faulty_adapter_is_refused() {
        let mut named = Config {
            model: Some("org/model".to_owned()),
            ..Config::default()
        };
        named
            .adapters
            .insert("org/model".to_owned(), "/adapters/tuned".to_owned());
        let error = crate::config::validate(&named, &crate::config::Stated::default()).unwrap_err();
        assert!(
            format!("{error:#}").contains("adapters.org/model"),
            "{error:#}"
        );
    }

    #[tokio::test]
    async fn routes_follow_the_served_tasks() {
        let not_found = |body: &serde_json::Value| body["error"]["code"] == "route_not_found";

        let chat = router(served_engine(crate::test_support::CHAT));
        let (status, _, _) = send(
            &chat,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        for request in [
            post_json("/v1/videos", &json!({})),
            get_request("/v1/capabilities"),
            post_json("/v1/images/generations", &json!({"prompt": "draw"})),
        ] {
            let (status, _, body) = send(&chat, request).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
            assert!(not_found(&body), "{body}");
        }

        let video = router(served_engine(crate::test_support::VIDEO));
        let (status, _, _) = send(&video, get_request("/v1/capabilities")).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _, body) = send(
            &video,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        assert!(not_found(&body), "{body}");
    }

    #[tokio::test]
    async fn the_api_key_guards_every_route_but_health() {
        let router = router_with(
            served_engine(crate::test_support::CHAT),
            &ServerConfig {
                api_key: Some("secret".to_owned()),
                request_id_headers: true,
                ..ServerConfig::default()
            },
        );

        let response = router
            .clone()
            .oneshot(get_request("/health"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        for path in ["/version", "/v1/models"] {
            let (status, headers, body) = send(&router, get_request(path)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            assert_eq!(body["error"]["code"], "invalid_api_key");
            assert!(headers.contains_key("x-request-id"));
        }

        let mut authorized = get_request("/v1/models");
        authorized
            .headers_mut()
            .insert("authorization", "Bearer secret".parse().unwrap());
        let (status, _, body) = send(&router, authorized).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["data"][0]["id"], SERVED_MODEL);
    }

    #[tokio::test]
    async fn a_request_past_the_timeout_gets_504() {
        let (executors, made) = std::sync::mpsc::channel();
        let engine = engine_of(
            crate::test_support::CHAT,
            testkit::args(SERVED_MODEL),
            testkit::Fixture::new(move |fake| {
                let fake = text_fake(fake);
                fake.hold();
                let _ = executors.send(fake.clone());
                fake
            }),
        );
        let timeout = Duration::from_secs(10);
        let router = router_with(
            engine,
            &ServerConfig {
                request_timeout: Some(timeout),
                ..ServerConfig::default()
            },
        );

        let sent = tokio::time::Instant::now();
        tokio::time::pause();
        let (status, _, body) = send(
            &router,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert_eq!(body["error"]["code"], "request_timeout");
        assert!(tokio::time::Instant::now() >= sent + timeout);
        for executor in made.try_iter() {
            executor.resume();
        }
    }

    #[tokio::test]
    async fn a_full_server_sheds_requests_until_a_stream_ends() {
        let router = router_with(
            served_engine(crate::test_support::CHAT),
            &ServerConfig {
                max_concurrent_requests: NonZeroU64::new(1),
                ..ServerConfig::default()
            },
        );
        let streaming = router
            .clone()
            .oneshot(post_json("/v1/chat/completions", &chat_body(2, true)))
            .await
            .unwrap();
        assert_eq!(streaming.status(), StatusCode::OK);

        let (status, headers, body) = send(
            &router,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(headers["retry-after"], "1");
        assert_eq!(body["error"]["code"], "server_overloaded");
        let (status, _, _) = send(&router, get_request("/v1/models")).await;
        assert_eq!(status, StatusCode::OK);

        drop(streaming);
        let (status, _, _) = send(
            &router,
            post_json("/v1/chat/completions", &chat_body(2, false)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn the_http_record_bounds_the_method_label() {
        let engine = Arc::new(served_engine(crate::test_support::CHAT));
        let router = router(Arc::clone(&engine));
        let request = Request::builder()
            .method("PURGE")
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = router.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        drop(response);

        let rows = engine
            .recorder()
            .store()
            .query(
                "SELECT sum(value) AS n FROM stats WHERE name = 'uniserve_http_requests_total' \
                 AND labels['method'] = 'other' AND labels['status'] = '4xx' \
                 AND labels['handler'] = '/v1/models'",
            )
            .await
            .unwrap();
        let rows: serde_json::Value = serde_json::from_slice(&rows.json().unwrap()).unwrap();
        assert!(rows[0]["n"].as_f64().unwrap() >= 1.0, "{rows}");
    }

    fn video_router() -> Router {
        router(served_engine(crate::test_support::VIDEO))
    }

    fn video_request() -> serde_json::Value {
        serde_json::json!({
            "model": crate::test_support::SERVED_MODEL,
            "prompt": "A river",
            "size": "64x64",
            "seconds": 5,
        })
    }

    #[tokio::test]
    async fn a_rejected_job_reports_the_synchronous_error_code() {
        let router = video_router();

        let (sync_status, _, sync_body) =
            send(&router, post_json("/v1/videos/sync", &video_request())).await;
        assert_eq!(sync_status, StatusCode::BAD_REQUEST);

        let (status, _, job) = send(&router, post_json("/v1/videos", &video_request())).await;
        assert_eq!(status, StatusCode::OK);
        let uri = format!("/v1/videos/{}", job["id"].as_str().unwrap());
        let failed = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let request = axum::extract::Request::builder()
                    .uri(&uri)
                    .body(Body::empty())
                    .unwrap();
                let (_, _, job) = send(&router, request).await;
                if job["status"] == "failed" {
                    return job;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        assert_eq!(failed["error"]["code"], sync_body["error"]["code"]);
    }

    #[tokio::test]
    async fn the_video_routes_refuse_another_model() {
        let router = video_router();
        let mut request = video_request();
        request["model"] = serde_json::json!("another-model");
        for path in ["/v1/videos/sync", "/v1/videos"] {
            let (status, _, body) = send(&router, post_json(path, &request)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(body["error"]["code"], "model_not_found", "{path}");
        }
    }

    #[tokio::test]
    async fn capabilities_state_the_models_part() {
        let router = video_router();
        let request = axum::extract::Request::builder()
            .uri("/v1/capabilities")
            .body(Body::empty())
            .unwrap();
        let (status, _, body) = send(&router, request).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["video"]["model"]["sizes"],
            serde_json::json!(["64x64"])
        );
        assert_eq!(
            body["video"]["request_fields"],
            serde_json::json!(crate::api::protocol::request_field_names())
        );
    }
}
