//! The video endpoints: `POST /v1/videos/sync`, which generates one video and responds with it,
//! and OpenAI's video jobs, which the base computes as background requests: `POST /v1/videos`
//! creates one, `GET /v1/videos` lists them, `GET` and `DELETE /v1/videos/{id}` read and cancel
//! one, and `GET /v1/videos/{id}/content` downloads its video. `GET /v1/capabilities` states
//! the served model's video rules and the jobs' retention.
//!
//! The base parses a video request (JSON, or a form of text parts), computes it, keeps the jobs
//! and writes a video's bytes; these handlers name the operations and write OpenAI's documents.

use serde_json::{Map, Value, json};
use uniserve::handler::{Handler, Job, Output, capabilities, http, models};
use uniserve::request::{Action, Request};

use crate::error::{failure, refusal};

/// The video generation and job endpoints, at `/v1/videos` and every path below it.
pub struct Videos;

/// `GET /v1/capabilities`.
pub struct Capabilities;

/// The refusal of a method `http`'s path does not serve.
fn not_allowed(http: &http::Request) -> http::Response {
    failure(&refusal(
        405,
        "method_not_allowed",
        format!("{} {} is not served", http.method(), http.path()),
    ))
}

/// A JSON document of status 200.
fn document(value: &Value) -> http::Response {
    http::Response::new(200)
        .header("content-type", "application/json")
        .body(value.to_string().into_bytes())
}

/// OpenAI's video object of `job`.
fn video(job: &Job) -> Value {
    let mut object = Map::new();
    object.insert("id".to_owned(), json!(job.id));
    object.insert("object".to_owned(), json!("video"));
    object.insert("model".to_owned(), json!(job.model));
    object.insert("created_at".to_owned(), json!(job.created_at));
    object.insert("completed_at".to_owned(), json!(job.completed_at));
    object.insert("expires_at".to_owned(), json!(job.expires_at));
    object.insert("seconds".to_owned(), json!(job.seconds));
    object.insert("num_frames".to_owned(), json!(job.num_frames));
    object.insert("fps".to_owned(), json!(job.fps));
    object.insert("size".to_owned(), json!(job.size));
    object.insert("status".to_owned(), json!(job.status));
    if let Some(phase) = &job.phase {
        object.insert("phase".to_owned(), json!(phase));
    }
    object.insert("completed_steps".to_owned(), json!(job.completed_steps));
    object.insert("total_steps".to_owned(), json!(job.total_steps));
    object.insert("inference_time_s".to_owned(), json!(job.inference_time_s));
    object.insert("stage_durations".to_owned(), json!(job.stage_durations));
    let error = job
        .error
        .as_ref()
        .map(|error| json!({"code": error.code, "message": error.message}));
    object.insert("error".to_owned(), error.unwrap_or(Value::Null));
    Value::Object(object)
}

impl Videos {
    /// Parses one HTTP request to `/v1/videos*`.
    pub fn accept_http(&self, http: &http::Request) -> Result<Request, http::Response> {
        let content_type = http.header("content-type").unwrap_or_default();
        let body = || http.body().to_vec();

        match (http.method(), http.path_only()) {
            ("POST", "/v1/videos") => Ok(Request::video(content_type, body()).background()),
            ("GET", "/v1/videos") => Ok(Request::list()),
            ("POST", "/v1/videos/sync") => Ok(Request::video(content_type, body())),
            (_, "/v1/videos" | "/v1/videos/sync") => Err(not_allowed(http)),
            (method, path) => {
                let below = path.strip_prefix("/v1/videos/").unwrap_or_default();
                match (method, below.split_once('/')) {
                    (_, Some((_, rest))) if rest != "content" => Err(failure(&refusal(
                        404,
                        "route_not_found",
                        format!("no route serves {method} {path}"),
                    ))),
                    ("GET", Some((id, _))) => Ok(Request::content(id)),
                    (_, Some(_)) => Err(not_allowed(http)),
                    ("GET", None) => Ok(Request::retrieve(below)),
                    ("DELETE", None) => Ok(Request::cancel(below)),
                    (_, None) => Err(not_allowed(http)),
                }
            }
        }
    }

    /// Formats `outputs` for a `/v1/videos*` request as an HTTP response.
    pub fn respond_http(&self, request: &Request, outputs: &[Output]) -> http::Response {
        if let Some(failed) = outputs.iter().find_map(|output| match output {
            Output::Failed(failed) => Some(failed),
            _ => None,
        }) {
            return failure(failed);
        }
        let jobs: Vec<&Job> = outputs
            .iter()
            .filter_map(|output| match output {
                Output::Job(job) => Some(job.as_ref()),
                _ => None,
            })
            .collect();
        let media = outputs.iter().find_map(|output| match output {
            Output::Media { content_type, .. } => Some(content_type.as_str()),
            _ => None,
        });

        match (request.action(), jobs.first(), media) {
            (Some(Action::List), _, _) => {
                let data: Vec<Value> = jobs.iter().map(|job| video(job)).collect();
                document(&json!({"object": "list", "data": data, "has_more": false}))
            }
            (Some(Action::Cancel(_)), Some(job), _) => {
                document(&json!({"id": job.id, "object": "video.deleted", "deleted": true}))
            }
            (Some(Action::Video { .. }), Some(job), Some(content_type))
                if !request.is_background() =>
            {
                let mut response = http::Response::new(200)
                    .header("content-type", content_type)
                    .header("x-video-size", job.size.clone())
                    .header("x-video-num-frames", job.num_frames.to_string())
                    .header("x-video-fps", job.fps.to_string());
                if let Some(seconds) = job.inference_time_s {
                    response = response
                        .header(
                            "server-timing",
                            format!("generation;dur={:.1}", seconds * 1e3),
                        )
                        .header("x-inference-time-s", format!("{seconds:.3}"));
                }
                if let Some(durations) = &job.stage_durations {
                    response = response.header("x-stage-durations", json!(durations).to_string());
                }
                response
            }
            (Some(Action::Content(_)), _, Some(content_type)) => {
                http::Response::new(200).header("content-type", content_type)
            }
            (_, Some(job), _) => document(&video(job)),
            _ => failure(&refusal(
                500,
                "server_error",
                "the video request ended without a record",
            )),
        }
    }
}

impl Handler for Videos {
    fn accept(&self, bytes: &[u8]) -> uniserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let request = match self.accept_http(&http) {
            Ok(request) => request,
            Err(response) => Request::reply(response.to_http1_bytes()),
        };
        Ok(Some((consumed, request)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> Vec<u8> {
        if let Some(Action::Reply(bytes)) = request.action() {
            return bytes.clone();
        }
        self.respond_http(request, outputs).to_http1_bytes()
    }
}

impl Capabilities {
    /// Builds the HTTP response for `GET /v1/capabilities`.
    pub fn accept_http(&self, http: &http::Request) -> http::Response {
        if http.method() != "GET" {
            return not_allowed(http);
        }
        let served: Value = match serde_json::from_slice(&capabilities()) {
            Ok(Value::Object(served)) => Value::Object(served),
            _ => {
                return failure(&refusal(
                    404,
                    "route_not_found",
                    format!("no route serves {} {}", http.method(), http.path()),
                ));
            }
        };

        let model = models().into_iter().next().unwrap_or_default();
        document(&json!({
            "model": model,
            "video": served["video"],
            "video_jobs": served["video_jobs"],
        }))
    }
}

impl Handler for Capabilities {
    fn accept(&self, bytes: &[u8]) -> uniserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        Ok(Some((
            consumed,
            Request::reply(self.accept_http(&http).to_http1_bytes()),
        )))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> Vec<u8> {
        match request.action() {
            Some(Action::Reply(bytes)) => bytes.clone(),
            _ => Vec::new(),
        }
    }
}
