//! The video endpoints: `POST /v1/videos/sync`, which generates one video and responds with it,
//! and OpenAI's video jobs, which the base computes as background requests: `POST /v1/videos`
//! creates one, `GET /v1/videos` lists them, `GET` and `DELETE /v1/videos/{id}` read and cancel
//! one, and `GET /v1/videos/{id}/content` downloads its video. `GET /v1/capabilities` states
//! the served model's video rules and the jobs' retention.
//!
//! The base parses a video request (JSON, or a form of text parts), computes it, keeps the jobs
//! and writes a video's bytes; these handlers name the operations and write OpenAI's documents.

use hlse::handler::{Handler, Job, Output, capabilities, http, models};
use hlse::request::{Action, Request};
use serde_json::{Map, Value, json};

use crate::error::{failure, method_not_allowed, refusal};
use crate::response::{accept_http_bytes, accept_reply_bytes, immediate_reply, reply_only};

/// The video generation and job endpoints, at `/v1/videos` and every path below it.
pub struct Videos;

/// `GET /v1/capabilities`.
pub struct Capabilities;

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
            (_, "/v1/videos" | "/v1/videos/sync") => Err(method_not_allowed(http)),
            (method, path) => {
                let below = path.strip_prefix("/v1/videos/").unwrap_or_default();
                if below.is_empty() {
                    return Err(failure(&refusal(
                        404,
                        "route_not_found",
                        format!("no route serves {method} {path}"),
                    )));
                }
                match (method, below.split_once('/')) {
                    ("GET", Some((id, "content"))) if !id.is_empty() => Ok(Request::content(id)),
                    (_, Some((id, "content"))) if !id.is_empty() => Err(method_not_allowed(http)),
                    ("POST", Some((id, "cancel"))) if !id.is_empty() => Ok(Request::cancel(id)),
                    (_, Some((id, "cancel"))) if !id.is_empty() => Err(method_not_allowed(http)),
                    (_, Some(_)) => Err(failure(&refusal(
                        404,
                        "route_not_found",
                        format!("no route serves {method} {path}"),
                    ))),
                    ("GET", None) => Ok(Request::retrieve(below)),
                    ("DELETE", None) => Ok(Request::cancel(below)),
                    (_, None) => Err(method_not_allowed(http)),
                }
            }
        }
    }

    /// Formats `outputs` for a `/v1/videos*` request as an HTTP response.
    fn respond_http(&self, request: &Request, outputs: &[Output]) -> http::Response {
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
            Output::Media {
                content_type,
                length,
            } => Some((content_type.as_str(), *length)),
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
            (Some(Action::Video { .. }), Some(job), Some((content_type, length)))
                if !request.is_background() =>
            {
                let mut response = http::Response::new(200)
                    .header("content-type", content_type)
                    .header("content-length", length.to_string())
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
            (Some(Action::Content(_)), _, Some((content_type, length))) => http::Response::new(200)
                .header("content-type", content_type)
                .header("content-length", length.to_string()),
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
    fn declare(&self) -> hlse::handler::Declaration {
        let mut decl = crate::api_declaration();
        decl.body_limits.push(hlse::handler::BodyLimitRule {
            method: "POST".to_owned(),
            path: "/v1/videos".to_owned(),
            limit: hlse::handler::BodyLimit::Media,
        });
        decl.body_limits.push(hlse::handler::BodyLimitRule {
            method: "POST".to_owned(),
            path: "/v1/videos/sync".to_owned(),
            limit: hlse::handler::BodyLimit::Media,
        });
        decl
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        accept_http_bytes(bytes, |http| self.accept_http(http))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> hlse::handler::Response {
        if let Some(reply) = immediate_reply(request) {
            return reply;
        }
        hlse::handler::Response::finished(self.respond_http(request, outputs).to_http1_bytes())
    }
}

impl Capabilities {
    /// Builds the HTTP response for `GET /v1/capabilities`.
    pub fn accept_http(&self, http: &http::Request) -> http::Response {
        if http.method() != "GET" {
            return method_not_allowed(http);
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
    fn declare(&self) -> hlse::handler::Declaration {
        crate::api_declaration()
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        accept_reply_bytes(bytes, |http| self.accept_http(http))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> hlse::handler::Response {
        reply_only(request)
    }
}

#[cfg(test)]
mod tests {
    use hlse::handler::JobStatus;

    use super::*;

    fn sample_job(id: &str) -> Job {
        Job {
            id: id.to_owned(),
            model: "minimax-h3".to_owned(),
            created_at: 1_700_000_000,
            completed_at: Some(1_700_000_010),
            expires_at: Some(1_700_003_610),
            seconds: "5.17".to_owned(),
            num_frames: 124,
            fps: 24,
            size: "1344x768".to_owned(),
            status: JobStatus::Completed,
            phase: None,
            completed_steps: 8,
            total_steps: 8,
            inference_time_s: Some(9.5),
            stage_durations: Some([("denoising".to_owned(), 7.2)].into_iter().collect()),
            error: None,
        }
    }

    #[test]
    fn video_routes_accept_sync_jobs_cancel_and_content() {
        let sync = Videos
            .accept_http(&http::Request::new(
                "POST",
                "/v1/videos/sync",
                vec![("content-type".to_owned(), "application/json".to_owned())],
                br#"{"prompt":"ocean"}"#.to_vec(),
            ))
            .unwrap();
        assert!(!sync.is_background());
        assert!(matches!(sync.action(), Some(Action::Video { .. })));

        let bg = Videos
            .accept_http(&http::Request::new(
                "POST",
                "/v1/videos",
                vec![("content-type".to_owned(), "application/json".to_owned())],
                br#"{"prompt":"ocean"}"#.to_vec(),
            ))
            .unwrap();
        assert!(bg.is_background());
        assert!(matches!(bg.action(), Some(Action::Video { .. })));

        let list = Videos
            .accept_http(&http::Request::new("GET", "/v1/videos", vec![], vec![]))
            .unwrap();
        assert_eq!(list.action(), Some(&Action::List));

        let get = Videos
            .accept_http(&http::Request::new(
                "GET",
                "/v1/videos/vid_1",
                vec![],
                vec![],
            ))
            .unwrap();
        assert_eq!(get.action(), Some(&Action::Retrieve("vid_1".to_owned())));

        let del = Videos
            .accept_http(&http::Request::new(
                "DELETE",
                "/v1/videos/vid_1",
                vec![],
                vec![],
            ))
            .unwrap();
        assert_eq!(del.action(), Some(&Action::Cancel("vid_1".to_owned())));

        let post_cancel = Videos
            .accept_http(&http::Request::new(
                "POST",
                "/v1/videos/vid_1/cancel",
                vec![],
                vec![],
            ))
            .unwrap();
        assert_eq!(
            post_cancel.action(),
            Some(&Action::Cancel("vid_1".to_owned()))
        );

        let content = Videos
            .accept_http(&http::Request::new(
                "GET",
                "/v1/videos/vid_1/content",
                vec![],
                vec![],
            ))
            .unwrap();
        assert_eq!(content.action(), Some(&Action::Content("vid_1".to_owned())));

        // Wrong method on `/cancel` returns 405; unknown subpath returns 404.
        let wrong_cancel = Videos
            .accept_http(&http::Request::new(
                "GET",
                "/v1/videos/vid_1/cancel",
                vec![],
                vec![],
            ))
            .unwrap_err();
        assert_eq!(wrong_cancel.status(), 405);

        let unknown = Videos
            .accept_http(&http::Request::new(
                "GET",
                "/v1/videos/vid_1/other",
                vec![],
                vec![],
            ))
            .unwrap_err();
        assert_eq!(unknown.status(), 404);
    }

    #[test]
    fn media_responses_carry_exact_content_length_and_metadata_headers() {
        let job = sample_job("vid_42");
        let sync_req = Request::video("application/json", Vec::new());
        let sync_wire = Videos.respond(
            &sync_req,
            &[
                Output::Job(Box::new(job.clone())),
                Output::Media {
                    content_type: "video/mp4".to_owned(),
                    length: 123_456,
                },
            ],
        );
        let sync_head = String::from_utf8(sync_wire.bytes).unwrap();
        assert!(sync_head.starts_with("HTTP/1.1 200 OK\r\n"), "{sync_head}");
        assert!(
            sync_head.contains("content-type: video/mp4\r\n"),
            "{sync_head}"
        );
        assert!(
            sync_head.contains("content-length: 123456\r\n"),
            "{sync_head}"
        );
        assert!(
            sync_head.contains("x-video-size: 1344x768\r\n"),
            "{sync_head}"
        );
        assert!(
            sync_head.contains("x-video-num-frames: 124\r\n"),
            "{sync_head}"
        );
        assert!(sync_head.contains("x-video-fps: 24\r\n"), "{sync_head}");
        assert!(sync_head.ends_with("\r\n\r\n"), "{sync_head}");

        let content_req = Request::content("vid_42");
        let content_wire = Videos.respond(
            &content_req,
            &[Output::Media {
                content_type: "video/mp4".to_owned(),
                length: 65_536,
            }],
        );
        let content_head = String::from_utf8(content_wire.bytes).unwrap();
        assert!(
            content_head.starts_with("HTTP/1.1 200 OK\r\n"),
            "{content_head}"
        );
        assert!(
            content_head.contains("content-type: video/mp4\r\n"),
            "{content_head}"
        );
        assert!(
            content_head.contains("content-length: 65536\r\n"),
            "{content_head}"
        );
        assert!(content_head.ends_with("\r\n\r\n"), "{content_head}");

        let cancel_req = Request::cancel("vid_42");
        let cancel_wire = Videos.respond(&cancel_req, &[Output::Job(Box::new(job))]);
        let cancel_text = String::from_utf8(cancel_wire.bytes).unwrap();
        assert!(cancel_text.contains("\"deleted\":true"), "{cancel_text}");
    }

    /// The head of the synchronous response to a request whose record is `job`.
    fn sync_head(job: Job) -> String {
        let wire = Videos.respond(
            &Request::video("application/json", Vec::new()),
            &[
                Output::Job(Box::new(job)),
                Output::Media {
                    content_type: "video/mp4".to_owned(),
                    length: 1024,
                },
            ],
        );
        String::from_utf8(wire.bytes).unwrap()
    }

    /// A synchronous response states the timing its job's record carries: the inference time
    /// in seconds and as a `Server-Timing` metric in milliseconds, and the seconds of every
    /// stage as one JSON object. A record that carries no timing states none.
    #[test]
    fn a_synchronous_response_states_the_timing_its_record_carries() {
        let mut job = sample_job("vid_7");
        job.inference_time_s = Some(9.5);
        job.stage_durations = Some(
            [
                ("queued", 0.25),
                ("preparing", 1.5),
                ("denoising", 7.25),
                ("decoding", 0.75),
            ]
            .into_iter()
            .map(|(stage, seconds)| (stage.to_owned(), seconds))
            .collect(),
        );
        let head = sync_head(job);
        assert!(
            head.contains("server-timing: generation;dur=9500.0\r\n"),
            "{head}"
        );
        assert!(head.contains("x-inference-time-s: 9.500\r\n"), "{head}");
        let stages = head
            .lines()
            .find_map(|line| line.strip_prefix("x-stage-durations: "))
            .expect("the response states its stage durations");
        assert_eq!(
            serde_json::from_str::<Value>(stages).unwrap(),
            json!({"queued": 0.25, "preparing": 1.5, "denoising": 7.25, "decoding": 0.75})
        );

        let mut untimed = sample_job("vid_8");
        untimed.inference_time_s = None;
        untimed.stage_durations = None;
        let head = sync_head(untimed);
        for header in ["server-timing", "x-inference-time-s", "x-stage-durations"] {
            assert!(!head.contains(header), "{head}");
        }
    }

    /// A job's document states the same timing: its inference time and its stage durations,
    /// null while its record carries none.
    #[test]
    fn a_job_s_document_states_its_timing() {
        let body = |job: Job| -> Value {
            let wire = Videos.respond(&Request::retrieve("vid_9"), &[Output::Job(Box::new(job))]);
            let text = String::from_utf8(wire.bytes).unwrap();
            let (_, body) = text.split_once("\r\n\r\n").expect("a head and a body");
            serde_json::from_str(body).unwrap()
        };

        let timed = body(sample_job("vid_9"));
        assert_eq!(timed["inference_time_s"], json!(9.5));
        assert_eq!(timed["stage_durations"], json!({"denoising": 7.2}));

        let mut untimed = sample_job("vid_9");
        untimed.inference_time_s = None;
        untimed.stage_durations = None;
        let untimed = body(untimed);
        assert_eq!(untimed["inference_time_s"], Value::Null);
        assert_eq!(untimed["stage_durations"], Value::Null);
    }
}
