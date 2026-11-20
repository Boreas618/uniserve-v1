//! The base's side of the video endpoints a handler names (`uniserve::request::Action`): a
//! video request computed while its connection waits, or as a background request whose record
//! the job store keeps (`VideoJobs`), and the operations on those records: retrieve, list,
//! cancel and the download of a job's video.
//!
//! The base parses the video request, computes it and keeps the jobs; the handler is told the
//! record (`Output::Job`) and the video's size and type (`Output::Media`) and writes the
//! response's head and documents, and the base writes the video's bytes as the body: from the
//! artifact's mapping for a computed video, and from the job's retained media for a download,
//! which an exec hands to the next image between two chunks.

use std::ops::ControlFlow;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest as _, Multipart};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::StreamExt as _;
use uniserve::handler::{Job, JobStatus, Output};
use uniserve::request::{Action, Request};

use super::{failure, head_of, response_of};
use crate::api::body::Opening;
use crate::api::openai::run::VideoContentRun;
use crate::api::openai::video_jobs::{StageClock, VideoJobs, stream_failure};
use crate::api::openai::{ApiError, check_model_served};
use crate::api::output::video::ArtifactCollector;
use crate::api::processing::Processors;
use crate::api::protocol::{VideoGenerationRequest, from_form};
use crate::http::state::AppState;

/// The response to `request`, whose action is a video one, written by the handler at `path` of
/// `processors`, named `base_id` and traced as `trace`.
pub(super) async fn serve(
    app: &Arc<AppState>,
    jobs: &Arc<VideoJobs>,
    processors: &Arc<Processors>,
    path: &str,
    base_id: &str,
    trace: u64,
    request: Request,
) -> Response {
    let respond =
        |request: &Request, outputs: &[Output]| match processors.respond(path, request, outputs) {
            Ok(response) => response,
            Err(error) => {
                // A handler that fails is answered with the base's own error document.
                tracing::error!(%error, path, "a handler failed");
                let error = ApiError::server_error(error.to_string());
                uniserve::handler::http::Response::new(error.status_code().as_u16())
                    .header("content-type", "application/json")
                    .body(crate::api::body::Document::error(&error).body.concat())
            }
        };
    let failed = |request: &Request, error: ApiError| {
        response_of(respond(request, &[Output::Failed(failure(&error))]))
    };
    let missing = || ApiError::not_found("video_not_found", "video does not exist or has expired");

    let action = request.action().cloned();
    let request = request.accepted();
    match action {
        Some(Action::Video { content_type, body }) => {
            let video = match parse(&content_type, body, trace).await {
                Ok(video) => video,
                Err(error) => return error.into_response(),
            };
            if let Err(error) = check_model_served(&video.model, &app.leader.served_model_name()) {
                return error.into_response();
            }
            let request_id = format!("vid-{base_id}");
            if request.is_background() {
                create(app, jobs, (request_id, trace), request, video, respond).await
            } else {
                generate(app, (request_id, trace), request, video, respond).await
            }
        }
        Some(Action::Retrieve(id)) => match jobs.get(&id) {
            Some(job) => response_of(respond(&request, &[Output::Job(Box::new(job))])),
            None => failed(&request, missing()),
        },
        Some(Action::List) => {
            let jobs: Vec<Output> = jobs
                .list()
                .into_iter()
                .map(|job| Output::Job(Box::new(job)))
                .collect();
            response_of(respond(&request, &jobs))
        }
        Some(Action::Cancel(id)) => match jobs.get(&id) {
            // The record goes; a generation still running ends with it.
            Some(job) if jobs.delete(&id) => {
                response_of(respond(&request, &[Output::Job(Box::new(job))]))
            }
            _ => failed(&request, missing()),
        },
        Some(Action::Content(id)) => {
            let Some(media) = jobs.content(&id) else {
                let error = if jobs.get(&id).is_some() {
                    ApiError::conflict("video has no completed content")
                } else {
                    missing()
                };
                return failed(&request, error);
            };
            let content_type = "video/mp4".to_owned();
            let head = respond(
                &request,
                &[Output::Media {
                    content_type: content_type.clone(),
                    length: media.len() as u64,
                }],
            );
            let (status, headers) = head_of(&head);
            if status != StatusCode::OK {
                return response_of(head);
            }
            let mut response = Response::new(Body::empty());
            *response.status_mut() = status;
            response.headers_mut().extend(headers);
            response
                .headers_mut()
                .insert(header::CONTENT_LENGTH, media.len().into());
            // The body registers before it writes a chunk, so an exec pauses it between two
            // chunks and the next image goes on streaming the same media from the byte this
            // process reached.
            let body = VideoContentRun::new(id.clone(), content_type, media);
            let opening = Opening::Streamed { keep_alive: false };
            match app.attach(&mut response, Box::new(body), opening, id) {
                Ok(()) => response,
                Err(error) => error.into_response(),
            }
        }
        Some(Action::Chat(_)) | None => {
            ApiError::server_error("the request states no video action").into_response()
        }
    }
}

/// Creates the background request of `video` and responds with its `queued` record. A task of
/// the job store consumes its events, publishing its progress and its result, so the job goes
/// on after the response is sent or dropped.
/// The engine request is named `request_id` and traced as `trace`.
async fn create(
    app: &Arc<AppState>,
    jobs: &Arc<VideoJobs>,
    (request_id, trace): (String, u64),
    request: Request,
    video: VideoGenerationRequest,
    respond: impl Fn(&Request, &[Output]) -> uniserve::handler::http::Response,
) -> Response {
    let leader = &app.leader;
    let (prepared, mut stream) = match leader.generate_video(request_id, video, trace).await {
        Ok(generation) => generation,
        Err(error) => return ApiError::from(error).into_response(),
    };

    // The base names a job, so a client's request identifier cannot collide with a kept one.
    let id = format!("video_{}", uuid::Uuid::new_v4().simple());
    let record = Job {
        id: id.clone(),
        model: leader.served_model_name().to_string(),
        created_at: crate::api::since_epoch().as_secs(),
        completed_at: None,
        expires_at: None,
        seconds: format!("{}", prepared.seconds()),
        num_frames: prepared.num_frames,
        fps: prepared.fps.get(),
        size: format!("{}x{}", prepared.size.width, prepared.size.height),
        status: JobStatus::Queued,
        phase: None,
        completed_steps: 0,
        // The deployment's denoiser fixes every request's step count.
        total_steps: leader
            .processor()
            .video_service()
            .map_or(0, |video| video.denoise_steps()),
        inference_time_s: None,
        stage_durations: None,
        error: None,
    };

    let store = Arc::clone(jobs);
    jobs.start(record.clone(), move |cancellation| async move {
        let mut clock = StageClock::default();
        let mut collector = ArtifactCollector::default();
        let result = loop {
            // Deletion or server shutdown ends the task; returning drops the stream, which
            // cancels the request in its scheduler.
            let event = tokio::select! {
                event = stream.next() => event,
                () = cancellation.cancelled() => return,
            };
            let event = match event.transpose() {
                Ok(event) => event,
                Err(error) => {
                    break Err(uniserve::handler::Failure {
                        status: 500,
                        code: "generation_failed".to_owned(),
                        message: error.to_string(),
                        param: None,
                    });
                }
            };
            if let Some((phase, steps)) = event.as_ref().and_then(|event| clock.observe(event)) {
                store.progress(&id, phase, steps);
            }
            if let ControlFlow::Break(result) = collector.push(event) {
                break result
                    .map(|artifact| artifact.media)
                    .map_err(|error| stream_failure(&error));
            }
        };

        // `finish` fails a result whose bytes do not fit the retained-byte budget, and
        // discards the result of a record deleted meanwhile.
        store.finish(&id, result, clock.finish());
    });

    response_of(respond(&request, &[Output::Job(Box::new(record))]))
}

/// Computes `video` while its connection waits and responds with its video: the handler's head
/// for its record, then the artifact's bytes. The engine request is named `request_id` and traced
/// as `trace`.
async fn generate(
    app: &Arc<AppState>,
    (request_id, trace): (String, u64),
    request: Request,
    video: VideoGenerationRequest,
    respond: impl Fn(&Request, &[Output]) -> uniserve::handler::http::Response,
) -> Response {
    let leader = &app.leader;
    let failed =
        |error: ApiError| response_of(respond(&request, &[Output::Failed(failure(&error))]));
    let (processed, mut stream) = match leader
        .generate_video(request_id.clone(), video, trace)
        .await
    {
        Ok(generation) => generation,
        Err(error) => return failed(ApiError::from(error)),
    };

    // The response waits for the engine's completion and its one artifact.
    let created_at = crate::api::since_epoch().as_secs();
    let mut collector = ArtifactCollector::default();
    let mut clock = StageClock::default();
    let artifact = loop {
        let event = match stream.next().await.transpose() {
            Ok(event) => event,
            Err(error) => return failed(ApiError::from(error)),
        };
        if let Some(event) = &event {
            clock.observe(event);
        }
        if let ControlFlow::Break(result) = collector.push(event) {
            match result {
                Ok(artifact) => break artifact,
                Err(error) => return failed(ApiError::from(error)),
            }
        }
    };

    let timing = clock.finish();
    let steps = leader
        .processor()
        .video_service()
        .map_or(0, |video| video.denoise_steps());
    let record = Job {
        id: request_id,
        model: leader.served_model_name().to_string(),
        created_at,
        completed_at: Some(crate::api::since_epoch().as_secs()),
        expires_at: None,
        seconds: format!("{}", processed.seconds()),
        num_frames: processed.num_frames,
        fps: processed.fps.get(),
        size: format!("{}x{}", processed.size.width, processed.size.height),
        status: JobStatus::Completed,
        phase: None,
        completed_steps: steps,
        total_steps: steps,
        inference_time_s: timing.as_ref().map(|timing| timing.inference_time_s),
        stage_durations: timing.map(|timing| timing.stage_durations),
        error: None,
    };
    let length = artifact.media.bytes().len();
    let head = respond(
        &request,
        &[
            Output::Job(Box::new(record)),
            Output::Media {
                content_type: artifact.content_type.clone(),
                length: length as u64,
            },
        ],
    );
    let (status, headers) = head_of(&head);
    if status != StatusCode::OK {
        return response_of(head);
    }
    let mut response = Response::new(media_body(Arc::new(ArtifactBytes(artifact.media))));
    *response.status_mut() = status;
    response.headers_mut().extend(headers);
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, length.into());
    response
}

/// The video request of `body`, of the media type `content_type`: JSON, or a
/// `multipart/form-data` form whose text parts carry the same fields, each read by its field's
/// own type ([`from_form`]: text for a string, a number for a number, JSON for the reference
/// list and the model's options).
///
/// # Errors
///
/// Both forms refuse fields outside the schema at every level (`deny_unknown_fields`); a form
/// refuses file parts and repeated fields. A JSON body that is not the schema is a
/// `json_parse_error`, a refused form an `invalid_request_error` naming its field (both `400`),
/// and another media type `415 Unsupported Media Type`.
pub(super) async fn parse(
    content_type: &str,
    body: Vec<u8>,
    trace: u64,
) -> Result<VideoGenerationRequest, ApiError> {
    service::span::begin(service::span::Stage::Parse, trace);
    let parsed = parsed(content_type, body).await;
    service::span::end(service::span::Stage::Parse, trace);
    parsed
}

async fn parsed(content_type: &str, body: Vec<u8>) -> Result<VideoGenerationRequest, ApiError> {
    if content_type.starts_with("multipart/form-data") {
        let request = axum::extract::Request::builder()
            .header(header::CONTENT_TYPE, content_type)
            .body(Body::from(body))
            .map_err(|error| ApiError::invalid_request(error.to_string(), None))?;
        let multipart = Multipart::from_request(request, &())
            .await
            .map_err(|error| ApiError::invalid_request(error.body_text(), None))?;
        from_form(parts(multipart).await?).map_err(|error| {
            let field = error.path().to_string();
            ApiError::invalid_request(error.into_inner().to_string(), Some(field))
        })
    } else if content_type
        .split(';')
        .next()
        .is_some_and(|value| value.trim() == "application/json")
    {
        serde_json::from_slice(&body).map_err(|error| {
            ApiError::json_parse_error(format!("Failed to parse the request body as JSON: {error}"))
        })
    } else {
        Err(ApiError::unsupported_media_type(
            "use application/json or multipart/form-data",
        ))
    }
}

/// A form's text parts, as `(field, text)` in body order.
async fn parts(mut multipart: Multipart) -> Result<Vec<(String, String)>, ApiError> {
    let invalid = |error: axum::extract::multipart::MultipartError| {
        ApiError::invalid_request(error.to_string(), None)
    };
    let mut parts = Vec::new();
    while let Some(field) = multipart.next_field().await.map_err(invalid)? {
        let name = field.name().unwrap_or("").to_owned();
        if field.file_name().is_some() {
            return Err(ApiError::invalid_request(
                format!("video field {name:?} must be text, not a file"),
                Some(name),
            ));
        }
        let text = field.text().await.map_err(invalid)?;
        parts.push((name, text));
    }
    Ok(parts)
}

/// A generated artifact's bytes as a response body reads them.
struct ArtifactBytes(Arc<dyn proto::request::ArtifactMedia>);

impl AsRef<[u8]> for ArtifactBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes()
    }
}

/// Streams `media` as a body of copied chunks of at most 64 KiB. The stream owns the `Arc`, so
/// the backing mapping lives until the body completes or is dropped.
fn media_body<M: AsRef<[u8]> + Send + Sync + 'static>(media: Arc<M>) -> Body {
    let chunks = futures::stream::try_unfold((media, 0_usize), |(media, offset)| async move {
        let bytes = media.as_ref().as_ref();
        if offset == bytes.len() {
            Ok::<_, std::convert::Infallible>(None)
        } else {
            let count = (bytes.len() - offset).min(64 * 1024);
            let chunk = Bytes::copy_from_slice(&bytes[offset..offset + count]);
            Ok(Some((chunk, (media, offset + count))))
        }
    });
    Body::from_stream(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_request() -> serde_json::Value {
        serde_json::json!({
            "model": "model",
            "prompt": "A river",
            "size": "64x64",
            "seconds": 5,
        })
    }

    /// A `multipart/form-data` body of text parts, and its media type.
    fn multipart(parts: &[(&str, &str)]) -> (&'static str, Vec<u8>) {
        let mut body = String::new();
        for (name, value) in parts {
            body.push_str(&format!(
                "--clip\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            ));
        }
        body.push_str("--clip--\r\n");
        ("multipart/form-data; boundary=clip", body.into_bytes())
    }

    /// A JSON body carrying `body`, and its media type.
    fn json_request(body: &serde_json::Value) -> (&'static str, Vec<u8>) {
        ("application/json", body.to_string().into_bytes())
    }

    async fn parse_of(
        (content_type, body): (&'static str, Vec<u8>),
    ) -> Result<VideoGenerationRequest, ApiError> {
        parse(content_type, body, 0).await
    }

    #[tokio::test]
    async fn json_and_multipart_normalize_to_the_same_request() {
        let references =
            r#"[{"type": "image", "url": "data:image/png;base64,AA==", "frame_index": 0}]"#;
        let json = json_request(&serde_json::json!({
            "model": "FastH3",
            "prompt": "A river",
            "size": "1344x768",
            "seconds": 5.5,
            "input_references": serde_json::from_str::<serde_json::Value>(references).unwrap(),
            "seed": 7,
        }));
        let multipart = multipart(&[
            ("model", "FastH3"),
            ("prompt", "A river"),
            ("size", "1344x768"),
            ("seconds", "5.5"),
            ("input_references", references),
            ("seed", "7"),
        ]);

        let left = parse_of(json).await.unwrap();
        let right = parse_of(multipart).await.unwrap();

        assert_eq!(left, right);
        assert_eq!(left.input_references[0].frame_index, Some(0));
        assert_eq!(left.seed, Some(7));
        assert_eq!(
            left.spec().unwrap().length,
            Some(scheduling::processing::video::Length::Seconds(5.5))
        );
    }

    /// Fields outside the schema, a nested one included, and file parts are refused in both
    /// formats, and a body without a prompt names the missing `prompt`.
    #[tokio::test]
    async fn fields_outside_the_schema_are_rejected_in_both_formats() {
        let mut extra = video_request();
        extra["task"] = serde_json::json!("t2va");
        let mut nested = video_request();
        nested["input_references"] =
            serde_json::json!([{"type": "image", "url": "data:,", "role": "keyframe"}]);
        let file = (
            "multipart/form-data; boundary=clip",
            b"--clip\r\nContent-Disposition: form-data; name=\"input_references\"; filename=\"image.png\"\r\n\r\nimage\r\n--clip--\r\n".to_vec(),
        );
        let requests = [
            json_request(&extra),
            json_request(&nested),
            multipart(&[("model", "FastH3"), ("input_reference", "image.png")]),
            file,
        ];
        for request in requests {
            match parse_of(request).await {
                Ok(body) => panic!("{body:?} was accepted"),
                Err(error) => assert_eq!(error.status_code(), StatusCode::BAD_REQUEST),
            }
        }

        for request in [
            json_request(&serde_json::json!({"model": "FastH3"})),
            multipart(&[("model", "FastH3")]),
        ] {
            let error = match parse_of(request).await {
                Ok(body) => panic!("{body:?} was accepted"),
                Err(error) => error,
            };
            assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
            let message = error.to_error_response().error.message;
            assert!(message.contains("prompt"), "{message}");
        }
    }

    /// Another media type is refused as unsupported.
    #[tokio::test]
    async fn a_body_of_another_media_type_is_unsupported() {
        let error = parse("text/plain", b"x".to_vec(), 0).await.unwrap_err();
        assert_eq!(error.status_code(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
}
