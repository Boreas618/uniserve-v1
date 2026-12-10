//! Video APIs: HLSE's `/v1/videos`, sent as the task builds it, and the
//! native forms the baselines this harness compares with take for the same work.
//!
//! The synchronous route responds with the MP4 itself; the job route responds
//! with a job, polled until it completes, whose content is then downloaded.
//! Encoded bodies stay in host memory and are inspected only after the load,
//! so no media work delays the next request; even an invalid body is kept for
//! the run's failure artifacts.
//!
//! External baseline backends (SGLang, vLLM-Omni, FastVideo) take a video
//! request in their own forms; the point's `video.native_task` (or the row's
//! `task` field) declares the backend task identifier rather than hardcoding a
//! model family.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};

use super::TaskRequest;
use crate::record::{Clock, Record, text_of};
use crate::spec::VideoBackend;

/// The headers a synchronous route reports its timings in.
const TIMING_HEADERS: [&str; 3] = [
    "x-inference-time-s",
    "x-stage-durations",
    "x-peak-memory-mb",
];
/// The headers a synchronous route reports the shape it generated in.
const SHAPE_HEADERS: [&str; 3] = ["x-video-size", "x-video-num-frames", "x-video-fps"];

/// A request's body, as its backend takes it.
pub enum Native {
    Json(Map<String, Value>),
    /// A multipart form: its text fields, then its files as
    /// `(name, file name, media type, bytes)`.
    Form(
        Vec<(String, String)>,
        Vec<(String, String, String, Vec<u8>)>,
    ),
}

/// The body the request's backend takes for the request's work.
///
/// # Errors
///
/// When the request carries no video settings, or its backend cannot be sent
/// its references as the same work: in their order, or with a field it lacks.
pub fn native_request(request: &TaskRequest) -> Result<Native> {
    let TaskRequest::Video {
        payload,
        video,
        shape,
        reference_media,
        ..
    } = request
    else {
        bail!("a video request carries its point's video settings");
    };
    if video.backend == VideoBackend::Hlse {
        return Ok(Native::Json(payload.clone()));
    }
    let references: Vec<Map<String, Value>> = payload
        .get("input_references")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_object).cloned().collect())
        .unwrap_or_default();
    let task = resolve_native_task(payload, video.native_task.as_deref())?;
    let field = |key: &str| payload.get(key).cloned().unwrap_or(Value::Null);
    match video.backend {
        VideoBackend::Hlse => unreachable!("handled above"),
        VideoBackend::Sglang => {
            // Native admission names its resolution by the short edge and an aspect
            // ratio and its frames by a duration, which the point states as the
            // ones resolving to its shape; each reference is a condition whose
            // role is `keyframe` for an anchor and `reference` otherwise.
            let conditions: Vec<Value> = references
                .iter()
                .map(|reference| {
                    let mut condition = Map::new();
                    condition.insert("type".into(), reference["type"].clone());
                    condition.insert("uri".into(), reference["url"].clone());
                    let role = if reference.contains_key("frame_index") {
                        "keyframe"
                    } else {
                        "reference"
                    };
                    condition.insert("role".into(), role.into());
                    for name in ["frame_index", "start_time_seconds"] {
                        if let Some(value) = reference.get(name) {
                            condition.insert(name.into(), value.clone());
                        }
                    }
                    Value::Object(condition)
                })
                .collect();
            let mut body = Map::new();
            body.insert("model".into(), field("model"));
            body.insert("prompt".into(), field("prompt"));
            body.insert("task".into(), task.into());
            body.insert("conditions".into(), Value::Array(conditions));
            body.insert(
                "target".into(),
                json!({
                    "short_edge": shape.width.min(shape.height),
                    "aspect_ratio": video.aspect_ratio,
                    "duration_seconds": video.duration_seconds,
                }),
            );
            body.insert("seed".into(), field("seed"));
            body.extend(video.schedule());
            body.extend(video.extra_params.clone());
            Ok(Native::Json(body))
        }
        VideoBackend::VllmOmni => {
            type_order(video.backend, &references)?;
            // Omni counts schedule intervals (denoiser forwards), not points.
            // Media go up as repeated `input_references` parts, classified by
            // media type; keyframes take their indices in extra_params.
            let keyframes: Vec<Value> = references
                .iter()
                .filter_map(|reference| reference.get("frame_index").cloned())
                .collect();
            ensure!(
                keyframes.is_empty()
                    || references.iter().all(|reference| {
                        reference.contains_key("frame_index")
                            && reference.get("type").and_then(Value::as_str) == Some("image")
                    }),
                "vLLM-Omni accepts keyframes only when every reference is an anchored image"
            );
            let steps = video.num_inference_steps.context("vLLM-Omni's schedule")?;
            let mut extra = Map::new();
            extra.insert("task".into(), task.into());
            extra.insert(
                "duration".into(),
                video
                    .duration_seconds
                    .context("vLLM-Omni's duration")?
                    .into(),
            );
            extra.insert(
                "audio_flow_shift".into(),
                video
                    .audio_flow_shift
                    .context("vLLM-Omni's audio shift")?
                    .into(),
            );
            if !keyframes.is_empty() {
                extra.insert("frame_indices".into(), Value::Array(keyframes));
            }
            let starts: Vec<f64> = references
                .iter()
                .filter(|reference| reference.get("type").and_then(Value::as_str) == Some("video"))
                .map(|reference| {
                    reference
                        .get("start_time_seconds")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                })
                .collect();
            if starts.iter().any(|start| *start != 0.0) {
                extra.insert("start_time_seconds".into(), json!(starts));
            }
            extra.extend(video.extra_params.clone());
            let fields = vec![
                ("model".to_owned(), text_of(&field("model"))),
                ("prompt".to_owned(), text_of(&field("prompt"))),
                ("seed".to_owned(), text_of(&field("seed"))),
                ("width".to_owned(), shape.width.to_string()),
                ("height".to_owned(), shape.height.to_string()),
                (
                    "aspect_ratio".to_owned(),
                    video.aspect_ratio.clone().unwrap_or_default(),
                ),
                ("fps".to_owned(), shape.fps.to_string()),
                ("num_frames".to_owned(), shape.frames.to_string()),
                ("num_inference_steps".to_owned(), (steps - 1).to_string()),
                ("guidance_scale".to_owned(), "1.0".to_owned()),
                (
                    "flow_shift".to_owned(),
                    format!("{:?}", video.flow_shift.context("vLLM-Omni's shift")?),
                ),
                ("extra_params".to_owned(), serde_json::to_string(&extra)?),
            ];
            let files = reference_media
                .iter()
                .map(|media| {
                    let name = std::path::Path::new(&media.path)
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    (
                        "input_references".to_owned(),
                        name,
                        media.mime.clone(),
                        media.data.clone(),
                    )
                })
                .collect();
            Ok(Native::Form(fields, files))
        }
        VideoBackend::Fastvideo => {
            type_order(video.backend, &references)?;
            // FastVideo takes its shifts from the checkpoint and counts the
            // schedule in sigma points, or in fused-block forwards for a
            // parallel-decoding student; it validates an aligned frame count, so
            // the stated frames carry the work, an integral duration beside
            // them. References name local files by path in its typed fields; it
            // has no keyframe or start-offset fields.
            let points = video.num_inference_steps.context("FastVideo's schedule")?;
            let mut body = Map::new();
            body.insert("model".into(), field("model"));
            body.insert("prompt".into(), field("prompt"));
            body.insert("seed".into(), field("seed"));
            body.insert("size".into(), shape.size().into());
            body.insert("fps".into(), shape.fps.into());
            body.insert(
                "num_inference_steps".into(),
                (if video.parallel_decoding {
                    points - 1
                } else {
                    points
                })
                .into(),
            );
            body.insert("num_frames".into(), shape.frames.into());
            let seconds = video.duration_seconds.context("FastVideo's duration")?;
            if seconds.fract() == 0.0 {
                body.insert("seconds".into(), seconds.into());
            }
            if references.is_empty() {
                return Ok(Native::Json(body));
            }
            let mut typed: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
            ensure!(
                references.len() == reference_media.len(),
                "every FastVideo reference names its media"
            );
            for (reference, media) in references.iter().zip(reference_media) {
                ensure!(
                    !reference.contains_key("frame_index"),
                    "FastVideo takes references without keyframes"
                );
                ensure!(
                    reference
                        .get("start_time_seconds")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                        == 0.0,
                    "FastVideo has no reference start offset"
                );
                let (field, key) = match reference.get("type").and_then(Value::as_str) {
                    Some("image") => ("image_reference", "image_url"),
                    Some("video") => ("video_reference", "video_url"),
                    Some("audio") => ("audio_reference", "audio_url"),
                    other => bail!("unknown FastVideo reference type {other:?}"),
                };
                typed
                    .entry(field)
                    .or_default()
                    .push(json!({key: media.path}));
            }
            body.insert("task".into(), task.into());
            for (field, items) in typed {
                body.insert(field.into(), Value::Array(items));
            }
            Ok(Native::Json(body))
        }
    }
}

/// Resolves the backend task name for a non-HLSE baseline video request from
/// the row payload's `task` field or the point's `video.native_task`.
fn resolve_native_task<'a>(
    payload: &'a Map<String, Value>,
    configured: Option<&'a str>,
) -> Result<&'a str> {
    if let Some(task) = payload
        .get("task")
        .and_then(Value::as_str)
        .filter(|task| !task.is_empty())
    {
        return Ok(task);
    }
    if let Some(task) = configured.filter(|task| !task.is_empty()) {
        return Ok(task);
    }
    bail!("non-HLSE video backend requires `video.native_task` or a per-row `task` field")
}

/// A type-grouping backend presents images, then videos, then audio: the
/// references must already be in that order.
fn type_order(backend: VideoBackend, references: &[Map<String, Value>]) -> Result<()> {
    let order: Vec<u8> = references
        .iter()
        .map(
            |reference| match reference.get("type").and_then(Value::as_str) {
                Some("image") => Ok(0),
                Some("video") => Ok(1),
                Some("audio") => Ok(2),
                other => bail!("unknown video reference type {other:?}"),
            },
        )
        .collect::<Result<_>>()?;
    ensure!(
        order.windows(2).all(|pair| pair[0] <= pair[1]),
        "{backend:?} presents images, then videos, then audio; the request's references must already be in that order"
    );
    Ok(())
}

/// Sends a video request, polls a job until it completes, and collects the
/// media's bytes.
pub async fn receive(
    client: &reqwest::Client,
    clock: &Clock,
    base_url: &str,
    request: &TaskRequest,
    record: &mut Record,
) -> Result<()> {
    let TaskRequest::Video {
        endpoint, video, ..
    } = request
    else {
        bail!("a video request carries its point's video settings");
    };
    let url = format!("{}{endpoint}", base_url.trim_end_matches('/'));
    let native = native_request(request)?;
    let build = |builder: reqwest::RequestBuilder| -> Result<reqwest::RequestBuilder> {
        Ok(match &native {
            Native::Json(body) => builder.json(body),
            Native::Form(fields, files) => {
                let mut form = reqwest::multipart::Form::new();
                for (name, value) in fields {
                    form = form.text(name.clone(), value.clone());
                }
                for (name, file, mime, data) in files {
                    let part = reqwest::multipart::Part::bytes(data.clone())
                        .file_name(file.clone())
                        .mime_str(mime)?;
                    form = form.part(name.clone(), part);
                }
                builder.multipart(form)
            }
        })
    };
    if endpoint.ends_with("/sync") {
        return media_body(build(client.post(&url))?, clock, record).await;
    }
    let response = build(client.post(&url))?.send().await?;
    let status = response.status().as_u16();
    record.note_http(clock, status);
    if status >= 400 {
        let detail = response.text().await.unwrap_or_default();
        record.fail_http_status(clock, status, detail.chars().take(500).collect());
        return Ok(());
    }
    let mut job: Value = response.json().await?;
    let id = job
        .get("id")
        .map(text_of)
        .context("a video job without an id")?;
    let poll = format!("{url}/{}", url_escape(&id));
    loop {
        match job.get("status").and_then(Value::as_str) {
            Some("completed") => break,
            Some("failed" | "cancelled") => {
                record.close_now(clock);
                let error = job.get("error").cloned().unwrap_or_else(|| job.clone());
                record.mark_failure("video_job_failed", Some(text_of(&error)));
                return Ok(());
            }
            Some("queued" | "in_progress" | "running" | "pending" | "processing") => {}
            other => {
                record.close_now(clock);
                record.mark_failure(
                    "video_job_unknown_status",
                    Some(format!("unexpected video job status {other:?}")),
                );
                return Ok(());
            }
        }
        tokio::time::sleep(std::time::Duration::from_secs_f64(video.poll_interval_s)).await;
        let response = client.get(&poll).send().await?;
        let status = response.status().as_u16();
        if status >= 400 {
            let detail = response.text().await.unwrap_or_default();
            record.fail_http_status(clock, status, detail.chars().take(500).collect());
            return Ok(());
        }
        job = response.json().await?;
    }
    record.record_video_timings(
        job.get("inference_time_s"),
        job.get("stage_durations"),
        job.get("peak_storage_mb"),
    );
    record.record_served_shape(
        job.get("size").map(text_of).as_deref(),
        job.get("num_frames").map(text_of).as_deref(),
        job.get("fps").map(text_of).as_deref(),
    );
    let content = match job
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| !url.is_empty())
    {
        Some(relative) => join_url(base_url, relative),
        None => format!("{poll}/content"),
    };
    media_body(client.get(&content), clock, record).await
}

/// A media response: its type, its bytes (kept even when invalid), and, on a
/// synchronous route, the timings and shape its headers report (a job's content
/// download carries none, and the job's stand).
async fn media_body(
    builder: reqwest::RequestBuilder,
    clock: &Clock,
    record: &mut Record,
) -> Result<()> {
    let response = builder.send().await?;
    let status = response.status().as_u16();
    let mime = super::header(&response, "content-type");
    let headers = response.headers().clone();
    let data = response.bytes().await?.to_vec();
    if !record.record_video_body(clock, status, mime, data) {
        return Ok(());
    }
    let value = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    if TIMING_HEADERS
        .iter()
        .any(|name| headers.contains_key(*name))
    {
        record.record_video_timings(
            value("x-inference-time-s").map(Value::String).as_ref(),
            value("x-stage-durations").map(Value::String).as_ref(),
            value("x-peak-memory-mb").map(Value::String).as_ref(),
        );
    }
    if SHAPE_HEADERS.iter().any(|name| headers.contains_key(*name)) {
        record.record_served_shape(
            value(SHAPE_HEADERS[0]).as_deref(),
            value(SHAPE_HEADERS[1]).as_deref(),
            value(SHAPE_HEADERS[2]).as_deref(),
        );
    }
    Ok(())
}

/// Percent-escapes a path segment.
fn url_escape(segment: &str) -> String {
    segment
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (byte as char).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect()
}

/// A job's content URL against the server's origin.
fn join_url(base: &str, relative: &str) -> String {
    if relative.starts_with("http://") || relative.starts_with("https://") {
        return relative.to_owned();
    }
    let base = base.trim_end_matches('/');
    if let Some(path) = relative.strip_prefix('/') {
        // An absolute path replaces the origin's path.
        let origin = base
            .find("://")
            .and_then(|scheme| base[scheme + 3..].find('/').map(|path| scheme + 3 + path));
        return format!("{}/{path}", origin.map_or(base, |end| &base[..end]));
    }
    format!("{base}/{relative}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_order_rejects_unknown_reference_type() {
        let refs: Vec<Map<String, Value>> = vec![
            serde_json::from_value(json!({"type": "image"})).unwrap(),
            serde_json::from_value(json!({"type": "subtitle"})).unwrap(),
        ];
        let err = type_order(VideoBackend::Fastvideo, &refs)
            .expect_err("unknown reference type must fail");
        assert!(err.to_string().contains("unknown video reference type"));
    }
}
