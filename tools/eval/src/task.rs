//! The task kinds the public APIs define: what a point requests for each row,
//! and how its records are judged.
//!
//! A task maps a row ([`Example`]) to an HTTP request ([`TaskRequest`]) and
//! validates the run's records against the task's observable specification. The
//! profile loader consults a task's rules (its endpoints, its streaming default,
//! whether it takes image settings, a question or an image count, what a video
//! point must state) before a point exists.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};

use crate::record::{Example, Record, Validation, VideoShape};
use crate::spec::{IMAGES_GENERATIONS, Point, TaskName, VideoBackend, parse_size};
use crate::transport::{ReferenceMedia, TaskRequest};

/// The system message every measured GSM8K request carries.
pub const GSM8K_SYSTEM_PROMPT: &str = "Solve the problem step by step. End your answer with the final answer on its own line in the form `#### <number>`.";

/// Media types of the reference files the video request API accepts, by
/// suffix.
pub const MEDIA_TYPES: &[(&str, &str)] = &[
    (".jpg", "image/jpeg"),
    (".jpeg", "image/jpeg"),
    (".png", "image/png"),
    (".webp", "image/webp"),
    (".mp4", "video/mp4"),
    (".mov", "video/quicktime"),
    (".mp3", "audio/mpeg"),
    (".wav", "audio/wav"),
];

/// A task bound to the point it serves.
pub struct Task {
    pub point: Point,
    reference_root: Option<PathBuf>,
}

impl Task {
    pub fn new(point: Point) -> Self {
        let reference_root = point
            .video
            .reference_root
            .as_deref()
            .filter(|root| !root.is_empty())
            .map(|root| {
                Path::new(root)
                    .canonicalize()
                    .unwrap_or_else(|_| PathBuf::from(root))
            });
        Self {
            point,
            reference_root,
        }
    }

    pub fn name(&self) -> TaskName {
        self.point.task
    }

    /// The request of one row.
    ///
    /// # Errors
    ///
    /// When the row lacks what the task needs: an input image, a frame count,
    /// references that fit the video request API, or a video request its
    /// backend cannot take as the same work.
    pub fn build_request(&self, example: &Example) -> Result<TaskRequest> {
        let point = &self.point;
        match point.task {
            TaskName::Text => {
                // A row's non-empty messages replace its prompt as the
                // conversation; the limit is the row's output_len, else the
                // point's max_tokens, else none.
                let limit = example.output_len.or(point.sampling.max_tokens);
                let mut payload = self.chat_payload(example, true);
                if let Some(limit) = limit {
                    payload.insert("max_completion_tokens".into(), limit.into());
                }
                self.apply_sampling(&mut payload);
                Ok(TaskRequest::chat(&point.endpoint, payload, true))
            }
            TaskName::Gsm8k => {
                let limit = example.max_tokens.or(point.sampling.max_tokens);
                let mut payload = Map::new();
                payload.insert("model".into(), point.model.clone().into());
                payload.insert(
                    "messages".into(),
                    json!([
                        {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
                        {"role": "user", "content": example.prompt},
                    ]),
                );
                payload.insert("stream".into(), true.into());
                payload.insert("stream_options".into(), json!({"include_usage": true}));
                if let Some(limit) = limit {
                    payload.insert("max_completion_tokens".into(), limit.into());
                }
                self.apply_sampling(&mut payload);
                Ok(TaskRequest::chat(&point.endpoint, payload, true))
            }
            TaskName::T2i => {
                // The images endpoint takes no text-sampling fields: the image
                // settings map onto its schema and extra_body is merged last.
                // It generates one image per request.
                if point.endpoint == IMAGES_GENERATIONS {
                    let mut payload = Map::new();
                    payload.insert("model".into(), point.model.clone().into());
                    payload.insert("prompt".into(), example.prompt.clone().into());
                    self.apply_image_generations(&mut payload, example);
                    payload.extend(point.sampling.extra_body.clone());
                    return Ok(TaskRequest::images(&point.endpoint, payload));
                }
                let mut payload = Map::new();
                payload.insert("model".into(), point.model.clone().into());
                payload.insert("modalities".into(), json!(["image"]));
                payload.insert(
                    "messages".into(),
                    json!([{"role": "user", "content": example.prompt}]),
                );
                payload.insert(
                    "image_config".into(),
                    Value::Object(self.image_fields(example, true)),
                );
                self.apply_sampling(&mut payload);
                Ok(TaskRequest::chat(&point.endpoint, payload, false))
            }
            TaskName::I2i => {
                let mut payload = Map::new();
                payload.insert("model".into(), point.model.clone().into());
                payload.insert("modalities".into(), json!(["image"]));
                payload.insert("messages".into(), self.image_message(example)?);
                payload.insert(
                    "image_config".into(),
                    Value::Object(self.image_fields(example, point.image.image_count.is_some())),
                );
                self.apply_sampling(&mut payload);
                Ok(TaskRequest::chat(&point.endpoint, payload, false))
            }
            TaskName::I2t => {
                // This task honours sampling.stream; a stream carries the usage
                // the validation requires only with include_usage.
                let limit = example
                    .max_tokens
                    .or(point.sampling.max_tokens)
                    .unwrap_or(512);
                let mut payload = Map::new();
                payload.insert("model".into(), point.model.clone().into());
                payload.insert("messages".into(), self.image_message(example)?);
                payload.insert("modalities".into(), json!(["text"]));
                payload.insert("max_completion_tokens".into(), limit.into());
                self.apply_sampling(&mut payload);
                let stream = point.sampling.stream;
                if stream {
                    payload.insert("stream".into(), true.into());
                    payload.insert("stream_options".into(), json!({"include_usage": true}));
                }
                Ok(TaskRequest::chat(&point.endpoint, payload, stream))
            }
            TaskName::Interleave => {
                let limit = example
                    .max_tokens
                    .or(point.sampling.max_tokens)
                    .unwrap_or(512);
                let mut payload = Map::new();
                payload.insert("model".into(), point.model.clone().into());
                payload.insert("stream".into(), true.into());
                payload.insert("stream_options".into(), json!({"include_usage": true}));
                payload.insert("modalities".into(), json!(["text", "image"]));
                payload.insert(
                    "messages".into(),
                    json!([{"role": "user", "content": example.prompt}]),
                );
                payload.insert("max_completion_tokens".into(), limit.into());
                payload.insert(
                    "image_config".into(),
                    Value::Object(self.image_fields(example, false)),
                );
                self.apply_sampling(&mut payload);
                Ok(TaskRequest::chat(&point.endpoint, payload, true))
            }
            TaskName::Video => self.video_request(example),
        }
    }

    /// The chat body of a text row: its messages, else its prompt as one user
    /// message, and the functions it offers.
    fn chat_payload(&self, example: &Example, stream: bool) -> Map<String, Value> {
        let messages = match &example.messages {
            Some(messages) if !messages.is_empty() => Value::Array(messages.clone()),
            _ => json!([{"role": "user", "content": example.prompt}]),
        };
        let mut payload = Map::new();
        payload.insert("model".into(), self.point.model.clone().into());
        payload.insert("messages".into(), messages);
        if let Some(tools) = example.tools.as_ref().filter(|tools| !tools.is_empty()) {
            payload.insert("tools".into(), Value::Array(tools.clone()));
        }
        if let Some(salt) = &example.cache_salt {
            payload.insert("cache_salt".into(), salt.clone().into());
        }
        payload.insert("stream".into(), stream.into());
        payload.insert("stream_options".into(), json!({"include_usage": true}));
        payload
    }

    /// One user message of the row's prompt and its input image.
    fn image_message(&self, example: &Example) -> Result<Value> {
        Ok(json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": example.prompt},
                {"type": "image_url", "image_url": {"url": input_image_url(example)?}},
            ],
        }]))
    }

    /// The point's sampling fields, each only when set, and `extra_body` merged
    /// last so its keys override every field set before.
    fn apply_sampling(&self, payload: &mut Map<String, Value>) {
        let sampling = &self.point.sampling;
        let fields: [(&str, Option<Value>); 8] = [
            ("temperature", sampling.temperature.map(Value::from)),
            ("top_p", sampling.top_p.map(Value::from)),
            ("ignore_eos", sampling.ignore_eos.map(Value::from)),
            ("top_k", sampling.top_k.map(Value::from)),
            ("min_p", sampling.min_p.map(Value::from)),
            (
                "repetition_penalty",
                sampling.repetition_penalty.map(Value::from),
            ),
            (
                "frequency_penalty",
                sampling.frequency_penalty.map(Value::from),
            ),
            (
                "presence_penalty",
                sampling.presence_penalty.map(Value::from),
            ),
        ];
        for (key, value) in fields {
            if let Some(value) = value {
                payload.insert(key.into(), value);
            }
        }
        if let Some(seed) = sampling.sampling_seed {
            payload.insert("seed".into(), seed.into());
        }
        payload.extend(sampling.extra_body.clone());
    }

    /// The image settings in the chat-completions `image_config` layout: the
    /// row's width, height and steps over the point's, the row's seed over the
    /// load's, width and height only as a pair, `num_images` when asked and
    /// stated.
    fn image_fields(&self, example: &Example, include_count: bool) -> Map<String, Value> {
        let image = &self.point.image;
        let width = example.width.or(image.width);
        let height = example.height.or(image.height);
        let steps = example.steps.or(image.steps);
        let seed = example.seed.unwrap_or(self.point.load.seed as i64);
        let mut payload = Map::new();
        payload.insert("seed".into(), seed.into());
        if include_count && let Some(count) = image.image_count {
            payload.insert("num_images".into(), count.into());
        }
        if let (Some(width), Some(height)) = (width, height) {
            payload.insert("width".into(), width.into());
            payload.insert("height".into(), height.into());
        }
        if let Some(steps) = steps {
            payload.insert("steps".into(), steps.into());
        }
        if let Some(scale) = image.guidance_scale {
            payload.insert("guidance_scale".into(), scale.into());
        }
        if let Some(scale) = image.image_guidance_scale {
            payload.insert("image_guidance_scale".into(), scale.into());
        }
        if let Some(norm) = &image.cfg_norm {
            payload.insert("cfg_norm".into(), norm.clone().into());
        }
        if let Some(shift) = image.timestep_shift {
            payload.insert("timestep_shift".into(), shift.into());
        }
        if let Some(interval) = image.cfg_interval {
            payload.insert("cfg_interval".into(), json!(interval));
        }
        if let Some(ratio) = &example.aspect_ratio {
            payload.insert("resolution".into(), ratio.clone().into());
        }
        payload
    }

    /// The image settings on the images API's schema: width and height as one
    /// `size`, no count and no `resolution`.
    fn apply_image_generations(&self, payload: &mut Map<String, Value>, example: &Example) {
        let rendered = self.image_fields(example, false);
        if let (Some(width), Some(height)) = (rendered.get("width"), rendered.get("height")) {
            payload.insert("size".into(), format!("{width}x{height}").into());
        }
        for key in [
            "steps",
            "seed",
            "guidance_scale",
            "image_guidance_scale",
            "cfg_norm",
            "timestep_shift",
            "cfg_interval",
        ] {
            if let Some(value) = rendered.get(key) {
                payload.insert(key.into(), value.clone());
            }
        }
    }

    /// One video request: the point's size and frame rate, the row's frame
    /// count or the point's, the row's seed or the load's, and the row's
    /// references, whose media are read here, before measurement.
    fn video_request(&self, example: &Example) -> Result<TaskRequest> {
        let point = &self.point;
        let video = &point.video;
        TaskName::Video.check_video(video, &format!("benchmark {} video", point.name))?;
        let frames = example
            .num_frames
            .or(video.num_frames)
            .filter(|frames| *frames >= 1)
            .with_context(|| {
                format!(
                    "row {}: num_frames must be a positive integer, stated by the row or by the point's \
                     video.num_frames",
                    example.id
                )
            })?;
        let (width, height) = parse_size(video.size.as_deref().unwrap_or_default())?;
        let shape = VideoShape {
            width,
            height,
            frames,
            fps: video.fps.unwrap_or_default(),
        };
        let (references, media) = self.references(example)?;
        let mut payload = Map::new();
        payload.insert("model".into(), point.model.clone().into());
        payload.insert("prompt".into(), example.prompt.clone().into());
        payload.insert("size".into(), shape.size().into());
        payload.insert("num_frames".into(), shape.frames.into());
        payload.insert("fps".into(), shape.fps.into());
        payload.insert(
            "seed".into(),
            example.seed.unwrap_or(point.load.seed as i64).into(),
        );
        if !references.is_empty() {
            payload.insert("input_references".into(), Value::Array(references));
        }
        let request = TaskRequest::Video {
            endpoint: point.endpoint.clone(),
            payload,
            video: Box::new(video.clone()),
            shape,
            reference_media: media,
        };
        // A request its backend cannot take as the same work fails here, before
        // measurement, rather than as a measured transport failure.
        crate::transport::video::native_request(&request)?;
        Ok(request)
    }

    /// A row's references and their media in row order, each naming its file by
    /// an absolute `file://` URL. A row is checked only as far as the request
    /// API's reference fields and the backends' upload forms depend on it; the
    /// server enforces the model's own rules on which references it takes.
    fn references(&self, example: &Example) -> Result<(Vec<Value>, Vec<ReferenceMedia>)> {
        let rows = example.input_references.as_deref().unwrap_or_default();
        if rows.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let root = self.reference_root.as_ref().with_context(|| {
            format!(
                "row {}: input_references need the point's video.reference_root",
                example.id
            )
        })?;
        let mut references = Vec::new();
        let mut media = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let context = format!("row {} input_references[{index}]", example.id);
            let mut unknown: Vec<&str> = row
                .keys()
                .map(String::as_str)
                .filter(|key| !["type", "media", "frame_index", "start_time_seconds"].contains(key))
                .collect();
            unknown.sort_unstable();
            ensure!(unknown.is_empty(), "{context}: unknown keys {unknown:?}");
            let kind = row.get("type").and_then(Value::as_str).unwrap_or_default();
            let family = match kind {
                "image" => "image/",
                "video" => "video/",
                "audio" => "audio/",
                _ => bail!("{context}: unknown type {kind:?}"),
            };
            if let Some(anchor) = row.get("frame_index") {
                ensure!(anchor.is_i64(), "{context}: frame_index must be an integer");
            }
            let relative = row.get("media").and_then(Value::as_str).unwrap_or_default();
            let path = root.join(relative);
            let path = path
                .canonicalize()
                .with_context(|| format!("{context}: {}", path.display()))?;
            let suffix = path
                .extension()
                .map(|extension| format!(".{}", extension.to_string_lossy().to_lowercase()))
                .unwrap_or_default();
            let mime = MEDIA_TYPES
                .iter()
                .find(|(known, _)| *known == suffix)
                .map(|(_, mime)| *mime)
                .filter(|mime| mime.starts_with(family))
                .with_context(|| {
                    format!(
                        "{context}: {} is not {kind} media",
                        path.file_name()
                            .map(|name| name.to_string_lossy())
                            .unwrap_or_default()
                    )
                })?;
            let mut reference = Map::new();
            reference.insert("type".into(), kind.into());
            reference.insert("url".into(), format!("file://{}", path.display()).into());
            for name in ["frame_index", "start_time_seconds"] {
                if let Some(value) = row.get(name).filter(|value| !value.is_null()) {
                    reference.insert(name.into(), value.clone());
                }
            }
            references.push(Value::Object(reference));
            media.push(ReferenceMedia {
                path: path.display().to_string(),
                mime: mime.to_owned(),
                data: std::fs::read(&path)
                    .with_context(|| format!("{context}: reading {}", path.display()))?,
            });
        }
        Ok((references, media))
    }

    /// The request-level checks every task makes beside its own.
    ///
    /// # Errors
    ///
    /// When the task's own checks name `all_requests_succeeded`.
    pub fn validate(&self, records: &[&Record]) -> Result<Validation> {
        let mut common = Validation::of([(
            "all_requests_succeeded",
            !records.is_empty() && records.iter().all(|record| record.is_success()),
        )]);
        common.add_stat("request_count", records.len());
        common.add_stat(
            "successful_requests",
            records.iter().filter(|record| record.is_success()).count(),
        );
        common.merged(self.validate_output(records))
    }

    /// The checks the task makes of its outputs.
    pub fn validate_output(&self, records: &[&Record]) -> Validation {
        let point = &self.point;
        let any = !records.is_empty();
        match point.task {
            TaskName::Text | TaskName::I2t => {
                let mut validation = Validation::of([("server_usage", server_usage(records))]);
                if point.sampling.ignore_eos == Some(true) {
                    validation.add_check("fixed_output_length", fixed_length(records));
                }
                validation
            }
            TaskName::Gsm8k => {
                let score = crate::score::score(records);
                let mut validation = Validation::of([(
                    "gold_answers",
                    any && records
                        .iter()
                        .all(|record| crate::score::reference_answer(record).is_some()),
                )]);
                for (key, value) in [
                    ("correct", score.correct),
                    ("total", score.total),
                    ("unparseable_predictions", score.unparseable),
                    ("decided_by_marker", score.by_marker),
                    ("decided_by_boxed", score.by_boxed),
                    ("without_answer_form", score.without_form),
                ] {
                    validation.add_stat(key, value);
                }
                validation
            }
            TaskName::T2i => {
                let count = point.image.image_count.unwrap_or_default() as usize;
                let mut validation = Validation::of(self.image_checks(records));
                validation.add_check(
                    "exact_image_count",
                    any && records.iter().all(|record| record.image_count() == count),
                );
                let total: usize = records.iter().map(|record| record.image_count()).sum();
                validation.add_stat("completed_images", total);
                validation.add_stat("images_per_request", mean(total, records.len()));
                validation
            }
            TaskName::I2i => {
                let mut validation = Validation::of(self.image_checks(records));
                validation.add_check(
                    "image_output",
                    any && records.iter().all(|record| record.image_count() > 0),
                );
                if let Some(count) = point.image.image_count {
                    validation.add_check(
                        "exact_image_count",
                        records
                            .iter()
                            .all(|record| record.image_count() == count as usize),
                    );
                }
                validation
            }
            TaskName::Interleave => {
                // How many images a response holds is the model's choice: the run
                // is valid once interleaving was exercised, some request having
                // produced an image.
                let mut validation = Validation::of(self.image_checks(records));
                validation.add_check(
                    "visible_text",
                    any && records.iter().all(|record| record.has_text()),
                );
                validation.add_check("server_usage", server_usage(records));
                let total: usize = records.iter().map(|record| record.image_count()).sum();
                validation.add_check("produced_images", total > 0);
                validation.add_stat("completed_images", total);
                validation.add_stat("images_per_request", mean(total, records.len()));
                validation.add_stat(
                    "zero_image_requests",
                    records
                        .iter()
                        .filter(|record| record.image_count() == 0)
                        .count(),
                );
                validation
            }
            TaskName::Video => self.video_checks(records),
        }
    }

    /// The task's own metrics for the summary, which replace generic ones of the
    /// same name: GSM8K's accuracy; none for the others.
    pub fn summary_metrics(&self, records: &[&Record]) -> Map<String, Value> {
        let mut metrics = Map::new();
        if self.point.task == TaskName::Gsm8k {
            let score = crate::score::score(records);
            metrics.insert("accuracy".into(), score.accuracy().into());
            metrics.insert("correct".into(), score.correct.into());
            metrics.insert("total".into(), score.total.into());
        }
        metrics
    }

    /// Decoded image sizes against the point's stated width and height (per-row
    /// overrides are not considered; an unset dimension is not checked).
    fn image_checks(&self, records: &[&Record]) -> [(&'static str, bool); 1] {
        let image = &self.point.image;
        let dimensions = records
            .iter()
            .all(|record| record.images_match_size(image.width, image.height));
        [("image_dimensions", dimensions)]
    }

    /// Decodes and classifies a video response, outside the load window.
    pub fn inspect_output(&self, record: &mut Record) {
        let probe_timeout = std::time::Duration::from_secs_f64(self.point.video.probe_timeout_s);
        let decode_chunk_bytes = self.point.video.decode_chunk_bytes;
        record.inspect_video_body(
            |data, declared| {
                crate::media::inspect_video(data, declared, probe_timeout, decode_chunk_bytes)
            },
            |error| (error.classifier, error.message),
        );
        let validation = self.video_checks(&[&*record]);
        record.apply_video_validation(validation);
    }

    /// Each MP4 against its own request's stated shape and the point's stated
    /// soundtrack; an HLSE output also against the shape the server reported
    /// generating. Both streams are measured against the stated length rather
    /// than each other: the video may miss one frame and the audio one frame
    /// period, so a one-frame-short video with full-length audio is valid, and a
    /// missing or truncated stream is not.
    fn video_checks(&self, records: &[&Record]) -> Validation {
        let video = &self.point.video;
        let inputs: Vec<(&crate::record::DecodedVideo, VideoShape, bool)> = records
            .iter()
            .filter_map(|record| record.video_check_inputs())
            .collect();
        let present = !records.is_empty() && inputs.len() == records.len();
        let all = |test: &dyn Fn(&crate::record::DecodedVideo, VideoShape) -> bool| {
            present
                && inputs
                    .iter()
                    .all(|(decoded, shape, _)| test(decoded, *shape))
        };
        let mut validation = Validation::of([
            ("decoded_video", present),
            (
                "h264_video",
                all(&|decoded, _| decoded.video_codec == "h264"),
            ),
            (
                "stated_size",
                all(&|decoded, shape| {
                    (decoded.width, decoded.height) == (shape.width, shape.height)
                }),
            ),
            // The container's rate is a rational: exactly the stated one.
            (
                "stated_fps",
                all(&|decoded, shape| {
                    decoded.fps_numerator == u64::from(shape.fps) * decoded.fps_denominator
                }),
            ),
            (
                "stated_frame_count",
                all(&|decoded, shape| decoded.frame_count.abs_diff(u64::from(shape.frames)) <= 1),
            ),
            (
                "stated_aac_audio",
                all(&|decoded, _| {
                    decoded.audio_codec == "aac"
                        && Some(decoded.audio_channels) == video.audio_channels
                        && Some(decoded.audio_sample_rate) == video.audio_sample_rate
                }),
            ),
            (
                "stated_audio_duration",
                all(&|decoded, shape| {
                    (decoded.audio_duration_s() - shape.duration_s()).abs()
                        <= 1.0 / f64::from(shape.fps)
                }),
            ),
            (
                "nonzero_video_variance",
                all(&|decoded, _| {
                    decoded.video_variance.is_finite() && decoded.video_variance > 0.0
                }),
            ),
            (
                "nonzero_audio_rms",
                all(&|decoded, _| decoded.audio_rms.is_finite() && decoded.audio_rms > 0.0),
            ),
        ]);
        if video.backend == VideoBackend::Hlse {
            validation.add_check(
                "served_shape",
                present && inputs.iter().all(|(_, _, served_matches)| *served_matches),
            );
        }
        validation.add_stat("completed_videos", inputs.len());
        validation.add_stat(
            "media_bytes",
            inputs
                .iter()
                .map(|(decoded, _, _)| decoded.data.len())
                .sum::<usize>(),
        );
        validation
    }
}

/// The embedded data URL of a row's input image; `image/png` when the row
/// states no type.
fn input_image_url(example: &Example) -> Result<String> {
    let data = example
        .input_image_b64
        .as_deref()
        .filter(|data| !data.is_empty())
        .context("input image row has no base64 payload")?;
    let mime = example.input_image_mime.as_deref().unwrap_or("image/png");
    ensure!(
        mime.starts_with("image/"),
        "input image row has an invalid MIME type"
    );
    Ok(format!("data:{mime};base64,{data}"))
}

/// Whether every request's prompt and output lengths came from the server's
/// usage; an empty run fails.
fn server_usage(records: &[&Record]) -> bool {
    !records.is_empty() && records.iter().all(|record| record.has_server_usage())
}

/// Whether every completion reached its requested limit and ended for that
/// reason; a point without a limit fails, as does an empty run.
fn fixed_length(records: &[&Record]) -> bool {
    !records.is_empty() && records.iter().all(|record| record.reached_fixed_length())
}

fn mean(total: usize, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}
