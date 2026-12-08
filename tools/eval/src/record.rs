//! What one request observably did, the rows requests are built from, and the
//! validation a run's records are judged by.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// The classifier of a request a timeline load's `cancel` change disconnected:
/// the change's doing, which a point leaves out of its metrics and validation
/// and `check-change` out of its items.
pub const CANCELLED: &str = "cancelled";

/// A dataset row, with the overrides a task applies before the point's
/// settings.
///
/// `prompt_len` and `output_len` are dataset-side token counts that stand in
/// for server-reported usage when a response carries none; the text task also
/// takes `output_len` as its output limit. `num_frames` is a video row's exact
/// frame count. `input_references` lists a video row's reference media in
/// request order: each the request's `type` and, where they apply,
/// `frame_index` (`-1` is the last frame) and `start_time_seconds`, and `media`,
/// the file's path relative to the point's `video.reference_root`. `tools` are
/// the functions a chat row offers, sent as the request's `tools`. Rows of one
/// `session_id` are successive decisions: the next is sent only after the
/// preceding response. `cache_salt` is a chat row's prompt-cache salt, sent as
/// the request's `cache_salt`: requests of one salt share cached prefixes with
/// one another alone, and a server may name a tenant by it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Example {
    pub id: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Value>>,
    /// The functions a chat row offers the model (the chat API's `tools`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_len: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_len: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_image_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_image_mime: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_references: Option<Vec<Map<String, Value>>>,
    /// Always written, empty or not, as the row identity's digest covers it.
    pub metadata: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_salt: Option<String>,
}

impl Example {
    /// The row's populated fields as JSON.
    pub fn as_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// The count and digest of the selected rows: each row's populated fields in
/// row order, as canonical JSON (sorted keys, no spaces, ASCII), so the same
/// rows in the same order give the same identity across runs.
pub fn rows_identity(rows: &[Example]) -> Value {
    let values: Vec<Value> = rows.iter().map(|row| sorted(&row.as_value())).collect();
    let encoded = canonical(&Value::Array(values));
    json!({"count": rows.len(), "sha256": hex(&Sha256::digest(encoded.as_bytes()))})
}

/// A value with every object's keys in order, as canonical JSON writes them.
pub fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(entries) => {
            let ordered: BTreeMap<&String, Value> = entries
                .iter()
                .map(|(key, item)| (key, sorted(item)))
                .collect();
            Value::Object(
                ordered
                    .into_iter()
                    .map(|(key, item)| (key.clone(), item))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// JSON with no spaces and every non-ASCII character escaped, the canonical
/// form digests are taken over.
pub fn canonical(value: &Value) -> String {
    let text = serde_json::to_string(value).unwrap_or_default();
    let mut ascii = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii() {
            ascii.push(character);
        } else {
            let mut units = [0u16; 2];
            for unit in character.encode_utf16(&mut units) {
                ascii.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    ascii
}

/// Lowercase hexadecimal of bytes.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Renders a JSON value as text without adding quotes around strings.
pub(crate) fn text_of(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// A video's raster in pixels, its frame count and its frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VideoShape {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
}

impl VideoShape {
    /// The raster as the API spells it.
    pub fn size(&self) -> String {
        format!("{}x{}", self.width, self.height)
    }

    /// The duration the frames span at the frame rate.
    pub fn duration_s(&self) -> f64 {
        f64::from(self.frames) / f64::from(self.fps)
    }
}

/// A validated image: its bytes and what its content states. `mime` is the
/// detected format, and `sample_filename` the digest with the format's
/// extension.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub data: Vec<u8>,
    pub sha256: String,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub sample_filename: String,
}

impl DecodedImage {
    /// What a record keeps of the image: everything but its bytes.
    pub fn metadata(&self) -> Value {
        json!({
            "sha256": self.sha256,
            "byte_size": self.data.len(),
            "mime": self.mime,
            "width": self.width,
            "height": self.height,
            "sample_filename": self.sample_filename,
        })
    }
}

/// A validated MP4 and what its streams state. The frame rate is the video
/// stream's average rate as an exact rational, and `audio_samples` counts
/// samples per channel.
#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub data: Vec<u8>,
    pub sha256: String,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub frame_count: u64,
    pub fps_numerator: u64,
    pub fps_denominator: u64,
    pub video_codec: String,
    pub audio_codec: String,
    pub audio_channels: u32,
    pub audio_sample_rate: u32,
    pub audio_samples: u64,
    pub sample_filename: String,
    pub video_variance: f64,
    pub audio_rms: f64,
}

impl DecodedVideo {
    /// The frame rate.
    pub fn fps(&self) -> f64 {
        self.fps_numerator as f64 / self.fps_denominator as f64
    }

    /// The duration the decoded frames span.
    pub fn video_duration_s(&self) -> f64 {
        self.frame_count as f64 / self.fps()
    }

    /// The duration the decoded samples span.
    pub fn audio_duration_s(&self) -> f64 {
        self.audio_samples as f64 / f64::from(self.audio_sample_rate)
    }

    /// What a record keeps of the video: everything but its bytes.
    pub fn metadata(&self) -> Value {
        json!({
            "sha256": self.sha256,
            "byte_size": self.data.len(),
            "mime": self.mime,
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "fps_numerator": self.fps_numerator,
            "fps_denominator": self.fps_denominator,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "audio_channels": self.audio_channels,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_samples": self.audio_samples,
            "video_variance": self.video_variance,
            "audio_rms": self.audio_rms,
            "video_duration_s": self.video_duration_s(),
            "audio_duration_s": self.audio_duration_s(),
            "sample_filename": self.sample_filename,
        })
    }
}

/// Where a token count came from: the server's usage, or a fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    ServerUsage,
    RequestFallback,
    RequestedFallback,
}

/// One generated token: its id (or text, when the server named none), the
/// arrival time of the chunk that carried it, and its logprob candidates as
/// `(id, logprob)` pairs.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub id: Value,
    pub time: Option<f64>,
    pub candidates: Vec<(Value, Value)>,
}

/// Per-chunk trace data dropped once a spooled timeline record is written to
/// disk, so long runs keep memory bounded.
#[derive(Debug, Clone, Default)]
struct StreamTrace {
    chunk_times: Vec<f64>,
    tokens: Vec<Token>,
    tool_calls: Vec<Map<String, Value>>,
}

/// Image modality outputs and timings; absent for text-only and video requests.
#[derive(Debug, Clone, Default)]
struct ImageData {
    count: usize,
    latencies: Vec<f64>,
    first_latency: Option<f64>,
    first_done_time: Option<f64>,
    steps: Vec<u64>,
    decoded: Vec<DecodedImage>,
}

/// Video modality outputs, server timings, and media check results; absent for
/// text and image requests.
#[derive(Debug, Clone, Default)]
struct VideoData {
    decoded: Option<DecodedVideo>,
    body: Option<Vec<u8>>,
    mime: String,
    shape: Option<VideoShape>,
    served_shape: Option<VideoShape>,
    server_inference_s: Option<f64>,
    server_stage_s: BTreeMap<String, f64>,
    server_peak_storage_mib: Option<f64>,
    media_checks: BTreeMap<String, bool>,
    original_output: Option<Value>,
}

/// What one request observably did.
///
/// The transport creates a record per request and records its HTTP status,
/// timings, token counts, and modality payload before closing and classifying
/// it. Times are seconds on the run's monotonic clock ([`Clock`]);
/// `scheduled_time` is the arrival time the load assigned (`None` for warm-up),
/// and `start_time` is taken after any concurrency queueing, so their
/// difference is the client's dispatch wait. `latency`, `ttft` and the image
/// latencies are seconds from `start_time`, milliseconds only in
/// [`Record::to_value`].
///
/// `itl` holds the gaps between consecutive text-bearing stream events, not
/// per-token gaps (one event may carry several tokens), and leaves out a gap
/// that spans an image event; `text_times` holds every stamped text event's
/// arrival, the image-spanning ones included.
#[derive(Debug, Clone, Default)]
pub struct Record {
    request_id: String,
    task: String,
    success: bool,
    classifier: String,
    error: Option<String>,
    endpoint: String,
    /// The origin the request was routed to: replicas make this per request.
    base_url: String,
    scheduled_time: Option<f64>,
    start_time: f64,
    http_response_time: Option<f64>,
    first_text_time: Option<f64>,
    final_event_time: Option<f64>,
    latency: f64,
    ttft: f64,
    itl: Vec<f64>,
    text_times: Vec<f64>,
    token_timing_available: bool,
    prompt_len: u64,
    output_len: u64,
    requested_output_len: u64,
    prompt_len_source: Option<Source>,
    output_len_source: Option<Source>,
    cached_prompt_tokens: Option<u64>,
    generated_text: String,
    /// Per-chunk tokens, timestamps, and tool calls; dropped on [`Record::spooled`].
    stream: Option<StreamTrace>,
    /// Image outputs and timings, allocated only for requests that produce images.
    image: Option<Box<ImageData>>,
    /// Video outputs and timings, allocated only for video requests.
    video: Option<Box<VideoData>>,
    example: Option<Value>,
    status_code: Option<u16>,
    finish_reason: Option<String>,
    stop_reason: Option<String>,
}

/// The wall clock in seconds since the Unix epoch.
pub fn wall() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or_default()
}

/// The run's monotonic clock: seconds since the run's start.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    origin: Instant,
}

impl Clock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }

    /// Seconds since the clock's origin.
    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Record {
    /// Starts a request record for `example` of `task`: records its endpoint,
    /// origin, arrival, output limit, optional video shape, and start time.
    #[expect(
        clippy::too_many_arguments,
        reason = "the request's initial identity and dispatch metadata"
    )]
    pub fn start(
        example: &Example,
        task: &str,
        clock: &Clock,
        endpoint: &str,
        base_url: &str,
        scheduled_time: Option<f64>,
        prompt_len: u64,
        requested_output_len: u64,
        video_shape: Option<VideoShape>,
    ) -> Self {
        let video = video_shape.map(|shape| {
            Box::new(VideoData {
                shape: Some(shape),
                ..VideoData::default()
            })
        });
        Self {
            request_id: example.id.clone(),
            task: task.to_owned(),
            endpoint: endpoint.to_owned(),
            base_url: base_url.to_owned(),
            scheduled_time,
            start_time: clock.now(),
            prompt_len,
            requested_output_len,
            video,
            example: Some(example.as_value()),
            ..Self::default()
        }
    }

    /// The record of a request a cancel change disconnected: holds its row and
    /// submission time; what its stream had received is not kept.
    pub fn cancelled(
        example: &Example,
        task: &str,
        endpoint: &str,
        submitted: f64,
        requested_output_len: u64,
        clock: &Clock,
    ) -> Self {
        let mut record = Self {
            request_id: example.id.clone(),
            task: task.to_owned(),
            endpoint: endpoint.to_owned(),
            scheduled_time: Some(submitted),
            start_time: submitted,
            requested_output_len,
            example: Some(example.as_value()),
            ..Self::default()
        };
        record.mark_cancelled(clock);
        record
    }

    /// Records fallback token counts before reading an SSE stream.
    pub fn prepare_stream(&mut self, prompt_len: u64, output_len: u64) {
        self.prompt_len = prompt_len;
        self.output_len = output_len;
        self.token_timing_available = false;
    }

    /// Records a whole chat completion's text without per-token timestamps.
    pub fn set_completion_text(&mut self, text: String) {
        self.generated_text = text;
        self.token_timing_available = false;
    }

    /// Whether the record carries generated text or decoded images.
    pub fn has_output(&self) -> bool {
        !self.generated_text.is_empty()
            || self
                .image
                .as_ref()
                .is_some_and(|image| !image.decoded.is_empty())
    }

    /// Closes the record at `start_time + timeout` as a request deadline failure.
    pub fn mark_deadline(&mut self, timeout: Duration) {
        let deadline = self.start_time + timeout.as_secs_f64();
        self.close_at(deadline);
        self.mark_failure(
            "request_deadline",
            Some(format!(
                "logical request exceeded {}s",
                timeout.as_secs_f64()
            )),
        );
    }

    /// Records an HTTP status failure on a video request, closing if still open.
    pub fn fail_http_status(&mut self, clock: &Clock, status: u16, detail: String) {
        self.status_code = Some(status);
        if self.final_event_time.is_none() {
            self.close_now(clock);
        }
        self.mark_failure(&format!("transport_status_{status}"), Some(detail));
    }

    /// Records a downloaded video body and closes the request; returns whether
    /// the HTTP status succeeded (`< 400`).
    pub fn record_video_body(
        &mut self,
        clock: &Clock,
        status: u16,
        mime: String,
        data: Vec<u8>,
    ) -> bool {
        self.note_http(clock, status);
        self.close_now(clock);
        if status >= 400 {
            self.mark_failure(
                &format!("transport_status_{status}"),
                Some(String::from_utf8_lossy(&data).chars().take(500).collect()),
            );
            let video = self.video.get_or_insert_with(Default::default);
            video.mime = mime;
            video.body = Some(data);
            return false;
        }
        let video = self.video.get_or_insert_with(Default::default);
        video.mime = mime;
        video.body = Some(data);
        self.mark_success();
        true
    }

    /// Records the timings a video server reported that read as finite numbers.
    pub fn record_video_timings(
        &mut self,
        inference: Option<&Value>,
        stages: Option<&Value>,
        peak: Option<&Value>,
    ) {
        let video = self.video.get_or_insert_with(Default::default);
        video.server_inference_s = inference.and_then(finite_number);
        video.server_peak_storage_mib = peak.and_then(finite_number);
        let stages = match stages {
            Some(Value::String(text)) => serde_json::from_str::<Value>(text).ok(),
            Some(other) => Some(other.clone()),
            None => None,
        };
        if let Some(Value::Object(stages)) = stages {
            video.server_stage_s = stages
                .iter()
                .filter_map(|(name, seconds)| Some((name.clone(), finite_number(seconds)?)))
                .collect();
        }
    }

    /// Parses and records the video shape the server reported generating.
    pub fn record_served_shape(
        &mut self,
        size: Option<&str>,
        frames: Option<&str>,
        fps: Option<&str>,
    ) {
        self.video.get_or_insert_with(Default::default).served_shape =
            parse_served_shape(size, frames, fps);
    }

    pub fn is_success(&self) -> bool {
        self.success
    }

    pub fn is_cancelled(&self) -> bool {
        self.classifier == CANCELLED
    }

    pub fn is_video(&self) -> bool {
        self.task == "video"
    }

    pub fn has_text(&self) -> bool {
        !self.generated_text.is_empty()
    }

    pub fn image_count(&self) -> usize {
        self.image.as_ref().map_or(0, |image| image.count)
    }

    pub fn token_timing_available(&self) -> bool {
        self.token_timing_available
    }

    pub fn prompt_len(&self) -> u64 {
        self.prompt_len
    }

    pub fn output_len(&self) -> u64 {
        self.output_len
    }

    pub fn start_time(&self) -> f64 {
        self.start_time
    }

    pub fn latency(&self) -> f64 {
        self.latency
    }

    pub fn ttft(&self) -> f64 {
        self.ttft
    }

    pub fn tpot(&self) -> Option<f64> {
        (self.output_len > 1).then(|| (self.latency - self.ttft) / (self.output_len - 1) as f64)
    }

    pub fn first_image_latency(&self) -> Option<f64> {
        self.image.as_ref().and_then(|image| image.first_latency)
    }

    pub fn decoded_video_bytes(&self) -> Option<usize> {
        self.video
            .as_ref()
            .and_then(|video| video.decoded.as_ref())
            .map(|video| video.data.len())
    }

    pub fn video_body_bytes(&self) -> usize {
        self.video
            .as_ref()
            .and_then(|video| video.body.as_ref())
            .map_or(0, Vec::len)
    }

    pub fn server_inference_s(&self) -> Option<f64> {
        self.video
            .as_ref()
            .and_then(|video| video.server_inference_s)
    }

    pub fn server_peak_storage_mib(&self) -> Option<f64> {
        self.video
            .as_ref()
            .and_then(|video| video.server_peak_storage_mib)
    }

    /// The `(start_time, final_event_time)` window bounds of a closed record.
    pub fn window_bounds(&self) -> Option<(f64, f64)> {
        Some((self.start_time, self.final_event_time?))
    }

    /// Human-readable summary of a failed request for warm-up error messages.
    pub fn failure_summary(&self) -> String {
        format!(
            "First classifier: {:?}; status: {:?}; error: {:?}",
            Some(&self.classifier),
            self.status_code,
            self.error.as_ref(),
        )
    }

    /// Whether both prompt and output lengths came from server-reported usage.
    pub fn has_server_usage(&self) -> bool {
        self.output_len_source == Some(Source::ServerUsage)
            && self.prompt_len_source == Some(Source::ServerUsage)
    }

    /// Whether completion reached its requested limit and finished with `"length"`.
    pub fn reached_fixed_length(&self) -> bool {
        self.requested_output_len > 0
            && self.output_len == self.requested_output_len
            && self.finish_reason.as_deref() == Some("length")
    }

    /// Whether every decoded image matches any stated `width` and `height`.
    pub fn images_match_size(&self, width: Option<u32>, height: Option<u32>) -> bool {
        self.image.as_ref().is_none_or(|image| {
            image.decoded.iter().all(|decoded| {
                width.is_none_or(|expected| decoded.width == expected)
                    && height.is_none_or(|expected| decoded.height == expected)
            })
        })
    }

    /// Runs `inspect` on the retained video body and records the decoded video or failure.
    pub fn inspect_video_body<E>(
        &mut self,
        inspect: impl FnOnce(&[u8], &str) -> Result<DecodedVideo, E>,
        on_err: impl FnOnce(E) -> (&'static str, String),
    ) {
        if !self.success {
            return;
        }
        let result = {
            let (body, mime) = match self.video.as_deref() {
                Some(video) => (
                    video.body.as_deref().unwrap_or_default(),
                    video.mime.as_str(),
                ),
                None => (&[][..], ""),
            };
            inspect(body, mime)
        };
        match result {
            Ok(decoded) => self.video.get_or_insert_with(Default::default).decoded = Some(decoded),
            Err(error) => {
                let (classifier, message) = on_err(error);
                self.mark_failure(classifier, Some(message));
            }
        }
    }

    /// Stores video validation checks on the record and fails it if any check failed.
    pub fn apply_video_validation(&mut self, validation: Validation) {
        let checks = validation.into_checks();
        let failed: Vec<&str> = checks
            .iter()
            .filter(|(_, ok)| !**ok)
            .map(|(name, _)| name.as_str())
            .collect();
        if self.success && !failed.is_empty() {
            let detail = failed.join(", ");
            self.mark_failure("invalid_video_output", Some(detail));
        }
        self.video.get_or_insert_with(Default::default).media_checks = checks;
    }

    /// Decoded video, stated shape, and whether the server reported the stated shape.
    pub fn video_check_inputs(&self) -> Option<(&DecodedVideo, VideoShape, bool)> {
        let video = self.video.as_deref()?;
        let decoded = video.decoded.as_ref()?;
        let shape = video.shape?;
        let served_matches = video.served_shape.is_some() && video.served_shape == video.shape;
        Some((decoded, shape, served_matches))
    }

    /// The gold reference answer string stored in `example.metadata.answer`.
    pub fn reference_answer_text(&self) -> Option<&str> {
        self.example
            .as_ref()
            .and_then(|example| example.get("metadata"))
            .and_then(|metadata| metadata.get("answer"))
            .and_then(Value::as_str)
    }

    /// Invokes `f` on the record's generated text without lending the field.
    pub fn with_generated_text<T>(&self, f: impl FnOnce(&str) -> T) -> T {
        f(&self.generated_text)
    }

    pub fn extend_itl(&self, out: &mut Vec<f64>) {
        out.extend(self.itl.iter().copied());
    }

    pub fn extend_image_latencies(&self, out: &mut Vec<f64>) {
        if let Some(image) = &self.image {
            out.extend(image.latencies.iter().copied());
        }
    }

    pub fn extend_server_stages(&self, stages: &mut BTreeMap<String, Vec<f64>>) {
        if let Some(video) = &self.video {
            for (name, seconds) in &video.server_stage_s {
                stages.entry(name.clone()).or_default().push(*seconds);
            }
        }
    }

    /// Adds this record's token arrivals and active span to one-second peak buckets.
    pub fn accumulate_peak_buckets(&self, start: f64, tokens: &mut [f64], requests: &mut [u64]) {
        let buckets = tokens.len();
        for time in &self.text_times {
            let index = (time - start).trunc();
            if index >= 0.0 && (index as usize) < buckets {
                tokens[index as usize] += 1.0;
            }
        }
        let first = (self.start_time - start) as usize;
        let last = (self.start_time + self.latency - start) as usize;
        for bucket in requests
            .iter_mut()
            .take((last + 1).min(buckets))
            .skip(first)
        {
            *bucket += 1;
        }
    }

    /// Increments this record's classifier entry in `counts`.
    pub fn count_classifier(&self, counts: &mut Map<String, Value>) {
        let count = counts
            .get(&self.classifier)
            .and_then(Value::as_u64)
            .unwrap_or(0);
        counts.insert(self.classifier.clone(), (count + 1).into());
    }

    /// Persists decoded images and any retained video body, recording `original_output`.
    pub fn save_media(
        &mut self,
        mut save_image: impl FnMut(&DecodedImage) -> anyhow::Result<()>,
        save_video: impl FnOnce(&str, &[u8]) -> anyhow::Result<(PathBuf, String)>,
    ) -> anyhow::Result<()> {
        if let Some(image) = &self.image {
            for decoded in &image.decoded {
                save_image(decoded)?;
            }
        }
        if let Some(video) = self.video.as_deref_mut()
            && let Some(body) = &video.body
        {
            let (path, checksum) = save_video(&self.request_id, body)?;
            video.original_output = Some(json!({
                "path": path.display().to_string(),
                "sha256": checksum,
                "byte_size": body.len(),
                "mime": video.mime,
            }));
        }
        Ok(())
    }

    /// One row of `media_index.jsonl`.
    pub fn media_index_value(&self, run: &Path, timing: &Path) -> Value {
        let (original_output, media_checks) = match self.video.as_deref() {
            Some(video) => (video.original_output.as_ref(), Some(&video.media_checks)),
            None => (None, None),
        };
        let empty_checks: BTreeMap<String, bool> = BTreeMap::new();
        json!({
            "request_id": self.request_id,
            "success": self.success,
            "classifier": self.classifier,
            "original_output": original_output,
            "media_checks": media_checks.unwrap_or(&empty_checks),
            "example": self.example,
            "run": run.display().to_string(),
            "timing_records": timing.display().to_string(),
        })
    }

    /// One row of `media_validity.jsonl`, for video requests.
    pub fn media_validity_value(&self) -> Option<Value> {
        self.is_video().then(|| {
            let empty_checks: BTreeMap<String, bool> = BTreeMap::new();
            let (checks, decoded) = match self.video.as_deref() {
                Some(video) => (&video.media_checks, video.decoded.as_ref()),
                None => (&empty_checks, None),
            };
            json!({
                "request_id": self.request_id,
                "valid": self.success,
                "classifier": self.classifier,
                "checks": checks,
                "video": decoded.map(DecodedVideo::metadata),
            })
        })
    }

    /// The response's headers arrived with `status`.
    pub fn note_http(&mut self, clock: &Clock, status: u16) {
        self.http_response_time = Some(clock.now());
        self.status_code = Some(status);
    }

    /// Closes the request now.
    pub fn close_now(&mut self, clock: &Clock) {
        self.close_at(clock.now());
    }

    /// Closes the request at an event's time.
    pub fn close_at(&mut self, time: f64) {
        self.final_event_time = Some(time);
        self.latency = time - self.start_time;
    }

    /// Marks the request unsuccessful; an `error` of `None` keeps the detail
    /// recorded before.
    pub fn mark_failure(&mut self, classifier: &str, error: Option<String>) {
        self.success = false;
        self.classifier = classifier.to_owned();
        if let Some(error) = error {
            self.error = Some(error);
        }
    }

    pub fn mark_success(&mut self) {
        self.success = true;
        self.classifier = "ok".to_owned();
    }

    /// Closes the request now as one its client disconnected on purpose.
    pub fn mark_cancelled(&mut self, clock: &Clock) {
        self.close_now(clock);
        self.mark_failure(CANCELLED, Some("the client disconnected the stream".into()));
    }

    /// Closes and classifies a request whose transport failed.
    pub fn mark_transport_failure(&mut self, clock: &Clock, error: &anyhow::Error) {
        self.close_now(clock);
        self.mark_failure("transport_failure", Some(format!("{error:#}")));
    }

    /// The finish and stop reasons of a completion choice.
    pub fn apply_choice(&mut self, choice: &Map<String, Value>) {
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_owned());
        }
        if let Some(reason) = choice.get("stop_reason").and_then(Value::as_str) {
            self.stop_reason = Some(reason.to_owned());
        }
    }

    /// Folds one choice's `delta.tool_calls` into the calls by their index: the
    /// first delta of an index names the call's `id` and function `name`, and
    /// every delta appends to its `arguments`. Returns whether any tool call
    /// delta was present.
    pub fn add_tool_calls(&mut self, choice: &Map<String, Value>) -> bool {
        let deltas = choice
            .get("delta")
            .and_then(|delta| delta.get("tool_calls"))
            .and_then(Value::as_array);
        let Some(deltas) = deltas.filter(|deltas| !deltas.is_empty()) else {
            return false;
        };
        let tool_calls = &mut self.stream.get_or_insert_with(Default::default).tool_calls;
        for delta in deltas.iter().filter_map(Value::as_object) {
            let index = delta.get("index").and_then(Value::as_u64).unwrap_or(0);
            let position = match tool_calls
                .iter()
                .position(|call| call.get("index").and_then(Value::as_u64) == Some(index))
            {
                Some(position) => position,
                None => {
                    let mut call = Map::new();
                    call.insert("index".into(), index.into());
                    call.insert("arguments".into(), String::new().into());
                    tool_calls.push(call);
                    tool_calls.len() - 1
                }
            };
            let call = &mut tool_calls[position];
            if let Some(id) = delta.get("id").and_then(Value::as_str) {
                call.insert("id".into(), id.into());
            }
            let function = delta.get("function").and_then(Value::as_object);
            if let Some(name) = function
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
            {
                call.insert("name".into(), name.into());
            }
            if let Some(arguments) = function
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
            {
                let mut text = call["arguments"].as_str().unwrap_or_default().to_owned();
                text.push_str(arguments);
                call.insert("arguments".into(), text.into());
            }
        }
        true
    }

    /// The server's token and image-step usage, which replaces any count
    /// before it and no fallback overwrites.
    pub fn apply_usage(&mut self, usage: &Map<String, Value>) {
        if let Some(tokens) = count(usage.get("completion_tokens")) {
            self.output_len = tokens;
            self.output_len_source = Some(Source::ServerUsage);
        }
        if let Some(tokens) = count(usage.get("prompt_tokens")) {
            self.prompt_len = tokens;
            self.prompt_len_source = Some(Source::ServerUsage);
        }
        if let Some(Value::Array(steps)) = usage.get("image_steps_per_image") {
            let parsed: Option<Vec<u64>> = steps.iter().map(|step| count(Some(step))).collect();
            if let Some(parsed) = parsed {
                self.image.get_or_insert_with(Default::default).steps = parsed;
            }
        }
        if let Some(cached) = usage
            .get("prompt_tokens_details")
            .and_then(Value::as_object)
            .and_then(|details| count(details.get("cached_tokens")))
        {
            self.cached_prompt_tokens = Some(cached);
        }
    }

    /// The token counts the server did not report.
    pub fn apply_token_fallbacks(&mut self, prompt_len: u64, output_len: u64) {
        if self.output_len_source != Some(Source::ServerUsage) {
            self.output_len = output_len;
            self.output_len_source = Some(Source::RequestedFallback);
        }
        if self.prompt_len_source != Some(Source::ServerUsage) {
            self.prompt_len = prompt_len;
            self.prompt_len_source = Some(Source::RequestFallback);
        }
    }

    /// Appends one stream event's text. An unstamped event (`time` `None`)
    /// updates no timing; `last_text_time` `None` makes this event the first
    /// token; `count_itl` false leaves the gap since the last text out of
    /// `itl`, as after an image event.
    pub fn add_text(
        &mut self,
        content: &str,
        time: Option<f64>,
        last_text_time: Option<f64>,
        count_itl: bool,
    ) {
        self.token_timing_available = true;
        self.generated_text.push_str(content);
        let Some(time) = time else { return };
        self.text_times.push(time);
        match last_text_time {
            None => {
                self.ttft = time - self.start_time;
                self.first_text_time = Some(time);
            }
            Some(last) if count_itl => self.itl.push(time - last),
            Some(_) => {}
        }
    }

    /// The record as a timeline load keeps it once its durable form is on disk
    /// (`requests.jsonl`, written as the request ended): drops its stream trace
    /// (tokens, chunk arrivals, tool calls), which summary metrics do not read,
    /// keeping memory bounded over long runs.
    pub fn spooled(mut self) -> Self {
        self.stream = None;
        self
    }

    /// The arrival of one stream chunk.
    pub fn add_chunk(&mut self, time: f64) {
        self.stream
            .get_or_insert_with(Default::default)
            .chunk_times
            .push(time);
    }

    /// The tokens one streamed choice carries. A server names generated ids in
    /// the choice's `token_ids` and its logprob entries' tokens as
    /// `token_id:<id>`; the ids come from `token_ids`, else from the logprob
    /// entries, and a token's candidates are its entry's `top_logprobs`.
    pub fn add_tokens(&mut self, choice: &Map<String, Value>, time: Option<f64>) {
        let entries: Vec<&Map<String, Value>> = choice
            .get("logprobs")
            .and_then(Value::as_object)
            .and_then(|logprobs| logprobs.get("content"))
            .and_then(Value::as_array)
            .map(|content| content.iter().filter_map(Value::as_object).collect())
            .unwrap_or_default();
        let ids: Vec<Value> = match choice.get("token_ids") {
            Some(Value::Array(ids)) => ids.clone(),
            _ => entries
                .iter()
                .map(|entry| token_identity(entry.get("token")))
                .collect(),
        };
        if ids.is_empty() {
            return;
        }
        let tokens = &mut self.stream.get_or_insert_with(Default::default).tokens;
        for (index, id) in ids.into_iter().enumerate() {
            let candidates = entries
                .get(index)
                .and_then(|entry| entry.get("top_logprobs"))
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_object)
                        .map(|item| {
                            (
                                token_identity(item.get("token")),
                                item.get("logprob").cloned().unwrap_or(Value::Null),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            tokens.push(Token {
                id,
                time,
                candidates,
            });
        }
    }

    /// `count` image parts arrived at `time`: each takes that latency.
    pub fn add_image_arrival(&mut self, count: usize, time: Option<f64>) {
        let Some(time) = time else { return };
        let latency = time - self.start_time;
        let image = self.image.get_or_insert_with(Default::default);
        if image.first_latency.is_none() {
            image.first_latency = Some(latency);
            image.first_done_time = Some(time);
        }
        image.latencies.extend(std::iter::repeat_n(latency, count));
    }

    /// Attaches the validated images; with `json_latency`, each takes the whole
    /// request's latency, so the record must already be closed.
    pub fn attach_images(&mut self, decoded: Vec<DecodedImage>, json_latency: bool) {
        if decoded.is_empty() && self.image.is_none() {
            return;
        }
        let image = self.image.get_or_insert_with(Default::default);
        image.count = decoded.len();
        if json_latency && !decoded.is_empty() {
            image.latencies = vec![self.latency; decoded.len()];
        }
        image.decoded = decoded;
    }

    /// The durable record: identity and classification, the raw times, the
    /// derived durations in milliseconds, the tokens, the text with its size and
    /// digest, and the media's metadata (their bytes are artifacts of their own).
    pub fn to_value(&self) -> Value {
        let text = self.generated_text.as_bytes();
        let http_response = self
            .http_response_time
            .map(|time| (time - self.start_time) * 1000.0);
        let dispatch_wait = self
            .scheduled_time
            .map(|time| (self.start_time - time) * 1000.0);
        let ttft = (self.token_timing_available && self.ttft != 0.0).then_some(self.ttft * 1000.0);
        let tpot = (self.token_timing_available && self.output_len > 1)
            .then(|| (self.latency - self.ttft) / (self.output_len - 1) as f64 * 1000.0);
        let empty_stream = StreamTrace::default();
        let stream = self.stream.as_ref().unwrap_or(&empty_stream);
        let empty_image = ImageData::default();
        let image = self.image.as_deref().unwrap_or(&empty_image);
        let empty_video = VideoData::default();
        let video = self.video.as_deref().unwrap_or(&empty_video);
        json!({
            "request_id": self.request_id,
            "task": self.task,
            "success": self.success,
            "classifier": self.classifier,
            "error": self.error,
            "endpoint": self.endpoint,
            "base_url": self.base_url,
            "scheduled_time": self.scheduled_time,
            "client_send_time": self.start_time,
            "http_response_time": self.http_response_time,
            "first_text_time": self.first_text_time,
            "first_image_done_time": image.first_done_time,
            "final_event_time": self.final_event_time,
            "client_dispatch_wait_ms": dispatch_wait,
            "http_response_ms": http_response,
            "e2e_ms": self.latency * 1000.0,
            "token_timing_available": self.token_timing_available,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "itl_count": self.itl.len(),
            "text_times": self.text_times,
            "chunk_times": stream.chunk_times,
            "token_ids": stream.tokens.iter().map(|token| token.id.clone()).collect::<Vec<_>>(),
            "token_times": stream.tokens.iter().map(|token| token.time).collect::<Vec<_>>(),
            "top_logprobs": stream.tokens.iter().map(|token| {
                token.candidates.iter().map(|(id, logprob)| json!([id, logprob])).collect::<Vec<_>>()
            }).collect::<Vec<_>>(),
            "tool_calls": stream.tool_calls,
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "requested_output_len": self.requested_output_len,
            "prompt_len_source": self.prompt_len_source.unwrap_or(Source::RequestFallback),
            "output_len_source": self.output_len_source.unwrap_or(Source::RequestedFallback),
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "cached_prompt_tokens_source": if self.cached_prompt_tokens.is_some() {
                "openai_usage_prompt_tokens_details"
            } else {
                "unavailable"
            },
            "generated_text": self.generated_text,
            "generated_text_bytes": text.len(),
            "generated_text_sha256": (!text.is_empty()).then(|| hex(&Sha256::digest(text))),
            "images": image.count,
            "image_outputs": image.decoded.iter().map(DecodedImage::metadata).collect::<Vec<_>>(),
            "first_image_latency_ms": image.first_latency.map(|latency| latency * 1000.0),
            "image_latencies_ms": image.latencies.iter().map(|latency| latency * 1000.0).collect::<Vec<_>>(),
            "image_steps": image.steps,
            "video_output": video.decoded.as_ref().map(DecodedVideo::metadata),
            "video_shape": video.shape,
            "served_shape": video.served_shape,
            "server_inference_s": video.server_inference_s,
            "server_stage_s": video.server_stage_s,
            "server_peak_storage_mib": video.server_peak_storage_mib,
            "media_checks": video.media_checks,
            "original_output": video.original_output,
            "example": self.example,
            "real_time_factor": video.decoded.as_ref().map(|decoded| self.latency / decoded.video_duration_s()),
            "status_code": self.status_code,
            "finish_reason": self.finish_reason,
            "stop_reason": self.stop_reason,
        })
    }
}

/// A logprob entry's token as its id when it names one: `token_id:<id>` is the
/// placeholder vLLM and HLSE render for `return_tokens_as_token_ids`; any
/// other token keeps its text.
fn token_identity(token: Option<&Value>) -> Value {
    let text = match token {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => "None".to_owned(),
    };
    match text.strip_prefix("token_id:") {
        Some(digits) if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) => {
            digits
                .parse::<u64>()
                .map(Value::from)
                .unwrap_or(Value::String(text.clone()))
        }
        _ => Value::String(text),
    }
}

/// A non-negative integer token count (never a boolean).
fn count(value: Option<&Value>) -> Option<u64> {
    value.and_then(Value::as_u64)
}

/// A finite floating-point value parsed from a JSON number or decimal string.
fn finite_number(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse().ok()?,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

/// The video shape a server reported as `"WxH"`, frame count, and frame rate.
fn parse_served_shape(
    size: Option<&str>,
    frames: Option<&str>,
    fps: Option<&str>,
) -> Option<VideoShape> {
    let (width, height) = size?.split_once('x')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(width) || !digits(height) {
        return None;
    }
    let width: u32 = width.parse().ok()?;
    let height: u32 = height.parse().ok()?;
    let frames: u32 = frames?.trim().parse().ok()?;
    let fps: u32 = fps?.trim().parse().ok()?;
    (width > 0 && height > 0 && frames >= 1 && fps >= 1).then_some(VideoShape {
        width,
        height,
        frames,
        fps,
    })
}

/// Named observable checks and statistics.
#[derive(Debug, Clone, Default)]
pub struct Validation {
    checks: BTreeMap<String, bool>,
    statistics: Map<String, Value>,
}

impl Validation {
    /// A validation of `checks` alone.
    pub fn of(checks: impl IntoIterator<Item = (&'static str, bool)>) -> Self {
        Self {
            checks: checks
                .into_iter()
                .map(|(name, ok)| (name.to_owned(), ok))
                .collect(),
            ..Self::default()
        }
    }

    pub fn add_check(&mut self, name: impl Into<String>, ok: bool) {
        self.checks.insert(name.into(), ok);
    }

    pub fn add_stat(&mut self, name: impl Into<String>, value: impl Into<Value>) {
        self.statistics.insert(name.into(), value.into());
    }

    pub fn into_checks(self) -> BTreeMap<String, bool> {
        self.checks
    }

    /// Whether at least one check exists and every check passes.
    pub fn valid(&self) -> bool {
        !self.checks.is_empty() && self.checks.values().all(|ok| *ok)
    }

    /// Combines two validations whose check names do not overlap; `other`'s
    /// statistics win on a repeated key.
    ///
    /// # Errors
    ///
    /// When the two share a check name.
    pub fn merged(mut self, other: Self) -> anyhow::Result<Self> {
        let overlap: Vec<&String> = other
            .checks
            .keys()
            .filter(|name| self.checks.contains_key(*name))
            .collect();
        anyhow::ensure!(
            overlap.is_empty(),
            "duplicate validation checks: {}",
            overlap
                .iter()
                .map(|name| name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        self.checks.extend(other.checks);
        self.statistics.extend(other.statistics);
        Ok(self)
    }

    pub fn to_value(&self) -> Value {
        json!({
            "valid": self.valid(),
            "checks": self.checks,
            "statistics": self.statistics,
        })
    }
}
