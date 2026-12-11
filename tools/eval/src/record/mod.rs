//! What one request observably did, the rows requests are built from, and the
//! validation a run's records are judged by.

mod example;
mod media;
mod validation;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

pub(crate) use example::text_of;
pub use example::{Example, canonical, hex, rows_identity, sorted};
pub use media::{DecodedImage, DecodedVideo, VideoShape};
use media::{ImageData, VideoData, finite_number, parse_served_shape};
pub use validation::Validation;

/// The classifier of a request a timeline load's `cancel` change disconnected:
/// the change's doing, which a point leaves out of its metrics and validation
/// and `check-change` out of its items.
pub const CANCELLED: &str = "cancelled";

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

/// Initial identity and dispatch parameters for starting a [`Record`].
pub struct Start<'a> {
    pub example: &'a Example,
    pub task: &'a str,
    pub endpoint: &'a str,
    pub base_url: &'a str,
    pub scheduled_time: Option<f64>,
    pub prompt_len: u64,
    pub requested_output_len: u64,
    pub video_shape: Option<VideoShape>,
}

/// Immutable request identity and routing metadata fixed at dispatch.
#[derive(Debug, Clone, Default)]
struct RequestIdentity {
    request_id: String,
    task: String,
    endpoint: String,
    /// The origin the request was routed to: replicas make this per request.
    base_url: String,
    example: Option<Value>,
}

/// Terminal classification state of a request.
#[derive(Debug, Clone, Default)]
enum Status {
    /// Request has started and has not yet been classified.
    #[default]
    Pending,
    /// Request completed successfully (`classifier == "ok"`).
    Ok,
    /// Request failed under `classifier` with optional diagnostic detail.
    Failed {
        classifier: String,
        error: Option<String>,
    },
}

/// Completion outcome, HTTP status, and stop/finish reasons of one request.
#[derive(Debug, Clone, Default)]
struct Outcome {
    status: Status,
    status_code: Option<u16>,
    finish_reason: Option<String>,
    stop_reason: Option<String>,
}

impl Outcome {
    fn is_success(&self) -> bool {
        matches!(self.status, Status::Ok)
    }

    fn classifier(&self) -> &str {
        match &self.status {
            Status::Pending => "",
            Status::Ok => "ok",
            Status::Failed { classifier, .. } => classifier.as_str(),
        }
    }

    fn error(&self) -> Option<&String> {
        match &self.status {
            Status::Failed { error, .. } => error.as_ref(),
            Status::Pending | Status::Ok => None,
        }
    }

    fn mark_success(&mut self) {
        self.status = Status::Ok;
    }

    /// Marks the request unsuccessful; an `error` of `None` preserves any detail
    /// already recorded by an earlier failure classification.
    fn mark_failure(&mut self, classifier: &str, error: Option<String>) {
        let previous_error = match &mut self.status {
            Status::Failed { error: prior, .. } => prior.take(),
            Status::Pending | Status::Ok => None,
        };
        self.status = Status::Failed {
            classifier: classifier.to_owned(),
            error: error.or(previous_error),
        };
    }

    fn apply_choice(&mut self, choice: &Map<String, Value>) {
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_owned());
        }
        if let Some(reason) = choice.get("stop_reason").and_then(Value::as_str) {
            self.stop_reason = Some(reason.to_owned());
        }
    }
}

/// Monotonic timestamps and derived streaming latencies for one request.
///
/// Times are seconds on the run's monotonic clock ([`Clock`]); `scheduled_time`
/// is the arrival time the load assigned (`None` for warm-up), and `start_time`
/// is taken after concurrency queueing. `itl` holds gaps between consecutive
/// text-bearing stream events excluding image-spanning gaps; `text_times` holds
/// every stamped text event arrival.
#[derive(Debug, Clone, Default)]
struct Timing {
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
}

impl Timing {
    fn close_at(&mut self, time: f64) {
        self.final_event_time = Some(time);
        self.latency = time - self.start_time;
    }

    fn record_text_time(
        &mut self,
        time: Option<f64>,
        last_text_time: Option<f64>,
        count_itl: bool,
    ) {
        self.token_timing_available = true;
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

    fn tpot(&self, output_len: u64) -> Option<f64> {
        (output_len > 1).then(|| (self.latency - self.ttft) / (output_len - 1) as f64)
    }

    fn window_bounds(&self) -> Option<(f64, f64)> {
        Some((self.start_time, self.final_event_time?))
    }

    fn accumulate_peak_buckets(&self, start: f64, tokens: &mut [f64], requests: &mut [u64]) {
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
}

/// Token counts, their provenance sources, and accumulated generated text.
#[derive(Debug, Clone, Default)]
struct TextOutput {
    prompt_len: u64,
    output_len: u64,
    requested_output_len: u64,
    prompt_len_source: Option<Source>,
    output_len_source: Option<Source>,
    cached_prompt_tokens: Option<u64>,
    generated_text: String,
}

impl TextOutput {
    fn has_server_usage(&self) -> bool {
        self.output_len_source == Some(Source::ServerUsage)
            && self.prompt_len_source == Some(Source::ServerUsage)
    }

    fn apply_usage(&mut self, usage: &Map<String, Value>) {
        if let Some(tokens) = count(usage.get("completion_tokens")) {
            self.output_len = tokens;
            self.output_len_source = Some(Source::ServerUsage);
        }
        if let Some(tokens) = count(usage.get("prompt_tokens")) {
            self.prompt_len = tokens;
            self.prompt_len_source = Some(Source::ServerUsage);
        }
        if let Some(cached) = usage
            .get("prompt_tokens_details")
            .and_then(Value::as_object)
            .and_then(|details| count(details.get("cached_tokens")))
        {
            self.cached_prompt_tokens = Some(cached);
        }
    }

    fn apply_fallbacks(&mut self, prompt_len: u64, output_len: u64) {
        if self.output_len_source != Some(Source::ServerUsage) {
            self.output_len = output_len;
            self.output_len_source = Some(Source::RequestedFallback);
        }
        if self.prompt_len_source != Some(Source::ServerUsage) {
            self.prompt_len = prompt_len;
            self.prompt_len_source = Some(Source::RequestFallback);
        }
    }
}

/// Per-chunk trace data dropped once a spooled timeline record is written to
/// disk, so long runs keep memory bounded.
#[derive(Debug, Clone, Default)]
struct StreamTrace {
    chunk_times: Vec<f64>,
    tokens: Vec<Token>,
    tool_calls: Vec<Map<String, Value>>,
}

/// What one request observably did.
///
/// The transport creates a record per request and records its HTTP status,
/// timings, token counts, and modality payload before closing and classifying
/// it. `latency`, `ttft` and the image latencies are seconds from `start_time`,
/// milliseconds only in [`Record::to_value`].
#[derive(Debug, Clone, Default)]
pub struct Record {
    /// Immutable identity and dispatch origin fixed when the request starts.
    identity: RequestIdentity,
    /// Classification state, HTTP status, and finish/stop reasons.
    outcome: Outcome,
    /// Monotonic timestamps and streaming latency series.
    timing: Timing,
    /// Prompt/output token counts, usage provenance, and generated text.
    text: TextOutput,
    /// Per-chunk tokens, timestamps, and tool calls; dropped on [`Record::spooled`].
    stream: Option<StreamTrace>,
    /// Image outputs and timings, allocated only for requests that produce images.
    image: Option<Box<ImageData>>,
    /// Video outputs and timings, allocated only for video requests.
    video: Option<Box<VideoData>>,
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
    /// Starts a request record from its initial dispatch parameters and clock.
    pub fn start(start: Start<'_>, clock: &Clock) -> Self {
        let video = start.video_shape.map(|shape| {
            Box::new(VideoData {
                shape: Some(shape),
                ..VideoData::default()
            })
        });
        Self {
            identity: RequestIdentity {
                request_id: start.example.id.clone(),
                task: start.task.to_owned(),
                endpoint: start.endpoint.to_owned(),
                base_url: start.base_url.to_owned(),
                example: Some(start.example.as_value()),
            },
            timing: Timing {
                scheduled_time: start.scheduled_time,
                start_time: clock.now(),
                ..Timing::default()
            },
            text: TextOutput {
                prompt_len: start.prompt_len,
                requested_output_len: start.requested_output_len,
                ..TextOutput::default()
            },
            video,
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
            identity: RequestIdentity {
                request_id: example.id.clone(),
                task: task.to_owned(),
                endpoint: endpoint.to_owned(),
                base_url: String::new(),
                example: Some(example.as_value()),
            },
            timing: Timing {
                scheduled_time: Some(submitted),
                start_time: submitted,
                ..Timing::default()
            },
            text: TextOutput {
                requested_output_len,
                ..TextOutput::default()
            },
            ..Self::default()
        };
        record.mark_cancelled(clock);
        record
    }

    /// Records fallback token counts before reading an SSE stream.
    pub fn prepare_stream(&mut self, prompt_len: u64, output_len: u64) {
        self.text.prompt_len = prompt_len;
        self.text.output_len = output_len;
        self.timing.token_timing_available = false;
    }

    /// Records a whole chat completion's text without per-token timestamps.
    pub fn set_completion_text(&mut self, text: String) {
        self.text.generated_text = text;
        self.timing.token_timing_available = false;
    }

    /// Whether the record carries generated text or decoded images.
    pub fn has_output(&self) -> bool {
        !self.text.generated_text.is_empty()
            || self
                .image
                .as_ref()
                .is_some_and(|image| !image.decoded.is_empty())
    }

    /// Closes the record at `start_time + timeout` as a request deadline failure.
    pub fn mark_deadline(&mut self, timeout: Duration) {
        let deadline = self.timing.start_time + timeout.as_secs_f64();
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
        self.outcome.status_code = Some(status);
        if self.timing.final_event_time.is_none() {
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
        self.outcome.is_success()
    }

    pub fn is_cancelled(&self) -> bool {
        self.outcome.classifier() == CANCELLED
    }

    pub fn is_video(&self) -> bool {
        self.identity.task == "video"
    }

    pub fn has_text(&self) -> bool {
        !self.text.generated_text.is_empty()
    }

    pub fn image_count(&self) -> usize {
        self.image.as_ref().map_or(0, |image| image.count)
    }

    pub fn token_timing_available(&self) -> bool {
        self.timing.token_timing_available
    }

    pub fn prompt_len(&self) -> u64 {
        self.text.prompt_len
    }

    pub fn output_len(&self) -> u64 {
        self.text.output_len
    }

    pub fn start_time(&self) -> f64 {
        self.timing.start_time
    }

    pub fn latency(&self) -> f64 {
        self.timing.latency
    }

    pub fn ttft(&self) -> f64 {
        self.timing.ttft
    }

    pub fn tpot(&self) -> Option<f64> {
        self.timing.tpot(self.text.output_len)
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
        self.timing.window_bounds()
    }

    /// Human-readable summary of a failed request for warm-up error messages.
    pub fn failure_summary(&self) -> String {
        format!(
            "First classifier: {:?}; status: {:?}; error: {:?}",
            Some(self.outcome.classifier()),
            self.outcome.status_code,
            self.outcome.error(),
        )
    }

    /// Whether both prompt and output lengths came from server-reported usage.
    pub fn has_server_usage(&self) -> bool {
        self.text.has_server_usage()
    }

    /// Whether completion reached its requested limit and finished with `"length"`.
    pub fn reached_fixed_length(&self) -> bool {
        self.text.requested_output_len > 0
            && self.text.output_len == self.text.requested_output_len
            && self.outcome.finish_reason.as_deref() == Some("length")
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
        if !self.is_success() {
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
        if self.is_success() && !failed.is_empty() {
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
        self.identity
            .example
            .as_ref()
            .and_then(|example| example.get("metadata"))
            .and_then(|metadata| metadata.get("answer"))
            .and_then(Value::as_str)
    }

    /// Invokes `f` on the record's generated text without lending the field.
    pub fn with_generated_text<T>(&self, f: impl FnOnce(&str) -> T) -> T {
        f(&self.text.generated_text)
    }

    pub fn extend_itl(&self, out: &mut Vec<f64>) {
        out.extend(self.timing.itl.iter().copied());
    }

    /// Elapsed seconds between the first and second timed text tokens (`itl[0]`), isolating
    /// prefill-to-decode handoff latency from steady-state decode ITL.
    pub fn second_token_latency(&self) -> Option<f64> {
        self.timing.itl.first().copied()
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
        self.timing.accumulate_peak_buckets(start, tokens, requests);
    }

    /// Increments this record's classifier entry in `counts`.
    pub fn count_classifier(&self, counts: &mut Map<String, Value>) {
        let classifier = self.outcome.classifier();
        let count = counts.get(classifier).and_then(Value::as_u64).unwrap_or(0);
        counts.insert(classifier.to_owned(), (count + 1).into());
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
            let (path, checksum) = save_video(&self.identity.request_id, body)?;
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
            "request_id": self.identity.request_id,
            "success": self.outcome.is_success(),
            "classifier": self.outcome.classifier(),
            "original_output": original_output,
            "media_checks": media_checks.unwrap_or(&empty_checks),
            "example": self.identity.example,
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
                "request_id": self.identity.request_id,
                "valid": self.outcome.is_success(),
                "classifier": self.outcome.classifier(),
                "checks": checks,
                "video": decoded.map(DecodedVideo::metadata),
            })
        })
    }

    /// The response's headers arrived with `status`.
    pub fn note_http(&mut self, clock: &Clock, status: u16) {
        self.timing.http_response_time = Some(clock.now());
        self.outcome.status_code = Some(status);
    }

    /// Closes the request now.
    pub fn close_now(&mut self, clock: &Clock) {
        self.close_at(clock.now());
    }

    /// Closes the request at an event's time.
    pub fn close_at(&mut self, time: f64) {
        self.timing.close_at(time);
    }

    /// Marks the request unsuccessful; an `error` of `None` keeps the detail
    /// recorded before.
    pub fn mark_failure(&mut self, classifier: &str, error: Option<String>) {
        self.outcome.mark_failure(classifier, error);
    }

    pub fn mark_success(&mut self) {
        self.outcome.mark_success();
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
        self.outcome.apply_choice(choice);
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
        self.text.apply_usage(usage);
        if let Some(Value::Array(steps)) = usage.get("image_steps_per_image") {
            let parsed: Option<Vec<u64>> = steps.iter().map(|step| count(Some(step))).collect();
            if let Some(parsed) = parsed {
                self.image.get_or_insert_with(Default::default).steps = parsed;
            }
        }
    }

    /// The token counts the server did not report.
    pub fn apply_token_fallbacks(&mut self, prompt_len: u64, output_len: u64) {
        self.text.apply_fallbacks(prompt_len, output_len);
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
        self.text.generated_text.push_str(content);
        self.timing
            .record_text_time(time, last_text_time, count_itl);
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
        let latency = time - self.timing.start_time;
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
            image.latencies = vec![self.timing.latency; decoded.len()];
        }
        image.decoded = decoded;
    }

    /// The durable record: identity and classification, the raw times, the
    /// derived durations in milliseconds, the tokens, the text with its size and
    /// digest, and the media's metadata (their bytes are artifacts of their own).
    pub fn to_value(&self) -> Value {
        let text = self.text.generated_text.as_bytes();
        let http_response = self
            .timing
            .http_response_time
            .map(|time| (time - self.timing.start_time) * 1000.0);
        let dispatch_wait = self
            .timing
            .scheduled_time
            .map(|time| (self.timing.start_time - time) * 1000.0);
        let ttft = (self.timing.token_timing_available && self.timing.ttft != 0.0)
            .then_some(self.timing.ttft * 1000.0);
        let tpot = self
            .timing
            .token_timing_available
            .then(|| self.timing.tpot(self.text.output_len))
            .flatten()
            .map(|seconds| seconds * 1000.0);
        let second_token = self
            .timing
            .token_timing_available
            .then(|| self.second_token_latency())
            .flatten()
            .map(|seconds| seconds * 1000.0);
        let empty_stream = StreamTrace::default();
        let stream = self.stream.as_ref().unwrap_or(&empty_stream);
        let empty_image = ImageData::default();
        let image = self.image.as_deref().unwrap_or(&empty_image);
        let empty_video = VideoData::default();
        let video = self.video.as_deref().unwrap_or(&empty_video);
        json!({
            "request_id": self.identity.request_id,
            "task": self.identity.task,
            "success": self.outcome.is_success(),
            "classifier": self.outcome.classifier(),
            "error": self.outcome.error(),
            "endpoint": self.identity.endpoint,
            "base_url": self.identity.base_url,
            "scheduled_time": self.timing.scheduled_time,
            "client_send_time": self.timing.start_time,
            "http_response_time": self.timing.http_response_time,
            "first_text_time": self.timing.first_text_time,
            "first_image_done_time": image.first_done_time,
            "final_event_time": self.timing.final_event_time,
            "client_dispatch_wait_ms": dispatch_wait,
            "http_response_ms": http_response,
            "e2e_ms": self.timing.latency * 1000.0,
            "token_timing_available": self.timing.token_timing_available,
            "ttft_ms": ttft,
            "second_token_latency_ms": second_token,
            "tpot_ms": tpot,
            "itl_count": self.timing.itl.len(),
            "text_times": self.timing.text_times,
            "chunk_times": stream.chunk_times,
            "token_ids": stream.tokens.iter().map(|token| token.id.clone()).collect::<Vec<_>>(),
            "token_times": stream.tokens.iter().map(|token| token.time).collect::<Vec<_>>(),
            "top_logprobs": stream.tokens.iter().map(|token| {
                token.candidates.iter().map(|(id, logprob)| json!([id, logprob])).collect::<Vec<_>>()
            }).collect::<Vec<_>>(),
            "tool_calls": stream.tool_calls,
            "prompt_len": self.text.prompt_len,
            "output_len": self.text.output_len,
            "requested_output_len": self.text.requested_output_len,
            "prompt_len_source": self.text.prompt_len_source.unwrap_or(Source::RequestFallback),
            "output_len_source": self.text.output_len_source.unwrap_or(Source::RequestedFallback),
            "cached_prompt_tokens": self.text.cached_prompt_tokens,
            "cached_prompt_tokens_source": if self.text.cached_prompt_tokens.is_some() {
                "openai_usage_prompt_tokens_details"
            } else {
                "unavailable"
            },
            "generated_text": self.text.generated_text,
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
            "example": self.identity.example,
            "real_time_factor": video.decoded.as_ref().map(|decoded| self.timing.latency / decoded.video_duration_s()),
            "status_code": self.outcome.status_code,
            "finish_reason": self.outcome.finish_reason,
            "stop_reason": self.outcome.stop_reason,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_example() -> Example {
        Example {
            id: "row-1".to_owned(),
            prompt: "hello".to_owned(),
            ..Example::default()
        }
    }

    #[test]
    fn outcome_transitions_and_failure_detail_preservation() {
        let clock = Clock::new();
        let example = sample_example();
        let mut record = Record::start(
            Start {
                example: &example,
                task: "text",
                endpoint: "/v1/chat/completions",
                base_url: "http://127.0.0.1:8000",
                scheduled_time: Some(0.0),
                prompt_len: 10,
                requested_output_len: 16,
                video_shape: None,
            },
            &clock,
        );
        assert!(!record.is_success());
        assert_eq!(record.to_value()["classifier"], "");
        assert!(record.to_value()["error"].is_null());

        record.mark_failure("initial_failure", Some("first detail".to_owned()));
        record.mark_failure("reclassified", None);
        let value = record.to_value();
        assert_eq!(value["success"], false);
        assert_eq!(value["classifier"], "reclassified");
        assert_eq!(value["error"], "first detail");

        record.mark_success();
        let value = record.to_value();
        assert_eq!(value["success"], true);
        assert_eq!(value["classifier"], "ok");
        assert!(value["error"].is_null());
    }

    #[test]
    fn spooled_record_drops_stream_trace_but_preserves_usage_and_text() {
        let clock = Clock::new();
        let example = sample_example();
        let mut record = Record::start(
            Start {
                example: &example,
                task: "text",
                endpoint: "/v1/chat/completions",
                base_url: "http://127.0.0.1:8000",
                scheduled_time: None,
                prompt_len: 0,
                requested_output_len: 4,
                video_shape: None,
            },
            &clock,
        );
        record.add_chunk(0.25);
        record.add_text("hi", Some(0.25), None, true);
        record.add_text("!", Some(0.50), Some(0.25), true);
        record.close_at(0.75);
        record.apply_usage(
            json!({"prompt_tokens": 12, "completion_tokens": 4})
                .as_object()
                .expect("usage object"),
        );
        record.apply_token_fallbacks(99, 99);
        record.mark_success();

        assert!(record.has_server_usage());
        assert_eq!(record.prompt_len(), 12);
        assert_eq!(record.output_len(), 4);

        let before = record.to_value();
        assert_eq!(before["chunk_times"], json!([0.25]));
        assert_eq!(before["generated_text"], "hi!");

        let spooled = record.spooled();
        let after = spooled.to_value();
        assert_eq!(after["chunk_times"], json!([]));
        assert_eq!(after["generated_text"], "hi!");
        assert_eq!(after["prompt_len"], 12);
        assert_eq!(after["output_len"], 4);
    }
}
