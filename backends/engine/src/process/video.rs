//! Video request preprocessing for engine-hosted `/v1/videos*` and `/v1/capabilities` handlers.
//!
//! Binds the checkpoint's [`H3Processor`] (from the workers' [`DenoiserInfo`] handshake and the
//! pipeline's `processor/` files) alongside the conditioner's Qwen3-VL tokenizer (`tokenizer/`),
//! enforces the strict public video request schema (JSON and `multipart/form-data`), and lowers
//! valid requests to [`DiffusionRequest`]s with content-addressed [`EncoderInputs`] cache keys.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use processing::minimax_h3::{
    DenoiserInfo, FPS, FRAMES, H3Processor, MAX_SECONDS, MIN_SECONDS, PROCESSOR_FILES,
};
use processing::protocol::video::{
    ConditionInput, InputError, Length, Reference, ReferenceKind, Resolution, VideoSpec,
};
use processing::{VideoBinding, VideoProcessor, Vocabulary, VocabularyError};
use proto::request::{
    DiffusionRequest, DiffusionSamplingParams, EncoderInputs, RequestId, Trajectory,
};
use proto::video::{Condition, ConditionMedia, ConditionRole, ConditionVision, Conditions};
use serde::de::{self, IntoDeserializer, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value, json};
use storage::key::Digest;
use tokenizers::{AddedToken, Tokenizer};
use uniserve::handler::{Failure, Job, JobStatus};

/// Public field names of [`VideoGenerationRequest`] reported by `GET /v1/capabilities`.
pub(crate) const REQUEST_FIELDS: &[&str] = &[
    "model",
    "prompt",
    "negative_prompt",
    "size",
    "seconds",
    "num_frames",
    "fps",
    "seed",
    "num_inference_steps",
    "guidance_scale",
    "priority",
    "input_references",
    "extra_params",
];

/// Monotonic generator for video job identifiers and default noise seeds.
static VIDEO_COUNTER: AtomicU64 = AtomicU64::new(1);

/// One reference medium of a `/v1/videos*` request, in request order.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct VideoReference {
    /// `image`, `video` or `audio`.
    #[serde(rename = "type")]
    pub kind: String,
    /// `data:`, `file://` or `http(s)://` location of the medium.
    pub url: String,
    /// Generated frame anchored by this reference (`0` or `-1` for keyframes).
    #[serde(default)]
    pub frame_index: Option<i64>,
    /// Start offset in seconds for video or audio references.
    #[serde(default)]
    pub start_time_seconds: Option<f64>,
}

/// Strict public `/v1/videos` and `/v1/videos/sync` request schema.
///
/// `deny_unknown_fields` refuses unknown keys (such as `task`, which is derived from
/// `input_references`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct VideoGenerationRequest {
    /// Served model name (optional for legacy/unit callers; defaults to the deployment's name).
    #[serde(default)]
    pub model: Option<String>,
    /// Prompt text.
    pub prompt: String,
    /// Negative prompt (refused by distilled schedules).
    #[serde(default)]
    pub negative_prompt: Option<String>,
    /// Output raster, `WxH` in pixels.
    #[serde(default)]
    pub size: Option<String>,
    /// Requested duration in seconds.
    #[serde(default)]
    pub seconds: Option<f64>,
    /// Exact requested frame count.
    #[serde(default)]
    pub num_frames: Option<u32>,
    /// Output frame rate.
    #[serde(default)]
    pub fps: Option<u32>,
    /// Noise seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Number of denoiser evaluations.
    #[serde(default)]
    pub num_inference_steps: Option<u32>,
    /// Classifier-free guidance scale (refused by distilled schedules).
    #[serde(default)]
    pub guidance_scale: Option<f64>,
    /// Scheduler priority.
    #[serde(default)]
    pub priority: Option<i32>,
    /// Reference media, in request order.
    #[serde(default)]
    pub input_references: Vec<VideoReference>,
    /// Model-specific extra options.
    #[serde(default)]
    pub extra_params: Map<String, Value>,
}

/// Checkpoint Qwen3-VL tokenizer adapter implementing [`processing::Vocabulary`].
struct LoadedVideoTokenizer {
    inner: Tokenizer,
}

#[derive(Deserialize)]
struct DeclaredTokens {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, DeclaredAddedToken>,
}

#[derive(Deserialize)]
struct DeclaredAddedToken {
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

impl LoadedVideoTokenizer {
    fn load(checkpoint_dir: &Path) -> Result<Self, String> {
        let candidates = [
            checkpoint_dir.join("tokenizer"),
            checkpoint_dir.join("processor"),
            checkpoint_dir.to_path_buf(),
        ];
        let dir = candidates
            .iter()
            .find(|dir| dir.join("tokenizer.json").is_file())
            .ok_or_else(|| {
                format!(
                    "no tokenizer.json found under {} (checked tokenizer/, processor/, root)",
                    checkpoint_dir.display()
                )
            })?;
        let path = dir.join("tokenizer.json");
        let mut inner = Tokenizer::from_file(&path)
            .map_err(|err| format!("loading {}: {err}", path.display()))?;

        let config_path = dir.join("tokenizer_config.json");
        if let Ok(text) = std::fs::read_to_string(&config_path)
            && let Ok(declared) = serde_json::from_str::<DeclaredTokens>(&text)
        {
            let mut entries: Vec<(u32, DeclaredAddedToken)> = declared
                .added_tokens_decoder
                .into_iter()
                .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
                .collect();
            entries.sort_by_key(|(id, _)| *id);
            let mut special = Vec::new();
            let mut normal = Vec::new();
            for (_, tok) in entries {
                if inner.token_to_id(&tok.content).is_some() {
                    continue;
                }
                let added = AddedToken::from(tok.content, tok.special)
                    .single_word(tok.single_word)
                    .lstrip(tok.lstrip)
                    .rstrip(tok.rstrip)
                    .normalized(tok.normalized);
                if tok.special {
                    special.push(added);
                } else {
                    normal.push(added);
                }
            }
            if !special.is_empty() {
                inner.add_special_tokens(&special);
            }
            if !normal.is_empty() {
                inner.add_tokens(&normal);
            }
        }
        Ok(Self { inner })
    }
}

impl Vocabulary for LoadedVideoTokenizer {
    fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, VocabularyError> {
        self.inner
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(VocabularyError)
    }
}

/// Checkpoint-bound video request processor and tokenizer cached on `MainProcess`.
pub(crate) struct VideoEngine {
    processor: H3Processor,
    tokenizer: LoadedVideoTokenizer,
    max_model_len: u32,
}

impl VideoEngine {
    /// Binds [`H3Processor`] from `checkpoint_dir` and the placed denoiser description bytes
    /// `denoiser_bytes`, and loads the checkpoint's conditioner tokenizer.
    pub(crate) fn load(
        checkpoint_dir: &Path,
        denoiser_bytes: &[u8],
        max_seconds: f64,
        max_model_len: u32,
        processor_options: &Map<String, Value>,
    ) -> Result<Self, String> {
        let mut files = Vec::with_capacity(PROCESSOR_FILES.len());
        for (stage, file) in PROCESSOR_FILES {
            let path = checkpoint_dir.join(stage).join(file);
            let text = std::fs::read_to_string(&path)
                .map_err(|err| format!("reading {}: {err}", path.display()))?;
            files.push(text);
        }
        let processor = H3Processor::bind(VideoBinding {
            description: denoiser_bytes,
            max_seconds,
            processor_options,
            files: &files,
        })?;
        let tokenizer = LoadedVideoTokenizer::load(checkpoint_dir)?;
        Ok(Self {
            processor,
            tokenizer,
            max_model_len,
        })
    }

    /// Public `"video"` section of `GET /v1/capabilities`.
    pub(crate) fn capabilities(&self) -> Value {
        json!({
            "model": self.processor.capabilities(),
            "max_prompt_tokens": self.max_model_len,
            "media": {
                "data": true,
                "http": false,
                "file": false,
                "max_request_bytes": proto::config::MediaConfig::default().max_request_bytes,
            },
            "request_fields": REQUEST_FIELDS,
        })
    }

    /// Parses, validates, tokenizes, and lowers a `/v1/videos` or `/v1/videos/sync` HTTP body.
    pub(crate) fn lower_request(
        &self,
        content_type: &str,
        body: &[u8],
        default_model: &str,
    ) -> Result<(Job, DiffusionRequest), Failure> {
        let request = parse_video_request(content_type, body)?;
        let spec = video_spec(&request).map_err(input_error_to_failure)?;
        self.processor
            .check(&spec)
            .map_err(input_error_to_failure)?;
        if !request.input_references.is_empty() {
            return Err(Failure {
                status: 501,
                code: "unsupported_reference_media".to_owned(),
                message: "input_references media fetching is not enabled in this handler"
                    .to_owned(),
                param: Some("input_references".to_owned()),
            });
        }
        let input = self
            .processor
            .process(&spec, &[], &self.tokenizer)
            .map_err(input_error_to_failure)?;

        if input.prompt_token_ids.len() > self.max_model_len as usize {
            return Err(Failure {
                status: 400,
                code: "invalid_request_error".to_owned(),
                message: format!(
                    "prompt is {} tokens, exceeding max_model_len {}",
                    input.prompt_token_ids.len(),
                    self.max_model_len
                ),
                param: Some("prompt".to_owned()),
            });
        }

        let conditions_list: Vec<Condition> = input
            .conditions
            .into_iter()
            .map(|cond| condition_of(cond, 0))
            .collect();
        let conditions = Conditions {
            conditions: conditions_list,
            prompt_tokens: u32::try_from(input.prompt_token_ids.len()).unwrap_or(u32::MAX),
            vision_spans: input.vision_spans,
        };
        conditions.validate().map_err(|reason| Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: format!("invalid processed conditions: {reason}"),
            param: None,
        })?;
        let enc_inputs =
            encoder_inputs(&conditions, &input.prompt_token_ids, &[]).map_err(|error| Failure {
                status: 500,
                code: "server_error".to_owned(),
                message: format!("digesting video encoder inputs failed: {error}"),
                param: None,
            })?;

        let diffusion = DiffusionRequest {
            trace: 0,
            request_id: RequestId(0),
            conditions: conditions
                .conditions
                .iter()
                .map(Condition::extent)
                .collect(),
            conditioning: conditions.encode(),
            prompt_token_ids: input.prompt_token_ids,
            media: Vec::new(),
            priority: request.priority.unwrap_or(0),
            sampling: DiffusionSamplingParams {
                num_frames: input.num_frames,
                video_units: input.video_units,
                seed: input.seed,
                width: input.size.width,
                height: input.size.height,
                condition_rows: input.condition_rows,
            },
            // The daemon's migrator assigns a fresh random trajectory identity on submission.
            trajectory: Trajectory::default(),
            encoder_inputs: Some(Box::new(enc_inputs)),
        };
        diffusion.validate().map_err(|err| Failure {
            status: 400,
            code: "invalid_request_error".to_owned(),
            message: err.to_string(),
            param: None,
        })?;

        let model = request
            .model
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| default_model.to_owned());
        let job = build_queued_job(
            model,
            input.size.width,
            input.size.height,
            input.num_frames,
            input.fps,
            self.processor.denoise_steps(),
        );
        Ok((job, diffusion))
    }
}

/// Fallback capabilities payload when no checkpoint-bound [`VideoEngine`] is loaded (unit tests).
pub(crate) fn fallback_capabilities(
    denoiser: Option<&DenoiserInfo>,
    configured_sizes: &[String],
    max_seconds: Option<f64>,
    fps: Option<u32>,
    denoise_steps: Option<u32>,
) -> Value {
    let sizes: Vec<String> = if let Some(info) = denoiser {
        info.resolutions
            .iter()
            .map(|r| format!("{}x{}", r.resolution.width, r.resolution.height))
            .collect()
    } else if !configured_sizes.is_empty() {
        configured_sizes.to_vec()
    } else {
        vec!["1344x768".to_owned(), "768x1344".to_owned()]
    };
    let tasks: Vec<&str> = match denoiser {
        Some(info) => info.tasks.iter().map(|t| t.as_str()).collect(),
        None => vec!["t2va"],
    };
    let max_seconds = max_seconds.unwrap_or(MAX_SECONDS);
    let fps = fps.unwrap_or(FPS);
    let steps = denoiser
        .map(DenoiserInfo::denoise_steps)
        .or(denoise_steps)
        .unwrap_or(8);
    let schedule = denoiser.map_or_else(
        || json!({"flow_shift": 12.0, "audio_flow_shift": 3.0}),
        |info| {
            json!({
                "flow_shift": info.video_shift,
                "audio_flow_shift": info.audio_shift,
            })
        },
    );
    json!({
        "model": {
            "tasks": tasks,
            "sizes": sizes,
            "fps": fps,
            "min_seconds": MIN_SECONDS,
            "max_seconds": max_seconds,
            "model_max_seconds": MAX_SECONDS,
            "num_inference_steps": steps,
            "schedule": schedule,
        },
        "request_fields": REQUEST_FIELDS,
    })
}

/// Fallback request lowering for unit tests that construct [`HandlerHost`] without a checkpoint
/// directory on disk. Uses the same strict schema parser and `EncoderInputs` digesting.
#[expect(
    clippy::too_many_arguments,
    reason = "accepts the raw video bridge fallback fields directly for checkpoint-less unit tests"
)]
pub(crate) fn lower_video_request_fallback(
    content_type: &str,
    body: &[u8],
    denoiser: Option<&DenoiserInfo>,
    configured_sizes: &[String],
    max_seconds: Option<f64>,
    fps: Option<u32>,
    denoise_steps: Option<u32>,
    default_model: &str,
) -> Result<(Job, DiffusionRequest), Failure> {
    let invalid = |param: Option<&str>, message: String| Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message,
        param: param.map(str::to_owned),
    };

    let request = parse_video_request(content_type, body)?;
    let spec = video_spec(&request).map_err(input_error_to_failure)?;

    if spec.negative_prompt.is_some() {
        return Err(invalid(
            Some("negative_prompt"),
            "negative_prompt is not supported on this distilled schedule".to_owned(),
        ));
    }
    if spec.guidance_scale.is_some() {
        return Err(invalid(
            Some("guidance_scale"),
            "guidance_scale is not supported on this distilled schedule".to_owned(),
        ));
    }
    if let Some(name) = spec.extra_params.keys().next() {
        return Err(invalid(
            Some(&format!("extra_params.{name}")),
            "MiniMax-H3 takes no extra parameter".to_owned(),
        ));
    }

    let served_sizes: Vec<(u32, u32)> = if let Some(info) = denoiser {
        info.resolutions
            .iter()
            .map(|r| (r.resolution.width, r.resolution.height))
            .collect()
    } else {
        configured_sizes
            .iter()
            .filter_map(|s| parse_size(s).ok().map(|r| (r.width, r.height)))
            .collect()
    };
    let (width, height) = match spec.size {
        Some(res) => {
            let pair = (res.width, res.height);
            if !served_sizes.is_empty() && !served_sizes.contains(&pair) {
                let allowed: Vec<String> = served_sizes
                    .iter()
                    .map(|(w, h)| format!("{w}x{h}"))
                    .collect();
                return Err(invalid(
                    Some("size"),
                    format!(
                        "{}x{} is not served; this deployment serves {}",
                        pair.0,
                        pair.1,
                        allowed.join(", ")
                    ),
                ));
            }
            pair
        }
        None => served_sizes.first().copied().unwrap_or((1344, 768)),
    };

    let default_fps = fps.unwrap_or(FPS);
    if let Some(req_fps) = spec.fps
        && req_fps != default_fps
    {
        return Err(invalid(
            Some("fps"),
            format!("this deployment generates {default_fps} frames per second"),
        ));
    }
    let max_seconds = max_seconds.unwrap_or(MAX_SECONDS);
    let total_steps = denoiser
        .map(DenoiserInfo::denoise_steps)
        .or(denoise_steps)
        .unwrap_or(8);
    if let Some(steps) = spec.num_inference_steps
        && steps != total_steps
    {
        return Err(invalid(
            Some("num_inference_steps"),
            format!("this deployment's schedule runs {total_steps} denoiser evaluations"),
        ));
    }

    let num_frames = match spec.length {
        Some(Length::Frames(frames)) => {
            if !FRAMES.is_legal(frames) {
                return Err(invalid(
                    Some("num_frames"),
                    format!("{frames} is not a legal frame count (must satisfy 17n + 5 >= 22)"),
                ));
            }
            let max_frames =
                FRAMES.align_up(processing::requested_frames(max_seconds, default_fps));
            if frames > max_frames {
                return Err(invalid(
                    Some("num_frames"),
                    format!("num_frames {frames} exceeds maximum {max_frames} for {max_seconds}s"),
                ));
            }
            frames
        }
        Some(Length::Seconds(seconds)) => {
            if !seconds.is_finite() || seconds <= 0.0 || seconds > max_seconds {
                return Err(invalid(
                    Some("seconds"),
                    format!("seconds must be positive and at most {max_seconds}, got {seconds}"),
                ));
            }
            FRAMES.align_up(processing::requested_frames(seconds, default_fps))
        }
        None => {
            let seconds = MIN_SECONDS.min(max_seconds);
            FRAMES.align_up(processing::requested_frames(seconds, default_fps))
        }
    };

    let prompt_token_ids: Vec<u32> = spec
        .prompt
        .bytes()
        .map(|byte| u32::from(byte).saturating_add(1))
        .collect();
    let conditions = Conditions {
        conditions: Vec::new(),
        prompt_tokens: u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX),
        vision_spans: Vec::new(),
    };
    let enc_inputs =
        encoder_inputs(&conditions, &prompt_token_ids, &[]).map_err(|error| Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: format!("digesting video encoder inputs failed: {error}"),
            param: None,
        })?;
    let video_units = FRAMES.units(num_frames).max(1);
    let diffusion = DiffusionRequest {
        request_id: RequestId(0),
        trace: 0,
        conditioning: conditions.encode(),
        prompt_token_ids,
        conditions: Vec::new(),
        media: Vec::new(),
        priority: request.priority.unwrap_or(0),
        sampling: DiffusionSamplingParams {
            num_frames,
            video_units,
            seed: spec.seed,
            width,
            height,
            condition_rows: 0,
        },
        trajectory: Trajectory::default(),
        encoder_inputs: Some(Box::new(enc_inputs)),
    };
    diffusion
        .validate()
        .map_err(|err| invalid(None, err.to_string()))?;

    let model = request
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| default_model.to_owned());
    let job = build_queued_job(model, width, height, num_frames, default_fps, total_steps);
    Ok((job, diffusion))
}

fn build_queued_job(
    model: String,
    width: u32,
    height: u32,
    num_frames: u32,
    fps: u32,
    total_steps: u32,
) -> Job {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = VIDEO_COUNTER.fetch_add(1, Ordering::Relaxed);
    Job {
        id: format!("video_{now_secs}_{seq:04x}"),
        model,
        created_at: now_secs,
        completed_at: None,
        expires_at: None,
        seconds: format!("{}", f64::from(num_frames) / f64::from(fps)),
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
    }
}

fn condition_of(input: ConditionInput, bytes: u64) -> Condition {
    Condition {
        role: input.role,
        bytes,
        media: input.media,
        vision: input.vision,
        latent_units: input.latent_units,
        audio_rows: input.audio_rows,
    }
}

fn input_error_to_failure(error: InputError) -> Failure {
    match error {
        InputError::Invalid { param, message } => Failure {
            status: 400,
            code: "invalid_request_error".to_owned(),
            message: format!("{param}: {message}"),
            param: Some(param),
        },
        InputError::Capacity {
            param,
            rows,
            capacity,
        } => Failure {
            status: 400,
            code: "invalid_request_error".to_owned(),
            message: format!(
                "{param}: the references take {rows} denoiser rows, more than the {capacity} this deployment serves"
            ),
            param: Some(param),
        },
        InputError::Internal(message) => Failure {
            status: 500,
            code: "server_error".to_owned(),
            message,
            param: None,
        },
    }
}

/// Parses a JSON or `multipart/form-data` body into a validated [`VideoGenerationRequest`].
fn parse_video_request(content_type: &str, body: &[u8]) -> Result<VideoGenerationRequest, Failure> {
    let invalid = |message: String| Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message,
        param: None,
    };
    if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        let parts = parse_multipart_video_form(content_type, body).map_err(invalid)?;
        from_form(parts).map_err(|err| invalid(format!("invalid video form request: {err}")))
    } else {
        serde_json::from_slice(body)
            .map_err(|err| invalid(format!("invalid JSON video request body: {err}")))
    }
}

/// Converts a public [`VideoGenerationRequest`] into [`VideoSpec`].
fn video_spec(request: &VideoGenerationRequest) -> Result<VideoSpec, InputError> {
    if request.prompt.trim().is_empty() {
        return Err(InputError::invalid(
            "prompt",
            "prompt must be a non-empty string",
        ));
    }
    let size = request.size.as_deref().map(parse_size).transpose()?;
    let length = match (request.seconds, request.num_frames) {
        (Some(_), Some(_)) => {
            return Err(InputError::invalid(
                "num_frames",
                "a request states its length once: seconds or num_frames",
            ));
        }
        (Some(seconds), None) => Some(Length::Seconds(seconds)),
        (None, Some(frames)) => Some(Length::Frames(frames)),
        (None, None) => None,
    };
    let references = request
        .input_references
        .iter()
        .enumerate()
        .map(|(index, reference)| {
            let kind = ReferenceKind::named(&reference.kind).ok_or_else(|| {
                InputError::invalid(
                    format!("input_references[{index}]"),
                    format!("type {:?} is not image, video or audio", reference.kind),
                )
            })?;
            Ok(Reference {
                kind,
                frame_index: reference.frame_index,
                start_time_seconds: reference.start_time_seconds,
            })
        })
        .collect::<Result<Vec<_>, InputError>>()?;

    Ok(VideoSpec {
        prompt: request.prompt.clone(),
        negative_prompt: request.negative_prompt.clone(),
        size,
        length,
        fps: request.fps,
        seed: request.seed.unwrap_or_else(next_video_seed),
        num_inference_steps: request.num_inference_steps,
        guidance_scale: request.guidance_scale,
        references,
        extra_params: request.extra_params.clone(),
    })
}

fn parse_size(raw: &str) -> Result<Resolution, InputError> {
    let invalid = || {
        InputError::invalid(
            "size",
            format!("size must be WxH positive integers, got {raw:?}"),
        )
    };
    let (w, h) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .ok_or_else(invalid)?;
    let width: u32 = w.trim().parse().map_err(|_| invalid())?;
    let height: u32 = h.trim().parse().map_err(|_| invalid())?;
    if width == 0 || height == 0 {
        return Err(invalid());
    }
    Ok(Resolution { width, height })
}

fn next_video_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = VIDEO_COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Computes content-addressed cache digests for each video encoder computation.
pub(crate) fn encoder_inputs(
    conditioning: &Conditions,
    prompt_token_ids: &[u32],
    contents: &[[u8; 32]],
) -> Result<EncoderInputs, serde_json::Error> {
    fn condition_key(
        condition: &Condition,
        content: &[u8; 32],
    ) -> Result<[u8; 32], serde_json::Error> {
        #[derive(Serialize)]
        struct ConditionInputs<'a> {
            role: &'a ConditionRole,
            bytes: u64,
            media: &'a ConditionMedia,
            vision: &'a Option<ConditionVision>,
            latent_units: &'a [u32],
            audio_rows: u32,
        }
        let inputs = serde_json::to_vec(&ConditionInputs {
            role: &condition.role,
            bytes: condition.bytes,
            media: &condition.media,
            vision: &condition.vision,
            latent_units: &condition.latent_units,
            audio_rows: condition.audio_rows,
        })?;
        let mut hasher = Digest::new(b"video-condition");
        hasher.bytes(content);
        hasher.bytes(&inputs);
        Ok(hasher.finish())
    }

    let conditions: Vec<[u8; 32]> = conditioning
        .conditions
        .iter()
        .zip(contents)
        .map(|(condition, content)| condition_key(condition, content))
        .collect::<Result<_, _>>()?;

    let combined = |label: &str, digests: &mut dyn Iterator<Item = [u8; 32]>| {
        let mut hasher = Digest::new(label.as_bytes());
        let mut any = false;
        for digest in digests {
            hasher.bytes(&digest);
            any = true;
        }
        any.then(|| hasher.finish())
    };
    let vision = combined(
        "uniserve-video-vision/1\0",
        &mut conditioning
            .conditions
            .iter()
            .zip(&conditions)
            .filter(|(condition, _)| condition.vision.is_some())
            .map(|(_, digest)| *digest),
    );
    let audio = combined(
        "uniserve-video-audio/1\0",
        &mut conditioning
            .conditions
            .iter()
            .zip(&conditions)
            .filter(|(condition, _)| condition.audio_rows > 0)
            .map(|(_, digest)| *digest),
    );

    let mut text = Digest::new(b"video-text");
    text.number(prompt_token_ids.len() as u64);
    for token in prompt_token_ids {
        text.number(u64::from(*token));
    }
    match vision {
        Some(digest) => {
            text.number(1);
            text.bytes(&digest);
        }
        None => text.number(0),
    }

    let video_units = conditioning
        .conditions
        .iter()
        .zip(&conditions)
        .flat_map(|(condition, digest)| {
            (0..condition.latent_units.len() as u32).map(move |unit| {
                let mut hasher = Digest::new(b"video-unit");
                hasher.bytes(digest);
                hasher.number(u64::from(unit));
                hasher.finish()
            })
        })
        .collect();
    Ok(EncoderInputs {
        text: text.finish(),
        vision,
        video_units,
        audio,
    })
}

/// Extracts `(name, text)` parts from a `multipart/form-data` body.
fn parse_multipart_video_form(
    content_type: &str,
    body: &[u8],
) -> Result<Vec<(String, String)>, String> {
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
    let mut parts = Vec::new();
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
            parts.push((name, value.to_owned()));
        }
    }
    Ok(parts)
}

/// Deserializes a multipart form's `(field, text)` pairs into [`VideoGenerationRequest`] using each
/// schema field's own type (strings as text, numbers parsed, arrays/maps parsed as JSON).
fn from_form(parts: Vec<(String, String)>) -> Result<VideoGenerationRequest, de::value::Error> {
    let form = de::value::MapDeserializer::new(
        parts
            .into_iter()
            .map(|(field, text)| (field, TextPart(text))),
    );
    VideoGenerationRequest::deserialize(form)
}

/// One multipart text value deserialized according to its target schema field type.
struct TextPart(String);

impl<'de> IntoDeserializer<'de, de::value::Error> for TextPart {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

impl TextPart {
    fn json(&self) -> Result<Value, de::value::Error> {
        serde_json::from_str(&self.0)
            .map_err(|error| de::Error::custom(format!("not JSON: {error}")))
    }

    fn number<T: std::str::FromStr>(&self) -> Result<T, de::value::Error> {
        self.0
            .parse()
            .map_err(|_| de::Error::custom(format!("{:?} is not a number of its type", self.0)))
    }
}

macro_rules! parsed_text_part {
    ($($method:ident => $visit:ident: $type:ty),* $(,)?) => {
        $(
            fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                visitor.$visit(self.number::<$type>()?)
            }
        )*
    };
}

macro_rules! structured_text_part {
    ($($method:ident),* $(,)?) => {
        $(
            fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                self.json()?.$method(visitor).map_err(de::Error::custom)
            }
        )*
    };
}

impl<'de> Deserializer<'de> for TextPart {
    type Error = de::value::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_string(self.0)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_some(self)
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.0.as_str() {
            "true" => visitor.visit_bool(true),
            "false" => visitor.visit_bool(false),
            text => Err(de::Error::custom(format!("{text:?} is not true or false"))),
        }
    }

    parsed_text_part! {
        deserialize_i8 => visit_i8: i8,
        deserialize_i16 => visit_i16: i16,
        deserialize_i32 => visit_i32: i32,
        deserialize_i64 => visit_i64: i64,
        deserialize_u8 => visit_u8: u8,
        deserialize_u16 => visit_u16: u16,
        deserialize_u32 => visit_u32: u32,
        deserialize_u64 => visit_u64: u64,
        deserialize_f32 => visit_f32: f32,
        deserialize_f64 => visit_f64: f64,
    }

    structured_text_part! {
        deserialize_seq,
        deserialize_map,
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.json()?
            .deserialize_struct(name, fields, visitor)
            .map_err(de::Error::custom)
    }

    serde::forward_to_deserialize_any! {
        char str string bytes byte_buf unit unit_struct newtype_struct
        tuple tuple_struct enum identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    use super::build_queued_job;

    #[test]
    fn queued_job_seconds_preserves_generated_duration_precision() {
        let job = build_queued_job("FastH3".to_owned(), 1344, 768, 124, 24, 8);
        let parsed: f64 = job.seconds.parse().expect("numeric seconds string");
        assert!(
            (parsed - (124.0 / 24.0)).abs() < 1e-9,
            "got {}",
            job.seconds
        );
    }
}
