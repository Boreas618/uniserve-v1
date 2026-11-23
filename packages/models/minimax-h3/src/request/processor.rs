//! The deployment's MiniMax-H3 request processor.
//!
//! A request states references and a size; MiniMax-H3 serves three tasks, and the references say
//! which ([`VideoTask`]): none is `t2va`, image keyframes alone (`frame_index` 0 or -1) are
//! `fl2va`, and any reference without a frame index is `ref2va`. A size selects one of the resolutions
//! the deployment serves; without one, an `fl2va` request takes the resolution rule over its first
//! keyframe and every other request the deployment's first resolution. A duration
//! aligns up to the `17n + 5` frame rule, and a frame count must already be one of it. Every
//! refusal names the public request parameter at fault.

use qwen3_vl::ProcessorConfig;
use serde_json::{Map, Value, json};
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{
    Completion, Container, Decoded, Messages, Processor, Prompt as SdkPrompt, Refusal,
};
use evoserve::{Error as SdkError, Result as SdkResult};

use super::Vocabulary;
use super::prompt::present;
use super::rules::{
    Generation, KEYFRAME_ANCHORS, Preparation, PreparedCondition, REFERENCES, ReferenceSizing,
    SIZE, Vision, audio_clip, check_media, check_references, frame_count, is_keyframe, reference,
    reference_image_size, soundtrack, start_offset, task, unstated_length, video_reference,
};
use super::video::{
    AudioMetadata, ConditionRole, InputError, Length, MediaMetadata, Reference, ReferenceKind,
    Resolution, VideoInput, VideoSpec,
};
use super::{
    AUDIO_SAMPLE_RATE, ConditionPacking, DenoiserInfo, FPS, FRAMES, MAX_SECONDS, MIN_SECONDS,
    PROCESSOR_FILES, REFERENCE_LIMITS, RESOLUTION_RULE, VideoTask, named_resolutions,
};

/// A deployment's MiniMax-H3 processor: what its placed denoiser serves and how it sizes
/// references.
pub struct H3Processor {
    /// What the placed denoiser serves, as its workers described it.
    denoiser: DenoiserInfo,
    /// The resolution of a request that states no size: the first the deployment serves.
    default_resolution: Resolution,
    /// The deployment's longest output, in seconds (`video_config.max_seconds`).
    max_seconds: f64,
    /// How the deployment sizes references.
    sizing: ReferenceSizing,
    /// The conditioner's vision processor.
    vision: ProcessorConfig,
}

impl H3Processor {
    /// Binds the processor of a deployment whose workers described its denoiser in
    /// `description`.
    pub fn bind_parts(
        description: &[u8],
        max_seconds: f64,
        processor_options: &Map<String, Value>,
        files: &[String],
    ) -> Result<Self, String> {
        if !(MIN_SECONDS..=MAX_SECONDS).contains(&max_seconds) {
            return Err(format!(
                "`video_config.max_seconds` must lie in [{MIN_SECONDS}, {MAX_SECONDS}] for \
                 MiniMax-H3, got {max_seconds}"
            ));
        }
        let denoiser = DenoiserInfo::decode(description)
            .map_err(|error| format!("the video worker's denoiser: {error}"))?;
        let default_resolution = denoiser
            .resolutions
            .first()
            .map(|served| served.resolution)
            .ok_or_else(|| "the video worker's denoiser serves no resolution".to_owned())?;

        let sizing = ReferenceSizing::from_options(processor_options, &denoiser.references)
            .map_err(|message| format!("invalid mm_processor_kwargs: {message}"))?;

        let [image, video] = files else {
            return Err(format!(
                "the conditioner's processor is {} files, not {}",
                PROCESSOR_FILES.len(),
                files.len()
            ));
        };
        let vision = ProcessorConfig::parse(image, video)?;

        Ok(Self {
            denoiser,
            default_resolution,
            max_seconds,
            sizing,
            vision,
        })
    }

    /// Refuses the request options MiniMax-H3 does not take or that this deployment's denoiser
    /// fixes: guidance, extra parameters, another frame rate or schedule length.
    fn check_options(&self, request: &VideoSpec) -> Result<(), InputError> {
        if request.negative_prompt.is_some() || request.guidance_scale.is_some() {
            let param = if request.negative_prompt.is_some() {
                "negative_prompt"
            } else {
                "guidance_scale"
            };
            return Err(InputError::invalid(
                param,
                "MiniMax-H3 runs a distilled schedule without classifier-free guidance",
            ));
        }
        let extra_params = request.extra_params()?;
        if let Some(name) = extra_params.keys().next() {
            return Err(InputError::invalid(
                format!("extra_params.{name}"),
                "MiniMax-H3 takes no extra parameter",
            ));
        }
        if let Some(fps) = request.fps
            && fps != FPS
        {
            return Err(InputError::invalid(
                "fps",
                format!("MiniMax-H3 generates {FPS} frames per second"),
            ));
        }
        if let Some(steps) = request.num_inference_steps
            && steps != self.denoiser.denoise_steps()
        {
            return Err(InputError::invalid(
                "num_inference_steps",
                format!(
                    "this deployment's schedule runs {} denoiser evaluations",
                    self.denoiser.denoise_steps()
                ),
            ));
        }
        Ok(())
    }
}

impl H3Processor {
    /// The sizes the deployment serves, as a request names them.
    fn served_sizes(&self) -> Vec<String> {
        self.denoiser
            .resolutions
            .iter()
            .map(|served| format!("{}x{}", served.resolution.width, served.resolution.height))
            .collect()
    }

    /// The resolution a request names without consulting media; `None` for an `fl2va` request without
    /// a size, whose resolution follows its first keyframe.
    ///
    /// A stated size must be one of the resolutions the deployment serves. Without one, a `t2va` or
    /// `ref2va` request takes the deployment's first resolution, the default its configuration
    /// declares by naming it first.
    fn named_resolution(
        &self,
        task: VideoTask,
        size: Option<Resolution>,
    ) -> Result<Option<Resolution>, InputError> {
        let resolutions = &self.denoiser.resolutions;
        if let Some(size) = size {
            if resolutions.iter().any(|served| served.resolution == size) {
                return Ok(Some(size));
            }
            return Err(InputError::invalid(
                SIZE,
                format!(
                    "{}x{} is not served; this deployment serves {}",
                    size.width,
                    size.height,
                    self.served_sizes().join(", ")
                ),
            ));
        }
        if task == VideoTask::FirstLastToVideoAudio {
            return Ok(None);
        }
        Ok(Some(self.default_resolution))
    }

    /// The length a request states, as its duration in seconds and its frame count; `None` when
    /// it states none.
    ///
    /// A duration is aligned up to the frame rule ([`frame_count`]). A frame count must be one of
    /// the frame rule and lie between the counts the shortest and the longest served durations
    /// align to, which are the counts the deployment prepares layouts for: a 5-second deployment
    /// serves the 124 frames its own 5 seconds generate, although 124 frames last 5.17 seconds.
    fn stated_length(&self, request: &VideoSpec) -> Result<Option<(f64, u32)>, InputError> {
        let max_seconds = self.max_seconds;
        Ok(match request.length {
            None => None,
            Some(Length::Seconds(seconds)) => {
                let frames = frame_count(seconds, max_seconds)
                    .map_err(|message| InputError::invalid("seconds", message))?;
                Some((seconds, frames))
            }
            Some(Length::Frames(frames)) => {
                if !FRAMES.is_legal(frames) {
                    return Err(InputError::invalid(
                        "num_frames",
                        format!(
                            "{frames} is not a frame count MiniMax-H3 generates: {} frames and {} \
                             more per clip",
                            FRAMES.min_frames, FRAMES.clip_frames
                        ),
                    ));
                }
                let served =
                    |seconds| frame_count(seconds, max_seconds).map_err(InputError::Internal);
                let (fewest, most) = (served(MIN_SECONDS)?, served(max_seconds)?);
                if !(fewest..=most).contains(&frames) {
                    return Err(InputError::invalid(
                        "num_frames",
                        format!(
                            "must lie between {fewest} and {most} frames, the frame counts of \
                             {MIN_SECONDS} to {max_seconds} seconds at {FPS} fps, got {frames}"
                        ),
                    ));
                }
                Some((f64::from(frames) / f64::from(FPS), frames))
            }
        })
    }

    /// Applies every rule that needs no media, in a fixed order: the served task, the size, each
    /// reference's fields, the task's reference counts and keyframe order, then the length.
    ///
    /// # Errors
    ///
    /// Refuses the first public parameter at fault.
    pub fn check_request(&self, request: &VideoSpec) -> Result<(), InputError> {
        let task = task(request);
        if !self.denoiser.tasks.contains(&task) {
            let served: Vec<&str> = self
                .denoiser
                .tasks
                .iter()
                .map(|task| task.as_str())
                .collect();
            return Err(InputError::invalid(
                REFERENCES,
                format!(
                    "select {}, which is not served; this deployment serves {}",
                    task.as_str(),
                    served.join(", ")
                ),
            ));
        }

        self.named_resolution(task, request.size)?;
        check_references(task, &request.references, &self.denoiser.references)?;

        if self.stated_length(request)?.is_none() {
            // Before its media is probed an audio reference carries audio and a video reference
            // may.
            let count = |kind: ReferenceKind| {
                request
                    .references
                    .iter()
                    .filter(|reference| !is_keyframe(reference) && reference.kind == kind)
                    .count()
            };
            let (audios, videos) = (count(ReferenceKind::Audio), count(ReferenceKind::Video));
            if !(task == VideoTask::ReferenceToVideoAudio && audios <= 1 && audios + videos >= 1) {
                return Err(unstated_length(request, audios));
            }
        }
        Ok(())
    }

    /// The generated frame count, from the stated length or from the one soundtrack.
    fn resolve_frames(
        &self,
        request: &VideoSpec,
        soundtracks: &[(usize, &AudioMetadata, f64)],
    ) -> Result<(f64, u32), InputError> {
        if let Some(stated) = self.stated_length(request)? {
            return Ok(stated);
        }
        let (VideoTask::ReferenceToVideoAudio, [(index, track, start_seconds)]) =
            (task(request), soundtracks)
        else {
            return Err(unstated_length(request, soundtracks.len()));
        };
        let rate = f64::from(track.sample_rate);
        let start_sample = start_offset(*start_seconds, rate);
        if start_sample >= track.samples {
            return Err(reference(
                *index,
                "start_time_seconds lies past the end of the audio track",
            ));
        }
        let seconds = (track.samples - start_sample) as f64 / rate;
        frame_count(seconds, self.max_seconds)
            .map(|frames| (seconds, frames))
            .map_err(|message| {
                reference(
                    *index,
                    format!("the audio track sets the duration, but {message}"),
                )
            })
    }

    /// The generated resolution: the one the request names, or the one the first keyframe sets through
    /// the resolution rule, which must be a resolution the deployment serves.
    fn target_resolution(
        &self,
        task: VideoTask,
        request: &VideoSpec,
        media: &[MediaMetadata],
    ) -> Result<Resolution, InputError> {
        let resolution = match self.named_resolution(task, request.size)? {
            Some(size) => size,
            None => {
                // `fl2va` without a size: the first keyframe sets the resolution by the resolution rule,
                // which must be one the deployment serves.
                let Some(MediaMetadata::Image(first)) = media.first() else {
                    return Err(reference(0, "the first keyframe is not an image"));
                };
                RESOLUTION_RULE
                    .resolution(f64::from(first.width), f64::from(first.height))
                    .map_err(|error| {
                        reference(
                            0,
                            format!("the first keyframe sets the resolution, but its {error}"),
                        )
                    })?
            }
        };
        if !self
            .denoiser
            .resolutions
            .iter()
            .any(|served| served.resolution == resolution)
        {
            return Err(InputError::invalid(
                SIZE,
                format!(
                    "resolves to {}x{}, which this deployment does not serve",
                    resolution.width, resolution.height
                ),
            ));
        }
        Ok(resolution)
    }

    /// Prepares a reference that is not a keyframe, for a generation of `frames` frames.
    fn prepare_reference(
        &self,
        index: usize,
        reference_: &Reference,
        media: &MediaMetadata,
        frames: u32,
    ) -> Result<PreparedCondition, InputError> {
        let reject = |message: String| reference(index, message);
        let prepared = |preparation, vision, audio_rows| PreparedCondition {
            index,
            preparation,
            vision,
            audio_rows,
        };
        match media {
            MediaMetadata::Image(image) => {
                let size = reference_image_size(image.width, image.height, &self.sizing)
                    .map_err(reject)?;
                let grid = self
                    .vision
                    .image_grid(size.height, size.width)
                    .map_err(|error| reject(error.to_string()))?;
                let seen = Vision::Image {
                    grid,
                    tokens: self.vision.block_tokens(grid),
                };
                Ok(prepared(Preparation::Image(size), Some(seen), 0))
            }
            MediaMetadata::Audio(audio) => {
                let clip = audio_clip(audio, 0.0, frames).map_err(reject)?;
                Ok(prepared(Preparation::Audio(clip), None, clip.rows()))
            }
            MediaMetadata::Video(video) => {
                let start = reference_.start_time_seconds.unwrap_or(0.0);
                let (clip, seen) =
                    video_reference(video, start, frames, &self.sizing, &self.vision)
                        .map_err(reject)?;
                let audio_rows = clip.soundtrack.map_or(0, |track| track.rows());
                Ok(prepared(Preparation::Video(clip), Some(seen), audio_rows))
            }
        }
    }

    /// Resolves what a request generates and prepares every condition from the probed media.
    ///
    /// `media` holds the probed facts of each reference, in request order. The caller applies
    /// [`Self::check_request`] first, which needs no media and so runs before it is fetched.
    ///
    /// # Errors
    ///
    /// Refuses the first public parameter at fault, and fails internally when `media` and the
    /// references differ in length.
    pub fn prepare(
        &self,
        request: &VideoSpec,
        media: &[MediaMetadata],
    ) -> Result<Generation, InputError> {
        let references = &request.references;
        if media.len() != references.len() {
            return Err(InputError::Internal(format!(
                "{} references were prepared with {} probed media",
                references.len(),
                media.len()
            )));
        }
        let task = task(request);

        let mut soundtracks = Vec::new();
        for (index, (reference_, facts)) in references.iter().zip(media).enumerate() {
            check_media(index, reference_, facts)?;
            if let Some(track) = soundtrack(reference_, facts) {
                soundtracks.push((index, track, reference_.start_time_seconds.unwrap_or(0.0)));
            }
        }
        let (duration_seconds, frames) = self.resolve_frames(request, &soundtracks)?;
        let resolution = self.target_resolution(task, request, media)?;

        let mut conditions = Vec::with_capacity(references.len());
        let mut keyframes = 0;
        for (index, (reference_, facts)) in references.iter().zip(media).enumerate() {
            let condition = match (reference_.frame_index, facts) {
                (Some(frame_index), MediaMetadata::Image(image)) => {
                    let role = if frame_index == 0 {
                        ConditionRole::FirstFrame
                    } else {
                        ConditionRole::LastFrame
                    };
                    let presented = task == VideoTask::FirstLastToVideoAudio;
                    keyframes += 1;
                    PreparedCondition::keyframe(
                        index,
                        role,
                        image,
                        resolution,
                        keyframes - 1,
                        presented,
                        &self.vision,
                    )
                    .map_err(|message| reference(index, message))?
                }
                (Some(_), _) => return Err(reference(index, "a keyframe must be an image")),
                (None, _) => self.prepare_reference(index, reference_, facts, frames)?,
            };
            conditions.push(condition);
        }
        Ok(Generation {
            task,
            resolution,
            duration_seconds,
            num_frames: frames,
            conditions,
        })
    }
}

#[cfg(test)]
impl H3Processor {
    pub(super) fn from_parts(
        denoiser: DenoiserInfo,
        max_seconds: f64,
        sizing: ReferenceSizing,
        vision: ProcessorConfig,
    ) -> Self {
        let default_resolution = denoiser.resolutions[0].resolution;
        Self {
            denoiser,
            default_resolution,
            max_seconds,
            sizing,
            vision,
        }
    }

    pub(super) fn with_resolutions(mut self, resolutions: Vec<super::ServedResolution>) -> Self {
        self.default_resolution = resolutions[0].resolution;
        self.denoiser.resolutions = resolutions;
        self
    }

    pub(super) fn with_max_seconds(mut self, max_seconds: f64) -> Self {
        self.max_seconds = max_seconds;
        self
    }

    pub(super) fn with_references(mut self, references: super::ReferenceLimits) -> Self {
        self.denoiser.references = references;
        self
    }

    pub(super) fn with_tasks(mut self, tasks: Vec<VideoTask>) -> Self {
        self.denoiser.tasks = tasks;
        self
    }
}

impl H3Processor {
    /// Validates all request options and media-free rules.
    pub fn check(&self, request: &VideoSpec) -> Result<(), InputError> {
        self.check_options(request)?;
        self.check_request(request)
    }

    /// Processes `request` using any [`Vocabulary`] implementation.
    pub fn process_with(
        &self,
        request: &VideoSpec,
        media: &[MediaMetadata],
        vocabulary: &dyn Vocabulary,
    ) -> Result<VideoInput, InputError> {
        self.check_options(request)?;
        let generation = self.prepare(request, media)?;

        let packing = self.denoiser.condition_packing;
        let condition_rows = generation.condition_rows(&packing);
        if condition_rows > packing.capacity {
            return Err(InputError::Capacity {
                param: REFERENCES.to_owned(),
                rows: condition_rows,
                capacity: packing.capacity,
            });
        }

        let prompt = present(vocabulary, &generation, &request.prompt)?;
        let conditions = generation
            .conditions
            .iter()
            .map(|condition| condition.describe(generation.resolution))
            .collect();

        Ok(VideoInput {
            size: Resolution {
                width: generation.resolution.width,
                height: generation.resolution.height,
            },
            num_frames: generation.num_frames,
            fps: FPS,
            seed: request.seed,
            prompt_token_ids: prompt.token_ids,
            vision_spans: prompt.vision_spans,
            conditions,
            // One decode unit per clip of the frame rule.
            video_units: FRAMES.units(generation.num_frames),
            condition_rows,
        })
    }

    /// Capabilities JSON value advertised for this deployment.
    pub fn capabilities_value(&self) -> Value {
        let limits = &self.denoiser.references;
        let task_references: serde_json::Map<String, Value> = self
            .denoiser
            .tasks
            .iter()
            .map(|task| {
                let rules = match task {
                    VideoTask::TextToVideoAudio => json!({"input_references": []}),
                    VideoTask::FirstLastToVideoAudio => json!({
                        "keyframe_frame_indices": KEYFRAME_ANCHORS,
                    }),
                    VideoTask::ReferenceToVideoAudio => json!({
                        "max_images": limits.images,
                        "max_videos": limits.videos,
                        "max_audios": limits.audios,
                        "max_references": limits.total,
                        "keyframe_frame_indices": std::iter::once(&[][..])
                            .chain(KEYFRAME_ANCHORS)
                            .collect::<Vec<&[i64]>>(),
                        "reference_image_short_edge": self.sizing.image_short_edge,
                        "enlarge_references": self.sizing.enlarge,
                    }),
                };
                (task.as_str().to_owned(), rules)
            })
            .collect();
        json!({
            "tasks": self.denoiser.tasks.iter().map(|task| task.as_str()).collect::<Vec<_>>(),
            "task_references": task_references,
            "sizes": self.served_sizes(),
            "resolution_rule": {
                "short_edge": RESOLUTION_RULE.short_edge,
                "multiple": RESOLUTION_RULE.multiple,
                "max_pixels": RESOLUTION_RULE.max_pixels,
            },
            "fps": FPS,
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "frames": FRAMES,
            "min_seconds": MIN_SECONDS,
            "max_seconds": self.max_seconds,
            "model_max_seconds": MAX_SECONDS,
            "num_inference_steps": self.denoiser.denoise_steps(),
            "schedule": {
                "flow_shift": self.denoiser.video_shift,
                "audio_flow_shift": self.denoiser.audio_shift,
            },
        })
    }
}

impl Processor for H3Processor {
    fn open(checkpoint: &Checkpoint) -> SdkResult<Self> {
        let config = crate::config::DenoiserConfig::read(checkpoint)?;
        let resolutions = named_resolutions().map_err(|error| SdkError::new(error.to_string()))?;
        let default_resolution = resolutions
            .first()
            .map(|served| served.resolution)
            .ok_or_else(|| SdkError::new("MiniMax-H3 defines no default resolution"))?;
        let (video_shift, audio_shift) = (
            f64::from(config.schedule.shifts.0),
            f64::from(config.schedule.shifts.1),
        );
        let denoiser = DenoiserInfo {
            tasks: VideoTask::ALL.to_vec(),
            schedule_points: config.schedule.num_steps() as u32 + 1,
            video_shift,
            audio_shift,
            resolutions,
            references: REFERENCE_LIMITS,
            condition_packing: match &config.vsa {
                Some(vsa) => ConditionPacking::tiled(0, vsa.tile_rows, vsa.tile_shape())
                    .unwrap_or_else(|| ConditionPacking::dense(0)),
                None => ConditionPacking::dense(0),
            },
        };
        let mut files = Vec::with_capacity(PROCESSOR_FILES.len());
        for (stage, file) in PROCESSOR_FILES {
            let path = format!("{stage}/{file}");
            let bytes = checkpoint.file(&path)?;
            let text = String::from_utf8(bytes)
                .map_err(|err| SdkError::new(format!("{path}: {err}")))?;
            files.push(text);
        }
        let vision = ProcessorConfig::parse(&files[0], &files[1]).map_err(SdkError::new)?;
        let sizing = ReferenceSizing::from_options(&Map::new(), &denoiser.references)
            .map_err(SdkError::new)?;
        Ok(Self {
            denoiser,
            default_resolution,
            max_seconds: MAX_SECONDS,
            sizing,
            vision,
        })
    }

    fn render(&self, messages: &Messages) -> std::result::Result<SdkPrompt, Refusal> {
        let value: Value = serde_json::from_slice(messages.json())
            .map_err(|error| Refusal::new(format!("invalid MiniMax-H3 request JSON: {error}")))?;
        let prompt = value
            .get("prompt")
            .and_then(Value::as_str)
            .or_else(|| {
                value
                    .get("messages")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.last())
                    .and_then(|msg| msg.get("content"))
                    .and_then(Value::as_str)
            })
            .unwrap_or_default()
            .trim();
        if prompt.is_empty() {
            return Err(Refusal::of("prompt", "prompt must not be empty"));
        }
        Ok(SdkPrompt {
            text: prompt.to_owned(),
            inputs: Vec::new(),
            reasoning: false,
        })
    }

    fn parse(&self, completion: &Completion) -> SdkResult<Vec<u8>> {
        serde_json::to_vec(&json!({ "content": completion.text() })).map_err(SdkError::from)
    }

    /// The MP4 of a generated video: its frames, a count of the frame rule, encoded as one
    /// H.264 unit at [`FPS`], and its stereo soundtrack encoded as AAC at
    /// [`AUDIO_SAMPLE_RATE`], multiplexed into one file. Every MiniMax-H3 output has a
    /// soundtrack.
    fn mux(&self, decoded: &Decoded) -> SdkResult<Container> {
        let Decoded {
            width,
            height,
            frames,
            rgb,
            pcm,
        } = decoded;

        if !FRAMES.is_legal(*frames) {
            return Err(SdkError::new(format!(
                "MiniMax-H3 generates a count of frames of the rule 17n + 5, not {frames}"
            )));
        }
        let raster = [*frames, *height, *width, 3]
            .into_iter()
            .try_fold(1_usize, |bytes, extent| bytes.checked_mul(extent as usize));
        if raster != Some(rgb.len()) {
            return Err(SdkError::new(format!(
                "{frames} frames of {width}x{height} RGB are not {} bytes",
                rgb.len()
            )));
        }
        // A stereo sample is two 16-bit values.
        if pcm.is_empty() || pcm.len() % 4 != 0 {
            return Err(SdkError::new(format!(
                "a MiniMax-H3 soundtrack is whole stereo 16-bit samples, not {} bytes",
                pcm.len()
            )));
        }

        let video = evoserve::media::encode_video(rgb, *width, *height, *frames, FPS)?;
        let audio = evoserve::media::encode_audio(pcm, AUDIO_SAMPLE_RATE)?;
        let bytes = evoserve::media::mux_mp4(&[video], &audio, FPS, AUDIO_SAMPLE_RATE)?;
        Ok(Container {
            content_type: "video/mp4".to_owned(),
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::super::prompt::tests::CharacterTokenizer;
    use super::super::video::{ImageMetadata, Length, Reference, ReferenceKind};
    use super::super::{
        ConditionPacking, DescriptionError, ReferenceLimits, ServedResolution, vectors,
    };
    use super::*;

    /// A base denoiser serving `tasks` at 768p 16:9 and 9:16, on a 9-point schedule.
    fn description(tasks: &[VideoTask]) -> DenoiserInfo {
        DenoiserInfo {
            tasks: tasks.to_vec(),
            schedule_points: 9,
            video_shift: 12.0,
            audio_shift: 3.0,
            resolutions: vec![
                ServedResolution {
                    short_edge: 768,
                    aspect_ratio: "16:9".to_owned(),
                    resolution: Resolution {
                        width: 1344,
                        height: 768,
                    },
                },
                ServedResolution {
                    short_edge: 768,
                    aspect_ratio: "9:16".to_owned(),
                    resolution: Resolution {
                        width: 768,
                        height: 1344,
                    },
                },
            ],
            references: ReferenceLimits::default(),
            condition_packing: ConditionPacking::dense(0),
        }
    }

    /// The processor of a deployment of [`description`] serving `tasks` for at most
    /// `max_seconds`.
    fn processor(tasks: &[VideoTask], max_seconds: f64) -> Result<H3Processor, String> {
        let description = description(tasks).encode();
        // The conditioner's two processor files, as the checkpoint publishes them.
        let vectors = vectors();
        let vision = &vectors["vision"];
        let file = |kind: &str| {
            json!({
                "patch_size": vision["patch_size"],
                "temporal_patch_size": vision["temporal_patch_size"],
                "merge_size": vision["merge_size"],
                "size": {
                    "shortest_edge": vision[format!("{kind}_min_pixels")],
                    "longest_edge": vision[format!("{kind}_max_pixels")],
                },
            })
            .to_string()
        };
        H3Processor::bind_parts(
            &description,
            max_seconds,
            &Map::new(),
            &[file("image"), file("video")],
        )
    }

    fn spec(size: Option<(u32, u32)>, length: Option<Length>) -> VideoSpec {
        VideoSpec {
            prompt: "a river".to_owned(),
            negative_prompt: None,
            size: size.map(|(width, height)| Resolution { width, height }),
            length,
            fps: None,
            seed: 7,
            num_inference_steps: None,
            guidance_scale: None,
            references: Vec::new(),
            extra_params_json: Vec::new(),
        }
    }

    fn refused(result: Result<(), InputError>) -> String {
        match result {
            Err(InputError::Invalid { param, .. }) => param,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// A duration aligns up to the frame rule, a size selects its served resolution, and the seed is
    /// the request's; the prompt is the conditioner prompt's tokens.
    #[test]
    fn a_text_request_resolves_its_served_resolution_and_aligned_frames() {
        let processor = processor(&[VideoTask::TextToVideoAudio], 15.0).unwrap();
        let request = spec(Some((768, 1344)), Some(Length::Seconds(5.0)));
        processor.check(&request).unwrap();
        let input = processor
            .process_with(&request, &[], &CharacterTokenizer)
            .unwrap();
        assert_eq!((input.size.width, input.size.height), (768, 1344));
        assert_eq!(input.num_frames, 124, "5 s at 24 fps aligns up to 17n + 5");
        assert_eq!(input.fps, 24);
        assert_eq!(input.seed, 7);
        assert_eq!(input.video_units, FRAMES.units(124));
        assert!(input.conditions.is_empty());
        assert!(!input.prompt_token_ids.is_empty());
        assert!(input.vision_spans.is_empty());

        let frames = spec(None, Some(Length::Frames(124)));
        assert_eq!(
            processor
                .process_with(&frames, &[], &CharacterTokenizer)
                .unwrap()
                .num_frames,
            124,
            "a legal frame count is the count generated"
        );
    }

    /// What the model does not serve is refused by the parameter at fault, before any media is
    /// fetched.
    #[test]
    fn unserved_requests_are_refused_by_parameter() {
        let processor = processor(&[VideoTask::TextToVideoAudio], 15.0).unwrap();
        let seconds = Some(Length::Seconds(5.0));
        assert_eq!(
            refused(processor.check(&spec(Some((1000, 1000)), seconds))),
            "size"
        );
        assert_eq!(
            refused(processor.check(&spec(None, Some(Length::Frames(100))))),
            "num_frames"
        );
        let mut fps = spec(None, seconds);
        fps.fps = Some(30);
        assert_eq!(refused(processor.check(&fps)), "fps");
        let mut guided = spec(None, seconds);
        guided.guidance_scale = Some(5.0);
        assert_eq!(refused(processor.check(&guided)), "guidance_scale");

        // Keyframes alone are `fl2va`, which this text-to-video deployment does not serve.
        let mut keyframed = spec(None, seconds);
        keyframed.references.push(Reference {
            kind: ReferenceKind::Image,
            frame_index: Some(0),
            start_time_seconds: None,
        });
        assert_eq!(refused(processor.check(&keyframed)), "input_references");
    }

    /// A request whose conditions take more denoiser rows than the deployment serves is refused
    /// with the rows and the capacity, for the daemon to name its option.
    #[test]
    fn conditions_beyond_the_capacity_are_refused_as_such() {
        let processor = processor(&[VideoTask::FirstLastToVideoAudio], 15.0).unwrap();
        let mut keyframed = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
        keyframed.references.push(Reference {
            kind: ReferenceKind::Image,
            frame_index: Some(0),
            start_time_seconds: None,
        });
        let keyframe = [MediaMetadata::Image(ImageMetadata {
            width: 1344,
            height: 768,
        })];
        processor.check(&keyframed).unwrap();
        let refused = processor
            .process_with(&keyframed, &keyframe, &CharacterTokenizer)
            .unwrap_err();
        assert_eq!(
            refused,
            InputError::Capacity {
                param: "input_references".to_owned(),
                rows: 42 * 24,
                capacity: 0,
            }
        );
    }

    /// A deployment's longest output must lie within the model's own bounds.
    #[test]
    fn a_deployment_beyond_the_models_duration_is_refused() {
        assert!(processor(&[VideoTask::TextToVideoAudio], MAX_SECONDS + 1.0).is_err());
        assert!(processor(&[VideoTask::TextToVideoAudio], MIN_SECONDS - 1.0).is_err());
    }

    /// A description round-trips through its encoding; one that names a task the family does
    /// not have, or prepared no resolution, is refused.
    #[test]
    fn a_denoiser_description_round_trips_and_is_validated() {
        let described = description(&[VideoTask::TextToVideoAudio]);
        assert_eq!(
            DenoiserInfo::decode(&described.encode()),
            Ok(described.clone())
        );
        assert_eq!(described.denoise_steps(), 8);

        let mut message: super::super::wire::VideoDenoiser =
            prost::Message::decode(described.encode().as_slice()).unwrap();
        message.tasks = vec!["t3va".to_owned()];
        assert_eq!(
            DenoiserInfo::decode(&prost::Message::encode_to_vec(&message)),
            Err(DescriptionError::Task("t3va".to_owned()))
        );

        let bare = DenoiserInfo {
            resolutions: Vec::new(),
            ..described
        };
        assert!(matches!(
            DenoiserInfo::decode(&bare.encode()),
            Err(DescriptionError::Invalid(_))
        ));
    }

    /// The base's media codec as a test plays it at its process boundary (the FFmpeg child):
    /// each encoded stream names what it was given, and the container names the streams and the
    /// rates it was given, so a test reads what the processor asked of the codec.
    struct Codec;

    impl evoserve::objects::MediaObject for Codec {
        fn decode_image(&self, _bytes: &[u8]) -> SdkResult<(u32, u32, Vec<u8>)> {
            Err(SdkError::new("muxing decodes no image"))
        }

        fn probe(&self, _kind: &str, _bytes: &[u8]) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("muxing probes nothing"))
        }

        fn resize_image(
            &self,
            _rgb: &[u8],
            _src: (u32, u32),
            _resized: (u32, u32),
            _crop: (u32, u32, u32, u32),
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("muxing resizes nothing"))
        }

        fn decode_video(
            &self,
            _bytes: &[u8],
            _fps: u32,
            _width: u32,
            _height: u32,
            _start_frame: u32,
            _frames: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("muxing decodes no video"))
        }

        fn decode_audio(
            &self,
            _bytes: &[u8],
            _native_rate: u32,
            _target_rate: u32,
            _start_sample: u64,
            _source_samples: u64,
            _samples: u64,
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("muxing decodes no audio"))
        }

        fn encode_video(
            &self,
            rgb: &[u8],
            width: u32,
            height: u32,
            frames: u32,
            fps: u32,
        ) -> SdkResult<Vec<u8>> {
            Ok(format!("h264 {width}x{height} {frames}@{fps} {}", rgb.len()).into_bytes())
        }

        fn encode_audio(&self, pcm: &[u8], sample_rate: u32) -> SdkResult<Vec<u8>> {
            Ok(format!("aac {}@{sample_rate}", pcm.len() / 4).into_bytes())
        }

        fn mux_mp4(
            &self,
            units: &[Vec<u8>],
            audio: &[u8],
            frame_rate: u32,
            audio_rate: u32,
        ) -> SdkResult<Vec<u8>> {
            let units: Vec<String> = units
                .iter()
                .map(|unit| String::from_utf8_lossy(unit).into_owned())
                .collect();
            let audio = String::from_utf8_lossy(audio);
            Ok(format!(
                "mp4 [{}] [{audio}] {frame_rate}/{audio_rate}",
                units.join(",")
            )
            .into_bytes())
        }
    }

    /// Serves [`Codec`] as the base's `Media` object on the test thread.
    struct Media;

    impl evoserve::base::test_objects::Dispatcher for Media {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use evoserve::interface::Interface;
            assert_eq!(interface, "Media");
            let mut codec: Box<dyn evoserve::objects::MediaObject> = Box::new(Codec);
            <dyn evoserve::objects::MediaObject as Interface>::dispatch(&mut *codec, method, input)
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            assert_eq!(interface, "Media");
            Ok(1)
        }
    }

    /// `decoded` muxed by a deployment's processor through the codec on the test thread.
    fn muxed(decoded: &Decoded) -> SdkResult<Container> {
        let processor = processor(&[VideoTask::TextToVideoAudio], 5.0).unwrap();
        evoserve::base::test_objects::scope(Box::new(Media), || processor.mux(decoded)).1
    }

    /// A generated video's container is one MP4 of its frames, encoded whole at 24 fps, and its
    /// stereo soundtrack at 32 kHz; frames off the frame rule, a raster that is not the frames'
    /// RGB, and a missing or partial soundtrack are refused before anything is encoded.
    #[test]
    fn a_generated_video_is_muxed_with_its_soundtrack_at_the_rates_the_model_generates() {
        let (width, height, frames) = (64_u32, 32_u32, 124_u32);
        let samples = 5 * AUDIO_SAMPLE_RATE as usize;
        let decoded = Decoded {
            width,
            height,
            frames,
            rgb: vec![7; (width * height * frames * 3) as usize],
            pcm: vec![1; samples * 4],
        };
        let container = muxed(&decoded).unwrap();
        assert_eq!(container.content_type, "video/mp4");
        assert_eq!(
            String::from_utf8(container.bytes).unwrap(),
            format!(
                "mp4 [h264 64x32 124@24 {}] [aac {samples}@32000] 24/32000",
                decoded.rgb.len()
            )
        );

        let off_rule = Decoded {
            frames: 123,
            rgb: vec![7; (width * height * 123 * 3) as usize],
            ..decoded.clone()
        };
        let short_raster = Decoded {
            rgb: vec![7; decoded.rgb.len() - 3],
            ..decoded.clone()
        };
        let silent = Decoded {
            pcm: Vec::new(),
            ..decoded.clone()
        };
        let partial_sample = Decoded {
            pcm: vec![1; 6],
            ..decoded
        };
        for refused in [off_rule, short_raster, silent, partial_sample] {
            assert!(muxed(&refused).is_err(), "{} frames muxed", refused.frames);
        }
    }
}
