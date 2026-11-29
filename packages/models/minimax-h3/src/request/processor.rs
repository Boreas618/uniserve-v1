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
    Completion, Decoded, Messages, Muxing, Processor, Prompt as SdkPrompt, Refusal, Served, Video,
};
use evoserve::request::{
    AudioDecode, Capacity, Condition as RecordCondition, Decode, Media, Role, Span, Vision as Seen,
};
use evoserve::{Error as SdkError, Result as SdkResult};

use super::{Vocabulary, VocabularyError};
use super::prompt::present;
use super::rules::{
    Generation, KEYFRAME_ANCHORS, PROMPT, Preparation, PreparedCondition, REFERENCES,
    ReferenceSizing, SIZE, Vision, VisualRows, audio_clip, check_media, check_references,
    condition_tiles, frame_count, is_keyframe, reference, reference_image_size, soundtrack,
    start_offset, task, unstated_length, video_reference,
};
use super::video::{
    AudioClip, AudioMetadata, ConditionInput, ConditionMedia, ConditionRole, FrameRate,
    ImageMetadata, InputError, Length, MediaMetadata, Reference, ReferenceKind, Resolution,
    VideoInput, VideoMetadata, VideoSpec,
};
use super::{
    AUDIO_SAMPLE_RATE, ConditionPacking, DenoiserInfo, FPS, FRAMES, MAX_SECONDS, MIN_SECONDS,
    PROCESSOR_FILES, REFERENCE_LIMITS, RESOLUTION_RULE, VideoTask, named_resolutions, patch_rows,
};

/// A deployment's MiniMax-H3 processor: what its placed denoiser serves and how it sizes
/// references.
#[derive(Clone)]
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
    /// The deployment's longest prompt capacity, in prompt rows (the request's text and its
    /// references' vision tokens); `None` until a deployment binds the processor
    /// ([`H3Processor::deployed`]).
    prompt_capacity: Option<u32>,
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
            prompt_capacity: None,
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

impl H3Processor {
    /// The processor bound to what the deployment `served` serves: the sizes it prepared (a
    /// subset of the resolutions MiniMax-H3 generates, the first a request's that names none),
    /// its longest output, its longest prompt capacity, the condition rows one request may take,
    /// the tasks of the networks it places (of those the checkpoint presents, the ones
    /// `served.blocks` names) and the reference sizing its processor options state
    /// (`served.options`, `mm_processor_kwargs`), which an option the processor does not take
    /// refuses.
    ///
    /// When the deployment states no condition capacity, a request may take the rows of two
    /// keyframes at the largest resolution it serves: every `fl2va` request fits.
    fn deployed(&self, served: &Served) -> Result<Self, InputError> {
        let mut deployed = self.clone();
        let options: Map<String, Value> = match served.options.is_empty() {
            true => Map::new(),
            false => serde_json::from_slice(&served.options).map_err(|error| {
                InputError::Internal(format!("invalid mm_processor_kwargs: {error}"))
            })?,
        };
        deployed.sizing = ReferenceSizing::from_options(&options, &self.denoiser.references)
            .map_err(|message| {
                InputError::Internal(format!("invalid mm_processor_kwargs: {message}"))
            })?;
        if !served.sizes.is_empty() {
            deployed.denoiser.resolutions = served
                .sizes
                .iter()
                .map(|&(width, height)| {
                    let size = Resolution { width, height };
                    self.denoiser
                        .resolutions
                        .iter()
                        .find(|served| served.resolution == size)
                        .cloned()
                        .ok_or_else(|| {
                            InputError::Internal(format!(
                                "the deployment serves {width}x{height}, which MiniMax-H3 does \
                                 not generate"
                            ))
                        })
                })
                .collect::<Result<_, _>>()?;
            deployed.default_resolution = Resolution {
                width: served.sizes[0].0,
                height: served.sizes[0].1,
            };
        }

        let max_seconds = served.max_seconds.unwrap_or(MAX_SECONDS);
        if !(MIN_SECONDS..=MAX_SECONDS).contains(&max_seconds) {
            return Err(InputError::Internal(format!(
                "`video_config.max_seconds` must lie in [{MIN_SECONDS}, {MAX_SECONDS}] for \
                 MiniMax-H3, got {max_seconds}"
            )));
        }
        deployed.max_seconds = max_seconds;

        let packing = &mut deployed.denoiser.condition_packing;
        packing.capacity = match served.max_condition_rows {
            Some(rows) => rows,
            None => {
                let largest = deployed
                    .denoiser
                    .resolutions
                    .iter()
                    .map(|served| patch_rows(served.resolution))
                    .max()
                    .unwrap_or(0);
                let keyframe = condition_tiles(0, VisualRows::Patches(largest), packing);
                2 * keyframe * packing.tile_rows.get()
            }
        };

        // A deployment serves the tasks of the networks it places: a release that presents both
        // networks serves references only where its `transformer_ref` block is placed.
        deployed
            .denoiser
            .tasks
            .retain(|task| served.blocks.iter().any(|block| block == task.network()));
        deployed.prompt_capacity = served.text_capacities.iter().copied().max();
        Ok(deployed)
    }

    /// The record of a lowered request: what it generates, its prompt and conditions, and the
    /// capacities the deployment `served` computes it in: the smallest of its prompt capacities
    /// that holds the prompt (the prompt's own length when it states none), the smallest
    /// condition-row rung that holds its conditions ([`ConditionPacking::rung`]), the
    /// deployment's condition capacity and the frames of its longest output.
    fn record(&self, input: VideoInput, served: &Served) -> Media {
        let rung = self.denoiser.condition_packing.rung(input.condition_rows);
        self.record_in(input, served, rung)
    }

    /// The record of a lowered request computed in the condition-row rung `rung`, which holds its
    /// conditions ([`Self::record`]).
    fn record_in(&self, input: VideoInput, served: &Served, rung: u32) -> Media {
        let prompt = u32::try_from(input.prompt_token_ids.len()).unwrap_or(u32::MAX);
        let text_rows = served
            .text_capacities
            .iter()
            .copied()
            .filter(|capacity| *capacity >= prompt)
            .min()
            .unwrap_or(prompt);
        let max_frames = frame_count(self.max_seconds, self.max_seconds).unwrap_or(input.num_frames);

        Media {
            width: input.size.width,
            height: input.size.height,
            frames: input.num_frames,
            fps: input.fps,
            seed: input.seed,
            steps: self.denoiser.denoise_steps(),
            units: input.video_units,
            prompt: input.prompt_token_ids,
            vision_spans: input
                .vision_spans
                .iter()
                .map(|&(first, rows)| Span { first, rows })
                .collect(),
            conditions: input
                .conditions
                .into_iter()
                .map(|condition| self.condition(condition))
                .collect(),
            condition_rows: input.condition_rows,
            capacity: Capacity {
                text_rows,
                condition_rows: rung,
                max_condition_rows: self.denoiser.condition_packing.capacity,
                max_frames,
            },
        }
    }

    /// A prepared condition as its record states it: its role, the extents its pixels and
    /// soundtrack are read at, how the base decodes its container, and what the conditioner
    /// reads of it.
    fn condition(&self, condition: ConditionInput) -> RecordCondition {
        let role = match condition.role {
            ConditionRole::FirstFrame => Role::FirstFrame,
            ConditionRole::LastFrame => Role::LastFrame,
            ConditionRole::Reference => Role::Reference,
        };
        let (frames, raster) = condition.media.pixels().unwrap_or((
            0,
            Resolution {
                width: 0,
                height: 0,
            },
        ));
        let audio_samples = condition
            .media
            .audio()
            .map_or(0, |clip| u32::try_from(clip.samples).unwrap_or(u32::MAX));
        let decode = match condition.media {
            ConditionMedia::Image(fit) => Decode::Image {
                resized: (fit.resized.width, fit.resized.height),
                crop: (fit.left, fit.top, fit.size.width, fit.size.height),
            },
            ConditionMedia::Video { clip, soundtrack } => Decode::Video {
                fps: FPS,
                width: clip.resolution.width,
                height: clip.resolution.height,
                start_frame: clip.start_frame,
                frames: clip.frames,
                soundtrack: soundtrack.map(audio_decode),
            },
            ConditionMedia::Audio(clip) => Decode::Audio(audio_decode(clip)),
        };
        let patch = self.vision.patch_size;
        let vision = condition.vision.map(|vision| Seen {
            grid: [vision.grid.t, vision.grid.h, vision.grid.w],
            width: vision.grid.w * patch,
            height: vision.grid.h * patch,
            frames: vision.frame_indices,
        });

        RecordCondition {
            role,
            frames,
            height: raster.height,
            width: raster.width,
            audio_samples,
            decode,
            vision,
        }
    }
}

/// How the base decodes a prepared soundtrack: resampled to the model's sample rate.
fn audio_decode(clip: AudioClip) -> AudioDecode {
    AudioDecode {
        native_rate: clip.sample_rate,
        target_rate: AUDIO_SAMPLE_RATE,
        start_sample: clip.start_sample,
        source_samples: clip.source_samples,
        samples: clip.samples,
    }
}

/// The request rules' form of a video request the base parsed.
fn spec_of(video: &Video) -> VideoSpec {
    let length = match (video.seconds, video.num_frames) {
        (Some(seconds), _) => Some(Length::Seconds(seconds)),
        (None, Some(frames)) => Some(Length::Frames(frames)),
        (None, None) => None,
    };
    VideoSpec {
        prompt: video.prompt.clone(),
        negative_prompt: video.negative_prompt.clone(),
        size: video.size.map(|(width, height)| Resolution { width, height }),
        length,
        fps: video.fps,
        seed: video.seed,
        num_inference_steps: video.num_inference_steps,
        guidance_scale: video.guidance_scale,
        references: video
            .references
            .iter()
            .map(|reference_| Reference {
                kind: match reference_.kind {
                    evoserve::processor::ReferenceKind::Image => ReferenceKind::Image,
                    evoserve::processor::ReferenceKind::Video => ReferenceKind::Video,
                    evoserve::processor::ReferenceKind::Audio => ReferenceKind::Audio,
                },
                frame_index: reference_.frame_index,
                start_time_seconds: reference_.start_time_seconds,
            })
            .collect(),
        extra_params_json: video.extra_params.clone(),
    }
}

/// The facts of reference `index`, which the base's media object probes from its container
/// (`evoserve::media::probe`): an image's displayed size, a video's raster, frame rate, frames
/// and soundtrack, an audio track's rate and samples.
fn probed(
    index: usize,
    reference_: &evoserve::processor::Reference,
) -> Result<MediaMetadata, InputError> {
    let kind = match reference_.kind {
        evoserve::processor::ReferenceKind::Image => "image",
        evoserve::processor::ReferenceKind::Video => "video",
        evoserve::processor::ReferenceKind::Audio => "audio",
    };
    let unreadable = |error: String| reference(index, format!("the {kind} cannot be read: {error}"));
    let bytes = evoserve::media::probe(kind, &reference_.bytes)
        .map_err(|error| unreadable(error.to_string()))?;
    let facts: Value = serde_json::from_slice(&bytes).map_err(|error| unreadable(error.to_string()))?;
    media_facts(&facts).map_err(unreadable)
}

/// The facts a probe states (`MediaObject::probe`'s JSON) as the request rules read them.
fn media_facts(facts: &Value) -> Result<MediaMetadata, String> {
    let number = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("the probe states no `{key}`"))
    };
    let narrow = |value: u64, key: &str| {
        u32::try_from(value).map_err(|_| format!("the probe's `{key}` is too large"))
    };
    let track = |value: &Value| -> Result<AudioMetadata, String> {
        Ok(AudioMetadata {
            sample_rate: narrow(number(value, "sample_rate")?, "sample_rate")?,
            samples: number(value, "samples")?,
        })
    };

    match facts.get("kind").and_then(Value::as_str) {
        Some("image") => Ok(MediaMetadata::Image(ImageMetadata {
            width: narrow(number(facts, "width")?, "width")?,
            height: narrow(number(facts, "height")?, "height")?,
        })),
        Some("audio") => Ok(MediaMetadata::Audio(track(facts)?)),
        Some("video") => {
            let rate = facts
                .get("frame_rate")
                .filter(|rate| !rate.is_null())
                .ok_or("the video states no frame rate")?;
            let soundtrack = match facts.get("soundtrack") {
                Some(track_facts) if !track_facts.is_null() => Some(track(track_facts)?),
                _ => None,
            };
            Ok(MediaMetadata::Video(VideoMetadata {
                display_width: number(facts, "display_width")?,
                display_height: number(facts, "display_height")?,
                width: narrow(number(facts, "width")?, "width")?,
                height: narrow(number(facts, "height")?, "height")?,
                frame_rate: FrameRate {
                    numerator: narrow(number(rate, "numerator")?, "numerator")?,
                    denominator: narrow(number(rate, "denominator")?, "denominator")?,
                },
                frames: number(facts, "frames")?,
                soundtrack,
            }))
        }
        other => Err(format!("the probe states the kind {other:?}")),
    }
}

/// The refusal a client reads of a request the rules refuse.
fn refusal(error: InputError) -> Refusal {
    match error {
        InputError::Invalid { param, message } => Refusal::of(param, message),
        InputError::Capacity { ref param, .. } | InputError::PromptCapacity { ref param, .. } => {
            Refusal::of(param.clone(), error.to_string())
        }
        InputError::Internal(message) => Refusal::new(message),
    }
}

/// The checkpoint tokenizer's vocabulary, which the base lends the processor as a service
/// (`evoserve::base::vocabulary_encode`).
struct BaseVocabulary;

impl Vocabulary for BaseVocabulary {
    fn token_id(&self, token: &str) -> Option<u32> {
        evoserve::base::vocabulary_token_id(token)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, VocabularyError> {
        evoserve::base::vocabulary_encode(text).map_err(|error| VocabularyError(error.to_string()))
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
            prompt_capacity: None,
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

        // The prompt's rows are the request's text and every vision block of its references:
        // the deployment computes it in a prompt capacity that holds them all.
        let prompt = present(vocabulary, &generation, &request.prompt)?;
        let rows = u32::try_from(prompt.token_ids.len()).unwrap_or(u32::MAX);
        if let Some(capacity) = self.prompt_capacity
            && rows > capacity
        {
            let param = match prompt.vision_spans.is_empty() {
                true => PROMPT,
                false => REFERENCES,
            };
            return Err(InputError::PromptCapacity {
                param: param.to_owned(),
                rows,
                capacity,
            });
        }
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

    /// The requests the base's profile run computes, lowered: at each size it serves, a request
    /// of its longest length for each task it serves, then the same requests at every shorter
    /// length the frame rule admits (each length sets the denoiser's sequence extents, which
    /// select kernels of their own). A `t2va` request states its prompt alone; an
    /// `fl2va` request both keyframes, images of the size; a `ref2va` request its references,
    /// each of the largest facts the rules admit (a video of the longest length with its
    /// soundtrack, an audio track of that length, an image whose short edge is the deployment's
    /// image edge), added a video, an image and an audio reference in turn while the limits, the
    /// condition capacity and the longest prompt capacity admit one more of the kind; a video or
    /// an image they refuse at its largest facts is added at the longest length or the longest
    /// short edge they hold.
    ///
    /// Each request's media are facts alone: what the base's profile run computes the model's
    /// functions over, reading no medium. `vocabulary` tokenizes the requests' prompt.
    pub fn dummy_inputs(&self, vocabulary: &dyn Vocabulary) -> Vec<VideoInput> {
        const PROMPT: &str = "A profile request of the deployment's largest extents.";

        let seconds = self.max_seconds;
        // A reference is kept up to the generated clip, whose longest is the longest length
        // aligned up to the frame rule (124 frames at 5 seconds): the longest video and audio
        // a request can bring last as long as it.
        let frames = u64::from(
            frame_count(seconds, seconds)
                .unwrap_or_else(|_| (seconds * f64::from(FPS)).ceil() as u32),
        );
        // At 48 kHz, the commonest rate of a container's audio, the track's resampling to the
        // model's rate rounds up, as a real track's does (165334 samples of a 124-frame clip):
        // a track at the model's own rate keeps one sample fewer.
        let track = AudioMetadata {
            sample_rate: 48_000,
            samples: (frames * 48_000).div_ceil(u64::from(FPS)),
        };
        let limits = self.denoiser.references;
        let mut inputs = Vec::new();
        for served in &self.denoiser.resolutions {
            let size = served.resolution;
            let lowered = |references: &[(Reference, MediaMetadata)], length: Length| {
                let spec = VideoSpec {
                    prompt: PROMPT.to_owned(),
                    negative_prompt: None,
                    size: Some(size),
                    length: Some(length),
                    fps: None,
                    seed: 0,
                    num_inference_steps: None,
                    guidance_scale: None,
                    references: references
                        .iter()
                        .map(|(reference_, _)| *reference_)
                        .collect(),
                    extra_params_json: Vec::new(),
                };
                let media: Vec<MediaMetadata> =
                    references.iter().map(|(_, facts)| facts.clone()).collect();
                self.check(&spec)
                    .and_then(|()| self.process_with(&spec, &media, vocabulary))
                    .ok()
            };
            let reference_of = |kind, frame_index, facts| {
                (
                    Reference {
                        kind,
                        frame_index,
                        start_time_seconds: None,
                    },
                    facts,
                )
            };
            let image = |short_edge: u32| {
                let (long, short) = (size.width.max(size.height), size.width.min(size.height));
                let long_edge = (u64::from(short_edge) * u64::from(long) / u64::from(short)) as u32;
                let (width, height) = match size.width >= size.height {
                    true => (long_edge, short_edge),
                    false => (short_edge, long_edge),
                };
                MediaMetadata::Image(ImageMetadata { width, height })
            };

            let longest = Length::Seconds(seconds);
            // The references of each task's request at the longest length, which the shorter
            // clips repeat.
            let mut variants: Vec<Vec<(Reference, MediaMetadata)>> = Vec::new();
            if self.denoiser.tasks.contains(&VideoTask::TextToVideoAudio)
                && let Some(input) = lowered(&[], longest)
            {
                inputs.push(input);
                variants.push(Vec::new());
            }
            if self
                .denoiser
                .tasks
                .contains(&VideoTask::FirstLastToVideoAudio)
            {
                let keyframe = |frame_index| {
                    reference_of(
                        ReferenceKind::Image,
                        Some(frame_index),
                        image(size.width.min(size.height)),
                    )
                };
                let keyframes = [keyframe(0), keyframe(-1)];
                if let Some(input) = lowered(&keyframes, longest) {
                    inputs.push(input);
                    variants.push(keyframes.to_vec());
                }
            }
            if self
                .denoiser
                .tasks
                .contains(&VideoTask::ReferenceToVideoAudio)
            {
                // A video reference of `frames` frames at the size, with its soundtrack: the
                // longest length's track, or one as long as a shorter video.
                let video_of = |video_frames: u64| {
                    let soundtrack = match video_frames == frames {
                        true => track,
                        false => AudioMetadata {
                            sample_rate: track.sample_rate,
                            samples: (video_frames * u64::from(track.sample_rate))
                                .div_ceil(u64::from(FPS)),
                        },
                    };
                    MediaMetadata::Video(VideoMetadata {
                        display_width: u64::from(size.width),
                        display_height: u64::from(size.height),
                        width: size.width,
                        height: size.height,
                        frame_rate: FrameRate {
                            numerator: FPS,
                            denominator: 1,
                        },
                        frames: video_frames,
                        soundtrack: Some(soundtrack),
                    })
                };
                // An image reference whose short edge is `steps` of the resolution rule's
                // multiple.
                let image_of =
                    |steps: u64| image((steps as u32).saturating_mul(RESOLUTION_RULE.multiple));
                let mut kinds = vec![
                    (ReferenceKind::Video, video_of(frames), limits.videos),
                    (
                        ReferenceKind::Image,
                        image(limits.image_short_edge),
                        limits.images,
                    ),
                    (
                        ReferenceKind::Audio,
                        MediaMetadata::Audio(track),
                        limits.audios,
                    ),
                ];
                let mut references = Vec::new();
                let mut admitted = None;
                // One more reference of each kind in turn; a kind the limits or the capacity
                // refuse once is not tried again.
                while !kinds.is_empty() && references.len() < limits.total as usize {
                    kinds.retain(|(kind, facts, limit)| {
                        let taken = references
                            .iter()
                            .filter(|(reference_, _): &&(Reference, MediaMetadata)| {
                                reference_.kind == *kind
                            })
                            .count();
                        if taken >= *limit as usize || references.len() >= limits.total as usize {
                            return false;
                        }
                        references.push(reference_of(*kind, None, facts.clone()));
                        let mut result = lowered(&references, longest);
                        // A video or an image of the largest facts the capacities refuse is tried
                        // at the largest they hold (its vision tokens and condition rows grow
                        // with a video's frames and an image's short edge), so the profile
                        // computes a reference of the kind wherever the deployment admits one.
                        // `extent` counts a video's frames or an image's short edge in steps of
                        // the resolution rule's multiple.
                        let scaled: Option<(u64, &dyn Fn(u64) -> MediaMetadata)> = match kind {
                            ReferenceKind::Video => Some((frames, &video_of)),
                            ReferenceKind::Image => Some((
                                u64::from(limits.image_short_edge / RESOLUTION_RULE.multiple),
                                &image_of,
                            )),
                            ReferenceKind::Audio => None,
                        };
                        if let (None, Some((largest_extent, facts_at))) = (&result, scaled) {
                            references.pop();
                            let (mut held, mut refused) = (0, largest_extent);
                            let mut largest_held = None;
                            while held + 1 < refused {
                                let tried = (held + refused) / 2;
                                references.push(reference_of(*kind, None, facts_at(tried)));
                                match lowered(&references, longest) {
                                    Some(input) => {
                                        largest_held = Some((tried, input));
                                        held = tried;
                                    }
                                    None => refused = tried,
                                }
                                references.pop();
                            }
                            let held_facts = match largest_held {
                                Some((extent, input)) => {
                                    result = Some(input);
                                    facts_at(extent)
                                }
                                None => facts.clone(),
                            };
                            references.push(reference_of(*kind, None, held_facts));
                        }
                        match result {
                            Some(input) => {
                                admitted = Some(input);
                                true
                            }
                            // An audio track alone is no `ref2va` request: it is tried again
                            // once a visual reference is admitted.
                            None if *kind == ReferenceKind::Audio && references.len() == 1 => {
                                references.pop();
                                true
                            }
                            None => {
                                references.pop();
                                false
                            }
                        }
                    });
                    if references.is_empty() {
                        break;
                    }
                }
                if let Some(input) = admitted {
                    inputs.push(input);
                    variants.push(references);
                }

                // Each kind's largest admitted single condition alone, whatever references a
                // request brings beside it, so the profile measures the largest condition a
                // request's condition calls compute: a video with its soundtrack, an image, and
                // an audio track beside the smallest image (a `ref2va` request needs a visual
                // reference). A condition the capacities refuse at its largest facts is taken at
                // the largest extent they hold: a video's frames, an image's short edge.
                let smallest_image = reference_of(ReferenceKind::Image, None, image_of(1));
                // The references beside it, its kind, its largest extent and its facts at an
                // extent.
                type Single<'a> = (
                    &'a [(Reference, MediaMetadata)],
                    ReferenceKind,
                    u64,
                    &'a dyn Fn(u64) -> MediaMetadata,
                );
                let singles: [Single<'_>; 3] = [
                    (&[], ReferenceKind::Video, frames, &video_of),
                    (
                        &[],
                        ReferenceKind::Image,
                        u64::from(limits.image_short_edge / RESOLUTION_RULE.multiple),
                        &image_of,
                    ),
                    (
                        std::slice::from_ref(&smallest_image),
                        ReferenceKind::Audio,
                        track.samples,
                        &|samples| {
                            MediaMetadata::Audio(AudioMetadata {
                                sample_rate: track.sample_rate,
                                samples,
                            })
                        },
                    ),
                ];
                for (beside, kind, largest, facts_at) in singles {
                    let limit = match kind {
                        ReferenceKind::Video => limits.videos,
                        ReferenceKind::Image => limits.images,
                        ReferenceKind::Audio => limits.audios,
                    };
                    if limit == 0 || beside.len() >= limits.total as usize {
                        continue;
                    }
                    let alone = |extent: u64| {
                        let mut references = beside.to_vec();
                        references.push(reference_of(kind, None, facts_at(extent)));
                        lowered(&references, longest).map(|input| (references, input))
                    };
                    let mut taken = alone(largest);
                    if taken.is_none() {
                        let (mut held, mut refused) = (0, largest);
                        while held + 1 < refused {
                            let tried = (held + refused) / 2;
                            match alone(tried) {
                                Some(found) => {
                                    taken = Some(found);
                                    held = tried;
                                }
                                None => refused = tried,
                            }
                        }
                    }
                    if let Some((references, input)) = taken {
                        inputs.push(input);
                        variants.push(references);
                    }
                }
            }

            // Every shorter clip the frame rule admits, of each task's request: a clip's length
            // sets the extents of the denoiser's sequence, which select kernels of their own
            // (the sparse attention's tile selection over its tiles), so the profile computes
            // each length once and serving launches no kernel it did not compile.
            let longest_frames = inputs
                .last()
                .map_or(0, |input: &VideoInput| input.num_frames);
            let shorter = (0..)
                .map(|clips| FRAMES.min_frames + clips * FRAMES.clip_frames)
                .take_while(|frames| *frames < longest_frames);
            for frames in shorter {
                for references in &variants {
                    inputs.extend(lowered(references, Length::Frames(frames)));
                }
            }
        }
        inputs
    }

    /// The records the base's profile run computes ([`Processor::dummy_requests`]): the
    /// requests without conditions of [`Self::dummy_inputs`] once, and at every condition-row
    /// rung ([`ConditionPacking::rungs`]) the conditioned ones the rung holds as its capacity,
    /// recorded in that rung, so the profile compiles and captures every rung a request can be
    /// computed in.
    fn dummy_records(&self, vocabulary: &dyn Vocabulary, served: &Served) -> Vec<Media> {
        let mut records: Vec<Media> = self
            .dummy_inputs(vocabulary)
            .into_iter()
            .filter(|input| input.condition_rows == 0)
            .map(|input| self.record_in(input, served, 0))
            .collect();
        for rung in self.denoiser.condition_packing.rungs() {
            let mut at_rung = self.clone();
            at_rung.denoiser.condition_packing.capacity = rung;
            records.extend(
                at_rung
                    .dummy_inputs(vocabulary)
                    .into_iter()
                    .filter(|input| input.condition_rows > 0)
                    .map(|input| self.record_in(input, served, rung)),
            );
        }
        records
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
        // Each network the checkpoint presents serves its own tasks: the base network
        // text-to-video and keyframes, the reference-conditioned one references. A student
        // presents the one network it distils; a release presents both.
        let networks = crate::config::networks(checkpoint)?;
        let tasks: Vec<VideoTask> = VideoTask::ALL
            .into_iter()
            .filter(|task| networks.iter().any(|network| *network == task.network()))
            .collect();
        let denoiser = DenoiserInfo {
            tasks,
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
            prompt_capacity: None,
        })
    }

    /// MiniMax-H3 generates video from a video request ([`Processor::process`]); it renders no
    /// conversation.
    fn render(&self, _messages: &Messages) -> std::result::Result<SdkPrompt, Refusal> {
        Err(Refusal::new(
            "MiniMax-H3 generates video: its requests are video requests, not conversations",
        ))
    }

    /// MiniMax-H3 generates no text to parse.
    fn parse(&self, _completion: &Completion) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("MiniMax-H3 generates no text"))
    }

    /// Lowers a video request through the request rules: the deployment's served sizes,
    /// longest output and condition capacity bound the processor; the references' facts are
    /// probed through the base's media object; the generation is resolved and every condition
    /// prepared ([`H3Processor::process_with`]); and the conditioner's prompt is tokenized
    /// through the checkpoint's vocabulary. The record states each condition's decoding and
    /// vision input and the capacities the deployment computes the request in.
    fn process(&self, video: &Video, served: &Served) -> std::result::Result<Media, Refusal> {
        let deployed = self.deployed(served).map_err(refusal)?;
        let spec = spec_of(video);
        deployed.check(&spec).map_err(refusal)?;

        let media = video
            .references
            .iter()
            .enumerate()
            .map(|(index, reference_)| probed(index, reference_))
            .collect::<Result<Vec<_>, _>>()
            .map_err(refusal)?;
        let input = deployed
            .process_with(&spec, &media, &BaseVocabulary)
            .map_err(refusal)?;
        Ok(deployed.record(input, served))
    }

    /// The largest requests of each task the deployment `served` serves, at each of its sizes,
    /// lowered as [`Processor::process`] lowers a request ([`H3Processor::dummy_inputs`]).
    fn dummy_requests(&self, served: &Served) -> SdkResult<Vec<Media>> {
        let deployed = self
            .deployed(served)
            .map_err(|error| SdkError::new(error.to_string()))?;
        Ok(deployed.dummy_records(&BaseVocabulary, served))
    }

    /// What the deployment `served` generates: the capabilities of the processor bound to it
    /// ([`H3Processor::capabilities_value`]).
    fn capabilities(&self, served: &Served) -> SdkResult<Vec<u8>> {
        let deployed = self
            .deployed(served)
            .map_err(|error| SdkError::new(error.to_string()))?;
        serde_json::to_vec(&deployed.capabilities_value())
            .map_err(|error| SdkError::new(error.to_string()))
    }

    /// The MP4 of a generated video: its frames, a count of the frame rule, encoded as one
    /// H.264 unit at [`FPS`], and its stereo soundtrack encoded as AAC at
    /// [`AUDIO_SAMPLE_RATE`], multiplexed into one file. Every MiniMax-H3 output has a
    /// soundtrack.
    fn mux(&self, decoded: &Decoded) -> SdkResult<Muxing> {
        if !FRAMES.is_legal(decoded.frames) {
            return Err(SdkError::new(format!(
                "MiniMax-H3 generates a count of frames of the rule 17n + 5, not {}",
                decoded.frames
            )));
        }
        if decoded.samples == 0 {
            return Err(SdkError::new(
                "every MiniMax-H3 video has a soundtrack, and this one has no sample",
            ));
        }
        Ok(Muxing {
            content_type: "video/mp4".to_owned(),
            frame_rate: FPS,
            sample_rate: AUDIO_SAMPLE_RATE,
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

    /// The blocks of a deployment that places both denoising networks.
    fn placed() -> Vec<String> {
        vec!["transformer".to_owned(), "transformer_ref".to_owned()]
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

    /// A deployment states and serves the tasks of the networks it places: of a checkpoint
    /// that presents both networks, `t2va` and `fl2va` where the base `transformer` is placed,
    /// `ref2va` where `transformer_ref` is, all three where both are.
    #[test]
    fn a_deployment_serves_the_tasks_of_the_networks_it_places() {
        let processor = processor(&VideoTask::ALL, 5.0).unwrap();
        let tasks = |blocks: &[&str]| -> Vec<String> {
            let served = Served {
                sizes: vec![(1344, 768)],
                blocks: blocks.iter().map(|block| (*block).to_owned()).collect(),
                ..Served::default()
            };
            let stated = Processor::capabilities(&processor, &served).unwrap();
            let stated: Value = serde_json::from_slice(&stated).unwrap();
            serde_json::from_value(stated["tasks"].clone()).unwrap()
        };

        assert_eq!(
            tasks(&[
                "audio_decoder",
                "text_encoder",
                "transformer",
                "video_decoder"
            ]),
            ["t2va", "fl2va"]
        );
        assert_eq!(
            tasks(&[
                "audio_decoder",
                "text_encoder",
                "transformer_ref",
                "video_decoder"
            ]),
            ["ref2va"]
        );
        assert_eq!(
            tasks(&["transformer", "transformer_ref"]),
            ["t2va", "fl2va", "ref2va"]
        );
    }

    /// The deployment's processor options take effect: with `enlarge_references` an image
    /// reference smaller than the reference edge is enlarged to it, so the same request takes
    /// more prompt and condition rows and the capabilities state the sizing; an option the
    /// processor does not take refuses the deployment.
    #[test]
    fn the_deployment_s_processor_options_size_its_references() {
        let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let served = |options: Value| Served {
            sizes: vec![(1344, 768)],
            max_seconds: Some(5.0),
            max_condition_rows: Some(1 << 20),
            blocks: placed(),
            options: serde_json::to_vec(&options).unwrap(),
            ..Served::default()
        };
        let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
        request.references.push(Reference {
            kind: ReferenceKind::Image,
            frame_index: None,
            start_time_seconds: None,
        });
        let small = [MediaMetadata::Image(ImageMetadata {
            width: 640,
            height: 360,
        })];
        let lowered = |options: Value| {
            let deployed = processor.deployed(&served(options)).unwrap();
            let input = deployed
                .process_with(&request, &small, &CharacterTokenizer)
                .unwrap();
            let stated = deployed.capabilities_value();
            (
                input.prompt_token_ids.len(),
                input.condition_rows,
                stated["task_references"]["ref2va"]["enlarge_references"].clone(),
            )
        };

        let (kept_prompt, kept_rows, kept_stated) = lowered(json!({}));
        let (enlarged_prompt, enlarged_rows, enlarged_stated) =
            lowered(json!({"enlarge_references": true}));
        assert!(
            enlarged_prompt > kept_prompt && enlarged_rows > kept_rows,
            "kept {kept_prompt} prompt and {kept_rows} condition rows, enlarged \
             {enlarged_prompt} and {enlarged_rows}"
        );
        assert_eq!((kept_stated, enlarged_stated), (json!(false), json!(true)));

        let refused = processor
            .deployed(&served(json!({"min_pixels": 1024})))
            .err()
            .expect("an option the processor does not take is refused");
        assert!(
            refused.to_string().contains("mm_processor_kwargs"),
            "{refused}"
        );
    }

    /// A deployment's condition rows form eight even rungs up to its capacity's whole tiles: a
    /// request is computed in the smallest rung that holds its conditions, one without
    /// conditions in none, and a capacity that is not whole tiles tops out at its whole tiles.
    #[test]
    fn condition_rows_climb_eight_rungs_of_whole_tiles() {
        let tiled = ConditionPacking::tiled(16384, 128, [4, 4, 8]).unwrap();
        let steps: Vec<u32> = (1..=8).map(|step| step * 2048).collect();
        assert_eq!(tiled.rungs(), steps);
        assert_eq!(
            [0, 128, 2048, 2049, 16384].map(|rows| tiled.rung(rows)),
            [0, 2048, 2048, 4096, 16384]
        );

        let ragged = ConditionPacking::tiled(7700, 128, [4, 4, 8]).unwrap();
        let rungs = ragged.rungs();
        assert_eq!(rungs.last(), Some(&7680));
        assert!(rungs.iter().all(|rung| rung % 128 == 0), "{rungs:?}");
        assert_eq!(rungs.len(), 8);

        assert!(ConditionPacking::dense(0).rungs().is_empty());
    }

    /// The profile's records cover every rung: at each rung of the deployment's condition rows
    /// a `ref2va` record computed in that rung whose conditions it holds, and a lowered request
    /// is recorded in the smallest rung that holds its own conditions.
    #[test]
    fn the_profile_computes_every_condition_rung() {
        let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let served = Served {
            sizes: vec![(1344, 768)],
            max_seconds: Some(5.0),
            text_capacities: vec![1 << 20],
            max_condition_rows: Some(16384),
            blocks: placed(),
            ..Served::default()
        };
        let deployed = processor.deployed(&served).unwrap();
        let rungs = deployed.denoiser.condition_packing.rungs();
        assert_eq!(rungs.len(), 8);

        let records = deployed.dummy_records(&CharacterTokenizer, &served);
        for rung in &rungs {
            assert!(
                records
                    .iter()
                    .any(|record| record.capacity.condition_rows == *rung
                        && (1..=*rung).contains(&record.condition_rows)),
                "no record computed in rung {rung}"
            );
        }
        assert!(
            records
                .iter()
                .all(|record| record.condition_rows <= record.capacity.condition_rows)
        );

        let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
        request.references.push(Reference {
            kind: ReferenceKind::Image,
            frame_index: None,
            start_time_seconds: None,
        });
        let picture = [MediaMetadata::Image(ImageMetadata {
            width: 640,
            height: 360,
        })];
        let input = deployed
            .process_with(&request, &picture, &CharacterTokenizer)
            .unwrap();
        let rows = input.condition_rows;
        let media = deployed.record(input, &served);
        let rung = media.capacity.condition_rows;
        assert!(rungs.contains(&rung), "{rung} of {rungs:?}");
        assert!(rung >= rows && rungs.iter().all(|lower| *lower >= rung || *lower < rows));
    }

    /// A prompt is computed in a prompt capacity that holds its text and its references' vision
    /// tokens: a request whose prompt rows exceed the deployment's longest capacity by one is
    /// refused naming its references, the rows and the capacity; at the capacity it is served.
    #[test]
    fn a_prompt_beyond_the_longest_prompt_capacity_is_refused() {
        let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let deployed = |capacity: u32| {
            let served = Served {
                sizes: vec![(1344, 768)],
                max_seconds: Some(5.0),
                text_capacities: vec![capacity],
                max_condition_rows: Some(1 << 20),
                blocks: placed(),
                ..Served::default()
            };
            processor.deployed(&served).unwrap()
        };
        let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
        request.references.push(Reference {
            kind: ReferenceKind::Image,
            frame_index: None,
            start_time_seconds: None,
        });
        let picture = [MediaMetadata::Image(ImageMetadata {
            width: 1344,
            height: 768,
        })];

        // The request's prompt rows, measured where any prompt fits.
        let rows = deployed(u32::MAX)
            .process_with(&request, &picture, &CharacterTokenizer)
            .unwrap()
            .prompt_token_ids
            .len() as u32;

        let refused = deployed(rows - 1)
            .process_with(&request, &picture, &CharacterTokenizer)
            .unwrap_err();
        assert_eq!(
            refused,
            InputError::PromptCapacity {
                param: "input_references".to_owned(),
                rows,
                capacity: rows - 1,
            }
        );
        deployed(rows)
            .process_with(&request, &picture, &CharacterTokenizer)
            .unwrap();
    }

    /// The profile's requests are requests the deployment computes: when the longest prompt
    /// capacity holds half of the largest request's prompt, the `ref2va` requests stop adding
    /// references at what the capacity holds, and each fits it.
    #[test]
    fn the_dummy_inputs_fit_the_longest_prompt_capacity() {
        let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let served = |capacity: u32| Served {
            sizes: vec![(1344, 768)],
            max_seconds: Some(5.0),
            text_capacities: vec![capacity],
            max_condition_rows: Some(1 << 20),
            blocks: placed(),
            ..Served::default()
        };
        let longest = |capacity: u32| {
            processor
                .deployed(&served(capacity))
                .unwrap()
                .dummy_inputs(&CharacterTokenizer)
                .iter()
                .map(|input| input.prompt_token_ids.len() as u32)
                .max()
        };

        // Unbounded, the largest request's prompt; half of it holds fewer references.
        let unbounded = longest(u32::MAX).unwrap();
        let capacity = unbounded / 2;
        let bounded = longest(capacity).expect("a request the capacity holds");
        assert!(bounded <= capacity, "{bounded} rows, capacity {capacity}");
    }

    /// The profile's requests: one of each served task at each served size, each of the
    /// longest length, then the same requests at every shorter length a request may ask for,
    /// down to the shortest; the `ref2va` one holds references of every kind, its video's
    /// soundtrack among its conditions, and three more `ref2va` requests each carry one kind's
    /// largest condition alone.
    #[test]
    fn the_dummy_inputs_are_each_tasks_request_at_every_admitted_length() {
        let mut processor = processor(&VideoTask::ALL, 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let served = Served {
            sizes: vec![(1344, 768), (768, 1344)],
            max_seconds: Some(5.0),
            text_capacities: vec![4096],
            max_condition_rows: Some(1 << 20),
            blocks: placed(),
            ..Served::default()
        };
        let deployed = processor.deployed(&served).unwrap();
        let inputs = deployed.dummy_inputs(&CharacterTokenizer);

        let longest = frame_count(5.0, 5.0).unwrap();
        let shortest = frame_count(MIN_SECONDS, 5.0).unwrap();
        // The longest first, then the shorter ones from the shortest up.
        let lengths: Vec<u32> = std::iter::once(longest)
            .chain((shortest..longest).step_by(FRAMES.clip_frames as usize))
            .collect();
        assert!(lengths.len() > 1, "a 5-second deployment admits a shorter length");
        assert_eq!(inputs.len(), 6 * lengths.len() * served.sizes.len());
        for (size, inputs) in served.sizes.iter().zip(inputs.chunks(6 * lengths.len())) {
            for (frames, tasks) in lengths.iter().zip(inputs.chunks(6)) {
                assert!(tasks.iter().all(|input| input.num_frames == *frames
                    && (input.size.width, input.size.height) == *size));
                let conditions: Vec<usize> =
                    tasks.iter().map(|input| input.conditions.len()).collect();
                assert_eq!(conditions[..2], [0, 2], "at {frames} frames");
            }
        }
        let referenced = &inputs[2].conditions;
        assert!(referenced.iter().any(|condition| matches!(
            condition.media,
            ConditionMedia::Video {
                soundtrack: Some(_),
                ..
            }
        )));
        assert!(
            referenced
                .iter()
                .any(|condition| matches!(condition.media, ConditionMedia::Audio(_)))
        );
        assert!(
            referenced
                .iter()
                .any(|condition| matches!(condition.media, ConditionMedia::Image(_)))
        );
    }

    /// The profile measures the largest condition of each kind a request can bring: its
    /// records hold a video as long as the longest generated clip with its soundtrack, an image
    /// at the reference edge, and an audio track as long as that clip, each alone (the audio
    /// beside the smallest image a `ref2va` request needs).
    #[test]
    fn the_profile_records_each_kinds_largest_single_condition() {
        let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
        processor.denoiser.references = REFERENCE_LIMITS;
        let served = Served {
            sizes: vec![(1344, 768)],
            max_seconds: Some(5.0),
            text_capacities: vec![1 << 20],
            max_condition_rows: Some(1 << 22),
            blocks: placed(),
            ..Served::default()
        };
        let deployed = processor.deployed(&served).unwrap();
        let records = deployed.dummy_records(&CharacterTokenizer, &served);

        // The longest clip at 5 seconds is 124 frames, 5.1667 s of audio at the model's rate.
        let frames = frame_count(5.0, 5.0).unwrap();
        let samples = (u64::from(frames) * u64::from(AUDIO_SAMPLE_RATE)).div_ceil(u64::from(FPS));
        let alone = |condition: &dyn Fn(&RecordCondition) -> bool| {
            records.iter().any(|record| match &record.conditions[..] {
                [only] => condition(only),
                [image, audio] => image.frames == 1 && condition(audio),
                _ => false,
            })
        };
        assert!(
            alone(&|condition| condition.frames == frames && condition.audio_samples > 0),
            "no record of a {frames}-frame video with its soundtrack alone"
        );
        assert!(
            alone(&|condition| condition.frames == 1
                && condition.width.min(condition.height) == REFERENCE_LIMITS.image_short_edge),
            "no record of a {}-pixel image alone",
            REFERENCE_LIMITS.image_short_edge
        );
        assert!(
            alone(
                &|condition| condition.frames == 0 && u64::from(condition.audio_samples) == samples
            ),
            "no record of {samples} samples of audio beside the smallest image"
        );
    }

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

    /// A generated video's container is an MP4 of its frames at 24 fps and its stereo
    /// soundtrack at 32 kHz; frames off the frame rule and a video without a soundtrack are
    /// refused.
    #[test]
    fn a_generated_video_is_muxed_at_the_rates_the_model_generates() {
        let processor = processor(&[VideoTask::TextToVideoAudio], 5.0).unwrap();
        let decoded = Decoded {
            width: 64,
            height: 32,
            frames: 124,
            samples: 5 * AUDIO_SAMPLE_RATE,
        };
        assert_eq!(
            processor.mux(&decoded).unwrap(),
            Muxing {
                content_type: "video/mp4".to_owned(),
                frame_rate: 24,
                sample_rate: 32_000,
            }
        );

        let off_rule = Decoded {
            frames: 123,
            ..decoded
        };
        let silent = Decoded {
            samples: 0,
            ..decoded
        };
        for refused in [off_rule, silent] {
            assert!(processor.mux(&refused).is_err(), "{refused:?} muxed");
        }
    }

    /// The base's services a processor calls while it lowers a request, on the test thread: the
    /// checkpoint's vocabulary, one token a character with the vision markers as special tokens
    /// ([`CharacterTokenizer`]), and a media object whose probe states every image 1344x768.
    struct Services;

    impl evoserve::base::test_objects::Dispatcher for Services {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use evoserve::interface::Interface;
            match interface {
                "Vocabulary" => {
                    let mut vocabulary: Box<dyn evoserve::objects::VocabularyObject> =
                        Box::new(Characters);
                    <dyn evoserve::objects::VocabularyObject as Interface>::dispatch(
                        &mut *vocabulary,
                        method,
                        input,
                    )
                }
                "Media" => {
                    let mut media: Box<dyn evoserve::objects::MediaObject> = Box::new(Probe);
                    <dyn evoserve::objects::MediaObject as Interface>::dispatch(
                        &mut *media,
                        method,
                        input,
                    )
                }
                other => panic!("a processor lowering a request calls no {other}"),
            }
        }

        fn startup(&mut self, _interface: &str) -> SdkResult<u32> {
            Ok(1)
        }
    }

    /// [`CharacterTokenizer`] as the base's vocabulary service.
    struct Characters;

    impl evoserve::objects::VocabularyObject for Characters {
        fn token_id(&self, token: &str) -> Option<u32> {
            CharacterTokenizer.token_id(token)
        }

        fn encode(&self, text: &str) -> SdkResult<Vec<u32>> {
            CharacterTokenizer
                .encode(text)
                .map_err(|error| SdkError::new(error.0))
        }
    }

    /// A media object that probes every image as 1344x768 and decodes nothing.
    struct Probe;

    impl evoserve::objects::MediaObject for Probe {
        fn decode_image(&self, _bytes: &[u8]) -> SdkResult<(u32, u32, Vec<u8>)> {
            Err(SdkError::new("a processor decodes no image"))
        }

        fn probe(&self, kind: &str, _bytes: &[u8]) -> SdkResult<Vec<u8>> {
            assert_eq!(kind, "image");
            Ok(json!({"kind": "image", "width": 1344, "height": 768})
                .to_string()
                .into_bytes())
        }

        fn resize_image(
            &self,
            _rgb: &[u8],
            _src: (u32, u32),
            _resized: (u32, u32),
            _crop: (u32, u32, u32, u32),
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("a processor resizes no image"))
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
            Err(SdkError::new("a processor decodes no video"))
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
            Err(SdkError::new("a processor decodes no audio"))
        }

        fn encode_video(
            &self,
            _rgb: &[u8],
            _width: u32,
            _height: u32,
            _frames: u32,
            _fps: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("a processor encodes no video"))
        }

        fn encode_audio(&self, _pcm: &[u8], _sample_rate: u32) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("a processor encodes no audio"))
        }

        fn mux_mp4(
            &self,
            _units: &[Vec<u8>],
            _audio: &[u8],
            _frame_rate: u32,
            _audio_rate: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(SdkError::new("a processor muxes nothing"))
        }
    }

    /// `video` lowered by the processor of a deployment serving `tasks` for 15 seconds in
    /// `served`.
    fn lowered(
        tasks: &[VideoTask],
        video: &Video,
        served: &Served,
    ) -> std::result::Result<evoserve::request::Media, Refusal> {
        let processor = processor(tasks, 15.0).unwrap();
        let (_, result) = evoserve::base::test_objects::scope(Box::new(Services), || {
            processor.process(video, served)
        });
        result
    }

    /// A text request lowers into its record: the resolved raster and aligned frames, the
    /// deployment's schedule and the units of its timeline, the conditioner prompt's tokens and
    /// the smallest prompt capacity that holds them.
    #[test]
    fn a_text_request_lowers_into_its_typed_record() {
        let video = Video {
            prompt: "a river".to_owned(),
            seconds: Some(5.0),
            seed: 7,
            ..Video::default()
        };
        let served = Served {
            sizes: vec![(1344, 768)],
            text_capacities: vec![4, 1024, 4096],
            blocks: placed(),
            ..Served::default()
        };
        let media = lowered(&[VideoTask::TextToVideoAudio], &video, &served).unwrap();

        assert_eq!((media.width, media.height), (1344, 768));
        assert_eq!((media.frames, media.fps, media.seed), (124, 24, 7));
        assert_eq!(media.steps, 8);
        assert_eq!(media.units, FRAMES.units(124));
        assert_eq!(media.prompt, "a river".chars().map(u32::from).collect::<Vec<_>>());
        assert!(media.conditions.is_empty() && media.vision_spans.is_empty());
        assert_eq!(media.capacity.text_rows, 1024);
        assert_eq!(media.capacity.max_frames, 362, "360 frames align up to 22 + 17n");
    }

    /// A first-frame keyframe lowers into a condition the record decodes as an image fitted to
    /// the raster, which the conditioner reads as a vision block of the prompt, within the
    /// deployment's default capacity of two keyframes.
    #[test]
    fn a_keyframe_lowers_into_a_decoded_and_presented_condition() {
        let video = Video {
            prompt: "a river".to_owned(),
            seconds: Some(5.0),
            seed: 7,
            references: vec![evoserve::processor::Reference {
                kind: evoserve::processor::ReferenceKind::Image,
                bytes: b"an image".to_vec(),
                frame_index: Some(0),
                start_time_seconds: None,
            }],
            ..Video::default()
        };
        let served = Served {
            sizes: vec![(1344, 768)],
            blocks: placed(),
            ..Served::default()
        };
        let media = lowered(&[VideoTask::FirstLastToVideoAudio], &video, &served).unwrap();

        let [condition] = &media.conditions[..] else {
            panic!("one condition, not {:?}", media.conditions);
        };
        assert_eq!(condition.role, Role::FirstFrame);
        assert_eq!((condition.frames, condition.width, condition.height), (1, 1344, 768));
        assert!(matches!(condition.decode, Decode::Image { crop: (_, _, 1344, 768), .. }));
        let vision = condition.vision.as_ref().expect("the keyframe is presented");
        let [span] = &media.vision_spans[..] else {
            panic!("one vision block, not {:?}", media.vision_spans);
        };
        assert_eq!(span.rows, vision.grid.iter().product::<u32>() / 4 + 2);
        assert_eq!(media.condition_rows, 42 * 24);
        assert_eq!(media.capacity.max_condition_rows, 2 * 42 * 24);
    }

    /// A request the deployment does not serve is refused by the parameter at fault.
    #[test]
    fn a_request_the_deployment_does_not_serve_names_its_parameter() {
        let video = Video {
            prompt: "a river".to_owned(),
            size: Some((768, 1344)),
            seconds: Some(5.0),
            ..Video::default()
        };
        let served = Served {
            sizes: vec![(1344, 768)],
            blocks: placed(),
            ..Served::default()
        };
        let refusal = lowered(&[VideoTask::TextToVideoAudio], &video, &served).unwrap_err();
        assert_eq!(refusal.param.as_deref(), Some("size"));
    }

}
