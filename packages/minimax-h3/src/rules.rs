//! What MiniMax-H3 states of its pipeline and its requests ([`uniserve::video::Video`]): the
//! composition of a checkpoint from the deployment's sources, the pipeline's blocks, and every
//! rule the base lays a request out, schedules it, prepares its conditions and decodes it by.
//!
//! The request-level facts (the output clock, the `17n + 5` frame rule, the resolution rule, the
//! reference limits, the condition packing and the denoiser's description) are the ones request
//! processing checks a request by (`processing::minimax_h3`); the rules here read them from there,
//! so one statement of each serves both.
//!
//! ## Composition
//!
//! | Checkpoint | Network | Schedulers | Text encoder, processor, VAEs |
//! | --- | --- | --- | --- |
//! | Base release (no contract) | each network the index declares | the release | the release |
//! | Student export (its contract) | the contract's | the export | the base release the contract names (`base_model_revision`), the export when it names none |
//! | Base release and an adapter | the contract beside the adapter: the release's network, the adapter fused into it | the release | the release |
//!
//! A base the checkpoint does not continue, a base it continues that the deployment does not
//! state, and an adapter without a contract are refused.
//!
//! ## Stages
//!
//! The blocks a deployment places: `text_encoder`, `transformer` (the network of `t2va` and
//! `fl2va`) or `transformer_ref` (the network of `ref2va`), of which a rank holds one,
//! `video_decoder` (with the clip splice), `audio_decoder` and `latent_encoder` (the condition
//! encoders, held by the ranks that prepare a request's latents).

use processing::minimax_h3::{
    AUDIO_CHANNELS, AUDIO_HOP, AUDIO_SAMPLE_RATE, ConditionPacking, DenoiserInfo, FPS, FRAMES,
    MIN_SECONDS, PATCH_PIXELS, PreparedCondition, REFERENCE_LIMITS, RESOLUTION_RULE,
    ReferenceLimits, ServedResolution, VideoTask, VisualRows, condition_tiles, named_resolutions,
};
use processing::qwen_vl::ProcessorConfig;
use serde_json::Value;
use uniserve::options::Quantization;
use uniserve::prelude::*;
use uniserve::video::{
    AudioFormat, Block, Clip, Component, ConditionBounds, ConditionMedia, ConditionPiece,
    ConditionRole, ConditionShape, Description, EncoderLayout, Extent, LatentShape, Layout,
    LayoutCapacity, MediaFormat, Partition, PatchFormat, Phase, Pipeline, PixelNorm, Precision,
    Product, ProductSpec, RequestKind, Sources, Splice, Step, Video, VideoRequest, VisionTokens,
};

use crate::config::{self, DenoiserConfig, LATENT_COMPRESSION};
use crate::packing;
use crate::precision;
use crate::vae;

/// The pipeline class a checkpoint's pipeline index names.
const PIPELINE_INDEX: &str = "modular_model_index.json";

/// The networks a checkpoint may hold, by the block that places each.
const TRANSFORMER: &str = "transformer";
const TRANSFORMER_REF: &str = "transformer_ref";

/// The blocks a deployment places besides the networks.
const TEXT_ENCODER: &str = "text_encoder";
const VIDEO_DECODER: &str = "video_decoder";
const AUDIO_DECODER: &str = "audio_decoder";
const LATENT_ENCODER: &str = "latent_encoder";

/// The components every deployment reads besides its networks, each `(name, weights)`.
const COMPONENTS: [(&str, bool); 6] = [
    ("text_encoder", true),
    ("processor", false),
    ("vae", true),
    ("audio_vae", true),
    ("scheduler", false),
    ("audio_scheduler", false),
];

/// The components a student export holds besides its network: the schedulers its contract's
/// schedule is stated over.
const STUDENT: [&str; 2] = ["scheduler", "audio_scheduler"];

/// The video VAE's temporal compression: one latent frame per four frames after the first.
const TEMPORAL_COMPRESSION: u32 = 4;

/// The rows of a capacity unit of a dense network: what a layout's text and condition rows are
/// whole multiples of under dense attention.
const DENSE_CAPACITY_UNIT: u32 = 64;

/// The ImageNet statistics the video VAE's pixels are normalized by, read and written.
const PIXEL_NORM: PixelNorm = PixelNorm {
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
};

/// The channels of a condition's pixels: RGB.
const PIXEL_CHANNELS: usize = 3;

/// The network that serves `task`.
const fn network(task: VideoTask) -> &'static str {
    match task {
        VideoTask::TextToVideoAudio | VideoTask::FirstLastToVideoAudio => TRANSFORMER,
        VideoTask::ReferenceToVideoAudio => TRANSFORMER_REF,
    }
}

/// The task a request runs, from the roles of its conditions.
fn task_of(request: &VideoRequest) -> VideoTask {
    let count = |role: ConditionRole| {
        request
            .roles
            .iter()
            .filter(|stated| **stated == role)
            .count()
    };
    VideoTask::of(
        count(ConditionRole::FirstFrame) as u32,
        count(ConditionRole::LastFrame) as u32,
        count(ConditionRole::Reference) as u32,
    )
}

/// The JSON file `name` of `checkpoint`, `None` when it holds none.
fn sidecar(checkpoint: &Checkpoint, name: &str) -> Result<Option<Value>> {
    match checkpoint.file(name) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(_) => Ok(None),
    }
}

/// The components a pipeline index declares (its keys whose values are `[library, class]`
/// pairs, the absent `[null, null]` left out), and the class it names.
fn index(checkpoint: &Checkpoint) -> Result<(String, Vec<String>)> {
    let value = sidecar(checkpoint, PIPELINE_INDEX)?
        .ok_or_else(|| Error::new(format!("the checkpoint holds no {PIPELINE_INDEX}")))?;
    let class = value
        .get("_class_name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(format!("{PIPELINE_INDEX} states no `_class_name`")))?
        .to_owned();
    let declared = value
        .as_object()
        .map(|object| {
            object
                .iter()
                .filter(|(name, _)| !name.starts_with('_'))
                .filter(|(_, declared)| {
                    declared.as_array().is_some_and(|parts| {
                        parts.first().is_some_and(|library| !library.is_null())
                    })
                })
                .map(|(name, _)| name.clone())
                .collect()
        })
        .unwrap_or_default();
    Ok((class, declared))
}

/// The networks of the checkpoint: a student's one network, or each network a base release's
/// index declares.
fn networks(checkpoint: &Checkpoint) -> Result<Vec<&'static str>> {
    if let Some(contract) = sidecar(checkpoint, config::CONTRACT)? {
        return Ok(vec![config::student_network(&contract)?]);
    }
    let (_, declared) = index(checkpoint)?;
    let networks: Vec<&'static str> = [TRANSFORMER, TRANSFORMER_REF]
        .into_iter()
        .filter(|network| declared.iter().any(|name| name == network))
        .collect();
    if networks.is_empty() {
        return Err(Error::new(format!(
            "{PIPELINE_INDEX} declares no MiniMax-H3 network"
        )));
    }
    Ok(networks)
}

/// The tasks a checkpoint holding `networks` states, in canonical order.
fn tasks(networks: &[&str]) -> Vec<VideoTask> {
    VideoTask::ALL
        .into_iter()
        .filter(|task| networks.contains(&network(*task)))
        .collect()
}

/// The tasks a rank placing `stages` serves (`None` places the whole pipeline): those the
/// checkpoint states on the network the rank's group places; every task the checkpoint states
/// for a group that places no network, which serves beside the one placed elsewhere.
fn served_tasks(stated: &[VideoTask], stages: Option<&[String]>) -> Result<Vec<VideoTask>> {
    if stated.is_empty() {
        return Err(Error::new(
            "the checkpoint states no task, so no network can be sized for one",
        ));
    }
    let Some(stages) = stages else {
        let first = network(stated[0]);
        if stated.iter().all(|task| network(*task) == first) {
            return Ok(stated.to_vec());
        }
        return Err(Error::new(
            "the checkpoint holds two networks and this deployment places the whole pipeline: a \
             deployment file that places one of them chooses it",
        ));
    };

    let places = |name: &str| stages.iter().any(|stage| stage == name);
    if ![TRANSFORMER, TRANSFORMER_REF].into_iter().any(places) {
        return Ok(stated.to_vec());
    }
    let served: Vec<VideoTask> = stated
        .iter()
        .copied()
        .filter(|task| places(network(*task)))
        .collect();
    if served.is_empty() {
        return Err(Error::new(format!(
            "the checkpoint states {stated:?} and the deployment places no network of them"
        )));
    }
    Ok(served)
}

/// MiniMax-H3's pipeline as a rank placing some of its blocks states it: the checkpoint's
/// configuration the rules read, and the tasks the placed network serves.
pub struct MinimaxH3Pipeline {
    /// The tasks the placed network serves; every task of the checkpoint on a rank that places
    /// none. Empty when the rank's blocks name no one network ([`Self::refusal`]).
    tasks: Vec<VideoTask>,
    /// Why the rank's blocks serve no task, for the rules that need one.
    refusal: Option<String>,
    /// The placed network and its configuration; `None` on a rank that places none.
    denoiser: Option<(&'static str, DenoiserConfig)>,
    /// Whether the rank places a network.
    places_network: bool,
    /// Whether the rank places the condition encoders: a served task carries conditions and the
    /// stages place `latent_encoder` (the whole pipeline places it).
    encoders: bool,
    /// The text encoder's width, its vision tower's patch sizes and placeholder, and the
    /// processor that sizes a keyframe's vision block.
    text_width: u32,
    vision: Option<VisionPatches>,
    processor: Option<ProcessorConfig>,
    /// The processor's pixel normalization.
    patch_norm: PixelNorm,
    /// The video VAE's latent channels.
    latent_channels: u32,
    /// The audio vocoder's upsampling rates: one latent frame decodes to their product of
    /// samples.
    audio_rates: Vec<u32>,
}

/// The vision tower's patch sizes and its image placeholder, `text_encoder/config.json`.
#[derive(Clone, Copy, Debug)]
struct VisionPatches {
    side: u32,
    temporal: u32,
    merge: u32,
    channels: u32,
    placeholder: u32,
}

impl VisionPatches {
    /// The tower `value` (`text_encoder/config.json`) states, `None` when it states none.
    fn read(value: &Value) -> Option<Self> {
        let vision = value.get("vision_config")?;
        let count = |value: &Value, name: &str| value.get(name)?.as_u64().map(|count| count as u32);

        Some(Self {
            side: count(vision, "patch_size")?,
            temporal: count(vision, "temporal_patch_size")?,
            merge: count(vision, "spatial_merge_size")?,
            channels: count(vision, "in_channels")?,
            placeholder: count(value, "image_token_id")?,
        })
    }
}

/// The normalization `processor/preprocessor_config.json` states (`image_mean`, `image_std`).
fn pixel_norm(value: &Value) -> Result<PixelNorm> {
    let triple = |name: &str| -> Result<[f32; 3]> {
        let values: Vec<f32> = value
            .get(name)
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|v| v as f32)
                    .collect()
            })
            .unwrap_or_default();
        <[f32; 3]>::try_from(values).map_err(|_| {
            Error::new(format!(
                "processor/preprocessor_config.json states no three-channel `{name}`"
            ))
        })
    };
    Ok(PixelNorm {
        mean: triple("image_mean")?,
        std: triple("image_std")?,
    })
}

impl MinimaxH3Pipeline {
    /// The placed network's configuration, which `need` asks of the rank.
    fn placed(&self, need: &str) -> Result<&DenoiserConfig> {
        match &self.denoiser {
            Some((_, config)) if self.places_network => Ok(config),
            _ => Err(Error::new(format!(
                "this rank places no denoiser, so {need}"
            ))),
        }
    }

    /// The tasks the rank's blocks serve, or why they serve none.
    fn served(&self) -> Result<&[VideoTask]> {
        match &self.refusal {
            Some(refusal) => Err(Error::new(refusal.clone())),
            None => Ok(&self.tasks),
        }
    }

    /// The processor a keyframe is prepared and a vision block sized by.
    fn processor(&self) -> Result<&ProcessorConfig> {
        self.processor.as_ref().ok_or_else(|| {
            Error::new(
                "the checkpoint states no processor/video_preprocessor_config.json, so a keyframe \
                 cannot be prepared nor a vision block sized",
            )
        })
    }

    /// How the placed network lays a request's conditions into its rows, as request processing
    /// sizes them: whole tiles under sparse attention, row for row under dense attention, and
    /// the capacity's rows when the rank places the condition encoders.
    fn packing(
        &self,
        denoiser: &DenoiserConfig,
        capacity: &LayoutCapacity,
    ) -> Result<ConditionPacking> {
        let rows = if self.encoders {
            capacity.condition_rows
        } else {
            0
        };
        match &denoiser.vsa {
            Some(vsa) => ConditionPacking::tiled(rows, vsa.tile_rows, vsa.tile_shape())
                .ok_or_else(|| Error::new("a sparse attention tile is empty")),
            None => Ok(ConditionPacking::dense(rows)),
        }
    }

    /// The temporal clips the video decoder decodes a timeline in: a clip's body, the frames
    /// between its body and its tail that no clip keeps, and its tail.
    fn clips(&self) -> Clips {
        Clips {
            body: FRAMES.clip_frames,
            padding: FRAMES.token_drop(),
            overlap: FRAMES.tail_frames(),
            advance: FRAMES.clip_latent_frames,
        }
    }
}

/// How the video decoder divides a timeline into clips (`TemporalClips` of the reference's
/// decoder): a timeline of `n` clips is `body · n + overlap` frames; clip `k` reads the latent
/// frames from `k · advance`, keeps its first `body` frames, skips `padding`, and its last
/// `overlap` frames are its tail, which the last clip keeps.
#[derive(Clone, Copy, Debug)]
struct Clips {
    body: u32,
    padding: u32,
    overlap: u32,
    advance: u32,
}

impl Clips {
    /// The frames of a clip's own decode: body, padding and tail.
    const fn native(&self) -> u32 {
        self.body + self.padding + self.overlap
    }

    /// The latent frames a clip's window reads.
    const fn window(&self) -> u32 {
        self.native().div_ceil(TEMPORAL_COMPRESSION)
    }

    /// The splices of a timeline of `frames` frames, one per clip of the frame rule: clip `i`
    /// writes from frame `body · i`, every clip but the first fades `overlap` frames against its
    /// predecessor, and the last keeps its tail.
    fn splices(&self, frames: u32) -> Result<Vec<Splice>> {
        if !FRAMES.is_legal(frames) {
            return Err(Error::new(format!(
                "a timeline is a frame count of the {}n + {} frame rule, and {frames} is not",
                FRAMES.clip_frames,
                FRAMES.tail_frames()
            )));
        }
        let count = FRAMES.units(frames);

        Ok((0..count)
            .map(|index| Splice {
                keep: self.body + if index + 1 == count { self.overlap } else { 0 },
                overlap: if index == 0 { 0 } else { self.overlap },
                first: index * self.body,
            })
            .collect())
    }
}

/// A condition of the base's vocabulary as the packing computes with it.
fn condition(shape: &ConditionShape) -> packing::Condition {
    packing::Condition {
        role: match shape.role {
            ConditionRole::FirstFrame => packing::Role::FirstFrame,
            ConditionRole::LastFrame => packing::Role::LastFrame,
            ConditionRole::Reference => packing::Role::Reference,
        },
        frames: shape.frames,
        height: shape.height,
        width: shape.width,
        audio_samples: shape.audio_samples,
    }
}

/// A request of the base's vocabulary as the packing computes with it.
fn packed_request(request: &VideoRequest) -> packing::VideoRequest {
    packing::VideoRequest {
        width: request.width,
        height: request.height,
        frames: request.frames,
        fps: request.fps,
        text_tokens: request.text_tokens,
        conditions: request.conditions.iter().map(condition).collect(),
        vision_spans: request.vision_spans.clone(),
    }
}

/// The patch grid `[latent frames, rows, columns]` of a condition's raster.
fn token_grid(shape: &ConditionShape) -> [u32; 3] {
    if shape.width == 0 || shape.height == 0 {
        return [0; 3];
    }
    [
        FRAMES.latent_frames(shape.frames),
        shape.height / PATCH_PIXELS,
        shape.width / PATCH_PIXELS,
    ]
}

/// The `(audio, visual)` rows a condition takes in the document.
fn condition_rows(shape: &ConditionShape) -> (u32, u32) {
    let (audio, visual) = packing::condition_rows(&condition(shape));
    (audio as u32, visual as u32)
}

/// Denoiser rows one reference takes in a layout of `packing`: its track's rows in whole tiles,
/// then an image's patch rows in whole tiles, or the video tiles that cover a video's token grid.
fn reference_rows(shape: &ConditionShape, packing: &ConditionPacking) -> u32 {
    let (audio, visual) = condition_rows(shape);
    let visual = match (shape.frames, visual) {
        (_, 0) => VisualRows::None,
        (1, rows) => VisualRows::Patches(rows),
        _ => VisualRows::Grid(token_grid(shape)),
    };
    condition_tiles(audio, visual, packing).saturating_mul(packing.tile_rows.get())
}

/// The frames of the least video of the frame rule that lasts at least `seconds`.
fn timeline(seconds: f64) -> Result<u32> {
    let frames = processing::requested_frames(seconds, FPS);
    if !seconds.is_finite() || frames == 0 || frames > u32::MAX - FRAMES.clip_frames {
        return Err(Error::new(format!(
            "{seconds} seconds is not a positive number of frames at {FPS} frames per second"
        )));
    }
    Ok(FRAMES.align_up(frames))
}

/// The resolutions every H3 checkpoint generates: the resolution rule's of each named aspect.
fn resolutions() -> Result<Vec<ServedResolution>> {
    named_resolutions().map_err(|error| Error::new(format!("the resolution rule: {error}")))
}

/// A keyframe of `resolution`, anchoring the frame of `role`.
fn keyframe(role: ConditionRole, resolution: &ServedResolution) -> ConditionShape {
    ConditionShape {
        role,
        frames: 1,
        height: resolution.resolution.height,
        width: resolution.resolution.width,
        audio_samples: 0,
    }
}

/// The rows of a capacity unit of `denoiser`: its sparse attention's tile, or the dense unit.
fn capacity_unit(denoiser: &DenoiserConfig) -> u32 {
    denoiser
        .vsa
        .as_ref()
        .map_or(DENSE_CAPACITY_UNIT, |vsa| vsa.tile_rows)
}

/// The condition rows a deployment reserves to serve `task` on `denoiser` at the largest
/// resolution the checkpoint generates, in whole capacity units: the keyframes the task anchors,
/// or a reference clip and its soundtrack, row for row; one unit for a task without conditions.
fn condition_capacity(denoiser: &DenoiserConfig, task: VideoTask) -> Result<u32> {
    let mut rows = 0;
    for resolution in resolutions()? {
        let conditions = match task {
            VideoTask::TextToVideoAudio => Vec::new(),
            VideoTask::FirstLastToVideoAudio => vec![
                keyframe(ConditionRole::FirstFrame, &resolution),
                keyframe(ConditionRole::LastFrame, &resolution),
            ],
            // A reference with a soundtrack: one clip of the frame rule's frames and a track as
            // long as the clip.
            VideoTask::ReferenceToVideoAudio => vec![ConditionShape {
                role: ConditionRole::Reference,
                frames: FRAMES.clip_frames,
                height: resolution.resolution.height,
                width: resolution.resolution.width,
                audio_samples: FRAMES.clip_frames * AUDIO_SAMPLE_RATE / FPS,
            }],
        };
        let taken: u32 = conditions
            .iter()
            .map(|condition| {
                let (audio, visual) = condition_rows(condition);
                audio + visual
            })
            .sum();
        rows = rows.max(taken);
    }
    Ok(rows.max(1).next_multiple_of(capacity_unit(denoiser)))
}

/// The resolutions of the sizes a deployment serves, each with the aspect that names it.
fn served_resolutions(sizes: &[(u32, u32)]) -> Result<Vec<ServedResolution>> {
    if sizes.is_empty() {
        return Err(Error::new(
            "this deployment serves no size, so no raster could be decoded",
        ));
    }
    let generated = resolutions()?;
    sizes
        .iter()
        .map(|&(width, height)| {
            generated
                .iter()
                .find(|served| {
                    served.resolution.width == width && served.resolution.height == height
                })
                .cloned()
                .ok_or_else(|| {
                    let named: Vec<String> = generated
                        .iter()
                        .map(|served| {
                            format!("{}x{}", served.resolution.width, served.resolution.height)
                        })
                        .collect();
                    Error::new(format!(
                        "this deployment serves {width}x{height}, which the checkpoint does not \
                         generate: it generates {}",
                        named.join(", ")
                    ))
                })
        })
        .collect()
}

/// The largest references a layout of `rows` condition rows holds, for a request at `resolution`
/// lasting at most `longest` frames: the largest image a request presents that the rows hold,
/// the longest and widest video with its soundtrack, and the longest track alone, each present
/// when the rows hold any of its form.
///
/// An image reference is encoded at a short edge of at most the declared edge within the
/// resolution rule's aspects, so the largest is that edge by four times it, fewer cells where
/// the rows hold fewer, as square as they divide. A video reference lasts at most the generated
/// video: the longest lasts `longest` frames at `resolution`, its frames and then its sides halved
/// until its rows fit.
fn largest_references(
    (width, height): (u32, u32),
    longest: u32,
    rows: u32,
    packing: &ConditionPacking,
) -> Vec<ConditionShape> {
    let cell = PATCH_PIXELS;
    let reference = |frames: u32, height: u32, width: u32, audio_samples: u32| ConditionShape {
        role: ConditionRole::Reference,
        frames,
        height,
        width,
        audio_samples,
    };
    let samples = |frames: u32| frames * AUDIO_SAMPLE_RATE / FPS;
    let holds = |shape: &ConditionShape| reference_rows(shape, packing) <= rows;

    let mut largest = Vec::new();

    // The image of the most cells the rows hold within the declared edge and the widest aspect.
    let tile = packing.tile_rows.get();
    let cells = rows / tile * tile;
    let (narrow, wide) = (RESOLUTION_RULE.widest.1.max(1), RESOLUTION_RULE.widest.0);
    let short = (REFERENCE_LIMITS.image_short_edge / cell).max(1);
    let side = (f64::from(cells).sqrt() as u32).clamp(1, short);
    let long = (cells / side).min(side * wide / narrow);
    if long > 0 {
        largest.push(reference(1, side * cell, long * cell, 0));
    }

    // The longest video at the widest raster the rows hold, with its soundtrack.
    let (mut height, mut width) = (height, width);
    'video: while height >= cell && width >= cell {
        let mut frames = FRAMES.align_down(longest);
        while let Some(count) = frames {
            let video = reference(count, height, width, samples(count));
            if holds(&video) {
                largest.push(video);
                break 'video;
            }
            frames = count
                .checked_sub(FRAMES.clip_frames)
                .filter(|shorter| FRAMES.is_legal(*shorter));
        }
        height = (height / 2 / cell) * cell;
        width = (width / 2 / cell) * cell;
    }

    // The longest track alone the rows hold.
    let mut track = samples(longest);
    while track > 0 {
        let audio = reference(0, 0, 0, track);
        if holds(&audio) {
            largest.push(audio);
            break;
        }
        track /= 2;
    }
    largest
}

/// Checks `request` against `layout`: a prompt that fits the text capacity, conditions of whole
/// patches that fit the condition capacity, keyframes at the generated resolution, and vision
/// spans inside the prompt.
fn check(request: &VideoRequest, layout: &Layout) -> Result<()> {
    if request.text_tokens < 1 || request.text_tokens > layout.text_rows {
        return Err(Error::new(format!(
            "a prompt of {} row(s) does not fit the {} text rows of the layout",
            request.text_tokens, layout.text_rows
        )));
    }
    for condition in &request.conditions {
        let visual = condition.width > 0 && condition.height > 0;
        if visual
            && (!condition.width.is_multiple_of(PATCH_PIXELS)
                || !condition.height.is_multiple_of(PATCH_PIXELS)
                || condition.frames == 0)
        {
            return Err(Error::new(format!(
                "a condition of {} frame(s) at {}x{} is not whole {PATCH_PIXELS}-pixel patches of \
                 at least one frame",
                condition.frames, condition.width, condition.height
            )));
        }
        let [frames, rows, columns] = token_grid(condition);
        let keyframe = condition.role.is_keyframe();
        let patch_side = config::PATCH_SIDE;
        if keyframe
            && (rows, columns)
                != (
                    layout.video.height / patch_side,
                    layout.video.width / patch_side,
                )
        {
            return Err(Error::new(
                "an H3 keyframe carries one frame at the generated video's resolution",
            ));
        }
        if !keyframe && frames == 1 && condition.audio_samples > 0 {
            return Err(Error::new("an H3 image reference carries no audio"));
        }
    }

    let taken: u32 = request
        .conditions
        .iter()
        .map(|condition| {
            let (audio, visual) = condition_rows(condition);
            audio + visual
        })
        .sum();
    if taken > layout.condition_rows {
        return Err(Error::new(format!(
            "the request's conditions take {taken} row(s) and the layout reserves {}",
            layout.condition_rows
        )));
    }
    if request
        .vision_spans
        .iter()
        .any(|(first, rows)| *rows == 0 || first + rows > request.text_tokens)
    {
        return Err(Error::new("vision spans must lie within the prompt"));
    }
    Ok(())
}

impl Video for MinimaxH3Pipeline {
    /// The components the sources compose to (module documentation).
    fn compose(sources: &Sources, quantization: &Quantization) -> Result<Vec<Component>> {
        let checkpoint = &sources.checkpoint;
        let (class, declared) = index(checkpoint)?;
        if class != crate::ARCHITECTURE {
            return Err(Error::new(format!(
                "the checkpoint declares a {class} pipeline, and this package serves {}",
                crate::ARCHITECTURE
            )));
        }
        let export = sidecar(checkpoint, config::CONTRACT)?;
        let adapter = match &sources.adapter {
            Some(adapter) => Some(sidecar(adapter, config::CONTRACT)?.ok_or_else(|| {
                Error::new(format!(
                    "the adapter directory holds no {}: an adapter states the student it is (its \
                     task, schedule and attention) in the contract its release publishes",
                    config::CONTRACT
                ))
            })?),
            None => None,
        };

        // The networks the checkpoint serves, and whether its other components come from the
        // base release it continues.
        let (held, adapted, from_base): (Vec<&'static str>, Option<&'static str>, bool) =
            match (&export, &adapter) {
                (Some(_), Some(_)) => {
                    return Err(Error::new(format!(
                        "the checkpoint is a FastH3 student export (it states {}), and an adapter \
                         is fused into the base release",
                        config::CONTRACT
                    )));
                }
                (Some(contract), None) => {
                    let continues = contract.get("base_model_revision").is_some();
                    match (continues, sources.base.is_some()) {
                        (true, false) => {
                            return Err(Error::new(format!(
                                "the checkpoint continues the base release {}, and the \
                                 deployment states no snapshot of it (`base`)",
                                contract["base_model_revision"]
                            )));
                        }
                        (false, true) => {
                            return Err(Error::new(format!(
                                "the deployment states a base, and the checkpoint continues \
                                 none: its {} states no base_model_revision",
                                config::CONTRACT
                            )));
                        }
                        _ => {}
                    }
                    (vec![config::student_network(contract)?], None, continues)
                }
                (None, adapter) => {
                    if sources.base.is_some() {
                        return Err(Error::new(
                            "the checkpoint is a base release, which continues none, and the \
                             deployment states a base",
                        ));
                    }
                    match adapter {
                        Some(contract) => {
                            let network = config::student_network(contract)?;
                            (vec![network], Some(network), false)
                        }
                        None => (networks(checkpoint)?, None, false),
                    }
                }
            };

        // Each component's precision: a packed export's calibration, which takes no policy, or
        // the deployment's policy.
        let precisions = match sidecar(checkpoint, precision::MANIFEST)? {
            Some(_) if !quantization.is_empty() => {
                return Err(Error::new(format!(
                    "`quantization = {quantization}`: checkpoint format 'modelopt_nvfp4' owns its \
                     numerical configuration (its `{}` states each module's representation); \
                     drop `quantization`",
                    precision::MANIFEST
                )));
            }
            Some(manifest) => precision::calibrated(&manifest)?,
            None => precision::converted(quantization, &held)?,
        };
        let precise = |name: &str| precisions.get(name).cloned().unwrap_or(Precision::Dense);

        let mut components: Vec<Component> = COMPONENTS
            .iter()
            .map(|&(name, weights)| Component {
                name: name.to_owned(),
                weights,
                // A student's schedulers are the export's, the rest of its pipeline the base's.
                base: from_base && !STUDENT.contains(&name),
                adapted: false,
                precision: precise(name),
            })
            .collect();
        for network in held.iter().copied() {
            if !declared.iter().any(|name| name == network) && !from_base {
                return Err(Error::new(format!(
                    "{PIPELINE_INDEX} declares no `{network}`, the network the checkpoint serves"
                )));
            }
            components.push(Component {
                name: network.to_owned(),
                weights: true,
                base: false,
                adapted: adapted == Some(network),
                precision: precise(network),
            });
        }
        Ok(components)
    }

    fn open(checkpoint: &Checkpoint, stages: Option<&[String]>) -> Result<Self> {
        let networks = networks(checkpoint)?;
        let stated = tasks(&networks);
        let (tasks, refusal) = match served_tasks(&stated, stages) {
            Ok(tasks) => (tasks, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
        let places =
            |name: &str| stages.is_none_or(|stages| stages.iter().any(|stage| stage == name));
        let places_network = stages.is_none_or(|stages| {
            [TRANSFORMER, TRANSFORMER_REF]
                .into_iter()
                .any(|network| stages.iter().any(|stage| stage == network))
        });

        // The checkpoint the rules are opened over presents the network the rank's stages
        // place (every network the checkpoint holds when they place the whole pipeline), whose
        // configuration a layout is sized by; a rank that places none reads none.
        let denoiser = match places_network {
            true => {
                let config = DenoiserConfig::read(checkpoint)?;
                Some((config.network, config))
            }
            false => None,
        };
        let encoders =
            tasks.iter().any(|task| task.conditioned()) && places(LATENT_ENCODER) && places_network;

        let text: Value = serde_json::from_slice(&checkpoint.file("text_encoder/config.json")?)?;
        let text_width = text
            .get("text_config")
            .unwrap_or(&text)
            .get("hidden_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::new("text_encoder/config.json states no hidden_size"))?
            as u32;
        let image = sidecar(checkpoint, "processor/preprocessor_config.json")?;
        let patch_norm = match &image {
            Some(image) => pixel_norm(image)?,
            None => PixelNorm {
                mean: [0.5; 3],
                std: [0.5; 3],
            },
        };
        let processor = match (
            &image,
            sidecar(checkpoint, "processor/video_preprocessor_config.json")?,
        ) {
            (Some(image), Some(video)) => Some(
                ProcessorConfig::from_values(image, &video)
                    .map_err(|error| Error::new(format!("the checkpoint's processor: {error}")))?,
            ),
            _ => None,
        };
        let vae: Value = serde_json::from_slice(&checkpoint.file("vae/config.json")?)?;
        let audio: Value = serde_json::from_slice(&checkpoint.file("audio_vae/config.json")?)?;

        Ok(Self {
            tasks,
            refusal,
            denoiser,
            places_network,
            encoders,
            text_width,
            vision: VisionPatches::read(&text),
            processor,
            patch_norm,
            latent_channels: vae
                .get("latent_channels")
                .and_then(Value::as_u64)
                .ok_or_else(|| Error::new("vae/config.json states no latent_channels"))?
                as u32,
            audio_rates: audio
                .get("decoder_rates")
                .and_then(Value::as_array)
                .map(|rates| {
                    rates
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|rate| rate as u32)
                        .collect()
                })
                .ok_or_else(|| Error::new("audio_vae/config.json states no decoder_rates"))?,
        })
    }

    /// A conditioned request reads its media, its prompt is encoded with the vision features of
    /// its conditions, its latents are prepared (encoding its condition latents) and denoised one
    /// step per call, its video is decoded in rounds of media units spliced onto each other and
    /// its soundtrack once, each decoded round and the track are encoded, and the encoded rounds
    /// are muxed into the artifact.
    ///
    /// The release holds two networks (the base and the reference-conditioned one), of which a
    /// deployment places one; the condition encoders are what a latent preparation computes
    /// with; the audio decoder decodes a request's track whole, on its block's first rank.
    fn pipeline(&self) -> Pipeline {
        use Extent::{Request, Unit};
        use Phase::{
            AudioDecode, AudioEncode, Denoise, LatentPrepare, MediaRead, Mux, TextEncode,
            VideoDecode, VideoEncode,
        };

        let product = |product, writer, reader, extent| ProductSpec {
            product,
            writer,
            reader,
            extent,
        };
        let block = |name: &str, phases: &[Phase], partition, components: &[&str]| Block {
            name: name.to_owned(),
            phases: phases.to_vec(),
            partition,
            components: components.iter().map(|name| (*name).to_owned()).collect(),
        };
        Pipeline {
            phases: vec![
                MediaRead,
                TextEncode,
                LatentPrepare,
                Denoise,
                VideoEncode,
                AudioEncode,
                VideoDecode,
                AudioDecode,
                Mux,
            ],
            products: vec![
                product(Product::ConditionPixels, MediaRead, LatentPrepare, Request),
                product(Product::ConditionSamples, MediaRead, LatentPrepare, Request),
                product(Product::VisionPixels, MediaRead, TextEncode, Request),
                product(Product::Conditioning, TextEncode, LatentPrepare, Request),
                product(Product::VideoLatents, Denoise, VideoDecode, Request),
                product(Product::AudioLatents, Denoise, AudioDecode, Request),
                product(Product::VideoUnits, VideoDecode, VideoEncode, Request),
                product(Product::VideoTail, VideoDecode, VideoDecode, Unit),
                product(Product::EncodedUnits, VideoEncode, Mux, Unit),
                product(Product::AudioSamples, AudioDecode, AudioEncode, Request),
            ],
            blocks: vec![
                block(
                    TEXT_ENCODER,
                    &[TextEncode],
                    Partition::Group,
                    &["text_encoder"],
                ),
                block(
                    TRANSFORMER,
                    &[LatentPrepare, Denoise],
                    Partition::Group,
                    &[TRANSFORMER],
                ),
                block(
                    TRANSFORMER_REF,
                    &[LatentPrepare, Denoise],
                    Partition::Group,
                    &[TRANSFORMER_REF],
                ),
                block(
                    VIDEO_DECODER,
                    &[VideoDecode],
                    Partition::Units { carries: true },
                    &["vae"],
                ),
                block(
                    AUDIO_DECODER,
                    &[AudioDecode],
                    Partition::First,
                    &["audio_vae"],
                ),
                block(
                    LATENT_ENCODER,
                    &[],
                    Partition::With(LatentPrepare),
                    &["vae", "audio_vae"],
                ),
            ],
        }
    }

    /// The most rows any task the placed network serves reserves.
    fn condition_capacity(&self) -> Result<u32> {
        let tasks = self.served()?;
        let mut rows = 0;
        for task in tasks {
            let (_, denoiser) = self.denoiser.as_ref().ok_or_else(|| {
                Error::new(format!(
                    "the checkpoint holds no {} network",
                    network(*task)
                ))
            })?;
            rows = rows.max(condition_capacity(denoiser, *task)?);
        }
        Ok(rows)
    }

    fn text_width(&self) -> u32 {
        self.text_width
    }

    /// The refiner projects the encoder's features into the stack's width.
    fn conditioning_width(&self) -> Option<u32> {
        self.denoiser
            .as_ref()
            .map(|(_, denoiser)| denoiser.transformer.hidden_size)
    }

    /// FP32: the reference keeps its trajectory in FP32 and rounds only inside the network.
    fn sample_type(&self) -> DType {
        DType::F32
    }

    /// FP16: the type the reference casts its decoded clip to and blends it in.
    fn raster_type(&self) -> DType {
        DType::F16
    }

    fn waveform_type(&self) -> DType {
        DType::F32
    }

    fn audio_rate(&self) -> u32 {
        AUDIO_SAMPLE_RATE
    }

    fn frame_rate(&self) -> u32 {
        FPS
    }

    /// One decode decodes the decoder's window of latent frames, each covering the VAE's
    /// temporal compression of output frames.
    fn decode_window(&self) -> u32 {
        self.clips().window() * TEMPORAL_COMPRESSION
    }

    /// The video encoder reads planar pixels normalized by the ImageNet statistics, the vision
    /// tower patch rows by the processor's statistics in BF16, its weights' type, and the audio
    /// encoder channel rows padded to whole latent hops.
    fn format(&self) -> Result<MediaFormat> {
        let vision = self.vision.ok_or_else(|| {
            Error::new("the text encoder states no vision tower, so no condition presents patches")
        })?;
        Ok(MediaFormat {
            pixels: PIXEL_NORM,
            patches: PatchFormat {
                side: vision.side,
                temporal: vision.temporal,
                merge: vision.merge,
                channels: vision.channels,
                norm: self.patch_norm,
                dtype: DType::Bf16,
            },
            audio: AudioFormat {
                channels: AUDIO_CHANNELS,
                hop: u64::from(AUDIO_HOP),
            },
        })
    }

    fn timeline(&self, seconds: f64) -> Result<u32> {
        timeline(seconds)
    }

    /// Every frame count of the frame rule from the shortest duration request processing admits
    /// to the least covering `seconds`.
    fn timelines(&self, seconds: f64) -> Result<Vec<u32>> {
        let (shortest, longest) = (timeline(MIN_SECONDS)?, timeline(seconds)?);
        Ok((shortest..=longest)
            .step_by(FRAMES.clip_frames as usize)
            .collect())
    }

    fn video_units(&self, frames: u32) -> Result<Vec<u32>> {
        Ok(self
            .clips()
            .splices(frames)?
            .into_iter()
            .map(|splice| splice.keep)
            .collect())
    }

    fn resolutions(&self) -> Result<Vec<(u32, u32)>> {
        Ok(resolutions()?
            .into_iter()
            .map(|served| (served.resolution.width, served.resolution.height))
            .collect())
    }

    /// `t2va` carries no condition; `fl2va` anchors the first frame, the last or both, each a
    /// keyframe at the resolution presented in the prompt; `ref2va` carries references of the
    /// client's media, each image and video presented in the prompt, up to the declared limits.
    fn requests(&self) -> Result<Vec<RequestKind>> {
        Ok(self
            .served()?
            .iter()
            .map(|task| match task {
                VideoTask::TextToVideoAudio => RequestKind {
                    roles: Vec::new(),
                    media: ConditionMedia::None,
                    vision_blocks: 0,
                },
                VideoTask::FirstLastToVideoAudio => RequestKind {
                    roles: vec![ConditionRole::FirstFrame, ConditionRole::LastFrame],
                    media: ConditionMedia::Resolution,
                    vision_blocks: 2,
                },
                VideoTask::ReferenceToVideoAudio => RequestKind {
                    roles: vec![ConditionRole::Reference],
                    media: ConditionMedia::Client,
                    vision_blocks: (REFERENCE_LIMITS.images + REFERENCE_LIMITS.videos)
                        .clamp(1, REFERENCE_LIMITS.total.max(1)),
                },
            })
            .collect())
    }

    fn capacity_unit(&self) -> Result<u32> {
        Ok(capacity_unit(self.placed("no layout is sized")?))
    }

    /// A condition row is one latent patch of one latent frame, which covers up to a clip's
    /// frames over its latent frames; a track's latent step is two rows.
    fn condition_bounds(&self, capacity: &LayoutCapacity) -> ConditionBounds {
        let rows = match self.places_network && self.encoders {
            true => capacity.condition_rows,
            false => 0,
        };
        let frames = FRAMES.clip_frames.div_ceil(FRAMES.clip_latent_frames);
        let merge = self.vision.map_or(1, |vision| vision.merge);

        ConditionBounds {
            rows,
            pixels: rows.saturating_mul(PATCH_PIXELS * PATCH_PIXELS * frames),
            samples: (rows / AUDIO_CHANNELS).saturating_mul(AUDIO_HOP),
            patches_per_token: merge * merge,
        }
    }

    /// A keyframe is prepared as request processing prepares it, fitted to the resolution, and
    /// takes the tiles its patches pack into; a reference takes the tiles of its own extents.
    fn condition_rows(
        &self,
        conditions: &[ConditionShape],
        (width, height): (u32, u32),
        capacity: &LayoutCapacity,
    ) -> Result<u32> {
        let denoiser = self.placed("no condition is laid out")?;
        let packing = self.packing(denoiser, capacity)?;
        let resolution = scheduling::processing::video::Resolution { width, height };

        let mut rows: u32 = 0;
        for (order, condition) in conditions.iter().enumerate() {
            let taken = if condition.role == ConditionRole::Reference {
                reference_rows(condition, &packing)
            } else {
                let image = processing::ImageMetadata {
                    width: condition.width,
                    height: condition.height,
                };
                let prepared = PreparedCondition::keyframe(
                    order,
                    condition.role,
                    &image,
                    resolution,
                    order,
                    true,
                    self.processor()?,
                )
                .map_err(|error| Error::new(format!("a keyframe of {width}x{height}: {error}")))?;
                processing::minimax_h3::condition_rows(&[prepared], resolution, &packing)
            };
            rows = rows.saturating_add(taken);
        }
        Ok(rows)
    }

    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionShape>> {
        let denoiser = self.placed("no condition is laid out")?;
        if !self.served()?.contains(&VideoTask::ReferenceToVideoAudio) {
            return Ok(Vec::new());
        }
        Ok(largest_references(
            resolution,
            frames,
            rows,
            &self.packing(denoiser, capacity)?,
        ))
    }

    /// A placeholder is the tower's image token, and the processor merges its patches in squares
    /// of its merge side.
    fn vision_tokens(&self) -> Result<VisionTokens> {
        let processor = self.processor()?;
        let vision = self.vision.ok_or_else(|| {
            Error::new(
                "the text encoder states no vision tower, so no prompt presents a vision block",
            )
        })?;
        Ok(VisionTokens {
            placeholder: vision.placeholder,
            merge: processor.merge_size.max(1),
        })
    }

    fn vision_grid(&self, width: u32, height: u32) -> Result<[u32; 3]> {
        let grid = self
            .processor()?
            .image_grid(height, width)
            .map_err(|error| Error::new(format!("a keyframe of {width}x{height}: {error}")))?;
        Ok([grid.t, grid.h, grid.w])
    }

    /// The tasks of the placed network, its fixed schedule and shifts, the deployment's
    /// resolutions, the reference limits and the condition packing of the capacity.
    fn description(&self, sizes: &[(u32, u32)], capacity: &LayoutCapacity) -> Result<Description> {
        let denoiser = self.placed("it serves no task")?;
        let tasks = self.served()?.to_vec();
        let steps = denoiser.schedule.num_steps() as u32;

        let info = DenoiserInfo {
            tasks: tasks.clone(),
            schedule_points: steps + 1,
            video_shift: f64::from(denoiser.schedule.shifts.0),
            audio_shift: f64::from(denoiser.schedule.shifts.1),
            resolutions: served_resolutions(sizes)?,
            references: if tasks.contains(&VideoTask::ReferenceToVideoAudio) {
                REFERENCE_LIMITS
            } else {
                ReferenceLimits::default()
            },
            condition_packing: self.packing(denoiser, capacity)?,
        };
        info.validate()
            .map_err(|reason| Error::new(format!("the denoiser's description: {reason}")))?;

        Ok(Description {
            takes_conditions: tasks.iter().any(|task| task.conditioned()),
            denoise_steps: steps,
            details: info.encode(),
        })
    }

    /// One row per prompt token: a keyframe's merged patches replace its placeholders.
    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> EncoderLayout {
        EncoderLayout {
            rows: tokens,
            tokens,
            images: images.to_vec(),
        }
    }

    /// The layout a request is served in: its frames and sides snapped, the deployment's text
    /// capacity, and the condition rows of the rung the request states (the capacity when it
    /// states none, and none for a request without conditions, whose rows would be empty rows of
    /// every projection and attention of every step).
    fn layout(&self, request: &VideoRequest, capacity: &LayoutCapacity) -> Result<Layout> {
        let denoiser = self.placed("no request is laid out")?;
        if request.width == 0 || request.height == 0 {
            return Err(Error::new(format!(
                "a {}x{} request has no resolution",
                request.width, request.height
            )));
        }
        let condition_rows = match task_of(request) {
            VideoTask::TextToVideoAudio => 0,
            _ => request.condition_rows.unwrap_or(capacity.condition_rows),
        };
        let laid = packing::layout(
            &packed_request(request),
            &denoiser.transformer,
            capacity.text_rows,
            condition_rows,
        );
        let latent = |latent: packing::Latent| LatentShape {
            channels: latent.channels,
            frames: latent.frames,
            height: latent.height,
            width: latent.width,
        };
        Ok(Layout {
            video: latent(laid.video),
            audio: Some(latent(laid.audio)),
            text_rows: laid.text_rows,
            condition_rows: laid.condition_rows,
            condition_elements: laid.condition_elements,
        })
    }

    /// The steps of the checkpoint's schedule, for a task the network serves. Every H3 task
    /// shares one grid, so a task the checkpoint does not serve is refused by name.
    fn schedule(&self, request: &VideoRequest) -> Result<Vec<Step>> {
        let denoiser = self.placed("no request is scheduled")?;
        let task = task_of(request);
        if !self.served()?.contains(&task) {
            return Err(Error::new(format!(
                "this checkpoint serves {:?} and not {task:?}",
                self.tasks
            )));
        }
        let sigmas = &denoiser.schedule.video_sigmas;
        let count = sigmas.len().saturating_sub(1) as u32;
        Ok(sigmas
            .windows(2)
            .zip(0..)
            .map(|(pair, index)| Step {
                index,
                count,
                sigma: pair[0],
                sigma_next: pair[1],
            })
            .collect())
    }

    /// The pieces of a request's conditions in packed order: keyframes, then references. A
    /// visual piece draws its anchoring noise at its own latent shape, the draws leading the
    /// request's stream in packed order; an audio reference draws none.
    fn condition_pieces(
        &self,
        request: &VideoRequest,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionPiece>> {
        let layout = self.layout(request, capacity)?;
        check(request, &layout)?;
        let channels = self
            .placed("no condition is prepared")?
            .transformer
            .video_channels;

        let mut offset = 0_u64;
        let mut pieces = Vec::with_capacity(request.conditions.len());
        for index in packing::condition_order(&packed_request(request)) {
            let shape = &request.conditions[index];
            let (audio_rows, rows) = condition_rows(shape);
            let [frames, patch_rows, patch_columns] = token_grid(shape);
            let draw = (frames > 0).then_some(LatentShape {
                channels,
                frames,
                height: patch_rows * config::PATCH_SIDE,
                width: patch_columns * config::PATCH_SIDE,
            });

            let track = if shape.audio_samples > 0 {
                if !self.encoders {
                    return Err(Error::new(
                        "a request carries a soundtrack and this deployment places no condition \
                         encoder",
                    ));
                }
                let padded = u64::from(shape.audio_samples).div_ceil(u64::from(AUDIO_HOP))
                    * u64::from(AUDIO_HOP);
                Some(vec![AUDIO_CHANNELS as usize, 1, padded as usize])
            } else {
                None
            };

            pieces.push(ConditionPiece {
                condition: index as u32,
                role: shape.role,
                rows,
                audio_rows,
                pixels: draw.map(|_| {
                    vec![
                        PIXEL_CHANNELS,
                        shape.frames as usize,
                        shape.height as usize,
                        shape.width as usize,
                    ]
                }),
                track,
                draw,
                draw_offset: offset,
            });
            offset += draw.map_or(0, |draw| {
                u64::from(draw.channels)
                    * u64::from(draw.frames)
                    * u64::from(draw.height)
                    * u64::from(draw.width)
            });
        }
        Ok(pieces)
    }

    /// One row per voxel of every 256-pixel tile: a tile's rectangle of every frame of the clip,
    /// tile after tile.
    fn latent_rows(&self, layout: &Layout) -> Result<Option<Vec<u32>>> {
        let spatial = LATENT_COMPRESSION as usize;
        let LatentShape {
            frames,
            height,
            width,
            ..
        } = layout.video;
        let (height, width) = (height as usize, width as usize);
        let rows = vae::tile_ranges(height * spatial, spatial, spatial);
        let columns = vae::tile_ranges(width * spatial, spatial, spatial);
        Ok(Some(vae::tile_voxels(
            &rows,
            &columns,
            (frames as usize, height, width),
        )))
    }

    /// Clip `k` decodes the latent frames from `5k`: five that advance the timeline, and two the
    /// next clip's window also reads.
    fn clip_start(&self, clip: u32) -> u32 {
        clip * self.clips().advance
    }

    fn layout_of(&self, clip: Clip) -> Result<Layout> {
        let (spatial, temporal) = (LATENT_COMPRESSION, TEMPORAL_COMPRESSION);
        let whole = |extent: u32, ratio: u32| extent > 0 && extent.is_multiple_of(ratio);
        if !whole(clip.frames, temporal)
            || !whole(clip.height, spatial)
            || !whole(clip.width, spatial)
        {
            return Err(Error::new(format!(
                "a {}x{} raster of {} frame(s) is not whole latent cells of {spatial} pixels and \
                 {temporal} frames",
                clip.width, clip.height, clip.frames
            )));
        }
        Ok(Layout {
            video: LatentShape {
                channels: self.latent_channels,
                frames: clip.frames / temporal,
                height: clip.height / spatial,
                width: clip.width / spatial,
            },
            audio: None,
            text_rows: 0,
            condition_rows: 0,
            condition_elements: 0,
        })
    }

    /// The track's latent frames times the product of the vocoder's rates, in stereo.
    fn pcm_window(&self, audio: &LatentShape) -> Result<(u64, u32)> {
        let samples = self
            .audio_rates
            .iter()
            .fold(u64::from(audio.frames), |samples, rate| {
                samples * u64::from(*rate)
            });
        Ok((samples, AUDIO_CHANNELS))
    }

    fn pixel_norm(&self) -> PixelNorm {
        PIXEL_NORM
    }

    fn splices(&self, frames: u32) -> Result<Vec<Splice>> {
        self.clips().splices(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A video is `17n + 5` frames, and a duration is served by the least such count covering
    /// it; a duration of no frame is refused.
    #[test]
    fn a_duration_aligns_to_the_least_frame_count_covering_it() {
        assert_eq!(timeline(4.0).unwrap(), 107);
        assert_eq!(timeline(5.0).unwrap(), 124);
        assert_eq!(timeline(15.0).unwrap(), 362);
        assert_eq!(timeline(0.5).unwrap(), 22, "one clip and its tail");
        assert!(timeline(0.0).is_err());
        assert!(timeline(f64::NAN).is_err());
    }

    /// A deployment that places the whole pipeline serves what the checkpoint states when that
    /// is one network's; one that places a network serves its tasks; a group that places no
    /// network serves every task; blocks that name no network of the checkpoint serve none.
    #[test]
    fn the_placed_network_chooses_the_tasks() {
        let both = tasks(&[TRANSFORMER, TRANSFORMER_REF]);
        let placed = |names: &[&str]| -> Vec<String> {
            names.iter().map(|name| (*name).to_owned()).collect()
        };

        assert_eq!(
            served_tasks(&tasks(&[TRANSFORMER]), None).unwrap(),
            [
                VideoTask::TextToVideoAudio,
                VideoTask::FirstLastToVideoAudio
            ]
        );
        assert!(served_tasks(&both, None).is_err());
        assert_eq!(
            served_tasks(&both, Some(&placed(&["transformer_ref", "text_encoder"]))).unwrap(),
            [VideoTask::ReferenceToVideoAudio]
        );
        assert_eq!(
            served_tasks(&both, Some(&placed(&["text_encoder"]))).unwrap(),
            both
        );
        assert!(served_tasks(&tasks(&[TRANSFORMER]), Some(&placed(&["transformer_ref"]))).is_err());
    }

    /// A timeline of `n` clips writes clip `i` from frame `17 i`, fades every clip but the first
    /// against its predecessor and keeps the last clip's tail.
    #[test]
    fn a_timeline_is_body_clips_and_one_kept_tail() {
        let clips = Clips {
            body: FRAMES.clip_frames,
            padding: FRAMES.token_drop(),
            overlap: FRAMES.tail_frames(),
            advance: FRAMES.clip_latent_frames,
        };
        let splices = clips.splices(56).unwrap();
        assert_eq!(splices.len(), 3);
        assert_eq!((splices[0].first, splices[0].overlap), (0, 0));
        assert_eq!(splices[2].first, 34);
        assert_eq!(splices[2].keep, 17 + FRAMES.tail_frames());
        assert!(clips.splices(23).is_err());
    }

    /// The largest references a rung of OmniRef's tiling holds: an image, a video with its
    /// soundtrack and a track alone, none taking more rows than the rung.
    #[test]
    fn a_rung_holds_the_largest_reference_of_each_form() {
        let packing = ConditionPacking::tiled(49_152, 128, [4, 4, 8]).unwrap();
        for rows in [1024, 49_152] {
            let references = largest_references((1344, 768), 107, rows, &packing);
            let forms: Vec<(bool, bool)> = references
                .iter()
                .map(|reference| (reference.frames > 0, reference.audio_samples > 0))
                .collect();
            assert_eq!(
                forms,
                [(true, false), (true, true), (false, true)],
                "{rows}"
            );
            for reference in &references {
                assert!(reference_rows(reference, &packing) <= rows);
            }
        }
        let widest = largest_references((1344, 768), 107, 49_152, &packing);
        assert_eq!((widest[0].height, widest[0].width), (2048, 8192));
        assert_eq!(
            (widest[1].frames, widest[1].width, widest[1].height),
            (107, 1344, 768)
        );
    }
}
