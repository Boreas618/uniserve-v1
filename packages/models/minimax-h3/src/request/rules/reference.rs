//! Reference validation, task selection, sizing options, and image/video reference preparation
//! rules for MiniMax-H3 requests.

use layers::vision::{ProcessorConfig, sample_frames};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::duration::{AudioClip, audio_clip, start_offset};
use super::{REFERENCES, Vision};
use crate::request::video::media::{AudioMetadata, MediaMetadata, VideoMetadata};
use crate::request::video::{InputError, Reference, ReferenceKind, Resolution, VideoConfig};
use crate::request::{FPS, FRAMES, RESOLUTION_RULE, ReferenceLimits, VideoTask};

/// The keyframe sets a request may anchor, by the generated frames their `frame_index` values
/// name: the first, the last, or both. A `ref2va` request may also anchor none.
pub const KEYFRAME_ANCHORS: [&[i64]; 3] = [&[0], &[-1], &[0, -1]];
/// The frame rates a reference video may run at, the lowest and the highest, each as
/// `(numerator, denominator)` frames per second: from 23.976 (film at NTSC rates, 24000/1001, to
/// three decimals) to 60, both included.
pub const REFERENCE_FRAME_RATES: [(u64, u64); 2] = [(2997, 125), (60, 1)];

/// Refuses the request's reference `index` with `message`.
pub(crate) fn reference(index: usize, message: impl Into<String>) -> InputError {
    InputError::invalid(format!("{REFERENCES}[{index}]"), message)
}

/// The task a request's references select: none is `t2va`, image keyframes alone (`frame_index` 0
/// or -1) are `fl2va`, and any reference without a frame index makes it `ref2va`.
pub fn task(request: &VideoConfig) -> VideoTask {
    let keyframes = request.references.iter().filter(|r| is_keyframe(r)).count() as u32;
    let references = request.references.len() as u32 - keyframes;
    VideoTask::of(keyframes, 0, references)
}

/// Whether a reference anchors a generated frame: a keyframe states the frame it anchors.
pub(crate) fn is_keyframe(reference: &Reference) -> bool {
    reference.frame_index.is_some()
}

/// The MiniMax-H3 processor's options a deployment states (`mm_processor_kwargs`); an option of
/// another name is refused.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessorOptions {
    /// Short edge, in pixels, an image reference is encoded at, at most; the edge the denoiser
    /// declares when absent.
    reference_image_short_edge: Option<u32>,
    /// Whether a reference smaller than its encoding size is enlarged to it; false when absent.
    #[serde(default)]
    enlarge_references: bool,
}

/// How a deployment sizes the references of a `ref2va` request: the MiniMax-H3 processor's options
/// (`mm_processor_kwargs`), within what the denoiser declares ([`ReferenceLimits`]).
///
/// A reference is only ever reduced by default: an image whose short edge exceeds
/// `image_short_edge` scales down to it, and a video with more pixels than the resolution of its aspect
/// scales down to that resolution, while smaller references keep their own size on the resolution grid. The
/// released pipeline also enlarges smaller ones to those sizes, which `enlarge` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceSizing {
    /// Short edge, in pixels, an image reference is encoded at, at most: a multiple of the resolution
    /// grid up to the edge the denoiser declares.
    pub image_short_edge: u32,
    /// Whether a reference smaller than its encoding size is enlarged to it: an image to
    /// `image_short_edge` and a video to the resolution of its aspect.
    pub enlarge: bool,
}

impl ReferenceSizing {
    /// The sizing a deployment's processor options state: `reference_image_short_edge`, by default
    /// the edge the denoiser declares, and `enlarge_references`, by default false.
    ///
    /// # Errors
    ///
    /// An option this processor does not take, a value of the wrong type, or a short edge off the
    /// resolution grid or beyond the declared edge, for a denoiser that takes image references.
    pub fn from_options(
        options: &Map<String, Value>,
        limits: &ReferenceLimits,
    ) -> Result<Self, String> {
        let options = ProcessorOptions::deserialize(&Value::Object(options.clone()))
            .map_err(|error| error.to_string())?;
        let sizing = Self {
            image_short_edge: options
                .reference_image_short_edge
                .unwrap_or(limits.image_short_edge),
            enlarge: options.enlarge_references,
        };

        // A denoiser that takes no image reference sizes none.
        let (edge, largest, multiple) = (
            sizing.image_short_edge,
            limits.image_short_edge,
            RESOLUTION_RULE.multiple,
        );
        if limits.images > 0
            && (!edge.is_multiple_of(multiple) || !(multiple..=largest).contains(&edge))
        {
            return Err(format!(
                "a reference image short edge must be a multiple of {multiple} from {multiple} to \
                 {largest} pixels, got {edge}"
            ));
        }
        Ok(sizing)
    }
}

/// The frames of a reference video the request conditions on and its soundtrack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VideoClip {
    /// The resolution of the video's own display aspect the frames are put on.
    pub resolution: Resolution,
    /// Frames of the output-rate timeline skipped at the start.
    pub start_frame: u32,
    /// Output-rate frames kept after the start offset, at most the generated frame count; the
    /// conditioner samples these.
    pub frames: u32,
    /// The leading frames the VAE encodes, a frame count of [`FRAMES`].
    pub vae_frames: u32,
    /// The video's soundtrack, when it has one.
    pub soundtrack: Option<AudioClip>,
}

/// The size an image reference is encoded at.
///
/// An image whose short edge exceeds `sizing.image_short_edge` scales down to it; a smaller one
/// keeps its size, or scales up to that edge under `sizing.enlarge`. Each side then rounds half to
/// even to the resolution grid. Unlike the resolution rule there is no area cap.
///
/// # Errors
///
/// When the image lies outside the resolution rule's aspects.
pub fn reference_image_size(
    width: u32,
    height: u32,
    sizing: &ReferenceSizing,
) -> Result<Resolution, String> {
    let rule = &RESOLUTION_RULE;
    if !rule.admits(width, height) {
        let ((narrow_w, narrow_h), (wide_w, wide_h)) = (rule.narrowest, rule.widest);
        return Err(format!(
            "a reference image must lie within {narrow_w}:{narrow_h} and {wide_w}:{wide_h}, got \
             {width}x{height}"
        ));
    }
    let mut scale = f64::from(sizing.image_short_edge) / f64::from(width.min(height));
    if !sizing.enlarge {
        scale = scale.min(1.0);
    }
    Ok(Resolution {
        width: rule.nearest_multiple(f64::from(width) * scale),
        height: rule.nearest_multiple(f64::from(height) * scale),
    })
}

/// Sizes a reference video and the conditioner's view of it.
///
/// The video is resampled to [`FPS`] (each frame held until the slot of the next), its first
/// `floor(s * FPS + 0.5)` frames are skipped and the rest is truncated to the generated frame
/// count, on the resolution of its own display aspect. A video with fewer pixels than that resolution keeps
/// its own displayed size, each side rounded half to even to the resolution grid, unless
/// `sizing.enlarge` scales it up to the resolution. Its soundtrack is offset by the same start and
/// sized like an audio reference.
///
/// # Errors
///
/// When the display aspect lies outside the resolution rule's aspects, fewer than the frame rule's
/// fewest frames remain after the offset, or the soundtrack or the conditioner's processor refuses.
pub fn video_reference(
    media: &VideoMetadata,
    start_seconds: f64,
    frames: u32,
    sizing: &ReferenceSizing,
    vision: &ProcessorConfig,
) -> Result<(VideoClip, Vision), String> {
    let rule = &RESOLUTION_RULE;
    // Display sizes stay far below 2^53, so the conversions are exact.
    let mut size = rule
        .resolution(media.display_width as f64, media.display_height as f64)
        .map_err(|error| format!("the video's {error}"))?;
    let pixels = |width: u32, height: u32| u64::from(width) * u64::from(height);
    if !sizing.enlarge && pixels(media.width, media.height) < pixels(size.width, size.height) {
        size = Resolution {
            width: rule.nearest_multiple(f64::from(media.width)),
            height: rule.nearest_multiple(f64::from(media.height)),
        };
    }

    let (numerator, denominator) = (
        u64::from(media.frame_rate.numerator),
        u64::from(media.frame_rate.denominator),
    );
    let [(low, low_per), (high, high_per)] = REFERENCE_FRAME_RATES;
    // Compared as fractions, exactly: `n / d >= low / low_per` and `n / d <= high / high_per`.
    if numerator * low_per < low * denominator || numerator * high_per > high * denominator {
        return Err(format!(
            "a reference video must run at {:.3} to {} frames per second, got {:.3}",
            low as f64 / low_per as f64,
            high as f64 / high_per as f64,
            numerator as f64 / denominator as f64
        ));
    }
    let source_rate =
        f64::from(media.frame_rate.numerator) / f64::from(media.frame_rate.denominator);
    let fps = f64::from(FPS);
    // The timeline ends at the output-rate slot the stream's end rounds to; a stream at the output
    // rate keeps its frames, as `fps / source_rate` is then exactly one.
    let timeline = (media.frames as f64 * (fps / source_rate) + 0.5).floor() as u64;
    let start_frame = start_offset(start_seconds, fps);
    let available = timeline.saturating_sub(start_frame);
    let too_short = || {
        format!(
            "a reference video needs at least {} frames at {FPS} fps after start_time_seconds, \
             got {available}",
            FRAMES.min_frames
        )
    };
    if available < u64::from(FRAMES.min_frames) {
        return Err(too_short());
    }
    // At most the generated frames, which a `u32` counts.
    let kept = u32::try_from(available.min(u64::from(frames)))
        .map_err(|_| "a reference clip longer than a frame count holds".to_owned())?;
    // The VAE encodes the leading frames that form a frame count of its rule.
    let vae_frames = FRAMES.align_down(kept).ok_or_else(too_short)?;
    let soundtrack = media
        .soundtrack
        .as_ref()
        .map(|track| audio_clip(track, start_seconds, frames))
        .transpose()?;

    let (frame_indices, block_timestamps) =
        sample_frames(kept, vision.temporal_patch_size, FPS).map_err(|error| error.to_string())?;
    // Distinct indices below `kept`, so a `u32` counts them.
    let sampled = u32::try_from(frame_indices.len())
        .map_err(|_| "more vision samples than a frame count holds".to_owned())?;
    let grid = vision
        .video_grid(sampled, size.height, size.width)
        .map_err(|error| error.to_string())?;
    let clip = VideoClip {
        resolution: size,
        start_frame: u32::try_from(start_frame).map_err(|_| {
            format!("start_time_seconds skips {start_frame} frames, more than a frame count holds")
        })?,
        frames: kept,
        vae_frames,
        soundtrack,
    };
    let seen = Vision::Video {
        grid,
        block_tokens: vision.block_tokens(grid),
        frame_indices,
        block_timestamps,
    };
    Ok((clip, seen))
}

/// Checks that the probed media is the reference's kind.
pub(crate) fn check_media(
    index: usize,
    reference_: &Reference,
    media: &MediaMetadata,
) -> Result<(), InputError> {
    let fits = matches!(
        (reference_.kind, media),
        (ReferenceKind::Image, MediaMetadata::Image(_))
            | (ReferenceKind::Video, MediaMetadata::Video(_))
            | (ReferenceKind::Audio, MediaMetadata::Audio(_))
    );
    if !fits {
        return Err(reference(
            index,
            format!("the media is not {}", reference_.kind.name()),
        ));
    }
    Ok(())
}

/// The soundtrack a reference conditions on, if any.
pub(crate) fn soundtrack<'a>(
    reference_: &Reference,
    media: &'a MediaMetadata,
) -> Option<&'a AudioMetadata> {
    if is_keyframe(reference_) {
        return None;
    }
    match media {
        MediaMetadata::Audio(audio) => Some(audio),
        MediaMetadata::Video(video) => video.soundtrack.as_ref(),
        MediaMetadata::Image(_) => None,
    }
}

/// Checks each reference's fields, then the task's counts and keyframe order.
pub(crate) fn check_references(
    task: VideoTask,
    references: &[Reference],
    limits: &ReferenceLimits,
) -> Result<(), InputError> {
    for (index, reference_) in references.iter().enumerate() {
        let reject = |message: String| Err(reference(index, message));
        if let Some(frame_index) = reference_.frame_index {
            if reference_.kind != ReferenceKind::Image {
                return reject("a keyframe must be an image".to_owned());
            }
            if !KEYFRAME_ANCHORS
                .iter()
                .any(|anchors| anchors.contains(&frame_index))
            {
                return reject(format!(
                    "frame_index must be one of {KEYFRAME_ANCHORS:?}, got {frame_index}"
                ));
            }
        }
        if let Some(start) = reference_.start_time_seconds {
            if is_keyframe(reference_) || reference_.kind != ReferenceKind::Video {
                return reject("start_time_seconds applies to video references only".to_owned());
            }
            if !start.is_finite() || start < 0.0 {
                return reject("start_time_seconds must be finite and >= 0".to_owned());
            }
        }
    }

    let anchors: Vec<i64> = references
        .iter()
        .filter_map(|reference| reference.frame_index)
        .collect();
    let keyframes_valid = KEYFRAME_ANCHORS.contains(&anchors.as_slice());
    if (task == VideoTask::FirstLastToVideoAudio || !anchors.is_empty()) && !keyframes_valid {
        return Err(InputError::invalid(
            REFERENCES,
            format!(
                "keyframe frame_index values must be one of {KEYFRAME_ANCHORS:?}, got {anchors:?}"
            ),
        ));
    }

    if task == VideoTask::ReferenceToVideoAudio {
        let count = |kind: ReferenceKind| {
            references
                .iter()
                .filter(|reference| !is_keyframe(reference) && reference.kind == kind)
                .count()
        };
        let (images, videos, audios) = (
            count(ReferenceKind::Image),
            count(ReferenceKind::Video),
            count(ReferenceKind::Audio),
        );
        // Each limit names what it bounds; the last bounds every kind.
        for (bounded, found, limit) in [
            ("image references", images, limits.images),
            ("video references", videos, limits.videos),
            ("audio references", audios, limits.audios),
            ("references", images + videos + audios, limits.total),
        ] {
            if found > limit as usize {
                return Err(InputError::invalid(
                    REFERENCES,
                    format!("at most {limit} {bounded}, got {found}"),
                ));
            }
        }
        if images + videos == 0 {
            return Err(InputError::invalid(
                REFERENCES,
                "ref2va needs at least one image or video reference",
            ));
        }
    }
    Ok(())
}
