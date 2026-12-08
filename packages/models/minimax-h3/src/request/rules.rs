//! MiniMax-H3 request rules: what a request generates and how every condition is prepared.
//!
//! [`crate::request::H3Processor::prepare`] resolves everything a request implies before any pixel is decoded: the
//! generated resolution and frame count, how every condition is prepared (keyframe fit, reference image
//! size, reference clip at the output frame rate, 32 kHz soundtrack), what the Qwen3-VL conditioner
//! sees of it (vision grids, 2 fps samples and block timestamps), and the denoiser rows of each
//! condition's encoder units. [`crate::request::H3Processor::check`] applies the rules that need no media, so a
//! malformed request is refused before its media are fetched.
//!
//! The arithmetic reproduces the diffusers MiniMax-H3 pipeline and the checkpoint's Qwen3-VL
//! processor operation for operation, in `f64` where they compute in Python floats, so that every
//! rounding lands on the same side. The public API's request contract also asks beyond the
//! pipeline's own inputs, and these rules implement it:
//!
//! - `start_time_seconds` skips the first `floor(s * fps + 0.5)` frames of a reference video's
//!   timeline at the output frame rate and the first `floor(s * rate + 0.5)` samples of its
//!   soundtrack;
//! - a reference video runs at 23.976 to 60 frames per second ([`REFERENCE_FRAME_RATES`]) and needs
//!   at least the fewest frames of the frame rule (one VAE clip and its tail, 22 frames) on that
//!   timeline after the start offset;
//! - `ref2va` keyframes are fitted to the target resolution like `fl2va` ones (the first stretched, a
//!   second cover-cropped) and do not enter the conditioner;
//! - without a stated length, a `ref2va` request whose references carry exactly one soundtrack
//!   lasts as long as that soundtrack after its start offset.

mod duration;
mod reference;
#[cfg(test)]
pub(super) mod tests;

use std::num::NonZeroU32;

use layers::vision::{ProcessorConfig, VisionGrid};
use serde::Serialize;

pub use self::duration::{AudioClip, audio_clip, frame_count};
pub(super) use self::duration::{start_offset, unstated_length};
pub use self::reference::{
    KEYFRAME_ANCHORS, REFERENCE_FRAME_RATES, ReferenceSizing, VideoClip, reference_image_size,
    task, video_reference,
};
pub(super) use self::reference::{
    check_media, check_references, is_keyframe, reference, soundtrack,
};
use super::video::media::ImageMetadata;
use super::video::resolution::{CoverCrop, cover_crop};
use super::video::{
    ConditionInput, ConditionMedia, ConditionRole, ConditionVision, ImageFit, Resolution,
};
use super::{ConditionPacking, FRAMES, PATCH_PIXELS, VideoTask, patch_rows};

/// The public request parameter a refusal of the output size names.
pub const SIZE: &str = "size";
/// The public request parameter a refusal of the prompt names.
pub const PROMPT: &str = "prompt";
/// The public request parameter a refusal of the references as a whole names; a refusal of one
/// reference names `input_references[i]`.
pub const REFERENCES: &str = "input_references";

/// What the conditioner reads of a condition.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Vision {
    /// One image block.
    Image {
        /// The patch grid; `t` is 1.
        grid: VisionGrid,
        /// Vision tokens of the image.
        tokens: u32,
    },
    /// Timestamped video blocks.
    Video {
        /// The patch grid; `t` counts vision blocks.
        grid: VisionGrid,
        /// Vision tokens of each block.
        block_tokens: u32,
        /// The output-rate frames sampled at 2 fps.
        frame_indices: Vec<u32>,
        /// The timestamp label of each block, in seconds.
        block_timestamps: Vec<f64>,
    },
}

/// How a condition's media is prepared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preparation {
    /// A keyframe fitted to the target resolution: stretched onto it (the first keyframe of a
    /// request, `cover_crop` `None`) or cover-cropped.
    Keyframe {
        /// The generated frame it anchors: [`ConditionRole::FirstFrame`] or
        /// [`ConditionRole::LastFrame`].
        role: ConditionRole,
        /// The crop of a following keyframe.
        cover_crop: Option<CoverCrop>,
    },
    /// An image reference resized (LANCZOS) to this size.
    Image(Resolution),
    /// A reference video clip and its soundtrack.
    Video(VideoClip),
    /// An audio reference.
    Audio(AudioClip),
}

/// How one condition is prepared and what it contributes.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedCondition {
    /// Position of the condition in the request.
    pub index: usize,
    /// The preparation of its media.
    pub preparation: Preparation,
    /// The conditioner's view, for conditions it reads.
    pub vision: Option<Vision>,
    /// Denoiser audio condition rows.
    pub audio_rows: u32,
}

impl PreparedCondition {
    /// A keyframe anchoring the frame of `role`, of an image of `image`'s size, fitted to the
    /// generated `resolution`: the request's first keyframe (`order` 0) is stretched onto it and a
    /// following one cover-cropped. An `fl2va` keyframe (`presented`) enters the conditioner at
    /// the resolution's size; a `ref2va` one does not.
    ///
    /// # Errors
    ///
    /// When the processor cannot size the resolution.
    pub fn keyframe(
        index: usize,
        role: ConditionRole,
        image: &ImageMetadata,
        resolution: Resolution,
        order: usize,
        presented: bool,
        vision: &ProcessorConfig,
    ) -> Result<Self, String> {
        let crop = (order > 0).then(|| cover_crop(image.width, image.height, resolution));
        let seen = if presented {
            let grid = vision
                .image_grid(resolution.height, resolution.width)
                .map_err(|error| error.to_string())?;
            Some(Vision::Image {
                grid,
                tokens: vision.block_tokens(grid),
            })
        } else {
            None
        };
        Ok(Self {
            index,
            preparation: Preparation::Keyframe {
                role,
                cover_crop: crop,
            },
            vision: seen,
            audio_rows: 0,
        })
    }

    /// The condition's role and what the media reader decodes its bytes into. `resolution` is the
    /// generated resolution, which a keyframe is fitted to.
    pub fn media(&self, resolution: Resolution) -> (ConditionRole, ConditionMedia) {
        match &self.preparation {
            Preparation::Keyframe { role, cover_crop } => {
                // A stretched keyframe is resized straight onto the resolution; a cover-cropped one
                // past it, then centred.
                let fit = match cover_crop {
                    None => ImageFit {
                        resized: resolution,
                        left: 0,
                        top: 0,
                        size: resolution,
                    },
                    Some(crop) => ImageFit {
                        resized: Resolution {
                            width: crop.width,
                            height: crop.height,
                        },
                        left: crop.left,
                        top: crop.top,
                        size: resolution,
                    },
                };
                (*role, ConditionMedia::Image(fit))
            }
            Preparation::Image(size) => (
                ConditionRole::Reference,
                ConditionMedia::Image(ImageFit {
                    resized: *size,
                    left: 0,
                    top: 0,
                    size: *size,
                }),
            ),
            Preparation::Video(clip) => (
                ConditionRole::Reference,
                ConditionMedia::Video {
                    clip: super::video::VideoClip {
                        resolution: clip.resolution,
                        start_frame: clip.start_frame,
                        frames: clip.frames,
                        vae_frames: clip.vae_frames,
                    },
                    soundtrack: clip.soundtrack.as_ref().map(AudioClip::media),
                },
            ),
            Preparation::Audio(clip) => (
                ConditionRole::Reference,
                ConditionMedia::Audio(clip.media()),
            ),
        }
    }

    /// Denoiser video rows of each unit the video encoder encodes, in unit order. `resolution` is the
    /// generated resolution.
    ///
    /// A keyframe is one unit, one latent frame of the resolution it is fitted to, and a reference
    /// image one latent frame at its own size. A video's encoded frames are one unit per clip of
    /// the frame rule (five latent frames) and one for the tail (two). An audio reference has none.
    pub fn latent_units(&self, resolution: Resolution) -> Vec<u32> {
        match &self.preparation {
            Preparation::Keyframe { .. } => vec![patch_rows(resolution)],
            Preparation::Image(size) => vec![patch_rows(*size)],
            Preparation::Video(clip) => {
                let rows = patch_rows(clip.resolution);
                let mut units =
                    vec![FRAMES.clip_latent_frames * rows; FRAMES.units(clip.vae_frames) as usize];
                units.push(FRAMES.tail_latent_frames * rows);
                units
            }
            Preparation::Audio(_) => Vec::new(),
        }
    }

    /// The condition as the engine and the workers read it, before its media is published: its
    /// role and decoded media, what the conditioner reads of it, and its denoiser rows
    /// ([`Self::latent_units`]). `resolution` is the generated resolution.
    pub fn describe(&self, resolution: Resolution) -> ConditionInput {
        let (role, media) = self.media(resolution);
        let vision = self.vision.as_ref().map(|vision| match vision {
            Vision::Image { grid, tokens } => ConditionVision {
                grid: *grid,
                tokens: *tokens,
                frame_indices: Vec::new(),
            },
            Vision::Video {
                grid,
                block_tokens,
                frame_indices,
                ..
            } => ConditionVision {
                grid: *grid,
                tokens: grid.t * block_tokens,
                frame_indices: frame_indices.clone(),
            },
        });
        ConditionInput {
            role,
            media,
            vision,
            latent_units: self.latent_units(resolution),
            audio_rows: self.audio_rows,
        }
    }

    /// Tiles of `packing` the condition occupies ([`condition_tiles`]).
    fn tiles(&self, resolution: Resolution, packing: &ConditionPacking) -> u32 {
        let visual = match &self.preparation {
            Preparation::Keyframe { .. } => VisualRows::Patches(patch_rows(resolution)),
            Preparation::Image(size) => VisualRows::Patches(patch_rows(*size)),
            Preparation::Video(clip) => VisualRows::Grid([
                FRAMES.latent_frames(clip.vae_frames),
                clip.resolution.height / PATCH_PIXELS,
                clip.resolution.width / PATCH_PIXELS,
            ]),
            Preparation::Audio(_) => VisualRows::None,
        };
        condition_tiles(self.audio_rows, visual, packing)
    }
}

/// How one condition's visual rows enter its layout's tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisualRows {
    /// No pixels: an audio-only reference.
    None,
    /// Patch rows packed row for row into whole tiles: a keyframe or an image.
    Patches(u32),
    /// A `(latent frames, patch rows, patch columns)` token grid covered by video tiles: a
    /// reference video.
    Grid([u32; 3]),
}

/// Tiles of `packing` one condition occupies: its `audio_rows` fill whole tiles, then its visual
/// rows fill whole tiles, or the video tiles that cover its token grid.
///
/// This is the one statement of a condition's extent in a layout: request processing counts a
/// request's condition rows by it ([`condition_rows`]), and the denoiser's packing places the rows
/// it counts.
pub fn condition_tiles(audio_rows: u32, visual: VisualRows, packing: &ConditionPacking) -> u32 {
    let tile = packing.tile_rows.get();
    let [time, height, width] = packing.video_tile.map(NonZeroU32::get);
    let visual = match visual {
        VisualRows::None => 0,
        VisualRows::Patches(rows) => rows.div_ceil(tile),
        VisualRows::Grid([frames, rows, columns]) => {
            frames.div_ceil(time) * rows.div_ceil(height) * columns.div_ceil(width)
        }
    };
    audio_rows.div_ceil(tile) + visual
}

/// Denoiser rows `conditions` take in a layout of `packing`: the rows of the tiles each occupies
/// ([`PreparedCondition`]'s tiles). The denoiser's packing places them in exactly these rows, a
/// deployment's condition capacity bounds them, and the engine selects a request's graph by them.
/// `resolution` is the generated resolution, which a keyframe is fitted to.
pub fn condition_rows(
    conditions: &[PreparedCondition],
    resolution: Resolution,
    packing: &ConditionPacking,
) -> u32 {
    let tile = packing.tile_rows.get();
    conditions
        .iter()
        .map(|condition| condition.tiles(resolution, packing).saturating_mul(tile))
        .fold(0, u32::saturating_add)
}

/// What a request generates, and every condition's preparation.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    /// The request's task.
    pub task: VideoTask,
    /// The generated resolution.
    pub resolution: Resolution,
    /// The requested duration in seconds: the stated length, or the soundtrack's length after its
    /// start offset when that sets it.
    pub duration_seconds: f64,
    /// Generated frames, a frame count of [`FRAMES`].
    pub num_frames: u32,
    /// One preparation per condition, in request order.
    pub conditions: Vec<PreparedCondition>,
}

impl Generation {
    /// Denoiser rows the request's conditions take in a layout of `packing` ([`condition_rows`]).
    pub fn condition_rows(&self, packing: &ConditionPacking) -> u32 {
        condition_rows(&self.conditions, self.resolution, packing)
    }
}
