//! The conditions of a video request, as they travel from request processing to the workers.
//!
//! A video model's request processing prepares each condition of a request (`processing`): the
//! length of its fetched media ([`Condition::bytes`]; the media themselves travel beside the
//! request, one memory file per condition, `crate::media`), what the media reader decodes them into
//! ([`ConditionMedia`]), what the text encoder's vision tower reads of it ([`ConditionVision`])
//! and the denoiser rows its latent encoders write. The engine carries a request's
//! [`Conditions`] encoded as their Protobuf message (`request.proto`'s `VideoConditions`,
//! converted by `wire`) beside the sizes it schedules by and never decodes them; the workers decode
//! them and hand each stage its part. The vocabulary is the video pipeline's, not
//! one model's: any video model whose request processing prepares a condition states it in these
//! terms.
//!
//! The latent [`Layout`] a denoiser prepares for one request is stated here too: the model states
//! it, the worker captures a graph for it and the scheduler names it in the batch it submits.
//!
//! The media a condition is decoded into ([`ConditionMedia`] and the rasters, clips and grids it
//! holds) is owned by `uniserve::video` and re-exported here for every stage after request
//! processing.

use serde::{Deserialize, Serialize};

use crate::request::wire;

pub use processing::protocol::video::{
    AudioClip, ConditionMedia, ConditionRole, ConditionVision, ImageFit, Resolution, VideoClip,
    VisionGrid,
};
pub use crate::video_pipeline::{
    AudioFormat, Block, Clip, Component, ConditionBounds, ConditionMediaKind, ConditionPiece,
    ConditionShape, Description, EncoderLayout, Encoding, Extent, LatentShape, Layout,
    LayoutCapacity, METHODS, MediaFormat, Partition, PatchFormat, Phase, Pipeline, PixelNorm,
    Precision, Product, ProductSpec, RequestKind, Splice, Step, VideoRequest, VisionTokens, method,
};

/// One condition of a video request, as its model prepared it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Condition {
    /// Keyframe anchor or reference.
    pub role: ConditionRole,
    /// The length of the fetched media, which travel beside the request: the media reader reads
    /// this many bytes of the condition's memory file.
    pub bytes: u64,
    /// What the media reader decodes them into.
    pub media: ConditionMedia,
    /// What the conditioner reads, for a condition it reads.
    pub vision: Option<ConditionVision>,
    /// Denoiser rows each temporal unit of the condition's pixels encodes
    /// to, in unit order: one unit for a still image, one per video encoder
    /// window for a video. Empty for an audio reference.
    pub latent_units: Vec<u32>,
    /// Denoiser audio rows of the condition's audio track; zero without one.
    pub audio_rows: u32,
}

impl Condition {
    /// The sizes the engine schedules the condition's reading and encoding by.
    pub fn extent(&self) -> crate::request::ConditionExtent {
        crate::request::ConditionExtent {
            pixel_bytes: self.pixel_bytes(),
            audio_samples: self.media.audio().map_or(0, |track| track.samples),
            vision_patches: self
                .vision
                .as_ref()
                .map_or(0, |vision| vision.grid.patches()),
            vision_tokens: self.vision.as_ref().map_or(0, |vision| vision.tokens),
            latent_units: self.latent_units.clone(),
            audio_rows: self.audio_rows,
        }
    }

    /// Denoiser video rows of the condition.
    pub fn video_rows(&self) -> u64 {
        self.latent_units.iter().map(|rows| u64::from(*rows)).sum()
    }

    /// Bytes of the RGB24 pixels the video encoder encodes.
    pub fn pixel_bytes(&self) -> u64 {
        self.media.pixels().map_or(0, |(frames, resolution)| {
            u64::from(frames) * u64::from(resolution.width) * u64::from(resolution.height) * 3
        })
    }

    /// Checks the condition's internal consistency: a keyframe is one still
    /// image the conditioner may read; a condition with pixels encodes to
    /// positive rows in at least one unit and one without has none; a
    /// condition with an audio track encodes to positive audio rows and one
    /// without has none; a video's conditioner view samples kept frames in
    /// increasing order and an image's samples none; every extent is
    /// positive.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.bytes == 0 {
            return Err("a condition's media are never empty");
        }
        if self.role.is_keyframe() && !matches!(self.media, ConditionMedia::Image(_)) {
            return Err("a keyframe is one still image");
        }
        let resolutions_positive =
            |resolution: Resolution| resolution.width > 0 && resolution.height > 0;
        match &self.media {
            ConditionMedia::Image(fit) => {
                if !resolutions_positive(fit.size)
                    || !resolutions_positive(fit.resized)
                    || u64::from(fit.left) + u64::from(fit.size.width)
                        > u64::from(fit.resized.width)
                    || u64::from(fit.top) + u64::from(fit.size.height)
                        > u64::from(fit.resized.height)
                {
                    return Err("an image fit keeps a window outside its resized image");
                }
            }
            ConditionMedia::Video { clip, .. } => {
                if !resolutions_positive(clip.resolution)
                    || clip.vae_frames == 0
                    || clip.vae_frames > clip.frames
                {
                    return Err("a video clip encodes frames it does not keep");
                }
            }
            ConditionMedia::Audio(_) => {}
        }
        if let Some(track) = self.media.audio()
            && (track.sample_rate == 0 || track.source_samples == 0 || track.samples == 0)
        {
            return Err("an audio track keeps no samples");
        }
        let has_pixels = self.media.pixels().is_some();
        if has_pixels == self.latent_units.is_empty() || self.latent_units.contains(&0) {
            return Err("a condition's latent units disagree with its pixels");
        }
        if self.media.audio().is_some() != (self.audio_rows > 0) {
            return Err("a condition's audio rows disagree with its audio track");
        }
        if let Some(vision) = &self.vision {
            let video = match &self.media {
                ConditionMedia::Video { clip, .. } => Some(clip),
                ConditionMedia::Image(_) => None,
                ConditionMedia::Audio(_) => {
                    return Err("the conditioner reads no audio reference");
                }
            };
            if vision.grid.patches() == 0 || vision.tokens == 0 {
                return Err("a conditioner view covers no patches");
            }
            match video {
                None if !vision.frame_indices.is_empty() || vision.grid.t != 1 => {
                    return Err("an image's conditioner view samples one frame");
                }
                Some(clip)
                    if vision.frame_indices.is_empty()
                        || !vision
                            .frame_indices
                            .windows(2)
                            .all(|pair| pair[0] < pair[1])
                        || vision
                            .frame_indices
                            .last()
                            .is_some_and(|last| *last >= clip.frames) =>
                {
                    return Err("a video's conditioner view samples frames it does not keep");
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// What a video request brings to the workers beyond its sampling: its conditions in request
/// order, and where its prompt presents their vision content.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conditions {
    /// The conditions in request order.
    pub conditions: Vec<Condition>,
    /// Tokens of the prompt the text encoder encodes, vision content included.
    pub prompt_tokens: u32,
    /// The prompt rows each block of vision content occupies, as `(first row, rows)`, in prompt
    /// order.
    pub vision_spans: Vec<(u32, u32)>,
}

impl Conditions {
    /// The encoding the engine carries: the conditions' Protobuf message.
    pub fn encode(&self) -> Vec<u8> {
        prost::Message::encode_to_vec(&wire::VideoConditions::from(self))
    }

    /// Decodes [`Self::encode`]'s encoding.
    ///
    /// # Errors
    ///
    /// Fails when `bytes` are no conditions message, or one that leaves out a part every
    /// condition states.
    pub fn decode(bytes: &[u8]) -> Result<Self, ConditionsError> {
        let message: wire::VideoConditions = prost::Message::decode(bytes)
            .map_err(|error| ConditionsError::Undecodable(error.to_string()))?;
        message.try_into()
    }

    /// Checks the conditions: every condition is consistent ([`Condition::validate`]), and every
    /// vision span is a non-empty range of the prompt after the one before it.
    pub fn validate(&self) -> Result<(), &'static str> {
        self.conditions.iter().try_for_each(Condition::validate)?;
        let mut end = 0_u64;
        for &(first, rows) in &self.vision_spans {
            let stop = u64::from(first) + u64::from(rows);
            if u64::from(first) < end || rows == 0 || stop > u64::from(self.prompt_tokens) {
                return Err("a vision span is not an ordered range of the prompt");
            }
            end = stop;
        }
        Ok(())
    }
}

/// Why an encoding is no conditions.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConditionsError {
    /// The bytes are no `VideoConditions` message.
    #[error("the conditions do not decode: {0}")]
    Undecodable(String),
    /// A message leaves out a part every condition states.
    #[error("a condition states no {0}")]
    Missing(&'static str),
    /// A role number of no [`ConditionRole`].
    #[error("condition role {0} is no role")]
    Role(i32),
}

impl From<&Conditions> for wire::VideoConditions {
    fn from(conditions: &Conditions) -> Self {
        Self {
            conditions: conditions.conditions.iter().map(Into::into).collect(),
            prompt_tokens: conditions.prompt_tokens,
            vision_spans: conditions
                .vision_spans
                .iter()
                .map(|&(first, rows)| wire::VisionSpan { first, rows })
                .collect(),
        }
    }
}

impl TryFrom<wire::VideoConditions> for Conditions {
    type Error = ConditionsError;

    fn try_from(conditions: wire::VideoConditions) -> Result<Self, ConditionsError> {
        Ok(Self {
            conditions: conditions
                .conditions
                .into_iter()
                .map(Condition::try_from)
                .collect::<Result<_, _>>()?,
            prompt_tokens: conditions.prompt_tokens,
            vision_spans: conditions
                .vision_spans
                .into_iter()
                .map(|span| (span.first, span.rows))
                .collect(),
        })
    }
}

impl From<&Condition> for wire::VideoCondition {
    fn from(condition: &Condition) -> Self {
        use wire::video_condition::Media;

        let role = match condition.role {
            ConditionRole::FirstFrame => wire::ConditionRole::FirstFrame,
            ConditionRole::LastFrame => wire::ConditionRole::LastFrame,
            ConditionRole::Reference => wire::ConditionRole::Reference,
        };
        let media = match &condition.media {
            ConditionMedia::Image(fit) => Media::Image(fit.into()),
            ConditionMedia::Video { clip, soundtrack } => Media::Video(wire::VideoReference {
                clip: Some(clip.into()),
                soundtrack: soundtrack.as_ref().map(Into::into),
            }),
            ConditionMedia::Audio(clip) => Media::Audio(clip.into()),
        };
        Self {
            role: role as i32,
            bytes: condition.bytes,
            media: Some(media),
            vision: condition
                .vision
                .as_ref()
                .map(|vision| wire::ConditionVision {
                    grid: Some(wire::VisionGrid {
                        t: vision.grid.t,
                        h: vision.grid.h,
                        w: vision.grid.w,
                    }),
                    tokens: vision.tokens,
                    frame_indices: vision.frame_indices.clone(),
                }),
            latent_units: condition.latent_units.clone(),
            audio_rows: condition.audio_rows,
        }
    }
}

impl TryFrom<wire::VideoCondition> for Condition {
    type Error = ConditionsError;

    fn try_from(condition: wire::VideoCondition) -> Result<Self, ConditionsError> {
        use wire::video_condition::Media;

        let role = match wire::ConditionRole::try_from(condition.role) {
            Ok(wire::ConditionRole::FirstFrame) => ConditionRole::FirstFrame,
            Ok(wire::ConditionRole::LastFrame) => ConditionRole::LastFrame,
            Ok(wire::ConditionRole::Reference) => ConditionRole::Reference,
            Ok(wire::ConditionRole::Unspecified) | Err(_) => {
                return Err(ConditionsError::Role(condition.role));
            }
        };
        let media = match condition.media.ok_or(ConditionsError::Missing("media"))? {
            Media::Image(fit) => ConditionMedia::Image(fit.try_into()?),
            Media::Video(video) => ConditionMedia::Video {
                clip: video
                    .clip
                    .ok_or(ConditionsError::Missing("video clip"))?
                    .try_into()?,
                soundtrack: video.soundtrack.map(Into::into),
            },
            Media::Audio(clip) => ConditionMedia::Audio(clip.into()),
        };
        let vision = condition
            .vision
            .map(|vision| -> Result<_, ConditionsError> {
                let grid = vision.grid.ok_or(ConditionsError::Missing("vision grid"))?;
                Ok(ConditionVision {
                    grid: VisionGrid {
                        t: grid.t,
                        h: grid.h,
                        w: grid.w,
                    },
                    tokens: vision.tokens,
                    frame_indices: vision.frame_indices,
                })
            })
            .transpose()?;
        Ok(Self {
            role,
            bytes: condition.bytes,
            media,
            vision,
            latent_units: condition.latent_units,
            audio_rows: condition.audio_rows,
        })
    }
}

impl From<Resolution> for wire::Resolution {
    fn from(resolution: Resolution) -> Self {
        Self {
            width: resolution.width,
            height: resolution.height,
        }
    }
}

/// The resolution a message states; a missing one is refused.
fn resolution(
    resolution: Option<wire::Resolution>,
    what: &'static str,
) -> Result<Resolution, ConditionsError> {
    let resolution = resolution.ok_or(ConditionsError::Missing(what))?;
    Ok(Resolution {
        width: resolution.width,
        height: resolution.height,
    })
}

impl From<&ImageFit> for wire::ImageFit {
    fn from(fit: &ImageFit) -> Self {
        Self {
            resized: Some(fit.resized.into()),
            left: fit.left,
            top: fit.top,
            size: Some(fit.size.into()),
        }
    }
}

impl TryFrom<wire::ImageFit> for ImageFit {
    type Error = ConditionsError;

    fn try_from(fit: wire::ImageFit) -> Result<Self, ConditionsError> {
        Ok(Self {
            resized: resolution(fit.resized, "resized raster")?,
            left: fit.left,
            top: fit.top,
            size: resolution(fit.size, "kept raster")?,
        })
    }
}

impl From<&VideoClip> for wire::VideoClip {
    fn from(clip: &VideoClip) -> Self {
        Self {
            resolution: Some(clip.resolution.into()),
            start_frame: clip.start_frame,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
        }
    }
}

impl TryFrom<wire::VideoClip> for VideoClip {
    type Error = ConditionsError;

    fn try_from(clip: wire::VideoClip) -> Result<Self, ConditionsError> {
        Ok(Self {
            resolution: resolution(clip.resolution, "video resolution")?,
            start_frame: clip.start_frame,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
        })
    }
}

impl From<&AudioClip> for wire::AudioClip {
    fn from(clip: &AudioClip) -> Self {
        Self {
            sample_rate: clip.sample_rate,
            start_sample: clip.start_sample,
            source_samples: clip.source_samples,
            samples: clip.samples,
        }
    }
}

impl From<wire::AudioClip> for AudioClip {
    fn from(clip: wire::AudioClip) -> Self {
        Self {
            sample_rate: clip.sample_rate,
            start_sample: clip.start_sample,
            source_samples: clip.source_samples,
            samples: clip.samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One condition of each media kind: a cover-cropped keyframe, an image
    /// reference, a video reference with its soundtrack and an audio reference.
    fn reference_conditions() -> Vec<Condition> {
        let resolution = Resolution {
            width: 1024,
            height: 768,
        };
        let bytes = |index: u32| 1_000 + u64::from(index);
        let soundtrack = AudioClip {
            sample_rate: 44_100,
            start_sample: 22_050,
            source_samples: 40_425,
            samples: 29_334,
        };
        vec![
            Condition {
                role: ConditionRole::LastFrame,
                bytes: bytes(0),
                media: ConditionMedia::Image(ImageFit {
                    resized: Resolution {
                        width: 1365,
                        height: 768,
                    },
                    left: 170,
                    top: 0,
                    size: resolution,
                }),
                vision: None,
                latent_units: vec![768],
                audio_rows: 0,
            },
            Condition {
                role: ConditionRole::Reference,
                bytes: bytes(1),
                media: ConditionMedia::Image(ImageFit {
                    resized: Resolution {
                        width: 2048,
                        height: 2048,
                    },
                    left: 0,
                    top: 0,
                    size: Resolution {
                        width: 2048,
                        height: 2048,
                    },
                }),
                vision: Some(ConditionVision {
                    grid: VisionGrid {
                        t: 1,
                        h: 128,
                        w: 128,
                    },
                    tokens: 4096,
                    frame_indices: Vec::new(),
                }),
                latent_units: vec![4096],
                audio_rows: 0,
            },
            Condition {
                role: ConditionRole::Reference,
                bytes: bytes(2),
                media: ConditionMedia::Video {
                    clip: VideoClip {
                        resolution,
                        start_frame: 12,
                        frames: 22,
                        vae_frames: 22,
                    },
                    soundtrack: Some(soundtrack),
                },
                vision: Some(ConditionVision {
                    grid: VisionGrid { t: 1, h: 32, w: 48 },
                    tokens: 384,
                    frame_indices: vec![0, 12],
                }),
                latent_units: vec![3840, 1536],
                audio_rows: 74,
            },
            Condition {
                role: ConditionRole::Reference,
                bytes: bytes(3),
                media: ConditionMedia::Audio(soundtrack),
                vision: None,
                latent_units: Vec::new(),
                audio_rows: 74,
            },
        ]
    }

    /// A `ref2va` conditioning keeps its task, presentation tags and every
    /// condition's media, conditioner view and rows through its encoding.
    #[test]
    fn conditions_round_trip_through_their_encoding() {
        let conditions = Conditions {
            conditions: reference_conditions(),
            prompt_tokens: 4,
            vision_spans: vec![(1, 2)],
        };
        let decoded = Conditions::decode(&conditions.encode()).unwrap();
        assert_eq!(decoded, conditions);
    }

    /// Conditions whose vision spans leave the prompt or overlap are refused.
    #[test]
    fn vision_spans_are_ordered_ranges_of_the_prompt() {
        let spans = |vision_spans: Vec<(u32, u32)>| Conditions {
            conditions: reference_conditions(),
            prompt_tokens: 4,
            vision_spans,
        };
        assert!(spans(vec![(0, 2), (2, 2)]).validate().is_ok());
        assert!(spans(vec![(0, 5)]).validate().is_err(), "past the prompt");
        assert!(
            spans(vec![(0, 3), (2, 2)]).validate().is_err(),
            "overlapping"
        );
        assert!(spans(vec![(2, 0)]).validate().is_err(), "empty");
    }

    fn image(role: ConditionRole) -> Condition {
        let resolution = Resolution {
            width: 64,
            height: 32,
        };
        Condition {
            role,
            bytes: 10,
            media: ConditionMedia::Image(ImageFit {
                resized: resolution,
                left: 0,
                top: 0,
                size: resolution,
            }),
            vision: Some(ConditionVision {
                grid: VisionGrid { t: 1, h: 2, w: 4 },
                tokens: 2,
                frame_indices: Vec::new(),
            }),
            latent_units: vec![2],
            audio_rows: 0,
        }
    }

    /// A still image keyframe or reference is consistent, and its sizes
    /// follow from its raster and units.
    #[test]
    fn an_image_condition_is_consistent() {
        let condition = image(ConditionRole::FirstFrame);
        assert_eq!(condition.validate(), Ok(()));
        assert_eq!(condition.video_rows(), 2);
        assert_eq!(condition.pixel_bytes(), 64 * 32 * 3);
    }

    /// Inconsistent conditions are refused: a keyframe that is not an image,
    /// rows without pixels, and a video view sampling frames past the clip.
    #[test]
    fn inconsistent_conditions_are_refused() {
        let mut audio = image(ConditionRole::FirstFrame);
        audio.media = ConditionMedia::Audio(AudioClip {
            sample_rate: 48_000,
            start_sample: 0,
            source_samples: 48_000,
            samples: 32_000,
        });
        assert!(audio.validate().is_err());

        audio.role = ConditionRole::Reference;
        audio.vision = None;
        assert!(audio.validate().is_err(), "rows without pixels");
        audio.latent_units.clear();
        audio.audio_rows = 80;
        assert_eq!(audio.validate(), Ok(()));

        let mut video = image(ConditionRole::Reference);
        video.media = ConditionMedia::Video {
            clip: VideoClip {
                resolution: Resolution {
                    width: 64,
                    height: 32,
                },
                start_frame: 0,
                frames: 24,
                vae_frames: 22,
            },
            soundtrack: None,
        };
        video.vision = Some(ConditionVision {
            grid: VisionGrid { t: 1, h: 2, w: 4 },
            tokens: 2,
            frame_indices: vec![0, 12, 24],
        });
        assert!(video.validate().is_err(), "frame 24 is not kept");
    }
}
