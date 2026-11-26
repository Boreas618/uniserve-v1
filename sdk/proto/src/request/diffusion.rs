//! Media generation requests: the record a model's processor lowered from a video request,
//! as the daemon submits it and the engine serves it.
//!
//! The record itself is the SDK's [`Media`], which the model reads (`Request::media`); this
//! module adds what the engine and the daemon keep beside it: the request's identity, trace and
//! priority, and its cache policy (its partition, and the calls a previous life computed).

use std::sync::Arc;

use evoserve::request::{Decode, Media};
use serde::{Deserialize, Serialize};

use super::{CachePolicy, RequestId};
use crate::media::MappedMedia;

// NAME-PENDING: `MediaRequest`, `MediaRequestError`.
/// A media generation request as the engine admits it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaRequest {
    /// Engine request identity.
    pub request_id: RequestId,
    /// The request's trace id, which every span of the request names; zero for a request
    /// nothing traces.
    #[serde(default)]
    pub trace: u64,
    /// Scheduler priority.
    pub priority: i32,
    /// What the request generates, as its model's processor lowered it.
    pub media: Media,
    /// The request's cache partition (`isolation_key`) and, for a continuation, the calls its
    /// previous life computed (`resume.num_computed_tokens`), whose trajectory the engine finds
    /// by key.
    pub cache: CachePolicy,
    /// The containers of the request's conditions, one per condition in condition order, as the
    /// daemon holds them to submit with the request: every `Submit` of it, its first and each
    /// continuation's, carries them beside its frame (descriptors on one host, parts from
    /// another). They are never part of the record's wire form or of its serialized copy, so a
    /// record decoded from either holds none.
    #[serde(skip)]
    pub containers: Vec<Arc<MappedMedia>>,
}

/// Why a media request is not one an engine can compute.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MediaRequestError {
    /// A request of no prompt.
    #[error("a media request's prompt is empty")]
    EmptyPrompt,
    /// A request that generates nothing, or in no step or unit.
    #[error("a media request generates {frames} frames at {fps} fps in {steps} steps and {units} units")]
    Empty {
        frames: u32,
        fps: u32,
        steps: u32,
        units: u32,
    },
    /// A prompt longer than the text capacity the request is computed in.
    #[error("a prompt of {prompt} tokens exceeds the request's text capacity of {capacity} rows")]
    TextCapacity { prompt: usize, capacity: u32 },
    /// Condition rows beyond the request's rung, or a rung beyond the deployment's capacity.
    #[error(
        "the conditions take {rows} rows of a rung of {rung} under a capacity of {capacity}"
    )]
    ConditionCapacity { rows: u32, rung: u32, capacity: u32 },
    /// More frames than the deployment computes.
    #[error("{frames} frames exceed the deployment's {capacity}")]
    FrameCapacity { frames: u32, capacity: u32 },
    /// Vision spans out of order, overlapping or beyond the prompt.
    #[error("the vision span at row {first} of {rows} rows lies out of order or past the prompt")]
    VisionSpan { first: u32, rows: u32 },
    /// A condition decoded to nothing.
    #[error("condition {index} decodes to no frame and no sample")]
    EmptyCondition { index: usize },
}

impl MediaRequest {
    /// Checks the record's own consistency: a prompt, something generated in some step and
    /// unit, a prompt within its text capacity, conditions within their rung and the rung
    /// within the deployment's capacity, frames within the deployment's, vision spans in prompt
    /// order within the prompt, and conditions that decode to something.
    ///
    /// # Errors
    ///
    /// The first rule the record breaks.
    pub fn validate(&self) -> Result<(), MediaRequestError> {
        let media = &self.media;
        if media.prompt.is_empty() {
            return Err(MediaRequestError::EmptyPrompt);
        }
        if media.frames == 0 || media.fps == 0 || media.steps == 0 || media.units == 0 {
            return Err(MediaRequestError::Empty {
                frames: media.frames,
                fps: media.fps,
                steps: media.steps,
                units: media.units,
            });
        }

        let capacity = &media.capacity;
        if media.prompt.len() > capacity.text_rows as usize {
            return Err(MediaRequestError::TextCapacity {
                prompt: media.prompt.len(),
                capacity: capacity.text_rows,
            });
        }
        if media.condition_rows > capacity.condition_rows
            || capacity.condition_rows > capacity.max_condition_rows
        {
            return Err(MediaRequestError::ConditionCapacity {
                rows: media.condition_rows,
                rung: capacity.condition_rows,
                capacity: capacity.max_condition_rows,
            });
        }
        if media.frames > capacity.max_frames {
            return Err(MediaRequestError::FrameCapacity {
                frames: media.frames,
                capacity: capacity.max_frames,
            });
        }

        // Spans in prompt order, without overlap, within the prompt.
        let mut end = 0_u64;
        for span in &media.vision_spans {
            let first = u64::from(span.first);
            let last = first + u64::from(span.rows);
            if span.rows == 0 || first < end || last > media.prompt.len() as u64 {
                return Err(MediaRequestError::VisionSpan {
                    first: span.first,
                    rows: span.rows,
                });
            }
            end = last;
        }

        for (index, condition) in media.conditions.iter().enumerate() {
            let decodes = match &condition.decode {
                Decode::Image { crop, .. } => crop.2 > 0 && crop.3 > 0,
                Decode::Video { frames, .. } => *frames > 0,
                Decode::Audio(audio) => audio.samples > 0,
            };
            if !decodes {
                return Err(MediaRequestError::EmptyCondition { index });
            }
        }
        Ok(())
    }

    /// The steps a background request's record reports its progress in: its denoising steps
    /// ([`Media::steps`]).
    pub fn total_steps(&self) -> u32 {
        self.media.steps
    }
}

#[cfg(test)]
mod tests {
    use evoserve::request::{AudioDecode, Capacity, Condition, Role, Span, Vision};

    use super::*;
    use crate::request::{CacheResume, wire};

    /// A request of a 22-frame video of a 4-token prompt with one image keyframe.
    fn request() -> MediaRequest {
        MediaRequest {
            request_id: RequestId(3),
            trace: 0,
            priority: 0,
            media: Media {
                width: 1344,
                height: 768,
                frames: 22,
                fps: 24,
                seed: 7,
                steps: 8,
                units: 2,
                prompt: vec![1, 2, 3, 4],
                vision_spans: vec![Span { first: 1, rows: 2 }],
                conditions: vec![Condition {
                    role: Role::FirstFrame,
                    frames: 1,
                    height: 768,
                    width: 1344,
                    audio_samples: 0,
                    decode: Decode::Image {
                        resized: (1344, 768),
                        crop: (0, 0, 1344, 768),
                    },
                    vision: None,
                }],
                condition_rows: 1008,
                capacity: Capacity {
                    text_rows: 1024,
                    condition_rows: 1024,
                    max_condition_rows: 4096,
                    max_frames: 124,
                },
            },
            cache: CachePolicy::default(),
            containers: Vec::new(),
        }
    }

    #[test]
    fn a_consistent_record_validates() {
        assert_eq!(request().validate(), Ok(()));
    }

    /// Each capacity bounds what it names: the prompt, the conditions' rung and the frames.
    #[test]
    fn a_record_beyond_its_capacities_is_refused() {
        let mut long = request();
        long.media.capacity.text_rows = 3;
        assert!(matches!(
            long.validate(),
            Err(MediaRequestError::TextCapacity { prompt: 4, capacity: 3 })
        ));

        let mut rung = request();
        rung.media.capacity.condition_rows = 1000;
        assert!(matches!(
            rung.validate(),
            Err(MediaRequestError::ConditionCapacity { .. })
        ));

        let mut frames = request();
        frames.media.frames = 141;
        assert!(matches!(
            frames.validate(),
            Err(MediaRequestError::FrameCapacity { frames: 141, .. })
        ));
    }

    /// A vision span past the prompt, or one that overlaps the previous, is refused.
    #[test]
    fn vision_spans_lie_in_order_within_the_prompt() {
        let mut past = request();
        past.media.vision_spans = vec![Span { first: 3, rows: 2 }];
        assert!(past.validate().is_err());

        let mut overlapping = request();
        overlapping.media.vision_spans =
            vec![Span { first: 0, rows: 2 }, Span { first: 1, rows: 1 }];
        assert!(overlapping.validate().is_err());
    }

    /// A condition that decodes to nothing, and a request of no step, are refused.
    #[test]
    fn a_record_generates_something_from_conditions_that_decode() {
        let mut silent = request();
        silent.media.conditions[0].decode = Decode::Audio(AudioDecode {
            native_rate: 48_000,
            target_rate: 32_000,
            start_sample: 0,
            source_samples: 0,
            samples: 0,
        });
        assert_eq!(
            silent.validate(),
            Err(MediaRequestError::EmptyCondition { index: 0 })
        );

        let mut stepless = request();
        stepless.media.steps = 0;
        assert!(matches!(
            stepless.validate(),
            Err(MediaRequestError::Empty { steps: 0, .. })
        ));
    }

    /// A record of every condition kind, decoding and vision input, and a continuation's cache
    /// policy, comes back from its message as it went in; a role this build does not know is
    /// refused.
    #[test]
    fn a_media_request_comes_back_from_its_message_unchanged() {
        let track = AudioDecode {
            native_rate: 48_000,
            target_rate: 32_000,
            start_sample: 4_800,
            source_samples: 96_000,
            samples: 64_000,
        };
        let mut request = request();
        request.media.conditions[0].vision = Some(Vision {
            grid: [1, 48, 84],
            width: 1344,
            height: 768,
            frames: vec![0],
        });
        request.media.conditions.extend([
            Condition {
                role: Role::Reference,
                frames: 17,
                height: 384,
                width: 672,
                audio_samples: 64_000,
                decode: Decode::Video {
                    fps: 24,
                    width: 672,
                    height: 384,
                    start_frame: 12,
                    frames: 17,
                    soundtrack: Some(track),
                },
                vision: None,
            },
            Condition {
                role: Role::LastFrame,
                frames: 0,
                height: 0,
                width: 0,
                audio_samples: 64_000,
                decode: Decode::Audio(track),
                vision: None,
            },
        ]);
        request.cache = CachePolicy {
            isolation_key: Some(9),
            resume: Some(CacheResume {
                epoch: 2,
                request_id: 40,
                num_computed_tokens: 13,
            }),
            ..CachePolicy::default()
        };

        let message = wire::MediaRequest::from(&request);
        let mut back = MediaRequest::try_from(message.clone()).unwrap();
        // The enclosing request message states the identity, trace and priority.
        back.request_id = request.request_id;
        assert_eq!(back, request);

        let mut unknown = message;
        unknown.conditions[0].role = 9;
        let error = MediaRequest::try_from(unknown).unwrap_err();
        assert!(error.to_string().contains("condition role 9"), "{error}");
    }
}
