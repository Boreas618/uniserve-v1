//! Request execution plan, packed-sequence sizing, and per-rank workspace declarations for
//! [`MinimaxH3`].

use hlse::request::{Decode, Media};
use layers::prelude::*;

use crate::config::VsaConfig;
use crate::packing::{Condition, Layout, Role, VideoRequest};
use crate::request::{
    AUDIO_CHANNELS, FRAMES, LATENT_COMPRESSION, NAMED_ASPECT_RATIOS, RESOLUTION_RULE,
};
use crate::{H3State, MinimaxH3, packing, splice, vae};

/// The buffers of a request's condition `i` ([`buffer`]): the frames and the soundtrack the
/// base decoded of it, and its anchoring draw.
pub(crate) const PIXELS: &str = "pixels";
pub(crate) const SAMPLES: &str = "samples";
pub(crate) const DRAW: &str = "draw";

/// The name of condition `condition`'s buffer `kind` ([`PIXELS`], [`SAMPLES`], [`DRAW`]).
pub(crate) fn buffer(kind: &str, condition: usize) -> String {
    format!("{kind}.{condition}")
}

/// The capacities the deployment serves requests in, as the base states them with each request:
/// the prompt rows of every layout, the condition rows of the request's rung, and the largest
/// condition rows and timeline of any layout, which bound the rows the attention is compiled for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Capacity {
    pub(crate) text_rows: u32,
    pub(crate) condition_rows: u32,
    pub(crate) condition_capacity: u32,
    pub(crate) frames: u32,
}

/// The video a media request's record asks for, as the packing computes with it, and the
/// capacities the deployment computes it in.
pub(crate) fn video_request(media: &Media) -> (VideoRequest, Capacity) {
    let conditions = media
        .conditions
        .iter()
        .map(|condition| Condition {
            role: match condition.role {
                hlse::request::Role::FirstFrame => Role::FirstFrame,
                hlse::request::Role::LastFrame => Role::LastFrame,
                hlse::request::Role::Reference => Role::Reference,
            },
            frames: condition.frames,
            height: condition.height,
            width: condition.width,
            audio_samples: condition.audio_samples,
        })
        .collect();
    let vision_spans = media
        .vision_spans
        .iter()
        .map(|span| (span.first, span.rows))
        .collect();

    (
        VideoRequest {
            width: media.width,
            height: media.height,
            frames: media.frames,
            text_tokens: u32::try_from(media.prompt.len()).unwrap_or(u32::MAX),
            conditions,
            vision_spans,
        },
        Capacity {
            text_rows: media.capacity.text_rows,
            condition_rows: media.capacity.condition_rows,
            condition_capacity: media.capacity.max_condition_rows,
            frames: media.capacity.max_frames,
        },
    )
}

/// The rows of a tiled layout over the sequence split `rows` of a mesh whose gather axis holds
/// `intervals` intervals: whole tiles in every interval, and whole kernel blocks of 16 rows on
/// every rank.
///
/// A tile is whole blocks, so the blocks add tiles only where an interval has more ranks than a
/// tile has blocks. An empty tile holds no valid row, which no query keeps and no compression
/// weighs, so the step computes the values of the unpadded layout.
fn tiled_layout_rows(
    layout: &Layout,
    vsa: &VsaConfig,
    (intervals, ranks): (usize, usize),
) -> usize {
    const BLOCK_ROWS: usize = 16;
    let step = intervals * vsa.tile_rows as usize;

    let mut rows = packing::tiled_len(layout, vsa).next_multiple_of(step);
    while !rows.is_multiple_of(BLOCK_ROWS * ranks) {
        rows += step;
    }
    rows
}

/// The rows of `layout`'s packed sequence over the sequence split of `mesh`, an equal interval
/// of them on each rank: the dense layout's padded to a multiple of the ranks, or the tiled
/// layout's followed by the fewest empty tiles that make every interval whole tiles and every
/// rank's rows whole kernel blocks.
pub(crate) fn layout_rows(layout: &Layout, vsa: Option<&VsaConfig>, mesh: &DeviceMesh) -> usize {
    let ranks = mesh.rows().parts as usize;
    match vsa {
        Some(vsa) => tiled_layout_rows(layout, vsa, (mesh.gather.parts as usize, ranks)),
        None => packing::dense_len(layout, ranks),
    }
}

/// One call of a request: a function of the model and what it computes of the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    /// The prompt's features.
    Encode,
    /// The initial latents, drawn from the request's seed.
    Noise,
    /// The schedule's start of the drawn latents.
    Start,
    /// Visual condition `condition`'s rows, written into the conditioning from row `start`.
    ConditionMedia { condition: usize, start: usize },
    /// Condition `condition`'s soundtrack rows, written into the conditioning from row `start`.
    ConditionAudio { condition: usize, start: usize },
    /// The refined prompt rows of the conditioning.
    Condition,
    /// Denoising step `step` of the schedule.
    Denoise { step: usize },
    /// The track's waveform.
    DecodeAudio,
    /// Clip `unit`'s latent block, from latent frame `first` of the trajectory.
    GatherVideo { unit: usize, first: usize },
    /// Clip `unit`'s frames from its latent block.
    DecodeVideo { unit: usize },
    /// Clip `unit`'s runs on the timeline: its first `keep` frames.
    Splice { unit: usize, keep: usize },
}

impl Call {
    /// The function of the model the call runs.
    pub(crate) const fn function(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Noise => "noise",
            Self::Start => "start",
            Self::ConditionMedia { .. } => "condition_media",
            Self::ConditionAudio { .. } => "condition_audio",
            Self::Condition => "condition",
            Self::Denoise { .. } => "denoise",
            Self::DecodeAudio => "decode_audio",
            Self::GatherVideo { .. } => "gather_video",
            Self::DecodeVideo { .. } => "decode_video",
            Self::Splice { .. } => "splice",
        }
    }

    /// The temporal unit the call computes alone: a clip's gather and decode, which read the
    /// trajectory and their own clip's block. A splice joins its clip to its predecessor's on
    /// the timeline and is no unit's own.
    const fn unit(self) -> Option<usize> {
        match self {
            Self::GatherVideo { unit, .. } | Self::DecodeVideo { unit } => Some(unit),
            _ => None,
        }
    }
}

/// The calls a request computes, in order, on a schedule of `steps` steps: its prompt's
/// encoding; its latents' draw and the schedule's start; each condition in packed order
/// (keyframes, then references), a visual one's draw and rows and a soundtrack's rows, each
/// written where the document places it, after the prompt's capacity; the refined prompt; the
/// schedule's denoising steps; the track's decode; and each temporal unit of the video, its
/// clip gathered, decoded and spliced onto the timeline, the last clip keeping its tail.
///
/// A request's calls are its positions: the call at index `i` is the one the request runs once
/// `i` of its calls are computed or in flight.
fn plan(media: &Media, steps: u32) -> Vec<Call> {
    let (request, capacity) = video_request(media);
    let mut calls = vec![Call::Encode, Call::Noise, Call::Start];

    // Each condition's rows in the conditioning: its audio rows, then its visual rows, after
    // those of the conditions packed before it, all after the prompt's capacity.
    let mut row = capacity.text_rows as usize;
    for index in packing::condition_order(&request) {
        let (audio, visual) = packing::condition_rows(&request.conditions[index]);
        if audio > 0 {
            calls.push(Call::ConditionAudio {
                condition: index,
                start: row,
            });
        }
        if visual > 0 {
            calls.push(Call::ConditionMedia {
                condition: index,
                start: row + audio,
            });
        }
        row += audio + visual;
    }
    calls.push(Call::Condition);
    calls.extend((0..steps as usize).map(|step| Call::Denoise { step }));
    calls.push(Call::DecodeAudio);

    // Clip `u` reads the latent frames from `u` clips' latents on and keeps its body; the last
    // keeps its tail too.
    let units = media.units as usize;
    let body = FRAMES.clip_frames as usize;
    let tail = FRAMES.tail_frames() as usize;
    for unit in 0..units {
        let keep = body + if unit + 1 == units { tail } else { 0 };
        calls.extend([
            Call::GatherVideo {
                unit,
                first: unit * FRAMES.clip_latent_frames as usize,
            },
            Call::DecodeVideo { unit },
            Call::Splice { unit, keep },
        ]);
    }
    calls
}

/// What a request runs next, of `calls` ([`plan`]) of which `issued` are computed or in
/// flight: the next call's function, with the consecutive denoising steps that wait when it is
/// one (a group's stream runs them in order), and one call of any other function, stating its
/// temporal unit when it computes one alone ([`Call::unit`]); `None` once every call is issued.
fn next_call(calls: &[Call], issued: usize) -> Option<Forward> {
    let call = *calls.get(issued)?;
    let positions = match call {
        Call::Denoise { .. } => calls[issued..]
            .iter()
            .take_while(|next| matches!(next, Call::Denoise { .. }))
            .count(),
        _ => 1,
    };
    let forward = Forward::new(
        call.function(),
        u32::try_from(positions).unwrap_or(u32::MAX),
    );
    Some(match call.unit() {
        Some(unit) => forward.with_unit(u32::try_from(unit).unwrap_or(u32::MAX)),
        None => forward,
    })
}

/// The extents of the frames the base decodes of a condition (`[frames, height, width, 3]`), as
/// its decoding states them; `None` for an audio track.
fn decoded_frames(decode: &Decode) -> Option<[usize; 4]> {
    match decode {
        Decode::Image { crop, .. } => Some([1, crop.3 as usize, crop.2 as usize, 3]),
        Decode::Video {
            frames,
            width,
            height,
            ..
        } => Some([*frames as usize, *height as usize, *width as usize, 3]),
        Decode::Audio(_) => None,
    }
}

/// The samples of each channel of the soundtrack the base decodes of a condition; `None` for
/// an image or a video without one.
fn decoded_samples(decode: &Decode) -> Option<usize> {
    match decode {
        Decode::Audio(track)
        | Decode::Video {
            soundtrack: Some(track),
            ..
        } => usize::try_from(track.samples).ok(),
        _ => None,
    }
}

impl MinimaxH3 {
    /// The rows of the largest layout of `capacity` at any resolution the network generates (the
    /// resolution rule's resolution of each named aspect ratio) and any timeline of the frame rule
    /// up to the capacity's longest: the bound the attention's kernels are compiled for, one for
    /// every layout of a deployment.
    pub(crate) fn max_rows(&self, capacity: &Capacity) -> Result<usize> {
        let mut bound = 0;
        for &(across, down) in &NAMED_ASPECT_RATIOS {
            let resolution = RESOLUTION_RULE
                .resolution(f64::from(across), f64::from(down))
                .map_err(|error| Error::new(error.to_string()))?;
            let (width, height) = (resolution.width, resolution.height);
            let mut frames = FRAMES.min_frames;
            while frames <= capacity.frames {
                let request = VideoRequest {
                    width,
                    height,
                    frames,
                    text_tokens: 1,
                    conditions: Vec::new(),
                    vision_spans: Vec::new(),
                };
                let layout = packing::layout(
                    &request,
                    &self.config.transformer,
                    capacity.text_rows,
                    capacity.condition_capacity,
                );
                bound = bound.max(layout_rows(&layout, self.config.vsa.as_ref(), &self.mesh));
                frames += FRAMES.clip_frames;
            }
        }
        Ok(bound)
    }

    /// The batch's one request, its media record and the call the batch computes of it: a
    /// function's batch computes one call of one request, whose index among the request's calls
    /// the base states as the request's computed positions ([`Request::computed`]).
    pub(crate) fn call<'b>(&self, batch: &'b Batch<'_, H3State>) -> Result<(&'b Media, Call)> {
        let request = match batch.requests {
            [request] => request,
            requests => {
                return Err(Error::new(format!(
                    "a video function computes one request, not {}",
                    requests.len()
                )));
            }
        };
        let media = request
            .media()
            .ok_or_else(|| Error::new("a MiniMax-H3 request states no media record"))?;
        let index = request.computed() as usize;
        let call = self.plan(media).get(index).copied().ok_or_else(|| {
            Error::new(format!(
                "a request of {} calls has no call {index}",
                self.plan(media).len()
            ))
        })?;
        if call.function() != batch.function() {
            return Err(Error::new(format!(
                "call {index} of the request runs `{}`, not `{}`",
                call.function(),
                batch.function()
            )));
        }
        Ok((media, call))
    }

    /// The calls a request computes, in order ([`plan`]) on this model's schedule.
    pub(crate) fn plan(&self, media: &Media) -> Vec<Call> {
        plan(media, self.config.schedule.num_steps() as u32)
    }

    /// The latent extents `(frames, height, width)` of one clip of `media`'s video: a clip's
    /// latent frames and the tail's, which its decode reads past its own, at the generated
    /// video's latent raster.
    pub(crate) fn latent_clip(&self, media: &Media) -> (usize, usize, usize) {
        let (request, capacity) = video_request(media);
        let video = self.layout(&request, &capacity).video;
        (
            (FRAMES.clip_latent_frames + FRAMES.tail_latent_frames) as usize,
            video.height as usize,
            video.width as usize,
        )
    }

    /// The request's layout.
    pub(crate) fn layout(&self, request: &VideoRequest, capacity: &Capacity) -> Layout {
        packing::layout(
            request,
            &self.config.transformer,
            capacity.text_rows,
            capacity.condition_rows,
        )
    }

    /// The next call `request` runs, or `None` for non-media requests and completed plans.
    pub(crate) fn next_request(&self, request: &Request) -> Option<Forward> {
        // A token request is no MiniMax-H3 request: it computes nothing.
        let media = request.media()?;
        let issued = request.computed().saturating_add(request.in_flight()) as usize;
        next_call(&self.plan(media), issued)
    }

    /// The per-rank buffers `request` needs across its text, network, decoder, and condition calls.
    pub(crate) fn build_workspace(&self, request: &Request) -> Vec<Workspace> {
        let Some(media) = request.media() else {
            return Vec::new();
        };
        let (video, capacity) = video_request(media);
        let layout = self.layout(&video, &capacity);
        let transformer = &self.config.transformer;

        let mut buffers = Vec::new();
        if self.text_encoder.is_some() || self.network.is_some() {
            buffers.push(
                Workspace::new(
                    "text",
                    DType::Bf16,
                    &[capacity.text_rows as usize, transformer.text_dim as usize],
                )
                .flows(&["encode"], &["condition"]),
            );
        }
        if self.network.is_some() {
            // The prompt's and the conditions' rows, then the row of zeros the layout's generated
            // rows follow (`Layout::zero_row`).
            buffers.push(Workspace::new(
                "conditioning",
                DType::Bf16,
                &[layout.zero_row() + 1, transformer.hidden_size as usize],
            ));
        }
        if let Some(decoder) = &self.video_decoder {
            let clip = self.latent_clip(media);
            let [channels, frames, rows, columns] = decoder.raster(clip);
            buffers.extend([
                Workspace::new(
                    "block",
                    DType::F32,
                    &[decoder.block_rows(clip), decoder.latent_channels()],
                ),
                Workspace::new("raster", vae::RASTER, &[channels, frames, rows, columns])
                    .flows(&["decode_video"], &["splice"]),
                Workspace::new(
                    "shared",
                    vae::RASTER,
                    &[channels, splice::OVERLAP, rows, columns],
                ),
                Workspace::new(
                    "rgb",
                    DType::U8,
                    &[
                        media.frames as usize,
                        rows,
                        columns,
                        hlse::primitives::RGB_CHANNELS,
                    ],
                ),
            ]);
        }
        if let Some(decoder) = &self.audio_decoder {
            let samples = decoder.samples(layout.audio.frames as usize);
            buffers.push(Workspace::new(
                "waveform",
                DType::F32,
                &[AUDIO_CHANNELS as usize, samples],
            ));
        }
        // The soundtrack, on the rank that decodes it and on the rank of the last clip, which
        // muxes it with the video.
        if let Some(track) = &self.track {
            let samples = track.samples(layout.audio.frames as usize);
            buffers.push(
                Workspace::new("pcm", DType::I16, &[samples, AUDIO_CHANNELS as usize])
                    .flows(&["decode_audio"], &["splice"]),
            );
        }

        self.condition_workspaces(media, &video, &mut buffers);
        buffers
    }

    /// Appends per-condition decoded pixel, anchoring draw, and soundtrack workspaces for the
    /// components this rank holds.
    fn condition_workspaces(
        &self,
        media: &Media,
        video: &VideoRequest,
        buffers: &mut Vec<Workspace>,
    ) {
        for (index, (condition, packed)) in
            media.conditions.iter().zip(&video.conditions).enumerate()
        {
            let (audio, visual) = packing::condition_rows(packed);
            let encoded = self.video_encoder.as_ref().filter(|_| visual > 0);
            let presented = self.text_encoder.is_some() && condition.vision.is_some();
            let decoded = u32::try_from(index).unwrap_or(u32::MAX);
            if (encoded.is_some() || presented)
                && let Some(frames) = decoded_frames(&condition.decode)
            {
                buffers.push(
                    Workspace::new(buffer(PIXELS, index), DType::U8, &frames)
                        .with_decoding(Decoding::Pixels(decoded)),
                );
            }
            if let Some(encoder) = encoded {
                let latent = |side: u32| (side / LATENT_COMPRESSION) as usize;
                buffers.push(Workspace::new(
                    buffer(DRAW, index),
                    DType::F32,
                    &[
                        encoder.latent_channels(),
                        FRAMES.latent_frames(condition.frames) as usize,
                        latent(condition.height),
                        latent(condition.width),
                    ],
                ));
            }
            if self.audio_encoder.is_some()
                && audio > 0
                && let Some(samples) = decoded_samples(&condition.decode)
            {
                buffers.push(
                    Workspace::new(
                        buffer(SAMPLES, index),
                        DType::F32,
                        &[AUDIO_CHANNELS as usize, samples],
                    )
                    .with_decoding(Decoding::Samples(decoded)),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hlse::request::{Capacity, Condition, Decode, Media, Role as Placed, Span, Vision};

    use super::{Call, next_call, plan};

    /// A text-to-video request of 56 frames (three temporal units) at 1344x768, whose prompt
    /// capacity is 1024 rows.
    fn media() -> Media {
        Media {
            width: 1344,
            height: 768,
            frames: 56,
            seed: 7,
            steps: 8,
            units: 3,
            prompt: vec![1, 2, 3],
            capacity: Capacity {
                text_rows: 1024,
                condition_rows: 0,
                max_condition_rows: 0,
                max_frames: 124,
            },
            ..Media::default()
        }
    }

    /// A request encodes, draws and starts its latents, refines its prompt, denoises, decodes
    /// its track and then each unit's clip, the last one keeping its tail.
    #[test]
    fn a_request_encodes_prepares_denoises_and_decodes_in_turn() {
        let calls = plan(&media(), 8);
        let functions: Vec<&str> = calls.iter().map(|call| call.function()).collect();
        let mut expected = vec!["encode", "noise", "start", "condition"];
        expected.extend(["denoise"; 8]);
        expected.push("decode_audio");
        for _ in 0..3 {
            expected.extend(["gather_video", "decode_video", "splice"]);
        }
        assert_eq!(functions, expected);

        assert_eq!(calls[4], Call::Denoise { step: 0 });
        assert_eq!(calls[11], Call::Denoise { step: 7 });
        assert_eq!(calls[13], Call::GatherVideo { unit: 0, first: 0 });
        assert_eq!(calls[16], Call::GatherVideo { unit: 1, first: 5 });
        assert_eq!(calls[14], Call::DecodeVideo { unit: 0 });
        assert_eq!(calls[15], Call::Splice { unit: 0, keep: 17 });
        assert_eq!(calls[21], Call::Splice { unit: 2, keep: 22 });
    }

    /// `next` names the call at the request's issued count: the consecutive denoising steps that
    /// wait, any other function one call at a time, and nothing once every call is issued.
    #[test]
    fn next_names_the_call_at_the_issued_count() {
        let calls = plan(&media(), 8);
        let named = |issued| {
            next_call(&calls, issued).map(|call| (call.function().to_owned(), call.positions()))
        };
        let call = |name: &str, positions| Some((name.to_owned(), positions));

        assert_eq!(named(0), call("encode", 1));
        assert_eq!(named(3), call("condition", 1));
        assert_eq!(named(4), call("denoise", 8));
        assert_eq!(named(9), call("denoise", 3));
        assert_eq!(named(12), call("decode_audio", 1));
        assert_eq!(named(13), call("gather_video", 1));
        assert_eq!(named(calls.len() - 1), call("splice", 1));
        assert_eq!(named(calls.len()), None);
    }

    /// A clip's gather and decode state the temporal unit they compute alone, which a
    /// deployment's video decoder deals over its ranks; its splice, which joins it to its
    /// predecessor, and every call before the clips state none.
    #[test]
    fn a_clip_s_gather_and_decode_state_its_unit() {
        let calls = plan(&media(), 8);
        let stated: Vec<(String, Option<u32>)> = (0..calls.len())
            .filter_map(|issued| next_call(&calls, issued))
            .map(|forward| (forward.function().to_owned(), forward.unit()))
            .collect();
        let call = |name: &str, unit| (name.to_owned(), unit);

        let mut clips = Vec::new();
        for clip in 0..3 {
            clips.extend([
                call("gather_video", Some(clip)),
                call("decode_video", Some(clip)),
                call("splice", None),
            ]);
        }
        assert_eq!(stated[13..], clips[..]);
        assert!(stated[..13].iter().all(|(_, unit)| unit.is_none()));
    }

    /// Conditions write their rows in packed order after the prompt's capacity, keyframes
    /// first: a reference's soundtrack and pixels follow a last-frame keyframe's pixels.
    #[test]
    fn conditions_write_their_rows_in_packed_order_after_the_prompt() {
        let image = |role, width, height| Condition {
            role,
            frames: 1,
            height,
            width,
            audio_samples: 0,
            decode: Decode::Image {
                resized: (width, height),
                crop: (0, 0, width, height),
            },
            vision: Some(Vision {
                grid: [1, 4, 4],
                width,
                height,
                frames: vec![0],
            }),
        };
        let mut media = media();
        let mut reference = image(Placed::Reference, 64, 64);
        reference.audio_samples = 1600;
        media.conditions = vec![reference, image(Placed::LastFrame, 1344, 768)];
        media.vision_spans = vec![Span { first: 0, rows: 3 }];

        let conditions: Vec<Call> = plan(&media, 8)
            .into_iter()
            .filter(|call| {
                matches!(
                    call,
                    Call::ConditionMedia { .. } | Call::ConditionAudio { .. }
                )
            })
            .collect();
        // The keyframe's 1 x 24 x 42 patches, then the reference's 2 x 2 audio rows (1600
        // samples are two hops of 800 on each of two channels) and its 1 x 2 x 2 patches.
        let keyframe = 24 * 42;
        assert_eq!(
            conditions,
            vec![
                Call::ConditionMedia {
                    condition: 1,
                    start: 1024
                },
                Call::ConditionAudio {
                    condition: 0,
                    start: 1024 + keyframe
                },
                Call::ConditionMedia {
                    condition: 0,
                    start: 1024 + keyframe + 4
                },
            ]
        );
    }
}
