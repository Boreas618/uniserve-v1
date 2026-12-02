//! MiniMax-H3 and its FastH3 students as a package: the video-and-audio diffusion transformer of
//! a diffusers `MiniMaxH3ModularPipeline`, as vLLM-Omni's `MiniMaxH3Transformer3DModel` and
//! `pipeline_minimax_h3.py` compute it.
//!
//! A request keeps four contexts on the device ([`H3State`]): the prompt's features as the text
//! encoder wrote them and the conditioning the network reads, both functions of the request's
//! inputs alone, and its video and audio latents, which every denoising step overwrites. A
//! request's record is typed (`Request::media`), and its calls are its positions: the model
//! plans every call of a request from its record (`plan`: its encoding, its latents' draw and
//! start, each condition's rows, the refined prompt, the schedule's `denoise` steps, the track's
//! decode and each temporal unit's gather, decode and splice), `next` names the call at the
//! request's computed and in-flight count, and each function computes the call at the index its
//! batch states (`Request::computed`):
//!
//! | Function | Computes |
//! | --- | --- |
//! | `encode` | the prompt's features: the text encoder's retained layers over its tokens |
//! | `noise` | the request's draws from its seed: each visual condition's anchoring draw, then the initial latents |
//! | `condition` | the refined prompt rows the network reads |
//! | `condition_media` | a visual condition's rows: its latent anchored at its draw, projected |
//! | `condition_audio` | a condition's soundtrack rows: its posterior's mean, projected |
//! | `denoise` | one evaluation of the network and the solver's step of both latents |
//! | `gather_video` | a clip's latent block, its tiles' voxels gathered from the trajectory |
//! | `decode_video` | a clip's frames from its latent block |
//! | `decode_audio` | the track's waveform from its latents |
//! | `splice` | a decoded clip's runs on the timeline, its head faded against its predecessor |
//!
//! The base lends every call the request's contexts whole: its latents' pages, which each
//! function views at the request's extents ([`latent_view`]), and the rows of its prompt's
//! features and conditioning. What one call writes and a later one reads beyond them, a clip's
//! latent block and raster, the tail a splice fades its successor against, and the video and
//! soundtrack the base muxes, are the request's buffers ([`Model::workspace`]): `text` and
//! `conditioning` (the contexts' rows), `block`, `raster`, `shared`, `rgb`, `waveform` and `pcm`.
//!
//! A video's temporal units are independent until their splice: each clip's gather and decode
//! state their unit (`Forward::with_unit`), which a deployment's video decoder deals over its
//! ranks, and the splices join the decoded clips on the timeline in order on the decoder's first
//! rank, which the clip's raster flows to.
//!
//! A checkpoint is the released pipeline (the `transformer` network on its 50-point grid) or a
//! FastH3 student export, whose `fastvideo_inference.json` states its DMD ladder and its
//! attention: dense, or video sparse attention with its tile and sparsity.

mod audio;
mod audio_encoder;
mod config;
mod encoder;
mod network;
mod packing;
mod precision;
pub mod request;
mod splice;
mod text;
mod vae;

use evoserve::request::{Decode, Media};
use layers::ops::{
    AddNoise, AddNoiseArgs, EulerStep, EulerStepArgs, ScaleNoise, ScaleNoiseArgs, made,
};
use layers::prelude::*;
use qwen3_vl::VisionConfig;

use crate::audio::{AudioDecoder, AudioVaeConfig};
use crate::audio_encoder::AudioEncoder;
use crate::config::{DenoiserConfig, VsaConfig};
use crate::encoder::{EncoderConfig, VideoEncoder};
use crate::network::{Modulation, Refiner, Transformer, levels};
use crate::packing::{Condition, Layout, Role, VideoRequest};
use crate::request::video::frames::requested_frames;
use crate::request::{
    AUDIO_CHANNELS, FPS, FRAMES, LATENT_COMPRESSION, MAX_SECONDS, NAMED_ASPECT_RATIOS,
    RESOLUTION_RULE,
};
use crate::text::{TextConfig, TextEncoder};
use crate::vae::{VideoDecoder, VideoVaeConfig};

/// The pipeline class a checkpoint's `model_index.json` names.
pub const ARCHITECTURE: &str = "MiniMaxH3ModularPipeline";

/// Registers the model and its request processor for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    evoserve::register::model::<MinimaxH3>(ARCHITECTURE);
    evoserve::register::processor::<crate::request::H3Processor>(ARCHITECTURE);
}

/// The largest resolution the resolution rule admits, in latent cells: with the longest video
/// ([`MAX_SECONDS`]), the bound of a request's latents.
const MAX_LATENT_CELLS: u32 =
    RESOLUTION_RULE.max_pixels / (LATENT_COMPRESSION * LATENT_COMPRESSION);

/// What one request keeps on the device.
#[derive(Contexts)]
pub struct H3State {
    /// The prompt's features as the text encoder wrote them: a position a prompt token, a
    /// function of the prompt alone.
    pub text: Context,
    /// The rows the network reads of the request: the refined prompt and the projected
    /// conditions, a function of the request's inputs alone.
    pub conditioning: Context,
    /// The video latents, overwritten by every step: their snapshots are the trajectory.
    pub video: Context,
    /// The audio latents, overwritten with the video's.
    pub audio: Context,
}

/// MiniMax-H3 on one rank: the parts of the pipeline whose components the rank computes with,
/// its network split as the rank's mesh places it and its text encoder as the text encoder's
/// block places it. A part of a component the rank does not compute with is absent, and a
/// function that reads it is refused.
pub struct MinimaxH3 {
    /// The network's configuration, whose widths the contexts are declared in on every rank.
    config: DenoiserConfig,
    /// The rank's place in the network's partition.
    mesh: DeviceMesh,
    text_encoder: Option<TextEncoder>,
    network: Option<Network>,
    video_decoder: Option<VideoDecoder>,
    audio_decoder: Option<AudioDecoder>,
    video_encoder: Option<VideoEncoder>,
    audio_encoder: Option<AudioEncoder>,
    /// The audio VAE's configuration on a rank of either decoder: the samples of the soundtrack
    /// the base muxes on the rank of a request's last clip.
    track: Option<AudioVaeConfig>,
}

/// The denoising network: its stack, its prompt refiner and its timestep modulation.
struct Network {
    transformer: Transformer,
    refiner: Refiner,
    modulation: Modulation,
}

/// The part `part` of the pipeline, which the function asking for it reads: refused on a rank
/// that does not compute with its component.
fn part<'a, T>(part: &'a Option<T>, name: &str) -> Result<&'a T> {
    part.as_ref()
        .ok_or_else(|| Error::new(format!("this rank computes with no {name}")))
}

/// The capacities the deployment serves requests in, as the base states them with each request:
/// the prompt rows of every layout, the condition rows of the request's rung, and the largest
/// condition rows and timeline of any layout, which bound the rows the attention is compiled for.
#[derive(Clone, Copy, Debug)]
struct Capacity {
    text_rows: u32,
    condition_rows: u32,
    condition_capacity: u32,
    frames: u32,
}

/// The video a media request's record asks for, as the packing computes with it, and the
/// capacities the deployment computes it in.
fn video_request(media: &Media) -> (VideoRequest, Capacity) {
    let conditions = media
        .conditions
        .iter()
        .map(|condition| Condition {
            role: match condition.role {
                evoserve::request::Role::FirstFrame => Role::FirstFrame,
                evoserve::request::Role::LastFrame => Role::LastFrame,
                evoserve::request::Role::Reference => Role::Reference,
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
            fps: media.fps,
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
fn layout_rows(layout: &Layout, vsa: Option<&VsaConfig>, mesh: &DeviceMesh) -> usize {
    let ranks = mesh.rows().parts as usize;
    match vsa {
        Some(vsa) => tiled_layout_rows(layout, vsa, (mesh.gather.parts as usize, ranks)),
        None => packing::dense_len(layout, ranks),
    }
}

impl MinimaxH3 {
    /// The denoising network, which a function of the network reads.
    fn network(&self) -> Result<&Network> {
        part(&self.network, "denoising network")
    }

    /// The rows of the largest layout of `capacity` at any resolution the network generates (the
    /// resolution rule's resolution of each named aspect ratio) and any timeline of the frame rule
    /// up to the capacity's longest: the bound the attention's kernels are compiled for, one for
    /// every layout of a deployment.
    fn max_rows(&self, capacity: &Capacity) -> Result<usize> {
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
                    fps: FPS,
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
    fn call<'b>(&self, batch: &'b Batch<'_, H3State>) -> Result<(&'b Media, Call)> {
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
    fn plan(&self, media: &Media) -> Vec<Call> {
        plan(media, self.config.schedule.num_steps() as u32)
    }

    /// The latent extents `(frames, height, width)` of one clip of `media`'s video: a clip's
    /// latent frames and the tail's, which its decode reads past its own, at the generated
    /// video's latent raster.
    fn latent_clip(&self, media: &Media) -> (usize, usize, usize) {
        let (request, capacity) = video_request(media);
        let video = self.layout(&request, &capacity).video;
        (
            (FRAMES.clip_latent_frames + FRAMES.tail_latent_frames) as usize,
            video.height as usize,
            video.width as usize,
        )
    }

    /// The request's layout.
    fn layout(&self, request: &VideoRequest, capacity: &Capacity) -> Layout {
        packing::layout(
            request,
            &self.config.transformer,
            capacity.text_rows,
            capacity.condition_rows,
        )
    }

    /// Draws every normal value of the request from its seed as the reference serving path does
    /// (hao-ai-lab UniServe's `MediaBuilder.stage_request`): one CPU generator seeded with the
    /// request's seed (`torch.Generator().manual_seed(seed)`, FP32) draws, in turn and each
    /// continuing the stream the previous left, each visual condition's anchoring draw in packed
    /// order over its latent `[channels, frames, height, width]` (`condition_noise_shapes`), the
    /// video's initial latent over `[channels, frames, height, width]`, and the audio's over its
    /// rows. Audio references draw nothing: they are conditioned at their posterior's mean.
    fn noise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, _) = self.call(batch)?;
        let seed = media.seed;
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);

        // The draws' destinations in stream order: the conditions' draw buffers, then the
        // latents' pages viewed at the request's extents.
        let mut targets = Vec::new();
        for index in packing::condition_order(&request) {
            if packing::condition_rows(&request.conditions[index]).1 > 0 {
                let lent = batch.workspace(&buffer(DRAW, index))?;
                targets.push(lent.reshape(&lent.shape())?);
            }
        }
        for (context, extents) in [
            (&mut batch.contexts.video, layout.video),
            (&mut batch.contexts.audio, layout.audio),
        ] {
            let (_, lent) = context.split();
            targets.push(latent_view(lent, extents)?);
        }

        // The base draws the normals natively: millions of draws a clip.
        let shapes: Vec<Vec<usize>> = targets.iter().map(Tensor::shape).collect();
        let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        let drawn = Tensor::normals(&shapes, seed)?;
        for (target, values) in targets.iter_mut().zip(drawn) {
            target.slice_set(&values.to_device(target)?, 0, 0)?;
        }
        Ok(Outputs::default())
    }

    /// The schedule's start: unit noise for the released grid and the DMD ladders, the draw
    /// scaled to the first node's level for a parallel-decoding student
    /// (`vllm-omni:models/minimax_h3/pipeline_minimax_h3.py:2269-2270`).
    fn start(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let Some((video_sigma, audio_sigma)) = self.config.schedule.start_sigmas() else {
            return Ok(Outputs::default());
        };
        let (media, _) = self.call(batch)?;
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);

        for (context, extents, sigma) in [
            (&mut batch.contexts.video, layout.video, video_sigma),
            (&mut batch.contexts.audio, layout.audio, audio_sigma),
        ] {
            let (_, lent) = context.split();
            if sigma == 1.0 || lent.handle() == 0 {
                continue;
            }
            let mut latent = latent_view(lent, extents)?;
            let scaled = made(|out| {
                call::<ScaleNoise>(ScaleNoiseArgs {
                    sample: &latent,
                    sigma,
                    out,
                })
            })?;
            latent.slice_set(&scaled, 0, 0)?;
        }
        Ok(Outputs::default())
    }

    /// Refines the prompt's features into the conditioning's prompt rows.
    fn condition(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, _) = self.call(batch)?;
        let (request, capacity) = video_request(media);

        let (source, _) = batch.contexts.text.split();
        let features = source
            .narrow(0, 0, capacity.text_rows as usize)?
            .to_dtype(self.network()?.refiner.dtype())?;
        let refined = self
            .network()?
            .refiner
            .forward(&features, request.text_tokens)?;
        drop(features);

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&refined.to_dtype(dtype)?, 0, 0)?;
        Ok(Outputs::default())
    }

    /// Writes a visual condition's rows into the conditioning from row `start`: its pixels
    /// encoded to its latent, anchored at its draw (`t · clean + (1 − t) · draw` at the visual
    /// condition's time), as patch rows projected by the network's input projection.
    ///
    /// The pixels are the condition's frames the base decoded (`[frames, height, width, 3]`
    /// U8): its leading frames the VAE encodes, normalized by the VAE's statistics.
    fn condition_media(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, planned) = self.call(batch)?;
        let Call::ConditionMedia { condition, start } = planned else {
            return Err(Error::new("a visual condition's call states its rows"));
        };
        let frames = media.conditions[condition].frames as usize;

        let decoded = batch.workspace(&buffer(PIXELS, condition))?;
        let pixels = vae::normalized(&decoded.narrow(0, 0, frames)?)?;
        let draw = batch.workspace(&buffer(DRAW, condition))?;
        let latent = part(&self.video_encoder, "video encoder")?.encode(&pixels)?;
        drop(pixels);
        let clean = Transformer::patchify(&latent)?;
        let anchor = Transformer::patchify(draw)?;
        drop(latent);
        let mut anchored = Tensor::unbound();
        call::<AddNoise>(AddNoiseArgs {
            sample: &clean,
            noise: &anchor,
            t: network::VISUAL_CONDITION_TIME,
            out: &mut anchored,
        })?;
        let rows = self.network()?.transformer.project_video(&anchored)?;

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&rows.to_dtype(dtype)?, 0, start)?;
        Ok(Outputs::default())
    }

    /// Writes a condition's soundtrack rows into the conditioning from row `start`: the samples
    /// the base decoded (`[2, samples]` FP32), each channel padded with zeros to whole hops,
    /// encoded to the latent rows of its posterior's mean and projected by the network's audio
    /// input projection. An audio condition is anchored at its clean
    /// latent: the reference's audio condition time is one, at which the anchor draws nothing.
    fn condition_audio(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let Call::ConditionAudio { condition, start } = self.call(batch)?.1 else {
            return Err(Error::new("a soundtrack condition's call states its rows"));
        };

        // The decoded `[2, samples]` track, each channel right-padded with zeros to whole hops.
        let encoder = part(&self.audio_encoder, "audio encoder")?;
        let decoded = batch.workspace(&buffer(SAMPLES, condition))?;
        let &[channels, samples] = decoded.shape().as_slice() else {
            return Err(Error::new(format!(
                "a condition's soundtrack is [channels, samples], not {:?}",
                decoded.shape()
            )));
        };
        let padded = samples.next_multiple_of(encoder.hop());
        let mut track = decoded.zeros_on(&[channels, padded], decoded.dtype())?;
        track.slice_set(decoded, 1, 0)?;
        let rows = encoder.encode(&track.reshape(&[channels, 1, padded])?)?;
        drop(track);
        let projected = self.network()?.transformer.project_audio(&rows)?;
        drop(rows);

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&projected.to_dtype(dtype)?, 0, start)?;
        Ok(Outputs::default())
    }

    /// One evaluation of the network on the request's latents, and the solver's step of each.
    fn denoise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let network = self.network()?;
        let (media, call) = self.call(batch)?;
        let Call::Denoise { step } = call else {
            return Err(Error::new("a denoising call states its step"));
        };
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);
        let max_rows = self.max_rows(&capacity)?;
        let transformer = &self.config.transformer;
        let schedule = &self.config.schedule;
        if step >= schedule.num_steps() {
            return Err(Error::new(format!(
                "step {step} of a schedule of {}",
                schedule.num_steps()
            )));
        }

        // The layout: the document row each packed row holds.
        let split = self.mesh.rows();
        let parts = split.parts as usize;
        let rows = match &self.config.vsa {
            Some(vsa) => {
                let mut tiled = packing::tiled_rows(&request, &layout, vsa);
                let padded = layout_rows(&layout, Some(vsa), &self.mesh);
                let document = packing::document_rows(&request, &layout) as u32;
                tiled.resize(padded.max(tiled.len()), document);
                tiled
            }
            None => packing::dense_rows(&request, &layout, parts),
        };
        if rows.len() > max_rows {
            return Err(Error::new(format!(
                "a layout of {} packed rows on a deployment bounded at {max_rows}",
                rows.len()
            )));
        }

        let (conditioning, _) = batch.contexts.conditioning.split();
        let (_, lent) = batch.contexts.video.split();
        let mut video = latent_view(lent, layout.video)?;
        let video_dims = video.shape();
        let video_rows = video_dims.iter().product::<usize>() / transformer.patch_width() as usize;
        let audio_rows = layout.audio.elements() / transformer.audio_channels as usize;
        let document = packing::document_rows(&request, &layout);
        let generated = video_rows + audio_rows;
        let zero_row = layout.zero_row();

        // The host tables of the layout, on the device: each row's coordinates, modulation row,
        // timestep group and conditioning row.
        let upload = |values: &[u32]| -> Result<Tensor> {
            Tensor::host(values, &[values.len()])?.to_device(&video)
        };
        let positions = packing::packed(&packing::positions(&request, &layout), &rows, [0.0; 3]);
        let positions: Vec<f32> = (0..3)
            .flat_map(|axis| positions.iter().map(move |row| row[axis] as f32))
            .collect();
        let positions = Tensor::host(&positions, &[3, rows.len()])?.to_device(&video)?;

        let tags = packing::tags(&request, &layout);
        let groups = packing::groups(&request, &layout);
        let modulation_rows: Vec<u32> = groups
            .iter()
            .zip(&tags)
            .map(|(group, tag)| group * 3 + tag)
            .collect();
        let mut embedded = packing::prefix_index(&request, &layout);
        embedded.truncate(document - generated);
        embedded.extend((zero_row + 1..zero_row + 1 + generated).map(|row| row as u32));

        // This rank's interval of the packed rows: the tables a row's own computation reads.
        let own = rows.len() / parts;
        let interval = |table: Vec<u32>| -> Result<Tensor> {
            let first = split.index as usize * own;
            upload(&table[first..first + own])
        };
        let groups = interval(packing::packed(&groups, &rows, 0))?;
        let modulation_rows = interval(packing::packed(&modulation_rows, &rows, 0))?;
        let embedded = interval(packing::packed(&embedded, &rows, zero_row as u32))?;
        let tables = match &self.config.vsa {
            None => vec![
                upload(&[0, rows.len() as u32])?,
                upload(&[0, document as u32])?,
            ],
            Some(vsa) => {
                let (sizes, segments, keep) = packing::tile_table(&rows, &request, &layout, vsa);
                vec![
                    upload(&sizes)?,
                    Tensor::host(&segments, &[segments.len()])?.to_device(&video)?,
                    upload(&keep)?,
                ]
            }
        };

        // Where each modality's rows sit in the layout, in the modality's own order.
        let audio_places = upload(&packing::layout_rows_of(
            &rows,
            document - generated,
            audio_rows,
        ))?;
        let video_places = upload(&packing::layout_rows_of(
            &rows,
            document - video_rows,
            video_rows,
        ))?;

        // The packed rows: each modality's latent rows projected in FP32 and narrowed once into
        // the stack's type, after the conditioning's rows.
        let stack = conditioning.dtype();
        let video_hidden = network
            .transformer
            .project_video(&Transformer::patchify(&video)?)?
            .to_dtype(stack)?;
        let (_, lent) = batch.contexts.audio.split();
        let mut audio = latent_view(lent, layout.audio)?;
        let audio_shape = audio.shape();
        let audio_latent = audio.reshape(&[audio_rows, transformer.audio_channels as usize])?;
        let audio_hidden = network
            .transformer
            .project_audio(&audio_latent)?
            .to_dtype(stack)?;
        drop(audio_latent);
        let hidden =
            concat(&[conditioning, &audio_hidden, &video_hidden], 0)?.take(&embedded, 0)?;
        drop((audio_hidden, video_hidden));

        // The stack, modulated by the step's levels, over the sequence's rotary factors.
        let (cos, sin) = network.transformer.rotary_factors(&positions)?;
        let entries = network.modulation.entries(step, &video)?;
        let hidden = network.transformer.forward(
            &network.modulation,
            &entries,
            (hidden, &modulation_rows),
            (&cos, &sin),
            (&tables, max_rows),
        )?;
        let (video_velocity, audio_velocity) = network.transformer.velocities(
            &network.modulation,
            &entries,
            (&hidden, step),
            &groups,
        )?;
        drop(hidden);

        // Every rank's velocity rows in sequence order, so every rank advances the same latents:
        // the Ulysses members' consecutive rows gathered first, and the gather axis's intervals
        // after. The ranks of a tensor split and the stages of a layer split hold the same rows.
        let mut velocities = (video_velocity, audio_velocity);
        for (axis, split) in [
            (Axis::Sequence, self.mesh.sequence),
            (Axis::Gather, self.mesh.gather),
        ] {
            let ranks = split.parts as usize;
            if ranks > 1 {
                velocities = (
                    network::gathered(&velocities.0, axis, ranks)?,
                    network::gathered(&velocities.1, axis, ranks)?,
                );
            }
        }
        let (video_velocity, audio_velocity) = velocities;

        // Each modality's velocity rows in its own order, and the Euler step of its latents.
        let velocity =
            Transformer::unpatchify(&video_velocity.take(&video_places, 0)?, &video_dims)?;
        // The step's levels are device values, so the launches of a step follow from the
        // request's layout alone and one captured step serves every step of the schedule.
        let levels = |(sigma, sigma_next): (f32, f32)| -> Result<Tensor> {
            Tensor::host(&[sigma, sigma_next], &[2])?.to_device(&video_places)
        };
        let advanced = euler_step(&video, &velocity, &levels(schedule.video_step(step))?)?;
        video.slice_set(&advanced, 0, 0)?;

        let velocity = audio_velocity
            .take(&audio_places, 0)?
            .reshape(&audio_shape)?;
        let advanced = euler_step(&audio, &velocity, &levels(schedule.audio_step(step))?)?;
        audio.slice_set(&advanced, 0, 0)?;

        Ok(Outputs::default())
    }
}

/// `sample + velocity · (sigma − sigma_next)` in FP32, `sigmas` the `[2]` FP32 levels
/// `(sigma, sigma_next)` on the device.
fn euler_step(sample: &Tensor, velocity: &Tensor, sigmas: &Tensor) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    call::<EulerStep>(EulerStepArgs {
        sample,
        velocity,
        sigmas,
        out: &mut out,
    })?;
    Ok(out)
}

/// The request's latents of `extents` within `lent`, the page the base lent of an overwritten
/// context (`[channels, cells]` at the deployment's longest video): its first elements, viewed in
/// place as `[channels, frames, height, width]`.
///
/// # Errors
///
/// A page of fewer elements than the request's latents.
fn latent_view(lent: &Tensor, extents: packing::Latent) -> Result<Tensor> {
    let held: usize = lent.shape().iter().product();
    let elements = extents.elements();
    if elements > held {
        return Err(Error::new(format!(
            "latents of {elements} elements in a page of {held}"
        )));
    }
    let shape = [
        extents.channels,
        extents.frames,
        extents.height,
        extents.width,
    ]
    .map(|extent| extent as usize);

    lent.reshape(&[held])?
        .narrow(0, 0, elements)?
        .reshape(&shape)
}

// NAME-PENDING: `Call`, `plan`.
/// One call of a request: a function of the model and what it computes of the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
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
    const fn function(self) -> &'static str {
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

/// The block that encodes prompts: the text encoder, split along its heads.
const TEXT_ENCODER: &str = "text_encoder";
/// The block that decodes a video's clips: each rank the units dealt to it, and its first rank
/// the splices that join them on the timeline.
const VIDEO_DECODER: &str = "video_decoder";
/// The block that decodes the audio track.
const AUDIO_DECODER: &str = "audio_decoder";

/// The buffers of a request's condition `i` ([`buffer`]): the frames and the soundtrack the
/// base decoded of it, and its anchoring draw.
const PIXELS: &str = "pixels";
const SAMPLES: &str = "samples";
const DRAW: &str = "draw";

/// The name of condition `condition`'s buffer `kind` ([`PIXELS`], [`SAMPLES`], [`DRAW`]).
fn buffer(kind: &str, condition: usize) -> String {
    format!("{kind}.{condition}")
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

/// The conditioner's image processor, which prepares the frames of a condition the prompt
/// presents: the checkpoint's processor files ([`request::PROCESSOR_FILES`]).
fn image_rules(checkpoint: &Checkpoint) -> Result<qwen3_vl::ImageRules> {
    let mut texts = Vec::with_capacity(request::PROCESSOR_FILES.len());
    for (stage, file) in request::PROCESSOR_FILES {
        let path = format!("{stage}/{file}");
        let text = String::from_utf8(checkpoint.file(&path)?)
            .map_err(|error| Error::new(format!("{path}: {error}")))?;
        texts.push(text);
    }
    qwen3_vl::ImageRules::parse(&texts[0], &texts[1]).map_err(Error::new)
}

/// The checkpoint components of the video and audio VAEs.
const VAE: &str = "vae";
const AUDIO_VAE: &str = "audio_vae";

/// The functions each block computes, in the order [`MinimaxH3::blocks`] declares the blocks.
const DENOISER_FUNCTIONS: [&str; 6] = [
    "noise",
    "start",
    "condition",
    "condition_media",
    "condition_audio",
    "denoise",
];
const VIDEO_DECODER_FUNCTIONS: [&str; 3] = ["gather_video", "decode_video", "splice"];

impl Model for MinimaxH3 {
    type Contexts = H3State;

    /// The pipeline's blocks: the text encoder (a tensor split of its heads), a denoiser for each
    /// network the checkpoint presents, named after it (`transformer`, and a release's reference
    /// network `transformer_ref`), with its prompt refiner, its modulation and the condition
    /// encoders its projections read (Ulysses and all-gather sequence splits, a tensor split and
    /// a layer split of the network), and the two decoders, whose ranks each hold them whole and
    /// decode units of their own.
    fn blocks(checkpoint: &Checkpoint) -> Result<Vec<Block>> {
        let names = |functions: &[&str]| functions.iter().map(|name| (*name).to_owned()).collect();
        let components = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();

        let mut blocks = vec![Block {
            name: TEXT_ENCODER.to_owned(),
            components: components(&[TEXT_ENCODER]),
            functions: names(&["encode"]),
            partition: Partition::Mesh(vec![Axis::Tensor]),
        }];
        // A release holds two networks, each a denoiser block a deployment may place.
        for network in config::networks(checkpoint)? {
            blocks.push(Block {
                name: network.to_owned(),
                components: components(&[network, VAE, AUDIO_VAE]),
                functions: names(&DENOISER_FUNCTIONS),
                partition: Partition::Mesh(vec![
                    Axis::Sequence,
                    Axis::Gather,
                    Axis::Tensor,
                    Axis::Pipeline,
                ]),
            });
        }
        blocks.extend([
            // A clip's tiles decode independently: the block splits them along its all-gather
            // axis, or deals whole clips to its first rank (`distribution = "temporal_units"`).
            Block {
                name: VIDEO_DECODER.to_owned(),
                components: components(&[VAE]),
                functions: names(&VIDEO_DECODER_FUNCTIONS),
                partition: Partition::Mesh(vec![Axis::Gather]),
            },
            Block {
                name: AUDIO_DECODER.to_owned(),
                components: components(&[AUDIO_VAE]),
                functions: names(&["decode_audio"]),
                partition: Partition::Units,
            },
        ]);
        Ok(blocks)
    }

    /// The parts of the pipeline of the blocks that hold this rank ([`Checkpoint::mesh`]): the
    /// network split as the denoiser's block places the rank (its sequence, gather, tensor and
    /// layer splits) with the condition encoders beside it, the text encoder as its block places
    /// it (a tensor split), and each decoder whole. A model of blocks is opened at no place of
    /// its own: `mesh` is whole.
    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        if *mesh != DeviceMesh::WHOLE {
            return Err(Error::new(format!(
                "MiniMax-H3 is placed by its blocks, and it was opened at a place of its own: \
                 {mesh:?}"
            )));
        }
        let config = DenoiserConfig::read(checkpoint)?;
        let precisions = precision::precisions(checkpoint)?;
        let dense = layers::quantization::Quantization::DENSE;
        let precision_for = |component: &str| precisions.get(component).unwrap_or(&dense);
        // The rank's place in each block that holds it; it reads no weight of any other.
        let placed = |block: &str| checkpoint.mesh(block).ok();
        let denoises = placed(config.network);
        let mesh = denoises.unwrap_or(DeviceMesh::WHOLE);

        let network = match denoises {
            None => None,
            Some(mesh) => {
                let weights = checkpoint.weights(DType::Bf16).at(config.network);
                // The released network and the students serve keyframes beside the prompt:
                // their modulation holds the conditions' levels.
                let levels = levels(&config.schedule, true);
                Some(Network {
                    transformer: Transformer::new(
                        &config,
                        weights.clone(),
                        &mesh,
                        precision_for(config.network),
                    )?,
                    refiner: Refiner::new(&config.transformer, &weights)?,
                    modulation: Modulation::new(&config.transformer, &weights, &levels)?,
                })
            }
        };
        // The tables the network computes from its weights (every level's modulation, a
        // student's fused heads), computed once as the model opens over them: what a denoising
        // step reads, which no call writes.
        if let Some(network) = &network {
            network.modulation.fill()?;
            network.transformer.fill()?;
        }
        let text_encoder = placed(TEXT_ENCODER)
            .map(|placed| {
                TextEncoder::new(
                    (
                        TextConfig::read(checkpoint)?,
                        VisionConfig::read(checkpoint, "text_encoder/config.json")?,
                        image_rules(checkpoint)?,
                    ),
                    &checkpoint.weights(DType::Bf16).at(TEXT_ENCODER),
                    placed.tensor,
                    precision_for("text_encoder"),
                )
            })
            .transpose()?;
        // The decoders on the ranks of their blocks; the condition encoders beside the network,
        // whose condition functions project what they encode.
        let vae = checkpoint.weights(DType::F32).at(VAE);
        let video_decoder = placed(VIDEO_DECODER)
            .map(|placed| {
                VideoDecoder::new(
                    VideoVaeConfig::read(checkpoint)?,
                    &vae,
                    precision_for(VAE),
                    placed.gather,
                )
            })
            .transpose()?;
        let video_encoder = denoises
            .map(|_| VideoEncoder::new(EncoderConfig::read(checkpoint)?, &vae))
            .transpose()?;
        let audio = checkpoint.weights(DType::F32).at(AUDIO_VAE);
        let audio_decoder = placed(AUDIO_DECODER)
            .map(|_| AudioDecoder::new(AudioVaeConfig::read(checkpoint)?, &audio))
            .transpose()?;
        let audio_encoder = denoises
            .map(|_| AudioEncoder::new(&AudioVaeConfig::read(checkpoint)?, &audio))
            .transpose()?;
        let track = (video_decoder.is_some() || audio_decoder.is_some())
            .then(|| AudioVaeConfig::read(checkpoint))
            .transpose()?;

        Ok(Self {
            text_encoder,
            network,
            video_decoder,
            audio_decoder,
            video_encoder,
            audio_encoder,
            track,
            config,
            mesh,
        })
    }

    fn contexts(&self) -> H3State {
        let transformer = &self.config.transformer;
        // The longest clip a deployment admits, its frames aligned up to the frame rule as a
        // request's are: its latents fill each page, the audio's over the aligned duration
        // (362 frames, 603 steps, at 15 seconds).
        let aligned = FRAMES.align_up(requested_frames(MAX_SECONDS, FPS));
        let frames = FRAMES.latent_frames(aligned) as usize;
        let steps = packing::clip_audio_steps(aligned) as usize;
        // A request's latents of each modality: one F32 value a channel and a latent cell.
        let latents = |channels: usize, cells: usize| {
            Context::overwrite(1, &[("latents", DType::F32, &[channels, cells])])
        };

        H3State {
            text: Context::append(
                1,
                &[("features", DType::Bf16, &[transformer.text_dim as usize])],
            )
            .content(),
            conditioning: Context::append(
                1,
                &[("features", DType::Bf16, &[transformer.hidden_size as usize])],
            )
            .content(),
            video: latents(
                transformer.video_channels as usize,
                frames * MAX_LATENT_CELLS as usize,
            ),
            audio: latents(
                (AUDIO_CHANNELS * transformer.audio_channels) as usize,
                steps,
            ),
        }
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        // A token request is no MiniMax-H3 request: it computes nothing.
        let media = request.media()?;
        let issued = request.computed().saturating_add(request.in_flight()) as usize;
        next_call(&self.plan(media), issued)
    }

    /// The buffers of a request's calls on this rank, each of the parts the rank computes with
    /// (a rank allocates nothing for a part it does not hold):
    ///
    /// | Buffer | Extents | Written by | Read by |
    /// | --- | --- | --- | --- |
    /// | `text` | `[text rows, text width]` BF16 | `encode` | `condition` |
    /// | `conditioning` | `[prompt and condition rows + 1, hidden]` BF16, its last row zeros | the condition functions | `denoise` |
    /// | `block` | `[clip voxels, latent channels]` F32 | `gather_video` | `decode_video` |
    /// | `raster` | `[3, clip frames, rows, columns]` F16 | `decode_video` | `splice` |
    /// | `shared` | `[3, overlap frames, rows, columns]` F16 | `splice` | the next clip's `splice` |
    /// | `rgb` | `[frames, rows, columns, 3]` U8 | `splice` | the base's mux |
    /// | `waveform` | `[2, samples]` F32 | `decode_audio` | `decode_audio` |
    /// | `pcm` | `[samples, 2]` I16 | `decode_audio` | the base's mux, after `splice` |
    /// | `pixels.i` | `[frames, height, width, 3]` U8 | the base: condition `i`'s frames | `condition_media`, `encode` |
    /// | `samples.i` | `[2, samples]` F32 | the base: condition `i`'s soundtrack | `condition_audio` |
    /// | `draw.i` | `[channels, latent frames, height / 16, width / 16]` F32 | `noise` | `condition_media` |
    ///
    /// `text` and `conditioning` are the rows of the contexts of those names. `rgb` and `pcm`
    /// are the video and its soundtrack once the request's last call has run. A condition's
    /// buffers are on the ranks that read them: its frames on the denoiser's ranks of a visual
    /// condition and on the text encoder's of one the prompt presents, its soundtrack and draw
    /// on the denoiser's. `text` flows from the text encoder's ranks to the denoiser's, a clip's
    /// `raster` from the rank that decoded it to the rank of its splice, and `pcm` from the audio
    /// decoder's to the video decoder's ([`Workspace::flows`]). `shared`, the frames after a
    /// clip's body that its successor's head fades against, stays on the splices' rank.
    fn workspace(&self, request: &Request) -> Vec<Workspace> {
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
                        evoserve::primitives::RGB_CHANNELS,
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
        buffers
    }

    fn forward(&self, batch: &mut Batch<H3State>) -> Result<Outputs> {
        match batch.function() {
            "encode" => {
                // The prompt's ids on the host, and the patch grid and patch rows of each
                // condition it presents, in condition order, from the frames the base decoded
                // of it: an image's one frame, or a video's sampled frames.
                let (media, _) = self.call(batch)?;
                let encoder = part(&self.text_encoder, "text encoder")?;
                let prompt = media.prompt.clone();
                let mut grids: Vec<[usize; 3]> = Vec::new();
                let mut patches = Vec::new();
                for (index, condition) in media.conditions.iter().enumerate() {
                    let Some(vision) = &condition.vision else {
                        continue;
                    };
                    let grid = vision.grid.map(|extent| extent as usize);
                    let decoded = batch.workspace(&buffer(PIXELS, index))?;
                    let &[_, height, width, channels] = decoded.shape().as_slice() else {
                        return Err(Error::new(format!(
                            "a condition's frames are [frames, height, width, 3], not {:?}",
                            decoded.shape()
                        )));
                    };
                    let frame = |at: usize| {
                        decoded
                            .narrow(0, at, 1)?
                            .reshape(&[height, width, channels])
                    };
                    let frames = match vision.frames.as_slice() {
                        [] => vec![frame(0)?],
                        sampled => sampled
                            .iter()
                            .map(|&at| frame(at as usize))
                            .collect::<Result<Vec<_>>>()?,
                    };
                    patches.push(encoder.vision_patches(&frames, grid)?);
                    grids.push(grid);
                }
                // A prompt that presents no condition reads no pixels.
                let images = match patches.as_slice() {
                    [] => Tensor::unbound(),
                    patches => concat(&patches.iter().collect::<Vec<_>>(), 0)?,
                };
                drop(patches);

                let ids = batch.ids;
                let (_, features) = batch.contexts.text.split();
                encoder.encode((&prompt, ids), (&grids, &images), features)?;
                Ok(Outputs::default())
            }
            "noise" => self.noise(batch),
            "start" => self.start(batch),
            "condition" => self.condition(batch),
            "condition_media" => self.condition_media(batch),
            "condition_audio" => self.condition_audio(batch),
            "denoise" => self.denoise(batch),
            "gather_video" => {
                let (media, call) = self.call(batch)?;
                let Call::GatherVideo { first, .. } = call else {
                    return Err(Error::new("a clip's gather states its first latent frame"));
                };
                let clip = self.latent_clip(media);
                let (request, capacity) = video_request(media);
                let extents = self.layout(&request, &capacity).video;
                let (_, lent) = batch.contexts.video.split();
                let trajectory = latent_view(lent, extents)?.reshape(&[
                    extents.channels as usize,
                    (extents.frames * extents.height * extents.width) as usize,
                ])?;
                let lent = batch.workspace("block")?;
                let mut block = lent.reshape(&lent.shape())?;
                part(&self.video_decoder, "video decoder")?.gather(
                    clip,
                    &trajectory,
                    first,
                    &mut block,
                )?;
                Ok(Outputs::default())
            }
            "decode_audio" => {
                let (media, _) = self.call(batch)?;
                let (request, capacity) = video_request(media);
                let extents = self.layout(&request, &capacity).audio;
                let (_, lent) = batch.contexts.audio.split();
                let latents = latent_view(lent, extents)?;
                let lent = batch.workspace("waveform")?;
                let mut waveform = lent.reshape(&lent.shape())?;
                part(&self.audio_decoder, "audio decoder")?.decode(
                    extents.frames as usize,
                    &latents,
                    &mut waveform,
                )?;

                // The soundtrack the base muxes: the waveform's interleaved 16-bit samples.
                let lent = batch.workspace("pcm")?;
                AudioDecoder::pcm(&waveform, &mut lent.reshape(&lent.shape())?)?;
                Ok(Outputs::default())
            }
            "splice" => {
                let (media, call) = self.call(batch)?;
                let Call::Splice { unit, keep } = call else {
                    return Err(Error::new(
                        "a splice states its clip and the frames it keeps",
                    ));
                };
                let decoder = part(&self.video_decoder, "video decoder")?;
                let clip = batch.workspace("raster")?;
                let lent = batch.workspace("shared")?;
                let mut shared = lent.reshape(&lent.shape())?;
                // The predecessor's own decode of the frames the two clips share, which its
                // splice kept.
                let previous = (unit > 0).then_some(&shared);
                let runs = splice::splice(previous, clip, keep)?;

                // Each run's frames packed into the video's bytes from its place on the
                // timeline: the clip's first frame is `unit` clips' bodies in.
                let timeline = batch.workspace("rgb")?;
                let first = unit * FRAMES.clip_frames as usize;
                let mut written = 0;
                for (run, place) in runs {
                    let frames = run.shape()[1];
                    let mut frames_out = timeline.narrow(0, first + place as usize, frames)?;
                    decoder.rgb(&run, &mut frames_out)?;
                    written = written.max(place as usize + frames);
                }

                // The frames this clip shares with its successor, kept for the successor's
                // splice: the stream ran this clip's fade, which read the predecessor's, before
                // this copy overwrites them. The last clip has no successor.
                if unit + 1 < media.units as usize {
                    shared.slice_set(&splice::shared(clip)?.contiguous()?, 0, 0)?;
                }
                // The frames this clip placed are final: the next clip's splice starts after
                // them (its fade reads this clip's own decode, not the timeline).
                Ok(Outputs::default().finishing("rgb", first as u32, written as u32))
            }
            "decode_video" => {
                let (media, call) = self.call(batch)?;
                let Call::DecodeVideo { .. } = call else {
                    return Err(Error::new("a clip's decode states its clip"));
                };
                let clip = self.latent_clip(media);
                let decoder = part(&self.video_decoder, "video decoder")?;
                let lent = batch.workspace("raster")?;
                let mut raster = lent.reshape(&decoder.raster(clip))?;
                decoder.decode(clip, batch.workspace("block")?, &mut raster)?;
                Ok(Outputs::default())
            }
            other => Err(Error::new(format!(
                "MiniMax-H3 computes no function `{other}`"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use evoserve::request::{Capacity, Condition, Decode, Media, Role as Placed, Span, Vision};

    use super::{Call, next_call, plan};

    /// A text-to-video request of 56 frames (three temporal units) at 1344x768, whose prompt
    /// capacity is 1024 rows.
    fn media() -> Media {
        Media {
            width: 1344,
            height: 768,
            frames: 56,
            fps: 24,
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
