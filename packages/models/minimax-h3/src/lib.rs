//! MiniMax-H3 and its FastH3 students as a package: the video-and-audio diffusion transformer of
//! a diffusers `MiniMaxH3ModularPipeline`, as vLLM-Omni's `MiniMaxH3Transformer3DModel` and
//! `pipeline_minimax_h3.py` compute it.
//!
//! A request keeps four contexts on the device ([`H3State`]): the prompt's features as the text
//! encoder wrote them and the conditioning the network reads, both functions of the request's
//! inputs alone, and its video and audio latents, which every denoising step overwrites. `next`
//! names the functions a request computes in turn, with their calls (`encode`, `condition`, the
//! schedule's `denoise` steps, `decode_audio`, one `decode_video` per media unit), and the model
//! computes each function of the pipeline the base asks for:
//!
//! | Function | Computes |
//! | --- | --- |
//! | `encode` | the prompt's features: the text encoder's retained layers over its tokens |
//! | `initialize` | every level's modulation, once after the weights are read |
//! | `noise` | the request's initial latents: its seed's normal draws, as the reference draws them |
//! | `condition` | the refined prompt rows the network reads |
//! | `condition_noise` | a visual condition's anchoring draw, as the reference draws it for the seed |
//! | `condition_media` | a visual condition's rows: its latent anchored at its draw, projected |
//! | `condition_audio` | a condition's soundtrack rows: its posterior's mean, projected |
//! | `denoise` | one evaluation of the network and the solver's step of both latents |
//! | `gather_video` | a clip's latent block, its tiles' voxels gathered from the trajectory |
//! | `decode_video` | a clip's frames from its latent block |
//! | `decode_audio` | the track's waveform from its latents |
//! | `splice` | a decoded clip's runs on the timeline, its head faded against its predecessor |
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

use layers::nn::Mt19937;
use layers::ops::{AddNoise, AddNoiseArgs, EulerStep, EulerStepArgs, ScaleNoise, ScaleNoiseArgs};
use layers::prelude::*;
use qwen3_vl::VisionConfig;

use crate::audio::{AudioDecoder, AudioVaeConfig};
use crate::audio_encoder::AudioEncoder;
use crate::config::{AUDIO_CHANNELS, DenoiserConfig, FRAMES, LATENT_COMPRESSION, VsaConfig};
use crate::encoder::{EncoderConfig, VideoEncoder};
use crate::network::{Modulation, Refiner, Transformer, levels, made};
use crate::packing::{Condition, Layout, Role, VideoRequest};
use crate::text::{TextConfig, TextEncoder};
use crate::vae::{VideoDecoder, VideoVaeConfig};

/// The pipeline class a checkpoint's `model_index.json` names.
pub const ARCHITECTURE: &str = "MiniMaxH3ModularPipeline";

/// Registers the model and its request processor for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    evoserve::register::model::<MinimaxH3>(ARCHITECTURE);
    evoserve::register::processor::<crate::request::H3Processor>(ARCHITECTURE);
}

/// The longest video, in seconds, and the largest resolution, in latent cells: the bound of a
/// request's latents.
const MAX_SECONDS: u32 = 15;
const MAX_LATENT_CELLS: u32 = (768 / LATENT_COMPRESSION) * (1344 / LATENT_COMPRESSION);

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

/// The field `name` of a request's record, parsed.
fn field<T: std::str::FromStr>(request: &Request, name: &str) -> Result<T> {
    request
        .extra(name)
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| Error::new(format!("the request's record states no `{name}`")))
}

/// The resolutions the network generates, `(width, height)`: the 768-pixel short edge at each named
/// aspect ratio, 21:9 to 9:16.
const RESOLUTIONS: [(u32, u32); 6] = [
    (1536, 672),
    (1344, 768),
    (1024, 768),
    (768, 768),
    (768, 1024),
    (768, 1344),
];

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

/// The video `request` asks for, and the capacities of the deployment that serves it.
fn video_request(request: &Request) -> Result<(VideoRequest, Capacity)> {
    let conditions = request
        .extra("conditions")
        .unwrap_or_default()
        .split(',')
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let parts: Vec<&str> = entry.split(':').collect();
            let [role, frames, height, width, samples] = parts.as_slice() else {
                return Err(Error::new(format!("a condition `{entry}`")));
            };
            let number = |text: &str| -> Result<u32> {
                text.parse()
                    .map_err(|_| Error::new(format!("a condition `{entry}`")))
            };

            Ok(Condition {
                role: match *role {
                    "first" => Role::FirstFrame,
                    "last" => Role::LastFrame,
                    _ => Role::Reference,
                },
                frames: number(frames)?,
                height: number(height)?,
                width: number(width)?,
                audio_samples: number(samples)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let vision_spans = request
        .extra("vision_spans")
        .unwrap_or_default()
        .split(',')
        .filter_map(|span| {
            let (first, rows) = span.split_once(':')?;
            Some((first.parse().ok()?, rows.parse().ok()?))
        })
        .collect();

    Ok((
        VideoRequest {
            width: field(request, "width")?,
            height: field(request, "height")?,
            frames: field(request, "frames")?,
            fps: field(request, "fps")?,
            text_tokens: field(request, "text_tokens")?,
            conditions,
            vision_spans,
        },
        Capacity {
            text_rows: field(request, "text_rows")?,
            condition_rows: field(request, "condition_rows")?,
            condition_capacity: field(request, "condition_capacity")?,
            frames: field(request, "frame_capacity")?,
        },
    ))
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

/// The field `name` of a request's record as a list of values separated by `separator`.
fn list<T: std::str::FromStr>(request: &Request, name: &str, separator: &str) -> Result<Vec<T>> {
    request
        .extra(name)
        .unwrap_or_default()
        .split(separator)
        .filter(|value| !value.is_empty())
        .map(|value| {
            value
                .parse()
                .map_err(|_| Error::new(format!("the record's `{name}` holds `{value}`")))
        })
        .collect()
}

/// The latent extents `(frames, height, width)` of the clip a decode's record states.
fn latent_clip(request: &Request) -> Result<(usize, usize, usize)> {
    Ok((
        field(request, "latent_frames")?,
        field(request, "latent_height")?,
        field(request, "latent_width")?,
    ))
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

    /// The rows of the largest layout of `capacity` at any resolution the network generates and any
    /// timeline of the frame rule up to the capacity's longest: the bound the attention's kernels
    /// are compiled for, one for every layout of a deployment.
    fn max_rows(&self, capacity: &Capacity) -> usize {
        let mut bound = 0;
        for (width, height) in RESOLUTIONS {
            let mut frames = FRAMES.min_frames;
            while frames <= capacity.frames {
                let request = VideoRequest {
                    width,
                    height,
                    frames,
                    fps: config::FPS,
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
        bound
    }

    /// The request's single batch entry.
    fn request<'b>(batch: &'b Batch<'_, H3State>) -> Result<&'b Request> {
        match batch.requests {
            [request] => Ok(request),
            requests => Err(Error::new(format!(
                "a video function computes one request, not {}",
                requests.len()
            ))),
        }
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

    /// Draws the request's initial latents from its seed as the reference pipeline does: each
    /// modality from a generator of its own seeded with the request's seed, the video's normals
    /// over the latent `[channels, frames, height, width]` in that order, and the audio's over
    /// its rows (`torch.randn` on a CPU `torch.Generator().manual_seed(seed)`, FP32).
    fn noise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let seed: u64 = field(Self::request(batch)?, "seed")?;

        for latent in [&mut batch.contexts.video, &mut batch.contexts.audio] {
            let (_, latent) = latent.split();
            let shape = latent.shape();
            let draws = Mt19937::new(seed).normal(shape.iter().product())?;

            let drawn = Tensor::host(&draws, &shape)?.to_device(latent)?;
            latent.slice_set(&drawn, 0, 0)?;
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

        for (latent, sigma) in [
            (&mut batch.contexts.video, video_sigma),
            (&mut batch.contexts.audio, audio_sigma),
        ] {
            let (_, latent) = latent.split();
            if sigma == 1.0 || latent.handle() == 0 {
                continue;
            }
            let scaled = made(|out| {
                call::<ScaleNoise>(ScaleNoiseArgs {
                    sample: latent,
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
        let (request, capacity) = video_request(Self::request(batch)?)?;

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

    /// Draws a visual condition's anchoring noise into its draw, `[channels, frames, height,
    /// width]` at the condition's latent extents, as the reference draws it: a generator of its
    /// own seeded with the request's seed for every condition, its normals drawn over `[channels,
    /// span, height, width]` and the condition's leading frames of each channel kept. The span
    /// is the generated video's latent frames and one frame for each visual condition of the
    /// request (`torch.randn(1, 24, latent_t + conditions, h, w, generator=Generator("cpu")
    /// .manual_seed(seed))[:, :, :frames]`); a condition longer than that span draws over its
    /// own frames.
    fn condition_noise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let record = Self::request(batch)?;
        let seed: u64 = field(record, "seed")?;
        let (request, capacity) = video_request(record)?;
        let layout = self.layout(&request, &capacity);
        let visual = request
            .conditions
            .iter()
            .filter(|condition| packing::condition_rows(condition).1 > 0)
            .count();

        let (_, draw) = batch.contexts.video.split();
        let &[channels, frames, height, width] = draw.shape().as_slice() else {
            return Err(Error::new(format!(
                "a condition's draw is [channels, frames, height, width], not {:?}",
                draw.shape()
            )));
        };
        let span = (layout.video.frames as usize + visual).max(frames);
        let cells = height * width;
        let drawn = Mt19937::new(seed).normal(channels * span * cells)?;

        // Each channel's leading `frames` latent frames of its `span`.
        let kept: Vec<f32> = drawn
            .chunks_exact(span * cells)
            .flat_map(|channel| &channel[..frames * cells])
            .copied()
            .collect();
        let kept = Tensor::host(&kept, &[channels, frames, height, width])?.to_device(draw)?;
        draw.slice_set(&kept, 0, 0)?;
        Ok(Outputs::default())
    }

    /// Writes a visual condition's rows into the conditioning from row `start`: its pixels
    /// encoded to its latent, anchored at its draw (`t · clean + (1 − t) · draw` at the visual
    /// condition's time), as patch rows projected by the network's input projection.
    fn condition_media(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let start: usize = field(Self::request(batch)?, "start")?;

        let (pixels, draw) = batch.contexts.video.split();
        let latent = part(&self.video_encoder, "video encoder")?.encode(pixels)?;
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

    /// Writes a condition's soundtrack rows into the conditioning from row `start`: its samples,
    /// `[2, 1, padded]` FP32, encoded to the latent rows of its posterior's mean and projected by
    /// the network's audio input projection. An audio condition is anchored at its clean
    /// latent: the reference's audio condition time is one, at which the anchor draws nothing.
    fn condition_audio(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let start: usize = field(Self::request(batch)?, "start")?;

        let (samples, _) = batch.contexts.audio.split();
        let rows = part(&self.audio_encoder, "audio encoder")?.encode(samples)?;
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
        let record = Self::request(batch)?;
        let step = record.generated() as usize;
        let (request, capacity) = video_request(record)?;
        let layout = self.layout(&request, &capacity);
        let max_rows = self.max_rows(&capacity);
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
        let (_, video) = batch.contexts.video.split();
        let video_dims = video.shape();
        let video_rows = video_dims.iter().product::<usize>() / transformer.patch_width() as usize;
        let audio_rows = layout.audio.elements() / transformer.audio_channels as usize;
        let document = packing::document_rows(&request, &layout);
        let generated = video_rows + audio_rows;
        let zero_row = layout.zero_row();

        // The host tables of the layout, on the device: each row's coordinates, modulation row,
        // timestep group and conditioning row.
        let upload = |values: &[u32]| -> Result<Tensor> {
            Tensor::host(values, &[values.len()])?.to_device(video)
        };
        let positions = packing::packed(&packing::positions(&request, &layout), &rows, [0.0; 3]);
        let positions: Vec<f32> = (0..3)
            .flat_map(|axis| positions.iter().map(move |row| row[axis] as f32))
            .collect();
        let positions = Tensor::host(&positions, &[3, rows.len()])?.to_device(video)?;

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
                    Tensor::host(&segments, &[segments.len()])?.to_device(video)?,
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
            .project_video(&Transformer::patchify(video)?)?
            .to_dtype(stack)?;
        let (_, audio) = batch.contexts.audio.split();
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
        let (_, video) = batch.contexts.video.split();
        let entries = network.modulation.entries(step, video)?;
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
        let (_, video) = batch.contexts.video.split();
        let advanced = euler_step(video, &velocity, schedule.video_step(step))?;
        video.slice_set(&advanced, 0, 0)?;

        let velocity = audio_velocity
            .take(&audio_places, 0)?
            .reshape(&audio_shape)?;
        let (_, audio) = batch.contexts.audio.split();
        let advanced = euler_step(audio, &velocity, schedule.audio_step(step))?;
        audio.slice_set(&advanced, 0, 0)?;

        Ok(Outputs::default())
    }
}

/// `sample + velocity · (sigma − sigma_next)` in FP32.
fn euler_step(
    sample: &Tensor,
    velocity: &Tensor,
    (sigma, sigma_next): (f32, f32),
) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    call::<EulerStep>(EulerStepArgs {
        sample,
        velocity,
        sigma,
        sigma_next,
        out: &mut out,
    })?;
    Ok(out)
}

/// The functions a request computes, in order, and the calls of each: its prompt's encoding, the
/// preparation of its latents (`condition`, whose call also draws its noise and its conditions'
/// anchors and starts the schedule), its `steps` denoising steps, its track's decode and one
/// video decode per media unit of its timeline.
fn functions(steps: u32, units: u32) -> [(&'static str, u32); 5] {
    [
        ("encode", 1),
        ("condition", 1),
        ("denoise", steps),
        ("decode_audio", 1),
        ("decode_video", units),
    ]
}

/// What `request` computes next on a schedule of `steps` steps: the first function of
/// [`functions`] whose calls its record's `computed` (`encode:1,condition:1,...`) does not yet
/// count in full, with the calls that wait; `None` once it computed every one.
fn next_call(steps: u32, request: &Request) -> Option<Forward> {
    let computed = request.extra("computed").unwrap_or_default();
    let given = |function: &str| -> u32 {
        computed
            .split(',')
            .filter_map(|entry| entry.split_once(':'))
            .find(|(name, _)| *name == function)
            .and_then(|(_, calls)| calls.parse().ok())
            .unwrap_or(0)
    };
    let units = request
        .extra("video_units")
        .and_then(|units| units.parse().ok())
        .unwrap_or(0);

    functions(steps, units)
        .into_iter()
        .find_map(
            |(function, calls)| match calls.saturating_sub(given(function)) {
                0 => None,
                pending => Some(Forward::new(function, pending)),
            },
        )
}

/// The block that encodes prompts: the text encoder, split along its heads.
const TEXT_ENCODER: &str = "text_encoder";
/// The block that decodes a video's clips, each rank its own units of the timeline.
const VIDEO_DECODER: &str = "video_decoder";
/// The block that decodes the audio track.
const AUDIO_DECODER: &str = "audio_decoder";

/// The checkpoint components of the video and audio VAEs.
const VAE: &str = "vae";
const AUDIO_VAE: &str = "audio_vae";

/// The functions each block computes, in the order [`MinimaxH3::blocks`] declares the blocks.
const DENOISER_FUNCTIONS: [&str; 8] = [
    "initialize",
    "noise",
    "start",
    "condition",
    "condition_noise",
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
            Block {
                name: VIDEO_DECODER.to_owned(),
                components: components(&[VAE]),
                functions: names(&VIDEO_DECODER_FUNCTIONS),
                partition: Partition::Units,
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
        let policy = checkpoint.quantization();
        let precisions = precision::validate(checkpoint, &[config.network], &policy)?;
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
        let text_encoder = placed(TEXT_ENCODER)
            .map(|placed| {
                TextEncoder::new(
                    (
                        TextConfig::read(checkpoint)?,
                        VisionConfig::read(checkpoint, "text_encoder/config.json")?,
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
            .map(|_| {
                VideoDecoder::new(VideoVaeConfig::read(checkpoint)?, &vae, precision_for(VAE))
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

        Ok(Self {
            text_encoder,
            network,
            video_decoder,
            audio_decoder,
            video_encoder,
            audio_encoder,
            config,
            mesh,
        })
    }

    fn contexts(&self) -> H3State {
        let transformer = &self.config.transformer;
        let frames = FRAMES.latent_frames(FRAMES.align_up(MAX_SECONDS * config::FPS)) as usize;
        let steps = (MAX_SECONDS * config::AUDIO_LATENTS_PER_SECOND) as usize + 1;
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
            audio: latents((AUDIO_CHANNELS * transformer.audio_channels) as usize, steps),
        }
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        next_call(self.config.schedule.num_steps() as u32, request)
    }

    fn forward(&self, batch: &mut Batch<H3State>) -> Result<Outputs> {
        match batch.function() {
            "encode" => {
                // The prompt's ids on the host and the patch grids of the images it presents.
                let record = Self::request(batch)?;
                let prompt: Vec<u32> = list(record, "prompt", ",")?;
                let grids: Vec<[usize; 3]> = record
                    .extra("images")
                    .unwrap_or_default()
                    .split(',')
                    .filter(|grid| !grid.is_empty())
                    .map(|grid| {
                        let extents: Vec<usize> = grid
                            .split(':')
                            .filter_map(|extent| extent.parse().ok())
                            .collect();
                        <[usize; 3]>::try_from(extents)
                            .map_err(|_| Error::new(format!("an image grid `{grid}`")))
                    })
                    .collect::<Result<_>>()?;

                let (images, features) = batch.contexts.text.split();
                part(&self.text_encoder, "text encoder")?.encode(
                    (&prompt, batch.ids, batch.offsets),
                    (&grids, images),
                    features,
                )?;
                Ok(Outputs::default())
            }
            "initialize" => {
                let network = self.network()?;
                network.modulation.fill()?;
                network.transformer.fill()?;
                Ok(Outputs::default())
            }
            "noise" => self.noise(batch),
            "start" => self.start(batch),
            "condition" => self.condition(batch),
            "condition_noise" => self.condition_noise(batch),
            "condition_media" => self.condition_media(batch),
            "condition_audio" => self.condition_audio(batch),
            "denoise" => self.denoise(batch),
            "gather_video" => {
                let record = Self::request(batch)?;
                let (clip, first) = (latent_clip(record)?, field(record, "first")?);
                let (trajectory, block) = batch.contexts.video.split();
                part(&self.video_decoder, "video decoder")?
                    .gather(clip, trajectory, first, block)?;
                Ok(Outputs::default())
            }
            "decode_audio" => {
                let frames = field(Self::request(batch)?, "latent_frames")?;
                let (latents, waveform) = batch.contexts.audio.split();
                part(&self.audio_decoder, "audio decoder")?.decode(frames, latents, waveform)?;
                Ok(Outputs::default())
            }
            "splice" => {
                let keep: usize = field(Self::request(batch)?, "keep")?;
                let (previous, clip) = batch.contexts.video.split();
                let previous = (previous.handle() != 0).then_some(previous);
                let runs = splice::splice(previous, clip, keep)?;

                // Each run's destination frame, as a host tensor beside the runs.
                let places: Vec<u32> = runs.iter().map(|(_, place)| *place).collect();
                let mut outputs =
                    Outputs::default().with("places", Tensor::host(&places, &[places.len()])?);
                for ((run, _), name) in runs.into_iter().zip(["run0", "run1", "run2"]) {
                    outputs = outputs.with(name, run);
                }
                Ok(outputs)
            }
            "decode_video" => {
                let clip = latent_clip(Self::request(batch)?)?;
                let (latents, raster) = batch.contexts.video.split();
                part(&self.video_decoder, "video decoder")?.decode(clip, latents, raster)?;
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
    use evoserve::request::{Request, RequestId};
    use evoserve_testing::{Base, Record};

    use super::next_call;

    /// What a request of three media units on a schedule of eight steps computes next, its
    /// record counting `computed` calls given: the function and its calls that wait.
    fn named(computed: &str) -> Option<(String, u32)> {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                extras: vec![
                    ("computed".to_owned(), computed.to_owned()),
                    ("video_units".to_owned(), "3".to_owned()),
                ],
                ..Record::default()
            },
        );
        let call = base.run(|| next_call(8, &Request::new(RequestId(1), None)));
        call.map(|call| (call.function().to_owned(), call.positions()))
    }

    #[test]
    fn a_request_encodes_prepares_denoises_and_decodes_in_turn() {
        let call = |name: &str, tokens| Some((name.to_owned(), tokens));

        assert_eq!(named(""), call("encode", 1));
        assert_eq!(named("encode:1"), call("condition", 1));
        assert_eq!(named("encode:1,condition:1"), call("denoise", 8));
        assert_eq!(named("encode:1,condition:1,denoise:5"), call("denoise", 3));
        assert_eq!(
            named("encode:1,condition:1,denoise:8"),
            call("decode_audio", 1)
        );
        assert_eq!(
            named("encode:1,condition:1,denoise:8,decode_audio:1,decode_video:1"),
            call("decode_video", 2)
        );
        assert_eq!(
            named("encode:1,condition:1,denoise:8,decode_audio:1,decode_video:3"),
            None
        );
    }
}
