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
//! function views at the request's extents (`steps::latent_view`), and the rows of its prompt's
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
mod plan;
mod precision;
pub mod request;
mod splice;
mod steps;
mod text;
mod vae;

use layers::prelude::*;
use layers::vision::VisionConfig;

use crate::audio::{AudioDecoder, AudioVaeConfig};
use crate::audio_encoder::AudioEncoder;
use crate::config::DenoiserConfig;
use crate::encoder::{EncoderConfig, VideoEncoder};
use crate::network::{Modulation, Refiner, Transformer, levels};
use crate::request::video::frames::requested_frames;
use crate::request::{
    AUDIO_CHANNELS, FPS, FRAMES, LATENT_COMPRESSION, MAX_SECONDS, RESOLUTION_RULE,
};
use crate::text::{TextConfig, TextEncoder};
use crate::vae::{VideoDecoder, VideoVaeConfig};

/// The pipeline class a checkpoint's `model_index.json` names.
pub const ARCHITECTURE: &str = "MiniMaxH3ModularPipeline";

/// Registers the model and its request processor for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    hlse::register::model::with_processor::<MinimaxH3, crate::request::H3Processor>(ARCHITECTURE);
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

impl MinimaxH3 {
    /// The denoising network, which a function of the network reads.
    fn network(&self) -> Result<&Network> {
        part(&self.network, "denoising network")
    }
}

/// The block that encodes prompts: the text encoder, split along its heads.
const TEXT_ENCODER: &str = "text_encoder";
/// The block that decodes a video's clips: each rank the units dealt to it, and its first rank
/// the splices that join them on the timeline.
const VIDEO_DECODER: &str = "video_decoder";
/// The block that decodes the audio track.
const AUDIO_DECODER: &str = "audio_decoder";

/// The conditioner's image processor, which prepares the frames of a condition the prompt
/// presents: the checkpoint's processor files ([`request::PROCESSOR_FILES`]).
fn image_rules(checkpoint: &Checkpoint) -> Result<layers::vision::ImageRules> {
    let [preprocessor, video_preprocessor] = request::processor_texts(checkpoint)?;
    layers::vision::ImageRules::parse(&preprocessor, &video_preprocessor).map_err(Error::new)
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
    fn blocks(checkpoint: &Checkpoint) -> Result<Vec<Submodel>> {
        let names = |functions: &[&str]| functions.iter().map(|name| (*name).to_owned()).collect();
        let components = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();

        let mut blocks = vec![Submodel {
            name: TEXT_ENCODER.to_owned(),
            components: components(&[TEXT_ENCODER]),
            functions: names(&["encode"]),
            partition: Partition::Mesh(vec![Axis::Tensor]),
        }];
        // A release holds two networks, each a denoiser block a deployment may place.
        for network in config::networks(checkpoint)? {
            blocks.push(Submodel {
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
            Submodel {
                name: VIDEO_DECODER.to_owned(),
                components: components(&[VAE]),
                functions: names(&VIDEO_DECODER_FUNCTIONS),
                partition: Partition::Mesh(vec![Axis::Gather]),
            },
            Submodel {
                name: AUDIO_DECODER.to_owned(),
                components: components(&[AUDIO_VAE]),
                functions: names(&["decode_audio"]),
                partition: Partition::Units,
            },
        ]);
        Ok(blocks)
    }

    /// The FastVideo v2 LoRA container (`adapter_model.safetensors`) fused into MiniMax-H3 base
    /// weights when serving a student adapter (`W = W_base + lora_B @ lora_A + diff`, or assigned
    /// via `.set_weight`).
    fn adapter_format() -> Option<hlse::model::AdapterFormat> {
        use hlse::model::{AdapterFormat, AdapterRole, AdapterRule};

        let rule = |suffix: &str, leaf: &str, role: AdapterRole| AdapterRule {
            suffix: suffix.to_owned(),
            leaf: leaf.to_owned(),
            role,
        };
        Some(AdapterFormat {
            format: "fastvideo-lora-v2".to_owned(),
            file: "adapter_model.safetensors".to_owned(),
            contract: crate::config::CONTRACT.to_owned(),
            // `.diff_b` precedes `.diff` so bias deltas match before weight deltas.
            rules: vec![
                rule(".lora_A.weight", "weight", AdapterRole::Down),
                rule(".lora_B.weight", "weight", AdapterRole::Up),
                rule(".diff_b", "bias", AdapterRole::Diff),
                rule(".diff", "weight", AdapterRole::Diff),
                rule(".set_weight", "weight", AdapterRole::Assign),
            ],
            low_rank_key: "low_rank_tensors".to_owned(),
            diff_key: "diff_tensors".to_owned(),
            assigned_key: "set_weight_tensors".to_owned(),
            rank_key: Some("rank".to_owned()),
        })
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
                let levels = levels(&config.schedule);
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
        // The audio VAE's configuration, read once on a rank that computes with any part of it:
        // its decoder, its encoder, or the soundtrack a clip's splice muxes.
        let decodes_audio = placed(AUDIO_DECODER).is_some();
        let muxes = video_decoder.is_some() || decodes_audio;
        let audio_vae = (muxes || denoises.is_some())
            .then(|| AudioVaeConfig::read(checkpoint))
            .transpose()?;
        let audio = checkpoint.weights(DType::F32).at(AUDIO_VAE);
        let audio_decoder = audio_vae
            .as_ref()
            .filter(|_| decodes_audio)
            .map(|config| AudioDecoder::new(config, &audio))
            .transpose()?;
        let audio_encoder = audio_vae
            .as_ref()
            .filter(|_| denoises.is_some())
            .map(|config| AudioEncoder::new(config, &audio))
            .transpose()?;
        let track = audio_vae.filter(|_| muxes);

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
        self.next_request(request)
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
        self.build_workspace(request)
    }

    fn forward(&self, batch: &mut Batch<H3State>) -> Result<Outputs> {
        match batch.function() {
            "encode" => self.encode(batch),
            "noise" => self.noise(batch),
            "start" => self.start(batch),
            "condition" => self.condition(batch),
            "condition_media" => self.condition_media(batch),
            "condition_audio" => self.condition_audio(batch),
            "denoise" => self.denoise(batch),
            "gather_video" => self.gather_video(batch),
            "decode_video" => self.decode_video(batch),
            "decode_audio" => self.decode_audio(batch),
            "splice" => self.splice(batch),
            other => Err(Error::new(format!(
                "MiniMax-H3 computes no function `{other}`"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use hlse::model::{AdapterRole, Model};

    use super::MinimaxH3;

    #[test]
    fn declares_fastvideo_lora_v2_adapter_format() {
        let format = MinimaxH3::adapter_format().expect("MiniMax-H3 declares an adapter format");
        assert_eq!(format.format, "fastvideo-lora-v2");
        assert_eq!(format.file, "adapter_model.safetensors");
        assert_eq!(format.contract, "fastvideo_inference.json");
        assert_eq!(format.low_rank_key, "low_rank_tensors");
        assert_eq!(format.diff_key, "diff_tensors");
        assert_eq!(format.assigned_key, "set_weight_tensors");
        assert_eq!(format.rank_key.as_deref(), Some("rank"));

        let diff_b = format
            .rules
            .iter()
            .position(|rule| rule.suffix == ".diff_b" && rule.role == AdapterRole::Diff)
            .expect(".diff_b rule");
        let diff = format
            .rules
            .iter()
            .position(|rule| rule.suffix == ".diff" && rule.role == AdapterRole::Diff)
            .expect(".diff rule");
        assert!(diff_b < diff, ".diff_b must match before .diff");
    }
}
