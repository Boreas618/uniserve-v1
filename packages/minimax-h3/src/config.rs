//! What the model reads of its checkpoint: the network's configuration, the schedule its
//! schedulers and a student's contract state, and the pipeline's fixed rules.

use serde_json::Value;
use uniserve::prelude::*;

/// Frames per second of every generated video.
pub(crate) const FPS: u32 = 24;

/// Audio latent steps per second.
pub(crate) const AUDIO_LATENTS_PER_SECOND: u32 = 40;

/// Samples one audio latent step covers at 32 kHz.
pub(crate) const AUDIO_HOP: u32 = 32_000 / AUDIO_LATENTS_PER_SECOND;

/// Channels of every audio track: stereo, packed channel-major.
pub(crate) const AUDIO_CHANNELS: u32 = 2;

/// The video VAE's spatial compression: one latent cell per `16 x 16` pixels.
pub(crate) const LATENT_COMPRESSION: u32 = 16;

/// The transformer's patch side in latent cells.
pub(crate) const PATCH_SIDE: u32 = 2;

/// Pixels along one side of a denoiser patch.
pub(crate) const PATCH_PIXELS: u32 = LATENT_COMPRESSION * PATCH_SIDE;

/// The training schedule a distilled student's rungs count in.
const NUM_TRAIN_TIMESTEPS: f64 = 1000.0;

/// The sigma points of the released schedule.
const UNIFORM_GRID_POINTS: usize = 50;

/// A student's contract, beside its network.
const CONTRACT: &str = "fastvideo_inference.json";

/// A ModelOpt export's manifest of its packed projections.
const MODELOPT_MANIFEST: &str = "modelopt_manifest.json";

/// The tile shapes `[frames, rows, columns]` of the sparse attention's tile sizes.
const TILE_SHAPES: [(u32, [u32; 3]); 2] = [(64, [4, 4, 4]), (128, [4, 4, 8])];

/// How the video VAE divides frames into clips: `17n + 5` frames, five latent frames a clip and
/// two for the 5-frame tail.
pub(crate) struct FrameClips {
    pub(crate) min_frames: u32,
    pub(crate) clip_frames: u32,
    pub(crate) clip_latent_frames: u32,
    pub(crate) tail_latent_frames: u32,
}

pub(crate) const FRAMES: FrameClips = FrameClips {
    min_frames: 22,
    clip_frames: 17,
    clip_latent_frames: 5,
    tail_latent_frames: 2,
};

impl FrameClips {
    /// The fewest legal frames of at least `requested`.
    pub(crate) const fn align_up(&self, requested: u32) -> u32 {
        let beyond = requested.saturating_sub(self.min_frames);
        self.min_frames + beyond.div_ceil(self.clip_frames) * self.clip_frames
    }

    /// The latent frames `frames` encode to: a clip's latents per clip, less what the tail drops.
    pub(crate) const fn latent_frames(&self, frames: u32) -> u32 {
        match frames {
            0 => 0,
            1 => 1,
            _ => {
                frames.div_ceil(self.clip_frames) * self.clip_latent_frames
                    - (self.clip_latent_frames - self.tail_latent_frames)
            }
        }
    }
}

/// A field of a sidecar, or the refusal that names it.
fn field<'a>(value: &'a Value, file: &str, name: &str) -> Result<&'a Value> {
    value
        .get(name)
        .ok_or_else(|| Error::new(format!("{file} states no `{name}`")))
}

fn count(value: &Value, file: &str, name: &str) -> Result<u32> {
    field(value, file, name)?
        .as_u64()
        .and_then(|count| u32::try_from(count).ok())
        .ok_or_else(|| Error::new(format!("{file}.{name} is not a count")))
}

fn number(value: &Value, file: &str, name: &str) -> Result<f64> {
    field(value, file, name)?
        .as_f64()
        .ok_or_else(|| Error::new(format!("{file}.{name} is not a number")))
}

/// The JSON file `name` of the checkpoint.
fn sidecar(checkpoint: &Checkpoint, name: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&checkpoint.file(name)?)?)
}

/// The diffusion transformer's configuration, `transformer/config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransformerConfig {
    pub(crate) hidden_size: u32,
    pub(crate) num_attention_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) num_hidden_layers: u32,
    pub(crate) num_refiner_layers: u32,
    pub(crate) intermediate_size: u32,
    pub(crate) video_channels: u32,
    pub(crate) audio_channels: u32,
    pub(crate) text_dim: u32,
    pub(crate) frequency_dim: u32,
    pub(crate) time_dim: u32,
    pub(crate) rope_frequency_dim: u32,
    pub(crate) rope_theta: f32,
    pub(crate) norm_eps: f32,
    pub(crate) qk_norm_eps: f32,
}

impl TransformerConfig {
    fn read(value: &Value, file: &str) -> Result<Self> {
        let patch: Vec<u64> = field(value, file, "patch_size")?
            .as_array()
            .map(|axes| axes.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        if patch != [1, 2, 2] {
            return Err(Error::new(format!(
                "{file}.patch_size is {patch:?}: the packing is written for [1, 2, 2] patches"
            )));
        }
        if value.get("pdd_steps").is_some() {
            return Err(Error::new(format!(
                "{file} states a parallel-decoding student's stacked heads, which this package \
                 does not compute"
            )));
        }

        Ok(Self {
            hidden_size: count(value, file, "hidden_size")?,
            num_attention_heads: count(value, file, "num_attention_heads")?,
            head_dim: count(value, file, "attention_head_dim")?,
            num_hidden_layers: count(value, file, "num_layers")?,
            num_refiner_layers: count(value, file, "num_refiner_layers")?,
            intermediate_size: count(value, file, "ffn_dim")?,
            video_channels: count(value, file, "in_channels")?,
            audio_channels: count(value, file, "audio_in_channels")?,
            text_dim: count(value, file, "text_dim")?,
            frequency_dim: count(value, file, "freq_dim")?,
            time_dim: count(value, file, "time_embed_dim")?,
            rope_frequency_dim: count(value, file, "rope_freq_dim")?,
            rope_theta: number(value, file, "rope_theta")? as f32,
            norm_eps: number(value, file, "norm_eps")? as f32,
            qk_norm_eps: number(value, file, "qk_norm_eps")? as f32,
        })
    }

    /// The leading channels of a head the rotation turns: `2 · rope_freq_dim` per axis of three.
    pub(crate) const fn rotated(&self) -> u32 {
        6 * self.rope_frequency_dim
    }

    /// The width of a patch row: a `2 x 2` patch of every latent channel.
    pub(crate) const fn patch_width(&self) -> u32 {
        4 * self.video_channels
    }
}

/// A FastH3 student's video sparse attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VsaConfig {
    pub(crate) tile_rows: u32,
    pub(crate) sparsity: f64,
    /// The keep rate of a reference's tiles, when it differs from the generated video's.
    pub(crate) reference_keep: Option<f64>,
}

impl VsaConfig {
    /// The tile's extents `[frames, rows, columns]` over a video's patch grid.
    pub(crate) fn tile_shape(&self) -> [u32; 3] {
        TILE_SHAPES
            .iter()
            .find_map(|(rows, shape)| (*rows == self.tile_rows).then_some(*shape))
            .unwrap_or([1, 1, self.tile_rows])
    }

    /// The tiles of `tiles` a query keeps at the keep rate `rate`: at least one.
    pub(crate) fn kept_tiles(rate: f64, tiles: u32) -> u32 {
        ((rate * f64::from(tiles)).ceil() as u32).clamp(1, tiles.max(1))
    }

    /// The keep rates of a reference's tiles and of the generated video's.
    pub(crate) fn keep_rates(&self) -> (f64, f64) {
        let target = 1.0 - self.sparsity;
        let reference = self
            .reference_keep
            .map_or(target, |keep| 1.0 - (1.0 - keep));

        (reference, target)
    }
}

/// `shift · t / (1 + (shift − 1) · t)`: a flow-matching level shifted toward noise.
fn time_shift(value: f64, shift: f64) -> f64 {
    shift * value / (1.0 + (shift - 1.0) * value)
}

/// The noise levels of the video and the audio trajectories: one per evaluation and the clean
/// endpoint.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScheduleConfig {
    pub(crate) video_sigmas: Vec<f32>,
    pub(crate) audio_sigmas: Vec<f32>,
}

impl ScheduleConfig {
    /// The released grid: `points` levels from one to zero, shifted, repeats dropped.
    fn uniform(points: usize, video_shift: f32, audio_shift: f32) -> Self {
        let sigmas = |shift: f32| -> Vec<f32> {
            let step = (0.0 - 1.0) / (points - 1) as f64;
            let mut levels: Vec<f32> = Vec::with_capacity(points);
            for index in 0..points {
                let value = match index {
                    0 => 1.0,
                    last if last == points - 1 => 0.0,
                    _ => 1.0 + index as f64 * step,
                };
                // The shift is evaluated in FP32 on the FP32 level.
                let (value, shift) = (value as f32, shift);
                let level = shift * value / (1.0 + (shift - 1.0) * value);
                if levels
                    .last()
                    .is_none_or(|last| last.to_bits() != level.to_bits())
                {
                    levels.push(level);
                }
            }
            levels
        };

        Self {
            video_sigmas: sigmas(video_shift),
            audio_sigmas: sigmas(audio_shift),
        }
    }

    /// A distilled student's ladder: each rung of the training schedule shifted in FP64 and
    /// rounded once, then the clean endpoint.
    fn ladder(rungs: &[u32], video_shift: f32, audio_shift: f32) -> Self {
        let sigmas = |shift: f32| -> Vec<f32> {
            let mut levels: Vec<f32> = rungs
                .iter()
                .map(|rung| {
                    time_shift(f64::from(*rung) / NUM_TRAIN_TIMESTEPS, f64::from(shift)) as f32
                })
                .collect();
            levels.push(0.0);
            levels
        };

        Self {
            video_sigmas: sigmas(video_shift),
            audio_sigmas: sigmas(audio_shift),
        }
    }

    /// The evaluations of the schedule.
    pub(crate) fn num_steps(&self) -> usize {
        self.video_sigmas.len().saturating_sub(1)
    }
}

/// The network the deployment denoises with: its transformer, its schedule and its attention.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DenoiserConfig {
    pub(crate) transformer: TransformerConfig,
    pub(crate) schedule: ScheduleConfig,
    pub(crate) vsa: Option<VsaConfig>,
    /// The checkpoint's directory of the network's weights.
    pub(crate) network: &'static str,
}

impl DenoiserConfig {
    /// The denoiser of `checkpoint`: a student's network as its contract states it, or the
    /// released `transformer` on the released grid.
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let shift = |name: &str| -> Result<f32> {
            let file = format!("{name}/scheduler_config.json");
            Ok(number(&sidecar(checkpoint, &file)?, &file, "shift")? as f32)
        };
        let shifts = (shift("scheduler")?, shift("audio_scheduler")?);

        // A ModelOpt export stores its projections packed, which this model reads as dense.
        if checkpoint.file(MODELOPT_MANIFEST).is_ok() {
            return Err(Error::new(format!(
                "the checkpoint is a ModelOpt export ({MODELOPT_MANIFEST}): its packed NVFP4 \
                 projections are not this package's representation of the weights"
            )));
        }

        let contract = checkpoint.file(CONTRACT).ok();
        let (network, schedule, vsa) = match contract {
            None => (
                "transformer",
                ScheduleConfig::uniform(UNIFORM_GRID_POINTS, shifts.0, shifts.1),
                None,
            ),
            Some(bytes) => {
                let contract: Value = serde_json::from_slice(&bytes)?;
                student(&contract, shifts)?
            }
        };

        let file = format!("{network}/config.json");
        Ok(Self {
            transformer: TransformerConfig::read(&sidecar(checkpoint, &file)?, &file)?,
            schedule,
            vsa,
            network,
        })
    }
}

/// A student's network, schedule and attention from its contract, over the schedulers' shifts.
fn student(
    contract: &Value,
    shifts: (f32, f32),
) -> Result<(&'static str, ScheduleConfig, Option<VsaConfig>)> {
    let text = |name: &str| contract.get(name).and_then(Value::as_str);

    let network = match text("task").or_else(|| text("model_type")) {
        Some("t2av") => "transformer",
        other => {
            return Err(Error::new(format!(
                "{CONTRACT} states the task {other:?}; this package denoises t2av students"
            )));
        }
    };
    for (key, shift) in [
        ("video_scheduler_shift", shifts.0),
        ("audio_scheduler_shift", shifts.1),
    ] {
        if let Some(stated) = contract.get(key).and_then(Value::as_f64)
            && stated as f32 != shift
        {
            return Err(Error::new(format!(
                "{CONTRACT}.{key} is {stated} and its scheduler states {shift}"
            )));
        }
    }

    let rungs: Vec<u32> = field(contract, CONTRACT, "dmd_denoising_steps")?
        .as_array()
        .map(|rungs| {
            rungs
                .iter()
                .filter_map(|rung| rung.as_u64().map(|rung| rung as u32))
                .collect()
        })
        .unwrap_or_default();
    if rungs.is_empty() {
        return Err(Error::new(format!(
            "{CONTRACT} states no dmd_denoising_steps"
        )));
    }

    let vsa = match text("attention_backend") {
        Some("DENSE") => None,
        Some("VIDEO_SPARSE_ATTN_H3") => Some(VsaConfig {
            tile_rows: count(contract, CONTRACT, "vsa_tile_size")?,
            sparsity: number(contract, CONTRACT, "vsa_sparsity")?,
            reference_keep: contract.get("vsa_ref_keep_rate").and_then(Value::as_f64),
        }),
        other => {
            return Err(Error::new(format!(
                "{CONTRACT} states the attention backend {other:?}"
            )));
        }
    };

    Ok((
        network,
        ScheduleConfig::ladder(&rungs, shifts.0, shifts.1),
        vsa,
    ))
}
