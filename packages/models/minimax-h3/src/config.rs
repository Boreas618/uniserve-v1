//! What the model reads of its checkpoint: the network's configuration, the schedule its
//! schedulers and a student's contract state. The family's fixed rules (its output clock, frame
//! rule and latent compression) are the request module's ([`crate::request`]).

use hlse::prelude::*;
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// Default training-schedule denominator when `scheduler_config.json` states no
/// `num_train_timesteps` (the released MiniMax-H3 scheduler config states `shift` only).
const DEFAULT_NUM_TRAIN_TIMESTEPS: f64 = 1000.0;

/// The sigma points of the released schedule.
const UNIFORM_GRID_POINTS: usize = 50;

/// A student's contract, beside its network.
pub(crate) const CONTRACT: &str = "fastvideo_inference.json";

/// The tile shapes `[frames, rows, columns]` of the sparse attention's tile sizes.
const TILE_SHAPES: [(u32, [u32; 3]); 2] = [(64, [4, 4, 4]), (128, [4, 4, 8])];

/// The JSON file `name` of the checkpoint, read as its typed fields: a missing field, a value of
/// another type, or a conversion's refusal names the file.
pub(crate) fn sidecar<T: DeserializeOwned>(checkpoint: &Checkpoint, name: &str) -> Result<T> {
    serde_json::from_slice(&checkpoint.file(name)?)
        .map_err(|error| Error::new(format!("{name}: {error}")))
}

/// The diffusion transformer's configuration, `transformer/config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "TransformerFile")]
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
    pub(crate) time_hidden_dim: u32,
    pub(crate) time_dim: u32,
    pub(crate) rope_frequency_dim: u32,
    pub(crate) rope_theta: f32,
    pub(crate) norm_eps: f32,
    pub(crate) qk_norm_eps: f32,
    /// Variance floor of the transformer's final output norm (`final_norm_eps`, defaulting to
    /// `norm_eps` when omitted).
    pub(crate) final_norm_eps: f32,
    /// The output heads each modality stacks: a parallel-decoding student's one per interval of
    /// its fine grid (`pdd_steps`), one for every other network.
    pub(crate) output_heads: u32,
}

/// The fields of `transformer/config.json`, as Diffusers' transformer states them.
#[derive(Deserialize)]
struct TransformerFile {
    patch_size: Vec<u32>,
    hidden_size: u32,
    num_attention_heads: u32,
    attention_head_dim: u32,
    num_layers: u32,
    num_refiner_layers: u32,
    ffn_dim: u32,
    in_channels: u32,
    audio_in_channels: u32,
    text_dim: u32,
    freq_dim: u32,
    time_embed_dim: u32,
    /// The timestep MLP's hidden width, `time_embed_dim` where the file states none.
    time_embed_hidden_dim: Option<u32>,
    rope_freq_dim: u32,
    rope_theta: f32,
    norm_eps: f32,
    qk_norm_eps: f32,
    final_norm_eps: Option<f32>,
    /// A parallel-decoding student's fine-grid intervals, one stacked head each.
    pdd_steps: Option<u32>,
}

impl TryFrom<TransformerFile> for TransformerConfig {
    type Error = Error;

    fn try_from(file: TransformerFile) -> Result<Self> {
        if file.patch_size != [1, 2, 2] {
            return Err(Error::new(format!(
                "patch_size is {:?}: the packing is written for [1, 2, 2] patches",
                file.patch_size
            )));
        }
        let output_heads = match file.pdd_steps {
            None => 1,
            Some(heads @ 2..) => heads,
            Some(heads) => {
                return Err(Error::new(format!(
                    "pdd_steps is {heads}: a parallel-decoding student stacks a head for each of \
                     at least two intervals"
                )));
            }
        };

        let time_hidden_dim = file.time_embed_hidden_dim.unwrap_or(file.time_embed_dim);
        let final_norm_eps = file.final_norm_eps.unwrap_or(file.norm_eps);

        for (name, value) in [
            ("hidden_size", file.hidden_size),
            ("num_attention_heads", file.num_attention_heads),
            ("attention_head_dim", file.attention_head_dim),
            ("num_layers", file.num_layers),
            ("ffn_dim", file.ffn_dim),
            ("in_channels", file.in_channels),
            ("audio_in_channels", file.audio_in_channels),
            ("text_dim", file.text_dim),
            ("freq_dim", file.freq_dim),
            ("time_embed_dim", file.time_embed_dim),
            ("time_embed_hidden_dim", time_hidden_dim),
            ("rope_freq_dim", file.rope_freq_dim),
        ] {
            if value == 0 {
                return Err(Error::new(format!("{name} must be positive")));
            }
        }
        if 6 * file.rope_freq_dim > file.attention_head_dim {
            return Err(Error::new(format!(
                "6 * rope_freq_dim ({}) exceeds attention_head_dim ({})",
                6 * file.rope_freq_dim,
                file.attention_head_dim
            )));
        }
        for (name, value) in [
            ("rope_theta", file.rope_theta),
            ("norm_eps", file.norm_eps),
            ("qk_norm_eps", file.qk_norm_eps),
            ("final_norm_eps", final_norm_eps),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} ({value}) must be finite and positive"
                )));
            }
        }

        Ok(Self {
            hidden_size: file.hidden_size,
            num_attention_heads: file.num_attention_heads,
            head_dim: file.attention_head_dim,
            num_hidden_layers: file.num_layers,
            num_refiner_layers: file.num_refiner_layers,
            intermediate_size: file.ffn_dim,
            video_channels: file.in_channels,
            audio_channels: file.audio_in_channels,
            text_dim: file.text_dim,
            frequency_dim: file.freq_dim,
            time_hidden_dim,
            time_dim: file.time_embed_dim,
            rope_frequency_dim: file.rope_freq_dim,
            rope_theta: file.rope_theta,
            norm_eps: file.norm_eps,
            qk_norm_eps: file.qk_norm_eps,
            final_norm_eps,
            output_heads,
        })
    }
}

impl TransformerConfig {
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
    /// The rows of a tile, never zero.
    pub(crate) tile_rows: u32,
    /// The tile's extents `[frames, rows, columns]` over a video's patch grid, whose product is
    /// `tile_rows`: the known tile sizes' cubes ([`TILE_SHAPES`]), else one run of `tile_rows`
    /// columns.
    pub(crate) tile_shape: [u32; 3],
    pub(crate) sparsity: f64,
    /// The keep rate of a reference's tiles, when it differs from the generated video's.
    pub(crate) reference_keep: Option<f64>,
}

impl VsaConfig {
    /// The sparse attention of tiles of `tile_rows` rows: refused for an empty tile.
    fn new(tile_rows: u32, sparsity: f64, reference_keep: Option<f64>) -> Result<Self> {
        if tile_rows == 0 {
            return Err(Error::new(format!(
                "{CONTRACT} states a vsa_tile_size of 0"
            )));
        }
        if !sparsity.is_finite() || !(0.0..1.0).contains(&sparsity) {
            return Err(Error::new(format!(
                "{CONTRACT} states vsa_sparsity={sparsity}, expected finite value in [0, 1)"
            )));
        }
        if let Some(keep) = reference_keep
            && (!keep.is_finite() || !(0.0..=1.0).contains(&keep))
        {
            return Err(Error::new(format!(
                "{CONTRACT} states vsa_ref_keep_rate={keep}, expected finite value in [0, 1]"
            )));
        }
        let tile_shape = TILE_SHAPES
            .iter()
            .find_map(|(rows, shape)| (*rows == tile_rows).then_some(*shape))
            .unwrap_or([1, 1, tile_rows]);
        Ok(Self {
            tile_rows,
            tile_shape,
            sparsity,
            reference_keep,
        })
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
    video_sigmas: Vec<f32>,
    audio_sigmas: Vec<f32>,
    /// The schedulers' shifts `(video, audio)`.
    pub(crate) shifts: (f32, f32),
    /// A parallel-decoding student's block boundaries on its fine grid, from zero to its
    /// interval count; empty for a network with one head per evaluation.
    nodes: Vec<u32>,
    /// The fixed point of both shifts on a parallel-decoding student's fine grid; one where
    /// there is no such grid.
    pub(crate) max_t: f32,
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
            shifts: (video_shift, audio_shift),
            nodes: Vec::new(),
            max_t: 1.0,
        }
    }

    /// A distilled student's ladder: each rung of the training schedule shifted in FP64 and
    /// rounded once, then the clean endpoint.
    fn ladder(rungs: &[u32], video_shift: f32, audio_shift: f32, train_timesteps: f64) -> Self {
        let sigmas = |shift: f32| -> Vec<f32> {
            let mut levels: Vec<f32> = rungs
                .iter()
                .map(|rung| time_shift(f64::from(*rung) / train_timesteps, f64::from(shift)) as f32)
                .collect();
            levels.push(0.0);
            levels
        };

        Self {
            video_sigmas: sigmas(video_shift),
            audio_sigmas: sigmas(audio_shift),
            shifts: (video_shift, audio_shift),
            nodes: Vec::new(),
            max_t: 1.0,
        }
    }

    /// A parallel-decoding student's block grid: one evaluation per block of a fine grid of
    /// `intervals` intervals from `max_t` to zero, the blocks bounded by `nodes`. A node's level
    /// is the fine grid's `u = linspace(max_t, 0, intervals + 1)[node]` under the fixed-point
    /// shift `f_s(u) = s · u · max_t / (u · (s − 1) + max_t)`, in FP64 and rounded once.
    fn blocks(
        intervals: u32,
        nodes: &[u32],
        max_t: f32,
        (video_shift, audio_shift): (f32, f32),
    ) -> Result<Self> {
        if nodes.len() < 2
            || nodes[0] != 0
            || nodes.last() != Some(&intervals)
            || nodes.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::new(format!(
                "parallel-decoding nodes {nodes:?} do not rise from 0 to the {intervals} \
                 intervals of the student's heads"
            )));
        }
        if !max_t.is_finite() || max_t <= 0.0 || max_t > 1.0 {
            return Err(Error::new(format!(
                "a parallel-decoding grid's largest time is in (0, 1], not {max_t}"
            )));
        }

        let grid = linspace(f64::from(max_t), 0.0, intervals as usize + 1);
        let sigmas = |shift: f32| -> Vec<f32> {
            let (shift, max_t) = (f64::from(shift), f64::from(max_t));
            nodes
                .iter()
                .map(|node| {
                    let level = grid[*node as usize];
                    (shift * level * max_t / (level * (shift - 1.0) + max_t)) as f32
                })
                .collect()
        };

        Ok(Self {
            video_sigmas: sigmas(video_shift),
            audio_sigmas: sigmas(audio_shift),
            shifts: (video_shift, audio_shift),
            nodes: nodes.to_vec(),
            max_t,
        })
    }

    /// The evaluations of the schedule.
    pub(crate) fn num_steps(&self) -> usize {
        self.video_sigmas.len().saturating_sub(1)
    }

    /// The `(sigma, sigma_next)` pair of the video trajectory at evaluation `step`.
    pub(crate) fn video_step(&self, step: usize) -> (f32, f32) {
        (self.video_sigmas[step], self.video_sigmas[step + 1])
    }

    /// The `(sigma, sigma_next)` pair of the audio trajectory at evaluation `step`.
    pub(crate) fn audio_step(&self, step: usize) -> (f32, f32) {
        (self.audio_sigmas[step], self.audio_sigmas[step + 1])
    }

    /// The `(video, audio)` sigma levels entering evaluation `step`.
    pub(crate) fn step_sigmas(&self, step: usize) -> (f32, f32) {
        (self.video_sigmas[step], self.audio_sigmas[step])
    }

    /// The interval count of a parallel-decoding schedule, or `None` for a single-head schedule.
    pub(crate) fn parallel_intervals(&self) -> Option<u32> {
        self.nodes.last().copied()
    }

    /// The levels `(video, audio)` a fresh draw is scaled to before the first evaluation: a
    /// parallel-decoding grid's first nodes. The released and the distilled grids start from
    /// unit noise, though a distilled grid's first level is below one too, so the grid's kind
    /// decides and not its first number.
    pub(crate) fn start_sigmas(&self) -> Option<(f32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        Some((*self.video_sigmas.first()?, *self.audio_sigmas.first()?))
    }

    /// The fusion weights of a parallel-decoding student's stacked heads under `shift`,
    /// `[blocks, intervals]` row-major in FP32: row `b` holds block `b`'s fine-grid increments
    /// `f_s(u[j + 1]) − f_s(u[j])` at its own intervals, in the cancellation-free form
    /// `s · M² · (b − a) / (D(a) · D(b))` with `D(u) = M + (s − 1) · u`, normalized by their
    /// sum in FP64 and rounded once, and zeros elsewhere. Their sum is the block's node-level
    /// increment, so an Euler step between the node levels applies the fused head.
    pub(crate) fn head_weights(&self, shift: f32) -> Result<Vec<f32>> {
        let Some(intervals) = self.nodes.last().copied() else {
            return Err(Error::new(
                "a schedule of one head per evaluation fuses no heads",
            ));
        };
        let (shift, max_t) = (f64::from(shift), f64::from(self.max_t));
        let grid = linspace(max_t, 0.0, intervals as usize + 1);
        let increments: Vec<f64> = grid
            .windows(2)
            .map(|pair| {
                let (start, end) = (pair[0], pair[1]);
                shift * max_t * max_t * (end - start)
                    / ((max_t + (shift - 1.0) * start) * (max_t + (shift - 1.0) * end))
            })
            .collect();

        let intervals = intervals as usize;
        let mut weights = vec![0.0_f32; (self.nodes.len() - 1) * intervals];
        for (block, span) in self.nodes.windows(2).enumerate() {
            let (start, end) = (span[0] as usize, span[1] as usize);
            let total: f64 = increments[start..end].iter().sum();
            if !total.is_finite() || total == 0.0 {
                return Err(Error::new(format!(
                    "the integration weights of parallel-decoding block {block} sum to {total}"
                )));
            }
            for interval in start..end {
                weights[block * intervals + interval] = (increments[interval] / total) as f32;
            }
        }
        Ok(weights)
    }
}

/// `count` evenly spaced values from `start` to `end`, both ends exact.
fn linspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    let step = (end - start) / (count.max(2) - 1) as f64;
    (0..count)
        .map(|index| match index {
            0 => start,
            last if last == count - 1 => end,
            _ => start + index as f64 * step,
        })
        .collect()
}

/// The networks a release holds, of which a rank denoises with the one its checkpoint presents.
const NETWORKS: [&str; 2] = ["transformer", "transformer_ref"];

/// The network the deployment denoises with: its transformer, its schedule and its attention.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DenoiserConfig {
    pub(crate) transformer: TransformerConfig,
    pub(crate) schedule: ScheduleConfig,
    pub(crate) vsa: Option<VsaConfig>,
    /// The checkpoint's directory of the network's weights: the first of [`Self::networks`].
    pub(crate) network: &'static str,
    /// Every network the checkpoint presents ([`networks`]), each a denoiser block of its own.
    pub(crate) networks: Vec<&'static str>,
}

impl DenoiserConfig {
    /// The denoiser of `checkpoint`: a student's network as its contract states it, or the
    /// release's network on the released grid. A release holds the base network and the
    /// reference-conditioned one, and the checkpoint a rank opens presents the one the rank
    /// denoises with.
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let read_scheduler = |name: &str| -> Result<SchedulerFile> {
            let file = format!("{name}/scheduler_config.json");
            let sched: SchedulerFile = sidecar(checkpoint, &file)?;
            sched.validate(&file)?;
            Ok(sched)
        };
        let video_sched = read_scheduler("scheduler")?;
        let audio_sched = read_scheduler("audio_scheduler")?;
        let shifts = (video_sched.shift, audio_sched.shift);
        let train_timesteps = video_sched
            .num_train_timesteps
            .unwrap_or(DEFAULT_NUM_TRAIN_TIMESTEPS);

        let stated = contract(checkpoint)?;
        let networks = presented(checkpoint, stated.as_ref())?;
        let network = networks[0];

        let file = format!("{network}/config.json");
        let transformer: TransformerConfig = sidecar(checkpoint, &file)?;
        let (schedule, vsa) = match &stated {
            None => (
                ScheduleConfig::uniform(UNIFORM_GRID_POINTS, shifts.0, shifts.1),
                None,
            ),
            Some(contract) => student(contract, &transformer, shifts, train_timesteps)?,
        };

        // Only a parallel-decoding schedule has more than one head, one for each interval.
        let intervals = schedule.parallel_intervals();
        if intervals != (transformer.output_heads > 1).then_some(transformer.output_heads) {
            return Err(Error::new(format!(
                "{file} states {} output heads for a schedule of {intervals:?} parallel-decoding \
                 intervals",
                transformer.output_heads
            )));
        }

        Ok(Self {
            transformer,
            schedule,
            vsa,
            network,
            networks,
        })
    }
}

/// The networks `checkpoint` presents, each a denoiser block of its own: a student's one network
/// as its contract states it, or each of the release's [`NETWORKS`] whose configuration the
/// checkpoint holds. A rank opens the first, and the base presents a rank only the networks of
/// the blocks its deployment runs, so a release's rank denoises with the one its deployment
/// places.
///
/// # Errors
///
/// A contract that names no network, or a release that holds none.
pub(crate) fn networks(checkpoint: &Checkpoint) -> Result<Vec<&'static str>> {
    presented(checkpoint, contract(checkpoint)?.as_ref())
}

/// The networks `checkpoint` presents ([`networks`]) under its contract `stated`, `None` for a
/// release: never empty.
fn presented(checkpoint: &Checkpoint, stated: Option<&Contract>) -> Result<Vec<&'static str>> {
    if let Some(contract) = stated {
        return Ok(vec![contract.network()?]);
    }
    let held: Vec<&'static str> = NETWORKS
        .into_iter()
        .filter(|network| checkpoint.file(&format!("{network}/config.json")).is_ok())
        .collect();
    if held.is_empty() {
        return Err(Error::new(format!(
            "the checkpoint presents none of the networks {NETWORKS:?}"
        )));
    }
    Ok(held)
}

/// A scheduler's configuration, `scheduler/scheduler_config.json` and
/// `audio_scheduler/scheduler_config.json`.
#[derive(Deserialize)]
struct SchedulerFile {
    /// The flow-matching shift of the scheduler's levels.
    shift: f32,
    /// Optional training-schedule step count when stated in `scheduler_config.json`.
    num_train_timesteps: Option<f64>,
}

impl SchedulerFile {
    fn validate(&self, file: &str) -> Result<()> {
        if !self.shift.is_finite() || self.shift <= 0.0 {
            return Err(Error::new(format!(
                "{file} states shift={}, expected finite positive value",
                self.shift
            )));
        }
        if let Some(timesteps) = self.num_train_timesteps
            && (!timesteps.is_finite() || timesteps <= 0.0)
        {
            return Err(Error::new(format!(
                "{file} states num_train_timesteps={timesteps}, expected finite positive value"
            )));
        }
        Ok(())
    }
}

/// The attention a student's network computes (`attention_backend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
enum AttentionBackend {
    /// Dense attention over every token.
    #[serde(rename = "DENSE")]
    Dense,
    /// The video sparse attention of [`VsaConfig`].
    #[serde(rename = "VIDEO_SPARSE_ATTN_H3")]
    VideoSparse,
}

/// A distilled student's contract, [`CONTRACT`]: the network it distils, its schedule and its
/// attention.
#[derive(Deserialize)]
pub(crate) struct Contract {
    /// A text-to-audio-video student's task, `t2av`.
    task: Option<String>,
    /// A reference-conditioned student's model type, `ref2va`, and the network it distils.
    model_type: Option<String>,
    transformer_component: Option<String>,
    /// The shifts the student was trained under, equal to the schedulers' where stated.
    video_scheduler_shift: Option<f32>,
    audio_scheduler_shift: Option<f32>,
    /// A DMD student's rungs of the training schedule.
    dmd_denoising_steps: Option<Vec<u32>>,
    /// A parallel-decoding student's block boundaries on its fine grid, and the grid's largest
    /// time.
    pdd_step_indices: Option<Vec<u32>>,
    grid_max_t: Option<f32>,
    attention_backend: Option<AttentionBackend>,
    vsa_tile_size: Option<u32>,
    vsa_sparsity: Option<f64>,
    vsa_ref_keep_rate: Option<f64>,
}

/// The contract of `checkpoint`, where it is a student's: a checkpoint that holds no [`CONTRACT`] is a
/// release.
///
/// # Errors
///
/// A contract whose fields are malformed.
pub(crate) fn contract(checkpoint: &Checkpoint) -> Result<Option<Contract>> {
    let Ok(bytes) = checkpoint.file(CONTRACT) else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| Error::new(format!("{CONTRACT}: {error}")))
}

impl Contract {
    /// The network the contract distils: a `t2av` student's `transformer` (`task`), or a
    /// `ref2va` student's `transformer_component` (`model_type`), which its task names.
    pub(crate) fn network(&self) -> Result<&'static str> {
        match (self.task.as_deref(), self.model_type.as_deref()) {
            (Some("t2av"), None) => Ok("transformer"),
            (None, Some("ref2va")) => match self.transformer_component.as_deref() {
                None | Some("transformer_ref") => Ok("transformer_ref"),
                Some(other) => Err(Error::new(format!(
                    "{CONTRACT} states a ref2va student of the network `{other}`; ref2va is \
                     `transformer_ref`'s task"
                ))),
            },
            (task, model_type) => Err(Error::new(format!(
                "{CONTRACT} states the task {task:?} and the model type {model_type:?}; this \
                 package denoises t2av and ref2va students"
            ))),
        }
    }
}

/// The field `name` of the contract, or the refusal that names it.
fn stated<T: Copy>(value: Option<T>, name: &str) -> Result<T> {
    value.ok_or_else(|| Error::new(format!("{CONTRACT} states no `{name}`")))
}

/// A student's schedule and attention from its contract, over the schedulers' shifts: a DMD
/// ladder of training-schedule rungs, or a parallel-decoding block grid over the network's
/// stacked heads.
fn student(
    contract: &Contract,
    transformer: &TransformerConfig,
    shifts: (f32, f32),
    train_timesteps: f64,
) -> Result<(ScheduleConfig, Option<VsaConfig>)> {
    for (key, stated, shift) in [
        (
            "video_scheduler_shift",
            contract.video_scheduler_shift,
            shifts.0,
        ),
        (
            "audio_scheduler_shift",
            contract.audio_scheduler_shift,
            shifts.1,
        ),
    ] {
        if let Some(stated) = stated
            && stated != shift
        {
            return Err(Error::new(format!(
                "{CONTRACT}.{key} is {stated} and its scheduler states {shift}"
            )));
        }
    }

    let schedule = match (&contract.dmd_denoising_steps, &contract.pdd_step_indices) {
        (Some(rungs), None) if !rungs.is_empty() => {
            ScheduleConfig::ladder(rungs, shifts.0, shifts.1, train_timesteps)
        }
        (None, Some(nodes)) => ScheduleConfig::blocks(
            transformer.output_heads,
            nodes,
            stated(contract.grid_max_t, "grid_max_t")?,
            shifts,
        )?,
        _ => {
            return Err(Error::new(format!(
                "{CONTRACT} states one schedule: dmd_denoising_steps or pdd_step_indices"
            )));
        }
    };

    let vsa = match contract.attention_backend {
        Some(AttentionBackend::Dense) => None,
        Some(AttentionBackend::VideoSparse) => Some(VsaConfig::new(
            stated(contract.vsa_tile_size, "vsa_tile_size")?,
            stated(contract.vsa_sparsity, "vsa_sparsity")?,
            contract.vsa_ref_keep_rate,
        )?),
        None => {
            return Err(Error::new(format!(
                "{CONTRACT} states no attention_backend"
            )));
        }
    };

    Ok((schedule, vsa))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_transformer_json() -> serde_json::Value {
        serde_json::json!({
            "patch_size": [1, 2, 2],
            "num_attention_heads": 56,
            "attention_head_dim": 128,
            "hidden_size": 5376,
            "num_layers": 50,
            "num_refiner_layers": 2,
            "ffn_dim": 14336,
            "in_channels": 24,
            "audio_in_channels": 32,
            "text_dim": 5120,
            "freq_dim": 256,
            "time_embed_hidden_dim": 5376,
            "time_embed_dim": 2688,
            "rope_freq_dim": 16,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "qk_norm_eps": 1e-5,
            "final_norm_eps": 2e-5
        })
    }

    #[test]
    fn transformer_config_parses_final_norm_eps_and_validates_bounds() {
        let cfg: TransformerConfig =
            serde_json::from_value(valid_transformer_json()).expect("valid transformer config");
        assert_eq!(cfg.final_norm_eps, 2e-5);
        assert_eq!(cfg.rotated(), 96);
        assert_eq!(cfg.patch_width(), 96);

        // Omitting final_norm_eps falls back to norm_eps.
        let mut omitted = valid_transformer_json();
        omitted.as_object_mut().unwrap().remove("final_norm_eps");
        let cfg_omitted: TransformerConfig =
            serde_json::from_value(omitted).expect("valid omitted final_norm_eps");
        assert_eq!(cfg_omitted.final_norm_eps, 1e-5);

        // Boundary rejections.
        for (field, bad_val) in [
            ("hidden_size", serde_json::json!(0)),
            ("num_attention_heads", serde_json::json!(0)),
            ("attention_head_dim", serde_json::json!(0)),
            ("num_layers", serde_json::json!(0)),
            ("ffn_dim", serde_json::json!(0)),
            ("rope_freq_dim", serde_json::json!(0)),
            ("rope_freq_dim", serde_json::json!(22)), // 6 * 22 = 132 > 128
            ("rope_theta", serde_json::json!(0.0)),
            ("norm_eps", serde_json::json!(-1e-5)),
            ("qk_norm_eps", serde_json::json!(0.0)),
            ("final_norm_eps", serde_json::json!(0.0)),
        ] {
            let mut mutated = valid_transformer_json();
            mutated[field] = bad_val;
            assert!(
                serde_json::from_value::<TransformerConfig>(mutated).is_err(),
                "expected TransformerConfig to reject {field}"
            );
        }
    }

    #[test]
    fn scheduler_and_vsa_reject_invalid_bounds() {
        let ok = SchedulerFile {
            shift: 12.0,
            num_train_timesteps: Some(1000.0),
        };
        assert!(ok.validate("scheduler/scheduler_config.json").is_ok());

        for bad in [
            SchedulerFile {
                shift: 0.0,
                num_train_timesteps: None,
            },
            SchedulerFile {
                shift: f32::NAN,
                num_train_timesteps: None,
            },
            SchedulerFile {
                shift: 12.0,
                num_train_timesteps: Some(0.0),
            },
            SchedulerFile {
                shift: 12.0,
                num_train_timesteps: Some(-100.0),
            },
        ] {
            assert!(bad.validate("scheduler/scheduler_config.json").is_err());
        }

        assert!(VsaConfig::new(64, 0.85, Some(0.5)).is_ok());
        assert!(VsaConfig::new(0, 0.85, None).is_err());
        assert!(VsaConfig::new(64, 1.0, None).is_err());
        assert!(VsaConfig::new(64, -0.1, None).is_err());
        assert!(VsaConfig::new(64, 0.5, Some(1.1)).is_err());
    }

    const DIFFUSERS_META_KEYS: &[&str] = &["_class_name", "_diffusers_version"];

    const TEXT_ENCODER_NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "model_type",
        "tie_word_embeddings",
        "transformers_version",
        "vision_end_token_id",
        "vision_start_token_id",
        "vision_config.hidden_act",
        "vision_config.initializer_range",
        "vision_config.model_type",
        "text_config.attention_bias",
        "text_config.attention_dropout",
        "text_config.bos_token_id",
        "text_config.dtype",
        "text_config.eos_token_id",
        "text_config.hidden_act",
        "text_config.initializer_range",
        "text_config.model_type",
        "text_config.rope_scaling.mrope_interleaved",
        "text_config.rope_scaling.rope_type",
        "text_config.use_cache",
    ];

    #[test]
    fn config_json_strict_full_key_coverage_all_subconfigs() {
        let parse_transformer = |raw: &str| {
            serde_json::from_str::<TransformerConfig>(raw)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        let tx_fixture = serde_json::to_string(&valid_transformer_json()).unwrap();
        layers::config_audit::assert_all_keys_accounted(
            "minimax-h3-transformer-fixture",
            &tx_fixture,
            &[],
            DIFFUSERS_META_KEYS,
            parse_transformer,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "minimax-h3-transformer-fixture",
            &tx_fixture,
            None,
            &[],
            DIFFUSERS_META_KEYS,
            parse_transformer,
        );

        let parse_scheduler = |raw: &str| {
            let file: SchedulerFile = serde_json::from_str(raw).map_err(|e| e.to_string())?;
            file.validate("scheduler/scheduler_config.json")
                .map_err(|e| e.to_string())
        };
        const SCHED_FIXTURE: &str = r#"{
            "_class_name": "MiniMaxH3Scheduler",
            "_diffusers_version": "0.36.0.dev0",
            "shift": 12.0
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "minimax-h3-scheduler-fixture",
            SCHED_FIXTURE,
            &[],
            DIFFUSERS_META_KEYS,
            parse_scheduler,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "minimax-h3-scheduler-fixture",
            SCHED_FIXTURE,
            None,
            &[],
            DIFFUSERS_META_KEYS,
            parse_scheduler,
        );

        let parse_text = |raw: &str| {
            crate::text::TextConfig::parse_json(raw.as_bytes(), "text_encoder/config.json")
                .map_err(|e| e.to_string())?;
            layers::vision::VisionConfig::from_json(raw.as_bytes(), "text_encoder/config.json")
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        const TEXT_FIXTURE: &str = r#"{
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "image_token_id": 151655,
            "model_type": "qwen3_vl",
            "tie_word_embeddings": false,
            "transformers_version": "4.57.0",
            "video_token_id": 151656,
            "vision_end_token_id": 151653,
            "vision_start_token_id": 151652,
            "text_config": {
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 151643,
                "dtype": "bfloat16",
                "eos_token_id": 151645,
                "head_dim": 128,
                "hidden_act": "silu",
                "hidden_size": 5120,
                "initializer_range": 0.02,
                "intermediate_size": 25600,
                "max_position_embeddings": 262144,
                "model_type": "qwen3_vl_text",
                "num_attention_heads": 64,
                "num_hidden_layers": 64,
                "num_key_value_heads": 8,
                "rms_norm_eps": 1e-6,
                "rope_scaling": {
                    "mrope_interleaved": true,
                    "mrope_section": [24, 20, 20],
                    "rope_type": "default"
                },
                "rope_theta": 5000000.0,
                "use_cache": true,
                "vocab_size": 151936
            },
            "vision_config": {
                "deepstack_visual_indexes": [8, 16, 24],
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "initializer_range": 0.02,
                "intermediate_size": 4304,
                "model_type": "qwen3_vl",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 5120,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        }"#;
        let text_nested = &["text_config", "text_config.rope_scaling", "vision_config"];
        layers::config_audit::assert_all_keys_accounted(
            "minimax-h3-text-encoder-fixture",
            TEXT_FIXTURE,
            text_nested,
            TEXT_ENCODER_NON_INFERENCE_KEYS,
            parse_text,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "minimax-h3-text-encoder-fixture",
            TEXT_FIXTURE,
            Some("text_config"),
            text_nested,
            TEXT_ENCODER_NON_INFERENCE_KEYS,
            parse_text,
        );

        let parse_vae = |raw: &str| {
            crate::vae::VideoVaeConfig::parse_json(raw).map_err(|e| e.to_string())?;
            crate::encoder::EncoderConfig::parse_json(raw)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        const VAE_FIXTURE: &str = r#"{
            "_class_name": "AutoencoderKLMiniMaxH3",
            "_diffusers_version": "0.36.0.dev0",
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 2,
            "block_out_channels": [128, 256],
            "layers_per_block": 2,
            "spatial_downsample_factors": [2, 2],
            "temporal_downsample_factors": [1, 2],
            "norm_num_groups": 32,
            "norm_eps": 1e-6,
            "spatial_padding_mode": "reflect",
            "decoder_num_layers": 2,
            "decoder_num_attention_heads": 4,
            "decoder_attention_head_dim": 64,
            "decoder_num_register_tokens": 4,
            "decoder_ffn_mult": 4,
            "decoder_rope_theta": 100.0,
            "decoder_rope_dim_ratio": 0.75,
            "decoder_norm_eps": 1e-5,
            "clip_length": 17,
            "token_drop": 3,
            "latents_mean": [0.0, 0.0],
            "latents_std": [1.0, 1.0]
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "minimax-h3-vae-fixture",
            VAE_FIXTURE,
            &[],
            DIFFUSERS_META_KEYS,
            parse_vae,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "minimax-h3-vae-fixture",
            VAE_FIXTURE,
            None,
            &[],
            DIFFUSERS_META_KEYS,
            parse_vae,
        );

        let parse_audio = |raw: &str| {
            let cfg: crate::audio::AudioVaeConfig =
                serde_json::from_str(raw).map_err(|e| e.to_string())?;
            cfg.validate_media_contract().map_err(|e| e.to_string())
        };
        const AUDIO_FIXTURE: &str = r#"{
            "_class_name": "AutoencoderKLMiniMaxH3Audio",
            "_diffusers_version": "0.36.0.dev0",
            "encoder_dim": 64,
            "encoder_rates": [2, 4],
            "latent_dim": 128,
            "latent_channels": 2,
            "decoder_dim": 256,
            "decoder_rates": [5, 5],
            "decoder_kernel_sizes": [9, 9],
            "num_attention_heads": 4,
            "resblock_kernel_sizes": [3, 7],
            "resblock_dilation_sizes": [[1, 3], [1, 3]],
            "sample_rate": 32000,
            "output_channel": 2,
            "latents_mean": [0.0, 0.0],
            "latents_std": [1.0, 1.0]
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "minimax-h3-audio-vae-fixture",
            AUDIO_FIXTURE,
            &[],
            DIFFUSERS_META_KEYS,
            parse_audio,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "minimax-h3-audio-vae-fixture",
            AUDIO_FIXTURE,
            None,
            &[],
            DIFFUSERS_META_KEYS,
            parse_audio,
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            layers::audit_local_models!(
                pipeline: &[crate::ARCHITECTURE],
                "transformer/config.json",
                |v| layers::config_audit::has_class_name(v, &["MiniMaxH3Transformer3DModel"]),
                &[],
                DIFFUSERS_META_KEYS,
                parse_transformer,
            );
            layers::audit_local_models!(
                pipeline: &[crate::ARCHITECTURE],
                "scheduler/scheduler_config.json",
                |v| layers::config_audit::has_class_name(v, &["MiniMaxH3Scheduler"]),
                &[],
                DIFFUSERS_META_KEYS,
                parse_scheduler,
            );
            layers::audit_local_models!(
                pipeline: &[crate::ARCHITECTURE],
                "text_encoder/config.json",
                |v| {
                    layers::config_audit::has_architecture(v, &["Qwen3VLForConditionalGeneration"])
                },
                text_nested,
                TEXT_ENCODER_NON_INFERENCE_KEYS,
                parse_text,
            );
            layers::audit_local_models!(
                pipeline: &[crate::ARCHITECTURE],
                "vae/config.json",
                |v| layers::config_audit::has_class_name(v, &["AutoencoderKLMiniMaxH3"]),
                &[],
                DIFFUSERS_META_KEYS,
                parse_vae,
            );
            layers::audit_local_models!(
                pipeline: &[crate::ARCHITECTURE],
                "audio_vae/config.json",
                |v| layers::config_audit::has_class_name(v, &["AutoencoderKLMiniMaxH3Audio"]),
                &[],
                DIFFUSERS_META_KEYS,
                parse_audio,
            );
        }
    }
}
