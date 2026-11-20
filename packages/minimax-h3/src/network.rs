//! The diffusion transformer: the packed rows in, each modality's velocity rows out.
//!
//! ```text
//! video rows  = patchify(latent) · proj_in        FP32, narrowed once into the stack's type
//! audio rows  = latent rows · audio_proj_in       FP32, narrowed once
//! hidden      = block_49(… block_0(hidden))       each modulated by the step's levels
//! h           = norm_out(hidden), widened to FP32
//! velocity    = h · proj_out,  h · audio_proj_out FP32
//! ```
//!
//! A block is an adaptive-layer-norm block around its attention: dense over the packed rows for
//! the released network, video sparse attention for a FastH3 student. The prompt's features are
//! refined into the stack's width once per request ([`Refiner`]), and every level the schedule
//! reaches is embedded and projected into each block's modulation once per model
//! ([`Modulation`]).
//!
//! ## Ulysses sequence parallelism
//!
//! On a sequence split of `n` ranks each rank holds a contiguous `1/n` of the packed rows and
//! every weight but its share of the heads' input projections (`to_q`, `to_k`, `to_v` and a
//! sparse student's `to_gate_compress`, their rows of this rank's `heads / n` heads). Around
//! each attention a rank gathers every rank's normalized rows in rank order (one all-gather),
//! projects its own heads of the whole sequence and attends them over the whole sequence's
//! tables; one all-to-all then returns each rank its rows of every rank's heads, set side by
//! side in head order before the output projection, which every rank holds whole. Everything
//! between the attentions is a function of each row alone, so each rank computes it on its own
//! rows. This is the gather projection of Ulysses (DeepSpeed-Ulysses, arXiv:2309.14509): it
//! computes the values one rank computes, each head's attention reading the same rows.

use uniserve::nn::{
    AdaLnBlock, AdaLnOut, DenseAttention, FeedForward, Linear, RmsNorm, Rotary, Tiles,
    VsaAttention, silu,
};
use uniserve::ops::{
    DenseAttentionVarlen, DenseAttentionVarlenArgs, QkNormRope, QkNormRopeArgs, Sinusoidal,
    SinusoidalArgs,
};
use uniserve::prelude::*;

use crate::config::{DenoiserConfig, ScheduleConfig, TransformerConfig};

/// The modality tags a block's modulation row is stored for: video, text and audio, each six
/// vectors of the hidden width.
const TAGS: usize = 3;

/// The time a visual condition is anchored at, and an audio condition's.
pub(crate) const VISUAL_CONDITION_TIME: f32 = 0.999;
const AUDIO_CONDITION_TIME: f32 = 1.0;

/// A tensor the operator `launch` binds.
fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

/// The attention of a block: dense over the layout's rows, or video sparse.
enum Mixer {
    Dense {
        query_gain: Tensor,
        key_gain: Tensor,
    },
    Sparse {
        vsa: VsaAttention,
        gate: Linear,
    },
}

/// One block's attention: the projections of this rank's heads, the queries' and keys'
/// normalization and rotation, the attention and the output projection.
struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    mixer: Mixer,
    /// The heads this rank attends, of `head_dim` channels each.
    heads: usize,
    head_dim: usize,
    /// The sequence split: the ranks whose rows a forward gathers and returns.
    sequence: Split,
    eps: f32,
    scale: f32,
}

impl Attention {
    /// The attention at `weights` (`attn`) as rank `sequence.index` of a sequence split holds
    /// it: its share of the heads' input projections, the output projection whole.
    fn new(config: &DenoiserConfig, weights: Weights<'_>, sequence: Split) -> Result<Self> {
        let transformer = &config.transformer;
        let (all_heads, head_dim) = (
            transformer.num_attention_heads as usize,
            transformer.head_dim as usize,
        );
        let parts = sequence.parts as usize;
        if !all_heads.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "{all_heads} heads do not divide among a sequence split of {parts}"
            )));
        }
        let heads = all_heads / parts;

        // An input projection's rows of this rank's heads, `[heads · head_dim, hidden]`.
        let own = |name: &str| -> Result<Linear> {
            let weights = weights.at(name);
            if parts == 1 {
                return Linear::new(weights, Parallel::None);
            }
            let first = sequence.index as usize * heads * head_dim;
            let rows = first..first + heads * head_dim;
            let weight = weights
                .at("weight")
                .select(&[(0, std::slice::from_ref(&rows))])?;
            Ok(Linear::from_weight(weight, Parallel::None))
        };

        let query = own("to_q")?;
        let mixer = match config.vsa {
            None => Mixer::Dense {
                query_gain: weights.at("norm_q").at("weight").tensor(Parallel::None)?,
                key_gain: weights.at("norm_k").at("weight").tensor(Parallel::None)?,
            },
            Some(vsa) => Mixer::Sparse {
                gate: own("to_gate_compress")?,
                vsa: VsaAttention::new(
                    &weights,
                    Tiles {
                        rows: vsa.tile_rows as usize,
                        heads,
                        head_dim,
                        rotated: transformer.rotated() as usize,
                    },
                    transformer.qk_norm_eps,
                    query.dtype(),
                )?,
            },
        };

        Ok(Self {
            query,
            key: own("to_k")?,
            value: own("to_v")?,
            output: Linear::new(weights.at("to_out.0"), Parallel::None)?,
            mixer,
            heads,
            head_dim,
            sequence,
            eps: transformer.qk_norm_eps,
            scale: 1.0 / (transformer.head_dim as f32).sqrt(),
        })
    }

    /// `[rows, heads · head_dim]` as `[rows, heads, head_dim]`.
    fn headed(&self, rows: Tensor) -> Result<Tensor> {
        rows.reshape(&[rows.len(), self.heads, self.head_dim])
    }

    /// Attends `normalized`, this rank's `[rows, hidden]`, and returns its `[rows, hidden]`
    /// update.
    ///
    /// `cos` and `sin` are the whole sequence's rotary factors and `tables` its attention tables
    /// on the device: the query and key offsets of the one sequence for a dense attention, each
    /// tile's valid rows, its segment and each segment's kept tiles for a sparse one. `max_rows`
    /// is the deployment's bound on a layout's rows.
    fn forward(
        &self,
        normalized: &Tensor,
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
    ) -> Result<Tensor> {
        if self.sequence.parts == 1 {
            let attended = self.attend(normalized, factors, tables)?;
            return self.output.forward(&attended);
        }

        // Every rank's rows of this rank's heads, then this rank's rows of every head.
        let sequence = gathered(normalized, self.sequence)?;
        let attended = self.attend(&sequence, factors, tables)?;
        drop(sequence);
        let returned = returned(&attended, self.sequence)?;
        drop(attended);
        self.output.forward(&returned)
    }

    /// The attention of this rank's heads over the whole sequence `normalized`, `[rows,
    /// hidden]`: `[rows, heads · head_dim]` before the output projection.
    fn attend(
        &self,
        normalized: &Tensor,
        (cos, sin): (&Tensor, &Tensor),
        (tables, max_rows): (&[Tensor], usize),
    ) -> Result<Tensor> {
        match &self.mixer {
            Mixer::Dense {
                query_gain,
                key_gain,
            } => {
                let [queries, keys] = tables else {
                    return Err(Error::new(
                        "a dense attention reads the query and the key offsets",
                    ));
                };
                let mut query = self.headed(self.query.forward(normalized)?)?;
                let mut key = self.headed(self.key.forward(normalized)?)?;
                let value = self.headed(self.value.forward(normalized)?)?;

                call::<QkNormRope>(QkNormRopeArgs {
                    query: &mut query,
                    key: &mut key,
                    query_weight: query_gain,
                    key_weight: key_gain,
                    cos,
                    sin,
                    eps: self.eps,
                    centred: false,
                })?;
                let attended = made(|out| {
                    call::<DenseAttentionVarlen>(DenseAttentionVarlenArgs {
                        query: &query,
                        key: &key,
                        value: &value,
                        query_offsets: queries,
                        key_offsets: keys,
                        max_kv_len: max_rows,
                        max_seqlen_q: 0,
                        scale: self.scale,
                        causal: 0,
                        out,
                    })
                })?;
                drop((query, key, value));

                attended.flatten_from(1)
            }

            Mixer::Sparse { vsa, gate } => {
                let [sizes, segments, keep] = tables else {
                    return Err(Error::new(
                        "a sparse attention reads the tiles' sizes, their segments and the kept \
                         tiles",
                    ));
                };
                let query = self.query.forward(normalized)?;
                let key = self.key.forward(normalized)?;
                let value = self.value.forward(normalized)?;
                let gate = gate.forward(normalized)?;

                let (fine, compressed) = vsa.attend(
                    (query, key, value),
                    (cos, sin),
                    (sizes, segments, keep),
                    max_rows,
                )?;
                vsa.add_gated(fine, &compressed, &gate)
            }
        }
    }
}

/// Every rank's `rows`, `[rows, width]` on each, in rank order: `[ranks · rows, width]`.
pub(crate) fn gathered(rows: &Tensor, sequence: Split) -> Result<Tensor> {
    let shape = rows.shape();
    let mut whole = shape.clone();
    whole[0] *= sequence.parts as usize;

    let mut gathered = Tensor::temporary(&whole, rows.dtype());
    collective::all_gather(Axis::Sequence, rows, &mut gathered)?;
    Ok(gathered)
}

/// This rank's rows of every rank's heads from `attended`, `[ranks · rows, heads · head_dim]`
/// of this rank's heads over the whole sequence: block `j` of its rows goes to rank `j` and rank
/// `j`'s block of this rank's rows comes back, the blocks set side by side in rank order, which
/// is head order: `[rows, ranks · heads · head_dim]`.
fn returned(attended: &Tensor, sequence: Split) -> Result<Tensor> {
    let parts = sequence.parts as usize;
    let &[total, width] = attended.shape().as_slice() else {
        return Err(Error::new("attended rows are [rows, heads · head_dim]"));
    };
    let rows = total / parts;

    let mut received = Tensor::temporary(&[parts, rows, width], attended.dtype());
    collective::all_to_all(
        Axis::Sequence,
        &attended.reshape(&[parts, rows, width])?,
        &mut received,
    )?;
    received
        .permute(&[1, 0, 2])?
        .reshape(&[rows, parts * width])
}

/// One block of the stack.
struct Block {
    adaln: AdaLnBlock,
    attention: Attention,
}

/// The network's stack with its input and output projections.
pub(crate) struct Transformer {
    proj_in: Linear,
    audio_proj_in: Linear,
    rotary: Rotary,
    blocks: Vec<Block>,
    norm_out: AdaLnOut,
    proj_out: Linear,
    audio_proj_out: Linear,
    hidden: usize,
}

impl Transformer {
    /// The network at `weights` (the network's directory), as rank `sequence.index` of a
    /// sequence split holds it.
    pub(crate) fn new(
        config: &DenoiserConfig,
        weights: Weights<'_>,
        sequence: Split,
    ) -> Result<Self> {
        let transformer = &config.transformer;
        let hidden = transformer.hidden_size as usize;

        // The end projections are FP32 parameters at every precision: they touch the trajectory.
        let projection = |name: &str| -> Result<Linear> {
            Linear::biased(weights.at(name), Parallel::None)?.to_dtype(DType::F32)
        };
        let blocks = (0..transformer.num_hidden_layers)
            .map(|index| {
                let block = weights.at("transformer_blocks").at(index);
                Ok(Block {
                    adaln: AdaLnBlock::new(
                        &block,
                        hidden,
                        transformer.norm_eps,
                        FeedForward::new(block.at("ff"), true)?,
                    )?,
                    attention: Attention::new(config, block.at("attn"), sequence)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            proj_in: projection("proj_in")?,
            audio_proj_in: projection("audio_proj_in")?,
            rotary: Rotary::repeated(transformer.rope_theta, transformer.rotated() as usize, 3)?,
            blocks,
            norm_out: AdaLnOut::new(
                weights.at("norm_out").at("norm"),
                hidden,
                transformer.norm_eps,
            )?,
            proj_out: projection("proj_out")?,
            audio_proj_out: projection("audio_proj_out")?,
            hidden,
        })
    }

    /// The rotary factor tables of `positions`, `[3, rows]` coordinates.
    pub(crate) fn rotary_factors(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rotary.forward(positions)
    }

    /// A `[channels, frames, height, width]` latent as patch rows `[frames · rows · columns,
    /// channels · 4]`, each a `2 x 2` patch of every channel, channel-major.
    pub(crate) fn patchify(latent: &Tensor) -> Result<Tensor> {
        let &[channels, frames, height, width] = latent.shape().as_slice() else {
            return Err(Error::new(
                "a video latent is [channels, frames, height, width]",
            ));
        };
        let (rows, columns) = (height / 2, width / 2);

        latent
            .reshape(&[channels, frames, rows, 2, columns, 2])?
            .permute(&[1, 2, 4, 0, 3, 5])?
            .reshape(&[frames * rows * columns, channels * 4])
    }

    /// Patch rows back as the latent `[channels, frames, height, width]` of `dims`.
    pub(crate) fn unpatchify(rows: &Tensor, dims: &[usize]) -> Result<Tensor> {
        let &[channels, frames, height, width] = dims else {
            return Err(Error::new(
                "a video latent is [channels, frames, height, width]",
            ));
        };
        let (patch_rows, patch_columns) = (height / 2, width / 2);

        rows.reshape(&[frames, patch_rows, patch_columns, channels, 2, 2])?
            .permute(&[3, 0, 1, 4, 2, 5])?
            .reshape(&[channels, frames, height, width])
    }

    /// The video's patch rows projected into the hidden width, FP32.
    pub(crate) fn project_video(&self, rows: &Tensor) -> Result<Tensor> {
        self.proj_in.forward(&rows.to_dtype(DType::F32)?)
    }

    /// The audio's latent rows projected into the hidden width, FP32.
    pub(crate) fn project_audio(&self, rows: &Tensor) -> Result<Tensor> {
        self.audio_proj_in.forward(&rows.to_dtype(DType::F32)?)
    }

    /// The stack over `hidden`, this rank's rows, each block modulated by its table at the
    /// step's `entries`, each row at its modulation row `rows`; `factors` are the whole
    /// sequence's rotary factors, `tables` its attention tables and `max_rows` the deployment's
    /// bound on a layout's rows.
    pub(crate) fn forward(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        (hidden, rows): (Tensor, &Tensor),
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
    ) -> Result<Tensor> {
        let groups = entries.len();
        let mut hidden = hidden;

        for (index, block) in self.blocks.iter().enumerate() {
            let table = modulation
                .block(index)?
                .take(entries, 0)?
                .reshape(&[groups * TAGS, AdaLnBlock::VECTORS * self.hidden])?;

            let normalized = block.adaln.attention_input(&table, rows, &hidden)?;
            let update = block.attention.forward(&normalized, factors, tables)?;
            drop(normalized);
            hidden = block.adaln.feed_forward(&table, rows, &hidden, update)?;
        }
        Ok(hidden)
    }

    /// The velocity rows of both modalities, FP32: the stack's output normalized by the output
    /// modulation at each row's timestep group `groups`, and projected by each head.
    pub(crate) fn velocities(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        hidden: &Tensor,
        groups: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let table = modulation.output()?.take(entries, 0)?;
        let normalized = self
            .norm_out
            .forward(&table, groups, hidden)?
            .to_dtype(DType::F32)?;

        Ok((
            self.proj_out.forward(&normalized)?,
            self.audio_proj_out.forward(&normalized)?,
        ))
    }
}

/// The levels of every evaluation of the schedule: per step, the video's, the audio's, and for
/// a network that serves conditions a visual condition's (at least its anchor's) and an audio
/// condition's (clean), as `1 − sigma`.
pub(crate) fn levels(schedule: &ScheduleConfig, conditioned: bool) -> Vec<Vec<f32>> {
    let steps = schedule.num_steps();
    // `affine(-1, 1)`: the product, then the sum, each rounded in FP32.
    let time = |sigma: f32| -sigma + 1.0;

    (0..steps)
        .map(|step| {
            let video = time(schedule.video_sigmas[step]);
            let mut row = vec![video, time(schedule.audio_sigmas[step])];
            if conditioned {
                row.extend([video.max(VISUAL_CONDITION_TIME), AUDIO_CONDITION_TIME]);
            }
            row
        })
        .collect()
}

/// The modulation of every level the schedule reaches: each block's `[levels, 3 · 6 · hidden]`
/// and the output norm's `[levels, 2 · hidden]`, computed once from the weights.
pub(crate) struct Modulation {
    time: uniserve::nn::TimestepEmbedding,
    blocks: Vec<Linear>,
    output: Linear,
    /// Each distinct level's sinusoid, `[levels, frequency_dim]` FP32 on the device, the levels
    /// in the order the schedule first reaches them, and each `(step, group)`'s entry among
    /// them.
    sinusoid: Tensor,
    entries: Vec<Vec<u32>>,
    /// Each block's table and the output norm's, `[levels, features]`: reserved when the model
    /// opens and written in place by [`Modulation::fill`] once the weights are read.
    tables: std::cell::RefCell<(Vec<Tensor>, Tensor)>,
}

impl Modulation {
    /// The modulation of `transformer` at `weights`, for the levels `levels`.
    pub(crate) fn new(
        transformer: &TransformerConfig,
        weights: &Weights<'_>,
        levels: &[Vec<f32>],
    ) -> Result<Self> {
        let projection = |weights: Weights<'_>| Linear::biased(weights, Parallel::None);

        let mut times: Vec<f32> = Vec::new();
        let entries = levels
            .iter()
            .map(|row| {
                row.iter()
                    .map(|level| {
                        let known = times
                            .iter()
                            .position(|time| time.to_bits() == level.to_bits());
                        known.unwrap_or_else(|| {
                            times.push(*level);
                            times.len() - 1
                        }) as u32
                    })
                    .collect()
            })
            .collect();

        let blocks = (0..transformer.num_hidden_layers)
            .map(|index| {
                projection(
                    weights
                        .at("transformer_blocks")
                        .at(index)
                        .at("adaln_proj")
                        .at("linear"),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let output = projection(weights.at("norm_out").at("linear"))?;

        // One row per distinct level, in the projection's element type.
        let table = |projection: &Linear| {
            let like = projection.weight();
            like.zeros_on(&[times.len(), projection.features()], like.dtype())
        };
        let tables = (
            blocks.iter().map(table).collect::<Result<Vec<_>>>()?,
            table(&output)?,
        );

        // The levels' sinusoid is computed on the host when the model opens, a constant of the
        // model, as the reference computes it at load.
        let levels = Tensor::host(&times, &[times.len()])?;
        let sinusoid = made(|out| {
            call::<Sinusoidal>(SinusoidalArgs {
                times: &levels,
                dim: transformer.frequency_dim as usize,
                out,
            })
        })?
        .to_device(output.weight())?;

        Ok(Self {
            time: uniserve::nn::TimestepEmbedding::new(weights.at("time_embedder"), DType::F32)?,
            blocks,
            output,
            sinusoid,
            entries,
            tables: std::cell::RefCell::new(tables),
        })
    }

    /// The step's entries, `[groups]` U32 on the device `like` lies on.
    pub(crate) fn entries(&self, step: usize, like: &Tensor) -> Result<Tensor> {
        let row = self.entries.get(step).ok_or_else(|| {
            Error::new(format!(
                "step {step} of a schedule of {}",
                self.entries.len()
            ))
        })?;

        Tensor::host(row, &[row.len()])?.to_device(like)
    }

    /// Writes the tables on the device the weights lie on: each level's sinusoid embedded, and
    /// projected by every block's and the output's modulation.
    pub(crate) fn fill(&self) -> Result<()> {
        let dtype = self.output.dtype();
        let time = self.time.forward(&self.sinusoid)?;
        let activated = silu(&time)?.to_dtype(dtype)?;
        let mut tables = self.tables.borrow_mut();
        let (blocks, output) = &mut *tables;
        for (block, table) in self.blocks.iter().zip(blocks.iter_mut()) {
            table.slice_set(&block.forward(&activated)?, 0, 0)?;
        }
        output.slice_set(&self.output.forward(&activated)?, 0, 0)?;
        Ok(())
    }

    /// Block `index`'s table.
    fn block(&self, index: usize) -> Result<std::cell::Ref<'_, Tensor>> {
        std::cell::Ref::filter_map(self.tables.borrow(), |(blocks, _)| blocks.get(index))
            .map_err(|_| Error::new(format!("the modulation holds no block {index}")))
    }

    /// The output norm's table.
    fn output(&self) -> Result<std::cell::Ref<'_, Tensor>> {
        Ok(std::cell::Ref::map(self.tables.borrow(), |(_, output)| {
            output
        }))
    }
}

/// The token refiner: the prompt's features projected into the stack's width and refined by
/// blocks of bidirectional attention over the prompt's rows.
pub(crate) struct Refiner {
    input: Linear,
    blocks: Vec<(RmsNorm, DenseAttention, RmsNorm, FeedForward)>,
    norm: RmsNorm,
}

impl Refiner {
    /// The refiner at `weights` (the network's directory).
    pub(crate) fn new(transformer: &TransformerConfig, weights: &Weights<'_>) -> Result<Self> {
        let refiner = weights.at("token_refiner");
        let eps = transformer.norm_eps;
        let heads = (
            transformer.num_attention_heads as usize,
            transformer.head_dim as usize,
        );

        let blocks = (0..transformer.num_refiner_layers)
            .map(|index| {
                let block = refiner.at("refiner_blocks").at(index);
                Ok((
                    RmsNorm::new(block.at("norm1"), eps)?,
                    DenseAttention::new(block.at("attn"), heads, transformer.qk_norm_eps)?,
                    RmsNorm::new(block.at("norm2"), eps)?,
                    FeedForward::new(block.at("ff"), true)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            input: Linear::biased(weights.at("context_embedder"), Parallel::None)?,
            blocks,
            norm: RmsNorm::new(refiner.at("final_norm"), eps)?,
        })
    }

    /// The refiner's element type.
    pub(crate) fn dtype(&self) -> DType {
        self.input.dtype()
    }

    /// The refined rows of `features`, `[rows, text_dim]` of which the first `prompt` are the
    /// prompt's: every row a query, the prompt's rows the keys.
    pub(crate) fn forward(&self, features: &Tensor, prompt: u32) -> Result<Tensor> {
        let rows = features.len() as u32;
        let offsets =
            |end: u32| -> Result<Tensor> { Tensor::host(&[0, end], &[2])?.to_device(features) };
        let (queries, keys) = (offsets(rows)?, offsets(prompt)?);

        let mut x = self.input.forward(features)?;
        for (norm1, attention, norm2, ff) in &self.blocks {
            let attended = attention.forward(&norm1.forward(&x)?, &queries, &keys)?;
            x = x.broadcast_add(&attended)?;
            drop(attended);
            let projected = ff.forward(&norm2.forward(&x)?)?;
            x = x.broadcast_add(&projected)?;
        }
        self.norm.forward(&x)
    }
}
