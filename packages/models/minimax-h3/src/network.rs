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
//! ## Parallelism
//!
//! A rank holds its place in the deployment's partition of the network ([`DeviceMesh`]):
//!
//! - **Sequence.** A rank holds a contiguous interval of the packed rows ([`DeviceMesh::rows`]).
//!   The gather axis cuts the sequence into one interval per group of the sequence axis: a
//!   group's queries attend the whole sequence's keys and values, which the groups gather
//!   around each attention. The sequence axis splits a group's interval over Ulysses members
//!   (DeepSpeed-Ulysses, arXiv:2309.14509), who trade their rows for their heads of the group's
//!   rows around each attention and back: under the gather projection a member gathers every
//!   member's normalized rows and projects its own heads of them; under the exchange projection
//!   it projects its own rows for every member's heads and one all-to-all per projection
//!   delivers each member its heads. One all-to-all returns each member its rows of every
//!   member's heads, set side by side in head order before the output projection. Everything
//!   between the attentions is a function of each row alone, so each rank computes it on its
//!   own rows.
//! - **Tensor.** Every block's heads and feed-forward width are split; the output projection and
//!   the feed-forward's down projection sum their partial products over the tensor axis.
//! - **Layers.** A stage holds consecutive blocks of the stack, the earlier stages one block more
//!   when the stages do not divide the blocks; each stage's output is broadcast from it to every
//!   stage, the next stage's input and, from the last stage, every stage's rows, from which each
//!   reads the velocities.

use layers::nn::{
    AdaLnBlock, AdaLnOut, DenseAttention, FeedForward, Linear, RmsNorm, Rotary, Tiles,
    TimestepEmbedding, VsaAttention, silu,
};
use layers::ops::{
    DenseAttentionVarlen, DenseAttentionVarlenArgs, Linear as LinearOp, LinearArgs, QkNormRope,
    QkNormRopeArgs, Sinusoidal, SinusoidalArgs,
};
use layers::prelude::*;
use layers::quantization::Quantization;
use evoserve::compute::collective::Work;
use evoserve::mesh::Projection;

use crate::config::{DenoiserConfig, ScheduleConfig, TransformerConfig};

/// The modality tags a block's modulation row is stored for: video, text and audio, each six
/// vectors of the hidden width.
const TAGS: usize = 3;

/// The time a visual condition is anchored at, and an audio condition's.
pub(crate) const VISUAL_CONDITION_TIME: f32 = 0.999;
const AUDIO_CONDITION_TIME: f32 = 1.0;

/// A tensor the operator `launch` binds.
pub(crate) fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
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
    Sparse(VsaAttention),
}

/// The input projections of a block's attention in the order it reads them: the query, the key,
/// the value and a sparse student's compression gate.
const INPUTS: [&str; 4] = ["to_q", "to_k", "to_v", "to_gate_compress"];

/// The index of the compression gate among [`INPUTS`].
const GATE: usize = 3;

/// One interval of attended rows returning across the sequence axis, owning its send buffer until
/// the in-flight all-to-all completes.
struct ReturningInterval {
    interval: std::ops::Range<usize>,
    _payload: Tensor,
    received: Tensor,
    work: Work,
}

impl ReturningInterval {
    /// Waits for this interval's exchange to complete, releases its send buffer, and returns
    /// `(interval, received)`.
    fn receive(self) -> Result<(std::ops::Range<usize>, Tensor)> {
        self.work.wait()?;
        drop(self._payload);
        Ok((self.interval, self.received))
    }
}

/// Input rows handed to [`Attention::start_exchanged`]: borrowed when pre-gathered across
/// blocks, or owned when normalized locally so the temporary can be dropped before attention.
enum InputRows<'a> {
    Gathered(&'a Tensor),
    Own(Tensor),
}

impl InputRows<'_> {
    fn as_tensor(&self) -> &Tensor {
        match self {
            Self::Gathered(tensor) => tensor,
            Self::Own(tensor) => tensor,
        }
    }
}

/// One block's attention: the projections of this rank's heads, the queries' and keys'
/// normalization and rotation, the attention and the output projection.
struct Attention {
    /// Each input projection as this rank reaches its heads: its heads' rows of the projection
    /// (one projection), or under the exchange projection one projection per member of the
    /// sequence axis, in member order, each of that member's heads' rows.
    inputs: Vec<Vec<Linear>>,
    output: Linear,
    mixer: Mixer,
    /// The heads this rank attends, of `head_dim` channels each.
    heads: usize,
    head_dim: usize,
    /// The sequence axis (the members a forward trades rows for heads with), the gather axis
    /// (the intervals whose keys and values the groups gather) and the sequence axis's
    /// projection.
    sequence: Split,
    gather: Split,
    projection: Projection,
    eps: f32,
    scale: f32,
}

impl Attention {
    /// The attention at `weights` (`attn`) as `mesh` places the rank: its share of the heads of
    /// its tensor rank, the output projection's columns of its tensor rank's heads.
    fn new(
        config: &DenoiserConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        quantization: &Quantization,
    ) -> Result<Self> {
        let transformer = &config.transformer;
        let (all_heads, head_dim) = (
            transformer.num_attention_heads as usize,
            transformer.head_dim as usize,
        );
        let (sequence, tensor) = (mesh.sequence, mesh.tensor);
        let members = sequence.parts;
        let shares = (members * tensor.parts) as usize;
        if !all_heads.is_multiple_of(shares) {
            return Err(Error::new(format!(
                "{all_heads} heads do not divide among a sequence split of {members} in a \
                 tensor split of {}",
                tensor.parts
            )));
        }
        let heads = all_heads / shares;

        let hidden = transformer.hidden_size as usize;
        let inner = all_heads * head_dim;

        // A member's heads' rows of an input projection: its share of its tensor rank's heads,
        // which lie together.
        let member = |name: &str, index: u32| -> Result<Linear> {
            let parallel = match shares {
                1 => Parallel::None,
                _ => Parallel::Column(Split {
                    parts: shares as u32,
                    index: tensor.index * members + index,
                }),
            };
            Linear::new(
                weights.at(name),
                quantization,
                hidden,
                inner,
                parallel,
            )
        };
        let reads = match config.vsa {
            Some(_) => &INPUTS[..],
            None => &INPUTS[..GATE],
        };
        let inputs = reads
            .iter()
            .map(|name| match (members, mesh.projection) {
                (1, _) => Ok(vec![member(name, 0)?]),
                (_, Projection::Gather) => Ok(vec![member(name, sequence.index)?]),
                (_, Projection::Exchange) => (0..members)
                    .map(|index| member(name, index))
                    .collect::<Result<Vec<_>>>(),
            })
            .collect::<Result<Vec<_>>>()?;
        // The element type the network's weights are read in.
        let dtype = weights.dtype();

        let mixer = match config.vsa {
            None => Mixer::Dense {
                query_gain: weights
                    .at("norm_q")
                    .at("weight")
                    .tensor(&[head_dim], Parallel::None)?,
                key_gain: weights
                    .at("norm_k")
                    .at("weight")
                    .tensor(&[head_dim], Parallel::None)?,
            },
            Some(vsa) => Mixer::Sparse(VsaAttention::new(
                &weights,
                Tiles {
                    rows: vsa.tile_rows as usize,
                    heads,
                    head_dim,
                    rotated: transformer.rotated() as usize,
                },
                transformer.qk_norm_eps,
                dtype,
            )?),
        };
        let output = match tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Row(tensor),
        };

        Ok(Self {
            inputs,
            output: Linear::new(
                weights.at("to_out.0"),
                quantization,
                inner,
                hidden,
                output,
            )?,
            mixer,
            heads,
            head_dim,
            sequence,
            gather: mesh.gather,
            projection: mesh.projection,
            eps: transformer.qk_norm_eps,
            scale: 1.0 / (transformer.head_dim as f32).sqrt(),
        })
    }

    /// `[rows, heads · head_dim]` as `[rows, heads, head_dim]`.
    fn headed(&self, rows: Tensor) -> Result<Tensor> {
        rows.reshape(&[rows.len(), self.heads, self.head_dim])
    }

    /// The members of the sequence axis.
    fn members(&self) -> usize {
        self.sequence.parts as usize
    }

    /// Under the gather projection, every member's `normalized` rows gathered in member order,
    /// which the projections read; `None` when they read this rank's own rows.
    fn gathered_rows(&self, normalized: &Tensor) -> Result<Option<Tensor>> {
        match (self.members(), self.projection) {
            (2.., Projection::Gather) => {
                Ok(Some(gathered(normalized, Axis::Sequence, self.members())?))
            }
            _ => Ok(None),
        }
    }

    /// Input projection `index` of `rows` for every member's heads under the exchange
    /// projection: one member's `[rows, heads · head_dim]` block after another, the send
    /// buffer of the projection's exchange.
    fn member_blocks(&self, index: usize, rows: &Tensor) -> Result<Tensor> {
        let blocks = self.inputs[index]
            .iter()
            .map(|projection| projection.forward(rows))
            .collect::<Result<Vec<_>>>()?;
        concat(&blocks.iter().collect::<Vec<_>>(), 0)
    }

    /// Input projection `index` of `rows` ([`Self::gathered_rows`]) as this rank's heads of its group's
    /// rows, `[group rows, heads · head_dim]`: under the exchange projection each member's
    /// block of this rank's own rows, exchanged.
    fn project(&self, index: usize, rows: &Tensor) -> Result<Tensor> {
        match self.inputs[index].as_slice() {
            [only] => only.forward(rows),
            _ => exchanged(&self.member_blocks(index, rows)?, self.members()),
        }
    }

    /// `attended`, this rank's heads of its group's rows, returned to each member's rows and
    /// projected: this rank's `[rows, hidden]` update.
    fn return_rows(&self, attended: &Tensor) -> Result<Tensor> {
        let members = self.members();
        if members == 1 {
            return self.output.forward(attended);
        }

        // Block `j` of the attended rows goes to member `j`, and member `j`'s block of this
        // member's rows comes back: the blocks side by side in member order are head order.
        let &[total, width] = attended.shape().as_slice() else {
            return Err(Error::new("attended rows are [rows, heads · head_dim]"));
        };
        let received = exchanged(attended, members)?;
        let merged = self.merged(&received, total / members, width)?;
        drop(received);
        self.output.forward(&merged)
    }

    /// The members' blocks of `received`, each `[rows, width]` of one member's heads, set side by
    /// side in member order, which is head order: `[rows, members · width]`.
    fn merged(&self, received: &Tensor, rows: usize, width: usize) -> Result<Tensor> {
        let members = self.members();

        received
            .reshape(&[members, rows, width])?
            .permute(&[1, 0, 2])?
            .reshape(&[rows, members * width])
    }

    /// The interval of a sequence of `rows` rows the rank's group holds, `(first, rows)`: the
    /// whole sequence without a gather split.
    fn interval(&self, rows: usize) -> (usize, usize) {
        let own = rows / self.gather.parts as usize;
        (self.gather.index as usize * own, own)
    }

    /// Attends `normalized`, this rank's `[rows, hidden]`, and returns its `[rows, hidden]`
    /// update.
    ///
    /// `factors` are the whole sequence's rotary factors and `tables` its attention tables on
    /// the device: the query and key offsets of the one sequence for a dense attention, each
    /// tile's valid rows, its segment and each segment's kept tiles for a sparse one.
    /// `max_rows` is the deployment's bound on a layout's rows. Under a gather split the
    /// projections hold the group's interval of the sequence: its queries attend the whole
    /// sequence's keys and values, gathered along the gather axis.
    fn forward(
        &self,
        normalized: &Tensor,
        factors: (&Tensor, &Tensor),
        (tables, max_rows): (&[Tensor], usize),
    ) -> Result<Tensor> {
        let gathered_rows = self.gathered_rows(normalized)?;
        let rows = gathered_rows.as_ref().unwrap_or(normalized);
        let gathers = self.gather.parts > 1;
        let interval = self.interval(factors.0.len());

        // The group's own rows of the rotary factors.
        let narrowed = match gathers {
            true => Some((
                factors.0.narrow(0, interval.0, interval.1)?.contiguous()?,
                factors.1.narrow(0, interval.0, interval.1)?.contiguous()?,
            )),
            false => None,
        };
        let (cos, sin) = narrowed.as_ref().map_or(factors, |(cos, sin)| (cos, sin));

        let attended = match &self.mixer {
            Mixer::Dense {
                query_gain,
                key_gain,
            } => {
                let [queries, keys] = tables else {
                    return Err(Error::new(
                        "a dense attention reads the query and the key offsets",
                    ));
                };
                let mut query = self.headed(self.project(0, rows)?)?;
                let mut key = self.headed(self.project(1, rows)?)?;
                let value = self.headed(self.project(2, rows)?)?;
                drop(gathered_rows);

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

                // Every interval's keys and values in sequence order, and the interval's own
                // rows as the one sequence of queries.
                let groups = self.gather.parts as usize;
                let (key, value, own_queries) = match gathers {
                    true => (
                        gathered(&key, Axis::Gather, groups)?,
                        gathered(&value, Axis::Gather, groups)?,
                        Some(Tensor::host(&[0, interval.1 as u32], &[2])?.to_device(&query)?),
                    ),
                    false => (key, value, None),
                };
                let queries = own_queries.as_ref().unwrap_or(queries);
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

                attended.flatten_from(1)?
            }

            Mixer::Sparse(vsa) => {
                let [sizes, segments, keep] = tables else {
                    return Err(Error::new(
                        "a sparse attention reads the tiles' sizes, their segments and the kept \
                         tiles",
                    ));
                };
                let query = self.project(0, rows)?;
                let key = self.project(1, rows)?;
                let value = self.project(2, rows)?;
                let gate = self.project(GATE, rows)?;
                drop(gathered_rows);

                let (fine, compressed) = match gathers {
                    false => vsa.attend(
                        (query, key, value),
                        (cos, sin),
                        (sizes, segments, keep),
                        max_rows,
                    )?,
                    true => vsa.attend_gathered(
                        (query, key, value),
                        (cos, sin),
                        (sizes, segments, keep),
                        (interval.0 / vsa.tile_rows(), self.gather.parts as usize),
                        max_rows,
                    )?,
                };
                vsa.add_gated(fine, &compressed, &gate)?
            }
        };

        self.return_rows(&attended)
    }

    /// Starts sparse attention across a sequence split and returns the in-flight interval
    /// exchanges whose received payloads are projected by [`Self::finish_exchanged`].
    ///
    /// Releases an owned local input tensor immediately after projecting Q/K/V/gate so its device
    /// memory is freed before attention allocates temporaries.
    fn start_exchanged(
        &self,
        input: InputRows<'_>,
        own: usize,
        factors: (&Tensor, &Tensor),
        (tables, max_rows): (&[Tensor], usize),
    ) -> Result<Vec<ReturningInterval>> {
        let Mixer::Sparse(vsa) = &self.mixer else {
            return Err(Error::new("a dense block returns its rows in one exchange"));
        };
        let [sizes, segments, keep] = tables else {
            return Err(Error::new(
                "a sparse attention reads the tiles' sizes, their segments and the kept tiles",
            ));
        };
        let members = self.members();

        // Under the exchange projection a projection's send buffer belongs to its exchange
        // until it is waited for, so each is kept until then; the gate is projected last and
        // travels beside the attention.
        let mut sent = Vec::new();
        let mut travelling: Option<Work> = None;
        let mut projections = Vec::with_capacity(INPUTS.len());
        let input_ref = input.as_tensor();
        for index in 0..INPUTS.len() {
            if self.projection == Projection::Gather {
                projections.push(self.project(index, input_ref)?);
                continue;
            }

            let send = self.member_blocks(index, input_ref)?;
            let (received, work) = start_exchange(&send)?;
            if let Some(previous) = travelling.replace(work) {
                previous.wait()?;
            }
            sent.push(send);
            projections.push(received);
        }
        drop(input);
        let [query, key, value, gate]: [Tensor; 4] = projections
            .try_into()
            .map_err(|_| Error::new("a sparse block projects four inputs"))?;

        let (fine, compressed) = vsa.attend(
            (query, key, value),
            factors,
            (sizes, segments, keep),
            max_rows,
        )?;
        if let Some(work) = travelling {
            work.wait()?;
        }
        drop(sent);

        // Every member's rows of this rank's heads leave in intervals of each owner's rows, one
        // exchange after another. The composition folds one tile's compression into each kernel
        // block of an owner's rows, so the intervals are whole blocks of rows the layout made
        // whole blocks on every rank.
        let intervals = return_intervals(own);
        let mut returning = Vec::with_capacity(intervals.len());
        for interval in intervals {
            let payload = vsa.compose(&fine, &compressed, &gate, interval.clone(), members)?;
            let (received, work) = start_exchange(&payload)?;
            returning.push(ReturningInterval {
                interval,
                _payload: payload,
                received,
                work,
            });
        }
        Ok(returning)
    }

    /// Merges one received return interval of `count` rows across sequence members and projects
    /// it through the attention output projection.
    fn finish_exchanged(&self, received: &Tensor, count: usize) -> Result<Tensor> {
        let width = self.heads * self.head_dim;
        self.output.forward(&self.merged(received, count, width)?)
    }
}

/// Every rank's `rows` along `axis` of `ranks` ranks, `[rows, ...]` on each, in rank order:
/// `[ranks · rows, ...]`.
pub(crate) fn gathered(rows: &Tensor, axis: Axis, ranks: usize) -> Result<Tensor> {
    let mut whole = rows.shape();
    whole[0] *= ranks;

    let mut gathered = Tensor::temporary(&whole, rows.dtype());
    collective::all_gather(axis, rows, &mut gathered)?;
    Ok(gathered)
}

/// The equal blocks of `send` exchanged with the `members` ranks of the sequence axis: block `j`
/// goes to member `j`, and block `j` of the result is what member `j` sent here.
fn exchanged(send: &Tensor, members: usize) -> Result<Tensor> {
    let shape = send.shape();
    let mut blocks = vec![members, shape[0] / members];
    blocks.extend_from_slice(&shape[1..]);

    let mut received = Tensor::temporary(&blocks, send.dtype());
    collective::all_to_all(Axis::Sequence, &send.reshape(&blocks)?, &mut received)?;
    received.reshape(&shape)
}

/// The equal blocks of `send` started on their exchange with the ranks of the
/// sequence axis, beside the forward: the tensor that receives them and the work in flight,
/// which owns `send` and the received tensor until it is waited for.
fn start_exchange(send: &Tensor) -> Result<(Tensor, Work)> {
    let mut received = send.like();
    let work = collective::start_all_to_all(Axis::Sequence, send, &mut received)?;
    Ok((received, work))
}

/// The rows a sparse block's attended rows return to their owners in, as shares of a rank's
/// rows: the first interval's transfer is the part of the return nothing hides, and the last
/// interval's the part of the next block's input nothing hides, so the two ends are the small
/// ones.
const RETURN_SHARES: [usize; 4] = [1, 2, 2, 1];

/// The rows of a kernel block of the composition that returns a sparse block's rows: an
/// interval of the return ends on a multiple of them.
const BLOCK_ROWS: usize = 16;

/// The intervals `own` rows return in: [`RETURN_SHARES`] of them, each ending on a multiple of
/// [`BLOCK_ROWS`] (or at the end), empty intervals dropped.
fn return_intervals(own: usize) -> Vec<std::ops::Range<usize>> {
    let total: usize = RETURN_SHARES.iter().sum();
    let mut intervals = Vec::new();
    let (mut first, mut reached) = (0, 0);
    for share in RETURN_SHARES {
        reached += share;
        let end = (own * reached / total)
            .next_multiple_of(BLOCK_ROWS)
            .min(own);
        if end == first {
            continue;
        }
        intervals.push(first..end);
        first = end;
    }
    intervals
}

/// One block of the stack.
struct Block {
    adaln: AdaLnBlock,
    attention: Attention,
}

/// The whole sequence's normalized rows of the next block, which a sparse stack across a
/// sequence split alone gathers while the block before computes: the sequence `[members ·
/// own, hidden]`, and the gathers of its rows still travelling.
struct Ahead {
    sequence: Tensor,
    arriving: Vec<Work>,
}

impl Block {
    /// A sparse block across a sequence split alone: the attended rows return to their owners
    /// interval by interval, and everything after the attention reads a row alone, so an
    /// interval's output projection and feed-forward run while the later intervals travel.
    ///
    /// `table` and `rows` are the block's modulation and each row's modulation row. Under the
    /// gather projection `ahead` holds the whole sequence's normalized rows of this block (this
    /// rank's own block written, every gather of them started), and `next` the next block with
    /// its modulation table: as each interval of this block's output is complete, the next
    /// block's normalized rows of it are set into this rank's block of the sequence and start
    /// travelling beside the rest of this block. Under the exchange projection each input
    /// projection's blocks travel while the next one multiplies.
    fn forward_exchanged(
        &self,
        (table, rows): (&Tensor, &Tensor),
        hidden: &Tensor,
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
        (mut ahead, next): (Option<&mut Ahead>, Option<(&Block, &Tensor)>),
    ) -> Result<Tensor> {
        let own = hidden.len();
        let rank = self.attention.sequence.index as usize;

        // The rows the projections read: the whole sequence's, once every gather of them has
        // arrived, or this rank's own under the exchange projection.
        let returning = {
            let input = match &mut ahead {
                Some(ahead) => {
                    for work in ahead.arriving.drain(..) {
                        work.wait()?;
                    }
                    InputRows::Gathered(&ahead.sequence)
                }
                None => InputRows::Own(self.adaln.attention_input(table, rows, hidden)?),
            };
            self.attention
                .start_exchanged(input, own, factors, tables)?
        };

        let mut outputs = Vec::with_capacity(returning.len());
        for returning in returning {
            let (interval, received) = returning.receive()?;
            let (first, count) = (interval.start, interval.len());
            let update = self.attention.finish_exchanged(&received, count)?;
            drop(received);

            let interval_rows = rows.narrow(0, first, count)?;
            let output = self.adaln.feed_forward(
                table,
                &interval_rows,
                &hidden.narrow(0, first, count)?,
                update,
            )?;

            // These rows are the next block's input, and its attention reads the whole
            // sequence, so they leave now.
            if let (Some(ahead), Some((next, next_table))) = (&mut ahead, next) {
                let normalized = next
                    .adaln
                    .attention_input(next_table, &interval_rows, &output)?;
                ahead
                    .sequence
                    .slice_set(&normalized, 0, own * rank + first)?;
                let work = collective::start_gather_rows(
                    Axis::Sequence,
                    &mut ahead.sequence,
                    own,
                    interval,
                )?;
                ahead.arriving.push(work);
            }
            outputs.push(output);
        }

        concat(&outputs.iter().collect::<Vec<_>>(), 0)
    }
}

/// One modality's output head: the FP32 projection of the final norm's rows into its velocity
/// rows.
///
/// A parallel-decoding student stacks one head per fine interval of its grid and predicts a
/// block's velocity with the block's weighted sum of its heads, weights and sum in FP32
/// (`vllm-omni:models/minimax_h3/pdd.py:41-70`). The sums are tables of the schedule, reserved
/// when the model opens and written once the weights are read ([`OutputHead::fill`]); a forward
/// gathers its step's row of them.
enum OutputHead {
    /// One head, `[out, hidden]` with its bias.
    Single(Linear),
    /// A student's stacked heads, fused per block.
    Fused {
        /// `[heads · out, hidden]` and `[heads · out]`, FP32.
        stacked: (Tensor, Tensor),
        /// `[blocks, heads]` FP32: each block's normalized integration weights.
        weights: Tensor,
        /// Each block's fused head, `[blocks, out · hidden]` and `[blocks, out]` FP32, written
        /// in place by [`OutputHead::fill`].
        fused: std::cell::RefCell<(Tensor, Tensor)>,
        out: usize,
        hidden: usize,
    },
}

impl OutputHead {
    /// The head at `weights` (`proj_out`, `audio_proj_out`), `out` wide over `hidden` features,
    /// with a student's fusion weights `fusion` (`[blocks, heads]` row-major) over its stacked
    /// heads, `None` for one head.
    fn new(
        weights: Weights<'_>,
        (out, hidden): (usize, usize),
        output_heads: usize,
        fusion: Option<Vec<f32>>,
    ) -> Result<Self> {
        let Some(fusion) = fusion else {
            return Ok(Self::Single(Linear::biased(
                weights.with_dtype(DType::F32),
                &Quantization::DENSE,
                hidden,
                out,
                Parallel::None,
            )?));
        };

        let weight = weights
            .at("weight")
            .tensor(&[output_heads * out, hidden], Parallel::None)?
            .to_dtype(DType::F32)?;
        let bias = weights
            .at("bias")
            .tensor(&[output_heads * out], Parallel::None)?
            .to_dtype(DType::F32)?;
        let heads = weight.len() / out;
        if heads == 0 || fusion.is_empty() || !fusion.len().is_multiple_of(heads) {
            return Err(Error::new(format!(
                "{} fusion weights for {heads} stacked heads of {out} rows",
                fusion.len()
            )));
        }
        let blocks = fusion.len() / heads;

        Ok(Self::Fused {
            weights: Tensor::host(&fusion, &[blocks, heads])?.to_device(&weight)?,
            fused: std::cell::RefCell::new((
                weight.zeros_on(&[blocks, out * hidden], DType::F32)?,
                weight.zeros_on(&[blocks, out], DType::F32)?,
            )),
            stacked: (weight, bias),
            out,
            hidden,
        })
    }

    /// Fuses a student's stacked heads into its per-block tables, `fused[b] = Σ_n weights[b,
    /// n] · head[n]` in FP32; one head has nothing to fuse.
    fn fill(&self) -> Result<()> {
        let Self::Fused {
            stacked: (weight, bias),
            weights,
            fused,
            out,
            hidden,
        } = self
        else {
            return Ok(());
        };
        let heads = weight.len() / out;
        let mut fused = fused.borrow_mut();

        let table = weights.matmul(&weight.reshape(&[heads, out * hidden])?)?;
        fused.0.slice_set(&table, 0, 0)?;
        let table = weights.matmul(&bias.reshape(&[heads, *out])?)?;
        fused.1.slice_set(&table, 0, 0)?;
        Ok(())
    }

    /// The velocity rows of `normalized`, `[rows, hidden]` FP32, at evaluation `step`:
    /// `[rows, out]` FP32.
    fn forward(&self, normalized: &Tensor, step: usize) -> Result<Tensor> {
        let (fused, out, hidden) = match self {
            Self::Single(head) => return head.forward(normalized),
            Self::Fused {
                fused, out, hidden, ..
            } => (fused.borrow(), *out, *hidden),
        };
        let (weight, bias) = &*fused;
        let blocks = weight.len();
        if step >= blocks {
            return Err(Error::new(format!(
                "evaluation {step} is past the {blocks} fused heads of the student"
            )));
        }

        // The step is a host value of the forward: its index is moved to the device and the
        // block's row gathered there.
        let index = Tensor::host(&[step as u32], &[1])?.to_device(weight)?;
        let weight = weight.take(&index, 0)?.reshape(&[out, hidden])?;
        let bias = bias.take(&index, 0)?.reshape(&[out])?;
        made(|out| {
            call::<LinearOp>(LinearArgs {
                x: normalized,
                weight: &weight,
                bias: &bias,
                out,
            })
        })
    }
}

/// The network's stack with its input and output projections.
pub(crate) struct Transformer {
    proj_in: Linear,
    audio_proj_in: Linear,
    rotary: Rotary,
    /// This stage's blocks of the stack, the first of them the stack's block `first_block`.
    blocks: Vec<Block>,
    first_block: usize,
    /// The layer split: this rank's stage among the stack's.
    layers: Split,
    /// Whether the stack runs its sparse blocks across a sequence split alone, returning a
    /// block's rows interval by interval ([`Block::forward_exchanged`]).
    overlapped: bool,
    norm_out: AdaLnOut,
    proj_out: OutputHead,
    audio_proj_out: OutputHead,
    hidden: usize,
}

/// The blocks of a stack of `blocks` that stage `layers.index` of `layers.parts` holds, the
/// earlier stages one block more when the stages do not divide the blocks.
fn stage_blocks(blocks: usize, layers: Split) -> std::ops::Range<usize> {
    let (stages, stage) = (layers.parts as usize, layers.index as usize);
    let (share, extra) = (blocks / stages, blocks % stages);
    let first = stage * share + stage.min(extra);
    let count = share + usize::from(stage < extra);

    first..first + count
}

impl Transformer {
    /// The network at `weights` (the network's directory), as `mesh` places the rank: this
    /// stage's blocks, each at its sequence and tensor place.
    pub(crate) fn new(
        config: &DenoiserConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        quantization: &Quantization,
    ) -> Result<Self> {
        let transformer = &config.transformer;
        let hidden = transformer.hidden_size as usize;
        let layers = transformer.num_hidden_layers as usize;
        if mesh.pipeline.parts as usize > layers {
            return Err(Error::new(format!(
                "a layer split of {} stages over a stack of {layers} blocks",
                mesh.pipeline.parts
            )));
        }
        let stage = stage_blocks(layers, mesh.pipeline);

        // The end projections are FP32 parameters at every precision: they touch the trajectory.
        let projection = |name: &str, input: usize| -> Result<Linear> {
            Linear::biased(
                weights.at(name).with_dtype(DType::F32),
                &Quantization::DENSE,
                input,
                hidden,
                Parallel::None,
            )
        };
        // A parallel-decoding student's heads fuse under each modality's shift.
        let head = |name: &str, out: usize, shift: f32| -> Result<OutputHead> {
            let fusion = (transformer.output_heads > 1)
                .then(|| config.schedule.head_weights(shift))
                .transpose()?;
            OutputHead::new(
                weights.at(name),
                (out, hidden),
                transformer.output_heads as usize,
                fusion,
            )
        };
        let blocks = stage
            .clone()
            .map(|index| {
                let block = weights.at("transformer_blocks").at(index);
                Ok(Block {
                    adaln: AdaLnBlock::new(
                        &block,
                        hidden,
                        transformer.norm_eps,
                        FeedForward::split(
                            block.at("ff"),
                            quantization,
                            (hidden, transformer.intermediate_size as usize),
                            true,
                            mesh.tensor,
                        )?,
                    )?,
                    attention: Attention::new(config, block.at("attn"), mesh, quantization)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            proj_in: projection("proj_in", transformer.patch_width() as usize)?,
            audio_proj_in: projection("audio_proj_in", transformer.audio_channels as usize)?,
            rotary: Rotary::repeated(transformer.rope_theta, transformer.rotated() as usize, 3)?,
            blocks,
            first_block: stage.start,
            layers: mesh.pipeline,
            overlapped: config.vsa.is_some()
                && mesh.sequence.parts > 1
                && [mesh.gather, mesh.tensor, mesh.pipeline]
                    .iter()
                    .all(|split| split.parts == 1),
            norm_out: AdaLnOut::new(
                weights.at("norm_out").at("norm"),
                hidden,
                transformer.norm_eps,
            )?,
            proj_out: head(
                "proj_out",
                transformer.patch_width() as usize,
                config.schedule.shifts.0,
            )?,
            audio_proj_out: head(
                "audio_proj_out",
                transformer.audio_channels as usize,
                config.schedule.shifts.1,
            )?,
            hidden,
        })
    }

    /// Fills the tables the network computes from its weights: a student's fused heads.
    pub(crate) fn fill(&self) -> Result<()> {
        self.proj_out.fill()?;
        self.audio_proj_out.fill()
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
    ///
    /// Under a layer split the stages pass the rows on as one broadcast per stage, in stage
    /// order: each stage's output is broadcast from it, so a stage holds its input once the
    /// stage before broadcast, and every stage the last stage's output at the end.
    pub(crate) fn forward(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        (hidden, rows): (Tensor, &Tensor),
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
    ) -> Result<Tensor> {
        if self.overlapped {
            return self.forward_exchanged(modulation, entries, (hidden, rows), factors, tables);
        }
        let (stages, stage) = (self.layers.parts, self.layers.index);
        if stages == 1 {
            return self.blocks(modulation, entries, (hidden, rows), factors, tables);
        }

        let mut held = hidden;
        for root in 0..stages {
            if root == stage {
                held = self.blocks(modulation, entries, (held, rows), factors, tables)?;
            }
            held = collective::broadcast(Axis::Pipeline, &held, root as usize)?;
        }
        Ok(held)
    }

    /// Block `index`'s modulation at the step's `entries`: `[3 · groups, 6 · hidden]`.
    fn modulation(
        &self,
        modulation: &Modulation,
        index: usize,
        entries: &Tensor,
    ) -> Result<Tensor> {
        modulation
            .block(self.first_block + index)?
            .take(entries, 0)?
            .reshape(&[entries.len() * TAGS, AdaLnBlock::VECTORS * self.hidden])
    }

    /// The stack of sparse blocks across a sequence split alone ([`Block::forward_exchanged`]).
    ///
    /// Under the gather projection the whole sequence's normalized rows live across the blocks:
    /// each block's are gathered while the block before it computes, and the first block's
    /// before the stack starts.
    fn forward_exchanged(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        (hidden, rows): (Tensor, &Tensor),
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
    ) -> Result<Tensor> {
        let Some(first) = self.blocks.first() else {
            return Ok(hidden);
        };
        let attention = &first.attention;
        let own = hidden.len();

        let mut ahead = match attention.projection {
            Projection::Gather => {
                let table = self.modulation(modulation, 0, entries)?;
                let normalized = first.adaln.attention_input(&table, rows, &hidden)?;

                let mut whole = normalized.shape();
                whole[0] *= attention.members();
                let mut sequence = Tensor::temporary(&whole, normalized.dtype());
                sequence.slice_set(&normalized, 0, own * attention.sequence.index as usize)?;
                let work =
                    collective::start_gather_rows(Axis::Sequence, &mut sequence, own, 0..own)?;

                Some(Ahead {
                    sequence,
                    arriving: vec![work],
                })
            }
            Projection::Exchange => None,
        };

        let mut hidden = hidden;
        for (index, block) in self.blocks.iter().enumerate() {
            let table = self.modulation(modulation, index, entries)?;

            // The next block's rows are gathered ahead only under the gather projection.
            let next_table = match (&ahead, self.blocks.get(index + 1)) {
                (Some(_), Some(_)) => Some(self.modulation(modulation, index + 1, entries)?),
                _ => None,
            };
            let next = self.blocks.get(index + 1).zip(next_table.as_ref());

            hidden = block.forward_exchanged(
                (&table, rows),
                &hidden,
                factors,
                tables,
                (ahead.as_mut(), next),
            )?;
        }
        Ok(hidden)
    }

    /// This stage's blocks over `hidden`, as [`Self::forward`] states.
    fn blocks(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        (hidden, rows): (Tensor, &Tensor),
        factors: (&Tensor, &Tensor),
        tables: (&[Tensor], usize),
    ) -> Result<Tensor> {
        let mut hidden = hidden;

        for (index, block) in self.blocks.iter().enumerate() {
            let table = self.modulation(modulation, index, entries)?;

            let normalized = block.adaln.attention_input(&table, rows, &hidden)?;
            let update = block.attention.forward(&normalized, factors, tables)?;
            drop(normalized);
            hidden = block.adaln.feed_forward(&table, rows, &hidden, update)?;
        }
        Ok(hidden)
    }

    /// The velocity rows of both modalities at evaluation `step`, FP32: the stack's output
    /// normalized by the output modulation at each row's timestep group `groups`, and projected
    /// by each head.
    pub(crate) fn velocities(
        &self,
        modulation: &Modulation,
        entries: &Tensor,
        (hidden, step): (&Tensor, usize),
        groups: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let table = modulation.output()?.take(entries, 0)?;
        let normalized = self
            .norm_out
            .forward(&table, groups, hidden)?
            .to_dtype(DType::F32)?;

        Ok((
            self.proj_out.forward(&normalized, step)?,
            self.audio_proj_out.forward(&normalized, step)?,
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
            let (video_sigma, audio_sigma) = schedule.step_sigmas(step);
            let video = time(video_sigma);
            let mut row = vec![video, time(audio_sigma)];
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
    time: TimestepEmbedding,
    blocks: Vec<Linear>,
    output: Linear,
    /// The element type the projections are read in, which the embedded levels take.
    dtype: DType,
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
        let time_dim = transformer.time_dim as usize;
        let hidden = transformer.hidden_size as usize;
        let projection = |weights: Weights<'_>, output: usize| {
            Linear::biased(
                weights,
                &Quantization::DENSE,
                time_dim,
                output,
                Parallel::None,
            )
        };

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
                    TAGS * AdaLnBlock::VECTORS * hidden,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let output = projection(weights.at("norm_out").at("linear"), 2 * hidden)?;

        // One row per distinct level, in the element type the projections are read in.
        let dtype = weights.dtype();
        let table =
            |projection: &Linear| projection.zeros(&[times.len(), projection.features()], dtype);
        let tables = (
            blocks.iter().map(table).collect::<Result<Vec<_>>>()?,
            table(&output)?,
        );

        // The levels' sinusoid is computed on the host when the model opens, a constant of the
        // model, as the reference computes it at load.
        let levels = Tensor::host(&times, &[times.len()])?;
        let sinusoid = output.to_device(&made(|out| {
            call::<Sinusoidal>(SinusoidalArgs {
                times: &levels,
                dim: transformer.frequency_dim as usize,
                out,
            })
        })?)?;

        Ok(Self {
            time: TimestepEmbedding::new(
                weights.at("time_embedder"),
                &Quantization::DENSE,
                (
                    transformer.frequency_dim as usize,
                    transformer.time_hidden_dim as usize,
                    time_dim,
                ),
                DType::F32,
            )?,
            dtype,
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
        let dtype = self.dtype;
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
    /// The element type the refiner's weights are read in.
    dtype: DType,
}

impl Refiner {
    /// The refiner at `weights` (the network's directory).
    pub(crate) fn new(transformer: &TransformerConfig, weights: &Weights<'_>) -> Result<Self> {
        let refiner = weights.at("token_refiner");
        let eps = transformer.norm_eps;
        let hidden = transformer.hidden_size as usize;
        let intermediate = transformer.intermediate_size as usize;
        let heads = (
            transformer.num_attention_heads as usize,
            transformer.head_dim as usize,
        );

        let blocks = (0..transformer.num_refiner_layers)
            .map(|index| {
                let block = refiner.at("refiner_blocks").at(index);
                Ok((
                    RmsNorm::new(block.at("norm1"), hidden, eps)?,
                    DenseAttention::new(
                        block.at("attn"),
                        &Quantization::DENSE,
                        hidden,
                        heads,
                        transformer.qk_norm_eps,
                    )?,
                    RmsNorm::new(block.at("norm2"), hidden, eps)?,
                    FeedForward::new(
                        block.at("ff"),
                        &Quantization::DENSE,
                        (hidden, intermediate),
                        true,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            input: Linear::biased(
                weights.at("context_embedder"),
                &Quantization::DENSE,
                transformer.text_dim as usize,
                hidden,
                Parallel::None,
            )?,
            blocks,
            norm: RmsNorm::new(refiner.at("final_norm"), hidden, eps)?,
            dtype: weights.dtype(),
        })
    }

    /// The refiner's element type.
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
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
            let projected = ff.forward(&norm2.forward(&x)?)?.reduce()?;
            x = x.broadcast_add(&projected)?;
        }
        self.norm.forward(&x)
    }
}
