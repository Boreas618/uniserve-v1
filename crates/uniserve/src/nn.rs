//! The layer library: modules that hold weights and compute with operators.
//!
//! These are ordinary Rust types built into the package that uses them. A module loads its
//! weights in `new`, as this rank holds them, and its `forward` calls operators; it knows
//! nothing of kernels, graphs or the base's memory.

use crate::Result;
use crate::checkpoint::Weights;
use crate::compute::collective;
use crate::context::Context;
use crate::mesh::{Axis, DeviceMesh, Parallel, Projection, Split};
use crate::ops::{
    AddRmsNorm, AddRmsNormArgs, Embedding as EmbeddingOp, EmbeddingArgs, Gemm, GemmArgs,
    IndexSelect, IndexSelectArgs, InvFreq, InvFreqArgs, Linear as LinearOp, LinearArgs,
    PagedAttention, PagedAttentionArgs, QkNormRope, QkNormRopeArgs, RmsNorm as RmsNormOp,
    RmsNormArgs, RopeFrequencies, RopeFrequenciesArgs, Rotary as RotaryOp, RotaryArgs,
    RotaryFactors, RotaryFactorsArgs, Sample, SampleArgs, SiluAndMul, SiluAndMulArgs, VocabUnpad,
    VocabUnpadArgs, call,
};
use crate::tensor::{DType, Tensor};

mod diffusion;
mod gated_delta;
mod moe;
mod noise;

pub use diffusion::*;
pub use gated_delta::*;
pub use moe::*;
pub use noise::Mt19937;

/// A token embedding table, whole or split by vocabulary rows over the tensor axis
/// (Megatron's `VocabParallelEmbedding`): each rank holds its [`Split::range`] of the rows,
/// embeds the ids its rows hold and zeros for the others, and the group sums the ranks' rows.
pub struct Embedding {
    table: Tensor,
    /// The vocabulary id of the table's first row on this rank.
    first: usize,
    /// Whether the rows are split over the tensor axis, so the ranks' embeddings are summed.
    split: bool,
}

impl Embedding {
    /// The whole table at `weights`.
    pub fn new(weights: Weights<'_>) -> Result<Self> {
        Ok(Self {
            table: weights.at("weight").tensor(Parallel::None)?,
            first: 0,
            split: false,
        })
    }

    /// The table at `weights` of `vocabulary` rows, this rank's share of them under `split`.
    pub fn vocab_parallel(weights: Weights<'_>, vocabulary: usize, split: Split) -> Result<Self> {
        let rows = split.range(vocabulary);
        let table = match split.parts {
            1 => weights.at("weight").tensor(Parallel::None)?,
            _ => weights
                .at("weight")
                .select(&[(0, std::slice::from_ref(&rows))])?,
        };

        Ok(Self {
            table,
            first: rows.start,
            split: split.parts > 1,
        })
    }

    /// The element type of the table, which the embeddings take.
    pub fn dtype(&self) -> DType {
        self.table.dtype()
    }

    /// The rows of `ids`, `[tokens, hidden]` in the table's element type, summed over the
    /// group when the table is split.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[ids.len(), self.table.width()], self.table.dtype());

        call::<EmbeddingOp>(EmbeddingArgs {
            ids,
            table: &self.table,
            first: self.first,
            out: &mut out,
        })?;

        if self.split {
            collective::all_reduce(Axis::Tensor, &mut out)?;
        }
        Ok(out)
    }
}

/// A linear map, sharded along the tensor axis as `parallel` states, with a bias when the
/// checkpoint states one.
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    parallel: Parallel,
}

impl Linear {
    /// The map at `weights` without a bias: its `weight`.
    pub fn new(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(parallel)?,
            bias: None,
            parallel,
        })
    }

    /// The map at `weights` with its `bias`, whole on every rank: a column-parallel or
    /// unsplit map's.
    pub fn biased(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(parallel)?,
            bias: Some(weights.at("bias").tensor(parallel)?),
            parallel,
        })
    }

    /// The map of `weight`, `[out_features, in_features]` as this rank holds it, read by the
    /// caller: a share of a weight that is not one block of it, such as runs of its rows.
    pub fn from_weight(weight: Tensor, parallel: Parallel) -> Self {
        Self {
            weight,
            bias: None,
            parallel,
        }
    }

    /// The same map with `bias`, whole on every rank, added to its product: the bias of a map
    /// whose weight the caller read, such as a window of a fused matrix.
    pub fn with_bias(self, bias: Tensor) -> Self {
        Self {
            bias: Some(bias),
            ..self
        }
    }

    /// The same map with its weight and bias in `dtype`, as a model that computes a projection
    /// in another type than the checkpoint stores it loads it.
    pub fn to_dtype(self, dtype: DType) -> Result<Self> {
        let cast = |tensor: Tensor| -> Result<Tensor> {
            match tensor.dtype() == dtype {
                true => Ok(tensor),
                false => tensor.to_dtype(dtype),
            }
        };

        Ok(Self {
            weight: cast(self.weight)?,
            bias: self.bias.map(cast).transpose()?,
            parallel: self.parallel,
        })
    }

    /// The same map with its weight's axes after the first folded into its input features: a
    /// convolution whose kernel spans each of its input patches whole, stored
    /// `[out, channels, kernel...]`, is the linear map of the flattened patches.
    pub fn flattened(self) -> Result<Self> {
        Ok(Self {
            weight: self.weight.flatten_from(1)?,
            ..self
        })
    }

    /// The weight's element type.
    pub fn dtype(&self) -> DType {
        self.weight.dtype()
    }

    /// The weight, as this rank holds it.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// `x · weightᵀ + bias`, `[rows, out_features]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(bias) = &self.bias {
            return crate::ops::made(|out| {
                call::<LinearOp>(LinearArgs {
                    x,
                    weight: &self.weight,
                    bias,
                    out,
                })
            });
        }
        let mut out = Tensor::temporary(&[x.len(), self.weight.len()], x.dtype());

        call::<Gemm>(GemmArgs {
            x,
            weight: &self.weight,
            out: &mut out,
        })?;

        // A row-parallel layer computed a partial sum over its share of the input features.
        if let Parallel::Row(_) = self.parallel {
            collective::all_reduce(Axis::Tensor, &mut out)?;
        }

        Ok(out)
    }

    /// The rows the weight maps to: its output features on this rank.
    pub fn features(&self) -> usize {
        self.weight.len()
    }
}

/// RMS normalization, alone or fused with the residual addition before it.
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
    /// Whether the weight is stored zero-centred, so a row is scaled by one plus it.
    centred: bool,
}

impl RmsNorm {
    pub fn new(weights: Weights<'_>, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(Parallel::None)?,
            eps,
            centred: false,
        })
    }

    /// A normalization whose weight the checkpoint stores zero-centred (Gemma's and Qwen3.5's
    /// `RMSNorm`): a row is scaled by one plus the weight.
    pub fn centred(weights: Weights<'_>, eps: f32) -> Result<Self> {
        Ok(Self {
            centred: true,
            ..Self::new(weights, eps)?
        })
    }

    /// The normalized `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<RmsNormOp>(RmsNormArgs {
            x,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// Adds `x` into `residual` and returns the normalized sum.
    pub fn add(&self, x: &Tensor, residual: &mut Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<AddRmsNorm>(AddRmsNormArgs {
            x,
            residual,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// The weight, for an operator that normalizes as part of another (`qk_norm_rope`).
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The variance floor.
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Whether the weight is stored zero-centred.
    pub fn is_centred(&self) -> bool {
        self.centred
    }
}

/// A rank's place in a pipeline of the decoder stack (pipeline parallelism, GPipe's and
/// Megatron's): each stage holds an equal share of the layers in order, takes the rows the
/// stages before it left, and hands its own to the stages after it; every stage ends a forward
/// with the last stage's normalized rows, so each computes the head over them.
///
/// A handoff is the two tensors a layer boundary of the whole stack carries, the layer's output
/// and the residual stream, broadcast from the stage that computed them; every stage takes part
/// in every handoff, in stage order, so the stages call one sequence of collectives.
pub struct Pipeline {
    split: Split,
}

impl Pipeline {
    /// The pipeline whose stage this rank is under `split`; a whole split is no pipeline.
    pub fn new(split: Split) -> Self {
        Self { split }
    }

    /// The layers this stage holds of a stack of `layers`: its equal share of them, in order.
    /// `attends` states which layers keep keys and values, of which every stage holds as many,
    /// so every stage lays out the same cache.
    ///
    /// # Errors
    ///
    /// A stack the stages do not share evenly, or whose attention layers they do not.
    pub fn layers(
        &self,
        layers: usize,
        attends: impl Fn(usize) -> bool,
    ) -> Result<std::ops::Range<usize>> {
        let stages = self.split.parts.max(1) as usize;
        let share = layers / stages;
        let attention = |stage: usize| {
            (stage * share..(stage + 1) * share)
                .filter(|layer| attends(*layer))
                .count()
        };
        if !layers.is_multiple_of(stages)
            || share == 0
            || (1..stages).any(|stage| attention(stage) != attention(0))
        {
            return Err(crate::Error::new(format!(
                "a pipeline of {stages} stages over {layers} decoder layers: every stage holds as \
                 many layers, and as many attention layers, as every other"
            )));
        }
        let first = self.split.index as usize * share;
        Ok(first..first + share)
    }

    /// The rows this stage's layers start from, `(hidden, residual)`: the batch's embeddings
    /// `hidden`, which open the residual stream, on the first stage; on every later stage the
    /// rows of the stage before it, taken from the handoffs of every earlier stage in order.
    pub fn input(&self, hidden: Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let mut input = (hidden, None);
        for root in 0..self.split.index as usize {
            let (output, stream) = Self::handoff(root, (&input.0, &input.0))?;
            input = (output, Some(stream));
        }
        Ok(input)
    }

    /// The model's rows once this stage's layers left `hidden` and `residual`: the stage hands
    /// them to the later stages and takes part in their handoffs; the last stage adds them and
    /// normalizes by `norm`, and every stage of a pipeline ends with the last stage's rows,
    /// which it broadcasts.
    pub fn output(&self, hidden: Tensor, mut residual: Tensor, norm: &RmsNorm) -> Result<Tensor> {
        let (stage, last) = (
            self.split.index as usize,
            self.split.parts.max(1) as usize - 1,
        );
        if stage < last {
            for root in stage..last {
                Self::handoff(root, (&hidden, &residual))?;
            }

            // The rows every stage ends with are the last stage's; this stage's only state their
            // shape and element type.
            return collective::broadcast(Axis::Pipeline, &hidden, last);
        }

        let normalized = norm.add(&hidden, &mut residual)?;
        match last {
            0 => Ok(normalized),
            _ => collective::broadcast(Axis::Pipeline, &normalized, last),
        }
    }

    /// The handoff of stage `root`: the layer output and the residual stream `rows` it left,
    /// which every stage takes from it; on every other stage `rows` state their shape alone.
    fn handoff(root: usize, (output, stream): (&Tensor, &Tensor)) -> Result<(Tensor, Tensor)> {
        Ok((
            collective::broadcast(Axis::Pipeline, output, root)?,
            collective::broadcast(Axis::Pipeline, stream, root)?,
        ))
    }
}

/// A rotary position embedding: its inverse frequencies, and the factor tables of a batch.
pub struct Rotary {
    inv_freq: Tensor,
    /// The rotated channels each coordinate axis owns, and whether the axes cycle over the
    /// frequencies: none for a sequence's positions.
    sections: Vec<usize>,
    interleaved: bool,
}

impl Rotary {
    /// The embedding of `dim` rotated channels of base `theta`.
    pub fn new(theta: f32, dim: usize) -> Result<Self> {
        let mut inv_freq = Tensor::unbound();

        call::<InvFreq>(InvFreqArgs {
            theta,
            dim,
            out: &mut inv_freq,
        })?;

        Ok(Self {
            inv_freq,
            sections: Vec::new(),
            interleaved: false,
        })
    }

    /// The embedding of `dim` rotated channels over `axes` coordinates (N-d RoPE): one spectrum
    /// of `dim / axes` channels of base `theta`, computed in FP32, repeated once per axis, each
    /// axis's block of pairs turned by its own coordinate.
    pub fn repeated(theta: f32, dim: usize, axes: usize) -> Result<Self> {
        let inv_freq = crate::ops::made(|out| {
            call::<RopeFrequencies>(RopeFrequenciesArgs {
                theta,
                dim,
                axes,
                out,
            })
        })?;

        Ok(Self {
            inv_freq,
            sections: vec![dim / axes.max(1); axes],
            interleaved: false,
        })
    }

    /// Interleaved M-RoPE (Qwen3-VL): the spectrum of `dim` channels of base `theta`, its
    /// frequencies dealt to the coordinate axes in turn, `widths` frequencies to each.
    pub fn interleaved(theta: f32, dim: usize, widths: &[usize]) -> Result<Self> {
        let Self { inv_freq, .. } = Self::new(theta, dim)?;

        Ok(Self {
            inv_freq,
            sections: widths.iter().map(|width| 2 * width).collect(),
            interleaved: true,
        })
    }

    /// The factor tables `(cos, sin)` of `positions`: `[tokens]`, or `[axes, tokens]` for an
    /// embedding over several coordinates.
    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        if !self.sections.is_empty() {
            let sections = self
                .sections
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let mut cos = Tensor::unbound();
            let mut sin = Tensor::unbound();
            call::<RotaryFactors>(RotaryFactorsArgs {
                positions,
                inv_freq: &self.inv_freq,
                sections: &sections,
                interleaved: usize::from(self.interleaved),
                cos: &mut cos,
                sin: &mut sin,
            })?;
            return Ok((cos, sin));
        }

        let pairs = self.inv_freq.len();
        let mut cos = Tensor::temporary(&[positions.len(), pairs], DType::F32);
        let mut sin = Tensor::temporary(&[positions.len(), pairs], DType::F32);

        call::<RotaryOp>(RotaryArgs {
            positions,
            inv_freq: &self.inv_freq,
            cos: &mut cos,
            sin: &mut sin,
        })?;

        Ok((cos, sin))
    }
}

/// The shape of an attention's heads on this rank, and the most keys a row reads.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Channels of one head.
    pub head_dim: usize,
    /// The context length the model was built for (`max_position_embeddings`).
    pub max_kv_len: usize,
}

impl Heads {
    /// This rank's share of the heads under the tensor split `split`: each rank attends its
    /// block of the query heads and of the key/value heads.
    ///
    /// # Errors
    ///
    /// A split that does not divide both head counts.
    pub fn split(self, split: Split) -> Result<Self> {
        let parts = split.parts.max(1) as usize;
        if !self.heads.is_multiple_of(parts) || !self.kv_heads.is_multiple_of(parts) {
            return Err(crate::Error::new(format!(
                "a tensor split of {parts} does not divide {} query and {} key/value heads",
                self.heads, self.kv_heads
            )));
        }

        Ok(Self {
            heads: self.heads / parts,
            kv_heads: self.kv_heads / parts,
            ..self
        })
    }
}

/// Causal self-attention whose keys and values are a request's appended context: separate
/// query, key and value projections, each head's query and key normalized by RMS and rotated
/// in one operator (Qwen3's attention).
///
/// Over a sequence split (Ulysses, [`Attention::sequence`]) a member holds its share of the
/// batch's rows ([`ulysses::share`]) and attends its share of the heads of every row:
///
/// ```text
/// Gather     q, k, v = proj_heads(all_gather(x))         every row, this member's heads
/// Exchange   q, k, v = all_to_all(proj(x))               the member's rows of every head, traded
/// both       attended = attention(q, k, v)               written and read in the member's cache
///            out = o_proj(all_to_all(attended))          the member's rows of every head again
/// ```
pub struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: Heads,
    scale: f32,
    /// The sequence split the member's rows are a share of, whole for none, and how the member
    /// reaches its heads of every row.
    sequence: Split,
    projection: Projection,
}

impl Attention {
    pub fn new(weights: Weights<'_>, parallel: Parallel, heads: Heads, eps: f32) -> Result<Self> {
        let (split, reduce) = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => {
                (Parallel::Column(split), Parallel::Row(split))
            }
            Parallel::None => (Parallel::None, Parallel::None),
        };

        Ok(Self {
            query: Linear::new(weights.at("q_proj"), split)?,
            key: Linear::new(weights.at("k_proj"), split)?,
            value: Linear::new(weights.at("v_proj"), split)?,
            output: Linear::new(weights.at("o_proj"), reduce)?,
            query_norm: RmsNorm::new(weights.at("q_norm"), eps)?,
            key_norm: RmsNorm::new(weights.at("k_norm"), eps)?,
            heads,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            sequence: Split::WHOLE,
            projection: Projection::Gather,
        })
    }

    /// The attention of a member of the sequence split `mesh.sequence`, whose heads `heads` (the
    /// whole model's) the members share: it reaches its share of them for every row by
    /// `mesh.projection`, with head-partitioned query, key and value weights when it gathers the
    /// rows and whole ones when it exchanges the projections; the output projection is whole.
    ///
    /// # Errors
    ///
    /// A split that does not divide both head counts, or weights the checkpoint lacks.
    pub fn sequence(
        weights: Weights<'_>,
        heads: Heads,
        eps: f32,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let split = mesh.sequence;
        let projections = match mesh.projection {
            Projection::Gather => Parallel::Column(split),
            Projection::Exchange => Parallel::None,
        };

        Ok(Self {
            query: Linear::new(weights.at("q_proj"), projections)?,
            key: Linear::new(weights.at("k_proj"), projections)?,
            value: Linear::new(weights.at("v_proj"), projections)?,
            output: Linear::new(weights.at("o_proj"), Parallel::None)?,
            query_norm: RmsNorm::new(weights.at("q_norm"), eps)?,
            key_norm: RmsNorm::new(weights.at("k_norm"), eps)?,
            heads: heads.split(split)?,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            sequence: split,
            projection: mesh.projection,
        })
    }

    /// Attends the step's tokens `x`, `[tokens, hidden]`, over `context` as its layer `layer`:
    /// the keys and values earlier steps wrote, and the ones this step writes at the tokens'
    /// positions. `rope` is the batch's factor tables, a row a token of the batch.
    ///
    /// Over a sequence split `x` is the member's share of the batch's rows ([`ulysses::share`])
    /// and so is the result; the member writes and attends its heads of every row.
    pub fn forward(
        &self,
        x: &Tensor,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        let (own, tokens) = (x.len(), rope.0.len());
        let Heads {
            heads,
            kv_heads,
            head_dim,
            max_kv_len,
        } = self.heads;

        let [query, key, value] = self.project(x, tokens)?;
        let mut query = query.reshape(&[tokens, heads, head_dim])?;
        let mut key = key.reshape(&[tokens, kv_heads, head_dim])?;
        let value = value.reshape(&[tokens, kv_heads, head_dim])?;

        call::<QkNormRope>(QkNormRopeArgs {
            query: &mut query,
            key: &mut key,
            query_weight: self.query_norm.weight(),
            key_weight: self.key_norm.weight(),
            cos: rope.0,
            sin: rope.1,
            eps: self.query_norm.eps(),
            centred: self.query_norm.is_centred(),
        })?;

        let (past, present) = context.split();
        let mut attended = query.like();

        call::<PagedAttention>(PagedAttentionArgs {
            query: &query,
            key: &key,
            value: &value,
            past,
            present,
            layer,
            scale: self.scale,
            max_kv_len,
            out: &mut attended,
        })?;
        drop((query, key, value));

        self.project_out(&attended.reshape(&[tokens, heads * head_dim])?, own)
    }

    /// The query, key and value projections of this rank's heads over the `rows` rows the
    /// attention runs over, `[rows, width]` each: `x`'s own rows, or over a sequence split the
    /// sequence's first `rows`, reached by the split's projection from `x`, the member's share.
    fn project(&self, x: &Tensor, rows: usize) -> Result<[Tensor; 3]> {
        let projections = [&self.query, &self.key, &self.value];
        let members = self.sequence.parts as usize;
        if members <= 1 {
            let [query, key, value] = projections.map(|projection| projection.forward(x));
            return Ok([query?, key?, value?]);
        }

        match self.projection {
            // Every member's rows, gathered once, projected onto this member's heads.
            Projection::Gather => {
                let mut gathered = Tensor::temporary(&[members * x.len(), x.width()], x.dtype());
                collective::all_gather(Axis::Sequence, x, &mut gathered)?;
                let sequence = gathered.narrow(0, 0, rows)?;
                let [query, key, value] =
                    projections.map(|projection| projection.forward(&sequence));
                Ok([query?, key?, value?])
            }

            // Each member's rows projected for every head; block `m` of a projection, member
            // `m`'s heads of this member's rows, goes to member `m`, and the blocks received
            // are every member's rows of this member's heads, in member order: the sequence's.
            Projection::Exchange => {
                let own = x.len();
                let deliver = |projection: &Linear| -> Result<Tensor> {
                    let projected = projection.forward(x)?;
                    let block = projected.width() / members;
                    let blocks = projected
                        .reshape(&[own, members, block])?
                        .transpose(0, 1)?
                        .contiguous()?;
                    let mut received = blocks.like();
                    collective::all_to_all(Axis::Sequence, &blocks, &mut received)?;

                    received
                        .reshape(&[members * own, block])?
                        .narrow(0, 0, rows)
                };
                let [query, key, value] = projections.map(deliver);
                Ok([query?, key?, value?])
            }
        }
    }

    /// The output projection of `attended`, `[rows, heads · head_dim]`, this rank's heads of the
    /// rows the attention ran over. Over a sequence split one all-to-all returns each member its
    /// `own` rows of every member's heads, padded past the sequence's last row, which the whole
    /// output projection reads: `[own, hidden]`.
    fn project_out(&self, attended: &Tensor, own: usize) -> Result<Tensor> {
        let members = self.sequence.parts as usize;
        if members <= 1 {
            return self.output.forward(attended);
        }

        let (rows, width) = (attended.len(), attended.width());
        let padded = members * own;
        let padding;
        let send = match padded > rows {
            true => {
                padding = Tensor::concat(
                    &[
                        attended,
                        &attended.zeros_on(&[padded - rows, width], attended.dtype())?,
                    ],
                    0,
                )?;
                &padding
            }
            false => attended,
        };

        // Block `m` of the received rows is member `m`'s heads of this member's rows: set side
        // by side, they are every head in order.
        let mut received = send.like();
        collective::all_to_all(Axis::Sequence, send, &mut received)?;
        let merged = received
            .reshape(&[members, own, width])?
            .transpose(0, 1)?
            .contiguous()?
            .reshape(&[own, members * width])?;
        self.output.forward(&merged)
    }
}

/// The rows of a batch over a sequence split (Ulysses): each member holds a share of them, and
/// the members' shares, in member order, are the batch's rows padded to a multiple of the
/// members.
pub mod ulysses {
    use crate::Result;
    use crate::compute::collective;
    use crate::mesh::{Axis, Split};
    use crate::tensor::Tensor;

    /// Rows of one member's share of a sequence of `tokens` rows over `members` members.
    pub fn share_rows(tokens: usize, members: u32) -> usize {
        tokens.div_ceil(members.max(1) as usize)
    }

    /// Member `split.index`'s share of the sequence `rows` (`[tokens, width]`): rows `index·r ..
    /// (index + 1)·r` of the sequence padded with zero rows to `parts·r`, `r` being
    /// [`share_rows`]. A share past the sequence's last row is zero rows alone.
    ///
    /// # Errors
    ///
    /// The kernels' refusal.
    pub fn share(rows: &Tensor, split: Split) -> Result<Tensor> {
        let (tokens, width) = (rows.len(), rows.width());
        let held = share_rows(tokens, split.parts);
        let first = split.index as usize * held;

        // The sequence's own rows of the share, then the zero rows that pad it.
        let own = tokens.saturating_sub(first).min(held);
        let padding = held - own;
        if padding == 0 {
            return rows.narrow(0, first, held)?.contiguous();
        }
        let zeros = rows.zeros_on(&[padding, width], rows.dtype())?;
        if own == 0 {
            return Ok(zeros);
        }
        Tensor::concat(&[&rows.narrow(0, first, own)?, &zeros], 0)
    }

    /// The sequence of `tokens` rows whose share this member holds in `share`: every member's
    /// share gathered in member order, the padding rows left out. Every member holds the same
    /// result.
    ///
    /// # Errors
    ///
    /// The collective's refusal.
    pub fn gather(share: &Tensor, split: Split, tokens: usize) -> Result<Tensor> {
        if split.parts <= 1 {
            return share.narrow(0, 0, share.len());
        }
        let mut gathered = Tensor::temporary(
            &[split.parts as usize * share.len(), share.width()],
            share.dtype(),
        );
        collective::all_gather(Axis::Sequence, share, &mut gathered)?;
        gathered.narrow(0, 0, tokens)
    }
}

/// The gated feed-forward network: `down(silu(gate(x)) · up(x))`.
pub struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    pub fn new(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        let (split, reduce) = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => {
                (Parallel::Column(split), Parallel::Row(split))
            }
            Parallel::None => (Parallel::None, Parallel::None),
        };

        Ok(Self {
            gate: Linear::new(weights.at("gate_proj"), split)?,
            up: Linear::new(weights.at("up_proj"), split)?,
            down: Linear::new(weights.at("down_proj"), reduce)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate.forward(x)?;
        let up = self.up.forward(x)?;
        let mut hidden = gate.like();

        call::<SiluAndMul>(SiluAndMulArgs {
            gate: &gate,
            up: &up,
            out: &mut hidden,
        })?;
        drop((gate, up));

        self.down.forward(&hidden)
    }
}

/// The language model head: the logits of hidden rows over the vocabulary, FP32. Split over the
/// tensor axis, each rank projects onto its [`Split::range`] of the vocabulary rows, the group
/// gathers the ranks' shards side by side, and the unpad reads them back in vocabulary order
/// (vLLM's `ParallelLMHead` and its logits gather).
pub struct Head {
    projection: Linear,
    vocabulary: usize,
    /// The ranks the vocabulary rows are split over, one for a whole head.
    ranks: usize,
}

impl Head {
    /// The whole head at `weights`, of `vocabulary` rows.
    pub fn new(weights: Weights<'_>, vocabulary: usize) -> Result<Self> {
        Self::vocab_parallel(weights, vocabulary, Split::WHOLE)
    }

    /// The head at `weights` of `vocabulary` rows, this rank's share of them under `split`. A
    /// split head's shards are equal, as the gather lays them: a split whose last shard is
    /// shorter is refused.
    pub fn vocab_parallel(weights: Weights<'_>, vocabulary: usize, split: Split) -> Result<Self> {
        let rows = split.range(vocabulary);
        let ranks = split.parts as usize;
        if ranks > 1 && rows.len() != vocabulary.div_ceil(ranks) {
            return Err(crate::Error::new(format!(
                "a head of {vocabulary} rows over {ranks} ranks leaves rank {} a shorter shard",
                split.index
            )));
        }
        let projection = match ranks {
            1 => Linear::new(weights, Parallel::None)?,
            _ => Linear::from_weight(
                weights
                    .at("weight")
                    .select(&[(0, std::slice::from_ref(&rows))])?,
                Parallel::None,
            ),
        };

        Ok(Self {
            projection,
            vocabulary,
            ranks,
        })
    }

    /// The logits of the rows `rows` of `hidden`, `[rows, vocabulary]` FP32.
    pub fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());

        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    /// The logits of `hidden`, its rows already gathered: `[rows, vocabulary]` FP32.
    pub fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        let rows = hidden.len();
        let projected = self.projection.forward(hidden)?;

        // The group's shards of every row, side by side: rank `r`'s columns at `r · shard`.
        let shards = match self.ranks {
            1 => projected,
            ranks => {
                let width = self.projection.features();
                let mut shards = Tensor::temporary(&[rows, width * ranks], projected.dtype());
                collective::all_gather(Axis::Tensor, &projected, &mut shards)?;
                shards
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);

        call::<VocabUnpad>(VocabUnpadArgs {
            projected: &shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;

        Ok(logits)
    }
}

/// Chooses each row's token from its logits.
pub fn sample(logits: &Tensor, sampling: &Tensor) -> Result<Tensor> {
    let mut tokens = Tensor::temporary(&[logits.len()], DType::U32);

    call::<Sample>(SampleArgs {
        logits,
        sampling,
        tokens: &mut tokens,
    })?;

    Ok(tokens)
}
