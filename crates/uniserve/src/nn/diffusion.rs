//! The layers of diffusion transformers: projections with a bias, the packed SwiGLU of a
//! diffusers `FeedForward`, bidirectional attention over sequences of variable length, rotary
//! embeddings over several coordinate axes, timestep embeddings, the modulated norms of an
//! adaptive-layer-norm block and video sparse attention.

use crate::Result;
use crate::checkpoint::Weights;
use crate::mesh::Parallel;
use crate::nn::{Linear, RmsNorm};
use crate::ops::{
    ActAndMul, ActAndMulArgs, DenseAttentionVarlen, DenseAttentionVarlenArgs, ModulatedRmsNorm,
    ModulatedRmsNormArgs, ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs, Silu, SiluArgs,
    SparseAttention, SparseAttentionArgs, VsaAddGatedTiles, VsaAddGatedTilesArgs,
    VsaCompressPooled, VsaCompressPooledArgs, VsaPrepareTiles, VsaPrepareTilesArgs, VsaScores,
    VsaScoresArgs, VsaSelectTiles, VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs,
    activation, call,
};
use crate::ops::{BroadcastAdd, BroadcastAddArgs, BroadcastMul, BroadcastMulArgs};
use crate::tensor::{DType, Tensor};

/// `x · sigmoid(x)`.
///
/// # Errors
///
/// The kernel's refusal.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    crate::ops::made(|out| call::<Silu>(SiluArgs { x, out }))
}

/// The `[rows, width]` block `index` of a table of `[rows, vectors · width]`: one modulation
/// vector of every row.
fn vector(table: &Tensor, width: usize, index: usize) -> Result<Tensor> {
    table.narrow(1, index * width, width)
}

/// A diffusers `FeedForward` of a packed SwiGLU: one projection writes the value half and then
/// the gate half (`net.0.proj`), the gated product is `silu(gate) · value`, and `net.2` projects
/// it back.
pub struct FeedForward {
    packed: Linear,
    down: Linear,
    /// Whether `silu(gate)` rounds to the operands' type before the product, as a reference that
    /// computes the two in two steps does.
    stepwise: bool,
}

impl FeedForward {
    /// The feed-forward at `weights` (`ff`): `net.0.proj` and `net.2`, without biases.
    pub fn new(weights: Weights<'_>, stepwise: bool) -> Result<Self> {
        Ok(Self {
            packed: Linear::new(weights.at("net.0.proj"), Parallel::None)?,
            down: Linear::new(weights.at("net.2"), Parallel::None)?,
            stepwise,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let packed = self.packed.forward(x)?;
        let axis = packed.shape().len() - 1;
        let width = packed.width() / 2;
        let value = packed.narrow(axis, 0, width)?;
        let gate = packed.narrow(axis, width, width)?;

        let gated = crate::ops::made(|out| {
            call::<ActAndMul>(ActAndMulArgs {
                gate: &gate,
                value: &value,
                activation: activation::SILU,
                stepwise: usize::from(self.stepwise),
                out,
            })
        })?;
        drop((value, gate, packed));

        self.down.forward(&gated)
    }
}

/// Bidirectional self-attention over sequences of variable length: separate query, key and
/// value projections, each head's query and key normalized by RMS, and the output projection
/// (diffusers' `Attention` with `qk_norm = "rms_norm"`).
pub struct DenseAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: usize,
    head_dim: usize,
    scale: f32,
}

impl DenseAttention {
    /// The attention at `weights` (`attn`): `to_q`, `to_k`, `to_v`, `to_out.0`, `norm_q`, `norm_k`.
    pub fn new(weights: Weights<'_>, (heads, head_dim): (usize, usize), eps: f32) -> Result<Self> {
        Ok(Self {
            query: Linear::new(weights.at("to_q"), Parallel::None)?,
            key: Linear::new(weights.at("to_k"), Parallel::None)?,
            value: Linear::new(weights.at("to_v"), Parallel::None)?,
            output: Linear::new(weights.at("to_out.0"), Parallel::None)?,
            query_norm: RmsNorm::new(weights.at("norm_q"), eps)?,
            key_norm: RmsNorm::new(weights.at("norm_k"), eps)?,
            heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

    /// Attends `x`, `[rows, hidden]`: the queries of sequence `i` are the rows
    /// `queries[i]..queries[i + 1]`, its keys `keys[i]..keys[i + 1]`; no sequence holds more
    /// than `rows` keys.
    pub fn forward(&self, x: &Tensor, queries: &Tensor, keys: &Tensor) -> Result<Tensor> {
        let rows = x.len();
        let headed = |projection: &Linear| -> Result<Tensor> {
            projection
                .forward(x)?
                .reshape(&[rows, self.heads, self.head_dim])
        };
        let query = self.query_norm.forward(&headed(&self.query)?)?;
        let key = self.key_norm.forward(&headed(&self.key)?)?;
        let value = headed(&self.value)?;

        let attended = crate::ops::made(|out| {
            call::<DenseAttentionVarlen>(DenseAttentionVarlenArgs {
                query: &query,
                key: &key,
                value: &value,
                query_offsets: queries,
                key_offsets: keys,
                max_kv_len: rows,
                max_seqlen_q: 0,
                scale: self.scale,
                causal: 0,
                out,
            })
        })?;
        drop((query, key, value));

        self.output
            .forward(&attended.reshape(&[rows, self.heads * self.head_dim])?)
    }
}

/// A timestep embedding: `linear_2(silu(linear_1(sinusoid)))`.
pub struct TimestepEmbedding {
    first: Linear,
    second: Linear,
}

impl TimestepEmbedding {
    /// The embedding at `weights` (`time_embedder`), its projections in `dtype`.
    pub fn new(weights: Weights<'_>, dtype: DType) -> Result<Self> {
        Ok(Self {
            first: Linear::biased(weights.at("linear_1"), Parallel::None)?.to_dtype(dtype)?,
            second: Linear::biased(weights.at("linear_2"), Parallel::None)?.to_dtype(dtype)?,
        })
    }

    pub fn forward(&self, sinusoid: &Tensor) -> Result<Tensor> {
        let hidden = self.first.forward(sinusoid)?;
        self.second.forward(&silu(&hidden)?)
    }
}

/// `rms_norm(x) · weight · (1 + scale) + shift` with each row's modulation row.
fn modulated(
    x: &Tensor,
    weight: &Tensor,
    (shift, scale): (&Tensor, &Tensor),
    rows: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    crate::ops::made(|out| {
        call::<ModulatedRmsNorm>(ModulatedRmsNormArgs {
            x,
            weight,
            shift,
            scale,
            rows,
            eps,
            out,
        })
    })
}

/// A block of an adaptive-layer-norm transformer around its attention: the attention's input
/// norm, the gated update into the residual stream and the feed-forward's norm, each modulated
/// by six vectors of the step's table (shift, scale, gate of each half), and the feed-forward
/// whose gated output joins the stream.
pub struct AdaLnBlock {
    norm1: Tensor,
    norm2: Tensor,
    eps: f32,
    width: usize,
    ff: FeedForward,
}

impl AdaLnBlock {
    /// The modulation vectors of a block: a row of its table is `[6 · hidden]`.
    pub const VECTORS: usize = 6;

    /// The block at `weights`: `norm1.weight`, `norm2.weight` and `ff`.
    pub fn new(weights: &Weights<'_>, width: usize, eps: f32, ff: FeedForward) -> Result<Self> {
        Ok(Self {
            norm1: weights.at("norm1").at("weight").tensor(Parallel::None)?,
            norm2: weights.at("norm2").at("weight").tensor(Parallel::None)?,
            eps,
            width,
            ff,
        })
    }

    /// The element type of the block's weights: the stack's.
    pub fn dtype(&self) -> DType {
        self.norm1.dtype()
    }

    /// The attention's input: `hidden` normalized and modulated by the table's first two vectors
    /// at each row's modulation row `rows`.
    pub fn attention_input(
        &self,
        table: &Tensor,
        rows: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let (shift, scale) = (vector(table, self.width, 0)?, vector(table, self.width, 1)?);

        modulated(hidden, &self.norm1, (&shift, &scale), rows, self.eps)
    }

    /// The attention's `update` added into `hidden` by its gate, and the feed-forward of the
    /// stream added by its own: the block's output.
    pub fn feed_forward(
        &self,
        table: &Tensor,
        rows: &Tensor,
        hidden: &Tensor,
        update: Tensor,
    ) -> Result<Tensor> {
        let stage = |index| vector(table, self.width, index);
        let (gate, shift, scale) = (stage(2)?, stage(3)?, stage(4)?);

        let mut normalized = Tensor::unbound();
        let mut residual = Tensor::unbound();
        call::<ModulatedRmsNormResidual>(ModulatedRmsNormResidualArgs {
            update: &update,
            hidden,
            gate: &gate,
            weight: &self.norm2,
            shift: &shift,
            scale: &scale,
            rows,
            eps: self.eps,
            normalized: &mut normalized,
            residual: &mut residual,
        })?;
        drop(update);

        let projected = self.ff.forward(&normalized)?;
        drop(normalized);
        let gate = stage(5)?.contiguous()?.take(rows, 0)?;
        let gated = crate::ops::made(|out| {
            call::<BroadcastMul>(BroadcastMulArgs {
                lhs: &gate,
                rhs: &projected,
                out,
            })
        })?;

        crate::ops::made(|out| {
            call::<BroadcastAdd>(BroadcastAddArgs {
                lhs: &residual,
                rhs: &gated,
                out,
            })
        })
    }
}

/// The final norm of an adaptive-layer-norm transformer, modulated by two vectors of the step's
/// table.
pub struct AdaLnOut {
    weight: Tensor,
    eps: f32,
    width: usize,
}

impl AdaLnOut {
    /// The norm at `weights` (`norm_out.norm`).
    pub fn new(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(Parallel::None)?,
            eps,
            width,
        })
    }

    pub fn forward(&self, table: &Tensor, rows: &Tensor, hidden: &Tensor) -> Result<Tensor> {
        let (shift, scale) = (vector(table, self.width, 0)?, vector(table, self.width, 1)?);

        modulated(hidden, &self.weight, (&shift, &scale), rows, self.eps)
    }
}

/// The shape of a video sparse attention: its tiles, heads and bounds.
#[derive(Clone, Copy, Debug)]
pub struct Tiles {
    /// Rows of one tile.
    pub rows: usize,
    /// Heads on this rank.
    pub heads: usize,
    /// Channels of one head.
    pub head_dim: usize,
    /// The leading channels of a head the rotation turns.
    pub rotated: usize,
}

/// Video sparse attention (FastVideo's VSA): every query tile attends the key tiles its tile
/// means score best, and a compressed branch over every tile's mean is folded in by a gate.
pub struct VsaAttention {
    query_gain: Tensor,
    key_gain: Tensor,
    eps: f32,
    tiles: Tiles,
    /// The element type the attention writes: the stack's.
    output: DType,
}

impl VsaAttention {
    /// The attention at `weights` (`attn`), whose `norm_q` and `norm_k` gains the tile
    /// preparation applies.
    pub fn new(weights: &Weights<'_>, tiles: Tiles, eps: f32, output: DType) -> Result<Self> {
        Ok(Self {
            query_gain: weights.at("norm_q").at("weight").tensor(Parallel::None)?,
            key_gain: weights.at("norm_k").at("weight").tensor(Parallel::None)?,
            eps,
            tiles,
            output,
        })
    }

    /// Rows of one tile.
    pub fn tile_rows(&self) -> usize {
        self.tiles.rows
    }

    /// `[rows, heads · head_dim]` as `[rows, heads, head_dim]`.
    fn headed(&self, rows: &Tensor) -> Result<Tensor> {
        rows.reshape(&[rows.len(), self.tiles.heads, self.tiles.head_dim])
    }

    /// The fine attention, `[rows, heads · head_dim]`, and the compressed branch of every query
    /// tile, of the projections `(query, key, value)` over tiles of the valid sizes `sizes`,
    /// selected per `segments` and `keep`, the queries and keys turned by `(cos, sin)`.
    ///
    /// `max_keys` is the deployment's bound on a sequence's rows, whole tiles: the kernels are
    /// compiled for it, so every layout of a deployment computes with one bound.
    pub fn attend(
        &self,
        (query, key, value): (Tensor, Tensor, Tensor),
        (cos, sin): (&Tensor, &Tensor),
        (sizes, segments, keep): (&Tensor, &Tensor, &Tensor),
        max_keys: usize,
    ) -> Result<(Tensor, Tensor)> {
        let Tiles { rows, rotated, .. } = self.tiles;
        let max_tiles = max_keys / rows;
        let dtype = crate::abi::dtype_code(self.output) as usize;

        let mut query = self.headed(&query)?;
        let mut key = self.headed(&key)?;
        let mut value = self.headed(&value)?;
        let pooled = crate::ops::made(|pooled| {
            call::<VsaPrepareTiles>(VsaPrepareTilesArgs {
                query: &mut query,
                key: &mut key,
                value: &mut value,
                query_gain: &self.query_gain,
                key_gain: &self.key_gain,
                cos,
                sin,
                sizes,
                tile_rows: rows,
                rotated,
                eps: self.eps,
                pooled,
            })
        })?;
        let mean = |index: usize| -> Result<Tensor> {
            let shape = pooled.shape();
            pooled.narrow(0, index, 1)?.reshape(&shape[1..])
        };

        let scores = crate::ops::made(|out| {
            call::<VsaScores>(VsaScoresArgs {
                pooled_query: &mean(0)?,
                pooled_key: &mean(1)?,
                out,
            })
        })?;
        let mut indices = Tensor::unbound();
        let mut counts = Tensor::unbound();
        call::<VsaSelectTiles>(VsaSelectTilesArgs {
            scores: &scores,
            sizes,
            segments,
            keep,
            query_offset: 0,
            indices: &mut indices,
            counts: &mut counts,
        })?;

        let mut fine = crate::ops::made(|out| {
            call::<SparseAttention>(SparseAttentionArgs {
                query: &query,
                key: &key,
                value: &value,
                indices: &indices,
                counts: &counts,
                sizes,
                tile_rows: rows,
                max_keys,
                dtype,
                out,
            })
        })?;
        drop((query, key, indices, counts));

        call::<VsaZeroPadding>(VsaZeroPaddingArgs {
            values: &mut fine,
            sizes,
            tile_rows: rows,
        })?;
        let compressed = crate::ops::made(|out| {
            call::<VsaCompressPooled>(VsaCompressPooledArgs {
                scores: &scores,
                values: &mean(2)?,
                sizes,
                max_tiles,
                dtype,
                out,
            })
        })?;
        drop(value);

        Ok((fine.flatten_from(1)?, compressed))
    }

    /// `fine + gate · compressed`, each row reading its tile's compression:
    /// `[rows, heads · head_dim]`.
    pub fn add_gated(&self, fine: Tensor, compressed: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let mut fine = self.headed(&fine)?;

        call::<VsaAddGatedTiles>(VsaAddGatedTilesArgs {
            fine: &mut fine,
            compressed,
            gate: &self.headed(gate)?,
            tile_rows: self.tiles.rows,
        })?;

        fine.flatten_from(1)
    }
}
