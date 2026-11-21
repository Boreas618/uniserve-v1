//! Diffusion transformer layers with explicit weight shape declarations.

use evoserve::Result;
use evoserve::abi;
use evoserve::checkpoint::Weights;
use evoserve::compute::collective;
use evoserve::kernel::call;
use evoserve::mesh::{Axis, Parallel, Split};
use evoserve::tensor::{DType, Tensor};

use super::layers::{Linear, Partial, RmsNorm, RowLinear};
use crate::quantization::Quantization;
use crate::ops::{
    ActAndMul, ActAndMulArgs, DenseAttentionVarlen, DenseAttentionVarlenArgs, ModulatedRmsNorm,
    ModulatedRmsNormArgs, ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs, Silu, SiluArgs,
    SparseAttention, SparseAttentionArgs, TensorExt, VsaAddGatedTiles, VsaAddGatedTilesArgs,
    VsaComposeGatedRows, VsaComposeGatedRowsArgs, VsaCompressPooled, VsaCompressPooledArgs,
    VsaPrepareTiles, VsaPrepareTilesArgs, VsaScores, VsaScoresArgs, VsaSelectTiles,
    VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs, activation, made,
};

/// `x · sigmoid(x)`.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    made(|out| call::<Silu>(SiluArgs { x, out }))
}

fn vector(table: &Tensor, width: usize, index: usize) -> Result<Tensor> {
    table.narrow(1, index * width, width)
}

/// Packed SwiGLU feed-forward network (`net.0.proj`, `net.2`).
pub struct FeedForward {
    inputs: Inputs,
    down: RowLinear,
    stepwise: bool,
}

enum Inputs {
    Packed(Linear),
    Split { value: Linear, gate: Linear },
}

impl FeedForward {
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        (hidden, intermediate): (usize, usize),
        stepwise: bool,
    ) -> Result<Self> {
        Self::split(weights, quantization, (hidden, intermediate), stepwise, Split::WHOLE)
    }

    pub fn split(
        weights: Weights<'_>,
        quantization: &Quantization,
        (hidden, intermediate): (usize, usize),
        stepwise: bool,
        tensor: Split,
    ) -> Result<Self> {
        let packed = weights.at("net.0.proj");
        let inputs = match tensor.parts {
            1 => Inputs::Packed(Linear::new(
                packed,
                quantization,
                hidden,
                2 * intermediate,
                Parallel::None,
            )?),
            parts => {
                let block = |index: u32| {
                    Linear::new(
                        packed.clone(),
                        quantization,
                        hidden,
                        2 * intermediate,
                        Parallel::Column(Split {
                            parts: 2 * parts,
                            index,
                        }),
                    )
                };
                Inputs::Split {
                    value: block(tensor.index)?,
                    gate: block(parts + tensor.index)?,
                }
            }
        };
        Ok(Self {
            inputs,
            down: RowLinear::new(weights.at("net.2"), quantization, intermediate, hidden, tensor)?,
            stepwise,
        })
    }

    /// The network's output over `x`: this rank's addend of the down projection's sum over the
    /// tensor axis.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let gated = match &self.inputs {
            Inputs::Packed(packed) => {
                let packed = packed.forward(x)?;
                let axis = packed.shape().len() - 1;
                let width = packed.width() / 2;
                let value = packed.narrow(axis, 0, width)?;
                let gate = packed.narrow(axis, width, width)?;

                self.gated(&gate, &value)?
            }
            Inputs::Split { value, gate } => {
                let (value, gate) = (value.forward(x)?, gate.forward(x)?);
                self.gated(&gate, &value)?
            }
        };

        self.down.forward(&gated)
    }

    fn gated(&self, gate: &Tensor, value: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<ActAndMul>(ActAndMulArgs {
                gate,
                value,
                activation: activation::SILU,
                stepwise: usize::from(self.stepwise),
                out,
            })
        })
    }
}

/// Bidirectional self-attention over variable-length sequences.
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
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        (heads, head_dim): (usize, usize),
        eps: f32,
    ) -> Result<Self> {
        let inner = heads * head_dim;
        let projection = |name: &str, (input, output): (usize, usize)| {
            Linear::new(weights.at(name), quantization, input, output, Parallel::None)
        };
        Ok(Self {
            query: projection("to_q", (hidden, inner))?,
            key: projection("to_k", (hidden, inner))?,
            value: projection("to_v", (hidden, inner))?,
            output: projection("to_out.0", (inner, hidden))?,
            query_norm: RmsNorm::new(weights.at("norm_q"), head_dim, eps)?,
            key_norm: RmsNorm::new(weights.at("norm_k"), head_dim, eps)?,
            heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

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

        let attended = made(|out| {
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

/// Timestep embedding: `linear_2(silu(linear_1(sinusoid)))`.
pub struct TimestepEmbedding {
    first: Linear,
    second: Linear,
}

impl TimestepEmbedding {
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        (input, hidden, output): (usize, usize, usize),
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            first: Linear::biased(
                weights.at("linear_1").with_dtype(dtype),
                quantization,
                input,
                hidden,
                Parallel::None,
            )?,
            second: Linear::biased(
                weights.at("linear_2").with_dtype(dtype),
                quantization,
                hidden,
                output,
                Parallel::None,
            )?,
        })
    }

    pub fn forward(&self, sinusoid: &Tensor) -> Result<Tensor> {
        let hidden = self.first.forward(sinusoid)?;
        self.second.forward(&silu(&hidden)?)
    }
}

fn modulated(
    x: &Tensor,
    weight: &Tensor,
    (shift, scale): (&Tensor, &Tensor),
    rows: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    made(|out| {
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

/// Adaptive-layer-norm transformer block around attention.
pub struct AdaLnBlock {
    norm1: Tensor,
    norm2: Tensor,
    eps: f32,
    width: usize,
    ff: FeedForward,
}

impl AdaLnBlock {
    pub const VECTORS: usize = 6;

    pub fn new(weights: &Weights<'_>, width: usize, eps: f32, ff: FeedForward) -> Result<Self> {
        Ok(Self {
            norm1: weights
                .at("norm1")
                .at("weight")
                .tensor(&[width], Parallel::None)?,
            norm2: weights
                .at("norm2")
                .at("weight")
                .tensor(&[width], Parallel::None)?,
            eps,
            width,
            ff,
        })
    }

    pub fn dtype(&self) -> DType {
        self.norm1.dtype()
    }

    pub fn attention_input(
        &self,
        table: &Tensor,
        rows: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let (shift, scale) = (vector(table, self.width, 0)?, vector(table, self.width, 1)?);

        modulated(hidden, &self.norm1, (&shift, &scale), rows, self.eps)
    }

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

        let projected = self.ff.forward(&normalized)?.reduce()?;
        drop(normalized);
        let gate = stage(5)?.contiguous()?.take(rows, 0)?;
        let gated = gate.broadcast_mul(&projected)?;
        residual.broadcast_add(&gated)
    }
}

/// Final modulated norm of an adaptive-layer-norm transformer.
pub struct AdaLnOut {
    weight: Tensor,
    eps: f32,
    width: usize,
}

impl AdaLnOut {
    pub fn new(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[width], Parallel::None)?,
            eps,
            width,
        })
    }

    pub fn forward(&self, table: &Tensor, rows: &Tensor, hidden: &Tensor) -> Result<Tensor> {
        let (shift, scale) = (vector(table, self.width, 0)?, vector(table, self.width, 1)?);

        modulated(hidden, &self.weight, (&shift, &scale), rows, self.eps)
    }
}

/// Tile dimensions of video sparse attention.
#[derive(Clone, Copy, Debug)]
pub struct Tiles {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rotated: usize,
}

/// Video sparse attention (VSA).
pub struct VsaAttention {
    query_gain: Tensor,
    key_gain: Tensor,
    eps: f32,
    tiles: Tiles,
    output: DType,
}

impl VsaAttention {
    pub fn new(weights: &Weights<'_>, tiles: Tiles, eps: f32, output: DType) -> Result<Self> {
        Ok(Self {
            query_gain: weights
                .at("norm_q")
                .at("weight")
                .tensor(&[tiles.head_dim], Parallel::None)?,
            key_gain: weights
                .at("norm_k")
                .at("weight")
                .tensor(&[tiles.head_dim], Parallel::None)?,
            eps,
            tiles,
            output,
        })
    }

    pub fn tile_rows(&self) -> usize {
        self.tiles.rows
    }

    fn headed(&self, rows: &Tensor) -> Result<Tensor> {
        rows.reshape(&[rows.len(), self.tiles.heads, self.tiles.head_dim])
    }

    pub fn attend(
        &self,
        (query, key, value): (Tensor, Tensor, Tensor),
        (cos, sin): (&Tensor, &Tensor),
        (sizes, segments, keep): (&Tensor, &Tensor, &Tensor),
        max_keys: usize,
    ) -> Result<(Tensor, Tensor)> {
        let Tiles { rows, rotated, .. } = self.tiles;
        let max_tiles = max_keys / rows;
        let dtype = abi::dtype_code(self.output) as usize;

        let mut query = self.headed(&query)?;
        let mut key = self.headed(&key)?;
        let mut value = self.headed(&value)?;
        let pooled = made(|pooled| {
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

        let scores = made(|out| {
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

        let mut fine = made(|out| {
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
        let compressed = made(|out| {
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

    pub fn attend_gathered(
        &self,
        (query, key, value): (Tensor, Tensor, Tensor),
        (cos, sin): (&Tensor, &Tensor),
        (sizes, segments, keep): (&Tensor, &Tensor, &Tensor),
        (first, ranks): (usize, usize),
        max_keys: usize,
    ) -> Result<(Tensor, Tensor)> {
        let Tiles { rows, rotated, .. } = self.tiles;
        let max_tiles = max_keys / rows;
        let dtype = abi::dtype_code(self.output) as usize;
        let own = query.len() / rows;
        let own_sizes = sizes.narrow(0, first, own)?;

        let mut query = self.headed(&query)?;
        let mut key = self.headed(&key)?;
        let mut value = self.headed(&value)?;
        let pooled = made(|pooled| {
            call::<VsaPrepareTiles>(VsaPrepareTilesArgs {
                query: &mut query,
                key: &mut key,
                value: &mut value,
                query_gain: &self.query_gain,
                key_gain: &self.key_gain,
                cos,
                sin,
                sizes: &own_sizes,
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

        let gathered = |part: &Tensor| -> Result<Tensor> {
            let mut whole = part.shape();
            whole[0] *= ranks;
            let mut gathered = Tensor::temporary(&whole, part.dtype());
            collective::all_gather(Axis::Gather, part, &mut gathered)?;
            Ok(gathered)
        };
        let (keys, values) = (gathered(&key)?, gathered(&value)?);
        let (pooled_keys, pooled_values) = (gathered(&mean(1)?)?, gathered(&mean(2)?)?);
        drop((key, value));

        let scores = made(|out| {
            call::<VsaScores>(VsaScoresArgs {
                pooled_query: &mean(0)?,
                pooled_key: &pooled_keys,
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
            query_offset: first,
            indices: &mut indices,
            counts: &mut counts,
        })?;

        let mut fine = made(|out| {
            call::<SparseAttention>(SparseAttentionArgs {
                query: &query,
                key: &keys,
                value: &values,
                indices: &indices,
                counts: &counts,
                sizes,
                tile_rows: rows,
                max_keys,
                dtype,
                out,
            })
        })?;
        drop((query, keys, values, indices, counts));

        call::<VsaZeroPadding>(VsaZeroPaddingArgs {
            values: &mut fine,
            sizes: &own_sizes,
            tile_rows: rows,
        })?;
        let compressed = made(|out| {
            call::<VsaCompressPooled>(VsaCompressPooledArgs {
                scores: &scores,
                values: &pooled_values,
                sizes,
                max_tiles,
                dtype,
                out,
            })
        })?;

        Ok((fine.flatten_from(1)?, compressed))
    }

    pub fn compose(
        &self,
        fine: &Tensor,
        compressed: &Tensor,
        gate: &Tensor,
        rows: std::ops::Range<usize>,
        members: usize,
    ) -> Result<Tensor> {
        made(|out| {
            call::<VsaComposeGatedRows>(VsaComposeGatedRowsArgs {
                fine: &self.headed(fine)?,
                compressed,
                gate: &self.headed(gate)?,
                tile_rows: self.tiles.rows,
                first: rows.start,
                count: rows.len(),
                members,
                out,
            })
        })
    }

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
