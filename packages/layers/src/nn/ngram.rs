//! Shared n-gram token history, chunked table loading, E4M3 decoding, and PLE n-gram layers.
//!
//! The pieces of hash-based n-gram memories (Engram's, PLE's):
//! - [`token_history`] reads each row's preceding token ids the base lends the step;
//! - [`chunked_rows`] loads row slices from huge tables stored across `<name>.<k>` row chunks;
//! - [`e4m3_to_f32`] / [`e4m3_lut`] decode E4M3 table bytes into exact BF16/FP32 values;
//! - [`NgramEmbedding`] and [`PleLayer`] implement hash-based E4M3 n-gram lookup, per-stream
//!   signed-sqrt agreement gating, and dilated causal convolution over `layers` operators.

use std::ops::Range;

use evoserve::checkpoint::{Selection, Weights};
use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::context::Context;
use evoserve::kernel::call;
use evoserve::mesh::{Axis, Parallel, Split};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, base};

use super::layers::Linear;
use crate::ops::{CausalConv1d, CausalConv1dArgs, TensorExt, concat};

const PLE_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("ple_build.py", "ngram/ple_build.py"),
        evoserve::kernel_file!("ple.cu", "ngram/ple.cu"),
    ],
    module: "ple_build",
};

/// One run of rows of a stored tensor, as a [`Selection`] of one axis lists it.
type RowRun<'a> = [(usize, &'a [Range<usize>]); 1];

/// The step's `[tokens, width]` U32 token ids before each row, the oldest first, positions
/// before a sequence's start holding `fill`: the history the base keeps for the model's
/// declaration and lends the step (`base::token_history`).
pub fn token_history(width: usize, fill: usize) -> Result<Tensor> {
    Ok(Tensor::from_handle_raw(base::token_history(width, fill)?))
}

/// Each token's n-gram context, `[tokens, width + 1]` U32: the `width` ids before it, oldest
/// first, then its own, from `ids` (`[tokens]` U32), per-entry history `before`
/// (`[entries, width]` U32), and each token's `entry` (`[tokens]` U32) and `index`
/// (`[tokens]` I32).
pub fn ngram_context(
    ids: &Tensor,
    before: &Tensor,
    entry: &Tensor,
    index: &Tensor,
) -> Result<Tensor> {
    let (tokens, width) = (ids.len(), before.width());
    let ids = ids.contiguous()?;
    let before = before.contiguous()?;
    let entry = entry.contiguous()?;
    let index = index.contiguous()?;
    let mut out = Tensor::temporary(&[tokens, width + 1], DType::U32);
    if tokens > 0 {
        let module = compute::module(
            PLE_CUDA,
            &[("KERNEL", Value::Text("evoserve_ngram_context"))],
        )?;
        compute::launch(
            &module,
            Grid::linear(tokens.div_ceil(128)),
            &mut [
                Arg::Read(&ids),
                Arg::Read(&before),
                Arg::Read(&entry),
                Arg::Read(&index),
                Arg::Write(&mut out),
                Arg::from(tokens),
                Arg::from(width),
            ],
        )?;
    }
    Ok(out)
}

/// Loads rows `held` of a `[rows, width]` table stored either whole at `weights` (when
/// `rows <= chunk_rows`) or as row chunks `<name>.<k>` of `chunk_rows` rows.
pub fn chunked_rows(
    weights: &Weights<'_>,
    rows: usize,
    width: usize,
    held: &Range<usize>,
    chunk_rows: usize,
) -> Result<Tensor> {
    if rows <= chunk_rows {
        return weights.select(&[held.len(), width], &[(0, std::slice::from_ref(held))]);
    }

    let runs: Vec<(usize, Range<usize>)> = (held.start / chunk_rows..held.end.div_ceil(chunk_rows))
        .map(|chunk| {
            let start = chunk * chunk_rows;
            let run = held.start.max(start) - start..held.end.min(start + chunk_rows) - start;
            (chunk, run)
        })
        .collect();
    let selections: Vec<RowRun<'_>> = runs
        .iter()
        .map(|(_, run)| [(0, std::slice::from_ref(run))])
        .collect();
    let parts: Vec<(Weights<'_>, Selection<'_>)> = runs
        .iter()
        .zip(&selections)
        .map(|((chunk, _), selection)| (weights.at(chunk), selection.as_slice()))
        .collect();

    Weights::concat(&[held.len(), width], &parts)
}

/// The value of an E4M3 byte (one sign bit, four exponent bits of bias 7, three mantissa bits;
/// `S.1111.111` is NaN).
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from((byte >> 3) & 0x0f), f32::from(byte & 0x07));

    match exponent {
        0 => sign * mantissa / 8.0 * 2f32.powi(-6),
        15 if mantissa == 7.0 => f32::NAN,
        _ => sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    }
}

/// A `[256]` lookup table of every E4M3 byte's exact value in `like`'s element type (`F32` or
/// `Bf16`) on `like`'s device.
pub fn e4m3_lut(like: &Tensor) -> Result<Tensor> {
    let values: Vec<f32> = (0..=u8::MAX).map(e4m3_to_f32).collect();
    match like.dtype() {
        DType::F32 => like.constant(&values, &[256]),
        DType::Bf16 => {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            Tensor::from_bytes(&bytes, &[256], DType::Bf16)?.to_device(like)
        }
        other => Err(Error::new(format!(
            "an n-gram table's scale of {other:?}, BF16 or FP32 expected"
        ))),
    }
}

/// Exact integer scalar `[1]` in `like`'s element type when it is I64 or U32 and I32 otherwise,
/// filled on the device: a step's captured graph reads no host value for it.
fn scalar_int(value: i64, like: &Tensor) -> Result<Tensor> {
    let dtype = match like.dtype() {
        DType::I64 => DType::I64,
        DType::U32 => DType::U32,
        _ => DType::I32,
    };
    like.full(&[1], dtype, value)
}

/// Configuration of a hash-based sharded E4M3 [`NgramEmbedding`] table.
#[derive(Clone, Copy, Debug)]
pub struct NgramConfig {
    /// Longest n-gram hashed (tokens `t - ngram_size + 1 ..= t`).
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order `2..=ngram_size`.
    pub heads_per_ngram: usize,
    /// Concatenated embedding width across all heads (`(ngram_size - 1) * heads_per_ngram * head_dim`).
    pub embed_dim: usize,
    /// Number of checkpoint shards storing `ngram_embedding.shard_<i>.weight`.
    pub split_parts: usize,
    /// End-of-text token id that terminates n-gram context spans.
    pub eos_token_id: u32,
}

impl NgramConfig {
    /// Total hash heads and feature width per head `(heads, head_dim)`.
    pub const fn heads(&self) -> (usize, usize) {
        let heads = (self.ngram_size - 1) * self.heads_per_ngram;
        (heads, self.embed_dim / heads)
    }
}

/// Configuration of a [`PleLayer`] gating an [`NgramEmbedding`] into hyper-connected streams.
#[derive(Clone, Copy, Debug)]
pub struct PleConfig {
    pub ngram: NgramConfig,
    pub hidden_size: usize,
    pub streams: usize,
    pub conv_kernel_size: usize,
    pub rms_norm_eps: f32,
}

/// Hash-based E4M3 n-gram embedding table sharded across tensor-parallel ranks.
///
/// ```text
/// p_k' = eos when p_j' = eos for some j < k, else p_k     an n-gram stops at an end of text
/// mix_1 = t0 · m0;   mix_k = mix_{k-1} xor (p_{k-1}' · m_{k-1})        64-bit, wrapping
/// id_h = (mix_k mod P_h) + O_h     for the heads h of n-gram length k, 2 ≤ k ≤ n
/// e    = [table[id_0] | table[id_1] | …] · weight_scale
/// ```
pub struct NgramEmbedding {
    /// `[ngram_size]` I64: the odd multipliers, the token's own first.
    layer_multipliers: Tensor,
    /// `[heads]` I64: each head's partition size, a prime.
    ngram_heads_vocab_sizes: Tensor,
    /// `[heads]` I64: the first table row of each head's partition.
    ngram_heads_offsets: Tensor,
    /// `[rows, head_dim]` E4M3: this rank's rows of the table, whole shards of the checkpoint
    /// read as one tensor.
    ngram_embedding: Tensor,
    /// The first table row this rank holds.
    first: i64,
    /// Whether the table is split over a tensor group, whose ranks sum their rows.
    sharded: bool,
    /// `[1]` in the activations' type: the table's one scale.
    weight_scale: Tensor,
    /// `[256]` in the scale's type: the value of each E4M3 byte.
    values: Tensor,
    /// The end-of-text token, which stops an n-gram.
    eos: i64,
    /// Heads of one n-gram length, and elements of one head's row.
    heads_per_ngram: usize,
    head_dim: usize,
}

impl NgramEmbedding {
    /// Loads the n-gram embedding at `weights` for `split`'s rank of the tensor group.
    pub fn new(config: &NgramConfig, weights: Weights<'_>, split: Split) -> Result<Self> {
        let (heads, head_dim) = config.heads();
        let table = weights.at("ngram_embedding");
        let (parts, ranks) = (config.split_parts, split.parts as usize);
        if !parts.is_multiple_of(ranks) {
            return Err(Error::new(format!(
                "a tensor split of {ranks} does not hold whole shards of {parts}"
            )));
        }

        // The rank's shards in order, fused into its rows of the table.
        let held = parts / ranks;
        let first_part = split.index as usize * held;
        let shards: Vec<_> = (first_part..first_part + held)
            .map(|part| {
                table
                    .at(format!("shard_{part}"))
                    .at("weight")
                    .with_dtype(DType::Fp8)
            })
            .collect();
        let parts: Vec<_> = shards
            .iter()
            .map(|shard| (shard.clone(), &[][..]))
            .collect();
        // The configuration states no shard's rows (each head's prime partition is a stored
        // tensor), so the read states no extents and takes the shards' own; a dummy load reads
        // no checkpoint and is given 64 rows a shard.
        let ngram_shape = match weights.format().as_str() {
            "dummy" => vec![held * 64, head_dim],
            _ => Vec::new(),
        };
        let ngram_embedding = Weights::concat(&ngram_shape, &parts)?;
        let shard_rows = ngram_embedding.len() / held;

        let weight_scale = table.at("weight_scale").tensor(&[1], Parallel::None)?;
        let values = e4m3_lut(&weight_scale)?;

        Ok(Self {
            layer_multipliers: weights
                .at("layer_multipliers")
                .with_dtype(DType::I64)
                .tensor(&[config.ngram_size], Parallel::None)?,
            ngram_heads_vocab_sizes: weights
                .at("ngram_heads_vocab_sizes")
                .with_dtype(DType::I64)
                .tensor(&[heads], Parallel::None)?,
            ngram_heads_offsets: weights
                .at("ngram_heads_offsets")
                .with_dtype(DType::I64)
                .tensor(&[heads], Parallel::None)?,
            ngram_embedding,
            first: (first_part * shard_rows) as i64,
            sharded: ranks > 1,
            weight_scale,
            values,
            eos: i64::from(config.eos_token_id),
            heads_per_ngram: config.heads_per_ngram,
            head_dim,
        })
    }

    /// Table row indices `[tokens, heads]` I64 for `context` (`[tokens, ngram_size]` U32).
    pub fn ids(&self, context: &Tensor) -> Result<Tensor> {
        use evoserve::primitives::Binary::{Add, BitwiseXor, Eq, Lt, Mul, Remainder};

        let (tokens, order) = (context.len(), context.width());
        let wide = context.to_dtype(DType::I64)?;
        let token = |column: usize| wide.narrow(1, column, 1);
        let multiplier = |position: usize| self.layer_multipliers.narrow(0, position, 1);
        let eos = scalar_int(self.eos, &wide)?;

        let per = [tokens, self.heads_per_ngram];
        let mut mixed = token(order - 1)?.binary(&multiplier(0)?, Mul)?;
        let mut ended: Option<Tensor> = None;
        let mut hashes = Vec::with_capacity(order - 1);
        for shift in 1..order {
            let mut candidate = token(order - 1 - shift)?;
            if let Some(ended) = &ended {
                candidate = ended.where_cond(&eos.broadcast_as(&[tokens, 1])?, &candidate)?;
            }
            ended = Some(candidate.binary(&eos, Eq)?);

            mixed = mixed.binary(&candidate.binary(&multiplier(shift)?, Mul)?, BitwiseXor)?;
            hashes.push(mixed.broadcast_as(&per)?);
        }
        let hashes = concat(&hashes.iter().collect::<Vec<_>>(), 1)?;

        // Non-negative remainder matching `torch.remainder`.
        let heads = self.ngram_heads_vocab_sizes.len();
        let sizes = self.ngram_heads_vocab_sizes.reshape(&[1, heads])?;
        let remainders = hashes.binary(&sizes, Remainder)?;
        let remainders = remainders
            .scalar(Lt, 0.0)?
            .where_cond(&remainders.binary(&sizes, Add)?, &remainders)?;

        remainders.binary(&self.ngram_heads_offsets.reshape(&[1, heads])?, Add)
    }

    /// Decoded and scaled n-gram embedding `[tokens, heads · head_dim]`, summed over the tensor
    /// group when sharded.
    pub fn forward(&self, context: &Tensor) -> Result<Tensor> {
        let (tokens, order) = (context.len(), context.width());
        let heads = self.ngram_heads_vocab_sizes.len();
        let rows = self.ngram_embedding.len() as i64;
        let dtype = self.weight_scale.dtype();
        let kernel = match dtype {
            DType::Bf16 => "evoserve_ngram_embed_bf16",
            DType::F32 => "evoserve_ngram_embed_f32",
            other => {
                return Err(Error::new(format!(
                    "ngram_embedding: unsupported scale dtype {other:?}, BF16 or FP32 expected"
                )));
            }
        };

        let context = context.contiguous()?;
        let table = self.ngram_embedding.view_as(DType::U8)?;
        let mut held = Tensor::temporary(&[tokens, heads * self.head_dim], dtype);
        if tokens > 0 && heads > 0 {
            let module = compute::module(PLE_CUDA, &[("KERNEL", Value::Text(kernel))])?;
            compute::launch(
                &module,
                Grid::new([tokens, heads, 1]),
                &mut [
                    Arg::Read(&context),
                    Arg::Read(&self.layer_multipliers),
                    Arg::Read(&self.ngram_heads_vocab_sizes),
                    Arg::Read(&self.ngram_heads_offsets),
                    Arg::Read(&table),
                    Arg::Read(&self.values),
                    Arg::Read(&self.weight_scale),
                    Arg::Write(&mut held),
                    Arg::from(tokens),
                    Arg::from(order),
                    Arg::from(self.heads_per_ngram),
                    Arg::from(heads),
                    Arg::from(self.head_dim),
                    Arg::from(self.first),
                    Arg::from(rows),
                    Arg::from(self.eos),
                    Arg::from(usize::from(self.sharded)),
                ],
            )?;
        }

        if self.sharded {
            crate::ops::call::<crate::ops::AllReduce>(crate::ops::AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut held,
            })?;
        }
        Ok(held)
    }
}

/// Per-layer n-gram embedding gate and dilated causal convolution injected into residual streams.
pub struct PleLayer {
    ple_embedding: NgramEmbedding,
    /// `[key_proj; value_proj]`: `[C · H + H, embed_dim]`, one product for both.
    key_proj: Linear,
    /// `[C · H]` each: the zero-centred gains of the three per-stream norms.
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// `[C · H, taps]`: each channel's taps of the dilated convolution, oldest input first.
    conv1d: Tensor,
    hidden: usize,
    streams: usize,
    eps: f32,
    /// Inputs between consecutive taps: the n-gram size.
    dilation: usize,
}

impl PleLayer {
    /// Loads a PLE layer at `weights` for `split`'s rank of the tensor group.
    pub fn new(config: &PleConfig, weights: Weights<'_>, split: Split) -> Result<Self> {
        let (hidden, streams) = (config.hidden_size, config.streams);
        let width = hidden * streams;
        let gain = |module: &str| {
            weights
                .at(module)
                .at("weight")
                .tensor(&[width], Parallel::None)
        };
        let key_proj = Weights::concat(
            &[width + hidden, config.ngram.embed_dim],
            &[
                (weights.at("key_proj").at("weight"), &[]),
                (weights.at("value_proj").at("weight"), &[]),
            ],
        )?;
        let conv1d = weights
            .at("conv1d")
            .at("weight")
            .tensor(&[width, 1, config.conv_kernel_size], Parallel::None)?
            .reshape(&[width, config.conv_kernel_size])?;

        Ok(Self {
            ple_embedding: NgramEmbedding::new(&config.ngram, weights.at("ple_embedding"), split)?,
            key_proj: Linear::from_weight(key_proj),
            norm_key: gain("norm_key")?,
            norm_query: gain("norm_query")?,
            norm_conv: gain("norm_conv")?,
            conv1d,
            hidden,
            streams,
            eps: config.rms_norm_eps,
            dilation: config.ngram.ngram_size,
        })
    }

    /// Computes the gated n-gram + dilated causal convolution residual delta `[tokens, C · H]`
    /// and advances `windows` at `layer` in place.
    pub fn forward(
        &self,
        streams: &Tensor,
        context: &Tensor,
        windows: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        self.forward_impl(streams, context, windows, layer, false)
    }

    /// Computes `streams + delta` (`[tokens, C · H]`, added in FP32 and rounded once into
    /// `streams`'s element type) and advances `windows` at `layer` in place.
    pub fn forward_add(
        &self,
        streams: &Tensor,
        context: &Tensor,
        windows: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        self.forward_impl(streams, context, windows, layer, true)
    }

    fn forward_impl(
        &self,
        streams: &Tensor,
        context: &Tensor,
        windows: &mut Context,
        layer: usize,
        add_streams: bool,
    ) -> Result<Tensor> {
        let tokens = streams.len();
        let (count, hidden) = (self.streams, self.hidden);
        let width = count * hidden;
        let dtype = streams.dtype();
        let (gate_kernel, post_kernel) = match dtype {
            DType::Bf16 => (
                "evoserve_ple_gate_pre_conv_bf16",
                "evoserve_ple_post_conv_add_bf16",
            ),
            DType::F32 => (
                "evoserve_ple_gate_pre_conv_f32",
                "evoserve_ple_post_conv_add_f32",
            ),
            other => {
                return Err(Error::new(format!(
                    "ple_layer: unsupported stream dtype {other:?}, BF16 or FP32 expected"
                )));
            }
        };

        let embedded = self.ple_embedding.forward(context)?;
        let projected = self.key_proj.forward(&embedded)?.contiguous()?;
        drop(embedded);
        let streams = streams.contiguous()?;

        let mut gated = Tensor::temporary(&[tokens, width], dtype);
        let mut normalized = Tensor::temporary(&[tokens, width], dtype);
        if tokens > 0 {
            let module = compute::module(PLE_CUDA, &[("KERNEL", Value::Text(gate_kernel))])?;
            compute::launch(
                &module,
                Grid::linear(tokens * count),
                &mut [
                    Arg::Read(&projected),
                    Arg::Read(&streams),
                    Arg::Read(&self.norm_key),
                    Arg::Read(&self.norm_query),
                    Arg::Read(&self.norm_conv),
                    Arg::Write(&mut gated),
                    Arg::Write(&mut normalized),
                    Arg::from(tokens),
                    Arg::from(count),
                    Arg::from(hidden),
                    Arg::from(self.eps),
                ],
            )?;
        }
        drop(projected);

        let (past, present) = windows.split();
        let mut convolved = Tensor::temporary(&[tokens, width], dtype);
        call::<CausalConv1d>(CausalConv1dArgs {
            x: &normalized,
            weight: &self.conv1d,
            silu: false,
            dilation: self.dilation,
            past,
            present,
            layer,
            out: &mut convolved,
        })?;
        drop(normalized);

        let elements = tokens * width;
        let mut out = Tensor::temporary(&[tokens, width], dtype);
        if elements > 0 {
            let module = compute::module(PLE_CUDA, &[("KERNEL", Value::Text(post_kernel))])?;
            compute::launch(
                &module,
                Grid::linear(elements.div_ceil(256)),
                &mut [
                    Arg::Read(&gated),
                    Arg::Read(&convolved),
                    Arg::Read(&streams),
                    Arg::Write(&mut out),
                    Arg::from(elements as i64),
                    Arg::from(usize::from(add_streams)),
                ],
            )?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_decodes_zero_unit_max_and_nan() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0); // exp=7, man=0 -> 2^0
        assert_eq!(e4m3_to_f32(0x7e), 448.0); // exp=15, man=6 -> 1.75 * 2^8
        assert!(e4m3_to_f32(0x7f).is_nan());
        assert_eq!(e4m3_to_f32(0xb8), -1.0);
    }
}
