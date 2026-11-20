//! The n-gram hash embedding and the layer that gates it into the residual streams.
//!
//! [`NgramEmbedding`] (vLLM's `Qwen4ExpNgramEmbedding`) hashes each token with the `n − 1` before
//! it (`n` the checkpoint's `ngram_size`) into rows of one large table, `p_k` being the id `k`
//! before the token `t0`:
//!
//! ```text
//! p_k' = eos when p_j' = eos for some j < k, else p_k     an n-gram stops at an end of text
//! mix_1 = t0 · m0;   mix_k = mix_{k-1} xor (p_{k-1}' · m_{k-1})        64-bit, wrapping
//! id_h = (mix_k mod P_h) + O_h     for the heads h of n-gram length k, 2 ≤ k ≤ n
//!                                                                      mod is non-negative
//! e    = [table[id_0] | table[id_1] | …] · weight_scale
//! ```
//!
//! The table is E4M3 with one scale: a row is read as its E4M3 values, exactly, in the
//! activations' type, and multiplied by the scale, the product rounded once.
//!
//! [`PleLayer`] (vLLM's `Qwen4ExpPLELayer`) projects the embedding to a key per stream and one
//! value, gates the value by how each stream's key agrees with the stream, and adds the gated
//! value and a dilated causal convolution of it:
//!
//! ```text
//! key   = e · key_projᵀ      [tokens, C, H]          value = e · value_projᵀ   [tokens, H]
//! kn_c  = gemma(key_c; norm_key_c)                   qn_c  = gemma(S_c; norm_query_c)
//! d_c   = (Σ_j kn_c[j] · qn_c[j]) / √H
//! g_c   = sigmoid(sign(d_c) · √max(|d_c|, 1e-6))
//! gv_c  = g_c · value                                gvn_c = gemma(gv_c; norm_conv_c)
//! conv  = Σ_k w[·, k] · gvn[t − (K − 1 − k) · dilation]         over the request's tokens
//! out   = gv + silu(conv)
//! ```
//!
//! with `gemma(x; w) = x · rsqrt(mean(x²) + eps) · (1 + w)`. Every named value is rounded once
//! into the activations' type, and so are the products `kn · qn` before they are summed, the
//! sum, `d`, the square root and `silu(conv)`.
//!
//! Over a tensor split a rank holds `parts / ranks` consecutive shards of the table, so every
//! table row is on one rank: each rank reads the rows it holds, zeros the others, and the group
//! sums the ranks' rows. Everything else is replicated.

use layers::nn::Linear;
use layers::ops::{CausalConv1d, CausalConv1dArgs, binary, unary};
use layers::prelude::*;

use crate::attention::norm;
use crate::config::TextConfig;
use crate::step::int;

/// The value of an E4M3 byte (one sign bit, four exponent bits of bias 7, three mantissa bits;
/// `S.1111.111` is not a number).
fn e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from((byte >> 3) & 0x0f), f32::from(byte & 0x07));

    match exponent {
        0 => sign * mantissa / 8.0 * 2f32.powi(-6),
        15 if mantissa == 7.0 => f32::NAN,
        _ => sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    }
}

/// The n-gram hash embedding of one PLE layer.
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
    /// The embedding at `weights` (`<layer>.ple.ple_embedding`), at `split`'s rank of the
    /// tensor group: the three hash tables, the shards `ngram_embedding.shard_<i>.weight` the
    /// rank holds read as one tensor, and the table's `weight_scale`.
    ///
    /// # Errors
    ///
    /// A split that does not divide the shards, or a tensor the checkpoint lacks.
    pub fn new(config: &TextConfig, weights: Weights<'_>, split: Split) -> Result<Self> {
        let (heads, head_dim) = config.ngram_heads();
        let table = weights.at("ngram_embedding");
        let (parts, ranks) = (config.split_ngram_parts, split.parts as usize);
        if !parts.is_multiple_of(ranks) {
            return Err(Error::new(format!(
                "a tensor split of {ranks} does not hold whole shards of {parts}"
            )));
        }

        // The rank's shards in order, fused into its rows of the table.
        let held = parts / ranks;
        let first_part = split.index as usize * held;
        let shards: Vec<_> = (first_part..first_part + held)
            .map(|part| table.at(format!("shard_{part}")).at("weight").with_dtype(DType::Fp8))
            .collect();
        let parts: Vec<_> = shards
            .iter()
            .map(|shard| (shard.clone(), &[][..]))
            .collect();
        let ngram_shape = match weights.format().as_str() {
            "dummy" => vec![held * 64, head_dim],
            _ => Vec::new(),
        };
        let ngram_embedding = Weights::concat(&ngram_shape, &parts)?;
        let shard_rows = ngram_embedding.len() / held;

        let weight_scale = table.at("weight_scale").tensor(&[1], Parallel::None)?;
        // Every byte's value in the scale's type: each is exact in BF16, whose bits are an
        // FP32's leading half.
        let values: Vec<f32> = (0..=u8::MAX).map(e4m3).collect();
        let values = match weight_scale.dtype() {
            DType::F32 => weight_scale.constant(&values, &[256])?,
            DType::Bf16 => {
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                Tensor::from_bytes(&bytes, &[256], DType::Bf16)?.to_device(&weight_scale)?
            }
            other => {
                return Err(Error::new(format!(
                    "an n-gram table's scale of {other:?}, BF16 or FP32 expected"
                )));
            }
        };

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

    /// The table rows each token reads: `[tokens, heads]` I64, for `context`, `[tokens,
    /// ngram_size]` U32 token ids: the `ngram_size − 1` ids before the token, oldest first, then
    /// its own.
    pub fn ids(&self, context: &Tensor) -> Result<Tensor> {
        use binary::{ADD, EQ, LT, MUL, REMAINDER, XOR};

        let (tokens, order) = (context.len(), context.width());
        let wide = context.to_dtype(DType::I64)?;
        let token = |column: usize| wide.narrow(1, column, 1);
        let multiplier = |position: usize| self.layer_multipliers.narrow(0, position, 1);
        let eos = int(self.eos, &wide)?;

        // Each n-gram length's hash, the bigram's first: the token's own term, then the ids
        // before it from the newest, each mixed into every longer n-gram. An n-gram stops at an
        // end of text: every id before one counts as one. Wrapping 64-bit products: a multiplier
        // is small enough that none overflows.
        let per = [tokens, self.heads_per_ngram];
        let mut mixed = token(order - 1)?.binary(&multiplier(0)?, MUL)?;
        let mut ended: Option<Tensor> = None;
        let mut hashes = Vec::with_capacity(order - 1);
        for shift in 1..order {
            let mut candidate = token(order - 1 - shift)?;
            if let Some(ended) = &ended {
                candidate = ended.where_cond(&eos.broadcast_as(&[tokens, 1])?, &candidate)?;
            }
            // An id past an end of text is one itself, so the ids before this one have ended
            // exactly when it is one.
            ended = Some(candidate.binary(&eos, EQ)?);

            mixed = mixed.binary(&candidate.binary(&multiplier(shift)?, MUL)?, XOR)?;
            hashes.push(mixed.broadcast_as(&per)?);
        }
        let hashes = concat(&hashes.iter().collect::<Vec<_>>(), 1)?;

        // The remainder of a table partition is non-negative, as `torch.remainder`'s is.
        let heads = self.ngram_heads_vocab_sizes.len();
        let sizes = self.ngram_heads_vocab_sizes.reshape(&[1, heads])?;
        let remainders = hashes.binary(&sizes, REMAINDER)?;
        let remainders = remainders
            .scalar(LT, 0.0)?
            .where_cond(&remainders.binary(&sizes, ADD)?, &remainders)?;

        remainders.binary(&self.ngram_heads_offsets.reshape(&[1, heads])?, ADD)
    }

    /// The embedding of `context` ([`Self::ids`]): `[tokens, heads · head_dim]` in the
    /// activations' type, the head rows side by side, summed over the tensor group.
    pub fn forward(&self, context: &Tensor) -> Result<Tensor> {
        use binary::{GE, LT, MAXIMUM, MINIMUM, MUL, SUB};

        let ids = self.ids(context)?;
        let (tokens, heads) = (ids.len(), ids.width());
        let rows = self.ngram_embedding.len() as i64;
        let dtype = self.weight_scale.dtype();

        // The rows of this rank's table the ids name, clamped to it: a row another rank holds
        // reads the nearest row this rank holds, and is zeroed.
        let local = ids
            .reshape(&[tokens * heads])?
            .binary(&int(self.first, &ids)?, SUB)?;
        let owned = local
            .scalar(GE, 0.0)?
            .binary(&local.binary(&int(rows, &local)?, LT)?, MUL)?;
        let index = local
            .scalar(MAXIMUM, 0.0)?
            .binary(&int(rows - 1, &local)?, MINIMUM)?
            .to_dtype(DType::U32)?;

        // The E4M3 rows move as bytes; each byte's value is exact in the activations' type.
        let bytes = self
            .ngram_embedding
            .take(&index, 0)?
            .view_as(DType::U8)?
            .to_dtype(DType::U32)?;
        let values = self
            .values
            .take(&bytes.reshape(&[tokens * heads * self.head_dim])?, 0)?
            .reshape(&[tokens * heads, self.head_dim])?;

        let scaled = values
            .to_dtype(DType::F32)?
            .binary(&self.weight_scale.to_dtype(DType::F32)?, MUL)?
            .to_dtype(dtype)?;
        if !self.sharded {
            return scaled.reshape(&[tokens, heads * self.head_dim]);
        }

        let shape = [tokens * heads, self.head_dim];
        let mut held = owned
            .reshape(&[tokens * heads, 1])?
            .broadcast_as(&shape)?
            .where_cond(&scaled, &scaled.zeros_on(&shape, dtype)?)?
            .reshape(&[tokens, heads * self.head_dim])?
            .contiguous()?;
        collective::all_reduce(Axis::Tensor, &mut held)?;
        Ok(held)
    }
}

/// The layer that adds the n-gram embedding into the residual streams.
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
    /// `[1]` FP32: `√H`, which the agreement of a key and a stream is divided by.
    root_hidden: Tensor,
    hidden: usize,
    streams: usize,
    eps: f32,
    /// Inputs between consecutive taps: the n-gram size.
    dilation: usize,
}

impl PleLayer {
    /// The layer at `weights` (`<layer>.ple`), at `split`'s rank of the tensor group: its
    /// `ple_embedding`, `key_proj` and `value_proj`, the three norms and the depthwise
    /// `conv1d.weight` of `[C · H, 1, taps]`. Everything but the table is replicated.
    pub fn new(config: &TextConfig, weights: Weights<'_>, split: Split) -> Result<Self> {
        let (hidden, streams) = (config.hidden_size, config.hc_count);
        let width = hidden * streams;
        let gain = |module: &str| {
            weights
                .at(module)
                .at("weight")
                .tensor(&[width], Parallel::None)
        };
        let key_proj = Weights::concat(
            &[width + hidden, config.ple_embed_dim],
            &[
                (weights.at("key_proj").at("weight"), &[]),
                (weights.at("value_proj").at("weight"), &[]),
            ],
        )?;
        let conv1d = weights
            .at("conv1d")
            .at("weight")
            .tensor(&[width, 1, config.ple_conv_kernel_size], Parallel::None)?
            .reshape(&[width, config.ple_conv_kernel_size])?;

        Ok(Self {
            ple_embedding: NgramEmbedding::new(config, weights.at("ple_embedding"), split)?,
            key_proj: Linear::from_weight(key_proj, Parallel::None),
            norm_key: gain("norm_key")?,
            norm_query: gain("norm_query")?,
            norm_conv: gain("norm_conv")?,
            root_hidden: conv1d.constant(&[(hidden as f32).sqrt()], &[1])?,
            conv1d,
            hidden,
            streams,
            eps: config.rms_norm_eps,
            dilation: config.ngram_size,
        })
    }

    /// What the layer adds to `streams`, `[tokens, C · H]` with nothing pending on them:
    /// `[tokens, C · H]` in their element type. `context` is each token's n-gram context; the
    /// convolution continues from layer `layer` of `windows` and advances it in place.
    pub fn forward(
        &self,
        streams: &Tensor,
        context: &Tensor,
        windows: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        use binary::{ADD, DIV, MAXIMUM, MUL};

        let tokens = streams.len();
        let (count, hidden) = (self.streams, self.hidden);
        let width = count * hidden;
        let dtype = streams.dtype();
        // A value in FP32 after its one rounding into the activations' type.
        let rounded = |x: Tensor| -> Result<Tensor> { x.to_dtype(dtype)?.to_dtype(DType::F32) };
        let per_stream = [tokens * count, hidden];

        let embedded = self.ple_embedding.forward(context)?;
        let projected = self.key_proj.forward(&embedded)?;
        drop(embedded);
        let key = projected.narrow(1, 0, width)?.contiguous()?;
        let value = projected.narrow(1, width, hidden)?;

        // How each stream's key agrees with the stream.
        let key = norm(&key.reshape(&per_stream)?, &self.norm_key, self.eps)?;
        let query = norm(&streams.reshape(&per_stream)?, &self.norm_query, self.eps)?;
        let products = rounded(
            key.to_dtype(DType::F32)?
                .binary(&query.to_dtype(DType::F32)?, MUL)?,
        )?;
        drop((key, query));
        let agreement = rounded(products.sum(1)?.reshape(&[tokens * count, 1])?)?;
        let scaled = rounded(agreement.binary(&self.root_hidden, DIV)?)?;
        let magnitude = rounded(
            scaled
                .unary(unary::ABS)?
                .scalar(MAXIMUM, 1e-6)?
                .unary(unary::SQRT)?,
        )?;
        let gate = rounded(
            scaled
                .unary(unary::SIGN)?
                .binary(&magnitude, MUL)?
                .unary(unary::SIGMOID)?,
        )?;

        // The gated value of every stream, and its normalization the convolution reads.
        let gated = gate
            .reshape(&[tokens, count, 1])?
            .binary(
                &value.to_dtype(DType::F32)?.reshape(&[tokens, 1, hidden])?,
                MUL,
            )?
            .to_dtype(dtype)?;
        let normalized = norm(&gated.reshape(&per_stream)?, &self.norm_conv, self.eps)?;
        drop((value, projected));

        let (past, present) = windows.split();
        let mut convolved = Tensor::temporary(&[tokens, width], dtype);
        call::<CausalConv1d>(CausalConv1dArgs {
            x: &normalized.reshape(&[tokens, width])?,
            weight: &self.conv1d,
            silu: false,
            dilation: self.dilation,
            past,
            present,
            layer,
            out: &mut convolved,
        })?;
        let activated = rounded(convolved.to_dtype(DType::F32)?.unary(unary::SILU)?)?;

        gated
            .reshape(&[tokens, width])?
            .to_dtype(DType::F32)?
            .binary(&activated, ADD)?
            .to_dtype(dtype)
    }
}
