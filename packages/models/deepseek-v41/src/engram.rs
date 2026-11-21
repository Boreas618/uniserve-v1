//! Engram: n-gram lookups written into the residual streams of a few layers (the reference's
//! `NgramHashState`, `ParallelEngramEmbedding` and `Engram`).
//!
//! ```text
//! hash_{n,k}(t) = (Π_n ids(t - n + 1 ..= t) folded by XOR) mod prime_{n,k} + start_{n,k}
//! e             = flatten(table[hash(t)])                              (ngram - 1) · heads rows
//! key_c, value  = wkv(e)                                               a key a stream, one value
//! gate_c        = sigmoid(signed √(h_c · q_c k_c · key_c · rstd(h_c) rstd(key_c) / √hidden))
//! h'_c          = h_c + gate_c · value
//! ```
//!
//! Reuses [`layers::nn::token_history`] and [`layers::nn::chunked_rows`] for step token history
//! retrieval and multi-chunk table loading while dispatching DeepSeek-V4.1's custom MXFP8 Engram
//! Triton kernels.

use layers::nn::{chunked_rows, token_history};
use layers::prelude::*;

use crate::config::Config;
use crate::kernels::{
    EngramGate, EngramGateArgs, EngramHash, EngramHashArgs, EngramLookup, EngramLookupArgs,
};
use crate::linear::BlockScaled;

/// The rows of a table the view stores in one tensor: a larger table is stored as row chunks
/// `<name>.<k>` of this many rows.
pub const CHUNK_ROWS: usize = 1 << 24;

/// The n-gram hashing every engram layer shares.
pub struct Hashing {
    /// `[vocabulary]` I32: each token's normalized id.
    map: Tensor,
    /// `[layers, ngram, 2]` U32: each layer's I64 multipliers, low word first.
    multipliers: Tensor,
    /// `[layers, ngram - 1, heads]` I32, and `[layers, (ngram - 1) · heads]` I32: each head's
    /// prime and the first row of its range.
    primes: Tensor,
    starts: Tensor,
    /// The token that stands for a position before the sequence.
    pad: usize,
    ngram: usize,
}

impl Hashing {
    /// The hashing the checkpoint's view states, for `config`'s engram layers.
    pub fn new(config: &Config, weights: &Weights<'_>) -> Result<Self> {
        let engram = weights.at("engram");
        let i32_w = engram.with_dtype(DType::I32);
        let u32_w = engram.with_dtype(DType::U32);
        let layers = config.engram_layer_ids.len();
        let ngram = config.engram_max_ngram_size;
        let heads = config.engram_n_heads;
        Ok(Self {
            map: i32_w
                .at("token_map")
                .tensor(&[config.vocab_size], Parallel::None)?,
            multipliers: u32_w
                .at("multipliers")
                .tensor(&[layers, ngram, 2], Parallel::None)?,
            primes: i32_w
                .at("primes")
                .tensor(&[layers, ngram - 1, heads], Parallel::None)?,
            starts: i32_w
                .at("offsets")
                .tensor(&[layers, (ngram - 1) * heads], Parallel::None)?,
            pad: config.engram_pad_token_id,
            ngram,
        })
    }

    /// The table rows of the step's tokens `ids`: `[tokens, layers, (ngram - 1) · heads]` I32,
    /// the ids before each request's first position of the step read from [`token_history`].
    pub fn hash(&self, ids: &Tensor, positions: &Tensor, offsets: &Tensor) -> Result<Tensor> {
        let history = token_history(self.ngram - 1, self.pad)?;

        let shape = self.starts.shape();
        let mut out = Tensor::temporary(&[ids.len(), shape[0], shape[1]], DType::I32);
        call::<EngramHash>(EngramHashArgs {
            ids,
            positions,
            offsets,
            history: &history,
            map: &self.map,
            multipliers: &self.multipliers,
            primes: &self.primes,
            starts: &self.starts,
            out: &mut out,
        })?;
        Ok(out)
    }
}

/// One engram layer on one rank.
pub struct Engram {
    /// `[rows, head_dim]` E4M3 and `[rows, head_dim / 32]` E8M0: this rank's rows of the
    /// table, from row `first`.
    table: Tensor,
    scale: Tensor,
    first: usize,
    /// `[(hc + 1) · hidden, (ngram - 1) · heads · head_dim]` E4M3: each stream's key, then the
    /// value.
    wkv: BlockScaled,
    /// `[hc, hidden]` BF16.
    q_weight: Tensor,
    k_weight: Tensor,
    /// The layer's index among the engram layers, its column of the hashes.
    index: usize,
    eps: f32,
    reduces: bool,
}

impl Engram {
    /// The engram at `weights` (`layers.<layer>.engram`) of the `index`-th engram layer, at
    /// the rank `mesh` places.
    pub fn new(
        config: &Config,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        index: usize,
    ) -> Result<Self> {
        let rows = config.engram_num_embeddings[index];
        let split = mesh.tensor;
        let held = split.range(rows);
        let embed = weights.at("embed");
        let head_dim = config.engram_head_dim;
        let wkv_in = (config.engram_max_ngram_size - 1) * config.engram_n_heads * head_dim;
        let wkv_out = (config.hc_mult + 1) * config.hidden_size;

        Ok(Self {
            table: chunked_rows(
                &embed.with_dtype(DType::Fp8).at("weight"),
                rows,
                head_dim,
                &held,
                CHUNK_ROWS,
            )?,
            scale: embed.with_dtype(DType::U8).at("scale").select(
                &[held.len(), head_dim / 32],
                &[(0, std::slice::from_ref(&held))],
            )?,
            first: held.start,
            wkv: BlockScaled::new(
                weights.with_dtype(DType::Fp8).at("wkv"),
                wkv_in,
                wkv_out,
                Parallel::None,
            )?,
            q_weight: weights
                .at("q_weight")
                .tensor(&[config.hc_mult, config.hidden_size], Parallel::None)?,
            k_weight: weights
                .at("k_weight")
                .tensor(&[config.hc_mult, config.hidden_size], Parallel::None)?,
            index,
            eps: config.rms_norm_eps,
            reduces: split.parts > 1,
        })
    }

    /// The streams `h` `[tokens, hc, hidden]` BF16 with the n-grams of `hashes` ([`Hashing::hash`]'s
    /// output) written in.
    pub fn forward(&self, h: &Tensor, hashes: &Tensor) -> Result<Tensor> {
        let tokens = h.len();
        let cols = hashes.shape()[2];
        let mut rows = Tensor::temporary(&[tokens, cols * self.table.width()], DType::Bf16);
        call::<EngramLookup>(EngramLookupArgs {
            hashes,
            table: &self.table,
            scale: &self.scale,
            layer: self.index,
            first: self.first,
            out: &mut rows,
        })?;
        if self.reduces {
            call::<layers::ops::AllReduce>(layers::ops::AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut rows,
            })?;
        }

        let kv = self.wkv.forward(&rows, DType::Bf16)?;
        drop(rows);
        let mut out = h.like();
        call::<EngramGate>(EngramGateArgs {
            h,
            kv: &kv,
            q_weight: &self.q_weight,
            k_weight: &self.k_weight,
            eps: self.eps,
            out: &mut out,
        })?;
        Ok(out)
    }
}
