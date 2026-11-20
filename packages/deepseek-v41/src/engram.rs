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
//! An n-gram hashes the tokenizer's normalized ids, with multipliers and prime moduli the
//! checkpoint's view states (`engram.token_map`, `engram.multipliers`, `engram.primes`,
//! `engram.offsets`). The ids before a step's first position of a request are the base's
//! history of the request's ids. Over a tensor-parallel group each rank holds a share of each table's rows and the
//! group adds the decoded rows.

use std::ops::Range;

use layers::ops::{TokenHistory, TokenHistoryArgs};
use layers::prelude::*;
use uniserve::checkpoint::Selection;
use uniserve::compute::collective;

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
    /// the ids before each request's first position of the step read from the base's history of
    /// its ids ([`TokenHistory`], `[requests, ngram - 1]`).
    pub fn hash(&self, ids: &Tensor, positions: &Tensor, offsets: &Tensor) -> Result<Tensor> {
        let mut history = Tensor::unbound();
        call::<TokenHistory>(TokenHistoryArgs {
            width: self.ngram - 1,
            fill: self.pad,
            out: &mut history,
        })?;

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
            table: chunked(&embed.with_dtype(DType::Fp8).at("weight"), rows, head_dim, &held)?,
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
            collective::all_reduce(Axis::Tensor, &mut rows)?;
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

/// One run of rows of a stored tensor, as a [`Selection`] of one axis lists it.
type RowRun<'a> = [(usize, &'a [Range<usize>]); 1];

/// The rows `held` of a table of `rows` rows and `width` columns the view stores whole at `weights`,
/// or as row chunks of [`CHUNK_ROWS`] (`<name>.<k>`) when it is larger.
fn chunked(
    weights: &Weights<'_>,
    rows: usize,
    width: usize,
    held: &Range<usize>,
) -> Result<Tensor> {
    if rows <= CHUNK_ROWS {
        return weights.select(&[held.len(), width], &[(0, std::slice::from_ref(held))]);
    }

    let runs: Vec<(usize, Range<usize>)> = (held.start / CHUNK_ROWS..held.end.div_ceil(CHUNK_ROWS))
        .map(|chunk| {
            let start = chunk * CHUNK_ROWS;
            let run = held.start.max(start) - start..held.end.min(start + CHUNK_ROWS) - start;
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
