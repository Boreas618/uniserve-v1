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
//! `engram.offsets`). A request keeps the normalized ids of its last `ngram` positions in its
//! state. Over a tensor-parallel group each rank holds a share of each table's rows and the
//! group adds the decoded rows.

use std::ops::Range;

use uniserve::checkpoint::Selection;
use uniserve::compute::collective;
use uniserve::prelude::*;

use crate::attention::Lent;
use crate::config::Config;
use crate::kernels::{
    EngramGate, EngramGateArgs, EngramHash, EngramHashArgs, EngramLookup, EngramLookupArgs,
    EngramRecord, EngramRecordArgs,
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
        let tensor = |name: &str| engram.at(name).tensor(Parallel::None);
        Ok(Self {
            map: tensor("token_map")?,
            multipliers: tensor("multipliers")?,
            primes: tensor("primes")?,
            starts: tensor("offsets")?,
            pad: config.engram_pad_token_id,
            ngram: config.engram_max_ngram_size,
        })
    }

    /// The table rows of the step's tokens `ids`: `[tokens, layers, (ngram - 1) · heads]` I32,
    /// the earlier positions' ids read from the state's history at `history`.
    pub fn hash(&self, ids: &Tensor, batch: &Lent<'_>, history: usize) -> Result<Tensor> {
        let shape = self.starts.shape();
        let mut out = Tensor::temporary(&[ids.len(), shape[0], shape[1]], DType::I32);

        call::<EngramHash>(EngramHashArgs {
            ids,
            positions: batch.positions,
            offsets: batch.offsets,
            slots: batch.slots,
            state: &batch.state.borrow(),
            map: &self.map,
            multipliers: &self.multipliers,
            primes: &self.primes,
            starts: &self.starts,
            history,
            pad: self.pad,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// The step's last normalized ids of each request written into its state's history.
    pub fn record(&self, ids: &Tensor, batch: &Lent<'_>, history: usize) -> Result<()> {
        call::<EngramRecord>(EngramRecordArgs {
            ids,
            positions: batch.positions,
            offsets: batch.offsets,
            slots: batch.slots,
            map: &self.map,
            history,
            ngram: self.ngram,
            state: &mut batch.state.borrow_mut(),
        })
    }

    /// The bytes of a request's history.
    pub fn history_bytes(&self) -> usize {
        self.ngram * DType::I32.size()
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

        Ok(Self {
            table: chunked(&embed.at("weight"), rows, &held)?,
            scale: embed
                .at("scale")
                .select(&[(0, std::slice::from_ref(&held))])?,
            first: held.start,
            wkv: BlockScaled::new(weights.at("wkv"), Parallel::None)?,
            q_weight: weights.at("q_weight").tensor(Parallel::None)?,
            k_weight: weights.at("k_weight").tensor(Parallel::None)?,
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

/// The rows `held` of a table of `rows` rows the view stores whole at `weights`, or as row
/// chunks of [`CHUNK_ROWS`] (`<name>.<k>`) when it is larger.
fn chunked(weights: &Weights<'_>, rows: usize, held: &Range<usize>) -> Result<Tensor> {
    if rows <= CHUNK_ROWS {
        return weights.select(&[(0, std::slice::from_ref(held))]);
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

    Weights::concat(&parts)
}
