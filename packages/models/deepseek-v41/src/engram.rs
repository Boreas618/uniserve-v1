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
//! The hash's constants (token map, multipliers, primes) are not stored in the checkpoint: they
//! are derived when the model loads ([`tables`]). The step's token history comes from
//! [`layers::nn::token_history`].

pub mod tables;

use hlse::checkpoint::Checkpoint;
use hlse::compute::{Started, collective};
use hlse::tensor::Element;
use layers::nn::token_history;
use layers::prelude::*;

use crate::config::{Config, EngramConfig};
use crate::kernels::{
    ENGRAM_FUSED_WKV_MAX_ROWS, ENGRAM_MAX_LAYERS, ENGRAM_PREFETCH_MAX_ROWS,
    ENGRAM_SHARDED_MAX_ROWS, EngramGate, EngramGateArgs, EngramHash, EngramHashArgs, EngramLookup,
    EngramLookupArgs, EngramLookupSource, EngramStoreArgs, engram_buffer,
    engram_sym_exchange_buffer, launch_engram_collect_gate, launch_engram_publish_bf16,
    launch_engram_sym_exchange, launch_engram_wkv_publish, launch_extract_engram_rows,
    launch_lookup_dispatched_engram, launch_pack_engram_hashes, start_engram_hash_lookup,
    start_engram_wkv_publish,
};
use crate::linear::BlockScaled;
use tables::Tables;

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
    /// The hashing of `engram`'s layers, its constants derived from `checkpoint`'s
    /// `tokenizer.json` and `engram` ([`Tables::derive`]) and moved to the device.
    pub fn new(engram: &EngramConfig, vocab_size: usize, checkpoint: &Checkpoint) -> Result<Self> {
        let tables = Tables::derive(engram, vocab_size, &checkpoint.file("tokenizer.json")?)?;
        let layers = engram.engram_layer_ids.len();
        let ngram = engram.engram_max_ngram_size;
        let heads = engram.engram_n_heads;

        // The hash kernel reads each I64 multiplier as two U32 words, low word first.
        let words: Vec<u32> = tables
            .multipliers
            .iter()
            .flat_map(|&multiplier| [multiplier as u32, (multiplier >> 32) as u32])
            .collect();

        Ok(Self {
            map: device(&tables.token_map, &[vocab_size])?,
            multipliers: device(&words, &[layers, ngram, 2])?,
            primes: device(&tables.primes, &[layers, ngram - 1, heads])?,
            starts: device(&tables.starts, &[layers, (ngram - 1) * heads])?,
            pad: engram.engram_pad_token_id,
            ngram,
        })
    }

    /// The table rows of the step's tokens `ids`: `[tokens, layers, (ngram - 1) · heads]` I32,
    /// the ids before each request's first position of the step read from [`token_history`].
    pub fn hash(&self, ids: &Tensor, positions: &Tensor, offsets: &Tensor) -> Result<Tensor> {
        let history = self.history()?;
        let mut out = self.hashes(ids.len());
        call::<EngramHash>(self.args(ids, positions, offsets, &history, &mut out))?;
        Ok(out)
    }

    /// The step's token history the hashes read: each row's `ngram - 1` preceding ids.
    fn history(&self) -> Result<Tensor> {
        token_history(self.ngram - 1, self.pad)
    }

    /// The `[tokens, layers, (ngram - 1) · heads]` I32 hashes of `tokens` rows, unwritten.
    fn hashes(&self, tokens: usize) -> Tensor {
        let shape = self.starts.shape();
        Tensor::temporary(&[tokens, shape[0], shape[1]], DType::I32)
    }

    /// The hash operator's operands for the step's `ids` and their `history`, writing `out`.
    fn args<'a>(
        &'a self,
        ids: &'a Tensor,
        positions: &'a Tensor,
        offsets: &'a Tensor,
        history: &'a Tensor,
        out: &'a mut Tensor,
    ) -> EngramHashArgs<'a> {
        EngramHashArgs {
            ids,
            positions,
            offsets,
            history,
            map: &self.map,
            multipliers: &self.multipliers,
            primes: &self.primes,
            starts: &self.starts,
            out,
        }
    }

    /// Whether [`start_engram_hash_lookup`]'s CUDA hash serves these operands: `2..=8`-grams of
    /// the operand types [`EngramHash`]'s CUDA kernel takes.
    fn forks(&self, ids: &Tensor, positions: &Tensor, offsets: &Tensor) -> bool {
        (2..=8).contains(&self.ngram)
            && ids.dtype() == DType::U32
            && positions.dtype() == DType::I32
            && offsets.dtype() == DType::U32
            && self.map.dtype() == DType::I32
            && self.multipliers.dtype() == DType::U32
            && self.primes.dtype() == DType::I32
            && self.starts.dtype() == DType::I32
    }
}

/// A device tensor of extents `shape` holding `values`, computed on the host at load.
fn device<T: Element>(values: &[T], shape: &[usize]) -> Result<Tensor> {
    let host = Tensor::host(values, shape)?;
    host.to_device(&host)
}

/// Resolved sharding axis for an Engram embedding table on one rank.
///
/// DeepSeek-V4.1's Engram tables total ~188.8 GiB (> 186 GiB per GB200 GPU):
/// - Under tensor parallelism (`TP4`, `TEP4`, `DP2xTEP4`), tables shard along `mesh.tensor`
///   (`reduces = true`, `exchanges = false`).
/// - Under `DEP` (`mesh.tensor.parts == 1 && mesh.experts.parts > 1`), tables shard along
///   `mesh.experts` (~47.2 GiB/GPU) and exchange lookups over `Axis::Experts` symmetric NVSwitch
///   memory (`reduces = false`, `exchanges = true`).
/// - On a single GPU (`TP1`), tables remain whole (`reduces = false`, `exchanges = false`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EngramSharding {
    pub(crate) split: Split,
    pub(crate) reduces: bool,
    pub(crate) exchanges: bool,
}

impl EngramSharding {
    pub(crate) fn resolve(mesh: &DeviceMesh) -> Self {
        if mesh.tensor.parts > 1 {
            Self {
                split: mesh.tensor,
                reduces: true,
                exchanges: false,
            }
        } else if mesh.experts.parts > 1 {
            Self {
                split: mesh.experts,
                reduces: false,
                exchanges: true,
            }
        } else {
            Self {
                split: Split::WHOLE,
                reduces: false,
                exchanges: false,
            }
        }
    }
}

/// One engram layer on one rank.
pub struct Engram {
    /// `[rows, head_dim]` E4M3 and `[rows, head_dim / 32]` E8M0: this rank's rows of the
    /// table, from row `first`.
    table: Tensor,
    scale: Tensor,
    first: usize,
    total_rows: usize,
    /// Model hidden width, routed expert count, top-k, and `Axis::Experts` rank count for
    /// `DEP` cross-rank Engram lookup via `collective::dispatch`/`combine`.
    hidden: usize,
    experts: usize,
    top: usize,
    expert_ranks: usize,
    /// `[(hc + 1) · hidden, (ngram - 1) · heads · head_dim]` E4M3: each stream's key, then the
    /// value.
    wkv: BlockScaled,
    /// Zero-copy `1/TP` column slice of `wkv` (`[wkv_out / tp, wkv_in]`) used by the symmetric
    /// Engram mailbox exchange on multi-GPU Blackwell deployments (preserves checkpoint layout).
    wkv_quarter: Option<BlockScaled>,
    wkv_start_col: usize,
    wkv_in: usize,
    wkv_out: usize,
    /// `[hc, hidden]` BF16.
    q_weight: Tensor,
    k_weight: Tensor,
    /// The layer's index among the engram layers, its column of the hashes.
    index: usize,
    eps: f32,
    reduces: bool,
    exchanges: bool,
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
        let engram = &config.engram;
        let rows = engram.engram_num_embeddings[index];
        let sharding = EngramSharding::resolve(mesh);
        let held = sharding.split.range(rows);
        let embed = weights.at("embed");
        let head_dim = engram.engram_head_dim;
        let wkv_in = (engram.engram_max_ngram_size - 1) * engram.engram_n_heads * head_dim;
        let wkv_out = (config.hyper.hc_mult + 1) * config.hidden_size;
        let wkv = BlockScaled::new(
            weights.with_dtype(DType::Fp8).at("wkv"),
            wkv_in,
            wkv_out,
            Parallel::None,
        )?;

        let tp_ranks = mesh.tensor.parts as usize;
        let tp_rank = mesh.tensor.index as usize;
        let (wkv_quarter, wkv_start_col) = if sharding.reduces
            && tp_ranks > 1
            && wkv_out.is_multiple_of(tp_ranks * 128)
            && let Some((weight, scale)) = wkv.quantized_parts()
        {
            let quarter_cols = wkv_out / tp_ranks;
            let start_col = tp_rank * quarter_cols;
            let w_slice = weight.narrow(0, start_col, quarter_cols)?;
            let sc_slice = scale.narrow(0, start_col / 32, quarter_cols / 32)?;
            (
                Some(BlockScaled::from_parts(w_slice, Some(sc_slice))?),
                start_col,
            )
        } else {
            (None, 0)
        };

        Ok(Self {
            table: embed
                .with_dtype(DType::Fp8)
                .at("weight")
                .host_mapped()
                .select(&[held.len(), head_dim], &[(0, std::slice::from_ref(&held))])?,
            scale: embed
                .with_dtype(DType::E8m0)
                .at("scale")
                .host_mapped()
                .select(
                    &[held.len(), head_dim / 32],
                    &[(0, std::slice::from_ref(&held))],
                )?,
            first: held.start,
            total_rows: rows,
            hidden: config.hidden_size,
            experts: config.moe.routed.num_experts,
            top: config.moe.routed.num_experts_per_tok,
            expert_ranks: mesh.experts.parts as usize,
            wkv,
            wkv_quarter,
            wkv_start_col,
            wkv_in,
            wkv_out,
            q_weight: weights
                .at("q_weight")
                .tensor(&[config.hyper.hc_mult, config.hidden_size], Parallel::None)?,
            k_weight: weights
                .at("k_weight")
                .tensor(&[config.hyper.hc_mult, config.hidden_size], Parallel::None)?,
            index,
            eps: config.rms_norm_eps,
            reduces: sharding.reduces,
            exchanges: sharding.exchanges,
        })
    }

    /// Whether this Engram table is sharded across `Axis::Experts` (`DEP`) and requires
    /// cross-rank lookup exchange before `wkv` + `EngramGate`.
    pub fn exchanges(&self) -> bool {
        self.exchanges
    }

    pub(crate) fn lookup_source(&self) -> EngramLookupSource<'_> {
        EngramLookupSource {
            table: &self.table,
            scale: &self.scale,
            first: self.first,
            total_rows: self.total_rows,
        }
    }

    pub(crate) fn head_dim(&self) -> usize {
        self.table.width()
    }

    pub(crate) fn is_fp8_e8m0(&self) -> bool {
        self.table.dtype() == DType::Fp8 && self.scale.dtype() == DType::E8m0
    }

    fn wkv_quarter_parts(&self) -> Option<(&Tensor, &Tensor)> {
        self.wkv_quarter.as_ref()?.quantized_parts()
    }

    /// Applies `wkv` projection and signed-sqrt stream gate over pre-looked-up `rows`
    /// (`[tokens, wkv_in]` BF16).
    pub fn forward_from_lookup(&self, h: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let kv = self.wkv.forward(rows, DType::Bf16)?;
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

    /// The streams `h` `[tokens, hc, hidden]` BF16 with the n-grams of `hashes` ([`Hashing::hash`]'s
    /// output) written in.
    pub fn forward(&self, h: &Tensor, hashes: &Tensor) -> Result<Tensor> {
        if self.exchanges {
            return Err(Error::new(
                "Axis::Experts-sharded Engram requires exchange_engram_lookups before forward",
            ));
        }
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
            crate::hyper::lamport_all_reduce(&mut rows)?;
        }

        self.forward_from_lookup(h, &rows)
    }
}

/// Runs cross-rank `Axis::Experts` Engram table lookups for all Engram layers in a `DEP` step
/// over the engine's `ExpertExchange` transport (`collective::dispatch`/`combine`), returning
/// `(lookup_all, step_capacity)` where `lookup_all` is `[num_layers * tokens, cols * head_dim]`
/// BF16 with layer `order` occupying rows `order * tokens .. (order + 1) * tokens`, and
/// `step_capacity` is the rank-uniform agreed per-rank capacity (`dispatched.hidden.len() /
/// ranks` == `bucket.capacity`) shared identically by every rank in the `Axis::Experts` union.
pub fn exchange_engram_lookups(
    layers: &[(usize, &Engram)],
    hashes: &Tensor,
) -> Result<(Tensor, usize)> {
    if layers.is_empty() || layers.len() > ENGRAM_MAX_LAYERS {
        return Err(Error::new(format!(
            "exchange_engram_lookups expects 1..={ENGRAM_MAX_LAYERS} layers, got {}",
            layers.len()
        )));
    }
    let shape = hashes.shape();
    let (tokens, hash_layers, cols) = (shape[0], shape[1], shape[2]);
    if hash_layers != layers.len() {
        return Err(Error::new(format!(
            "exchange_engram_lookups: {hash_layers} hash layers for {} Engram layers",
            layers.len()
        )));
    }
    let first_layer = layers[0].1;
    let dim = first_layer.table.width();
    let hidden = first_layer.hidden;
    let experts = first_layer.experts;
    let top = first_layer.top;
    let ranks = first_layer.expert_ranks;
    let max_cols_per_pass = hidden / dim;
    if max_cols_per_pass == 0 || top == 0 || ranks == 0 {
        return Err(Error::new(format!(
            "exchange_engram_lookups: incompatible hidden={hidden}, dim={dim}, top={top}, \
             ranks={ranks}"
        )));
    }

    let mut lookup_all = Tensor::temporary(&[layers.len() * tokens, cols * dim], DType::Bf16);
    if tokens == 0 {
        return Ok((lookup_all, 0));
    }

    // Fast path on Blackwell SM100 with `Axis::Experts` NVSwitch symmetric memory: execute all
    // Engram layers' cross-rank lookups in one probed symmetric kernel without `ExpertExchange`
    // dispatch/combine rounds, while preserving the exact rank-uniform `step_capacity` from
    // `compute::expert_capacity()` for downstream compact MegaMoE ring sizing.
    let all_fp8_uniform = layers.iter().all(|&(_, e)| {
        e.table.dtype() == DType::Fp8 && e.scale.dtype() == DType::E8m0 && e.table.width() == dim
    });
    if all_fp8_uniform
        && hashes.dtype() == DType::I32
        && let Some(step_capacity) = hlse::compute::expert_capacity()?
        && let Some(mut sym) = engram_sym_exchange_buffer(layers.len(), cols, dim)?
    {
        let sources: Vec<EngramLookupSource<'_>> =
            layers.iter().map(|&(_, e)| e.lookup_source()).collect();
        let live = hlse::compute::live_rows()?;
        launch_engram_sym_exchange(
            hashes,
            live.is_bound().then_some(&live),
            &sources,
            0,
            &mut sym,
            &mut lookup_all,
        )?;
        drop(live);
        return Ok((lookup_all, step_capacity));
    }

    let mut send_buf = Tensor::temporary(&[tokens, hidden], DType::Bf16);
    let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
    let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
    let mut combined = Tensor::temporary(&[tokens, hidden], DType::Bf16);
    let mut step_capacity = 0usize;

    for (order, &(_, engram)) in layers.iter().enumerate() {
        let mut layer_out = lookup_all.narrow(0, order * tokens, tokens)?;
        let mut col_start = 0usize;
        while col_start < cols {
            let col_count = (cols - col_start).min(max_cols_per_pass);
            let mut rank_start = 0usize;
            let mut first_round = true;
            while rank_start < ranks {
                let rank_end = (rank_start + top).min(ranks);
                launch_pack_engram_hashes(
                    hashes,
                    &mut send_buf,
                    &mut ids,
                    &mut weights,
                    experts,
                    ranks,
                    rank_start,
                    rank_end,
                    order,
                    col_start,
                    col_count,
                )?;
                let mut dispatched =
                    collective::dispatch(Axis::Experts, &send_buf, &ids, &weights)?;
                step_capacity = dispatched.hidden.len() / ranks;
                let live_opt = dispatched.live.is_bound().then_some(&dispatched.live);
                launch_lookup_dispatched_engram(
                    &dispatched.hidden,
                    &dispatched.ids,
                    live_opt,
                    &engram.table,
                    &engram.scale,
                    engram.first,
                    experts,
                    col_count,
                    &mut dispatched.sums,
                )?;
                collective::combine(dispatched, &mut combined)?;
                launch_extract_engram_rows(
                    &combined,
                    col_start,
                    col_count,
                    cols,
                    dim,
                    !first_round,
                    &mut layer_out,
                )?;
                first_round = false;
                rank_start = rank_end;
            }
            col_start += col_count;
        }
    }

    drop((send_buf, ids, weights, combined));
    Ok((lookup_all, step_capacity))
}

/// Step-scoped Engram side-stream prefetch and TP-sharded NVSwitch mailbox plan:
/// - At the step start, before the embedding: starts the step's hashes and every layer's lookup
///   as one launch on a branch stream, which runs beside the forward up to `reduce_at`.
/// - At `reduce_at` (`first_engram_layer - 1`, between Attention and FFN): joins the lookup on
///   the main stream, executes one combined `lamport_all_reduce` over all Engram layers, and (for
///   `tokens <= ENGRAM_PREFETCH_MAX_ROWS`) starts Layer 0's zero-TMEM WKV quarter + NVSwitch
///   mailbox publish on a branch stream overlapping Layer 0 FFN.
/// - `ENGRAM_LATE_LEAD` layers ahead of each subsequent Engram layer (for `tokens <=
///   ENGRAM_PREFETCH_MAX_ROWS`): starts its zero-TMEM WKV quarter + publish on a branch stream.
/// - At each Engram layer: awaits any in-flight branch publish (or computes + publishes inline for
///   `9..=ENGRAM_SHARDED_MAX_ROWS` without side-stream MoE contention), then runs fused
///   `engram_collect_gate_sm100` on the main stream.
pub struct EngramPlan {
    /// Ordered block layer indices for every Engram layer in the model.
    layer_ids: Vec<usize>,
    tokens: usize,
    wkv_out: usize,
    mailbox: collective::Symmetric,
    /// The step's hashes, written by the started hash + lookup, and the token history it reads.
    hashes: Tensor,
    history: Tensor,
    lookup_all: Tensor,
    q_codes: Tensor,
    q_scales: Tensor,
    /// Bitmask of Engram layer orders whose WKV quarter has already been published this step.
    published_mask: u8,
}

impl EngramPlan {
    /// Allocates and reserves the step's Engram mailbox plan if every physical requirement holds;
    /// returns `Ok(None)` to fall back cleanly to inline [`Engram::forward`].
    pub fn try_new(
        layers: &[(usize, &Engram)],
        hashing: &Hashing,
        ids: &Tensor,
        positions: &Tensor,
        offsets: &Tensor,
    ) -> Result<Option<Self>> {
        let tokens = ids.len();
        if tokens == 0
            || tokens > ENGRAM_SHARDED_MAX_ROWS
            || layers.is_empty()
            || layers.len() > ENGRAM_MAX_LAYERS
        {
            return Ok(None);
        }
        // Lookup overlaps Layer 0 Attention and reduces before Layer 0 FFN, so the first Engram
        // layer must be at `layer_id > 0`.
        if layers[0].0 == 0 {
            return Ok(None);
        }
        let first = layers[0].1;
        let wkv_in = first.wkv_in;
        let wkv_out = first.wkv_out;
        let head_dim = first.table.width();
        let hc = first.q_weight.len();
        let hidden = first.q_weight.width();
        if hc != 4
            || hidden != 5120
            || head_dim == 0
            || !head_dim.is_multiple_of(32)
            || !wkv_in.is_multiple_of(512)
            || hashing.starts.shape()[0] != layers.len()
            || !hashing.forks(ids, positions, offsets)
        {
            return Ok(None);
        }
        for (order, &(_, engram)) in layers.iter().enumerate() {
            if !engram.reduces
                || engram.index != order
                || engram.wkv_quarter.is_none()
                || engram.wkv_in != wkv_in
                || engram.wkv_out != wkv_out
                || engram.table.width() != head_dim
                || engram.table.dtype() != DType::Fp8
                || engram.scale.dtype() != DType::E8m0
                || engram.q_weight.dtype() != DType::Bf16
                || engram.k_weight.dtype() != DType::Bf16
            {
                return Ok(None);
            }
        }
        let Some(mailbox) = engram_buffer(Axis::Tensor, layers.len(), wkv_out)? else {
            return Ok(None);
        };
        let hashes = hashing.hashes(tokens);
        let history = hashing.history()?;
        let lookup_all = Tensor::temporary(&[layers.len() * tokens, wkv_in], DType::Bf16);
        let (q_codes, q_scales) = if tokens <= ENGRAM_FUSED_WKV_MAX_ROWS {
            (
                Tensor::temporary(&[tokens, wkv_in], DType::Fp8),
                Tensor::temporary(&[tokens, wkv_in / 32], DType::E8m0),
            )
        } else {
            (Tensor::unbound(), Tensor::unbound())
        };
        let layer_ids = layers.iter().map(|&(id, _)| id).collect();
        Ok(Some(Self {
            layer_ids,
            tokens,
            wkv_out,
            mailbox,
            hashes,
            history,
            lookup_all,
            q_codes,
            q_scales,
            published_mask: 0,
        }))
    }

    /// Block index whose post-Attention boundary reduces all Engram lookups on the main stream.
    pub fn reduce_at(&self) -> usize {
        self.layer_ids[0] - 1
    }

    /// Whether WKV quarters overlap on a branch stream (`tokens <= ENGRAM_PREFETCH_MAX_ROWS`).
    pub fn uses_side_stream(&self) -> bool {
        self.tokens <= ENGRAM_PREFETCH_MAX_ROWS
    }

    /// Starts the step's hashes and the combined multi-layer lookup reading them as one launch on
    /// a branch stream (`ids`, `positions`, `offsets`: the step's), before anything else of the
    /// step is issued; [`Self::reduce_lookups`] follows its wait.
    pub fn start_hash_lookup<'a>(
        &'a mut self,
        layers: &[(usize, &'a Engram)],
        hashing: &'a Hashing,
        ids: &'a Tensor,
        positions: &'a Tensor,
        offsets: &'a Tensor,
    ) -> Result<Started<'a>> {
        let sources: Vec<EngramLookupSource<'a>> =
            layers.iter().map(|&(_, e)| e.lookup_source()).collect();
        let hash = hashing.args(ids, positions, offsets, &self.history, &mut self.hashes);
        start_engram_hash_lookup(hash, &sources, &mut self.lookup_all)
    }

    /// Runs the single deterministic combined `lamport_all_reduce` over all Engram layers on the
    /// main stream after the branch lookup completes.
    pub fn reduce_lookups(&mut self) -> Result<()> {
        crate::hyper::lamport_all_reduce(&mut self.lookup_all)
    }

    /// Starts zero-TMEM `quant + wkv_quarter + NVSwitch mailbox publish` on a branch stream.
    pub fn start_wkv_publish<'a>(
        &'a mut self,
        order: usize,
        engram: &'a Engram,
    ) -> Result<Started<'a>> {
        let (w_quarter, w_scale_quarter) = engram
            .wkv_quarter_parts()
            .ok_or_else(|| Error::new("EngramPlan missing FP8 wkv_quarter"))?;
        self.published_mask |= 1u8 << order;
        start_engram_wkv_publish(EngramStoreArgs {
            lookup_all: &self.lookup_all,
            lookup_row_offset: order * self.tokens,
            tokens: self.tokens,
            w_quarter,
            w_scale_quarter,
            q_codes: &mut self.q_codes,
            q_scales: &mut self.q_scales,
            mailbox: &mut self.mailbox,
            start_col: engram.wkv_start_col,
            wkv_out: self.wkv_out,
            layer_slot: order,
        })
    }

    /// Computes and publishes this rank's WKV quarter inline on the main stream (used for
    /// `9..=ENGRAM_SHARDED_MAX_ROWS`, or if a layer was not prefetched on the branch stream).
    pub fn publish_inline(&mut self, order: usize, engram: &Engram) -> Result<()> {
        if (self.published_mask & (1u8 << order)) != 0 {
            return Ok(());
        }
        self.published_mask |= 1u8 << order;
        if self.tokens <= ENGRAM_FUSED_WKV_MAX_ROWS {
            let (w_quarter, w_scale_quarter) = engram
                .wkv_quarter_parts()
                .ok_or_else(|| Error::new("EngramPlan missing FP8 wkv_quarter"))?;
            return launch_engram_wkv_publish(EngramStoreArgs {
                lookup_all: &self.lookup_all,
                lookup_row_offset: order * self.tokens,
                tokens: self.tokens,
                w_quarter,
                w_scale_quarter,
                q_codes: &mut self.q_codes,
                q_scales: &mut self.q_scales,
                mailbox: &mut self.mailbox,
                start_col: engram.wkv_start_col,
                wkv_out: self.wkv_out,
                layer_slot: order,
            });
        }
        let wkv_quarter = engram
            .wkv_quarter
            .as_ref()
            .ok_or_else(|| Error::new("EngramPlan missing wkv_quarter"))?;
        let rows = self
            .lookup_all
            .narrow(0, order * self.tokens, self.tokens)?;
        let quarter_bf16 = wkv_quarter.local(&rows, 1, DType::Bf16)?;
        launch_engram_publish_bf16(
            &quarter_bf16,
            &mut self.mailbox,
            engram.wkv_start_col,
            self.wkv_out,
            order,
        )
    }

    /// Runs fused PDL mailbox-collect + signed-sqrt Engram gate on the main stream.
    pub fn collect_gate(&mut self, order: usize, h: &Tensor, engram: &Engram) -> Result<Tensor> {
        let mut out = h.like();
        launch_engram_collect_gate(
            h,
            &engram.q_weight,
            &engram.k_weight,
            &mut out,
            &mut self.mailbox,
            order,
            engram.eps,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hlse::mesh::Projection;

    fn mesh(tensor: Split, experts: Split, exchange: bool) -> DeviceMesh {
        DeviceMesh {
            tensor,
            pipeline: Split::WHOLE,
            sequence: Split::WHOLE,
            gather: Split::WHOLE,
            experts,
            projection: Projection::Gather,
            exchange,
        }
    }

    #[test]
    fn engram_sharding_uses_tensor_on_tp_tep_and_experts_on_dep() -> Result<()> {
        // TP4 and TEP4/DP2xTEP4 shard Engram along `mesh.tensor` (reduces = true).
        for m in [
            mesh(Split::new(4, 1)?, Split::WHOLE, false),
            mesh(Split::new(4, 1)?, Split::new(4, 1)?, false),
        ] {
            let s = EngramSharding::resolve(&m);
            assert_eq!(s.split, Split::new(4, 1)?);
            assert!(s.reduces);
            assert!(!s.exchanges);
        }

        // DEP4 / DEP8 (`tensor = 1, experts = 4/8`) shard Engram along `mesh.experts` (~47 GiB/GPU).
        let dep4 = mesh(Split::WHOLE, Split::new(4, 2)?, true);
        let s_dep4 = EngramSharding::resolve(&dep4);
        assert_eq!(s_dep4.split, Split::new(4, 2)?);
        assert!(!s_dep4.reduces);
        assert!(s_dep4.exchanges);

        // TP1 keeps Engram whole locally.
        let tp1 = mesh(Split::WHOLE, Split::WHOLE, false);
        let s_tp1 = EngramSharding::resolve(&tp1);
        assert_eq!(s_tp1.split, Split::WHOLE);
        assert!(!s_tp1.reduces);
        assert!(!s_tp1.exchanges);
        Ok(())
    }
}
