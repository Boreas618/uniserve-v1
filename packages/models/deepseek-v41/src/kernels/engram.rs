//! Engram n-gram hashing, MXFP8 table lookup, side-stream prefetch + NVSwitch mailbox exchange,
//! and signed-sqrt stream gating kernels.

use hlse::compute::{self, Arg, Grid, Source, Started, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{
    ENGRAM_CONTROL_STRIDE_BYTES, ENGRAM_MAX_LAYERS, ENGRAM_SHARDED_MAX_ROWS, HC_ROPE_QUANT_SM100,
    Param, capability_at_least, launch, request_lanes, supports_tcgen05_sm10x, warps,
};

/// Blackwell `sm_100a` native CUDA side-stream Engram lookup, zero-TMEM TP-sharded WKV quarter
/// with NVSwitch tagged mailbox publish, and fused PDL mailbox-collect + signed-sqrt gate.
const ENGRAM_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("engram_overlap_build.py", "engram_overlap_build.py"),
        hlse::kernel_file!("engram_overlap_sm100.cu", "engram_overlap_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("engram_hash.cuh", "engram_hash.cuh"),
    ],
    module: "engram_overlap_build",
};

/// Blackwell `sm_100a` native CUDA helpers for cross-rank Engram lookup over `Axis::Experts`
/// `ExpertExchange` (`DEP`, where `mesh.tensor.parts == 1` and `mesh.experts.parts > 1`).
const ENGRAM_EXCHANGE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("engram_exchange_build.py", "engram_exchange_build.py"),
        hlse::kernel_file!("engram_exchange_sm100.cu", "engram_exchange_sm100.cu"),
    ],
    module: "engram_exchange_build",
};

/// Dedicated zero-filled symmetric buffer holding the 2-stage tagged Engram WKV mailbox and
/// per-layer device epoch counters.
const ENGRAM_MAILBOX: &str = "deepseek-v41/engram_buffer";

/// Packs `hashes [tokens, num_layers, cols]` for one Engram layer's column strip
/// `col_start .. col_start + col_count` into the leading bytes of `send_buf [tokens, hidden]`
/// BF16 and populates broadcast `ids [tokens, top]` U32 and unit `weights [tokens, top]` F32
/// targeting `Axis::Experts` ranks `rank_start .. rank_end` (`op = 0`).
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_engram_hashes(
    hashes: &Tensor,
    send_buf: &mut Tensor,
    ids: &mut Tensor,
    weights: &mut Tensor,
    experts: usize,
    ranks: usize,
    rank_start: usize,
    rank_end: usize,
    layer_idx: usize,
    col_start: usize,
    col_count: usize,
) -> Result<()> {
    let shape = hashes.shape();
    let (tokens, num_layers, cols) = (shape[0], shape[1], shape[2]);
    if tokens == 0 {
        return Ok(());
    }
    let hidden = send_buf.width();
    let top = ids.width();
    let module = compute::module(ENGRAM_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Read(hashes),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::Write(ids),
        Arg::Write(weights),
        Arg::from(0usize),
        Arg::Write(send_buf),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(top),
        Arg::from(experts),
        Arg::from(ranks),
        Arg::from(rank_start),
        Arg::from(rank_end),
        Arg::from(num_layers),
        Arg::from(layer_idx),
        Arg::from(col_start),
        Arg::from(col_count),
        Arg::from(cols),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Looks up hashes unpacked from `dispatched_states [received, hidden]` BF16 on live non-vacated
/// rows against this rank's Engram table shard `(table, scale, first)` and writes dequantized
/// BF16 embeddings (with zero for non-local hashes and padding) into `sums [received, hidden]`
/// (`op = 1`).
#[allow(clippy::too_many_arguments)]
pub fn launch_lookup_dispatched_engram(
    dispatched_states: &Tensor,
    dispatched_ids: &Tensor,
    live: Option<&Tensor>,
    table: &Tensor,
    scale: &Tensor,
    first: usize,
    experts: usize,
    col_count: usize,
    sums: &mut Tensor,
) -> Result<()> {
    let received = dispatched_states.len();
    if received == 0 {
        return Ok(());
    }
    let hidden = dispatched_states.width();
    let top = dispatched_ids.width();
    let (rows, dim) = (table.len(), table.width());
    let module = compute::module(ENGRAM_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::from(0usize),
        Arg::Read(table),
        Arg::Read(scale),
        Arg::Read(dispatched_states),
        Arg::Read(dispatched_ids),
        Arg::from(0usize),
        match live {
            Some(l) => Arg::Read(l),
            None => Arg::from(0usize),
        },
        Arg::Write(sums),
        Arg::from(received),
        Arg::from(hidden),
        Arg::from(top),
        Arg::from(experts),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(col_count),
        Arg::from(0usize),
        Arg::from(dim),
        Arg::from(first),
        Arg::from(rows),
        Arg::from(0usize),
        Arg::from(1usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Extracts (or accumulates when `accumulate == true`) `[tokens, col_count * dim]` BF16 from
/// `combined [tokens, hidden]` into columns `col_start * dim .. (col_start + col_count) * dim`
/// of `out [tokens, cols * dim]` (`op = 2`).
#[allow(clippy::too_many_arguments)]
pub fn launch_extract_engram_rows(
    combined: &Tensor,
    col_start: usize,
    col_count: usize,
    cols: usize,
    dim: usize,
    accumulate: bool,
    out: &mut Tensor,
) -> Result<()> {
    let tokens = combined.len();
    if tokens == 0 {
        return Ok(());
    }
    let hidden = combined.width();
    let module = compute::module(ENGRAM_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::Read(combined),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::Write(out),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(col_start),
        Arg::from(col_count),
        Arg::from(cols),
        Arg::from(dim),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(usize::from(accumulate)),
        Arg::from(2usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Reserves the symmetric Engram mailbox on `axis` when Blackwell `sm_100+` symmetric memory over
/// `2`, `4`, or `8` tensor-parallel ranks is available.
pub(crate) fn engram_buffer(
    axis: Axis,
    num_layers: usize,
    wkv_out: usize,
) -> Result<Option<collective::Symmetric>> {
    if !supports_tcgen05_sm10x()? || num_layers == 0 || num_layers > ENGRAM_MAX_LAYERS {
        return Ok(None);
    }
    let region_bytes = num_layers * 2 * ENGRAM_SHARDED_MAX_ROWS * wkv_out * 4;
    let local_bytes = num_layers * ENGRAM_CONTROL_STRIDE_BYTES;
    let mailbox = collective::symmetric(
        axis,
        ENGRAM_MAILBOX,
        region_bytes,
        local_bytes,
        collective::Fill::Zero,
    )?;
    Ok(mailbox.filter(|m| matches!(m.ranks, 2 | 4 | 8)))
}

/// One Engram layer's table shard for [`start_engram_hash_lookup`].
pub struct EngramLookupSource<'a> {
    pub table: &'a Tensor,
    pub scale: &'a Tensor,
    pub first: usize,
}

/// Returns `true` only when `history` holds per-token preceding ids (`[tokens, ngram - 1]`) for
/// multi-token verification (`tokens != requests`).
///
/// Prefill CUDA graph buckets with `tokens <= max_running_requests` have `requests == tokens`
/// while still passing per-request `[requests, ngram - 1]` history; plain 1-token-per-request
/// decode (`requests == tokens`) yields bit-exact identical hashes through the per-request path
/// because each active token sits at `offsets[r]`.
pub(super) fn uses_per_token_history(history_len: usize, tokens: usize, requests: usize) -> bool {
    history_len == tokens && tokens != requests
}

/// Starts the step's Engram n-gram hashes (`hash`, written to `hash.out`: the same body as
/// [`EngramHash`]'s kernel, so the same bits) and then the multi-layer MXFP8 lookup of every
/// layer's rows (`out`, `[layers * tokens, cols * dim]` BF16) as one launch beside the forward
/// (`op = 0`). Both read only the step's inputs, so they start with the step and neither sits on
/// the main stream (sgl-nvidia-mega's `prologue_fork`). Blackwell `sm_100` only, with the operand
/// types [`EngramHash`]'s CUDA kernel takes and `2..=8`-grams.
pub fn start_engram_hash_lookup<'a>(
    hash: EngramHashArgs<'a>,
    layers: &[EngramLookupSource<'a>],
    out: &'a mut Tensor,
) -> Result<Started<'a>> {
    let tokens = hash.ids.len();
    let num_layers = layers.len();
    let (hash_layers, ngram) = (hash.multipliers.shape()[0], hash.multipliers.shape()[1]);
    let heads = hash.primes.shape()[2];
    if num_layers == 0 || num_layers > ENGRAM_MAX_LAYERS || num_layers != hash_layers {
        return Err(Error::new(format!(
            "the Engram hash + lookup serves 1..={ENGRAM_MAX_LAYERS} layers hashed together, got \
             {num_layers} of {hash_layers}"
        )));
    }
    let cols = (ngram - 1) * heads;
    let dim = layers[0].table.width();
    let requests = hash.offsets.len() - 1;
    let vocabulary = hash.map.len();
    let module = compute::module(
        ENGRAM_OVERLAP_SM100,
        &[
            ("layers", Value::from(hash_layers)),
            ("ngram", Value::from(ngram)),
            ("heads", Value::from(heads)),
            (
                "per_token_history",
                Value::Bool(uses_per_token_history(hash.history.len(), tokens, requests)),
            ),
        ],
    )?;

    let mut args = Vec::with_capacity(43);
    args.push(Arg::Write(hash.out));
    for slot in 0..ENGRAM_MAX_LAYERS {
        if let Some(src) = layers.get(slot) {
            args.push(Arg::Read(src.table));
            args.push(Arg::Read(src.scale));
        } else {
            args.push(Arg::from(0usize));
            args.push(Arg::from(0usize));
        }
    }
    args.push(Arg::Write(out));
    args.push(Arg::from(0usize)); // aux_ptr
    args.push(Arg::from(0usize)); // unicast_ptr
    args.push(Arg::from(0usize)); // multicast_ptr
    args.push(Arg::from(0usize)); // peers_ptr
    args.push(Arg::from(0usize)); // local_ptr
    args.push(Arg::from(0usize)); // region_bytes
    args.push(Arg::from(0usize)); // local_bytes
    for slot in 0..ENGRAM_MAX_LAYERS {
        if let Some(src) = layers.get(slot) {
            args.push(Arg::from(src.first));
            args.push(Arg::from(src.table.len()));
        } else {
            args.push(Arg::from(0usize));
            args.push(Arg::from(0usize));
        }
    }
    args.push(Arg::from(tokens));
    args.push(Arg::from(num_layers));
    args.push(Arg::from(cols));
    args.push(Arg::from(dim));
    args.push(Arg::from(0usize)); // rank
    args.push(Arg::from(1usize)); // ranks
    args.push(Arg::from(0.0f32)); // eps
    args.push(Arg::from(0usize)); // op = 0 (hash + lookup_all)
    args.extend([
        Arg::Read(hash.ids),
        Arg::Read(hash.positions),
        Arg::Read(hash.offsets),
        Arg::Read(hash.history),
        Arg::Read(hash.map),
        Arg::Read(hash.multipliers),
        Arg::Read(hash.primes),
        Arg::Read(hash.starts),
        Arg::from(requests),
        Arg::from(vocabulary),
    ]);

    compute::start(&module, Grid::linear(1), args)
}

/// The hash operands of the call (`ids_ptr` .. `starts_ptr`, `requests`, `vocabulary`), which
/// only `op = 0` reads: zero for the other ops.
fn no_hash_operands<'a>() -> impl Iterator<Item = Arg<'a>> {
    std::iter::repeat_with(|| Arg::from(0usize)).take(10)
}

/// Arguments for [`start_engram_wkv_publish`] and [`launch_engram_wkv_publish`] (`op = 1`).
pub struct EngramStoreArgs<'a> {
    pub lookup_all: &'a Tensor,
    pub lookup_row_offset: usize,
    pub tokens: usize,
    pub w_quarter: &'a Tensor,
    pub w_scale_quarter: &'a Tensor,
    pub q_codes: &'a mut Tensor,
    pub q_scales: &'a mut Tensor,
    pub mailbox: &'a mut collective::Symmetric,
    pub start_col: usize,
    pub wkv_out: usize,
    pub layer_slot: usize,
}

fn pack_wkv_publish_args<'a>(a: EngramStoreArgs<'a>) -> Vec<Arg<'a>> {
    let quarter_cols = a.w_quarter.len();
    let depth = a.w_quarter.width();
    let region_bytes = a.mailbox.unicast.len();
    let local_bytes = a.mailbox.local.len();
    let rank = a.mailbox.rank as usize;
    let ranks = a.mailbox.ranks as usize;
    let mut args = vec![
        Arg::from(0usize),            // hashes_ptr
        Arg::Read(a.w_quarter),       // table0_ptr = w_ptr
        Arg::Read(a.w_scale_quarter), // scale0_ptr = w_sc_ptr
        Arg::Read(a.lookup_all),      // table1_ptr = lookup_all
        Arg::from(0usize),            // scale1_ptr
        Arg::from(0usize),            // table2_ptr
        Arg::from(0usize),            // scale2_ptr
        Arg::from(0usize),            // table3_ptr
        Arg::from(0usize),            // scale3_ptr
        Arg::Write(a.q_codes),        // out_ptr = scratch codes
        Arg::Write(a.q_scales),       // aux_ptr = scratch scales
        Arg::from(0usize),            // unicast_ptr
        Arg::Write(&mut a.mailbox.multicast),
        Arg::Write(&mut a.mailbox.peers),
        Arg::Read(&a.mailbox.local),
        Arg::from(region_bytes),
        Arg::from(local_bytes),
        Arg::from(a.start_col),             // first0
        Arg::from(quarter_cols),            // rows0
        Arg::from(depth),                   // first1
        Arg::from(a.wkv_out),               // rows1
        Arg::from(ENGRAM_SHARDED_MAX_ROWS), // first2 = max_rows
        Arg::from(a.layer_slot),            // rows2 = layer_slot
        Arg::from(a.lookup_row_offset),     // first3 = lookup_row_offset
        Arg::from(0usize),                  // rows3
        Arg::from(a.tokens),
        Arg::from(0usize), // num_layers
        Arg::from(0usize), // cols
        Arg::from(0usize), // dim
        Arg::from(rank),
        Arg::from(ranks),
        Arg::from(0.0f32), // eps
        Arg::from(1usize), // op = 1 (quant_wkv_publish)
    ];
    args.extend(no_hash_operands());
    args
}

/// Starts `quant + zero-TMEM wkv_quarter + NVSwitch tagged mailbox publish` (`op = 1`) on a branch
/// stream (zero cross-GPU wait, zero TMEM contention).
///
/// The publish writes this rank's quarter, tagged with this rank's mailbox epoch, into every
/// rank's mailbox, where their [`launch_engram_collect_gate`] waits for it: it is started as a
/// collective of the tensor axis ([`collective::start`]), so it runs exactly where the collect
/// runs: in forwards every rank runs. A publish run where the collect is not would leave its
/// quarter under a tag a later collect of the same epoch accepts.
pub fn start_engram_wkv_publish<'a>(a: EngramStoreArgs<'a>) -> Result<Started<'a>> {
    let module = compute::module(ENGRAM_OVERLAP_SM100, &[])?;
    let args = pack_wkv_publish_args(a);
    collective::start(Axis::Tensor, &module, Grid::linear(1), args)
}

/// Launches `quant + zero-TMEM wkv_quarter + NVSwitch tagged mailbox publish` (`op = 1`) inline
/// on the main stream (for mid-size batches where side-stream overlap would contend with MoE),
/// as a collective of the tensor axis like [`start_engram_wkv_publish`].
pub fn launch_engram_wkv_publish(a: EngramStoreArgs<'_>) -> Result<()> {
    let module = compute::module(ENGRAM_OVERLAP_SM100, &[])?;
    let mut args = pack_wkv_publish_args(a);
    collective::launch(Axis::Tensor, &module, Grid::linear(1), &mut args)
}

/// Publishes a precomputed local BF16 WKV quarter `[tokens, quarter_cols]` into the symmetric
/// Engram mailbox (`op = 3`), as a collective of the tensor axis like
/// [`start_engram_wkv_publish`].
pub fn launch_engram_publish_bf16(
    quarter_bf16: &Tensor,
    mailbox: &mut collective::Symmetric,
    start_col: usize,
    wkv_out: usize,
    layer_slot: usize,
) -> Result<()> {
    let tokens = quarter_bf16.len();
    let quarter_cols = quarter_bf16.width();
    let region_bytes = mailbox.unicast.len();
    let local_bytes = mailbox.local.len();
    let rank = mailbox.rank as usize;
    let ranks = mailbox.ranks as usize;
    let module = compute::module(ENGRAM_OVERLAP_SM100, &[])?;
    let mut args = vec![
        Arg::from(0usize),       // hashes_ptr
        Arg::Read(quarter_bf16), // table0_ptr
        Arg::from(0usize),       // scale0_ptr
        Arg::from(0usize),       // table1_ptr
        Arg::from(0usize),       // scale1_ptr
        Arg::from(0usize),       // table2_ptr
        Arg::from(0usize),       // scale2_ptr
        Arg::from(0usize),       // table3_ptr
        Arg::from(0usize),       // scale3_ptr
        Arg::from(0usize),       // out_ptr
        Arg::from(0usize),       // aux_ptr
        Arg::from(0usize),       // unicast_ptr
        Arg::Write(&mut mailbox.multicast),
        Arg::Write(&mut mailbox.peers),
        Arg::Read(&mailbox.local),
        Arg::from(region_bytes),
        Arg::from(local_bytes),
        Arg::from(start_col),               // first0
        Arg::from(quarter_cols),            // rows0
        Arg::from(0usize),                  // first1
        Arg::from(wkv_out),                 // rows1
        Arg::from(ENGRAM_SHARDED_MAX_ROWS), // first2 = max_rows
        Arg::from(layer_slot),              // rows2 = layer_slot
        Arg::from(0usize),                  // first3
        Arg::from(0usize),                  // rows3
        Arg::from(tokens),
        Arg::from(0usize), // num_layers
        Arg::from(0usize), // cols
        Arg::from(0usize), // dim
        Arg::from(rank),
        Arg::from(ranks),
        Arg::from(0.0f32), // eps
        Arg::from(3usize), // op = 3 (publish_bf16)
    ];
    args.extend(no_hash_operands());
    collective::launch(Axis::Tensor, &module, Grid::linear(1), &mut args)
}

/// Fused PDL mailbox-collect + signed-sqrt Engram stream gate (`op = 2`) on the main stream.
///
/// The collect waits on its device for every rank's publish of the same epoch, so it is launched
/// as a collective of the tensor axis ([`collective::launch`]): an eager forward meets the other
/// ranks on the host before it and waits for it after, and a meta or planning forward, which
/// meets no other rank, issues it nothing. The epoch it advances therefore moves only in
/// forwards every rank runs.
pub fn launch_engram_collect_gate(
    h: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    out: &mut Tensor,
    mailbox: &mut collective::Symmetric,
    layer_slot: usize,
    eps: f32,
) -> Result<()> {
    let shape = h.shape();
    let (tokens, hc, hidden) = (shape[0], shape[1], shape[2]);
    let region_bytes = mailbox.unicast.len();
    let local_bytes = mailbox.local.len();
    let rank = mailbox.rank as usize;
    let ranks = mailbox.ranks as usize;
    let module = compute::module(ENGRAM_OVERLAP_SM100, &[])?;
    let mut args = vec![
        Arg::from(0usize),   // hashes_ptr
        Arg::Read(h),        // table0_ptr = h
        Arg::Read(q_weight), // scale0_ptr = q_weight
        Arg::Read(k_weight), // table1_ptr = k_weight
        Arg::from(0usize),   // scale1_ptr
        Arg::from(0usize),   // table2_ptr
        Arg::from(0usize),   // scale2_ptr
        Arg::from(0usize),   // table3_ptr
        Arg::from(0usize),   // scale3_ptr
        Arg::Write(out),     // out_ptr
        Arg::from(0usize),   // aux_ptr
        Arg::Read(&mailbox.unicast),
        Arg::from(0usize), // multicast_ptr
        Arg::from(0usize), // peers_ptr
        Arg::Write(&mut mailbox.local),
        Arg::from(region_bytes),
        Arg::from(local_bytes),
        Arg::from(0usize),                  // first0
        Arg::from(0usize),                  // rows0
        Arg::from(0usize),                  // first1
        Arg::from(0usize),                  // rows1
        Arg::from(ENGRAM_SHARDED_MAX_ROWS), // first2 = max_rows
        Arg::from(layer_slot),              // rows2 = layer_slot
        Arg::from(hc),                      // first3 = hc
        Arg::from(hidden),                  // rows3 = hidden
        Arg::from(tokens),
        Arg::from(0usize), // num_layers
        Arg::from(0usize), // cols
        Arg::from(0usize), // dim
        Arg::from(rank),
        Arg::from(ranks),
        Arg::from(eps),
        Arg::from(2usize), // op = 2 (collect_gate)
    ];
    args.extend(no_hash_operands());
    collective::launch(Axis::Tensor, &module, Grid::linear(1), &mut args)
}

operator! {
    EngramHash, EngramHashArgs = "engram_hash" {
        ids: read,
        positions: read,
        offsets: read,
        history: read,
        map: read,
        multipliers: read,
        primes: read,
        starts: read,
        out: write,
    }
}

struct EngramHashKernel;

impl Kernel<EngramHash> for EngramHashKernel {
    fn launch(&self, a: EngramHashArgs<'_>) -> Result<()> {
        let tokens = a.ids.len();
        if tokens == 0 {
            return Ok(());
        }
        let requests = a.offsets.len() - 1;
        let (layers, ngram) = (a.multipliers.shape()[0], a.multipliers.shape()[1]);
        let heads = a.primes.shape()[2];
        let per_token_history = uses_per_token_history(a.history.len(), tokens, requests);

        if capability_at_least(10, 0)?
            && (2..=8).contains(&ngram)
            && a.ids.dtype() == DType::U32
            && a.positions.dtype() == DType::I32
            && a.offsets.dtype() == DType::U32
            && a.history.dtype() == DType::U32
            && a.map.dtype() == DType::I32
            && a.multipliers.dtype() == DType::U32
            && a.primes.dtype() == DType::I32
            && a.starts.dtype() == DType::I32
            && a.out.dtype() == DType::I32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_hash_sm100")),
                    ("layers", Value::from(layers)),
                    ("ngram", Value::from(ngram)),
                    ("heads", Value::from(heads)),
                    ("per_token_history", Value::Bool(per_token_history)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.ids),
                Arg::Read(a.positions),
                Arg::Read(a.offsets),
                Arg::Read(a.history),
                Arg::Read(a.map),
                Arg::Read(a.multipliers),
                Arg::Read(a.primes),
                Arg::Read(a.starts),
                Arg::Write(a.out),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(a.map.len()),
            ];
            return compute::launch(&module, Grid::linear(tokens.div_ceil(4)), &mut args);
        }

        let lanes = request_lanes(a.offsets);
        launch(
            "engram_hash",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Read("history_ptr", a.history),
                Param::Read("map_ptr", a.map),
                Param::Read("multipliers_ptr", a.multipliers),
                Param::Read("primes_ptr", a.primes),
                Param::Read("starts_ptr", a.starts),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("vocabulary", a.map.len()),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("NGRAM", Value::from(ngram)),
                ("HEADS", Value::from(heads)),
                ("PER_TOKEN_HISTORY", Value::Bool(per_token_history)),
                lanes,
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    EngramLookup, EngramLookupArgs = "engram_lookup" {
        hashes: read,
        table: read,
        scale: read,
        layer: integer,
        first: integer,
        out: write,
    }
}

struct EngramLookupKernel;

impl Kernel<EngramLookup> for EngramLookupKernel {
    fn launch(&self, a: EngramLookupArgs<'_>) -> Result<()> {
        let tokens = a.hashes.len();
        if tokens == 0 {
            return Ok(());
        }
        let (layers, cols) = (a.hashes.shape()[1], a.hashes.shape()[2]);
        let dim = a.table.width();

        if capability_at_least(10, 0)?
            && dim > 0
            && dim.is_multiple_of(32)
            && a.hashes.dtype() == DType::I32
            && a.table.dtype() == DType::Fp8
            && a.scale.dtype() == DType::E8m0
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_lookup_sm100")),
                    ("layers", Value::from(layers)),
                    ("cols", Value::from(cols)),
                    ("dim", Value::from(dim)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.hashes),
                Arg::Read(a.table),
                Arg::Read(a.scale),
                Arg::Write(a.out),
                Arg::from(a.layer),
                Arg::from(a.first),
                Arg::from(a.table.len()),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, cols, 1],
                },
                &mut args,
            );
        }

        launch(
            "engram_lookup",
            vec![
                Param::Read("hashes_ptr", a.hashes),
                Param::Read("table_ptr", a.table),
                Param::Read("scale_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("layer", a.layer),
                Param::Int("first", a.first),
                Param::Int("rows", a.table.len()),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("COLS", Value::from(cols)),
                ("DIM", Value::from(dim)),
                warps(2),
            ],
            [tokens, cols, 1],
        )
    }
}

operator! {
    EngramGate, EngramGateArgs = "engram_gate" {
        h: read,
        kv: read,
        q_weight: read,
        k_weight: read,
        eps: float,
        out: write,
    }
}

struct EngramGateKernel;

impl Kernel<EngramGate> for EngramGateKernel {
    fn launch(&self, a: EngramGateArgs<'_>) -> Result<()> {
        let shape = a.h.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        if capability_at_least(10, 0)?
            && dim == 5120
            && a.h.dtype() == DType::Bf16
            && a.kv.dtype() == DType::Bf16
            && a.q_weight.dtype() == DType::Bf16
            && a.k_weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_gate_sm100")),
                    ("hc", Value::from(hc)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.h),
                Arg::Read(a.kv),
                Arg::Read(a.q_weight),
                Arg::Read(a.k_weight),
                Arg::Write(a.out),
                Arg::from(a.eps),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, hc, 1],
                },
                &mut args,
            );
        }

        launch(
            "engram_gate",
            vec![
                Param::Read("h_ptr", a.h),
                Param::Read("kv_ptr", a.kv),
                Param::Read("q_weight_ptr", a.q_weight),
                Param::Read("k_weight_ptr", a.k_weight),
                Param::Write("out_ptr", a.out),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("DIM", Value::from(dim)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, hc, 1],
        )
    }
}

pub(super) fn register() {
    register::kernel::<EngramHash>("", EngramHashKernel);
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
}

#[cfg(test)]
mod tests {
    use super::uses_per_token_history;

    #[test]
    fn per_token_history_rejects_prefill_buckets_where_requests_eq_tokens() {
        // Prefill CUDA graph buckets with `tokens <= max_running_requests` have
        // `requests == tokens` while still lending per-request `[requests, ngram - 1]` history.
        for n in [16, 32, 64, 128, 256] {
            assert!(!uses_per_token_history(n, n, n));
        }
        // Larger prefill buckets (`requests < tokens`) also use per-request history.
        assert!(!uses_per_token_history(256, 512, 256));
        assert!(!uses_per_token_history(1, 44, 1));
        // Speculative verification (`K >= 1`, `tokens = (K + 1) * requests > requests`) lends
        // per-token `[tokens, ngram - 1]` history.
        assert!(uses_per_token_history(6, 6, 1));
        assert!(uses_per_token_history(192, 192, 32));
        assert!(uses_per_token_history(288, 288, 48));
    }
}
