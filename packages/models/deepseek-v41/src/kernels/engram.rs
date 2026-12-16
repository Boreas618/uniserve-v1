//! Engram n-gram hashing, MXFP8 table lookup, side-stream prefetch + NVSwitch mailbox exchange,
//! and signed-sqrt stream gating kernels.

use hlse::compute::{self, Arg, Grid, Source, Started, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{
    ENGRAM_CONTROL_STRIDE_BYTES, ENGRAM_MAX_LAYERS, ENGRAM_SHARDED_MAX_ROWS, HC_ROPE_QUANT_SM100,
    Param, capability_at_least, device_sms, launch, request_lanes, supports_tcgen05_sm10x, warps,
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

/// Blackwell `sm_100a` single-kernel NVSwitch symmetric Engram lookup exchange over
/// `Axis::Experts` (`DEP`): exchanges compact `i32` hashes directly over symmetric peer memory
/// and pushes dequantized BF16 rows from each rank's disjoint table shard straight into the
/// requesting peer's output slot.
const ENGRAM_SYM_EXCHANGE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "engram_sym_exchange_build.py",
            "engram_sym_exchange_build.py"
        ),
        hlse::kernel_file!(
            "engram_sym_exchange_sm100.cu",
            "engram_sym_exchange_sm100.cu"
        ),
    ],
    module: "engram_sym_exchange_build",
};

/// Dedicated zero-filled symmetric buffer holding the 2-stage tagged Engram WKV mailbox and
/// per-layer device epoch counters.
const ENGRAM_MAILBOX: &str = "deepseek-v41/engram_buffer";

/// Dedicated zero-filled symmetric buffer on `Axis::Experts` holding the double-buffered
/// single-kernel DEP Engram hash/output exchange slots and local epoch/barrier state.
const ENGRAM_SYM_EXCHANGE_BUFFER: &str = "deepseek-v41/engram_exchange";

/// Per-chunk token tile size of the double-buffered symmetric DEP Engram exchange (~24.2 MiB for
/// DeepSeek-V4.1's 2×24×256 layout; covers decode/verify in 1 chunk and loops over longer prefills).
pub(crate) const ENGRAM_SYM_TILE_TOKENS: usize = 512;

/// 64-byte slot header size (`SlotHeader` in `engram_sym_exchange_sm100.cu`).
const ENGRAM_SYM_HEADER_BYTES: usize = 64;

/// 256-byte local epoch and intra-GPU CTA barrier state (`LocalState`).
const ENGRAM_SYM_LOCAL_BYTES: usize = 256;

/// Maximum `Axis::Experts` ranks supported in shared-memory peer tables (`kMaxRanks`).
const ENGRAM_SYM_MAX_RANKS: usize = 16;

/// Maximum resident CTAs for the lock-free intra-GPU barrier (`kMaxGridCtas`).
const ENGRAM_SYM_MAX_GRID_CTAS: usize = 128;

/// Computes the resident CTA count for side-stream overlapped Engram exchange: reserves 128 SMs
/// on the main stream so single-wave DeepGEMM linears (`wq_kv`, `wo_a`, `wo_b`) do not spill into
/// an extra wave while keeping 16..=32 CTAs (256..=512 warps at 512 threads/CTA) streaming
/// host-mapped Engram rows over NVLink-C2C.
pub(crate) fn engram_sym_overlap_ctas(sms: usize) -> usize {
    let sms = sms.max(1);
    sms.saturating_sub(128).clamp(16, 32).min(sms)
}

const fn align_up_64(n: usize) -> usize {
    n.div_ceil(64) * 64
}

/// Exact per-rank byte size of the double-buffered symmetric DEP Engram exchange region.
pub(crate) const fn engram_sym_exchange_region_bytes(
    tile_tokens: usize,
    num_layers: usize,
    cols: usize,
    dim: usize,
) -> usize {
    let hash_bytes = align_up_64(tile_tokens * num_layers * cols * 4);
    let out_bytes = align_up_64(num_layers * tile_tokens * cols * dim * 2);
    2 * (ENGRAM_SYM_HEADER_BYTES + hash_bytes + out_bytes)
}

/// Reserves the symmetric DEP Engram exchange buffer on `Axis::Experts` when Blackwell `sm_100+`
/// symmetric memory is available across `2..=16` expert ranks.
///
/// Selection depends strictly on rank-uniform architecture constants (never per-rank `tokens`),
/// ensuring every rank in an `Axis::Experts` union (including `expert_join`) enters the exact
/// same collective path.
pub(crate) fn engram_sym_exchange_buffer(
    num_layers: usize,
    cols: usize,
    dim: usize,
) -> Result<Option<collective::Symmetric>> {
    if !supports_tcgen05_sm10x()?
        || num_layers == 0
        || num_layers > ENGRAM_MAX_LAYERS
        || cols == 0
        || dim == 0
        || !dim.is_multiple_of(32)
    {
        return Ok(None);
    }
    let region_bytes =
        engram_sym_exchange_region_bytes(ENGRAM_SYM_TILE_TOKENS, num_layers, cols, dim);
    let sym = collective::symmetric(
        Axis::Experts,
        ENGRAM_SYM_EXCHANGE_BUFFER,
        region_bytes,
        ENGRAM_SYM_LOCAL_BYTES,
        collective::Fill::Zero,
    )?;
    Ok(sym.filter(|m| m.ranks >= 2 && (m.ranks as usize) <= ENGRAM_SYM_MAX_RANKS))
}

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

/// One Engram layer's table shard for [`start_engram_hash_lookup`] and symmetric DEP exchange.
pub struct EngramLookupSource<'a> {
    pub table: &'a Tensor,
    pub scale: &'a Tensor,
    pub first: usize,
    pub total_rows: usize,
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

operator! {
    /// Single-kernel SM100 NVSwitch symmetric DEP Engram lookup exchange (`Axis::Experts`).
    EngramExchange, EngramExchangeArgs = "engram_exchange" {
        hashes: read,
        live: bound,
        table0: read,
        scale0: read,
        table1: bound,
        scale1: bound,
        table2: bound,
        scale2: bound,
        table3: bound,
        scale3: bound,
        sym_unicast: write,
        sym_peers: write,
        sym_local: write,
        out: write,
        first0: integer,
        total_rows0: integer,
        first1: integer,
        total_rows1: integer,
        first2: integer,
        total_rows2: integer,
        first3: integer,
        total_rows3: integer,
        layer_offset: integer,
        num_layers: integer,
        rank: integer,
        ranks: integer,
        tile_tokens: integer,
    }
}

fn opt_engram_read(tensor: Option<&Tensor>) -> Arg<'_> {
    match tensor.filter(|t| t.is_bound()) {
        Some(t) => Arg::Read(t),
        None => Arg::from(0usize),
    }
}

fn opt_engram_rows(tensor: Option<&Tensor>) -> usize {
    tensor.filter(|t| t.is_bound()).map_or(0, Tensor::len)
}

#[allow(clippy::too_many_arguments)]
fn pack_engram_sym_exchange_args<'a>(
    hashes: &'a Tensor,
    live: Option<&'a Tensor>,
    layers: [(Option<&'a Tensor>, Option<&'a Tensor>, usize, usize); 4],
    sym_unicast: &'a mut Tensor,
    sym_peers: &'a mut Tensor,
    sym_local: &'a mut Tensor,
    out: &'a mut Tensor,
    layer_offset: usize,
    num_layers: usize,
    rank: usize,
    ranks: usize,
    tile_tokens: usize,
    grid_ctas: usize,
) -> Result<Vec<Arg<'a>>> {
    let shape = hashes.shape();
    let (tokens, hash_layers, cols) = (shape[0], shape[1], shape[2]);
    if num_layers == 0
        || num_layers > ENGRAM_MAX_LAYERS
        || hash_layers == 0
        || hash_layers > ENGRAM_MAX_LAYERS
        || layer_offset + num_layers > hash_layers
    {
        return Err(Error::new(format!(
            "engram_exchange: invalid slice layer_offset={layer_offset}, \
             num_layers={num_layers} for hash_layers={hash_layers}"
        )));
    }
    let dim = layers[0]
        .0
        .filter(|t| t.is_bound())
        .ok_or_else(|| Error::new("engram_exchange: missing layer 0 table"))?
        .width();
    let region_bytes = sym_unicast.len();
    let local_bytes = sym_local.len();
    let [
        (t0, s0, f0, tr0),
        (t1, s1, f1, tr1),
        (t2, s2, f2, tr2),
        (t3, s3, f3, tr3),
    ] = layers;
    Ok(vec![
        Arg::Read(hashes),
        opt_engram_read(live),
        opt_engram_read(t0),
        opt_engram_read(s0),
        opt_engram_read(t1),
        opt_engram_read(s1),
        opt_engram_read(t2),
        opt_engram_read(s2),
        opt_engram_read(t3),
        opt_engram_read(s3),
        Arg::Write(out),
        Arg::Write(sym_unicast),
        Arg::Write(sym_peers),
        Arg::Write(sym_local),
        Arg::from(region_bytes),
        Arg::from(local_bytes),
        Arg::from(f0),
        Arg::from(opt_engram_rows(t0)),
        Arg::from(tr0),
        Arg::from(f1),
        Arg::from(opt_engram_rows(t1)),
        Arg::from(tr1),
        Arg::from(f2),
        Arg::from(opt_engram_rows(t2)),
        Arg::from(tr2),
        Arg::from(f3),
        Arg::from(opt_engram_rows(t3)),
        Arg::from(tr3),
        Arg::from(tokens),
        Arg::from(hash_layers),
        Arg::from(layer_offset),
        Arg::from(num_layers),
        Arg::from(cols),
        Arg::from(dim),
        Arg::from(rank),
        Arg::from(ranks),
        Arg::from(tile_tokens),
        Arg::from(grid_ctas),
    ])
}

struct EngramExchangeKernel;

impl Kernel<EngramExchange> for EngramExchangeKernel {
    fn launch(&self, a: EngramExchangeArgs<'_>) -> Result<()> {
        if a.hashes.shape()[0] == 0 {
            return Ok(());
        }
        let grid_ctas = device_sms()?.clamp(1, ENGRAM_SYM_MAX_GRID_CTAS);
        let module = compute::module(ENGRAM_SYM_EXCHANGE_SM100, &[])?;
        let mut args = pack_engram_sym_exchange_args(
            a.hashes,
            Some(a.live),
            [
                (Some(a.table0), Some(a.scale0), a.first0, a.total_rows0),
                (Some(a.table1), Some(a.scale1), a.first1, a.total_rows1),
                (Some(a.table2), Some(a.scale2), a.first2, a.total_rows2),
                (Some(a.table3), Some(a.scale3), a.first3, a.total_rows3),
            ],
            a.sym_unicast,
            a.sym_peers,
            a.sym_local,
            a.out,
            a.layer_offset,
            a.num_layers,
            a.rank,
            a.ranks,
            a.tile_tokens,
            grid_ctas,
        )?;
        collective::launch(Axis::Experts, &module, Grid::linear(1), &mut args)
    }
}

/// Executes the single-kernel SM100 NVSwitch symmetric DEP Engram exchange synchronously on the
/// main stream through the `EngramExchange` operator (instrumented by `%globaltimer`).
pub(crate) fn launch_engram_sym_exchange(
    hashes: &Tensor,
    live: Option<&Tensor>,
    layers: &[EngramLookupSource<'_>],
    layer_offset: usize,
    sym: &mut collective::Symmetric,
    out: &mut Tensor,
) -> Result<()> {
    let unbound = Tensor::unbound();
    let get = |idx: usize| -> (&Tensor, &Tensor, usize, usize) {
        match layers.get(idx) {
            Some(src) => (src.table, src.scale, src.first, src.total_rows),
            None => (&unbound, &unbound, 0, 0),
        }
    };
    let (table0, scale0, first0, total_rows0) = get(0);
    let (table1, scale1, first1, total_rows1) = get(1);
    let (table2, scale2, first2, total_rows2) = get(2);
    let (table3, scale3, first3, total_rows3) = get(3);
    hlse::kernel::call::<EngramExchange>(EngramExchangeArgs {
        hashes,
        live: live.unwrap_or(&unbound),
        table0,
        scale0,
        table1,
        scale1,
        table2,
        scale2,
        table3,
        scale3,
        sym_unicast: &mut sym.unicast,
        sym_peers: &mut sym.peers,
        sym_local: &mut sym.local,
        out,
        first0,
        total_rows0,
        first1,
        total_rows1,
        first2,
        total_rows2,
        first3,
        total_rows3,
        layer_offset,
        num_layers: layers.len(),
        rank: sym.rank as usize,
        ranks: sym.ranks as usize,
        tile_tokens: ENGRAM_SYM_TILE_TOKENS,
    })
}

/// Starts the SM100 NVSwitch symmetric DEP Engram exchange for a layer slice (`layer_offset`,
/// `layers.len()`) on the forward's branch stream (`collective::start(Axis::Experts, ...)`) with
/// a bounded CTA grid leaving 128 SMs free for concurrent main-stream attention linears.
///
/// The caller MUST call `Started::wait()` before launching any 148-SM cooperative kernel (such as
/// `MegaMoE`) on the main stream so no cross-rank collective deadlock can occur.
pub(crate) fn start_engram_sym_exchange<'a>(
    hashes: &'a Tensor,
    live: Option<&'a Tensor>,
    layers: &[EngramLookupSource<'a>],
    layer_offset: usize,
    sym: &'a mut collective::Symmetric,
    out: &'a mut Tensor,
) -> Result<Option<Started<'a>>> {
    if hashes.shape()[0] == 0 {
        return Ok(None);
    }
    let grid_ctas = engram_sym_overlap_ctas(device_sms()?);
    let module = compute::module(ENGRAM_SYM_EXCHANGE_SM100, &[])?;
    let get = |idx: usize| -> (Option<&'a Tensor>, Option<&'a Tensor>, usize, usize) {
        match layers.get(idx) {
            Some(src) => (Some(src.table), Some(src.scale), src.first, src.total_rows),
            None => (None, None, 0, 0),
        }
    };
    let args = pack_engram_sym_exchange_args(
        hashes,
        live,
        [get(0), get(1), get(2), get(3)],
        &mut sym.unicast,
        &mut sym.peers,
        &mut sym.local,
        out,
        layer_offset,
        layers.len(),
        sym.rank as usize,
        sym.ranks as usize,
        ENGRAM_SYM_TILE_TOKENS,
        grid_ctas,
    )?;
    collective::start(Axis::Experts, &module, Grid::linear(1), args).map(Some)
}

pub(super) fn register() {
    register::kernel::<EngramHash>("", EngramHashKernel);
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
    register::kernel::<EngramExchange>("", EngramExchangeKernel);
}

#[cfg(test)]
mod tests {
    use super::{
        ENGRAM_SYM_TILE_TOKENS, engram_sym_exchange_region_bytes, engram_sym_overlap_ctas,
        uses_per_token_history,
    };

    #[test]
    fn engram_sym_overlap_ctas_preserves_128_sms_and_never_exceeds_device() {
        // GB200 (148 SMs): 20 CTAs leave 128 SMs free for single-wave DeepGEMM linears.
        assert_eq!(engram_sym_overlap_ctas(148), 20);
        // Smaller GPUs clamp cleanly without exceeding physical SM count.
        assert_eq!(engram_sym_overlap_ctas(80), 16);
        assert_eq!(engram_sym_overlap_ctas(8), 8);
        assert_eq!(engram_sym_overlap_ctas(0), 1);
        // Larger GPUs cap at 32 CTAs (512 warps at 512 threads/CTA).
        assert_eq!(engram_sym_overlap_ctas(192), 32);
    }

    #[test]
    fn engram_sym_exchange_region_bytes_matches_cuda_layout() {
        // DeepSeek-V4.1: tile=512, 2 Engram layers, 24 cols, head_dim=256.
        // hash_bytes = 512 * 2 * 24 * 4 = 98,304 (64B aligned)
        // out_bytes  = 2 * 512 * 24 * 256 * 2 = 12,582,912 (64B aligned)
        // slot_bytes = 64 + 98,304 + 12,582,912 = 12,681,280
        // region_bytes = 2 * 12,681,280 = 25,362,560 (~24.19 MiB)
        assert_eq!(
            engram_sym_exchange_region_bytes(ENGRAM_SYM_TILE_TOKENS, 2, 24, 256),
            25_362_560
        );
        // Non-64B-aligned hash payload rounds up to 64B boundary.
        assert_eq!(
            engram_sym_exchange_region_bytes(3, 1, 1, 32),
            2 * (64 + 64 + 192)
        );
    }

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
