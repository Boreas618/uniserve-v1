//! Paged attention over an appended context's blocks, and the KV cache write that precedes it.
//!
//! ```text
//! s[i, j]   = softmax_scale · q[i, h] · k[j, g]          g = h / (q_heads / kv_heads)
//! p[i, j]   = exp(s[i, j] − max_j s[i, j])               over the keys j visible to query i
//! out[i, h] = Σ_j p[i, j] · v[j, g] / Σ_j p[i, j]
//! ```
//!
//! Every sum is formed in FP32 and the output is rounded once into the query's element type. A
//! query with no visible key has an output row of zeros.
//!
//! [`paged_attention`] reads the keys and values a batch's rows address in the blocks of an
//! appended context, which the base lends a forward: one layer's planes
//! over every block of the context, `[blocks, page_size, kv_heads, head_dim]` keys and values,
//! and the rows' block tables. Row `r` holds `seq_lens[r]` keys, and its queries are its last
//! ones, so the mask is causal by position; its key `p` is at
//!
//! ```text
//! slot = block_tables[r, p / page_size] · page_size + p mod page_size
//! ```
//!
//! [`kv_write_`] is the write that precedes it: it scatters a batch's keys and values into the
//! slots of the step's positions, the context's present half. A dense cache may hold another of BF16, F16 and F32 than
//! the projections, and the write rounds each element into it to nearest even. A cache whose
//! planes are E4M3 holds each page divided by the page's own FP32 scale, which the write derives
//! from the values it stores and the read multiplies back.
//!
//! The element types of the tensors decide the kernel, so an FP32 attention is the same function
//! over FP32 tensors; the widths and head counts are the tensors' own extents.

use ops::attention::{Args, PagedAttention, Phase};
use ops::fp8::E4M3_MAX;
use ops::kv::{self, KvWrite, KvWriteScaled};
use tensor::{D, DType, Device, Shape, Tensor};

use crate::capability::{NO_SLOT, TokenBatch};
use crate::error::{Error, Result};
use crate::functional::common::{ACCUMULATE, Fused, compute};
use crate::functional::nvfp4::integer;

/// The floor under a page's largest magnitude, so a write of zeros still has a scale to divide
/// by.
const SCALE_FLOOR: f32 = 1e-12;

/// The heads and the head width of `x`, the tensor `name` of `[tokens, heads, head_dim]`.
fn heads_of(owner: &'static str, name: &str, x: &Tensor) -> Result<(u32, u32)> {
    if let [_, heads, head_dim] = *x.dims()
        && let (Ok(heads), Ok(head_dim)) = (u32::try_from(heads), u32::try_from(head_dim))
        && heads > 0
        && head_dim > 0
    {
        return Ok((heads, head_dim));
    }

    Err(Error::shape(
        owner,
        format!(
            "{name} is {:?}, [tokens, heads, head_dim] expected",
            x.dims()
        ),
    ))
}

/// A history window as a launch states it: the keys before a query's own it sees, or `-1` for
/// no window.
fn window_left(window: Option<u32>) -> i32 {
    window.map_or(-1, |window| window as i32)
}

/// Refuses query heads that do not group the key heads, or heads of two widths.
fn grouped(owner: &'static str, query: (u32, u32), key: (u32, u32)) -> Result<()> {
    let ((heads, head_dim), (kv_heads, kv_dim)) = (query, key);

    if !heads.is_multiple_of(kv_heads) || head_dim != kv_dim {
        return Err(Error::shape(
            owner,
            format!(
                "{heads} query heads of {head_dim} do not group {kv_heads} key heads of {kv_dim}"
            ),
        ));
    }
    Ok(())
}

/// `value` as a rank-0 FP32 CPU tensor: a scalar operand of a true FP32 division, where the
/// tensor library's scalar division multiplies by a reciprocal.
fn scalar(value: f32) -> Result<Tensor> {
    Ok(Tensor::new(value, &Device::Cpu)?)
}

/// The causal visibility of keys at `key_positions`, `[keys]`, to queries at `query_positions`,
/// `[queries]`, both I64 places within one sequence: `[queries, keys]` U8, key `j` visible to
/// query `i` when `j ≤ i` and, under a window, `j ≥ i − window`.
fn causal_mask(
    query_positions: &Tensor,
    key_positions: &Tensor,
    window: Option<u32>,
) -> Result<Tensor> {
    let query = query_positions.unsqueeze(1)?;
    let key = key_positions.unsqueeze(0)?;
    let past = key.broadcast_le(&query)?;

    match window {
        None => Ok(past),
        Some(window) => {
            let first = (query - f64::from(window))?;
            Ok((past * key.broadcast_ge(&first)?)?)
        }
    }
}

/// The softmax attention of the module documentation, in FP32.
///
/// `query` is `[queries, q_heads, head_dim]`; `key` and `value` are `[queries, keys, kv_heads,
/// head_dim]`, each query's own keys, or `[1, keys, kv_heads, head_dim]` when every query reads
/// the same ones; `visible` is `[queries, keys]` U8. The result is `[queries, q_heads,
/// head_dim]` FP32.
fn attend(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    visible: &Tensor,
    softmax_scale: f32,
) -> Result<Tensor> {
    let (queries, heads, head_dim) = query.dims3()?;
    let (_, keys, kv_heads, _) = key.dims4()?;
    let group = heads / kv_heads;

    // Each key head's query heads side by side, so one product serves the group.
    let grouped = query.reshape((queries, kv_heads, group, head_dim))?;
    let keys_by_head = key.permute((0, 2, 3, 1))?.contiguous()?;
    let scores = grouped
        .broadcast_matmul(&keys_by_head)?
        .affine(f64::from(softmax_scale), 0.0)?;

    // The largest visible score of each row, then the weights relative to it. An invisible key
    // weighs nothing whatever its score, so a row that sees no key sums to zero.
    let visible = visible
        .reshape((queries, 1, 1, keys))?
        .broadcast_as(scores.shape())?;
    let floor = Tensor::full(f32::MIN, scores.shape(), &Device::Cpu)?;
    let peak = visible
        .where_cond(&scores, &floor)?
        .max_keepdim(D::Minus1)?;
    let weights =
        visible.where_cond(&scores.broadcast_sub(&peak)?.exp()?, &scores.zeros_like()?)?;

    let total = weights.sum_keepdim(D::Minus1)?;
    let total = total.gt(0.0)?.where_cond(&total, &total.ones_like()?)?;
    let values_by_head = value.permute((0, 2, 1, 3))?.contiguous()?;
    let summed = weights.broadcast_matmul(&values_by_head)?;

    Ok(summed
        .broadcast_div(&total)?
        .reshape((queries, heads, head_dim))?)
}

/// The key/value heads, the head width and the page of a layer's `planes`, the keys and the
/// values of one appended context's layer over its blocks, `[blocks, page, kv_heads, head_dim]`
/// each, checked against each other and against the page the batch's columns address.
///
/// The page size enters every key of the cache's kernels, and the planes are laid out in it,
/// so a batch that states another one or a page of no tokens is refused before anything is
/// addressed.
fn plane_heads(
    owner: &'static str,
    batch: &TokenBatch,
    (key, value): (&Tensor, &Tensor),
) -> Result<(u32, u32, u32)> {
    if let [_, tokens, heads, head_dim] = *key.dims()
        && let (Ok(page), Ok(heads), Ok(head_dim)) = (
            u32::try_from(tokens),
            u32::try_from(heads),
            u32::try_from(head_dim),
        )
        && page > 0
        && page == batch.page_size
        && heads > 0
        && head_dim > 0
        && value.dims() == key.dims()
    {
        return Ok((page, heads, head_dim));
    }

    Err(Error::shape(
        owner,
        format!(
            "the cache planes are {:?} keys and {:?} values, [blocks, {}, kv_heads, head_dim] \
             expected of both",
            key.dims(),
            value.dims(),
            batch.page_size
        ),
    ))
}

/// The per-page scale a plane is read through: one FP32 entry per page when the plane is E4M3,
/// and none otherwise.
///
/// An E4M3 plane without its scale would be read unnormalized, a scaled plane of another type
/// would be multiplied by a scale the cache never divided by, and one scalar where the table
/// belongs would scale every page of a sequence by one number. The write divides each page by
/// the page's own scale, so the read takes a table of the plane's pages.
fn page_scale<'t>(plane: &Tensor, scale: Option<&'t Tensor>) -> Result<Option<&'t Tensor>> {
    const OWNER: &str = PagedAttentionCall::OWNER;

    match (plane.dtype() == DType::F8E4M3, scale) {
        (true, Some(scale)) => {
            let pages = plane.dims().first().copied().unwrap_or(0);

            if scale.dtype() != DType::F32 || scale.dims() != [pages, 1, 1, 1] {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "an FP8 plane of {pages} pages has {pages} f32 page scales, \
                         [{pages}, 1, 1, 1]; the scale is {} {:?}",
                        ops::abi::name(scale.dtype()),
                        scale.dims()
                    ),
                ));
            }
            Ok(Some(scale))
        }
        (true, None) => Err(Error::shape(
            OWNER,
            "an FP8 cache plane needs its per-page scale".to_owned(),
        )),
        (false, Some(_)) => Err(Error::shape(
            OWNER,
            format!(
                "a {} cache plane has no scale; the scale belongs to the page's encoding",
                ops::abi::name(plane.dtype())
            ),
        )),
        (false, None) => Ok(None),
    }
}

/// Paged attention of `query`, `[tokens, heads, head_dim]`, over the keys and values the batch's
/// rows hold in one layer of an appended context: `[tokens, heads, head_dim]` in the query's
/// element type.
///
/// `planes` are the layer's keys and values over the context's blocks, `[blocks, page_size,
/// kv_heads, head_dim]` each, and `scales` their `[blocks, 1, 1, 1]` F32 block scales, each
/// present exactly when its plane is E4M3. `block_tables` is `[rows, blocks]` U32, each row's blocks in
/// position order, and `workspace` the `[bytes]` U8 transient memory of the kernel, which the
/// base reserves for the forward.
///
/// A prefill's rows are packed by the batch's query offsets and each row's queries are the last
/// tokens of its `seq_lens` keys; a decode has one query per row, its row's last token. The
/// mask is causal, and a `window` bounds how many keys before its own a query sees.
///
/// `max_kv_len` is the longest key reduction the deployment serves, one value for every batch
/// of a deployment, at least one page.
///
/// # Errors
///
/// A batch whose columns disagree ([`TokenBatch::check`]) or whose phase is not an attention
/// phase, planes of another page size than the batch's or with a page longer than
/// `max_kv_len`, a block table that is not one U32 row per row of the batch, an FP8 plane
/// without its block scales or a scale on any other plane, heads the planes' do not group, or
/// the operator's refusal.
#[expect(
    clippy::too_many_arguments,
    reason = "the queries, the layer's planes of the context the base lends and the attention's \
              parameters"
)]
pub fn paged_attention(
    query: &Tensor,
    batch: &TokenBatch,
    planes: (&Tensor, &Tensor),
    scales: (Option<&Tensor>, Option<&Tensor>),
    (block_tables, workspace): (&Tensor, &Tensor),
    softmax_scale: f32,
    window: Option<u32>,
    max_kv_len: u32,
) -> Result<Tensor> {
    const OWNER: &str = PagedAttentionCall::OWNER;

    // The batch's columns are read by address arithmetic inside the kernels, so they are
    // checked against each other once here, before any of them is addressed.
    batch.check()?;
    let (page, kv_heads, kv_dim) = plane_heads(OWNER, batch, planes)?;
    if max_kv_len < page {
        return Err(Error::shape(
            OWNER,
            format!("a {max_kv_len}-key bound is shorter than a {page}-token page"),
        ));
    }
    let phase = if batch.decode {
        Phase::Decode
    } else {
        Phase::Prefill
    };

    let (heads, head_dim) = heads_of(OWNER, "the query", query)?;
    let tokens = query.dims()[0];
    grouped(OWNER, (heads, head_dim), (kv_heads, kv_dim))?;

    // The kernel sees only the table, so a table of another rank or row count would have it
    // read another batch's blocks; the batch's rows are known here, and the refusal names them.
    let rows = batch.rows();
    if block_tables.rank() != 2
        || block_tables.dims()[0] != rows
        || block_tables.dtype() != DType::U32
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "the block table is {} {:?}, u32 [{rows}, blocks] expected: one row per row of \
                 this batch",
                ops::abi::name(block_tables.dtype()),
                block_tables.dims()
            ),
        ));
    }
    if phase == Phase::Decode && (rows == 0 || !tokens.is_multiple_of(rows)) {
        return Err(Error::shape(
            OWNER,
            format!("a decode has a uniform query count per row: {tokens} queries for {rows} rows"),
        ));
    }

    // The plane's element type decides whether the call has scales, so a mismatch in either
    // direction is refused instead of read unscaled. The scales are this layer's own.
    let key_scale = page_scale(planes.0, scales.0)?;
    let value_scale = page_scale(planes.1, scales.1)?;

    compute(PagedAttentionCall {
        query,
        batch,
        planes,
        tables: (block_tables, workspace),
        phase,
        softmax_scale,
        window,
        scales: (key_scale, value_scale),
    })
}

/// A checked call of [`paged_attention`]: `planes` are the layer's keys and values, `tables`
/// the rows' block tables and the kernel's workspace, and `scales` the planes' block scales
/// when they are E4M3.
struct PagedAttentionCall<'t> {
    query: &'t Tensor,
    batch: &'t TokenBatch,
    planes: (&'t Tensor, &'t Tensor),
    tables: (&'t Tensor, &'t Tensor),
    phase: Phase,
    softmax_scale: f32,
    window: Option<u32>,
    scales: (Option<&'t Tensor>, Option<&'t Tensor>),
}

impl PagedAttentionCall<'_> {
    const OWNER: &'static str = "paged_attention";
}

impl Fused for PagedAttentionCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.query.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let attended = paged_formula(&self)?;
        Ok(attended.to_dtype(self.query.dtype())?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self {
            query,
            batch,
            planes: (key, value),
            tables: (block_tables, workspace),
            phase,
            softmax_scale,
            window,
            scales: (key_scale, value_scale),
        } = self;

        let out = ops::empty(query.shape(), query.dtype())?;
        // The phase is the batch's, because a prefill reads a whole sequence and a decode one
        // token; the call's key names it with the element types, the head and the page, which
        // a kernel is compiled for.
        ops::call::<PagedAttention>(Args {
            query: ops::operand(query)?,
            key: ops::operand(key)?,
            value: ops::operand(value)?,
            key_scale: key_scale.map(ops::operand).transpose()?,
            value_scale: value_scale.map(ops::operand).transpose()?,
            page_table: ops::operand(block_tables)?,
            seq_lens: ops::operand(&batch.seq_lens)?,
            cum_seq_lens_q: ops::operand(&batch.query_offsets)?,
            out: ops::operand(&out)?,
            workspace: ops::operand(workspace)?,
            phase,
            scale: softmax_scale,
            window_left: window_left(window),
            causal: true,
        })?;
        Ok(out)
    }
}

/// The FP32 result of a checked [`paged_attention`] on CPU tensors, before its one rounding.
fn paged_formula(call: &PagedAttentionCall<'_>) -> Result<Tensor> {
    let &PagedAttentionCall {
        query,
        batch,
        planes: (key, value),
        tables: (block_tables, _),
        phase,
        softmax_scale,
        window,
        scales: (key_scale, value_scale),
    } = call;
    let (tokens, rows) = (query.dims()[0], batch.rows());
    let page = batch.page_size;
    let capacity = block_tables.dims()[1] * page as usize;

    // 1. The slot of every key a row may hold: its page's entry of the table, then the place
    //    within the page. A place the row has not stored reads slot zero and is never visible.
    let place = Tensor::arange(0_u32, capacity as u32, &Device::Cpu)?;
    let page_slot = integer(page, &place)?;
    let slots = block_tables
        .index_select(&place.broadcast_div(&page_slot)?, 1)?
        .broadcast_mul(&page_slot)?
        .broadcast_add(&place.broadcast_remainder(&integer(page, &place)?)?)?;
    let stored = place
        .unsqueeze(0)?
        .broadcast_lt(&batch.seq_lens.reshape((rows, 1))?)?;
    let slots = stored
        .where_cond(&slots, &slots.zeros_like()?)?
        .flatten_all()?;

    // 2. The row and the position of each query. A prefill's query is one of its row's last
    //    tokens; a token past the last row is the bucket's padding and sees nothing.
    let seq_lens = batch.seq_lens.to_dtype(DType::I64)?;
    let (row, position, live) = match phase {
        Phase::Decode => {
            let q_len = (tokens / rows) as i64;
            if q_len == 1 {
                (
                    Tensor::arange(0_i64, rows as i64, &Device::Cpu)?,
                    (seq_lens - 1.0)?,
                    None,
                )
            } else {
                let token = Tensor::arange(0_i64, tokens as i64, &Device::Cpu)?;
                let q_len_t = Tensor::full(q_len, tokens, &Device::Cpu)?;
                let row = token.broadcast_div(&q_len_t)?;
                let offset_in_row = token.broadcast_remainder(&q_len_t)?;
                let position = (seq_lens.index_select(&row, 0)? - q_len as f64 + offset_in_row)?;
                (row, position, None)
            }
        }
        Phase::Prefill => {
            let offsets = batch.query_offsets.to_dtype(DType::I64)?;
            let ends = offsets.narrow(0, 1, rows)?;
            let token = Tensor::arange(0_i64, tokens as i64, &Device::Cpu)?;
            let counted = token
                .unsqueeze(1)?
                .broadcast_ge(&ends.unsqueeze(0)?)?
                .to_dtype(DType::I64)?
                .sum(1)?;

            let row = counted.minimum((rows - 1) as f64)?;
            let before_end = (token - ends.index_select(&row, 0)?)?;
            let position = (seq_lens.index_select(&row, 0)? + before_end)?;
            (row, position, Some(counted.lt(rows as f64)?))
        }
    };

    // 3. Each query's keys and values, decoded: an E4M3 page times its own scale.
    let gathered = |plane: &Tensor, scale: Option<&Tensor>| -> Result<Tensor> {
        let (pages, _, kv_heads, head_dim) = plane.dims4()?;
        let mut decoded = plane.to_dtype(ACCUMULATE)?;
        if let Some(scale) = scale {
            decoded = decoded.broadcast_mul(scale)?;
        }

        Ok(decoded
            .reshape((pages * page as usize, kv_heads, head_dim))?
            .index_select(&slots, 0)?
            .reshape((rows, capacity, kv_heads, head_dim))?
            .index_select(&row, 0)?)
    };
    let key = gathered(key, key_scale)?;
    let value = gathered(value, value_scale)?;

    // 4. A query sees the keys up to its own position, which its row has stored.
    let mut visible = causal_mask(&position, &place.to_dtype(DType::I64)?, window)?;
    if let Some(live) = live {
        visible = visible.broadcast_mul(&live.unsqueeze(1)?)?;
    }

    attend(
        &query.to_dtype(ACCUMULATE)?,
        &key,
        &value,
        &visible,
        softmax_scale,
    )
}

/// Writes the batch's `key` and `value`, `[tokens, kv_heads, head_dim]` each, into one layer of an
/// appended context, in place: token `t` into slot `slot_mapping[t]` of both of the layer's
/// `planes`, `[blocks, page_size, kv_heads, head_dim]` keys and values, raising the flag of every
/// block that receives a row in `flags`, `[blocks, 1, 1, 1]` U8 of each plane. `scales` are the
/// planes' `[blocks, 1, 1, 1]` F32 block scales, each present exactly when its plane is E4M3. A slot
/// of [`NO_SLOT`] writes nothing.
///
/// The planes' element type decides the write. Dense planes, BF16, F16 or F32 in both, receive
/// the rows rounded once into their type, to nearest even, both planes in one launch: planes of
/// the projections' own type receive them as they are, and a BF16 model's F16 cache receives
/// each element at F16's nearest value. The rounding is the scatter's own store, so a cache of
/// another type than the projections costs no pass of its own. E4M3 planes receive the rows
/// quantized, one launch per plane, each page by its own scale:
///
/// ```text
/// proposed = max(|rows written to the page|) / 448
/// scale    = max(scale, proposed) for an initialized page, and proposed otherwise
/// page     = e4m3(page · old scale / scale)             when an initialized page's scale grew
/// row      = e4m3(clamp(row / scale, ±448))
/// ```
///
/// so the rows a page already holds keep their decoded values, and the scale and the flag are
/// written with the rows.
///
/// # Errors
///
/// A cache of another page size than the batch's, projections that are not the batch's tokens
/// of the planes' heads, that are strided views (the kernels address a token's row from the
/// tensor's first element) or that differ in type, planes that are neither one dense type in
/// both nor E4M3 in both, an E4M3 plane without its page scales, or the operator's refusal.
pub fn kv_write_(
    batch: &TokenBatch,
    planes: (&Tensor, &Tensor),
    flags: (&Tensor, &Tensor),
    scales: (Option<&Tensor>, Option<&Tensor>),
    key: &Tensor,
    value: &Tensor,
) -> Result<()> {
    const OWNER: &str = KvWriteCall::OWNER;

    let (page, heads, head_dim) = plane_heads(OWNER, batch, planes)?;
    let row = [batch.tokens(), heads as usize, head_dim as usize];

    for (name, projection) in [("key", key), ("value", value)] {
        if projection.dims() != row {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the {name} is {:?}, {row:?} expected: the batch's tokens of the cache's \
                     heads",
                    projection.dims()
                ),
            ));
        }

        // Each token's `heads * head_dim` elements must be contiguous within its row; the token
        // stride along axis 0 may exceed `heads * head_dim` (for example a slice of a fused
        // QKV+gate projection).
        let strides = projection.stride();
        if strides[2] != 1 || (heads > 1 && strides[1] != head_dim as usize) {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the {name} of {:?} has strides {strides:?}: each token's {heads} heads of \
                     {head_dim} must be contiguous",
                    projection.dims()
                ),
            ));
        }
    }
    let slots = &batch.slot_mapping;
    if slots.dims() != [row[0]] || slots.dtype() != DType::U32 {
        return Err(Error::shape(
            OWNER,
            format!(
                "the slot mapping is {} {:?}, one u32 slot per token expected",
                ops::abi::name(slots.dtype()),
                slots.dims()
            ),
        ));
    }

    // Both writes take one source type for the keys and the values, as each kernel is compiled
    // for one.
    if key.dtype() != value.dtype() {
        return Err(Error::shape(
            OWNER,
            format!(
                "the keys are {} and the values {}: the cache write reads one element type",
                ops::abi::name(key.dtype()),
                ops::abi::name(value.dtype())
            ),
        ));
    }

    // Dense planes of one type are a scatter of both planes in one launch, rounding into the
    // planes' type, and E4M3 planes are the quantizing write. Planes of two types, or of a type
    // that is neither, have no kernel that fills them and no reader that could interpret them.
    let dense = |dtype| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
    match (planes.0.dtype(), planes.1.dtype()) {
        (DType::F8E4M3, DType::F8E4M3) => {
            return write_scaled(planes, flags, scales, slots, page, key, value);
        }
        (keys, values) if keys == values && dense(keys) => {}
        (keys, values) => {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the cache is {} keys and {} values over {} projections: a cache is bf16, \
                     f16 or f32 in both planes, or E4M3 in both",
                    ops::abi::name(keys),
                    ops::abi::name(values),
                    ops::abi::name(key.dtype())
                ),
            ));
        }
    }

    compute(KvWriteCall {
        planes,
        flags,
        slots,
        page,
        projections: (key, value),
    })
}

/// A checked call of [`kv_write_`] into dense planes of one type: `projections` are the keys and
/// the values written.
struct KvWriteCall<'t> {
    planes: (&'t Tensor, &'t Tensor),
    flags: (&'t Tensor, &'t Tensor),
    slots: &'t Tensor,
    page: u32,
    projections: (&'t Tensor, &'t Tensor),
}

impl KvWriteCall<'_> {
    const OWNER: &'static str = "kv_write_";
}

impl Fused for KvWriteCall<'_> {
    type Output = ();

    fn device(&self) -> &Device {
        self.projections.0.device()
    }

    fn cpu(self) -> Result<()> {
        let Self {
            planes,
            flags,
            slots,
            page,
            projections: (key, value),
        } = self;

        for (plane, flags, rows) in [(planes.0, flags.0, key), (planes.1, flags.1, value)] {
            // The kernel's store: each element rounded once, to nearest even, from its exact
            // value into the plane's type, which leaves a row of the plane's own type as it is.
            scatter_rows(plane, slots, &rows.contiguous()?.to_dtype(plane.dtype())?)?;
            raise_flags(flags, &pages_of(slots, page)?)?;
        }
        Ok(())
    }

    fn launch(self) -> Result<()> {
        let Self {
            planes,
            flags,
            slots,
            projections: (key, value),
            ..
        } = self;

        ops::call::<KvWrite>(kv::Args {
            key: ops::operand(key)?,
            value: ops::operand(value)?,
            key_cache: ops::operand(planes.0)?,
            value_cache: ops::operand(planes.1)?,
            slots: ops::operand(slots)?,
            key_initialized: ops::operand(flags.0)?,
            value_initialized: ops::operand(flags.1)?,
        })?;
        Ok(())
    }
}

/// The quantizing write into E4M3 `planes`, with their `flags` and `scales`: one launch per
/// plane, each with the block scales its reader multiplies back.
fn write_scaled(
    planes: (&Tensor, &Tensor),
    flags: (&Tensor, &Tensor),
    scales: (Option<&Tensor>, Option<&Tensor>),
    slots: &Tensor,
    page: u32,
    key: &Tensor,
    value: &Tensor,
) -> Result<()> {
    let (tokens, heads, head_dim) = key.dims3()?;

    for (name, plane, scale, flags, source) in [
        ("key", planes.0, scales.0, flags.0, key),
        ("value", planes.1, scales.1, flags.1, value),
    ] {
        // A reader of an E4M3 plane multiplies by a scale this write must have stored, in the
        // reader's own buffer.
        let scale = scale.ok_or_else(|| {
            Error::shape(
                ScaledWriteCall::OWNER,
                format!(
                    "the {name} cache is {} and has no page scale",
                    ops::abi::name(plane.dtype())
                ),
            )
        })?;
        // Pass 3D `[tokens, heads, head_dim]` directly when strided on axis 0 (for example from a
        // fused QKV projection) to avoid a D2D copy; contiguous tensors keep the 2D shape.
        let rows = if source.is_contiguous() {
            source.reshape((tokens, heads * head_dim))?
        } else {
            source.clone()
        };

        compute(ScaledWriteCall {
            plane,
            scale,
            flags,
            slots,
            rows: &rows,
            page,
        })?;
    }
    Ok(())
}

/// A checked quantizing write of [`kv_write_`] into one E4M3 plane: `rows` are its projection's
/// `[tokens, width]` or `[tokens, heads, head_dim]` rows, and `scale` and `flags` the plane's
/// page scales and flags.
struct ScaledWriteCall<'t> {
    plane: &'t Tensor,
    scale: &'t Tensor,
    flags: &'t Tensor,
    slots: &'t Tensor,
    rows: &'t Tensor,
    page: u32,
}

impl ScaledWriteCall<'_> {
    const OWNER: &'static str = "kv_write_";
}

impl Fused for ScaledWriteCall<'_> {
    type Output = ();

    fn device(&self) -> &Device {
        self.rows.device()
    }

    fn cpu(self) -> Result<()> {
        let rows = if self.rows.rank() == 2 {
            self.rows.contiguous()?
        } else {
            let (tokens, heads, head_dim) = self.rows.dims3()?;
            self.rows
                .contiguous()?
                .reshape((tokens, heads * head_dim))?
        };
        write_scaled_formula(
            self.plane, self.scale, self.flags, self.slots, &rows, self.page,
        )
    }

    fn launch(self) -> Result<()> {
        ops::call::<KvWriteScaled>(kv::ScaledWriteArgs {
            source: ops::operand(self.rows)?,
            slots: ops::operand(self.slots)?,
            scales: ops::operand(self.scale)?,
            cache: ops::operand(self.plane)?,
            initialized: ops::operand(self.flags)?,
        })?;
        Ok(())
    }
}

/// The page of each slot of `slots`, `[tokens]` U32, with [`NO_SLOT`] kept as it is.
fn pages_of(slots: &Tensor, page: u32) -> Result<Tensor> {
    let stored = slots.broadcast_ne(&integer(NO_SLOT, slots)?)?;
    let pages = slots.broadcast_div(&integer(page, slots)?)?;

    Ok(stored.where_cond(&pages, slots)?)
}

/// `plane`, a contiguous CPU tensor of the cache, in `shape` over the same storage: what an
/// in-place write through the view changes is the plane's.
fn plane_view(plane: &Tensor, shape: impl Into<Shape>) -> Result<Tensor> {
    if !plane.is_contiguous() {
        return Err(Error::shape(
            "kv_write_",
            format!("a cache plane of {:?} is not contiguous", plane.dims()),
        ));
    }
    Ok(plane.reshape(shape.into())?)
}

/// Writes `rows`, `[tokens, kv_heads, head_dim]` or `[tokens, width]` in the plane's element
/// type, into the slots `slots` of the CPU plane `plane`, in place. An index of [`NO_SLOT`] is
/// one the scatter skips.
fn scatter_rows(plane: &Tensor, slots: &Tensor, rows: &Tensor) -> Result<()> {
    let tokens = slots.elem_count();
    let width = rows.elem_count() / tokens.max(1);
    let index = slots
        .unsqueeze(1)?
        .broadcast_as((tokens, width))?
        .contiguous()?;

    plane_view(plane, (plane.elem_count() / width.max(1), width))?.scatter_set(
        &index,
        &rows.reshape((tokens, width))?,
        0,
    )?;
    Ok(())
}

/// Raises the flag of each page `pages` names, `[entries]` U32 with [`NO_SLOT`] for none, in
/// the CPU flags `flags`, `[pages, 1, 1, 1]` U8, in place.
fn raise_flags(flags: &Tensor, pages: &Tensor) -> Result<()> {
    let raised = Tensor::ones(pages.elem_count(), DType::U8, &Device::Cpu)?;

    plane_view(flags, flags.elem_count())?.scatter_set(pages, &raised, 0)?;
    Ok(())
}

/// `x`, FP32, rounded to E4M3 after the clamp that keeps a value the format cannot hold from
/// becoming an infinity.
fn e4m3(x: &Tensor) -> Result<Tensor> {
    let limit = f64::from(E4M3_MAX);

    Ok(x.clamp(-limit, limit)?.to_dtype(DType::F8E4M3)?)
}

/// The quantizing write of [`kv_write_`] into one CPU plane: `rows` is `[tokens, width]`, the
/// plane `[pages, page, kv_heads, head_dim]` E4M3, and `scales` and `flags` its `[pages, 1, 1,
/// 1]` page scales and flags.
fn write_scaled_formula(
    plane: &Tensor,
    scales: &Tensor,
    flags: &Tensor,
    slots: &Tensor,
    rows: &Tensor,
    page: u32,
) -> Result<()> {
    let pages = plane.dims()[0];
    let width = rows.dims()[1];
    let page_width = page as usize * width;
    let rows = rows.to_dtype(ACCUMULATE)?;

    let page_ids = Tensor::arange(0_u32, pages as u32, &Device::Cpu)?;
    let none = Tensor::full(NO_SLOT, pages, &Device::Cpu)?;
    let stored = slots.broadcast_ne(&integer(NO_SLOT, slots)?)?;
    let token_pages = slots.broadcast_div(&integer(page, slots)?)?;

    // 1. Each page's proposal: the largest magnitude among the rows this write brings to it,
    //    floored, over the largest E4M3 magnitude.
    let brings = page_ids
        .unsqueeze(1)?
        .broadcast_eq(&token_pages.unsqueeze(0)?)?
        .broadcast_mul(&stored.unsqueeze(0)?)?
        .to_dtype(ACCUMULATE)?;
    let largest = rows.abs()?.max(1)?;
    let touched = brings.max(1)?.gt(0.0)?;
    let proposed = brings
        .broadcast_mul(&largest.unsqueeze(0)?)?
        .max(1)?
        .maximum(f64::from(SCALE_FLOOR))?
        .broadcast_div(&scalar(E4M3_MAX)?)?;

    // 2. Each page's scale: the proposal on a fresh page, and never below the stored one,
    //    because the rows already written were divided by it.
    let raised = flags.reshape(pages)?.ne(0.0)?;
    let old = scales.reshape(pages)?;
    let scale = raised.where_cond(&old.maximum(&proposed)?, &proposed)?;

    // 3. The rows an initialized page holds, decoded at its old scale and encoded at the one
    //    it grew to. Every other page keeps its bytes.
    let grew = ((&touched * &raised)? * scale.gt(&old)?)?;
    let per_page = (pages, 1, 1, 1);
    let rewritten = e4m3(
        &plane
            .to_dtype(ACCUMULATE)?
            .broadcast_mul(&old.reshape(per_page)?)?
            .broadcast_div(&scale.reshape(per_page)?)?,
    )?;
    let grown = grew
        .where_cond(&page_ids, &none)?
        .unsqueeze(1)?
        .broadcast_as((pages, page_width))?
        .contiguous()?;
    plane_view(plane, (pages, page_width))?.scatter_set(
        &grown,
        &rewritten.reshape((pages, page_width))?,
        0,
    )?;

    // 4. The rows this write brings, at their page's scale.
    let read_pages = stored.where_cond(&token_pages, &token_pages.zeros_like()?)?;
    let divisor = scale.index_select(&read_pages, 0)?.unsqueeze(1)?;
    scatter_rows(plane, slots, &e4m3(&rows.broadcast_div(&divisor)?)?)?;

    // 5. The scale, then the flag, of every page that received a row.
    let written = touched.where_cond(&page_ids, &none)?;
    plane_view(scales, pages)?.scatter_set(&written, &scale, 0)?;
    raise_flags(flags, &written)
}
