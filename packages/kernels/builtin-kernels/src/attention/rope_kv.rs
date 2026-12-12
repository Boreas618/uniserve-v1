//! Fused attention pre-processing kernels (`rope_kv_stage` and multi-layer `rope_kv_write`):
//! per-head Q/K RMSNorm + optional RoPE + paged KV cache write + verification query staging in
//! single Blackwell/Hopper PDL CUDA launches (`fused_attention.cu`), with exact fallbacks.

use hlse::compute::{self, Arg, Grid, Value};
use hlse::context::{self, Pages};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};
use layers::ops::{
    DEFAULT_SPAN, KEYS, RopeKvStage, RopeKvStageArgs, RopeKvWrite, RopeKvWriteArgs, VALUES,
};

use crate::triton::{contiguous_strides, copy};

use super::kv_write::{owned, validate_owned_tables, write};
use super::paged::stage;
use super::{
    AttentionTactic, FUSED_ATTENTION, Phase, fast_div_u31, flags, heads_of, plane_of, scale_of,
    slot_column, stated, trtllm_matches, trtllm_unit_fp8, word,
};

/// Selects the `fused_attention.cu` `head_dim=128` `rope_kv_stage` kernel symbol from its
/// `(owned, weight_f32, unit_fp8, query_fp8, tier)` coordinates.
fn rope_kv_stage_128_kernel(
    owned: bool,
    weight_f32: bool,
    unit_fp8: bool,
    query_fp8: bool,
    tier: u8,
) -> &'static str {
    macro_rules! tiers {
        ($prefix:expr) => {
            [
                $prefix,
                concat!($prefix, "_w4"),
                concat!($prefix, "_v16_w4"),
            ]
        };
    }
    macro_rules! weights {
        ($owned:literal) => {
            [
                [
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_bf16w_bf16kv")),
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_bf16w_fp8kv")),
                    tiers!(concat!(
                        "hlse_rope_kv_stage_128",
                        $owned,
                        "_bf16w_fp8kv_fp8q"
                    )),
                ],
                [
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_f32w_bf16kv")),
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_f32w_fp8kv")),
                    tiers!(concat!(
                        "hlse_rope_kv_stage_128",
                        $owned,
                        "_f32w_fp8kv_fp8q"
                    )),
                ],
            ]
        };
    }
    const TABLE: [[[[&str; 3]; 3]; 2]; 2] = [weights!(""), weights!("_owned")];
    let cache = match (unit_fp8, query_fp8) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    TABLE[usize::from(owned)][usize::from(weight_f32)][cache][usize::from(tier.min(2))]
}

/// Selects the `fused_attention.cu` `head_dim=128` multi-layer `rope_kv_write` kernel symbol.
fn rope_kv_write_multi_128_kernel(weight_f32: bool, unit_fp8: bool, tier: u8) -> &'static str {
    macro_rules! tiers {
        ($prefix:literal) => {
            [
                $prefix,
                concat!($prefix, "_w4"),
                concat!($prefix, "_v16_w4"),
            ]
        };
    }
    const TABLE: [[[&str; 3]; 2]; 2] = [
        [
            tiers!("hlse_rope_kv_write_multi_128_bf16w_bf16kv"),
            tiers!("hlse_rope_kv_write_multi_128_bf16w_fp8kv"),
        ],
        [
            tiers!("hlse_rope_kv_write_multi_128_f32w_bf16kv"),
            tiers!("hlse_rope_kv_write_multi_128_f32w_fp8kv"),
        ],
    ];
    TABLE[usize::from(weight_f32)][usize::from(unit_fp8)][usize::from(tier.min(2))]
}

/// Validates that `cos` and `sin` are either both bound or both unbound.
fn validate_rope_pair(operator: &str, cos: &Tensor, sin: &Tensor) -> Result<bool> {
    match (cos.is_bound(), sin.is_bound()) {
        (true, true) => Ok(true),
        (false, false) => Ok(false),
        _ => Err(Error::new(format!(
            "{operator}: the cosine and sine factors are bound together or not at all"
        ))),
    }
}

/// Whether `(cos, sin)` satisfy the layout and pair-count requirements of the SM90+
/// `head_dim == 128` fused RoPE+KV CUDA kernels.
fn rope_ok_128(
    has_rope: bool,
    cos: &Tensor,
    sin: &Tensor,
    tokens: usize,
    pairs: usize,
    interleaved: bool,
) -> bool {
    !has_rope
        || (cos.dtype() == DType::F32
            && sin.dtype() == DType::F32
            && cos.shape() == [tokens, pairs]
            && sin.shape() == [tokens, pairs]
            && cos.strides() == [pairs, 1]
            && sin.strides() == [pairs, 1]
            && pairs > 0
            && 2 * pairs <= 128
            && (interleaved || pairs.is_multiple_of(4)))
}

/// Encodes `(has_rope, interleaved)` as `fused_attention.cu`'s `ROPE_MODE` constant.
const fn rope_mode_code(has_rope: bool, interleaved: bool) -> usize {
    if !has_rope {
        0
    } else if interleaved {
        2
    } else {
        1
    }
}

/// Selects the SM90+ `head_dim == 128` kernel tier (`0` = 1-warp/32-lane for `tokens < 64`,
/// `1` = 4-warp/32-lane for `64..256`, `2` = 4-warp/16-lane `v16` for `tokens >= 256` with
/// 128-bit IO alignment).
fn fast_128_tier(
    tokens: usize,
    aligned_8: bool,
    has_rope: bool,
    interleaved: bool,
    pairs: usize,
) -> u8 {
    let v16_ok = tokens >= 256
        && aligned_8
        && (!has_rope
            || (interleaved && pairs.is_multiple_of(4))
            || (!interleaved && pairs.is_multiple_of(8)));
    if v16_ok {
        2
    } else if tokens >= 64 {
        1
    } else {
        0
    }
}

/// Launch grid for an SM90+ `head_dim == 128` kernel at `tier`.
fn fast_128_grid(tier: u8, tokens: usize, head_groups: usize) -> Grid {
    match tier {
        2 => Grid::new([tokens.div_ceil(8), head_groups, 1]),
        1 => Grid::new([tokens.div_ceil(4), head_groups, 1]),
        _ => Grid::new([tokens, head_groups, 1]),
    }
}

/// Validated dimensions and staging plan shared across the `rope_kv_stage` backends.
#[derive(Clone, Copy)]
struct StagePlan {
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    page: usize,
    pairs: usize,
    stage_span: usize,
}

/// SM90+ fused `head_dim == 128` `rope_kv_stage` launch (BF16 or unit-scale FP8 cache, optional
/// unit-scale FP8 staged queries, optional inline slot-ownership check).
fn launch_rope_kv_stage_128(
    a: RopeKvStageArgs<'_>,
    (keys, values): (&mut Pages, &mut Pages),
    plan: StagePlan,
    (unit_fp8, query_fp8): (bool, bool),
) -> Result<()> {
    const NAME: &str = "rope_kv_stage";

    let has_query = plan.q_heads > 0;
    let has_rope = a.cos.is_bound();
    let check_slots = a.slots.is_bound();
    let placed = (
        stated(a.lengths, &values.lengths),
        stated(a.offsets, &values.offsets),
        stated(a.queries, &values.queries),
    );
    let owned_dims = if check_slots {
        Some(validate_owned_tables(
            NAME,
            a.slots,
            keys,
            placed,
            plan.tokens,
        )?)
    } else {
        slot_column(NAME, "slots", &keys.slots, plan.tokens)?;
        None
    };

    let staged_q_dtype = if query_fp8 { DType::Fp8 } else { DType::Bf16 };
    let mut out_opt = a.out;
    let mut allocated = if has_query && !out_opt.as_deref().is_some_and(Tensor::is_bound) {
        Some(Tensor::temporary(
            &[plan.tokens, plan.q_heads, 128],
            staged_q_dtype,
        ))
    } else {
        None
    };

    let cache_strides = keys.blocks.strides();
    let num_pages = keys.blocks.shape()[0].min(values.blocks.shape()[0]);
    let q_stride = if has_query { a.query.strides()[0] } else { 0 };
    let k_stride = a.key.strides()[0];
    let v_stride = a.value.strides()[0];
    let weight_f32 = a.key_weight.dtype() == DType::F32;
    let rope_mode = rope_mode_code(has_rope, a.interleaved);
    let aligned_8 = (!has_query || q_stride.is_multiple_of(8))
        && k_stride.is_multiple_of(8)
        && v_stride.is_multiple_of(8)
        && cache_strides[0].is_multiple_of(8)
        && cache_strides[1].is_multiple_of(8)
        && cache_strides[2].is_multiple_of(8);
    let tier = fast_128_tier(plan.tokens, aligned_8, has_rope, a.interleaved, plan.pairs);
    let kernel_name = rope_kv_stage_128_kernel(check_slots, weight_f32, unit_fp8, query_fp8, tier);
    let grid = fast_128_grid(tier, plan.tokens, plan.q_heads + plan.kv_heads);
    let module = compute::module(
        FUSED_ATTENTION,
        &[
            ("KERNEL", Value::Text(kernel_name)),
            ("ROPE_MODE", Value::Integer(rope_mode as i64)),
            ("CENTRED", Value::Integer(i64::from(a.centred))),
        ],
    )?;

    let Pages {
        blocks: ref mut key_blocks,
        written: ref mut key_written,
        scales: ref mut key_scales,
        tables: ref key_tables,
        writable: ref key_writable,
        slots: ref key_slots,
        ..
    } = *keys;
    let Pages {
        blocks: ref mut value_blocks,
        written: ref mut value_written,
        scales: ref mut value_scales,
        queries: ref value_queries,
        offsets: ref value_offsets,
        lengths: ref value_lengths,
        ..
    } = *values;
    let queries_col = stated(a.queries, value_queries);
    let slots_col = if check_slots { a.slots } else { key_slots };
    let (query_arg, query_weight_arg, staged_q_arg) = if has_query {
        let staged_q = match allocated.as_mut() {
            Some(tmp) => tmp,
            None => out_opt.as_deref_mut().ok_or_else(|| {
                Error::new(format!("{NAME}: missing query output for bound query"))
            })?,
        };
        (
            Arg::Read(a.query),
            Arg::Read(a.query_weight),
            Arg::Write(staged_q),
        )
    } else {
        (Arg::from(0), Arg::from(0), Arg::from(0))
    };
    let (cos_arg, sin_arg) = if has_rope {
        (Arg::Read(a.cos), Arg::Read(a.sin))
    } else {
        (Arg::from(0), Arg::from(0))
    };
    let (key_scale_arg, value_scale_arg) = if unit_fp8 {
        (Arg::Write(key_scales), Arg::Write(value_scales))
    } else {
        (Arg::from(0), Arg::from(0))
    };
    let (page_mul, page_shift) = fast_div_u31(plan.page);
    let (span_mul, span_shift) = fast_div_u31(plan.stage_span);
    let mut launch_args = vec![
        query_arg,
        Arg::Read(a.key),
        Arg::Read(a.value),
        query_weight_arg,
        Arg::Read(a.key_weight),
        cos_arg,
        sin_arg,
        Arg::Read(queries_col),
        Arg::Read(slots_col),
        staged_q_arg,
        Arg::Write(key_blocks),
        Arg::Write(value_blocks),
        Arg::Write(key_written),
        Arg::Write(value_written),
        key_scale_arg,
        value_scale_arg,
        Arg::from(q_stride),
        Arg::from(k_stride),
        Arg::from(v_stride),
        Arg::from(cache_strides[0]),
        Arg::from(cache_strides[1]),
        Arg::from(cache_strides[2]),
        Arg::from(num_pages),
        Arg::from(word(NAME, "tokens", plan.tokens)?),
        Arg::from(word(NAME, "q_heads", plan.q_heads)?),
        Arg::from(word(NAME, "pairs", plan.pairs)?),
        Arg::from(word(NAME, "page", plan.page)?),
        Arg::from(page_mul),
        Arg::from(page_shift),
        Arg::from(word(NAME, "span", plan.stage_span)?),
        Arg::from(span_mul),
        Arg::from(span_shift),
        Arg::from(rope_mode),
        Arg::from(usize::from(a.centred)),
        Arg::from(a.eps),
    ];
    if let Some((table_rows, table_width)) = owned_dims {
        let offsets_col = stated(a.offsets, value_offsets);
        let lengths_col = stated(a.lengths, value_lengths);
        launch_args.extend([
            Arg::Read(key_tables),
            Arg::Read(key_writable),
            Arg::Read(offsets_col),
            Arg::Read(lengths_col),
            Arg::from(word(NAME, "table_rows", table_rows)?),
            Arg::from(table_width),
        ]);
    }
    compute::launch(&module, grid, &mut launch_args)?;
    if let Some(tmp) = allocated
        && let Some(out) = out_opt
    {
        *out = tmp;
    }
    Ok(())
}

/// SM90+ general BF16 `rope_kv_stage` launch for non-128 head widths (`head_dim <= 512`, with
/// dedicated `head_dim == 256` vector kernels).
fn launch_rope_kv_stage_bf16(
    a: RopeKvStageArgs<'_>,
    (keys, values): (&mut Pages, &mut Pages),
    slots: &Tensor,
    plan: StagePlan,
) -> Result<()> {
    const NAME: &str = "rope_kv_stage";

    let out_slot = a
        .out
        .ok_or_else(|| Error::new(format!("{NAME}: missing query output for bound query")))?;
    let mut allocated = if out_slot.is_bound() {
        None
    } else {
        Some(Tensor::temporary(
            &[plan.tokens, plan.q_heads, plan.head_dim],
            DType::Bf16,
        ))
    };
    let staged_q = match allocated.as_mut() {
        Some(tmp) => tmp,
        None => {
            if out_slot.shape() != [plan.tokens, plan.q_heads, plan.head_dim]
                || out_slot.dtype() != DType::Bf16
            {
                return Err(Error::new(format!(
                    "{NAME}: out is {:?} of {:?}, [{}, {}, {}] bf16 expected",
                    out_slot.shape(),
                    out_slot.dtype(),
                    plan.tokens,
                    plan.q_heads,
                    plan.head_dim
                )));
            }
            &mut *out_slot
        }
    };
    let cache_strides = keys.blocks.strides();
    let q_stride = a.query.strides()[0];
    let k_stride = a.key.strides()[0];
    let v_stride = a.value.strides()[0];
    let fast_256 = plan.head_dim == 256
        && plan.pairs.is_multiple_of(8)
        && plan.pairs <= 128
        && q_stride.is_multiple_of(8)
        && k_stride.is_multiple_of(8)
        && v_stride.is_multiple_of(8)
        && cache_strides[0].is_multiple_of(8)
        && cache_strides[1].is_multiple_of(8)
        && cache_strides[2].is_multiple_of(8);
    let (kernel_name, grid) = if fast_256 && plan.tokens >= 64 && plan.tokens.is_multiple_of(4) {
        (
            "hlse_rope_kv_stage_256_w4_bf16",
            Grid::new([plan.tokens / 4, plan.q_heads + plan.kv_heads, 1]),
        )
    } else if fast_256 {
        (
            "hlse_rope_kv_stage_256_bf16",
            Grid::new([plan.tokens, plan.q_heads + plan.kv_heads, 1]),
        )
    } else {
        (
            "hlse_rope_kv_stage_bf16",
            Grid::new([plan.tokens, plan.q_heads + plan.kv_heads, 1]),
        )
    };
    let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
    let Pages {
        blocks: ref mut key_blocks,
        written: ref mut key_written,
        ..
    } = *keys;
    let Pages {
        blocks: ref mut value_blocks,
        written: ref mut value_written,
        queries: ref value_queries,
        ..
    } = *values;
    let queries_col = stated(a.queries, value_queries);
    slot_column(NAME, "slots", slots, plan.tokens)?;
    compute::launch(
        &module,
        grid,
        &mut [
            Arg::Read(a.query),
            Arg::Read(a.key),
            Arg::Read(a.value),
            Arg::Read(a.query_weight),
            Arg::Read(a.key_weight),
            Arg::Read(a.cos),
            Arg::Read(a.sin),
            Arg::Read(queries_col),
            Arg::Read(slots),
            Arg::Write(staged_q),
            Arg::Write(key_blocks),
            Arg::Write(value_blocks),
            Arg::Write(key_written),
            Arg::Write(value_written),
            Arg::from(q_stride),
            Arg::from(k_stride),
            Arg::from(v_stride),
            Arg::from(cache_strides[0]),
            Arg::from(cache_strides[1]),
            Arg::from(cache_strides[2]),
            Arg::from(word(NAME, "q_heads", plan.q_heads)?),
            Arg::from(word(NAME, "kv_heads", plan.kv_heads)?),
            Arg::from(word(NAME, "head_dim", plan.head_dim)?),
            Arg::from(word(NAME, "pairs", plan.pairs)?),
            Arg::from(word(NAME, "page", plan.page)?),
            Arg::from(word(NAME, "span", plan.stage_span)?),
            Arg::from(usize::from(a.centred)),
            Arg::from(a.eps),
        ],
    )?;
    if let Some(tmp) = allocated {
        *out_slot = tmp;
    }
    Ok(())
}

/// Exact fallback `rope_kv_stage` path for non-BF16, scaled-FP8, or wide-head caches.
fn launch_rope_kv_stage_fallback(
    tactic: AttentionTactic,
    a: RopeKvStageArgs<'_>,
    (keys, values): (&mut Pages, &mut Pages),
    slots: &Tensor,
    plan: StagePlan,
) -> Result<()> {
    const NAME: &str = "rope_kv_stage";

    let mut q_tmp = if plan.q_heads > 0 {
        let mut tmp =
            Tensor::temporary(&[plan.tokens, plan.q_heads, plan.head_dim], a.query.dtype());
        copy(a.query, &mut tmp)?;
        Some(tmp)
    } else {
        None
    };
    let mut k_tmp = Tensor::temporary(&[plan.tokens, plan.kv_heads, plan.head_dim], a.key.dtype());
    copy(a.key, &mut k_tmp)?;
    crate::core::launch_qk_norm_rope(
        NAME,
        (q_tmp.as_mut(), &mut k_tmp),
        Some((a.query_weight, a.key_weight)),
        (a.cos, a.sin),
        a.eps,
        (a.centred, a.interleaved, true),
    )?;
    let ahead = a.offsets.is_bound();
    write(NAME, tactic, (&k_tmp, a.value), keys, values, slots, ahead)?;
    if let Some(q_tmp) = q_tmp {
        let out_slot = a
            .out
            .ok_or_else(|| Error::new(format!("{NAME}: missing query output for bound query")))?;
        if plan.stage_span > 1 {
            let queries_col = stated(a.queries, &values.queries);
            if out_slot.is_bound() {
                stage(
                    &q_tmp,
                    out_slot,
                    queries_col,
                    (plan.stage_span, plan.q_heads * plan.head_dim),
                    true,
                )?;
            } else {
                let mut staged =
                    Tensor::temporary(&[plan.tokens, plan.q_heads, plan.head_dim], a.query.dtype());
                stage(
                    &q_tmp,
                    &mut staged,
                    queries_col,
                    (plan.stage_span, plan.q_heads * plan.head_dim),
                    true,
                )?;
                *out_slot = staged;
            }
        } else if out_slot.is_bound() {
            copy(&q_tmp, out_slot)?;
        } else {
            *out_slot = q_tmp;
        }
    }
    Ok(())
}

/// Fuses Q/K per-head RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache write
/// + verification query staging into a single PDL CUDA kernel, with an exact fallback.
pub(super) struct BuiltinRopeKvStage {
    pub(super) tactic: AttentionTactic,
}

impl Kernel<RopeKvStage> for BuiltinRopeKvStage {
    fn launch(&self, mut a: RopeKvStageArgs<'_>) -> Result<()> {
        const NAME: &str = "rope_kv_stage";

        let (tokens, kv_heads, head_dim) = heads_of(NAME, "key", a.key)?;
        let (v_tokens, v_heads, v_dim) = heads_of(NAME, "value", a.value)?;
        if v_tokens != tokens || v_heads != kv_heads || v_dim != head_dim {
            return Err(Error::new(format!(
                "{NAME}: mismatched shapes key={:?}, value={:?}",
                a.key.shape(),
                a.value.shape()
            )));
        }
        let has_query = a.query.is_bound();
        let q_heads = if has_query {
            let (q_tokens, qh, q_dim) = heads_of(NAME, "query", a.query)?;
            if q_tokens != tokens || q_dim != head_dim {
                return Err(Error::new(format!(
                    "{NAME}: mismatched shapes query={:?}, key={:?}, value={:?}",
                    a.query.shape(),
                    a.key.shape(),
                    a.value.shape()
                )));
            }
            if !a.query_weight.is_bound() {
                return Err(Error::new(format!(
                    "{NAME}: query_weight must be bound when query is present"
                )));
            }
            qh
        } else {
            0
        };
        let has_rope = validate_rope_pair(NAME, a.cos, a.sin)?;
        if tokens == 0 {
            if has_query
                && let Some(out) = a.out.as_deref_mut()
                && !out.is_bound()
            {
                *out = Tensor::temporary(&[0, q_heads, head_dim], a.query.dtype());
            }
            return Ok(());
        }
        if has_query && a.out.is_none() {
            return Err(Error::new(format!(
                "{NAME}: out must be provided when query is present"
            )));
        }

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let mut values = context::pages(a.present, a.layer, VALUES)?;
        let (page, cache_kv_heads, cache_dim) = plane_of(NAME, "keys", &keys)?;
        if plane_of(NAME, "values", &values)? != (page, cache_kv_heads, cache_dim)
            || (cache_kv_heads, cache_dim) != (kv_heads, head_dim)
        {
            return Err(Error::new(format!(
                "{NAME}: KV heads ({kv_heads}, {head_dim}) do not match cache planes {:?} / {:?}",
                keys.blocks.shape(),
                values.blocks.shape()
            )));
        }
        flags(NAME, "keys", &keys)?;
        flags(NAME, "values", &values)?;
        scale_of(NAME, "keys", &keys)?;
        scale_of(NAME, "values", &values)?;

        let effective_span = if a.span == DEFAULT_SPAN {
            keys.span
        } else {
            a.span
        };
        let pairs = if has_rope { a.cos.width() } else { 0 };
        let capability = crate::triton::capability_major();
        let cache_dtype = keys.blocks.dtype();
        let unit_fp8 = trtllm_unit_fp8(
            self.tactic,
            capability,
            a.key.dtype(),
            cache_dtype,
            head_dim,
            page,
        );
        // Emit unit-scale FP8 E4M3 queries when trtllm-gen serves `(E4M3 Q, E4M3 KV, BF16 O)`
        // in both prefill and decode so every subsequent `StagedAttention` call stays on native
        // FP8 Tensor Core FMHA (`QkvE4m3OBfloat16`, Kv256 tiles) without a Triton fallback.
        let fp8_q_ok = has_query
            && head_dim == 128
            && unit_fp8
            && trtllm_matches(
                capability,
                (DType::Fp8, DType::Fp8, DType::Bf16),
                head_dim,
                page,
                Phase::Prefill,
            )
            && trtllm_matches(
                capability,
                (DType::Fp8, DType::Fp8, DType::Bf16),
                head_dim,
                page,
                Phase::Decode,
            );
        let query_fp8 = match a.out.as_deref() {
            Some(out) if out.is_bound() => out.dtype() == DType::Fp8 && fp8_q_ok,
            _ => fp8_q_ok,
        };
        let stage_span = if has_query
            && effective_span > 1
            && self.tactic == AttentionTactic::Trtllm
            && trtllm_matches(
                capability,
                (
                    if query_fp8 {
                        DType::Fp8
                    } else {
                        a.query.dtype()
                    },
                    cache_dtype,
                    a.query.dtype(),
                ),
                head_dim,
                page,
                Phase::Decode,
            ) {
            effective_span
        } else {
            0
        };

        let plan = StagePlan {
            tokens,
            q_heads,
            kv_heads,
            head_dim,
            page,
            pairs,
            stage_span,
        };
        let cache_strides = keys.blocks.strides();
        let q_stride = if has_query { a.query.strides()[0] } else { 0 };
        let k_stride = a.key.strides()[0];
        let v_stride = a.value.strides()[0];
        let staged_q_dtype = if query_fp8 { DType::Fp8 } else { DType::Bf16 };
        let out_contig = match a.out.as_deref() {
            None => !has_query,
            Some(out) => {
                !out.is_bound()
                    || (out.shape() == [tokens, q_heads, head_dim]
                        && out.dtype() == staged_q_dtype
                        && out.strides() == contiguous_strides(&[tokens, q_heads, head_dim]))
            }
        };
        let query_ok_128 = !has_query
            || (a.query.dtype() == DType::Bf16
                && a.query_weight.dtype() == a.key_weight.dtype()
                && a.query_weight.shape() == [128]
                && a.query_weight.strides() == [1]
                && q_stride.is_multiple_of(4));
        let num_pages = keys.blocks.shape()[0].min(values.blocks.shape()[0]);
        let fast_128 = capability.is_some_and(|major| major >= 9)
            && head_dim == 128
            && query_ok_128
            && a.key.dtype() == DType::Bf16
            && a.value.dtype() == DType::Bf16
            && matches!(a.key_weight.dtype(), DType::F32 | DType::Bf16)
            && a.key_weight.shape() == [128]
            && a.key_weight.strides() == [1]
            && rope_ok_128(has_rope, a.cos, a.sin, tokens, pairs, a.interleaved)
            && (cache_dtype == DType::Bf16 || unit_fp8)
            && values.blocks.dtype() == cache_dtype
            && values.blocks.strides() == cache_strides
            && k_stride.is_multiple_of(4)
            && v_stride.is_multiple_of(4)
            && cache_strides[0].is_multiple_of(4)
            && cache_strides[1].is_multiple_of(4)
            && cache_strides[2].is_multiple_of(4)
            && num_pages
                .checked_mul(page)
                .is_some_and(|s| s <= i64::MAX as usize)
            && out_contig;
        if fast_128 {
            return launch_rope_kv_stage_128(
                a,
                (&mut keys, &mut values),
                plan,
                (unit_fp8, query_fp8),
            );
        }

        let placed = (
            stated(a.lengths, &values.lengths),
            stated(a.offsets, &values.offsets),
            stated(a.queries, &values.queries),
        );
        let slots = owned(NAME, a.slots, &keys, placed, tokens)?;
        let fast_bf16 = capability.is_some_and(|major| major >= 9)
            && has_query
            && has_rope
            && !a.interleaved
            && a.query.dtype() == DType::Bf16
            && a.key.dtype() == DType::Bf16
            && a.value.dtype() == DType::Bf16
            && a.query_weight.dtype() == DType::Bf16
            && a.key_weight.dtype() == DType::Bf16
            && a.cos.dtype() == DType::F32
            && a.sin.dtype() == DType::F32
            && cache_dtype == DType::Bf16
            && values.blocks.dtype() == DType::Bf16
            && values.blocks.strides() == cache_strides
            && a.query_weight.strides() == [1]
            && a.key_weight.strides() == [1]
            && a.cos.strides() == [pairs, 1]
            && a.sin.strides() == [pairs, 1]
            && head_dim <= 512
            && pairs > 0
            && 2 * pairs <= head_dim;
        if fast_bf16 {
            return launch_rope_kv_stage_bf16(a, (&mut keys, &mut values), &slots, plan);
        }

        launch_rope_kv_stage_fallback(self.tactic, a, (&mut keys, &mut values), &slots, plan)
    }
}

/// Runs one `RopeKvWrite` layer through [`BuiltinRopeKvStage`] as the exact fallback.
fn fallback_rope_kv_write_layer(
    tactic: AttentionTactic,
    a: &mut RopeKvWriteArgs<'_>,
    offset: usize,
    head_dim: usize,
) -> Result<()> {
    let layer = a.first_layer + offset;
    let k = a.kv.narrow(1, 2 * offset * a.kv_heads, a.kv_heads)?;
    let v = a.kv.narrow(1, (2 * offset + 1) * a.kv_heads, a.kv_heads)?;
    let kw = a.key_weights.narrow(0, offset, 1)?.reshape(&[head_dim])?;
    let unbound = Tensor::unbound();
    BuiltinRopeKvStage { tactic }.launch(RopeKvStageArgs {
        query: &unbound,
        key: &k,
        value: &v,
        query_weight: &unbound,
        key_weight: &kw,
        cos: a.cos,
        sin: a.sin,
        eps: a.eps,
        centred: a.centred,
        interleaved: a.interleaved,
        past: a.past,
        present: a.present,
        layer,
        lengths: &unbound,
        offsets: &unbound,
        queries: &unbound,
        slots: &unbound,
        span: DEFAULT_SPAN,
        out: None,
    })
}

/// Maximum number of layers fused into one `hlse_rope_kv_write_multi_128_*` launch.
const MULTI_WRITE_MAX_CHUNK: usize = 8;

/// Launches one SM90+ `head_dim == 128` multi-layer `rope_kv_write` chunk, returning `Ok(false)`
/// when the chunk's layer cache layouts are heterogeneous and require per-layer fallback.
fn try_launch_rope_kv_write_chunk(
    tactic: AttentionTactic,
    a: &mut RopeKvWriteArgs<'_>,
    (chunk_start, chunk_len): (usize, usize),
    (tokens, pairs, capability): (usize, usize, Option<u32>),
) -> Result<bool> {
    const NAME: &str = "rope_kv_write";

    let mut key_pages = Vec::with_capacity(chunk_len);
    let mut val_pages = Vec::with_capacity(chunk_len);
    for i in 0..chunk_len {
        let layer = a.first_layer + chunk_start + i;
        key_pages.push(context::pages(a.present, layer, KEYS)?);
        val_pages.push(context::pages(a.present, layer, VALUES)?);
    }

    let (page, cache_kv_heads, cache_dim) = plane_of(NAME, "keys", &key_pages[0])?;
    let cache_dtype = key_pages[0].blocks.dtype();
    let cache_strides = key_pages[0].blocks.strides();
    let num_pages = key_pages[0].blocks.shape()[0].min(val_pages[0].blocks.shape()[0]);
    let unit_fp8 = trtllm_unit_fp8(tactic, capability, DType::Bf16, cache_dtype, 128, page);

    let mut chunk_fast = (cache_kv_heads, cache_dim) == (a.kv_heads, 128)
        && (cache_dtype == DType::Bf16 || unit_fp8)
        && cache_strides[0].is_multiple_of(4)
        && cache_strides[1].is_multiple_of(4)
        && cache_strides[2].is_multiple_of(4)
        && num_pages
            .checked_mul(page)
            .is_some_and(|s| s <= i64::MAX as usize);

    for (kp, vp) in key_pages.iter().zip(val_pages.iter()) {
        flags(NAME, "keys", kp)?;
        flags(NAME, "values", vp)?;
        scale_of(NAME, "keys", kp)?;
        scale_of(NAME, "values", vp)?;
        slot_column(NAME, "slots", &kp.slots, tokens)?;
        let k_plane = plane_of(NAME, "keys", kp)?;
        let v_plane = plane_of(NAME, "values", vp)?;
        if k_plane != (page, a.kv_heads, 128)
            || v_plane != (page, a.kv_heads, 128)
            || kp.blocks.dtype() != cache_dtype
            || vp.blocks.dtype() != cache_dtype
            || kp.blocks.strides() != cache_strides
            || vp.blocks.strides() != cache_strides
            || kp.blocks.shape()[0].min(vp.blocks.shape()[0]) != num_pages
        {
            chunk_fast = false;
        }
    }
    if !chunk_fast {
        return Ok(false);
    }

    let has_rope = a.cos.is_bound();
    let kv_stride = a.kv.strides()[0];
    let weight_f32 = a.key_weights.dtype() == DType::F32;
    let rope_mode = rope_mode_code(has_rope, a.interleaved);
    let chunk_kv =
        a.kv.narrow(1, chunk_start * 2 * a.kv_heads, chunk_len * 2 * a.kv_heads)?;
    let chunk_weights = a.key_weights.narrow(0, chunk_start, chunk_len)?;
    let aligned_8 = kv_stride.is_multiple_of(8)
        && cache_strides[0].is_multiple_of(8)
        && cache_strides[1].is_multiple_of(8)
        && cache_strides[2].is_multiple_of(8);
    let tier = fast_128_tier(tokens, aligned_8, has_rope, a.interleaved, pairs);
    let kernel_name = rope_kv_write_multi_128_kernel(weight_f32, unit_fp8, tier);
    let grid = fast_128_grid(tier, tokens, chunk_len * a.kv_heads);
    let module = compute::module(
        FUSED_ATTENTION,
        &[
            ("KERNEL", Value::Text(kernel_name)),
            ("ROPE_MODE", Value::Integer(rope_mode as i64)),
            ("CENTRED", Value::Integer(i64::from(a.centred))),
        ],
    )?;
    let (cos_arg, sin_arg) = if has_rope {
        (Arg::Read(a.cos), Arg::Read(a.sin))
    } else {
        (Arg::from(0), Arg::from(0))
    };
    let (kvh_mul, kvh_shift) = fast_div_u31(a.kv_heads);
    let (page_mul, page_shift) = fast_div_u31(page);

    let mut launch_args: Vec<Arg<'_>> = Vec::with_capacity(4 + MULTI_WRITE_MAX_CHUNK * 7 + 16);
    launch_args.extend([
        Arg::Read(&chunk_kv),
        Arg::Read(&chunk_weights),
        cos_arg,
        sin_arg,
    ]);
    for (kp, vp) in key_pages.iter_mut().zip(val_pages.iter_mut()) {
        let Pages {
            blocks: ref mut key_blocks,
            written: ref mut key_written,
            scales: ref mut key_scales,
            slots: ref key_slots,
            ..
        } = *kp;
        let Pages {
            blocks: ref mut value_blocks,
            written: ref mut value_written,
            scales: ref mut value_scales,
            ..
        } = *vp;
        let (ks_arg, vs_arg) = if unit_fp8 {
            (Arg::Write(key_scales), Arg::Write(value_scales))
        } else {
            (Arg::from(0), Arg::from(0))
        };
        launch_args.extend([
            Arg::Write(key_blocks),
            Arg::Write(value_blocks),
            Arg::Write(key_written),
            Arg::Write(value_written),
            ks_arg,
            vs_arg,
            Arg::Read(key_slots),
        ]);
    }
    for _ in chunk_len..MULTI_WRITE_MAX_CHUNK {
        launch_args.extend([
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
        ]);
    }
    launch_args.extend([
        Arg::from(kv_stride),
        Arg::from(cache_strides[0]),
        Arg::from(cache_strides[1]),
        Arg::from(cache_strides[2]),
        Arg::from(num_pages),
        Arg::from(word(NAME, "tokens", tokens)?),
        Arg::from(word(NAME, "kv_heads", a.kv_heads)?),
        Arg::from(kvh_mul),
        Arg::from(kvh_shift),
        Arg::from(word(NAME, "pairs", pairs)?),
        Arg::from(word(NAME, "page", page)?),
        Arg::from(page_mul),
        Arg::from(page_shift),
        Arg::from(rope_mode),
        Arg::from(usize::from(a.centred)),
        Arg::from(a.eps),
    ]);
    compute::launch(&module, grid, &mut launch_args)?;
    Ok(true)
}

/// Fuses multi-layer key RMSNorm + optional RoPE + paged KV cache write from one stacked
/// `[tokens, layers * 2 * kv_heads, head_dim]` projection into one PDL launch per 8-layer chunk,
/// with an exact per-layer [`BuiltinRopeKvStage`] fallback.
pub(super) struct BuiltinRopeKvWrite {
    pub(super) tactic: AttentionTactic,
}

impl Kernel<RopeKvWrite> for BuiltinRopeKvWrite {
    fn launch(&self, mut a: RopeKvWriteArgs<'_>) -> Result<()> {
        const NAME: &str = "rope_kv_write";

        let (tokens, total_heads, head_dim) = heads_of(NAME, "kv", a.kv)?;
        if a.layers == 0 || tokens == 0 {
            return Ok(());
        }
        if a.kv_heads == 0 || total_heads != a.layers * 2 * a.kv_heads {
            return Err(Error::new(format!(
                "{NAME}: kv has {total_heads} heads for {} layers of 2 * {} kv_heads",
                a.layers, a.kv_heads
            )));
        }
        if a.key_weights.shape() != [a.layers, head_dim] || a.key_weights.strides() != [head_dim, 1]
        {
            return Err(Error::new(format!(
                "{NAME}: key_weights is {:?} strides {:?}, contiguous [{}, {head_dim}] expected",
                a.key_weights.shape(),
                a.key_weights.strides(),
                a.layers
            )));
        }
        let has_rope = validate_rope_pair(NAME, a.cos, a.sin)?;
        let pairs = if has_rope { a.cos.width() } else { 0 };
        let kv_stride = a.kv.strides()[0];
        let capability = crate::triton::capability_major();
        let common_fast_128 = capability.is_some_and(|major| major >= 9)
            && head_dim == 128
            && a.kv.dtype() == DType::Bf16
            && matches!(a.key_weights.dtype(), DType::F32 | DType::Bf16)
            && rope_ok_128(has_rope, a.cos, a.sin, tokens, pairs, a.interleaved)
            && kv_stride.is_multiple_of(4);

        if !common_fast_128 {
            for offset in 0..a.layers {
                fallback_rope_kv_write_layer(self.tactic, &mut a, offset, head_dim)?;
            }
            return Ok(());
        }

        let mut chunk_start = 0;
        while chunk_start < a.layers {
            let chunk_len = (a.layers - chunk_start).min(MULTI_WRITE_MAX_CHUNK);
            if !try_launch_rope_kv_write_chunk(
                self.tactic,
                &mut a,
                (chunk_start, chunk_len),
                (tokens, pairs, capability),
            )? {
                for i in 0..chunk_len {
                    fallback_rope_kv_write_layer(self.tactic, &mut a, chunk_start + i, head_dim)?;
                }
            }
            chunk_start += chunk_len;
        }
        Ok(())
    }
}
