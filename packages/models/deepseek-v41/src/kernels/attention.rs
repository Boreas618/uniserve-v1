//! Sliding-window and sparse compressed NVFP4/MXFP8 attention kernels.

use hlse::compute::{self, Arg, Grid, Value};
use hlse::kernel::{Kernel, Op, listed};
use hlse::tensor::{DType, Tensor};
use hlse::{Result, register};
use layers::ops::TensorExt;

use super::kv::{KvPlacement, SourceRows, shared_stride};
use super::rope::{RopeHeadsInvQuantArgs, RopeHeadsInvQuantKernel, Rotation};
use super::{
    ATTEND_SM100, FLASHMLA_V41_H64_SM100, Param, device_sms, launch, supports_tcgen05_sm10x, warps,
};

/// The arguments of [`SparseAttention`].
pub struct SparseAttentionArgs<'a> {
    pub query: &'a Tensor,
    pub list: &'a Tensor,
    pub win_plane: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub sink: &'a Tensor,
    pub window: usize,
    pub positions: usize,
    pub source: Option<SourceRows>,
    pub scale: f32,
    pub out: &'a mut Tensor,
}

/// Each token's heads over packed MXFP8 window keys and packed NVFP4 selected compressed entries.
pub struct SparseAttention;

impl Op for SparseAttention {
    const NAME: &'static str = "attend";
    type Args<'a> = SparseAttentionArgs<'a>;

    fn arguments<'a>(a: &'a mut SparseAttentionArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.query),
            Arg::Read(a.list),
            Arg::Read(a.win_plane),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::Read(a.sink),
            Arg::from(a.window),
            Arg::from(a.positions),
            Arg::from(usize::from(a.source.is_some())),
        ]);
        let source = a.source.unwrap_or(SourceRows {
            ratio: 0,
            src_plane: 0,
            entry_off: 0,
            key_off: 0,
            pool_kv_plane: 0,
            pool_sc_plane: 0,
            capacity: 0,
        });
        arguments.extend(source.arguments());
        arguments.extend([Arg::from(a.scale), Arg::Write(a.out)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SparseAttentionArgs<'a>> {
        let [
            query,
            list,
            win_plane,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            sink,
            window,
            window_positions,
            has_source,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            scale,
            out,
        ] = listed(Self::NAME, arguments)?;
        let source = match has_source.integer()? {
            0 => None,
            _ => Some(SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?),
        };
        Ok(SparseAttentionArgs {
            query: query.read()?,
            list: list.read()?,
            win_plane: win_plane.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            sink: sink.read()?,
            window: window.integer()?,
            positions: window_positions.integer()?,
            source,
            scale: scale.float()?,
            out: out.write()?,
        })
    }
}

struct SparseAttentionKernel;

const ATTEND_BLOCK: usize = 32;
const ATTEND_PARTS: usize = 10;

fn sm100_attend_parts(
    tokens: usize,
    topk: usize,
    use_g4: bool,
    use_h32: bool,
    sms: usize,
) -> usize {
    if topk == 0 {
        1
    } else if use_g4 {
        if tokens.div_ceil(4) * 2 <= sms { 2 } else { 1 }
    } else if use_h32 {
        if tokens <= 32 {
            4
        } else if tokens <= 64 {
            2
        } else {
            1
        }
    } else if tokens <= 4 {
        10
    } else if tokens <= 32 {
        5
    } else if tokens <= 64 {
        4
    } else if tokens <= 128 {
        2
    } else {
        1
    }
}

fn launch_sm100_attend(
    a: SparseAttentionArgs<'_>,
    shape: (usize, usize, usize),
    sparse: (usize, usize, usize),
    sms: usize,
) -> Result<()> {
    let (tokens, heads, dim) = shape;
    let (topk, ratio, entry) = sparse;
    let requests = a.place.offsets.len() - 1;
    let width = a.win_plane.width();
    let page_size = a.win_plane.shape()[1];
    let pitch = a.place.tables.width();
    // The token bounds below (grouped kernel from 256 tokens; 10/5/4/2 parts up to 4, 32,
    // 64 and 128 tokens) are fitted on the 128K Pareto points (1, 8, 16, 32 and 64
    // requests of 4 tokens); no general rule is derived.
    let use_g4 = heads == 16 && (topk == 0 || topk == 512) && tokens >= 256;
    let use_h32 = !use_g4 && heads == 32 && tokens >= 9;
    let parts = sm100_attend_parts(tokens, topk, use_g4, use_h32, sms);
    let mut partial = match parts {
        1 => Tensor::temporary(&[1], DType::F32),
        // 16B-aligned stride (`dim + 4 = 516` floats) for vectorized `float4` partial IO.
        _ => Tensor::temporary(&[tokens, heads, parts, dim + 4], DType::F32),
    };
    let list_arg = if topk == 0 { a.place.positions } else { a.list };
    let kernel_name = if use_g4 {
        "attend_g4_k64_cuda"
    } else if use_h32 {
        "attend_h32_cuda"
    } else {
        "attend_h16_8w_cuda"
    };
    let grid_blocks = if use_g4 {
        [(tokens.div_ceil(4) * parts).min(sms), 1, 1]
    } else if use_h32 {
        [(tokens * parts).min(2 * sms), 1, 1]
    } else {
        [tokens, heads / 16, parts]
    };
    let module = compute::module(
        ATTEND_SM100,
        &[
            ("kernel", Value::Text(kernel_name)),
            ("HEADS", Value::from(heads)),
            ("DIM", Value::from(dim)),
            ("WINDOW", Value::from(a.positions)),
            ("TOPK", Value::from(topk)),
            ("RATIO", Value::from(ratio)),
            ("PARTS", Value::from(parts)),
            ("PAGE", Value::from(page_size)),
            ("FUSE_QUANT", Value::Bool(false)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(a.query),
        Arg::Read(list_arg),
        Arg::Read(a.win_plane),
        Arg::Read(a.src_plane),
        Arg::Read(a.place.tables),
        Arg::Read(a.place.slots),
        Arg::Read(a.sink),
        Arg::Read(a.place.positions),
        Arg::Read(a.place.offsets),
        Arg::Write(&mut *a.out),
        Arg::Write(&mut partial),
        Arg::from(requests),
        Arg::from(tokens),
        Arg::from(width),
        Arg::from(pitch),
        Arg::from(shared_stride(&[a.win_plane, a.src_plane])?),
        Arg::from(a.window),
        Arg::from(entry),
        Arg::from(a.scale),
    ];
    compute::launch(
        &module,
        Grid {
            blocks: grid_blocks,
        },
        &mut args,
    )?;
    if parts == 1 {
        return Ok(());
    }
    let reduce_mod = compute::module(
        ATTEND_SM100,
        &[
            ("kernel", Value::Text("attend_reduce_cuda")),
            ("HEADS", Value::from(heads)),
            ("DIM", Value::from(dim)),
            ("PARTS", Value::from(parts)),
        ],
    )?;
    let mut rargs = vec![Arg::Read(&partial), Arg::Read(a.sink), Arg::Write(a.out)];
    compute::launch(
        &reduce_mod,
        Grid {
            blocks: [tokens, heads, 1],
        },
        &mut rargs,
    )
}

fn launch_triton_attend(
    a: SparseAttentionArgs<'_>,
    shape: (usize, usize, usize),
    sparse: (usize, usize, usize),
    sms: usize,
) -> Result<()> {
    let (tokens, heads, dim) = shape;
    let (topk, ratio, entry) = sparse;
    let [page, lanes] = a.place.constants(a.win_plane);
    let sizes = a.place.sizes(a.win_plane)?;

    let group = heads.min(16);
    let programs = tokens * (heads / group);
    let blocks = (a.positions + topk) / ATTEND_BLOCK;
    let parts = match tokens >= 128 {
        true => 1,
        false => (2 * sms)
            .div_ceil(programs)
            .clamp(1, ATTEND_PARTS.min(blocks.max(1))),
    };
    let stages = if parts == 1 { 3 } else { 2 };
    let mut partial = match parts {
        1 => Tensor::temporary(&[1], DType::F32),
        _ => Tensor::temporary(&[tokens, heads, parts, dim + 2], DType::F32),
    };

    let mut params = vec![
        Param::Read("q_ptr", a.query),
        Param::Read("list_ptr", a.list),
        Param::Read("win_plane_ptr", a.win_plane),
        Param::Read("src_plane_ptr", a.src_plane),
        Param::Read("tables_ptr", a.place.tables),
        Param::Read("slots_ptr", a.place.slots),
        Param::Read("sink_ptr", a.sink),
        Param::Read("positions_ptr", a.place.positions),
        Param::Read("offsets_ptr", a.place.offsets),
        Param::Write("out_ptr", &mut *a.out),
        Param::Write("partial_ptr", &mut partial),
    ];
    params.extend(sizes);
    params.extend([
        Param::Int("window", a.window),
        Param::Int("entry", entry),
        Param::Float("scale", a.scale),
    ]);
    launch(
        "attend",
        params,
        &[
            ("HEADS", Value::from(heads)),
            ("GROUP", Value::from(group)),
            ("DIM", Value::from(dim)),
            ("WINDOW", Value::from(a.positions)),
            ("TOPK", Value::from(topk)),
            ("RATIO", Value::from(ratio)),
            ("BLOCK", Value::from(ATTEND_BLOCK)),
            ("PARTS", Value::from(parts)),
            page,
            lanes,
            warps(4),
            ("num_stages", Value::Integer(stages)),
        ],
        [tokens, heads / group, parts],
    )?;
    if parts == 1 {
        return Ok(());
    }

    launch(
        "attend_sum",
        vec![
            Param::Read("partial_ptr", &partial),
            Param::Read("sink_ptr", a.sink),
            Param::Write("out_ptr", a.out),
        ],
        &[
            ("HEADS", Value::from(heads)),
            ("DIM", Value::from(dim)),
            ("PARTS", Value::from(parts)),
            ("LANES", Value::from(parts.next_power_of_two())),
            warps(4),
        ],
        [tokens, heads, 1],
    )
}

impl Kernel<SparseAttention> for SparseAttentionKernel {
    fn launch(&self, a: SparseAttentionArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let sparse = match a.source {
            Some(source) => (a.list.width(), source.ratio, source.entry_off),
            None => (0, 1, 0),
        };
        let sms = device_sms()?;
        if supports_tcgen05_sm10x()?
            && dim == 512
            && heads.is_multiple_of(16)
            && (sparse.0 == 0 || sparse.0.is_multiple_of(64))
        {
            return launch_sm100_attend(a, (tokens, heads, dim), sparse, sms);
        }
        launch_triton_attend(a, (tokens, heads, dim), sparse, sms)
    }
}

/// The arguments of [`AttentionQuant`].
pub struct AttentionQuantArgs<'a> {
    pub query: &'a Tensor,
    pub list: &'a Tensor,
    pub win_plane: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub sink: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub window: usize,
    pub positions: usize,
    pub source: Option<SourceRows>,
    pub scale: f32,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
    /// Whether `query` uses interleaved `[tokens, 16_blk32, 64_h, 32_bf16]` and `(codes, scales)`
    /// use interleaved `[tokens, 8_g, 16_blk32, 8_h, 32_fp8]` / `[tokens, 8_g, 16_blk32, 8_h]`.
    pub interleaved_h64: bool,
}

/// Fused attention + inverse partial-RoPE + per-32 MXFP8 quantization, writing `(codes, scales)`
/// directly for `wo_a` without materializing the `[tokens, heads, 512]` BF16 intermediate.
pub struct AttentionQuant;

impl Op for AttentionQuant {
    const NAME: &'static str = "attend_inv_quant";
    type Args<'a> = AttentionQuantArgs<'a>;

    fn arguments<'a>(a: &'a mut AttentionQuantArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.query),
            Arg::Read(a.list),
            Arg::Read(a.win_plane),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.push(Arg::Read(a.sink));
        arguments.extend(a.rotation.arguments());
        arguments.extend([
            Arg::from(a.window),
            Arg::from(a.positions),
            Arg::from(usize::from(a.source.is_some())),
        ]);
        let source = a.source.unwrap_or(SourceRows {
            ratio: 0,
            src_plane: 0,
            entry_off: 0,
            key_off: 0,
            pool_kv_plane: 0,
            pool_sc_plane: 0,
            capacity: 0,
        });
        arguments.extend(source.arguments());
        arguments.extend([
            Arg::from(a.scale),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::from(usize::from(a.interleaved_h64)),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AttentionQuantArgs<'a>> {
        let [
            query,
            list,
            win_plane,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            sink,
            freq,
            has_yarn,
            factor,
            low,
            high,
            window,
            window_positions,
            has_source,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            scale,
            codes,
            scales,
            interleaved_h64,
        ] = listed(Self::NAME, arguments)?;
        let source = match has_source.integer()? {
            0 => None,
            _ => Some(SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?),
        };
        Ok(AttentionQuantArgs {
            query: query.read()?,
            list: list.read()?,
            win_plane: win_plane.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            sink: sink.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            window: window.integer()?,
            positions: window_positions.integer()?,
            source,
            scale: scale.float()?,
            codes: codes.write()?,
            scales: scales.write()?,
            interleaved_h64: interleaved_h64.integer::<usize>()? != 0,
        })
    }
}

/// Fused forward Q partial-RoPE + attention + inverse partial-RoPE + per-32 MXFP8 quantization.
/// Eliminates the standalone `RopeHeads` launch and BF16 query round-trip on Blackwell `sm_100a`.
pub struct AttendRopeInvQuant;

impl Op for AttendRopeInvQuant {
    const NAME: &'static str = "attend_rope_inv_quant";
    type Args<'a> = AttentionQuantArgs<'a>;

    fn arguments<'a>(a: &'a mut AttentionQuantArgs<'_>) -> Vec<Arg<'a>> {
        AttentionQuant::arguments(a)
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AttentionQuantArgs<'a>> {
        AttentionQuant::from_arguments(arguments)
    }
}

/// Standalone once-per-indexer 4-token selection deduplication (`dsv41_dedup_selection_g4_cuda`):
/// emits deterministic `meta[num_groups, 16]` and pre-resolved `(held_slot << 4) | vmask`
/// `upack[num_groups, 2048]` shared by all layers consuming that indexer selection.
pub struct SelectionUnion;

/// The arguments of [`SelectionUnion`].
pub struct SelectionUnionArgs<'a> {
    pub list: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub window: usize,
    pub ratio: usize,
    pub page_size: usize,
    pub meta: &'a mut Tensor,
    pub upack: &'a mut Tensor,
}

impl Op for SelectionUnion {
    const NAME: &'static str = "dedup_selection_g4";
    type Args<'a> = SelectionUnionArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectionUnionArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.list)];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::from(a.window),
            Arg::from(a.ratio),
            Arg::from(a.page_size),
            Arg::Write(a.meta),
            Arg::Write(a.upack),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectionUnionArgs<'a>> {
        let [
            list,
            tables,
            slots,
            positions,
            offsets,
            window,
            ratio,
            page_size,
            meta,
            upack,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectionUnionArgs {
            list: list.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            window: window.integer()?,
            ratio: ratio.integer()?,
            page_size: page_size.integer()?,
            meta: meta.write()?,
            upack: upack.write()?,
        })
    }
}

/// The arguments of [`AttendRopeInvQuantDedup`].
pub struct AttendRopeInvQuantDedupArgs<'a> {
    pub attend: AttentionQuantArgs<'a>,
    pub dedup_meta: &'a Tensor,
    pub dedup_upack: &'a Tensor,
}

/// Fused forward Q partial-RoPE + 4-token request-grouped sparse attention consuming pre-deduped
/// `(dedup_meta, dedup_upack)` + inverse partial-RoPE + per-32 MXFP8 quantization.
pub struct AttendRopeInvQuantDedup;

impl Op for AttendRopeInvQuantDedup {
    const NAME: &'static str = "attend_rope_inv_quant_dedup";
    type Args<'a> = AttendRopeInvQuantDedupArgs<'a>;

    fn arguments<'a>(a: &'a mut AttendRopeInvQuantDedupArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = AttentionQuant::arguments(&mut a.attend);
        arguments.extend([Arg::Read(a.dedup_meta), Arg::Read(a.dedup_upack)]);
        arguments
    }

    fn from_arguments<'a>(mut arguments: Vec<Arg<'a>>) -> Result<AttendRopeInvQuantDedupArgs<'a>> {
        let len = arguments.len();
        let (Some(dedup_upack), Some(dedup_meta)) = (arguments.pop(), arguments.pop()) else {
            return Err(hlse::Error::new(format!(
                "{} takes 30 arguments, got {len}",
                Self::NAME
            )));
        };
        if arguments.len() != 28 {
            return Err(hlse::Error::new(format!(
                "{} takes 30 arguments, got {len}",
                Self::NAME
            )));
        }
        Ok(AttendRopeInvQuantDedupArgs {
            attend: AttentionQuant::from_arguments(arguments)?,
            dedup_meta: dedup_meta.read()?,
            dedup_upack: dedup_upack.read()?,
        })
    }
}

struct AttentionQuantKernel;
struct AttendRopeInvQuantKernel;
struct SelectionUnionKernel;
struct AttendRopeInvQuantDedupKernel;

impl Kernel<SelectionUnion> for SelectionUnionKernel {
    fn launch(&self, a: SelectionUnionArgs<'_>) -> Result<()> {
        let tokens = a.list.len();
        if tokens == 0 {
            return Ok(());
        }
        let topk = a.list.width();
        let requests = a.place.offsets.len() - 1;
        let pitch = a.place.tables.width();
        let num_groups = tokens.div_ceil(4);
        let module = compute::module(
            ATTEND_SM100,
            &[
                ("kernel", Value::Text("dedup_selection_g4_cuda")),
                ("WINDOW", Value::from(a.window)),
                ("TOPK", Value::from(topk)),
                ("RATIO", Value::from(a.ratio)),
                ("PAGE", Value::from(a.page_size)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.list),
            Arg::Read(a.place.tables),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.meta),
            Arg::Write(a.upack),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(pitch),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [num_groups, 1, 1],
            },
            &mut args,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum H64Plan {
    /// Single launch (`parts == 1` or `parts in {2, 4}` exact-FP32 cluster DSMEM).
    Single { parts: usize },
    /// Even static split-KV across all `sms` CTAs + fused exact-FP32 reducer.
    SplitKv,
    /// Full SM-wave `PARTS=1` launch for `[0 .. full)` + zero-HBM exact-FP32 cluster DSMEM
    /// (`tail_parts in {2, 4}`) launch for the straggler tail `[full .. tokens)`.
    TailCluster { full: usize, tail_parts: usize },
}

/// Derives the wave-balanced launch plan for unsharded 64-head MQA attention (`attend_h64_k64_cuda`)
/// from hardware SM count (`sms`), token batch (`tokens`), KV blocks per token (`bpt`), and `topk`.
fn h64_dispatch_plan(tokens: usize, sms: usize, bpt: usize, topk: usize) -> H64Plan {
    if topk == 0 {
        let parts = if tokens < 32 && tokens * 2 <= sms {
            2
        } else {
            1
        };
        return H64Plan::Single { parts };
    }
    if tokens * 4 <= sms {
        return H64Plan::Single { parts: 4 };
    }
    if tokens * 2 <= sms {
        return H64Plan::Single { parts: 2 };
    }
    if tokens <= sms {
        return H64Plan::Single { parts: 1 };
    }

    let full = (tokens / sms) * sms;
    let rem = tokens - full;
    // Zero-HBM tail-cluster split-KV for straggler waves across all multi-wave regimes:
    // - `rem <= sms / 4` -> `PARTS=4` (3 blk/SM, 0 HBM partials, 0 reduce launch);
    // - `sms / 4 < rem <= sms / 2` -> `PARTS=2` (5 blk/SM, 0 HBM partials, beats HBM `SplitKv`
    //   at `c=128` `M=192` where `SplitKv` writes 25 MB FP32 partials + launches `attend_reduce`);
    // - `rem > sms / 2` -> `Single { parts: 1 }` (full wave, 0 HBM partials, matching FlashMLA's
    //   `SPLIT_KV_MIN_TOPK = 641` no-HBM-split threshold for `128 + 512 = 640` keys).
    if rem > 0 && rem * 4 <= sms {
        return H64Plan::TailCluster {
            full,
            tail_parts: 4,
        };
    }
    if rem > 0 && rem * 2 <= sms {
        return H64Plan::TailCluster {
            full,
            tail_parts: 2,
        };
    }
    if bpt > 10
        && tokens < 2 * sms
        && tokens.div_ceil(sms) * bpt >= (tokens * bpt).div_ceil(sms) + 4
    {
        return H64Plan::SplitKv;
    }
    H64Plan::Single { parts: 1 }
}

fn launch_attend_inv_quant(
    a: AttentionQuantArgs<'_>,
    rope_q: bool,
    dedup: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let shape = a.query.shape();
    let (tokens, heads, dim, q_row_stride) = match shape.as_slice() {
        [tokens, q_stride] => {
            let heads = a.sink.len();
            let dim = a.codes.width() / heads.max(1);
            if *q_stride < heads * dim {
                return Err(hlse::Error::new(format!(
                    "attend_inv_quant: 2D query stride {q_stride} < heads * dim ({})",
                    heads * dim
                )));
            }
            (*tokens, heads, dim, *q_stride)
        }
        [tokens, heads, dim] => (*tokens, *heads, *dim, *heads * *dim),
        _ => {
            return Err(hlse::Error::new(format!(
                "attend_inv_quant: expected 2D or 3D query, got shape {shape:?}"
            )));
        }
    };
    if tokens == 0 {
        return Ok(());
    }
    let (topk, ratio, entry) = match a.source {
        Some(source) => (a.list.width(), source.ratio, source.entry_off),
        None => (0, 1, 0),
    };
    let rope_dim = 2 * a.rotation.freq.len();

    if supports_tcgen05_sm10x()?
        && dim == 512
        && heads.is_multiple_of(16)
        && rope_dim == 64
        && a.query.dtype() == DType::Bf16
        && (topk == 0 || topk.is_multiple_of(64))
    {
        let sms = device_sms()?;
        let requests = a.place.offsets.len() - 1;
        let width = a.win_plane.width();
        let page_size = a.win_plane.shape()[1];
        let pitch = a.place.tables.width();
        // Dispatch:
        // - `tokens >= 64` sparse (`topk == 512`) and `tokens >= 256` window-only (`topk == 0`):
        //   4-token grouped `attend_g4_k64_cuda` with `PARTS in {2, 4}` TMA cluster DSMEM
        //   reduction (capped at `PARTS <= 4` so BS=16 `16x4=64` CTAs avoids 8-CTA cluster
        //   gang-scheduling stalls; BS=32 `32x4=128`, BS=64 `64x2=128` CTAs).
        // - `tokens < 64` sparse (`heads == 16, topk == 512, window == 128`): zero-TMEM 16-warp
        //   single-block-per-CTA `attend_h16_lean_cuda` (`PARTS=10`, 2 CTAs/SM, early PDL
        //   `launch_dependents`) + 4-warp `attend_reduce_inv_quant_cuda` (early PDL overlapping
        //   `wo_a`), beating 8-CTA cluster `h16_8w` by `-8.2 us/L` (BS=1) and `-4.8 us/L` (BS=8).
        let head_groups = heads / 16;
        // Under unsharded heads (`heads == 64`, `TP=1`/`DEP`), all 64 MQA heads of a single token
        // fill Blackwell's `M=64` UMMA natively (`attend_h64_k64_cuda`), sharing one KV load and
        // dequantization across all 64 heads without 4-token union bloat or `dedup_selection_g4`.
        let use_h64 = heads == 64 && (topk == 0 || topk == 512) && q_row_stride.is_multiple_of(8);
        if a.interleaved_h64 && !use_h64 {
            return Err(hlse::Error::new(format!(
                "attend_inv_quant: interleaved_h64 requires attend_h64_k64_cuda \
                 (heads=64, topk in {{0,512}}, q_row_stride%8==0), got heads={heads}, \
                 topk={topk}, q_row_stride={q_row_stride}"
            )));
        }
        let use_g4 = !use_h64
            && heads >= 16
            && heads.is_multiple_of(16)
            && ((topk == 512 && tokens >= if head_groups > 1 { 32 } else { 128 })
                || (topk == 0 && tokens >= if head_groups > 1 { 64 } else { 256 }));
        // Hold `attend_h16_lean_cuda` off until its `1@198` (`nopage` + FP16) parity against
        // `h16_8w` (`PARTS=8` Cluster) passes the Shadow Sandbox (`l_inf <= 0.25`).
        let use_lean = false;
        let prededup = if use_g4 && topk == 512 { dedup } else { None };
        let use_h32 = !rope_q && !use_h64 && !use_g4 && !use_lean && heads == 32 && tokens >= 9;
        let bpt = a.positions.div_ceil(64) + topk.div_ceil(64);
        let h64_plan = if use_h64 {
            Some(h64_dispatch_plan(tokens, sms, bpt, topk))
        } else {
            None
        };
        let parts = if let Some(plan) = h64_plan {
            match plan {
                H64Plan::Single { parts } => parts,
                H64Plan::SplitKv | H64Plan::TailCluster { .. } => 1,
            }
        } else if use_g4 {
            let ng = tokens.div_ceil(4) * head_groups;
            if head_groups == 1 && topk == 512 && ng * 4 <= sms {
                4
            } else if (topk == 512 || head_groups == 1) && ng * 2 <= sms {
                2
            } else {
                1
            }
        } else if use_lean {
            (a.positions + topk).div_ceil(64)
        } else if topk == 0 {
            1
        } else if use_h32 {
            if tokens <= 32 {
                4
            } else if tokens <= 64 {
                2
            } else {
                1
            }
        } else if tokens <= 32 {
            8
        } else if tokens <= 64 {
            4
        } else if tokens <= 128 {
            2
        } else {
            1
        };
        let list_arg = if topk == 0 { a.place.positions } else { a.list };
        let kernel_name = if use_h64 {
            "attend_h64_k64_cuda"
        } else if use_g4 {
            "attend_g4_k64_cuda"
        } else if use_lean {
            "attend_h16_lean_cuda"
        } else if use_h32 {
            "attend_h32_cuda"
        } else {
            "attend_h16_8w_cuda"
        };
        // Fuse split-K reduction + inverse RoPE + MXFP8 quantization directly in Blackwell
        // thread-block cluster DSMEM (`num_ctas = parts`):
        // - `h64_k64`: `parts in {2, 4}` for unsharded 64-head MQA (`TP=1`/`DEP`).
        // - `g4_k64`: `parts in {2, 4}` for `heads == 16`, or exact FP32 `parts == 2` for
        //   multi-head-group batches.
        // - `h16_8w`: `parts in {2, 4, 8}` for `heads == 16`.
        let cluster_reduce = (use_h64 && matches!(parts, 2 | 4))
            || (use_g4
                && ((head_groups == 1 && matches!(parts, 2 | 4))
                    || (head_groups > 1 && parts == 2)))
            || (heads == 16 && !use_g4 && !use_lean && !use_h32 && matches!(parts, 2 | 4 | 8));
        let grid_blocks = if use_h64 {
            let cap = if cluster_reduce {
                (sms / parts) * parts
            } else {
                sms
            };
            [(tokens * parts).min(cap), 1, 1]
        } else if use_g4 {
            let cap = if cluster_reduce {
                (sms / parts) * parts
            } else {
                sms
            };
            [(tokens.div_ceil(4) * head_groups * parts).min(cap), 1, 1]
        } else if use_h32 {
            [(tokens * parts).min(2 * sms), 1, 1]
        } else if cluster_reduce {
            [tokens * parts, 1, 1]
        } else {
            [tokens, heads / 16, parts]
        };
        let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
        let has_yarn = a.rotation.yarn.is_some();

        // Direct 1:1 FlashMLA SM100 `v41fp4_h64_decode_nonorm` / `v41_h64_decode_nonorm` path
        // (dual-rail `tcgen05.mma.ws` + CLC persistent + adaptive MMA issue + direct
        // `O_SCALE_MN_U32` output eliminating all 40x Target `wo_a` `repack_sfa`).
        let page_stride = shared_stride(&[a.win_plane, a.src_plane])?;
        if use_h64
            && a.interleaved_h64
            && rope_q
            && a.positions == 128
            && page_size == 64
            && q_row_stride.is_multiple_of(16)
            && (width * 2).is_multiple_of(16)
            && (page_stride * 2).is_multiple_of(16)
            && (a.window * 2).is_multiple_of(16)
            && (entry * 2).is_multiple_of(16)
        {
            let o_scale_mn_u32 = a.scales.dtype() == DType::U32;
            if o_scale_mn_u32 {
                let expected = [heads * dim / 128, tokens.next_multiple_of(128)];
                if a.scales.shape() != expected {
                    return Err(hlse::Error::new(format!(
                        "flashmla_v41_h64: MN-major U32 scales shape {:?}, expected {expected:?}",
                        a.scales.shape()
                    )));
                }
            }
            let use_tma_gather4 = (width * 2).is_multiple_of(128)
                && (page_stride * 2).is_multiple_of(128)
                && a.win_plane.shape()[0] >= 1;
            let module = compute::module(
                FLASHMLA_V41_H64_SM100,
                &[
                    ("WINDOW", Value::from(a.positions)),
                    ("TOPK", Value::from(topk)),
                    ("RATIO", Value::from(ratio)),
                    ("PAGE", Value::from(page_size)),
                    ("YARN", Value::Bool(has_yarn)),
                    ("FP16", Value::Bool(true)),
                    ("TMA_GATHER4", Value::Bool(use_tma_gather4)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.query),
                Arg::Read(list_arg),
                Arg::Read(a.win_plane),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.sink),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(q_row_stride),
                Arg::from(width),
                Arg::from(pitch),
                Arg::from(page_stride),
                Arg::from(a.win_plane.shape()[0]),
                Arg::from(a.window),
                Arg::from(entry),
                Arg::from(a.scale),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
                Arg::from(usize::from(o_scale_mn_u32)),
            ];
            return compute::launch(&module, Grid::linear(1), &mut args);
        }

        if let Some(plan) = h64_plan {
            let mut launch_h64_slice = |slice_tokens: usize,
                                        slice_offset: usize,
                                        slice_parts: usize,
                                        slice_cluster: bool|
             -> Result<()> {
                let mut partial = Tensor::temporary(&[1], DType::F32);
                let mut fields = vec![
                    ("kernel", Value::Text(kernel_name)),
                    ("HEADS", Value::from(heads)),
                    ("DIM", Value::from(dim)),
                    ("WINDOW", Value::from(a.positions)),
                    ("TOPK", Value::from(topk)),
                    ("RATIO", Value::from(ratio)),
                    ("PARTS", Value::from(slice_parts)),
                    ("PAGE", Value::from(page_size)),
                    ("YARN", Value::Bool(has_yarn)),
                    ("FUSE_QUANT", Value::Bool(true)),
                    ("ROPE_Q", Value::Bool(rope_q)),
                ];
                if slice_cluster {
                    fields.push(("CLUSTER_REDUCE", Value::Bool(true)));
                }
                if a.interleaved_h64 {
                    fields.push(("H64_INTERLEAVED", Value::Bool(true)));
                }
                if q_row_stride != heads * dim {
                    fields.push(("Q_ROW_STRIDE", Value::from(q_row_stride)));
                }
                let module = compute::module(ATTEND_SM100, &fields)?;
                let mut args = vec![
                    Arg::Read(a.query),
                    Arg::Read(list_arg),
                    Arg::Read(a.win_plane),
                    Arg::Read(a.src_plane),
                    Arg::Read(a.place.tables),
                    Arg::Read(a.place.slots),
                    Arg::Read(a.sink),
                    Arg::Read(a.place.positions),
                    Arg::Read(a.place.offsets),
                    Arg::Read(a.rotation.freq),
                    Arg::Write(a.codes),
                    Arg::Write(a.scales),
                    Arg::Write(&mut partial),
                    Arg::from(requests),
                    Arg::from(slice_tokens),
                    Arg::from(width),
                    Arg::from(pitch),
                    Arg::from(page_stride),
                    Arg::from(a.window),
                    Arg::from(entry),
                    Arg::from(a.scale),
                    Arg::from(factor),
                    Arg::from(low),
                    Arg::from(high),
                    Arg::from(slice_offset),
                ];
                let cap = if slice_cluster {
                    (sms / slice_parts) * slice_parts
                } else {
                    sms
                };
                compute::launch(
                    &module,
                    Grid {
                        blocks: [(slice_tokens * slice_parts).min(cap), 1, 1],
                    },
                    &mut args,
                )
            };

            return match plan {
                H64Plan::Single { parts } => {
                    launch_h64_slice(tokens, 0, parts, matches!(parts, 2 | 4))
                }
                H64Plan::TailCluster { full, tail_parts } => {
                    launch_h64_slice(full, 0, 1, false)?;
                    launch_h64_slice(tokens - full, full, tail_parts, true)
                }
                H64Plan::SplitKv => {
                    let split_ctas = sms;
                    let total_units = tokens * bpt;
                    let max_parts = ((bpt - 1) * split_ctas).div_ceil(total_units) + 1;
                    let mut partial =
                        Tensor::temporary(&[tokens, max_parts, heads, dim + 4], DType::F32);
                    let mut fields = vec![
                        ("kernel", Value::Text(kernel_name)),
                        ("HEADS", Value::from(heads)),
                        ("DIM", Value::from(dim)),
                        ("WINDOW", Value::from(a.positions)),
                        ("TOPK", Value::from(topk)),
                        ("RATIO", Value::from(ratio)),
                        ("PARTS", Value::from(1usize)),
                        ("PAGE", Value::from(page_size)),
                        ("YARN", Value::Bool(has_yarn)),
                        ("FUSE_QUANT", Value::Bool(true)),
                        ("ROPE_Q", Value::Bool(rope_q)),
                        ("SPLITKV", Value::Bool(true)),
                    ];
                    if a.interleaved_h64 {
                        fields.push(("H64_INTERLEAVED", Value::Bool(true)));
                    }
                    if q_row_stride != heads * dim {
                        fields.push(("Q_ROW_STRIDE", Value::from(q_row_stride)));
                    }
                    let module = compute::module(ATTEND_SM100, &fields)?;
                    let mut args = vec![
                        Arg::Read(a.query),
                        Arg::Read(list_arg),
                        Arg::Read(a.win_plane),
                        Arg::Read(a.src_plane),
                        Arg::Read(a.place.tables),
                        Arg::Read(a.place.slots),
                        Arg::Read(a.sink),
                        Arg::Read(a.place.positions),
                        Arg::Read(a.place.offsets),
                        Arg::Read(a.rotation.freq),
                        Arg::Write(a.codes),
                        Arg::Write(a.scales),
                        Arg::Write(&mut partial),
                        Arg::from(requests),
                        Arg::from(tokens),
                        Arg::from(width),
                        Arg::from(pitch),
                        Arg::from(page_stride),
                        Arg::from(a.window),
                        Arg::from(entry),
                        Arg::from(a.scale),
                        Arg::from(factor),
                        Arg::from(low),
                        Arg::from(high),
                        Arg::from(0usize),
                    ];
                    compute::launch(
                        &module,
                        Grid {
                            blocks: [split_ctas, 1, 1],
                        },
                        &mut args,
                    )?;

                    let mut rfields = vec![
                        ("kernel", Value::Text("attend_h64_splitkv_reduce_cuda")),
                        ("HEADS", Value::from(heads)),
                        ("DIM", Value::from(dim)),
                        ("WINDOW", Value::from(a.positions)),
                        ("TOPK", Value::from(topk)),
                        ("YARN", Value::Bool(has_yarn)),
                    ];
                    if a.interleaved_h64 {
                        rfields.push(("H64_INTERLEAVED", Value::Bool(true)));
                    }
                    let reduce_mod = compute::module(ATTEND_SM100, &rfields)?;
                    let mut rargs = vec![
                        Arg::Read(&partial),
                        Arg::Read(a.sink),
                        Arg::Read(a.place.positions),
                        Arg::Read(a.rotation.freq),
                        Arg::Write(a.codes),
                        Arg::Write(a.scales),
                        Arg::from(tokens),
                        Arg::from(split_ctas),
                        Arg::from(factor),
                        Arg::from(low),
                        Arg::from(high),
                    ];
                    compute::launch(
                        &reduce_mod,
                        Grid {
                            blocks: [tokens, 4, 1],
                        },
                        &mut rargs,
                    )
                }
            };
        }

        let q_contig = (shape.len() == 2)
            .then(|| {
                a.query
                    .narrow(1, 0, heads * dim)?
                    .contiguous()?
                    .reshape(&[tokens, heads, dim])
            })
            .transpose()?;
        let q_dense = q_contig.as_ref().unwrap_or(a.query);

        if parts == 1 || cluster_reduce {
            let mut partial = Tensor::temporary(&[1], DType::F32);
            let mut fields = vec![
                ("kernel", Value::Text(kernel_name)),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.positions)),
                ("TOPK", Value::from(topk)),
                ("RATIO", Value::from(ratio)),
                ("PARTS", Value::from(parts)),
                ("PAGE", Value::from(page_size)),
                ("YARN", Value::Bool(has_yarn)),
                ("FUSE_QUANT", Value::Bool(true)),
                ("ROPE_Q", Value::Bool(rope_q)),
            ];
            if use_g4 {
                fields.push(("PREDEDUP", Value::Bool(prededup.is_some())));
            }
            if cluster_reduce {
                fields.push(("CLUSTER_REDUCE", Value::Bool(true)));
            }
            let module = compute::module(ATTEND_SM100, &fields)?;
            let mut args = vec![Arg::Read(q_dense), Arg::Read(list_arg)];
            if let Some((dedup_meta, dedup_upack)) = prededup {
                args.push(Arg::Read(dedup_meta));
                args.push(Arg::Read(dedup_upack));
            }
            args.extend([
                Arg::Read(a.win_plane),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.sink),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::Write(&mut partial),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(width),
                Arg::from(pitch),
                Arg::from(shared_stride(&[a.win_plane, a.src_plane])?),
                Arg::from(a.window),
                Arg::from(entry),
                Arg::from(a.scale),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ]);
            return compute::launch(
                &module,
                Grid {
                    blocks: grid_blocks,
                },
                &mut args,
            );
        }

        let mut dummy_out = Tensor::temporary(&[1], DType::Bf16);
        // 16B-aligned stride (`dim + 4 = 516` floats) enables `STG.E.128`/`LDG.E.128` partial IO.
        let mut partial = Tensor::temporary(&[tokens, heads, parts, dim + 4], DType::F32);
        let mut fields = vec![
            ("kernel", Value::Text(kernel_name)),
            ("HEADS", Value::from(heads)),
            ("DIM", Value::from(dim)),
            ("WINDOW", Value::from(a.positions)),
            ("TOPK", Value::from(topk)),
            ("RATIO", Value::from(ratio)),
            ("PARTS", Value::from(parts)),
            ("PAGE", Value::from(page_size)),
            ("YARN", Value::Bool(has_yarn)),
            ("FUSE_QUANT", Value::Bool(false)),
            ("ROPE_Q", Value::Bool(rope_q)),
        ];
        if use_g4 {
            fields.push(("PREDEDUP", Value::Bool(prededup.is_some())));
        }
        let module = compute::module(ATTEND_SM100, &fields)?;
        let mut args = vec![Arg::Read(q_dense), Arg::Read(list_arg)];
        if let Some((dedup_meta, dedup_upack)) = prededup {
            args.push(Arg::Read(dedup_meta));
            args.push(Arg::Read(dedup_upack));
        }
        args.extend([
            Arg::Read(a.win_plane),
            Arg::Read(a.src_plane),
            Arg::Read(a.place.tables),
            Arg::Read(a.place.slots),
            Arg::Read(a.sink),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
        ]);
        if rope_q {
            args.push(Arg::Read(a.rotation.freq));
        }
        args.extend([
            Arg::Write(&mut dummy_out),
            Arg::Write(&mut partial),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(shared_stride(&[a.win_plane, a.src_plane])?),
            Arg::from(a.window),
            Arg::from(entry),
            Arg::from(a.scale),
        ]);
        if rope_q {
            args.extend([Arg::from(factor), Arg::from(low), Arg::from(high)]);
        }
        compute::launch(
            &module,
            Grid {
                blocks: grid_blocks,
            },
            &mut args,
        )?;

        // When `tokens` covers at least half the SMs with 16-warp CTAs (`heads == 16`), use the
        // 1-CTA/token fused reducer (16x fewer CTAs & `dsv41_sincosf` calls, `STG.E.128` output).
        let use_tok_reduce = heads == 16 && tokens * 2 >= sms;
        let (reduce_kernel, reduce_grid) = if use_tok_reduce {
            ("attend_reduce_inv_quant_tok_cuda", [tokens, 1, 1])
        } else {
            ("attend_reduce_inv_quant_cuda", [tokens, heads, 1])
        };
        let reduce_mod = compute::module(
            ATTEND_SM100,
            &[
                ("kernel", Value::Text(reduce_kernel)),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(dim)),
                ("PARTS", Value::from(parts)),
                ("YARN", Value::Bool(has_yarn)),
            ],
        )?;
        let mut rargs = vec![
            Arg::Read(&partial),
            Arg::Read(a.sink),
            Arg::Read(a.place.positions),
            Arg::Read(a.rotation.freq),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::from(factor),
            Arg::from(low),
            Arg::from(high),
        ];
        return compute::launch(
            &reduce_mod,
            Grid {
                blocks: reduce_grid,
            },
            &mut rargs,
        );
    }

    if a.interleaved_h64 {
        return Err(hlse::Error::new(
            "attend_inv_quant: interleaved_h64 requires Blackwell sm_100a attend_h64_k64_cuda",
        ));
    }
    if rope_q {
        return Err(hlse::Error::new(
            "attend_rope_inv_quant requires sm_100+ with head_dim=512, rope_dim=64, heads%16==0",
        ));
    }

    let q_contig = (shape.len() == 2)
        .then(|| {
            a.query
                .narrow(1, 0, heads * dim)?
                .contiguous()?
                .reshape(&[tokens, heads, dim])
        })
        .transpose()?;
    let q_dense = q_contig.as_ref().unwrap_or(a.query);
    let mut attended = q_dense.like();
    SparseAttentionKernel.launch(SparseAttentionArgs {
        query: q_dense,
        list: a.list,
        win_plane: a.win_plane,
        src_plane: a.src_plane,
        place: a.place,
        sink: a.sink,
        window: a.window,
        positions: a.positions,
        source: a.source,
        scale: a.scale,
        out: &mut attended,
    })?;
    RopeHeadsInvQuantKernel.launch(RopeHeadsInvQuantArgs {
        x: &attended,
        positions: a.place.positions,
        rotation: a.rotation,
        codes: a.codes,
        scales: a.scales,
    })
}

impl Kernel<AttentionQuant> for AttentionQuantKernel {
    fn launch(&self, a: AttentionQuantArgs<'_>) -> Result<()> {
        launch_attend_inv_quant(a, false, None)
    }
}

impl Kernel<AttendRopeInvQuant> for AttendRopeInvQuantKernel {
    fn launch(&self, a: AttentionQuantArgs<'_>) -> Result<()> {
        launch_attend_inv_quant(a, true, None)
    }
}

impl Kernel<AttendRopeInvQuantDedup> for AttendRopeInvQuantDedupKernel {
    fn launch(&self, a: AttendRopeInvQuantDedupArgs<'_>) -> Result<()> {
        launch_attend_inv_quant(a.attend, true, Some((a.dedup_meta, a.dedup_upack)))
    }
}

pub(super) fn register() {
    register::kernel::<SparseAttention>("", SparseAttentionKernel);
    register::kernel::<AttentionQuant>("", AttentionQuantKernel);
    register::kernel::<AttendRopeInvQuant>("", AttendRopeInvQuantKernel);
    register::kernel::<SelectionUnion>("", SelectionUnionKernel);
    register::kernel::<AttendRopeInvQuantDedup>("", AttendRopeInvQuantDedupKernel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h64_dispatch_plan_covers_all_wave_regimes() {
        let sms = 148;
        let bpt = 10;

        // Single-wave cluster and PARTS=1 regimes.
        assert_eq!(
            h64_dispatch_plan(36, sms, bpt, 512),
            H64Plan::Single { parts: 4 }
        );
        assert_eq!(
            h64_dispatch_plan(72, sms, bpt, 512),
            H64Plan::Single { parts: 2 }
        );
        assert_eq!(
            h64_dispatch_plan(96, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );
        assert_eq!(
            h64_dispatch_plan(148, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );

        // 2-wave straggler: zero-HBM TailCluster(4) for rem <= sms/4, TailCluster(2) for
        // sms/4 < rem <= sms/2 (c=128 M=192), and zero-HBM Single(1) above sms/2 (bpt <= 10).
        assert_eq!(
            h64_dispatch_plan(166, sms, bpt, 512),
            H64Plan::TailCluster {
                full: 148,
                tail_parts: 4
            }
        );
        assert_eq!(
            h64_dispatch_plan(192, sms, bpt, 512),
            H64Plan::TailCluster {
                full: 148,
                tail_parts: 2
            }
        );
        assert_eq!(
            h64_dispatch_plan(234, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );
        assert_eq!(h64_dispatch_plan(234, sms, 16, 512), H64Plan::SplitKv);
        assert_eq!(
            h64_dispatch_plan(288, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );
        assert_eq!(
            h64_dispatch_plan(296, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );

        // 3-wave and 4-wave stragglers use zero-HBM TailCluster(4) or TailCluster(2).
        assert_eq!(
            h64_dispatch_plan(312, sms, bpt, 512),
            H64Plan::TailCluster {
                full: 296,
                tail_parts: 4
            }
        );
        assert_eq!(
            h64_dispatch_plan(360, sms, bpt, 512),
            H64Plan::TailCluster {
                full: 296,
                tail_parts: 2
            }
        );
        assert_eq!(
            h64_dispatch_plan(384, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );
        assert_eq!(
            h64_dispatch_plan(468, sms, bpt, 512),
            H64Plan::TailCluster {
                full: 444,
                tail_parts: 4
            }
        );
        assert_eq!(
            h64_dispatch_plan(4096, sms, bpt, 512),
            H64Plan::Single { parts: 1 }
        );

        // Window-only SWA stays single-launch.
        assert_eq!(
            h64_dispatch_plan(16, sms, 2, 0),
            H64Plan::Single { parts: 2 }
        );
        assert_eq!(
            h64_dispatch_plan(96, sms, 2, 0),
            H64Plan::Single { parts: 1 }
        );
        assert_eq!(
            h64_dispatch_plan(312, sms, 2, 0),
            H64Plan::Single { parts: 1 }
        );
    }
}
