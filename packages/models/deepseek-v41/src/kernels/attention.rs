//! Sliding-window and sparse compressed NVFP4/MXFP8 attention kernels.

use uniserve::compute::{self, Arg, Grid, Value};
use uniserve::kernel::{Kernel, Op, listed};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Result, register};

use super::kv::{Place, SourceRows};
use super::rope::{RopeHeadsInvQuantArgs, RopeHeadsInvQuantKernel, Rotation};
use super::{ATTEND_SM100, DEVICE_SMS, LINEAR_PROGRAMS, Param, launch, warps};

/// The arguments of [`Attend`].
pub struct AttendArgs<'a> {
    pub query: &'a Tensor,
    pub list: &'a Tensor,
    pub win_plane: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub sink: &'a Tensor,
    pub window: usize,
    pub positions: usize,
    pub source: Option<SourceRows>,
    pub scale: f32,
    pub out: &'a mut Tensor,
}

/// Each token's heads over packed MXFP8 window keys and packed NVFP4 selected compressed entries.
pub struct Attend;

impl Op for Attend {
    const NAME: &'static str = "attend";
    type Args<'a> = AttendArgs<'a>;

    fn arguments<'a>(a: &'a mut AttendArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.query),
            Arg::Read(a.list),
            Arg::Read(a.win_plane),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::Read(a.sink),
            Arg::Integer(a.window),
            Arg::Integer(a.positions),
            Arg::Integer(usize::from(a.source.is_some())),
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
        arguments.extend([Arg::Float(a.scale), Arg::Write(a.out)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AttendArgs<'a>> {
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
        Ok(AttendArgs {
            query: query.read()?,
            list: list.read()?,
            win_plane: win_plane.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            sink: sink.read()?,
            window: window.integer()?,
            positions: window_positions.integer()?,
            source,
            scale: scale.float()?,
            out: out.write()?,
        })
    }
}

struct AttendKernel;

const ATTEND_BLOCK: usize = 32;
const ATTEND_PARTS: usize = 10;

impl Kernel<Attend> for AttendKernel {
    fn launch(&self, a: AttendArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let (topk, ratio, entry) = match a.source {
            Some(source) => (a.list.width(), source.ratio, source.entry_off),
            None => (0, 1, 0),
        };

        // Dispatch Blackwell `sm_100a` `tcgen05.mma.cta_group::1.kind::f16` + hardware `F2FP`
        // NVFP4/MXFP8 attention: 16-head/CTA for low-BS (`tokens <= 8`) or non-32-head shapes,
        // and 32-head/CTA single-CTA persistent (`2x` fewer KV loads/dequants) for `tokens >= 9`.
        if dim == 512 && heads.is_multiple_of(16) && (topk == 0 || topk.is_multiple_of(64)) {
            let requests = a.place.offsets.len() - 1;
            let width = a.win_plane.width();
            let page_size = a.win_plane.shape()[1];
            let pitch = a.place.tables.width();
            let use_h32 = heads == 32 && tokens >= 9;
            let parts = if topk == 0 {
                1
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
            };
            let mut partial = match parts {
                1 => Tensor::temporary(&[1], DType::F32),
                _ => Tensor::temporary(&[tokens, heads, parts, dim + 2], DType::F32),
            };
            let list_arg = if topk == 0 { a.place.positions } else { a.list };
            let kernel_name = if use_h32 {
                "attend_h32_cuda"
            } else {
                "attend_cuda"
            };
            let grid_blocks = if use_h32 {
                [(tokens * parts).min(2 * DEVICE_SMS), 1, 1]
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
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.window),
                Arg::Integer(entry),
                Arg::Float(a.scale),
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
            return compute::launch(
                &reduce_mod,
                Grid {
                    blocks: [tokens, heads, 1],
                },
                &mut rargs,
            );
        }

        let [page, lanes] = a.place.constants(a.win_plane);
        let sizes = a.place.sizes(a.win_plane);

        let group = heads.min(16);
        let programs = tokens * (heads / group);
        let blocks = (a.positions + topk) / ATTEND_BLOCK;
        let parts = match tokens >= 128 {
            true => 1,
            false => LINEAR_PROGRAMS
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
}

/// The arguments of [`AttendInvQuant`].
pub struct AttendInvQuantArgs<'a> {
    pub query: &'a Tensor,
    pub list: &'a Tensor,
    pub win_plane: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub sink: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub window: usize,
    pub positions: usize,
    pub source: Option<SourceRows>,
    pub scale: f32,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
}

/// Fused attention + inverse partial-RoPE + per-32 MXFP8 quantization, writing `(codes, scales)`
/// directly for `wo_a` without materializing the `[tokens, heads, 512]` BF16 intermediate.
pub struct AttendInvQuant;

impl Op for AttendInvQuant {
    const NAME: &'static str = "attend_inv_quant";
    type Args<'a> = AttendInvQuantArgs<'a>;

    fn arguments<'a>(a: &'a mut AttendInvQuantArgs<'_>) -> Vec<Arg<'a>> {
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
            Arg::Integer(a.window),
            Arg::Integer(a.positions),
            Arg::Integer(usize::from(a.source.is_some())),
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
            Arg::Float(a.scale),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AttendInvQuantArgs<'a>> {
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
        Ok(AttendInvQuantArgs {
            query: query.read()?,
            list: list.read()?,
            win_plane: win_plane.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            sink: sink.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            window: window.integer()?,
            positions: window_positions.integer()?,
            source,
            scale: scale.float()?,
            codes: codes.write()?,
            scales: scales.write()?,
        })
    }
}

struct AttendInvQuantKernel;

impl Kernel<AttendInvQuant> for AttendInvQuantKernel {
    fn launch(&self, a: AttendInvQuantArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let (topk, ratio, entry) = match a.source {
            Some(source) => (a.list.width(), source.ratio, source.entry_off),
            None => (0, 1, 0),
        };
        let rope_dim = 2 * a.rotation.freq.len();

        if dim == 512
            && heads.is_multiple_of(16)
            && rope_dim == 64
            && a.query.dtype() == DType::Bf16
            && (topk == 0 || topk.is_multiple_of(64))
        {
            let requests = a.place.offsets.len() - 1;
            let width = a.win_plane.width();
            let page_size = a.win_plane.shape()[1];
            let pitch = a.place.tables.width();
            // `attend_g4_cuda` (1 CTA/SM, 221 KB SMEM) regresses vs 2-CTA/SM `attend_cuda`
            // across BS=8..128 when 4 verification tokens have moderate top-512 union blowup;
            // keep `attend_cuda` / `attend_h32_cuda` with fused inv-RoPE + MXFP8 quant.
            let use_g4 = false;
            let use_h32 = heads == 32 && tokens >= 9;
            let parts = if topk == 0 {
                1
            } else if use_g4 {
                if tokens <= 32 {
                    10
                } else if tokens <= 64 {
                    8
                } else if tokens <= 128 {
                    4
                } else if tokens <= 256 {
                    2
                } else {
                    1
                }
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
            };
            let list_arg = if topk == 0 { a.place.positions } else { a.list };
            let kernel_name = if use_g4 {
                "attend_g4_cuda"
            } else if use_h32 {
                "attend_h32_cuda"
            } else {
                "attend_cuda"
            };
            let grid_blocks = if use_g4 {
                [(tokens.div_ceil(4) * parts).min(DEVICE_SMS), 1, 1]
            } else if use_h32 {
                [(tokens * parts).min(2 * DEVICE_SMS), 1, 1]
            } else {
                [tokens, heads / 16, parts]
            };
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let has_yarn = a.rotation.yarn.is_some();

            if parts == 1 {
                let mut partial = Tensor::temporary(&[1], DType::F32);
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
                        ("YARN", Value::Bool(has_yarn)),
                        ("FUSE_QUANT", Value::Bool(true)),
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
                    Arg::Write(&mut partial),
                    Arg::Integer(requests),
                    Arg::Integer(tokens),
                    Arg::Integer(width),
                    Arg::Integer(pitch),
                    Arg::Integer(a.window),
                    Arg::Integer(entry),
                    Arg::Float(a.scale),
                    Arg::Float(factor),
                    Arg::Float(low),
                    Arg::Float(high),
                ];
                return compute::launch(
                    &module,
                    Grid {
                        blocks: grid_blocks,
                    },
                    &mut args,
                );
            }

            let mut dummy_out = Tensor::temporary(&[1], DType::Bf16);
            let mut partial = Tensor::temporary(&[tokens, heads, parts, dim + 2], DType::F32);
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
                Arg::Write(&mut dummy_out),
                Arg::Write(&mut partial),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.window),
                Arg::Integer(entry),
                Arg::Float(a.scale),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: grid_blocks,
                },
                &mut args,
            )?;

            let reduce_mod = compute::module(
                ATTEND_SM100,
                &[
                    ("kernel", Value::Text("attend_reduce_inv_quant_cuda")),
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
                Arg::Float(factor),
                Arg::Float(low),
                Arg::Float(high),
            ];
            return compute::launch(
                &reduce_mod,
                Grid {
                    blocks: [tokens, heads, 1],
                },
                &mut rargs,
            );
        }

        let mut attended = a.query.like();
        AttendKernel.launch(AttendArgs {
            query: a.query,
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
}

pub(super) fn register() {
    register::kernel::<Attend>("", AttendKernel);
    register::kernel::<AttendInvQuant>("", AttendInvQuantKernel);
}
