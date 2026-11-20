//! The operators DeepSeek-V4.1 computes beyond the base's, each with its Triton program
//! (`deepseek_v41.py`): the block-scaled products, the routed experts, the engram lookups, the
//! hyper-connections, the two-level 128K sparse indexer, the compact MXFP8/NVFP4 attention and
//! the DSpark speculative drafter.
//!
//! Each operator is declared here with its kernel, registered by [`register`].

use layers::ops::TensorExt;
use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::{Kernel, Op, listed};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, register};

/// The programs' source, `deepseek_v41.py`.
const TEXT: &str = include_str!("deepseek_v41.py");

/// Blackwell `sm_100a` CUDA C++ 128K radix top-k kernels (`Source::Cuda`).
const RADIX_TOPK_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "radix_topk.cu",
            text: include_str!("radix_topk.cu"),
        },
        File {
            path: "radix_topk_build.py",
            text: include_str!("radix_topk_build.py"),
        },
    ],
    module: "radix_topk_build",
};

/// Blackwell `sm_100a` CUDA C++ DSpark distributed local-top-1 argmax kernels (`Source::Cuda`).
const DSPARK_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "dspark_cuda.cu",
            text: include_str!("dspark_cuda.cu"),
        },
        File {
            path: "dspark_cuda_build.py",
            text: include_str!("dspark_cuda_build.py"),
        },
    ],
    module: "dspark_cuda_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 MoE cubins.
const MOE_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "moe_sm100_build.py",
            text: include_str!("moe_sm100_build.py"),
        },
        File {
            path: "moe_sm100.cu",
            text: include_str!("moe_sm100.cu"),
        },
    ],
    module: "moe_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 Indexer cubins.
const INDEX_SCORE_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "index_score_sm100_build.py",
            text: include_str!("index_score_sm100_build.py"),
        },
        File {
            path: "index_score_sm100.cu",
            text: include_str!("index_score_sm100.cu"),
        },
    ],
    module: "index_score_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` Sparse Attention cubins.
const ATTEND_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "attend_sm100_build.py",
            text: include_str!("attend_sm100_build.py"),
        },
        File {
            path: "attend_sm100.cu",
            text: include_str!("attend_sm100.cu"),
        },
    ],
    module: "attend_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` HC, RoPE, and quant cubins.
const HC_ROPE_QUANT_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "hc_rope_quant_sm100_build.py",
            text: include_str!("hc_rope_quant_sm100_build.py"),
        },
        File {
            path: "hc_rope_quant_sm100.cu",
            text: include_str!("hc_rope_quant_sm100.cu"),
        },
    ],
    module: "hc_rope_quant_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` dense MXFP8 GEMM cubins.
const BLOCK_LINEAR_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "block_linear_sm100_build.py",
            text: include_str!("block_linear_sm100_build.py"),
        },
        File {
            path: "block_linear_sm100.cu",
            text: include_str!("block_linear_sm100.cu"),
        },
    ],
    module: "block_linear_sm100_build",
};

/// Whether the self-authored Blackwell `sm_100a` dense MXFP8 GEMM suite (`v3` / `mma_v2` / `v4c`)
/// strictly improves over cuBLASLt `Mxfp8Gemm` for this linear shape and token count.
/// Compiles and launches one cubin from [`MOE_SM100`] over `grid`.
fn launch_moe_cuda(
    constants: &[Constant],
    grid: [usize; 3],
    arguments: &mut [Arg<'_>],
) -> Result<()> {
    let module = compute::module(MOE_SM100, constants)?;
    compute::launch(&module, Grid { blocks: grid }, arguments)
}

/// Whether the self-authored Blackwell `sm_100a` `tcgen05` MoE kernels serve this expert geometry.
pub fn supports_sm100_moe(held: usize, hidden: usize, intermediate: usize, tile: usize) -> bool {
    held <= 512
        && hidden.is_multiple_of(256)
        && intermediate >= 128
        && intermediate.is_multiple_of(64)
        && matches!(tile, 16 | 32)
}

/// The programs, each the function of its operator's name in a module of that name: one source,
/// the file named for each.
const PROGRAMS: [&str; 37] = [
    "block_linear",
    "bf16_linear",
    "linear_sum",
    "swiglu_quant",
    "route",
    "align",
    "quantize",
    "expert_gemm",
    "expert_act_quant",
    "combine",
    "hc_mix",
    "hc_mix_weights",
    "hc_reduce",
    "hc_post",
    "hc_expand",
    "rope_heads",
    "rope_heads_index",
    "split_q_kv_norm",
    "compress",
    "index_score_full",
    "select_topk_full",
    "select_candidate_blocks",
    "index_score_candidates",
    "select_topk_candidates",
    "attend",
    "attend_sum",
    "commit",
    "engram_hash",
    "engram_lookup",
    "engram_gate",
    "stream_mean_cat",
    "dspark_write_context",
    "dspark_build_block",
    "dspark_attend",
    "dspark_markov_argmax",
    "dspark_pack_drafts",
    "dspark_pop_draft",
];

/// The file of every program's module, `<program>.py`, each holding the whole source.
const FILES: [File; 37] = [
    File {
        path: "block_linear.py",
        text: TEXT,
    },
    File {
        path: "bf16_linear.py",
        text: TEXT,
    },
    File {
        path: "linear_sum.py",
        text: TEXT,
    },
    File {
        path: "swiglu_quant.py",
        text: TEXT,
    },
    File {
        path: "route.py",
        text: TEXT,
    },
    File {
        path: "align.py",
        text: TEXT,
    },
    File {
        path: "quantize.py",
        text: TEXT,
    },
    File {
        path: "expert_gemm.py",
        text: TEXT,
    },
    File {
        path: "expert_act_quant.py",
        text: TEXT,
    },
    File {
        path: "combine.py",
        text: TEXT,
    },
    File {
        path: "hc_mix.py",
        text: TEXT,
    },
    File {
        path: "hc_mix_weights.py",
        text: TEXT,
    },
    File {
        path: "hc_reduce.py",
        text: TEXT,
    },
    File {
        path: "hc_post.py",
        text: TEXT,
    },
    File {
        path: "hc_expand.py",
        text: TEXT,
    },
    File {
        path: "rope_heads.py",
        text: TEXT,
    },
    File {
        path: "rope_heads_index.py",
        text: TEXT,
    },
    File {
        path: "split_q_kv_norm.py",
        text: TEXT,
    },
    File {
        path: "compress.py",
        text: TEXT,
    },
    File {
        path: "index_score_full.py",
        text: TEXT,
    },
    File {
        path: "select_topk_full.py",
        text: TEXT,
    },
    File {
        path: "select_candidate_blocks.py",
        text: TEXT,
    },
    File {
        path: "index_score_candidates.py",
        text: TEXT,
    },
    File {
        path: "select_topk_candidates.py",
        text: TEXT,
    },
    File {
        path: "attend.py",
        text: TEXT,
    },
    File {
        path: "attend_sum.py",
        text: TEXT,
    },
    File {
        path: "commit.py",
        text: TEXT,
    },
    File {
        path: "engram_hash.py",
        text: TEXT,
    },
    File {
        path: "engram_lookup.py",
        text: TEXT,
    },
    File {
        path: "engram_gate.py",
        text: TEXT,
    },
    File {
        path: "stream_mean_cat.py",
        text: TEXT,
    },
    File {
        path: "dspark_write_context.py",
        text: TEXT,
    },
    File {
        path: "dspark_build_block.py",
        text: TEXT,
    },
    File {
        path: "dspark_attend.py",
        text: TEXT,
    },
    File {
        path: "dspark_markov_argmax.py",
        text: TEXT,
    },
    File {
        path: "dspark_pack_drafts.py",
        text: TEXT,
    },
    File {
        path: "dspark_pop_draft.py",
        text: TEXT,
    },
];

/// Triton's pointer type of a tensor's elements. Every operand is a tensor the base allocated or
/// a weight, whose rows start on sixteen-byte bounds.
fn pointer(tensor: &Tensor) -> Value {
    let name = match tensor.dtype() {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        DType::Fp8 => "*fp8e4nv",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::U32 => "*u32",
        DType::U8 => "*u8",
    };
    Value::Type {
        name,
        aligned: true,
    }
}

/// One launch argument of a program, in its parameter order, by its parameter's name.
enum Param<'a> {
    Read(&'static str, &'a Tensor),
    Write(&'static str, &'a mut Tensor),
    /// An `i64`.
    Int(&'static str, usize),
    /// An `fp32`.
    Float(&'static str, f32),
}

/// Compiles the Triton function `kernel` for its arguments' types and `constants` (its
/// `constexpr` parameters and launch options), and launches it over `grid`.
fn launch(
    kernel: &'static str,
    params: Vec<Param<'_>>,
    constants: &[Constant],
    grid: [usize; 3],
) -> Result<()> {
    let mut compiled: Vec<Constant> = constants.to_vec();
    let mut arguments = Vec::with_capacity(params.len());
    for param in params {
        match param {
            Param::Read(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Read(tensor));
            }
            Param::Write(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Write(tensor));
            }
            Param::Int(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "i64",
                        aligned: value % 16 == 0,
                    },
                ));
                arguments.push(Arg::Integer(value));
            }
            Param::Float(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "fp32",
                        aligned: false,
                    },
                ));
                arguments.push(Arg::Float(value));
            }
        }
    }

    let Some(index) = PROGRAMS.iter().position(|program| *program == kernel) else {
        return Err(Error::new(format!("no program `{kernel}`")));
    };
    let source = Source::Triton {
        files: std::slice::from_ref(&FILES[index]),
        module: PROGRAMS[index],
        kernel,
    };
    let module = compute::module(source, &compiled)?;
    compute::launch(&module, Grid { blocks: grid }, &mut arguments)
}

/// A program's warps.
fn warps(count: i64) -> Constant {
    ("num_warps", Value::Integer(count))
}

/// The lanes the programs over a batch's requests search its offsets in: a power of two
/// beyond the batch's requests.
fn request_lanes(offsets: &Tensor) -> Constant {
    (
        "REQUESTS",
        Value::from(offsets.len().next_power_of_two().max(2)),
    )
}

/// Declares an operator of named fields, in the order its kernel reads them: `read`
/// (`&Tensor`), `write` (`&mut Tensor`), `float` (`f32`) and `integer` (`usize`).
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: operator!(@type 'a, $kind),)*
        }

        impl Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<$args<'a>> {
                let [$($field),*] = listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: operator!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut Tensor };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { Arg::Read($value) };
    (@arg write, $value:expr) => { Arg::Write(&mut *$value) };
    (@arg float, $value:expr) => { Arg::Float($value) };
    (@arg integer, $value:expr) => { Arg::Integer($value) };

    (@from read, $value:ident) => { $value.read()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

operator! {
    /// Quantizes `x` `[rows, width]` BF16 per 32 channels to E4M3 `codes` `[rows, width]` and
    /// E8M0 exponent `scales` `[rows, width / 32]` U8.
    Quantize, QuantizeArgs = "quantize" {
        x: read,
        codes: write,
        scales: write,
    }
}

struct QuantizeKernel;

impl Kernel<Quantize> for QuantizeKernel {
    fn launch(&self, a: QuantizeArgs<'_>) -> Result<()> {
        let (rows, width) = (a.x.len(), a.x.width());
        if rows == 0 {
            return Ok(());
        }

        if rows >= 64 && width.is_multiple_of(32) && a.x.dtype() == DType::Bf16 {
            let n_u4 = rows * (width / 8);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("quantize_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::Integer(rows),
                Arg::Integer(width),
            ];
            return compute::launch(&module, Grid::linear(n_u4.div_ceil(256)), &mut args);
        }

        launch(
            "quantize",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("codes_ptr", a.codes),
                Param::Write("scales_ptr", a.scales),
                Param::Int("rows", rows),
                Param::Int("width", width),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [rows, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// `out[:, g] = codes[:, g] · weight[g]ᵀ` for each of `groups` groups over pre-quantized
    /// E4M3 activations `(codes, a_scale)` and E4M3 block-scaled `weight` (`scale` per 32 × 32).
    BlockLinear, BlockLinearArgs = "block_linear" {
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        groups: integer,
        out: write,
    }
}

struct BlockLinearKernel;

/// The streaming multiprocessors of the device the deployment serves on (a GB200's), which a
/// launch of few output tiles splits its depth to fill.
const DEVICE_SMS: usize = 152;

/// The programs a product of few rows aims at: twice the device's multiprocessors.
const LINEAR_PROGRAMS: usize = 2 * DEVICE_SMS;

/// The fewest channels of the depth one program of a split product sums.
const LINEAR_CHUNK: usize = 512;

/// The weight rows of one program of [`BlockLinear`] at a decode: the product's first operand.
const LINEAR_COLUMNS: usize = 128;

impl Kernel<BlockLinear> for BlockLinearKernel {
    fn launch(&self, a: BlockLinearArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.codes.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        if a.weight.dtype() != DType::Fp8
            || a.weight.width() != depth
            || depth % 32 != 0
            || a.out.width() != a.groups * columns
        {
            return Err(Error::new(format!(
                "block_linear of {:?} over {} groups of {:?} ({:?}) into {:?}",
                a.codes.shape(),
                a.groups,
                a.weight.shape(),
                a.weight.dtype(),
                a.out.shape()
            )));
        }

        // Self-authored Blackwell `sm_100a` `tcgen05` MXFP8 dense and fused grouped linear
        // (`block_linear_sm100.cu`): runs all groups in one persistent launch with zero weight
        // scale pre-packing and zero `swizzle_a_scale` overhead.
        let scale_rows = a.scale.len();
        let w_scale_block_n =
            if columns.is_multiple_of(32) && scale_rows == a.groups * (columns / 32) {
                32usize
            } else {
                0usize
            };
        if w_scale_block_n == 32
            && columns.is_multiple_of(128)
            && depth.is_multiple_of(128)
            && a.out.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.a_scale.dtype() == DType::U8
            && a.scale.dtype() == DType::U8
        {
            let bm = if rows <= 8 {
                8usize
            } else if rows <= 16 {
                16usize
            } else if rows <= 32 {
                32usize
            } else {
                64usize
            };
            let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
            let max_sp = (depth / 512).max(1);
            let target_ctas = if a.groups > 1 {
                DEVICE_SMS
            } else {
                2 * DEVICE_SMS
            };
            let raw_sp = target_ctas / base_tiles.max(1);
            let splits_req = if base_tiles >= 128 {
                1usize
            } else if raw_sp >= 8 && max_sp >= 8 {
                8usize
            } else if raw_sp >= 4 && max_sp >= 4 {
                4usize
            } else if raw_sp >= 2 && max_sp >= 2 {
                2usize
            } else {
                1usize
            };
            let chunk_k = match splits_req {
                1 => depth,
                _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
            };
            let splits = depth.div_ceil(chunk_k);
            let grid_blocks = (base_tiles * splits).clamp(1, 3 * DEVICE_SMS);
            let a_pitch = a.codes.width();
            let s_pitch = a.a_scale.width();
            let out_pitch = a.out.width();
            let count = rows * out_pitch;
            let mut partial = match splits {
                1 => Tensor::temporary(&[1], DType::F32),
                _ => Tensor::temporary(&[splits, count], DType::F32),
            };
            let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

            let module = compute::module(
                BLOCK_LINEAR_SM100,
                &[
                    ("kernel", Value::Text("block_linear_tcgen05_sm100")),
                    ("bm", Value::from(bm)),
                    ("stages", Value::Integer(3)),
                    ("split_k", Value::Bool(splits > 1)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.scale),
                Arg::Write(&mut *a.out),
                Arg::Write(&mut partial),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(rows),
                Arg::Integer(columns),
                Arg::Integer(depth),
                Arg::Integer(a_pitch),
                Arg::Integer(s_pitch),
                Arg::Integer(out_pitch),
                Arg::Integer(a.groups),
                Arg::Integer(splits),
                Arg::Integer(chunk_k),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            )?;
            if splits == 1 {
                return Ok(());
            }
            let sum_mod = compute::module(
                BLOCK_LINEAR_SM100,
                &[("kernel", Value::Text("linear_sum_sm100"))],
            )?;
            let mut sargs = vec![
                Arg::Read(&partial),
                Arg::Write(a.out),
                Arg::Integer(count),
                Arg::Integer(splits),
            ];
            return compute::launch(&sum_mod, Grid::linear(count.div_ceil(1024)), &mut sargs);
        }

        // Measured GB200 sm_100a MXFP8 tile, split-K, warp and pipeline configurations across
        // decode, DSpark verify (M=4..768) and prefill. Wide shallow projections (`wq_b`,
        // `indexer.wq_b`, `sh_dn`) run single-pass (`splits = 1`) to avoid extra `linear_sum`
        // launches and FP32 partial round-trips.
        let (tile, block_n, block_k, warp_count, stages, splits) = if a.groups > 1 {
            match rows {
                0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3, 0),
                17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3, 0),
                _ => (64, LINEAR_COLUMNS, 256, 4, 3, 4),
            }
        } else if depth <= 640 && columns >= 2048 {
            let (tile, block_n, warp_count) = match rows {
                0..=16 => (16, LINEAR_COLUMNS, 4),
                17..=192 => (64, LINEAR_COLUMNS, 4),
                193..=512 => (128, LINEAR_COLUMNS, 4),
                _ => (128, 2 * LINEAR_COLUMNS, 8),
            };
            (tile, block_n, 128, warp_count, 3, 1)
        } else if depth <= 1280 && columns >= 2048 {
            let (tile, block_k, warp_count, stages) = match rows {
                0..=16 => (16, 256, 4, 3),
                17..=128 => (64, 256, 4, 4),
                129..=256 => (128, 256, 8, 4),
                _ => (128, 128, 4, 3),
            };
            (tile, LINEAR_COLUMNS, block_k, warp_count, stages, 1)
        } else if depth >= 2560 && columns <= 2048 {
            match rows {
                0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3, 0),
                17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3, 0),
                33..=256 => (64, LINEAR_COLUMNS, 256, 8, 3, 4),
                257..=512 => (
                    128,
                    LINEAR_COLUMNS,
                    256,
                    8,
                    3,
                    if columns >= 1536 { 2 } else { 4 },
                ),
                _ => (
                    128,
                    LINEAR_COLUMNS,
                    256,
                    8,
                    3,
                    if columns >= 1536 { 1 } else { 2 },
                ),
            }
        } else {
            let (tile, block_n, block_k, warp_count, stages) = match rows {
                0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3),
                17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3),
                33..=64 => (64, LINEAR_COLUMNS, 256, 4, 4),
                65..=255 => (128, LINEAR_COLUMNS, 256, 8, 4),
                _ if columns >= 16384 => (128, 2 * LINEAR_COLUMNS, 256, 8, 3),
                _ => (128, LINEAR_COLUMNS, 128, 4, 4),
            };
            (tile, block_n, block_k, warp_count, stages, 0)
        };

        let splits = match splits {
            0 => {
                let programs = columns.div_ceil(block_n) * rows.div_ceil(tile) * a.groups;
                LINEAR_PROGRAMS
                    .div_ceil(programs)
                    .clamp(1, (depth / LINEAR_CHUNK).max(1))
            }
            explicit => explicit.clamp(1, (depth / LINEAR_CHUNK).max(1)),
        };
        let chunk = match splits {
            1 => depth,
            _ => depth.div_ceil(splits).div_ceil(block_k) * block_k,
        };
        let splits = depth.div_ceil(chunk);

        let (a_pitch, s_pitch, out_pitch) = (a.codes.width(), a.a_scale.width(), a.out.width());
        let count = rows * a.groups * columns;
        let mut partial = match splits {
            1 => None,
            _ => Some(Tensor::temporary(&[splits, count], DType::F32)),
        };
        let target = match partial.as_mut() {
            Some(partial) => Param::Write("out_ptr", partial),
            None => Param::Write("out_ptr", &mut *a.out),
        };
        launch(
            "block_linear",
            vec![
                Param::Read("codes_ptr", a.codes),
                Param::Read("a_scale_ptr", a.a_scale),
                Param::Read("w_ptr", a.weight),
                Param::Read("s_ptr", a.scale),
                target,
                Param::Int("rows", rows),
                Param::Int("columns", columns),
                Param::Int("depth", depth),
                Param::Int("a_pitch", a_pitch),
                Param::Int("s_pitch", s_pitch),
                Param::Int("out_pitch", out_pitch),
                Param::Int("chunk", chunk),
                Param::Int("groups", a.groups),
            ],
            &[
                ("BLOCK_M", Value::from(tile)),
                ("BLOCK_N", Value::from(block_n)),
                ("BLOCK_K", Value::from(block_k)),
                ("SPLIT", Value::Bool(splits > 1)),
                warps(warp_count),
                ("num_stages", Value::Integer(stages)),
            ],
            [
                columns.div_ceil(block_n),
                rows.div_ceil(tile),
                a.groups * splits,
            ],
        )?;

        let Some(partial) = partial else {
            return Ok(());
        };
        launch(
            "linear_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Write("out_ptr", a.out),
                Param::Int("count", count),
                Param::Int("splits", splits),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [count.div_ceil(1024), 1, 1],
        )
    }
}

operator! {
    /// Fused grouped MXFP8 linear + BF16 rounding + per-32 MXFP8 quantization (`wo_a -> wo_b`):
    /// runs `block_linear_tcgen05_sm100` in split-K mode (`splits >= 2`) followed by
    /// `linear_sum_quant_sm100`, eliminating the `[rows, groups * columns]` BF16 round-trip and
    /// standalone `quantize` launch (bit-exact with `block_linear -> BF16 -> quantize`).
    BlockLinearQuant, BlockLinearQuantArgs = "block_linear_quant_sm100" {
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        groups: integer,
        out_codes: write,
        out_scales: write,
    }
}

struct BlockLinearQuantKernel;

impl Kernel<BlockLinearQuant> for BlockLinearQuantKernel {
    fn launch(&self, a: BlockLinearQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.codes.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        let bm = if rows <= 8 {
            8usize
        } else if rows <= 16 {
            16usize
        } else if rows <= 32 {
            32usize
        } else {
            64usize
        };
        let stages = 3i64;
        let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
        let max_sp = (depth / 512).max(1);
        let raw_sp = DEVICE_SMS / base_tiles.max(1);
        let splits_req = if raw_sp >= 8 && max_sp >= 8 {
            8usize
        } else if raw_sp >= 4 && max_sp >= 4 {
            4usize
        } else if max_sp >= 2 {
            2usize
        } else {
            1usize
        };
        let chunk_k = match splits_req {
            1 => depth,
            _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
        };
        let splits = depth.div_ceil(chunk_k);
        if splits <= 1 {
            let mut tmp = Tensor::temporary(&[rows, a.groups * columns], DType::Bf16);
            BlockLinearKernel.launch(BlockLinearArgs {
                codes: a.codes,
                a_scale: a.a_scale,
                weight: a.weight,
                scale: a.scale,
                groups: a.groups,
                out: &mut tmp,
            })?;
            return QuantizeKernel.launch(QuantizeArgs {
                x: &tmp,
                codes: a.out_codes,
                scales: a.out_scales,
            });
        }

        let grid_blocks = (base_tiles * splits).clamp(1, 2 * DEVICE_SMS);
        let a_pitch = a.codes.width();
        let s_pitch = a.a_scale.width();
        let out_pitch = a.out_codes.width();
        let count = rows * out_pitch;
        let mut dummy_out = Tensor::temporary(&[1], DType::Bf16);
        let mut partial = Tensor::temporary(&[splits, count], DType::F32);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

        let module = compute::module(
            BLOCK_LINEAR_SM100,
            &[
                ("kernel", Value::Text("block_linear_tcgen05_sm100")),
                ("bm", Value::from(bm)),
                ("stages", Value::Integer(stages)),
                ("split_k", Value::Bool(true)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.codes),
            Arg::Read(a.a_scale),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            Arg::Write(&mut dummy_out),
            Arg::Write(&mut partial),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(rows),
            Arg::Integer(columns),
            Arg::Integer(depth),
            Arg::Integer(a_pitch),
            Arg::Integer(s_pitch),
            Arg::Integer(out_pitch),
            Arg::Integer(a.groups),
            Arg::Integer(splits),
            Arg::Integer(chunk_k),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        )?;

        let sum_q_mod = compute::module(
            BLOCK_LINEAR_SM100,
            &[("kernel", Value::Text("linear_sum_quant_sm100"))],
        )?;
        let mut qargs = vec![
            Arg::Read(&partial),
            Arg::Write(a.out_codes),
            Arg::Write(a.out_scales),
            Arg::Integer(count),
            Arg::Integer(splits),
        ];
        compute::launch(
            &sum_q_mod,
            Grid::linear((count / 32).div_ceil(8)),
            &mut qargs,
        )
    }
}

operator! {
    /// Dense BF16 product `out = x · weightᵀ` accumulated and written in FP32 without
    /// intermediate BF16 rounding (used for `gate`, `compressor`, row-parallel `wo_b`, and `head`).
    Bf16Linear, Bf16LinearArgs = "bf16_linear" {
        x: read,
        weight: read,
        out: write,
    }
}

struct Bf16LinearKernel;

impl Kernel<Bf16Linear> for Bf16LinearKernel {
    fn launch(&self, a: Bf16LinearArgs<'_>) -> Result<()> {
        let (rows, columns, depth) = (a.x.len(), a.weight.len(), a.x.width());
        if rows == 0 {
            return Ok(());
        }
        // Measured GB200 sm_100a BF16->FP32 configurations for `wo_b` (shallow), `gate`/
        // `compressor` (narrow deep), and `head` (wide vocab, single-pass).
        let (tile, block_n, block_k, warp_count, stages, splits) = if depth <= 512 {
            match rows {
                0..=16 => (16, 32, 64, 4, 4, 1),
                17..=64 => (64, 64, 64, 8, 4, 1),
                65..=256 => (64, 64, 64, 4, 3, 1),
                _ => (128, 128, 64, 4, 3, 1),
            }
        } else if columns >= 8192 {
            match rows {
                0..=16 => (16, 128, 128, 4, 3, 1),
                17..=64 => (64, 128, 64, 4, 4, 1),
                65..=512 => (128, 256, 64, 8, 4, 1),
                _ => (128, 128, 64, 4, 3, 1),
            }
        } else if columns <= 1024 && depth >= 2048 {
            match rows {
                0..=16 => (16, 32, 128, 4, 3, 4),
                17..=256 => (64, 64, 128, 8, 3, 4),
                _ => (64, 128, 128, 4, 3, 4),
            }
        } else {
            let block_n = 64;
            let (tile, block_k, warp_count, stages) = match rows {
                0..=16 => (16, 128, 4, 3),
                17..=64 => (32, 128, 4, 3),
                65..=255 => (64, 128, 4, 3),
                _ => (128, 128, 8, 3),
            };
            let programs = columns.div_ceil(block_n) * rows.div_ceil(tile);
            let auto_splits = LINEAR_PROGRAMS
                .div_ceil(programs)
                .clamp(1, (depth / LINEAR_CHUNK).max(1));
            (tile, block_n, block_k, warp_count, stages, auto_splits)
        };
        let splits = splits.clamp(1, (depth / LINEAR_CHUNK).max(1));
        let chunk = match splits {
            1 => depth,
            _ => depth.div_ceil(splits).div_ceil(block_k) * block_k,
        };
        let splits = depth.div_ceil(chunk);
        let count = rows * columns;
        let mut partial = match splits {
            1 => None,
            _ => Some(Tensor::temporary(&[splits, count], DType::F32)),
        };
        let target = match partial.as_mut() {
            Some(partial) => Param::Write("out_ptr", partial),
            None => Param::Write("out_ptr", &mut *a.out),
        };

        launch(
            "bf16_linear",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("w_ptr", a.weight),
                target,
                Param::Int("rows", rows),
                Param::Int("columns", columns),
                Param::Int("depth", depth),
                Param::Int("chunk", chunk),
            ],
            &[
                ("BLOCK_M", Value::from(tile)),
                ("BLOCK_N", Value::from(block_n)),
                ("BLOCK_K", Value::from(block_k)),
                ("SPLIT", Value::Bool(splits > 1)),
                warps(warp_count),
                ("num_stages", Value::Integer(stages)),
            ],
            [columns.div_ceil(block_n), rows.div_ceil(tile), splits],
        )?;

        let Some(partial) = partial else {
            return Ok(());
        };
        launch(
            "linear_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Write("out_ptr", a.out),
                Param::Int("count", count),
                Param::Int("splits", splits),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [count.div_ceil(1024), 1, 1],
        )
    }
}

operator! {
    /// Bounded SwiGLU fused with per-32 E4M3 quantization: `h = bf16(silu(min(gate, limit)) ·
    /// clamp(up, ±limit))` over `x` `[rows, 2 · width]` into `codes` `[rows, width]` E4M3 and
    /// `scales` `[rows, width / 32]` U8.
    SwigluQuant, SwigluQuantArgs = "swiglu_quant" {
        x: read,
        limit: float,
        codes: write,
        scales: write,
    }
}

struct SwigluQuantKernel;

impl Kernel<SwigluQuant> for SwigluQuantKernel {
    fn launch(&self, a: SwigluQuantArgs<'_>) -> Result<()> {
        let (rows, width) = (a.x.len(), a.codes.width());
        if rows == 0 {
            return Ok(());
        }
        if rows >= 192
            && width.is_multiple_of(32)
            && a.x.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.scales.dtype() == DType::U8
        {
            let n_u4 = rows * (width / 8);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("swiglu_quant_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::Integer(rows),
                Arg::Integer(width),
                Arg::Float(a.limit),
            ];
            return compute::launch(&module, Grid::linear(n_u4.div_ceil(256)), &mut args);
        }

        launch(
            "swiglu_quant",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("codes_ptr", a.codes),
                Param::Write("scales_ptr", a.scales),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [rows, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Each token's experts and their weights from its router logits `logits` `[tokens,
    /// experts]` FP32: the `top` largest `sqrt(softplus(logit)) + bias`, each weight its
    /// expert's score over the chosen scores' sum, times `scale`. `out` `[tokens, 2 · top]`
    /// I32: the experts, then the weights' FP32 bits.
    Route, RouteArgs = "route" {
        logits: read,
        bias: read,
        scale: float,
        out: write,
    }
}

struct RouteKernel;

impl Kernel<Route> for RouteKernel {
    fn launch(&self, a: RouteArgs<'_>) -> Result<()> {
        let (tokens, experts, top) = (a.logits.len(), a.logits.width(), a.out.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "route",
            vec![
                Param::Read("logits_ptr", a.logits),
                Param::Read("bias_ptr", a.bias),
                Param::Write("out_ptr", a.out),
                Param::Float("scale", a.scale),
            ],
            &[
                ("EXPERTS", Value::from(experts)),
                ("PADDED", Value::from(experts.next_power_of_two())),
                ("TOP", Value::from(top)),
                ("LANES", Value::from(top.next_power_of_two())),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The routes up to which a rank's experts group them in tiles of sixteen slots (decode and
/// multi-token speculative verification, where TP4 local routes average <= 16 per expert),
/// beyond which in tiles of thirty-two (large prefills).
const DECODE_ROUTES: usize = 6144;

/// The routes of `routes` routes to `held` experts grouped by expert, each expert's run padded
/// to whole tiles of `tile` slots: [`Align`]'s output, `held` I32 of scratch, the slots' routes
/// and the tiles' experts.
#[derive(Clone, Copy, Debug)]
pub struct Grouping {
    pub held: usize,
    pub capacity: usize,
    pub tiles: usize,
    /// The slots of a tile: the rows of a grouped product's tile, sixteen for a decode's
    /// routes and thirty-two for a prefill's.
    pub tile: usize,
}

impl Grouping {
    pub fn new(routes: usize, held: usize) -> Self {
        let tile = match routes {
            0..=DECODE_ROUTES => 16,
            _ => 32,
        };
        let active = routes.min(held);
        let tiles = match routes {
            0 => 0,
            _ => active + (routes - active) / tile,
        };
        let capacity = tiles * tile;

        Self {
            held,
            capacity,
            tiles,
            tile,
        }
    }

    /// The I32 elements of [`Align`]'s output.
    pub fn elements(&self) -> usize {
        self.held + self.capacity + self.tiles
    }
}

operator! {
    /// The routes `routes` ([`Route`]'s output) to the `held` experts from `first` on, grouped
    /// by expert in tiles of [`Grouping::tile`] slots: `out` I32 of [`Grouping::elements`], the
    /// program's scratch, each slot's route (`-1` for padding), each tile's held expert (`-1`
    /// past the last).
    Align, AlignArgs = "align_det_sm100" {
        routes: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct AlignKernel;

impl Kernel<Align> for AlignKernel {
    fn launch(&self, a: AlignArgs<'_>) -> Result<()> {
        let (tokens, top) = (a.routes.len(), a.routes.width() / 2);
        let routes = tokens * top;
        if routes == 0 {
            return Ok(());
        }
        let grouping = Grouping::new(routes, a.held);
        if a.held <= 512 && matches!(grouping.tile, 16 | 32) {
            return launch_moe_cuda(
                &[
                    ("kernel", Value::Text("align_sm100")),
                    ("top", Value::from(top)),
                    ("block_m", Value::from(grouping.tile)),
                ],
                [1, 1, 1],
                &mut [
                    Arg::Read(a.routes),
                    Arg::Write(a.out),
                    Arg::Integer(routes),
                    Arg::Integer(grouping.capacity),
                    Arg::Integer(grouping.tiles),
                    Arg::Integer(a.first),
                    Arg::Integer(a.held),
                ],
            );
        }

        let chunk = if routes > 1024 { 2048 } else { 1024 };

        launch(
            "align",
            vec![
                Param::Read("routes_ptr", a.routes),
                Param::Write("out_ptr", a.out),
                Param::Int("routes", routes),
                Param::Int("capacity", grouping.capacity),
                Param::Int("block_count", grouping.tiles),
                Param::Int("first", a.first),
                Param::Int("held", a.held),
            ],
            &[
                ("HELD", Value::from(a.held.next_power_of_two())),
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(grouping.tile)),
                ("CHUNK", Value::Integer(chunk)),
                warps(8),
                ("num_stages", Value::Integer(1)),
            ],
            [1, 1, 1],
        )
    }
}

operator! {
    /// The first expert product of every route and its fused gated activation + E4M3 quantization:
    /// reads pre-quantized `(codes, scales)` `[tokens, depth]`, computes `up_gate` FP4 products,
    /// applies bounded weighted SwiGLU and writes quantized `(h_codes, h_scales)` `[capacity,
    /// width]` directly for [`ExpertDown`].
    ExpertUp, ExpertUpArgs = "expert_up" {
        codes: read,
        scales: read,
        aligned: read,
        routes: read,
        up_gate: read,
        scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
    }
}

/// The weight rows and depth channels of one program of `expert_gemm`.
const EXPERT_COLUMNS: usize = 128;
const EXPERT_DEPTH: usize = 256;

/// The channels of a slot one program of `expert_act_quant` computes.
const ACT_CHANNELS: usize = 256;

/// The arguments of one launch of `expert_gemm`.
struct ExpertGemm<'a> {
    codes: &'a Tensor,
    scales: &'a Tensor,
    aligned: &'a Tensor,
    grouping: Grouping,
    weight: &'a Tensor,
    scale: &'a Tensor,
    out: &'a mut Tensor,
    top: usize,
    by_token: bool,
    block_n: usize,
    stages: i64,
    swap_grid: bool,
}

/// Launches `expert_gemm` over every column tile of the stacks' rows and every route tile.
fn expert_gemm(a: ExpertGemm<'_>) -> Result<()> {
    let (width, depth) = (a.weight.shape()[1], a.weight.shape()[2] * 2);
    if width % a.block_n != 0 || depth % EXPERT_DEPTH != 0 {
        return Err(Error::new(format!(
            "expert stacks of {:?}: no whole tiles of {} rows and {EXPERT_DEPTH} channels",
            a.weight.shape(),
            a.block_n
        )));
    }
    let cols = width / a.block_n;
    let grid = match a.swap_grid {
        true => [a.grouping.tiles, cols, 1],
        false => [cols, a.grouping.tiles, 1],
    };

    launch(
        "expert_gemm",
        vec![
            Param::Read("codes_ptr", a.codes),
            Param::Read("scales_ptr", a.scales),
            Param::Read("aligned_ptr", a.aligned),
            Param::Read("w_ptr", a.weight),
            Param::Read("s_ptr", a.scale),
            Param::Write("out_ptr", a.out),
            Param::Int("width", width),
            Param::Int("depth", depth),
            Param::Int("held", a.grouping.held),
            Param::Int("capacity", a.grouping.capacity),
        ],
        &[
            ("TOP", Value::from(a.top)),
            ("BY_TOKEN", Value::Bool(a.by_token)),
            ("BLOCK_M", Value::from(a.grouping.tile)),
            ("BLOCK_N", Value::from(a.block_n)),
            ("BLOCK_K", Value::from(EXPERT_DEPTH)),
            ("SWAP_GRID", Value::Bool(a.swap_grid)),
            warps(4),
            ("num_stages", Value::Integer(a.stages)),
        ],
        grid,
    )
}

operator! {
    /// Fused route alignment and one-time self-initializing UE8M0 scale packer for one MoE layer:
    /// packs `up_scale` and `down_scale` into 1D-TMA `32x128b` slabs on the first GPU pass
    /// (`state[0] == 0`), then skips straight into route alignment on every subsequent step with
    /// zero extra kernel launches.
    AlignPacked, AlignPackedArgs = "align_and_pack_sm100" {
        routes: read,
        first: integer,
        held: integer,
        up_scale: read,
        down_scale: read,
        up_packed: write,
        down_packed: write,
        state: write,
        out: write,
    }
}

struct AlignPackedKernel;

impl Kernel<AlignPacked> for AlignPackedKernel {
    fn launch(&self, a: AlignPackedArgs<'_>) -> Result<()> {
        let (tokens, top) = (a.routes.len(), a.routes.width() / 2);
        let routes = tokens * top;
        if routes == 0 {
            return Ok(());
        }
        let grouping = Grouping::new(routes, a.held);
        let up_shape = a.up_scale.shape();
        let dn_shape = a.down_scale.shape();
        let inter = up_shape[1] / 2;
        let up_ks = up_shape[2];
        let dn_rows = dn_shape[1];
        let dn_ks = dn_shape[2];
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("align_and_pack_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
            ],
            [1, 1, 1],
            &mut [
                Arg::Read(a.routes),
                Arg::Write(a.out),
                Arg::Read(a.up_scale),
                Arg::Write(a.up_packed),
                Arg::Read(a.down_scale),
                Arg::Write(a.down_packed),
                Arg::Write(a.state),
                Arg::Integer(routes),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
                Arg::Integer(a.first),
                Arg::Integer(a.held),
                Arg::Integer(inter),
                Arg::Integer(up_ks),
                Arg::Integer(dn_rows),
                Arg::Integer(dn_ks),
            ],
        )
    }
}

/// Launches the Blackwell `sm_100a` `tcgen05` `ExpertUp` cubin over pre-packed `ws_pack` scales:
/// - `tokens <= 8, tile == 16` (BS=1): 7-warp direct-A-load `SPLIT_K=2` + SwiGLU-quant reduce.
/// - `8 < tokens <= 128, tile == 16` (BS=8..32): 7-warp direct-A-load `SPLIT_K=1` (zero `gather_a`).
/// - `tokens > 128` or prefill (`tile == 32`): `gather_a_sm100` + 6-warp ALL-TMA `expert_up_sm100`.
#[allow(clippy::too_many_arguments)]
fn launch_sm100_expert_up_packed(
    codes: &Tensor,
    scales: &Tensor,
    aligned: &Tensor,
    routes: &Tensor,
    up_gate: &Tensor,
    ws_pack: &Tensor,
    limit: f32,
    h_codes: &mut Tensor,
    h_scales: &mut Tensor,
    grouping: Grouping,
    top: usize,
) -> Result<()> {
    let tokens = codes.len();
    let width = h_codes.width();
    let depth = codes.width();
    let held = up_gate.len();
    let n_tiles = width.div_ceil(128);
    let (stages, min_ctas, max_ctas) = if grouping.tile == 32 {
        (4, 1, DEVICE_SMS)
    } else {
        (3, 2, 2 * DEVICE_SMS)
    };

    if tokens <= 8 && grouping.tile == 16 && depth >= 256 {
        const SPLIT_K: usize = 2;
        let grid_blocks = (grouping.tiles * n_tiles * SPLIT_K).clamp(1, max_ctas);
        let mut part = Tensor::temporary(&[SPLIT_K, grouping.capacity, 2 * width], DType::F32);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_direct_sk_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("stages", Value::Integer(stages)),
                ("min_ctas", Value::Integer(min_ctas)),
                ("split_k", Value::from(SPLIT_K)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(codes),
                Arg::Read(scales),
                Arg::Read(aligned),
                Arg::Read(up_gate),
                Arg::Read(ws_pack),
                Arg::Write(&mut part),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(width),
                Arg::Integer(depth),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
            ],
        )?;
        return launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_sk_reduce_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("split_k", Value::from(SPLIT_K)),
            ],
            [grouping.capacity, 1, 1],
            &mut [
                Arg::Read(&part),
                Arg::Read(aligned),
                Arg::Read(routes),
                Arg::Write(h_codes),
                Arg::Write(h_scales),
                Arg::Integer(width),
                Arg::Float(limit),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
            ],
        );
    }

    let grid_blocks = (grouping.tiles * n_tiles).clamp(1, max_ctas);
    if tokens <= 256 && grouping.tile == 16 {
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        return launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_direct_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("stages", Value::Integer(stages)),
                ("min_ctas", Value::Integer(min_ctas)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(codes),
                Arg::Read(scales),
                Arg::Read(aligned),
                Arg::Read(routes),
                Arg::Read(up_gate),
                Arg::Read(ws_pack),
                Arg::Write(h_codes),
                Arg::Write(h_scales),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(width),
                Arg::Integer(depth),
                Arg::Float(limit),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
            ],
        );
    }

    let mut g_codes = Tensor::temporary(&[grouping.capacity, depth], DType::Fp8);
    let mut g_scales = Tensor::temporary(&[grouping.capacity, depth / 32], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("gather_a_sm100")),
            ("top", Value::from(top)),
            ("block_m", Value::from(grouping.tile)),
        ],
        [grouping.tiles, 1, 1],
        &mut [
            Arg::Read(codes),
            Arg::Read(scales),
            Arg::Read(aligned),
            Arg::Write(&mut g_codes),
            Arg::Write(&mut g_scales),
            Arg::Integer(depth),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
        ],
    )?;

    let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 384], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("expert_up_sm100")),
            ("top", Value::from(top)),
            ("block_m", Value::from(grouping.tile)),
            ("stages", Value::Integer(stages)),
            ("min_ctas", Value::Integer(min_ctas)),
        ],
        [grid_blocks, 1, 1],
        &mut [
            Arg::Read(&g_codes),
            Arg::Read(&g_scales),
            Arg::Read(aligned),
            Arg::Read(routes),
            Arg::Read(up_gate),
            Arg::Read(ws_pack),
            Arg::Write(h_codes),
            Arg::Write(h_scales),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(width),
            Arg::Integer(depth),
            Arg::Float(limit),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
            Arg::Integer(grouping.tiles),
        ],
    )
}

/// Launches the Blackwell `sm_100a` `tcgen05` `ExpertDown` cubin (`N=256`, pre-packed `ws_pack`).
fn launch_sm100_expert_down_packed(
    h_codes: &Tensor,
    h_scales: &Tensor,
    aligned: &Tensor,
    down: &Tensor,
    ws_pack: &Tensor,
    out: &mut Tensor,
    grouping: Grouping,
) -> Result<()> {
    let (width, depth) = (out.width(), h_codes.width());
    let held = down.len();
    let (stages, min_ctas, max_ctas) = if grouping.tile == 32 {
        (4, 1, DEVICE_SMS)
    } else {
        (3, 2, 2 * DEVICE_SMS)
    };
    let grid_blocks = (grouping.tiles * (width / 256)).clamp(1, max_ctas);
    let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("expert_dn_sm100")),
            ("block_m", Value::from(grouping.tile)),
            ("stages", Value::Integer(stages)),
            ("min_ctas", Value::Integer(min_ctas)),
        ],
        [grid_blocks, 1, 1],
        &mut [
            Arg::Read(h_codes),
            Arg::Read(h_scales),
            Arg::Read(aligned),
            Arg::Read(down),
            Arg::Read(ws_pack),
            Arg::Write(out),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(width),
            Arg::Integer(depth),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
            Arg::Integer(grouping.tiles),
        ],
    )
}

operator! {
    /// Pre-packed-scale variant of [`ExpertUp`], reading 1D-TMA-packed UE8M0 scales produced
    /// once by [`AlignPacked`].
    ExpertUpPacked, ExpertUpPackedArgs = "expert_up_packed" {
        codes: read,
        scales: read,
        aligned: read,
        routes: read,
        up_gate: read,
        scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
    }
}

struct ExpertUpPackedKernel;

impl Kernel<ExpertUpPacked> for ExpertUpPackedKernel {
    fn launch(&self, a: ExpertUpPackedArgs<'_>) -> Result<()> {
        if a.codes.is_empty() {
            return Ok(());
        }
        let top = a.routes.width() / 2;
        let routes = a.codes.len() * top;
        let held = a.up_gate.len();
        let grouping = Grouping::new(routes, held);
        launch_sm100_expert_up_packed(
            a.codes, a.scales, a.aligned, a.routes, a.up_gate, a.scale, a.limit, a.h_codes,
            a.h_scales, grouping, top,
        )
    }
}

operator! {
    /// Pre-packed-scale variant of [`ExpertDown`], reading 1D-TMA-packed UE8M0 scales from
    /// [`EnsurePackedExpertScales`].
    ExpertDownPacked, ExpertDownPackedArgs = "expert_down_packed" {
        h_codes: read,
        h_scales: read,
        aligned: read,
        down: read,
        scale: read,
        out: write,
    }
}

struct ExpertDownPackedKernel;

impl Kernel<ExpertDownPacked> for ExpertDownPackedKernel {
    fn launch(&self, a: ExpertDownPackedArgs<'_>) -> Result<()> {
        let routes = a.out.len();
        if routes == 0 {
            return Ok(());
        }
        let held = a.down.len();
        let grouping = Grouping::new(routes, held);
        launch_sm100_expert_down_packed(
            a.h_codes, a.h_scales, a.aligned, a.down, a.scale, a.out, grouping,
        )
    }
}

struct ExpertUpKernel;

impl Kernel<ExpertUp> for ExpertUpKernel {
    fn launch(&self, a: ExpertUpArgs<'_>) -> Result<()> {
        let (width, top) = (a.h_codes.width(), a.routes.width() / 2);
        let routes = a.codes.len() * top;
        let held = a.up_gate.len();
        let grouping = Grouping::new(routes, held);
        if a.codes.is_empty() {
            return Ok(());
        }

        let swap_grid = routes > DECODE_ROUTES;
        let mut products = Tensor::temporary(&[grouping.capacity, 2 * width], DType::Bf16);
        expert_gemm(ExpertGemm {
            codes: a.codes,
            scales: a.scales,
            aligned: a.aligned,
            grouping,
            weight: a.up_gate,
            scale: a.scale,
            out: &mut products,
            top,
            by_token: true,
            block_n: EXPERT_COLUMNS,
            stages: 1,
            swap_grid,
        })?;

        launch(
            "expert_act_quant",
            vec![
                Param::Read("x_ptr", &products),
                Param::Read("aligned_ptr", a.aligned),
                Param::Read("routes_ptr", a.routes),
                Param::Write("codes_ptr", a.h_codes),
                Param::Write("scales_ptr", a.h_scales),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
                Param::Int("held", grouping.held),
                Param::Int("capacity", grouping.capacity),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(grouping.tile)),
                ("BLOCK", Value::from(ACT_CHANNELS)),
                warps(4),
            ],
            [width.div_ceil(ACT_CHANNELS), grouping.tiles, 1],
        )
    }
}

operator! {
    /// The second expert product of every route: `out[route] = h[slot] · downᵀ` of the slot's
    /// expert, over pre-quantized `(h_codes, h_scales)` `[capacity, depth]` from [`ExpertUp`].
    ExpertDown, ExpertDownArgs = "expert_down" {
        h_codes: read,
        h_scales: read,
        aligned: read,
        down: read,
        scale: read,
        out: write,
    }
}

struct ExpertDownKernel;

impl Kernel<ExpertDown> for ExpertDownKernel {
    fn launch(&self, a: ExpertDownArgs<'_>) -> Result<()> {
        let routes = a.out.len();
        let held = a.down.len();
        let grouping = Grouping::new(routes, held);
        if routes == 0 {
            return Ok(());
        }

        let swap_grid = routes > DECODE_ROUTES;
        expert_gemm(ExpertGemm {
            codes: a.h_codes,
            scales: a.h_scales,
            aligned: a.aligned,
            grouping,
            weight: a.down,
            scale: a.scale,
            out: a.out,
            top: 1,
            by_token: false,
            block_n: EXPERT_COLUMNS,
            stages: 1,
            swap_grid,
        })
    }
}

operator! {
    /// Fused Blackwell `sm_100a` `tcgen05` MXFP8 shared-expert up/gate projection + bounded
    /// SwiGLU + per-32 E4M3 quantization: outputs `(h_codes, h_scales)` `[rows, inter]`.
    SharedUpSwigluQuant, SharedUpSwigluQuantArgs = "shared_up_swiglu_quant_sm100" {
        codes: read,
        scales: read,
        weight: read,
        w_scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
    }
}

struct SharedUpSwigluQuantKernel;

impl Kernel<SharedUpSwigluQuant> for SharedUpSwigluQuantKernel {
    fn launch(&self, a: SharedUpSwigluQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        let depth = a.codes.width();
        let inter = a.h_codes.width();
        let n_tiles = inter / 64;
        let max_ctas = 3 * DEVICE_SMS;

        if rows <= 512 && depth >= 256 {
            let bm = if rows <= 8 {
                8
            } else if rows <= 32 {
                32
            } else {
                64
            };
            let target_splits = if rows <= 256 { 8 } else { 4 };
            let chunk_k = (depth / 128).div_ceil(target_splits) * 128;
            let splits = depth.div_ceil(chunk_k);
            let tiles_m = rows.div_ceil(bm);
            let grid_blocks = (n_tiles * tiles_m * splits).clamp(1, max_ctas);
            let mut part = Tensor::temporary(&[splits, rows, 2 * inter], DType::F32);
            let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

            launch_moe_cuda(
                &[
                    ("kernel", Value::Text("shared_up_sk_sm100")),
                    ("bm", Value::from(bm)),
                    ("stages", Value::Integer(3)),
                ],
                [grid_blocks, 1, 1],
                &mut [
                    Arg::Read(a.codes),
                    Arg::Read(a.scales),
                    Arg::Read(a.weight),
                    Arg::Read(a.w_scale),
                    Arg::Write(&mut part),
                    Arg::Write(&mut tmap_ws),
                    Arg::Integer(rows),
                    Arg::Integer(inter),
                    Arg::Integer(depth),
                    Arg::Integer(splits),
                    Arg::Integer(chunk_k),
                ],
            )?;
            return launch_moe_cuda(
                &[("kernel", Value::Text("shared_swiglu_quant_reduce_sm100"))],
                [rows, 1, 1],
                &mut [
                    Arg::Read(&part),
                    Arg::Write(a.h_codes),
                    Arg::Write(a.h_scales),
                    Arg::Integer(rows),
                    Arg::Integer(inter),
                    Arg::Float(a.limit),
                    Arg::Integer(splits),
                ],
            );
        }

        let bm = 64usize;
        let tiles_m = rows.div_ceil(bm);
        let grid_blocks = (n_tiles * tiles_m).clamp(1, max_ctas);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("shared_up_swiglu_quant_sm100")),
                ("bm", Value::from(bm)),
                ("stages", Value::Integer(3)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(a.codes),
                Arg::Read(a.scales),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(a.h_codes),
                Arg::Write(a.h_scales),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(rows),
                Arg::Integer(inter),
                Arg::Integer(depth),
                Arg::Float(a.limit),
            ],
        )
    }
}

operator! {
    /// Fused Blackwell `sm_100a` `tcgen05` MXFP8 shared-expert down projection + routed expert
    /// product sum in FP32 -> BF16 `[rows, width]`, replacing `shared_down` + `Combine`.
    SharedDownCombine, SharedDownCombineArgs = "shared_down_combine_sm100" {
        h_codes: read,
        h_scales: read,
        weight: read,
        w_scale: read,
        products: read,
        top: integer,
        out: write,
    }
}

struct SharedDownCombineKernel;

impl Kernel<SharedDownCombine> for SharedDownCombineKernel {
    fn launch(&self, a: SharedDownCombineArgs<'_>) -> Result<()> {
        let rows = a.h_codes.len();
        if rows == 0 {
            return Ok(());
        }
        let width = a.out.width();
        let depth = a.h_codes.width();
        let bm = if rows <= 32 {
            8
        } else if rows <= 64 {
            16
        } else {
            32
        };
        let n_tiles = width / 128;
        let tiles_m = rows.div_ceil(bm);
        let grid_blocks = (n_tiles * tiles_m).clamp(1, 3 * DEVICE_SMS);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

        launch_moe_cuda(
            &[
                ("kernel", Value::Text("shared_down_combine_sm100")),
                ("bm", Value::from(bm)),
                ("stages", Value::Integer(3)),
                ("top", Value::from(a.top)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(a.h_codes),
                Arg::Read(a.h_scales),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Read(a.products),
                Arg::Write(a.out),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(rows),
                Arg::Integer(width),
                Arg::Integer(depth),
            ],
        )
    }
}

operator! {
    /// `out[t] = (Σ_j products[t · top + j]) + shared[t]` over token `t`'s routes ([`Route`]'s
    /// output) to the `held` experts from `first` on: `[tokens, width]` in `out`'s element type
    /// (FP32 before TP all-reduce, BF16 when unreduced).
    Combine, CombineArgs = "combine" {
        products: read,
        routes: read,
        shared: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct CombineKernel;

impl Kernel<Combine> for CombineKernel {
    fn launch(&self, a: CombineArgs<'_>) -> Result<()> {
        let (tokens, width, top) = (a.out.len(), a.out.width(), a.routes.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "combine",
            vec![
                Param::Read("products_ptr", a.products),
                Param::Read("routes_ptr", a.routes),
                Param::Read("shared_ptr", a.shared),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("first", a.first),
                Param::Int("held", a.held),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused hyper-connection mix and Sinkhorn weights: computes `mixes = (x · weightᵀ) ·
    /// rsqrt(mean(x²) + norm_eps)` and writes `pre`, `post` and `comb` into `out` `[tokens,
    /// (2 + hc) · hc]` FP32.
    HcSpread, HcSpreadArgs = "hc_spread" {
        x: read,
        weight: read,
        scale: read,
        base: read,
        iterations: integer,
        norm_eps: float,
        eps: float,
        out: write,
    }
}

struct HcSpreadKernel;

const MIX_DEPTH: usize = 32;
const MIX_PROGRAMS: usize = 2 * DEVICE_SMS;

fn streams_of(width: usize) -> usize {
    (1..=width).find(|hc| (2 + hc) * hc == width).unwrap_or(1)
}

impl Kernel<HcSpread> for HcSpreadKernel {
    fn launch(&self, a: HcSpreadArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        let hc = streams_of(mixes);
        if tokens == 0 {
            return Ok(());
        }

        let padded = mixes.next_power_of_two().max(16);
        let sm100_hc_shape = hc == 4
            && mixes == 24
            && padded == 32
            && width.is_multiple_of(128)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::F32;

        let (runs, partial) = if sm100_hc_shape && tokens <= 16 {
            let (bt, target_runs) = (4usize, 80usize);
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("hc_mix_sm100")),
                    ("bt", Value::from(bt)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(bt), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else if sm100_hc_shape {
            // Blackwell `sm_100a` `tcgen05` BF16 2-split exact-FP32 `hc_mix` + fused `sq_sum`
            // (`BM = 64`, `K_SLAB = 128`, `STAGES = 2`, 3 CTAs/SM): 1.5x-3.4x faster across
            // BS=8..128 (`tokens >= 17`) with `dot_rel <= 1.5e-6`, `sq_rel <= 1e-7`.
            let target_runs = if tokens <= 128 { 80usize } else { 32usize };
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_tcgen05_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(64), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else {
            let (block_t, warp_count) = match tokens {
                0..=256 => (16, 4),
                _ => (128, 8),
            };
            let tiles = tokens.div_ceil(block_t);
            let runs = MIX_PROGRAMS.div_ceil(tiles).clamp(1, (width / 256).max(1));
            let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let shape = [
                ("MIXES", Value::from(mixes)),
                ("PADDED", Value::from(padded)),
            ];

            launch(
                "hc_mix",
                vec![
                    Param::Read("x_ptr", a.x),
                    Param::Read("fn_ptr", a.weight),
                    Param::Write("partial_ptr", &mut partial),
                    Param::Int("tokens", tokens),
                    Param::Int("width", width),
                    Param::Int("chunk", chunk),
                ],
                &[
                    shape[0].clone(),
                    shape[1].clone(),
                    ("BLOCK_T", Value::from(block_t)),
                    ("BLOCK_K", Value::from(MIX_DEPTH)),
                    warps(warp_count),
                ],
                [tiles, runs, 1],
            )?;
            (runs, partial)
        };
        let shape = [
            ("MIXES", Value::from(mixes)),
            ("PADDED", Value::from(padded)),
        ];
        if hc == 4
            && mixes == 24
            && padded == 32
            && a.iterations >= 1
            && a.scale.dtype() == DType::F32
            && a.base.dtype() == DType::F32
            && a.out.dtype() == DType::F32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_weights_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(&partial),
                Arg::Read(a.scale),
                Arg::Read(a.base),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(runs),
                Arg::Integer(a.iterations),
                Arg::Float(a.norm_eps),
                Arg::Float(a.eps),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        launch(
            "hc_mix_weights",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("runs", runs),
                Param::Int("iterations", a.iterations),
                Param::Float("norm_eps", a.norm_eps),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                shape[0].clone(),
                shape[1].clone(),
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// BF16-weight variant of [`HcSpread`]: consumes pre-cast `[24, hc * hidden]` BF16 mixing
    /// weights through single-pass `N=32` `hc_mix_tcgen05_bf16w_sm100` (`4 CTAs/SM`, 2x less
    /// weight HBM bandwidth) followed by `hc_mix_weights_sm100`.
    HcSpreadBf16, HcSpreadBf16Args = "hc_spread_bf16" {
        x: read,
        weight: read,
        scale: read,
        base: read,
        iterations: integer,
        norm_eps: float,
        eps: float,
        out: write,
    }
}

struct HcSpreadBf16Kernel;

impl Kernel<HcSpreadBf16> for HcSpreadBf16Kernel {
    fn launch(&self, a: HcSpreadBf16Args<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        let hc = streams_of(mixes);
        if tokens == 0 {
            return Ok(());
        }

        let padded = mixes.next_power_of_two().max(16);
        let sm100_bf16w = hc == 4
            && mixes == 24
            && padded == 32
            && width.is_multiple_of(128)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16;

        let (runs, partial) = if sm100_bf16w {
            let target_runs = if tokens <= 64 {
                80usize
            } else if tokens <= 128 {
                40usize
            } else {
                32usize
            };
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_tcgen05_bf16w_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(64), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else {
            let (block_t, warp_count) = match tokens {
                0..=256 => (16, 4),
                _ => (128, 8),
            };
            let tiles = tokens.div_ceil(block_t);
            let runs = MIX_PROGRAMS.div_ceil(tiles).clamp(1, (width / 256).max(1));
            let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            launch(
                "hc_mix",
                vec![
                    Param::Read("x_ptr", a.x),
                    Param::Read("fn_ptr", a.weight),
                    Param::Write("partial_ptr", &mut partial),
                    Param::Int("tokens", tokens),
                    Param::Int("width", width),
                    Param::Int("chunk", chunk),
                ],
                &[
                    ("MIXES", Value::from(mixes)),
                    ("PADDED", Value::from(padded)),
                    ("BLOCK_T", Value::from(block_t)),
                    ("BLOCK_K", Value::from(MIX_DEPTH)),
                    warps(warp_count),
                ],
                [tiles, runs, 1],
            )?;
            (runs, partial)
        };

        if hc == 4
            && mixes == 24
            && padded == 32
            && a.iterations >= 1
            && a.scale.dtype() == DType::F32
            && a.base.dtype() == DType::F32
            && a.out.dtype() == DType::F32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_weights_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(&partial),
                Arg::Read(a.scale),
                Arg::Read(a.base),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(runs),
                Arg::Integer(a.iterations),
                Arg::Float(a.norm_eps),
                Arg::Float(a.eps),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        launch(
            "hc_mix_weights",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("runs", runs),
                Param::Int("iterations", a.iterations),
                Param::Float("norm_eps", a.norm_eps),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("MIXES", Value::from(mixes)),
                ("PADDED", Value::from(padded)),
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// A sublayer's input from a token's streams `x` `[tokens, hc, dim]`, `out = Σ_i pre_i · x_i`.
    HcReduce, HcReduceArgs = "hc_reduce" { weights: read, x: read, first: integer, out: write }
}

struct HcReduceKernel;

impl Kernel<HcReduce> for HcReduceKernel {
    fn launch(&self, a: HcReduceArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.out.width());
        let hc = a.x.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_reduce",
            vec![
                Param::Read("weights_ptr", a.weights),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                ("FIRST", Value::Bool(a.first == 1)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused `hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`: produces both the BF16
    /// normalized sublayer input `x_out` and its MXFP8 `(codes, scales)` in one `sm_100a` kernel.
    HcReduceNormQuant, HcReduceNormQuantArgs = "hc_reduce_norm_quant" {
        h: read,
        weights: read,
        gamma: read,
        first: integer,
        eps: float,
        x_out: write,
        codes: write,
        scales: write,
    }
}

struct HcReduceNormQuantKernel;

impl Kernel<HcReduceNormQuant> for HcReduceNormQuantKernel {
    fn launch(&self, a: HcReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.h.len();
        if tokens == 0 {
            return Ok(());
        }
        let module = compute::module(
            HC_ROPE_QUANT_SM100,
            &[("kernel", Value::Text("hc_reduce_rmsnorm_quant_sm100"))],
        )?;
        let mut args = vec![
            Arg::Read(a.h),
            Arg::Read(a.weights),
            Arg::Read(a.gamma),
            Arg::Write(a.x_out),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Integer(a.first),
            Arg::Float(a.eps),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

operator! {
    /// `out_j = post_j · f + Σ_i comb[i, j] · residual_i`.
    HcPost, HcPostArgs = "hc_post" { f: read, residual: read, weights: read, out: write }
}

struct HcPostKernel;

impl Kernel<HcPost> for HcPostKernel {
    fn launch(&self, a: HcPostArgs<'_>) -> Result<()> {
        let (tokens, dim, hc) = (a.f.len(), a.f.width(), streams_of(a.weights.width()));
        if tokens == 0 {
            return Ok(());
        }

        if a.f.dtype() == DType::Bf16
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_bf16_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::Integer(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        if a.f.dtype() == DType::F32
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_from_f32_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::Integer(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        let cast_f = if a.f.dtype() != a.out.dtype() {
            Some(a.f.to_dtype(a.out.dtype())?)
        } else {
            None
        };
        let f_in = cast_f.as_ref().unwrap_or(a.f);

        launch(
            "hc_post",
            vec![
                Param::Read("f_ptr", f_in),
                Param::Read("residual_ptr", a.residual),
                Param::Read("weights_ptr", a.weights),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`.
    HcPostReduceNormQuant, HcPostReduceNormQuantArgs = "hc_post_reduce_norm_quant" {
        f: read,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        h_out: write,
        x_out: write,
        codes: write,
        scales: write,
    }
}

struct HcPostReduceNormQuantKernel;

impl Kernel<HcPostReduceNormQuant> for HcPostReduceNormQuantKernel {
    fn launch(&self, a: HcPostReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.f.len();
        if tokens == 0 {
            return Ok(());
        }
        // For large batches (`tokens >= 256`), the 160-thread streaming kernel fits 8 CTAs/SM
        // (1,216 resident CTAs -> 1 wave at M=512) with `ld/st.global.cs` (+0.40 ms across 82L);
        // below 256 tokens, keep the 320-thread 4-CTA/SM low-latency kernel.
        let kernel = if tokens >= 256 {
            "hc_post_reduce_norm_quant_v2_sm100"
        } else {
            "hc_post_reduce_norm_quant_sm100"
        };
        let module = compute::module(HC_ROPE_QUANT_SM100, &[("kernel", Value::Text(kernel))])?;
        let mut args = vec![
            Arg::Read(a.f),
            Arg::Read(a.residual),
            Arg::Read(a.weights),
            Arg::Read(a.gamma),
            Arg::Write(a.h_out),
            Arg::Write(a.x_out),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Float(a.eps),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

operator! {
    /// `out[t, i] = x[t]` for each of `out`'s streams.
    HcExpand, HcExpandArgs = "hc_expand" { x: read, out: write }
}

struct HcExpandKernel;

impl Kernel<HcExpand> for HcExpandKernel {
    fn launch(&self, a: HcExpandArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.x.width());
        let hc = a.out.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_expand",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

/// The rotation a layer's programs turn its rows by.
#[derive(Clone, Copy)]
pub struct Rotation<'a> {
    pub freq: &'a Tensor,
    pub yarn: Option<(f32, f32, f32)>,
}

impl<'a> Rotation<'a> {
    fn params(&self) -> [Param<'a>; 3] {
        let (factor, low, high) = self.yarn.unwrap_or((1.0, 0.0, 1.0));
        [
            Param::Float("factor", factor),
            Param::Float("low", low),
            Param::Float("high", high),
        ]
    }

    fn constants(&self) -> [Constant; 2] {
        [
            ("ROPE", Value::from(2 * self.freq.len())),
            ("YARN", Value::Bool(self.yarn.is_some())),
        ]
    }

    fn arguments(&self) -> [Arg<'a>; 5] {
        let (factor, low, high) = self.yarn.unwrap_or((1.0, 0.0, 1.0));
        [
            Arg::Read(self.freq),
            Arg::Integer(usize::from(self.yarn.is_some())),
            Arg::Float(factor),
            Arg::Float(low),
            Arg::Float(high),
        ]
    }

    fn from_arguments([freq, has_yarn, factor, low, high]: [Arg<'a>; 5]) -> Result<Self> {
        let yarn = match has_yarn.integer()? {
            0 => None,
            _ => Some((factor.float()?, low.float()?, high.float()?)),
        };
        Ok(Self {
            freq: freq.read()?,
            yarn,
        })
    }
}

/// Fused inverse RoPE + per-32 MXFP8 quantization of attention output `[tokens, heads, 512]`.
pub struct RopeHeadsInvQuantArgs<'a> {
    pub x: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
}

pub struct RopeHeadsInvQuant;

impl Op for RopeHeadsInvQuant {
    const NAME: &'static str = "rope_heads_inv_quant";
    type Args<'a> = RopeHeadsInvQuantArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsInvQuantArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([Arg::Write(a.codes), Arg::Write(a.scales)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsInvQuantArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            codes,
            scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsInvQuantArgs {
            x: x.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            codes: codes.write()?,
            scales: scales.write()?,
        })
    }
}

struct RopeHeadsInvQuantKernel;

impl Kernel<RopeHeadsInvQuant> for RopeHeadsInvQuantKernel {
    fn launch(&self, a: RopeHeadsInvQuantArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let rope_dim = 2 * a.rotation.freq.len();
        if dim != 512 || rope_dim != 64 || a.x.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "rope_heads_inv_quant expects BF16 dim=512 rope=64, got {:?} dim={dim} rope={rope_dim}",
                a.x.dtype()
            )));
        }
        let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
        let module = compute::module(
            HC_ROPE_QUANT_SM100,
            &[
                ("kernel", Value::Text("rope_heads_inv_quant_sm100")),
                ("yarn", Value::Bool(a.rotation.yarn.is_some())),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.x),
            Arg::Read(a.positions),
            Arg::Read(a.rotation.freq),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Integer(heads),
            Arg::Float(factor),
            Arg::Float(low),
            Arg::Float(high),
        ];
        compute::launch(&module, Grid::linear(tokens * heads), &mut args)
    }
}

/// The arguments of [`RopeHeads`].
pub struct RopeHeadsArgs<'a> {
    pub x: &'a mut Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub quantize: bool,
    pub inverse: bool,
}

pub struct RopeHeads;

impl Op for RopeHeads {
    const NAME: &'static str = "rope_heads";
    type Args<'a> = RopeHeadsArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Write(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([
            Arg::Integer(usize::from(a.quantize)),
            Arg::Integer(usize::from(a.inverse)),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            quantize,
            inverse,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsArgs {
            x: x.write()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            quantize: quantize.integer()? != 0,
            inverse: inverse.integer()? != 0,
        })
    }
}

struct RopeHeadsKernel;

impl Kernel<RopeHeads> for RopeHeadsKernel {
    fn launch(&self, a: RopeHeadsArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        let rope_dim = 2 * a.rotation.freq.len();
        if !a.quantize
            && rope_dim == 64
            && dim >= rope_dim
            && dim.is_multiple_of(2)
            && a.x.dtype() == DType::Bf16
        {
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("rope_heads_sm100")),
                    ("dim", Value::from(dim)),
                    ("rope", Value::from(rope_dim)),
                    ("inverse", Value::Bool(a.inverse)),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                ],
            )?;
            let mut args = vec![
                Arg::Write(a.x),
                Arg::Read(a.positions),
                Arg::Read(a.rotation.freq),
                Arg::Integer(heads),
                Arg::Float(factor),
                Arg::Float(low),
                Arg::Float(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        let mut params = vec![
            Param::Write("x_ptr", a.x),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Int("heads", heads),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads",
            params,
            &[
                ("DIM", Value::from(dim)),
                ("QUANT", Value::Bool(a.quantize)),
                ("INVERSE", Value::Bool(a.inverse)),
                rope,
                yarn,
                warps(4),
            ],
            [tokens, heads, 1],
        )
    }
}

/// The arguments of [`RopeHeadsIndex`].
pub struct RopeHeadsIndexArgs<'a> {
    pub x: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub q_codes: &'a mut Tensor,
    pub q_scales: &'a mut Tensor,
}

/// Rotate indexer queries and quantize per 32 to exact E2M1 values in E4M3 + UE8M0 for
/// Blackwell native `tl.dot_scaled(e2m1, e4m3)` scoring.
pub struct RopeHeadsIndex;

impl Op for RopeHeadsIndex {
    const NAME: &'static str = "rope_heads_index";
    type Args<'a> = RopeHeadsIndexArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsIndexArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([Arg::Write(a.q_codes), Arg::Write(a.q_scales)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsIndexArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            q_codes,
            q_scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsIndexArgs {
            x: x.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            q_codes: q_codes.write()?,
            q_scales: q_scales.write()?,
        })
    }
}

struct RopeHeadsIndexKernel;

impl Kernel<RopeHeadsIndex> for RopeHeadsIndexKernel {
    fn launch(&self, a: RopeHeadsIndexArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        if tokens >= 192
            && heads == 32
            && dim == 128
            && a.rotation.freq.len() == 32
            && a.x.dtype() == DType::Bf16
            && a.q_codes.dtype() == DType::Fp8
            && a.q_scales.dtype() == DType::U8
        {
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("rope_heads_index_sm100")),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.positions),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.q_codes),
                Arg::Write(a.q_scales),
                Arg::Integer(tokens),
                Arg::Float(factor),
                Arg::Float(low),
                Arg::Float(high),
            ];
            return compute::launch(
                &module,
                Grid::linear((tokens * 512).div_ceil(256)),
                &mut args,
            );
        }
        let mut params = vec![
            Param::Read("x_ptr", a.x),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("q_codes_ptr", a.q_codes),
            Param::Write("q_scales_ptr", a.q_scales),
            Param::Int("heads", heads),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads_index",
            params,
            &[("DIM", Value::from(dim)), rope, yarn, warps(2)],
            [tokens, heads, 1],
        )
    }
}

/// The arguments of [`SplitQKvNorm`].
pub struct SplitQKvNormArgs<'a> {
    pub q_kv: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub kv_norm: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub eps: f32,
    pub qr_codes: &'a mut Tensor,
    pub qr_scales: &'a mut Tensor,
    pub key_codes: &'a mut Tensor,
    pub key_scales: &'a mut Tensor,
}

/// Fused split, RMSNorm, MXFP8 `qr` quantization and packed MXFP8 window key preparation.
pub struct SplitQKvNorm;

impl Op for SplitQKvNorm {
    const NAME: &'static str = "split_q_kv_norm";
    type Args<'a> = SplitQKvNormArgs<'a>;

    fn arguments<'a>(a: &'a mut SplitQKvNormArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_kv),
            Arg::Read(a.q_norm),
            Arg::Read(a.kv_norm),
            Arg::Read(a.positions),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend([
            Arg::Float(a.eps),
            Arg::Write(a.qr_codes),
            Arg::Write(a.qr_scales),
            Arg::Write(a.key_codes),
            Arg::Write(a.key_scales),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SplitQKvNormArgs<'a>> {
        let [
            q_kv,
            q_norm,
            kv_norm,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            eps,
            qr_codes,
            qr_scales,
            key_codes,
            key_scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(SplitQKvNormArgs {
            q_kv: q_kv.read()?,
            q_norm: q_norm.read()?,
            kv_norm: kv_norm.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            eps: eps.float()?,
            qr_codes: qr_codes.write()?,
            qr_scales: qr_scales.write()?,
            key_codes: key_codes.write()?,
            key_scales: key_scales.write()?,
        })
    }
}

struct SplitQKvNormKernel;

impl Kernel<SplitQKvNorm> for SplitQKvNormKernel {
    fn launch(&self, a: SplitQKvNormArgs<'_>) -> Result<()> {
        let tokens = a.q_kv.len();
        if tokens == 0 {
            return Ok(());
        }
        let (q_dim, kv_dim) = (a.qr_codes.width(), a.key_codes.width());
        let mut params = vec![
            Param::Read("q_kv_ptr", a.q_kv),
            Param::Read("q_norm_ptr", a.q_norm),
            Param::Read("kv_norm_ptr", a.kv_norm),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("qr_codes_ptr", a.qr_codes),
            Param::Write("qr_scales_ptr", a.qr_scales),
            Param::Write("key_codes_ptr", a.key_codes),
            Param::Write("key_scales_ptr", a.key_scales),
            Param::Float("eps", a.eps),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "split_q_kv_norm",
            params,
            &[
                ("Q_DIM", Value::from(q_dim)),
                ("Q_PADDED", Value::from(q_dim.next_power_of_two())),
                ("KV_DIM", Value::from(kv_dim)),
                rope,
                yarn,
                warps(4),
            ],
            [tokens, 2, 1],
        )
    }
}

/// The arguments of [`SplitQKvNormCommit`].
pub struct SplitQKvNormCommitArgs<'a> {
    pub q_kv: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub kv_norm: &'a Tensor,
    pub projections: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub place: Place<'a>,
    pub window: usize,
    pub ratio: usize,
    pub eps: f32,
    pub qr_codes: &'a mut Tensor,
    pub qr_scales: &'a mut Tensor,
    pub win_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a mut Tensor,
    pub pool_sc_plane: &'a mut Tensor,
}

/// Fused `split_q_kv_norm` + `commit`: outputs MXFP8 `qr` and writes packed MXFP8 window keys
/// (and optional ratio-2 FP32 pool projections) directly into `win_plane` in one launch.
pub struct SplitQKvNormCommit;

impl Op for SplitQKvNormCommit {
    const NAME: &'static str = "split_q_kv_norm_commit";
    type Args<'a> = SplitQKvNormCommitArgs<'a>;

    fn arguments<'a>(a: &'a mut SplitQKvNormCommitArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_kv),
            Arg::Read(a.q_norm),
            Arg::Read(a.kv_norm),
            Arg::Read(a.projections),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::Integer(a.window),
            Arg::Integer(a.ratio),
            Arg::Float(a.eps),
            Arg::Write(a.qr_codes),
            Arg::Write(a.qr_scales),
            Arg::Write(a.win_plane),
            Arg::Write(a.pool_kv_plane),
            Arg::Write(a.pool_sc_plane),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SplitQKvNormCommitArgs<'a>> {
        let [
            q_kv,
            q_norm,
            kv_norm,
            projections,
            freq,
            has_yarn,
            factor,
            low,
            high,
            tables,
            slots,
            positions,
            offsets,
            window,
            ratio,
            eps,
            qr_codes,
            qr_scales,
            win_plane,
            pool_kv_plane,
            pool_sc_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(SplitQKvNormCommitArgs {
            q_kv: q_kv.read()?,
            q_norm: q_norm.read()?,
            kv_norm: kv_norm.read()?,
            projections: projections.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            window: window.integer()?,
            ratio: ratio.integer()?,
            eps: eps.float()?,
            qr_codes: qr_codes.write()?,
            qr_scales: qr_scales.write()?,
            win_plane: win_plane.write()?,
            pool_kv_plane: pool_kv_plane.write()?,
            pool_sc_plane: pool_sc_plane.write()?,
        })
    }
}

struct SplitQKvNormCommitKernel;

impl Kernel<SplitQKvNormCommit> for SplitQKvNormCommitKernel {
    fn launch(&self, a: SplitQKvNormCommitArgs<'_>) -> Result<()> {
        let tokens = a.q_kv.len();
        if tokens == 0 {
            return Ok(());
        }
        let q_dim = a.qr_codes.width();
        let kv_dim = a.q_kv.width().saturating_sub(q_dim);
        if q_dim == 1280
            && kv_dim == 512
            && a.rotation.freq.len() == 32
            && a.q_kv.dtype() == DType::Bf16
            && a.qr_codes.dtype() == DType::Fp8
            && a.qr_scales.dtype() == DType::U8
            && a.projections.dtype() == DType::F32
        {
            let requests = a.place.offsets.len() - 1;
            let width = a.win_plane.width();
            let pitch = a.place.tables.width();
            let page_size = a.win_plane.shape()[1];
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("split_q_kv_norm_commit_sm100")),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                    ("ratio", Value::from(a.ratio)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_kv),
                Arg::Read(a.q_norm),
                Arg::Read(a.kv_norm),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.tables),
                Arg::Read(a.rotation.freq),
                Arg::Read(a.projections),
                Arg::Write(a.qr_codes),
                Arg::Write(a.qr_scales),
                Arg::Write(a.win_plane),
                Arg::Write(a.pool_kv_plane),
                Arg::Write(a.pool_sc_plane),
                Arg::Integer(requests),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(page_size),
                Arg::Integer(a.window),
                Arg::Float(a.eps),
                Arg::Float(factor),
                Arg::Float(low),
                Arg::Float(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        let mut key_codes = Tensor::temporary(&[tokens, kv_dim], DType::Fp8);
        let mut key_scales = Tensor::temporary(&[tokens, kv_dim / 32], DType::U8);
        SplitQKvNormKernel.launch(SplitQKvNormArgs {
            q_kv: a.q_kv,
            q_norm: a.q_norm,
            kv_norm: a.kv_norm,
            positions: a.place.positions,
            rotation: a.rotation,
            eps: a.eps,
            qr_codes: a.qr_codes,
            qr_scales: a.qr_scales,
            key_codes: &mut key_codes,
            key_scales: &mut key_scales,
        })?;
        CommitKernel.launch(CommitArgs {
            key_codes: &key_codes,
            key_scales: &key_scales,
            projections: a.projections,
            win_plane: a.win_plane,
            pool_kv_plane: a.pool_kv_plane,
            pool_sc_plane: a.pool_sc_plane,
            place: a.place,
            window: a.window,
            ratio: a.ratio,
        })
    }
}


/// Where a compressing source's values lie across the 16-plane compact context layout.
#[derive(Clone, Copy, Debug)]
pub struct SourceRows {
    /// Positions one compressed entry pools (`1` or `2`).
    pub ratio: usize,
    /// Plane index holding this source's packed NVFP4 entry and MXFP4 index key (`10..14`).
    pub src_plane: usize,
    /// BF16 offset of packed NVFP4 entry (`288 B = 144 BF16`) inside `src_plane`.
    pub entry_off: usize,
    /// BF16 offset of packed MXFP4 index key (`96 B = 48 BF16`) inside `src_plane`.
    pub key_off: usize,
    /// Plane holding FP32 `pool_kv` for ratio-2 sources (`10, 12, 14`), or `src_plane` when ratio 1.
    pub pool_kv_plane: usize,
    /// Plane holding FP32 `pool_score` for ratio-2 sources (`11, 13, 15`), or `src_plane` when ratio 1.
    pub pool_sc_plane: usize,
    /// Maximum number of compressed entries across `Config::positions()`.
    pub capacity: usize,
}

impl SourceRows {
    fn arguments(&self) -> [Arg<'static>; 7] {
        [
            Arg::Integer(self.ratio),
            Arg::Integer(self.src_plane),
            Arg::Integer(self.entry_off),
            Arg::Integer(self.key_off),
            Arg::Integer(self.pool_kv_plane),
            Arg::Integer(self.pool_sc_plane),
            Arg::Integer(self.capacity),
        ]
    }

    fn from_arguments(
        [
            ratio,
            src_plane,
            entry_off,
            key_off,
            pool_kv_plane,
            pool_sc_plane,
            capacity,
        ]: [Arg<'_>; 7],
    ) -> Result<Self> {
        Ok(Self {
            ratio: ratio.integer()?,
            src_plane: src_plane.integer()?,
            entry_off: entry_off.integer()?,
            key_off: key_off.integer()?,
            pool_kv_plane: pool_kv_plane.integer()?,
            pool_sc_plane: pool_sc_plane.integer()?,
            capacity: capacity.integer()?,
        })
    }
}

/// What a layer's programs read of the step's place in the context.
#[derive(Clone, Copy)]
pub struct Place<'a> {
    pub tables: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
}

impl<'a> Place<'a> {
    fn params(&self) -> [Param<'a>; 4] {
        [
            Param::Read("tables_ptr", self.tables),
            Param::Read("slots_ptr", self.slots),
            Param::Read("positions_ptr", self.positions),
            Param::Read("offsets_ptr", self.offsets),
        ]
    }

    fn sizes(&self, plane: &Tensor) -> [Param<'a>; 4] {
        [
            Param::Int("requests", self.offsets.len() - 1),
            Param::Int("tokens", self.positions.len()),
            Param::Int("width", plane.width()),
            Param::Int("pitch", self.tables.width()),
        ]
    }

    fn constants(&self, plane: &Tensor) -> [Constant; 2] {
        [
            ("PAGE", Value::from(plane.shape()[1])),
            request_lanes(self.offsets),
        ]
    }

    fn arguments(&self) -> [Arg<'a>; 4] {
        [
            Arg::Read(self.tables),
            Arg::Read(self.slots),
            Arg::Read(self.positions),
            Arg::Read(self.offsets),
        ]
    }

    fn from_arguments([tables, slots, positions, offsets]: [Arg<'a>; 4]) -> Result<Self> {
        Ok(Self {
            tables: tables.read()?,
            slots: slots.read()?,
            positions: positions.read()?,
            offsets: offsets.read()?,
        })
    }
}

/// The arguments of [`Commit`].
pub struct CommitArgs<'a> {
    pub key_codes: &'a Tensor,
    pub key_scales: &'a Tensor,
    pub projections: &'a Tensor,
    pub win_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a mut Tensor,
    pub pool_sc_plane: &'a mut Tensor,
    pub place: Place<'a>,
    pub window: usize,
    pub ratio: usize,
}

/// Writes packed MXFP8 window keys and (for ratio-2 sources) FP32 pool projections into planes.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = "commit";
    type Args<'a> = CommitArgs<'a>;

    fn arguments<'a>(a: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.key_codes),
            Arg::Read(a.key_scales),
            Arg::Read(a.projections),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::Integer(a.window),
            Arg::Integer(a.ratio),
            Arg::Write(a.win_plane),
            Arg::Write(a.pool_kv_plane),
            Arg::Write(a.pool_sc_plane),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CommitArgs<'a>> {
        let [
            key_codes,
            key_scales,
            projections,
            tables,
            slots,
            positions,
            offsets,
            window,
            ratio,
            win_plane,
            pool_kv_plane,
            pool_sc_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(CommitArgs {
            key_codes: key_codes.read()?,
            key_scales: key_scales.read()?,
            projections: projections.read()?,
            win_plane: win_plane.write()?,
            pool_kv_plane: pool_kv_plane.write()?,
            pool_sc_plane: pool_sc_plane.write()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            window: window.integer()?,
            ratio: ratio.integer()?,
        })
    }
}

struct CommitKernel;

impl Kernel<Commit> for CommitKernel {
    fn launch(&self, a: CommitArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.key_codes.len(), a.key_codes.width());
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.win_plane);
        let sizes = a.place.sizes(a.win_plane);

        let mut params = vec![
            Param::Read("key_codes_ptr", a.key_codes),
            Param::Read("key_scales_ptr", a.key_scales),
            Param::Read("proj_ptr", a.projections),
            Param::Write("win_plane_ptr", a.win_plane),
            Param::Write("pool_kv_plane_ptr", a.pool_kv_plane),
            Param::Write("pool_sc_plane_ptr", a.pool_sc_plane),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.push(Param::Int("window", a.window));
        launch(
            "commit",
            params,
            &[
                ("RATIO", Value::from(a.ratio)),
                ("DIM", Value::from(dim)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The arguments of [`Compress`].
pub struct CompressArgs<'a> {
    pub projections: &'a Tensor,
    pub norm: &'a Tensor,
    pub wk: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub src_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a Tensor,
    pub pool_sc_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub eps: f32,
}

/// Pools completed groups and writes packed NVFP4 entry + MXFP4 index key into `src_plane`.
pub struct Compress;

impl Op for Compress {
    const NAME: &'static str = "compress";
    type Args<'a> = CompressArgs<'a>;

    fn arguments<'a>(a: &'a mut CompressArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.projections),
            Arg::Read(a.norm),
            Arg::Read(a.wk),
            Arg::Read(a.k_norm),
            Arg::Read(a.pool_kv_plane),
            Arg::Read(a.pool_sc_plane),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([Arg::Float(a.eps), Arg::Write(a.src_plane)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CompressArgs<'a>> {
        let [
            projections,
            norm,
            wk,
            k_norm,
            pool_kv_plane,
            pool_sc_plane,
            freq,
            has_yarn,
            factor,
            low,
            high,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            eps,
            src_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(CompressArgs {
            projections: projections.read()?,
            norm: norm.read()?,
            wk: wk.read()?,
            k_norm: k_norm.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            src_plane: src_plane.write()?,
            pool_kv_plane: pool_kv_plane.read()?,
            pool_sc_plane: pool_sc_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            eps: eps.float()?,
        })
    }
}

struct CompressKernel;

impl Kernel<Compress> for CompressKernel {
    fn launch(&self, a: CompressArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.projections.len(), a.norm.len());
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.src_plane);
        let sizes = a.place.sizes(a.src_plane);
        let source = a.source;

        let mut params = vec![
            Param::Read("proj_ptr", a.projections),
            Param::Read("norm_ptr", a.norm),
            Param::Read("wk_ptr", a.wk),
            Param::Read("k_norm_ptr", a.k_norm),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("src_plane_ptr", a.src_plane),
            Param::Read("pool_kv_plane_ptr", a.pool_kv_plane),
            Param::Read("pool_sc_plane_ptr", a.pool_sc_plane),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.extend([
            Param::Int("entry", source.entry_off),
            Param::Int("key", source.key_off),
            Param::Float("eps", a.eps),
        ]);
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "compress",
            params,
            &[
                ("RATIO", Value::from(source.ratio)),
                ("PROJ", Value::from(a.projections.width())),
                ("DIM", Value::from(dim)),
                ("INDEX", Value::from(a.wk.len())),
                ("BLOCK_C", Value::Integer(64)),
                page,
                lanes,
                rope,
                yarn,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The arguments of [`IndexScoreFull`].
pub struct IndexScoreFullArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
}

/// Scores visible packed MXFP4 index keys using native Blackwell MXFP4×MXFP8 `dot_scaled`.
pub struct IndexScoreFull;

impl Op for IndexScoreFull {
    const NAME: &'static str = "index_score_full";
    type Args<'a> = IndexScoreFullArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.topk),
            Arg::Float(a.scale),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            topk,
            scale,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreFullArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            topk: topk.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
        })
    }
}

struct IndexScoreFullKernel;

impl Kernel<IndexScoreFull> for IndexScoreFullKernel {
    fn launch(&self, a: IndexScoreFullArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let shape = a.q_codes.shape();
        let (heads, index) = (shape[1], shape[2]);
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let width = a.src_plane.width();
        let page_size = a.src_plane.shape()[1];
        let pitch = a.place.tables.width();

        // Dispatch Blackwell `sm_100a` persistent 7-warp STAGES=4 hardware 2D-TMA
        // (`16U4_ALIGN16B`, `SWIZZLE_128B`, `L2_EVICT_LAST`) `tcgen05` Level-1 indexer on all
        // Decode/Verify batches (`<= 4` query tokens per request, packing `4 x 32 = 128` heads
        // per CTA). Wave-exact `splits` matches the `304`-CTA (2 CTAs/SM) persistent wave count
        // across BS=1..128 without oversplitting small per-CTA slab runs.
        if heads == 32
            && index == 128
            && page_size == 64
            && matches!(a.source.ratio, 1 | 2)
            && (a.source.key_off * 2).is_multiple_of(16)
            && (width * 2).is_multiple_of(16)
            && tokens <= 4 * requests
        {
            let active_reqs = a.q_count.div_ceil(4).clamp(1, requests.max(1));
            let splits = if active_reqs >= 96 {
                7
            } else if active_reqs >= 24 {
                9
            } else if active_reqs >= 16 {
                19
            } else if active_reqs >= 8 {
                38
            } else {
                (2 * DEVICE_SMS / active_reqs).clamp(19, 2 * DEVICE_SMS)
            };
            let grid_blocks = (requests * splits).clamp(1, 2 * DEVICE_SMS);
            let total_plane_rows = a.src_plane.len() * page_size;
            let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 128], DType::U8);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_full_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(total_plane_rows),
                Arg::Integer(a.q_offset),
                Arg::Integer(a.q_count),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            );
        }

        let [page, lanes] = a.place.constants(a.src_plane);
        let sizes = a.place.sizes(a.src_plane);
        let splits = (LINEAR_PROGRAMS / a.q_count.max(1)).clamp(1, 32);

        let mut params = vec![
            Param::Read("q_codes_ptr", a.q_codes),
            Param::Read("q_scales_ptr", a.q_scales),
            Param::Read("w_ptr", a.weights),
            Param::Read("src_plane_ptr", a.src_plane),
        ];
        params.extend(a.place.params());
        params.push(Param::Write("scores_ptr", a.scores));
        params.push(Param::Int("q_offset", a.q_offset));
        params.extend(sizes);
        params.extend([
            Param::Int("key", a.source.key_off),
            Param::Int("capacity", a.source.capacity),
            Param::Float("scale", a.scale),
            Param::Int("splits", splits),
        ]);
        launch(
            "index_score_full",
            params,
            &[
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(a.topk)),
                ("BLOCK", Value::Integer(128)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [a.q_count, splits, 1],
        )
    }
}

/// The arguments of [`SelectTopkFull`].
pub struct SelectTopkFullArgs<'a> {
    pub scores: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// Exact 8-pass 4-bit radix top-k over precomputed order-preserving U32 scores.
pub struct SelectTopkFull;

impl Op for SelectTopkFull {
    const NAME: &'static str = "select_topk_full";
    type Args<'a> = SelectTopkFullArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullArgs<'a>> {
        let [
            scores,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkFullArgs {
            scores: scores.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkFullKernel;

impl Kernel<SelectTopkFull> for SelectTopkFullKernel {
    fn launch(&self, a: SelectTopkFullArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_full")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`SelectCandidateBlocks`].
pub struct SelectCandidateBlocksArgs<'a> {
    pub scores: &'a Tensor,
    pub block_scores: &'a mut Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Level-1 candidate block selection at layer 20 (`candidate_source_layer_id`).
pub struct SelectCandidateBlocks;

impl Op for SelectCandidateBlocks {
    const NAME: &'static str = "select_candidate_blocks";
    type Args<'a> = SelectCandidateBlocksArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Write(a.block_scores)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectCandidateBlocksArgs<'a>> {
        let [
            scores,
            block_scores,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectCandidateBlocksArgs {
            scores: scores.read()?,
            block_scores: block_scores.write()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectCandidateBlocksKernel;

impl Kernel<SelectCandidateBlocks> for SelectCandidateBlocksKernel {
    fn launch(&self, a: SelectCandidateBlocksArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk_blocks = a.out.width();
        let max_blocks = a.block_scores.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_candidate_blocks")),
                ("RATIO", Value::from(a.source.ratio)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Write(a.block_scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`IndexScoreFullBlkmax`].
pub struct IndexScoreFullBlkmaxArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
    pub blk_max: &'a mut Tensor,
}

/// Blackwell `sm_100a` 7-warp 4-stage 2D-TMA Level-1 indexer that emits both full scores and
/// 8-key `blk_max` summaries via warp-shuffle reduction for mathematically exact block-max
/// superset top-k.
pub struct IndexScoreFullBlkmax;

impl Op for IndexScoreFullBlkmax {
    const NAME: &'static str = "index_score_full_blkmax";
    type Args<'a> = IndexScoreFullBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.topk),
            Arg::Float(a.scale),
            Arg::Write(a.scores),
            Arg::Write(a.blk_max),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullBlkmaxArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            topk,
            scale,
            scores,
            blk_max,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreFullBlkmaxArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            topk: topk.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
            blk_max: blk_max.write()?,
        })
    }
}

struct IndexScoreFullBlkmaxKernel;

impl Kernel<IndexScoreFullBlkmax> for IndexScoreFullBlkmaxKernel {
    fn launch(&self, a: IndexScoreFullBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let shape = a.q_codes.shape();
        let (heads, index) = (shape[1], shape[2]);
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let width = a.src_plane.width();
        let page_size = a.src_plane.shape()[1];
        let pitch = a.place.tables.width();
        let max_blocks = a.blk_max.width();

        let active_reqs = a.q_count.div_ceil(4).clamp(1, requests.max(1));
        let splits = if active_reqs >= 96 {
            7
        } else if active_reqs >= 24 {
            9
        } else if active_reqs >= 16 {
            19
        } else if active_reqs >= 8 {
            38
        } else {
            (2 * DEVICE_SMS / active_reqs).clamp(19, 2 * DEVICE_SMS)
        };
        let grid_blocks = (requests * splits).clamp(1, 2 * DEVICE_SMS);
        let total_plane_rows = a.src_plane.len() * page_size;
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 128], DType::U8);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[
                ("kernel", Value::Text("index_score_full_blkmax_sm100")),
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(a.topk)),
                ("PAGE", Value::from(page_size)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.src_plane),
            Arg::Read(a.place.tables),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.scores),
            Arg::Write(a.blk_max),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(total_plane_rows),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(width),
            Arg::Integer(pitch),
            Arg::Integer(a.source.key_off),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
            Arg::Float(a.scale),
            Arg::Integer(splits),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        )
    }
}

/// The arguments of [`SelectTopkFullBlkmax`].
pub struct SelectTopkFullBlkmaxArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// Mathematically exact block-max superset top-k (`blkmax_v2`): scans L2-resident 8-key `blk_max`,
/// selects the exact top-K blocks, then resolves exact top-K elements in SMEM (0 bit diffs).
pub struct SelectTopkFullBlkmax;

impl Op for SelectTopkFullBlkmax {
    const NAME: &'static str = "select_topk_full_blkmax";
    type Args<'a> = SelectTopkFullBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullBlkmaxArgs<'a>> {
        let [
            scores,
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkFullBlkmaxArgs {
            scores: scores.read()?,
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkFullBlkmaxKernel;

impl Kernel<SelectTopkFullBlkmax> for SelectTopkFullBlkmaxKernel {
    fn launch(&self, a: SelectTopkFullBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let max_blocks = a.blk_max.width();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_full_blkmax_v2")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.blk_max),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`SelectCandidateBlocksBlkmax`].
pub struct SelectCandidateBlocksBlkmaxArgs<'a> {
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Level-1 candidate block selection reading ONLY pre-emitted 8-key `blk_max` (zero reads of
/// 128K `scores`, 4 CTAs/SM, zero spills, bit-exact with [`SelectCandidateBlocks`]).
pub struct SelectCandidateBlocksBlkmax;

impl Op for SelectCandidateBlocksBlkmax {
    const NAME: &'static str = "select_candidate_blocks_blkmax";
    type Args<'a> = SelectCandidateBlocksBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectCandidateBlocksBlkmaxArgs<'a>> {
        let [
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectCandidateBlocksBlkmaxArgs {
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectCandidateBlocksBlkmaxKernel;

impl Kernel<SelectCandidateBlocksBlkmax> for SelectCandidateBlocksBlkmaxKernel {
    fn launch(&self, a: SelectCandidateBlocksBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk_blocks = a.out.width();
        let max_blocks = a.blk_max.width();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                (
                    "KERNEL",
                    Value::Text("dsv41_select_candidate_blocks_blkmax_v2"),
                ),
                ("RATIO", Value::from(a.source.ratio)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.blk_max),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`SelectTopkAndBlocks`].
pub struct SelectTopkAndBlocksArgs<'a> {
    pub scores: &'a Tensor,
    pub block_scores: &'a mut Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out_topk: &'a mut Tensor,
    pub out_cands: &'a mut Tensor,
}

/// Fused Level-1 top-k + candidate block selection at layer 20 (`candidate_source_layer_id`),
/// computing both `out_topk` and `out_cands` in one single HBM pass over `scores`.
pub struct SelectTopkAndBlocks;

impl Op for SelectTopkAndBlocks {
    const NAME: &'static str = "select_topk_and_blocks";
    type Args<'a> = SelectTopkAndBlocksArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkAndBlocksArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Write(a.block_scores)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
            Arg::Write(a.out_topk),
            Arg::Write(a.out_cands),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkAndBlocksArgs<'a>> {
        let [
            scores,
            block_scores,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            block_size,
            out_topk,
            out_cands,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkAndBlocksArgs {
            scores: scores.read()?,
            block_scores: block_scores.write()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            block_size: block_size.integer()?,
            out_topk: out_topk.write()?,
            out_cands: out_cands.write()?,
        })
    }
}

struct SelectTopkAndBlocksKernel;

impl Kernel<SelectTopkAndBlocks> for SelectTopkAndBlocksKernel {
    fn launch(&self, a: SelectTopkAndBlocksArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out_topk.width();
        let topk_blocks = a.out_cands.width();
        let max_blocks = a.block_scores.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_and_blocks")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Write(a.block_scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out_topk),
            Arg::Write(a.out_cands),
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`IndexScoreCandidates`].
pub struct IndexScoreCandidatesArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub topk: usize,
    pub block_size: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
}

/// Level-2 indexer scoring: scores ONLY entries inside layer-20's candidate blocks.
pub struct IndexScoreCandidates;

impl Op for IndexScoreCandidates {
    const NAME: &'static str = "index_score_candidates";
    type Args<'a> = IndexScoreCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.candidates),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::Integer(a.topk),
            Arg::Integer(a.block_size),
            Arg::Float(a.scale),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreCandidatesArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            candidates,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            topk,
            block_size,
            scale,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreCandidatesArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            candidates: candidates.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            topk: topk.integer()?,
            block_size: block_size.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
        })
    }
}

struct IndexScoreCandidatesKernel;

impl Kernel<IndexScoreCandidates> for IndexScoreCandidatesKernel {
    fn launch(&self, a: IndexScoreCandidatesArgs<'_>) -> Result<()> {
        let shape = a.q_codes.shape();
        let (tokens, heads, index) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let topk_blocks = a.candidates.width();
        let requests = a.place.offsets.len() - 1;
        let width = a.src_plane.width();
        let page_size = a.src_plane.shape()[1];
        let pitch = a.place.tables.width();

        // Dispatch Blackwell `sm_100a` 4-token request-grouped Level-2 candidate indexer
        // (`dsv41_index_score_cand_g4_sm100`, 2 CTAs/SM, `M=128 x N=128 x K=128`) on mid/high-BS
        // verify batches (`tokens >= 48`): deduplicates candidate blocks across each 4-token group
        // for 1.60x-1.98x speedup with bit-exact parity. Low-BS (`tokens < 48`) keeps the 4-CTA/SM
        // per-token kernel (`dsv41_index_score_cand_sm100`).
        if heads == 32
            && index == 128
            && a.block_size == 8
            && a.source.ratio == 1
            && page_size == 64
            && a.source.capacity <= 131_072
            && tokens >= 48
            && tokens <= 4 * requests
        {
            let num_groups = if requests == tokens {
                tokens.div_ceil(4)
            } else {
                requests
            }
            .max(1);
            let splits = (2 * DEVICE_SMS / num_groups).clamp(1, 32);
            let grid_blocks = (num_groups * splits).clamp(1, 2 * DEVICE_SMS);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_cand_g4_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                    ("CBLOCK", Value::from(a.block_size)),
                    ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.candidates),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            );
        }

        // Dispatch Blackwell `sm_100a` persistent `608`-CTA (`4 CTAs/SM`) `tcgen05` Level-2
        // candidate indexer (`M=128 x N=32 x K=128`, `tcgen05.ld.x32`, early `acc_empty` release).
        // Choosing a power-of-two `splits` in `2..=64` divides the 128 candidate slabs evenly and
        // saturates all 608 resident CTA slots with zero tail waves across BS=1..128.
        if heads == 32 && index == 128 {
            let max_ctas = 4 * DEVICE_SMS;
            let target_splits = (2 * max_ctas) / tokens.max(1);
            let splits = if target_splits >= 64 {
                64
            } else if target_splits >= 32 {
                32
            } else if target_splits >= 16 {
                16
            } else if target_splits >= 8 {
                8
            } else if target_splits >= 4 {
                4
            } else {
                2
            };
            let grid_blocks = (tokens * splits).clamp(1, max_ctas);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_cand_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                    ("CBLOCK", Value::from(a.block_size)),
                    ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.candidates),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            );
        }

        let [page, lanes] = a.place.constants(a.src_plane);
        let sizes = a.place.sizes(a.src_plane);
        let splits = (LINEAR_PROGRAMS / tokens.max(1)).clamp(1, 16);

        let mut params = vec![
            Param::Read("q_codes_ptr", a.q_codes),
            Param::Read("q_scales_ptr", a.q_scales),
            Param::Read("w_ptr", a.weights),
            Param::Read("candidates_ptr", a.candidates),
            Param::Read("src_plane_ptr", a.src_plane),
        ];
        params.extend(a.place.params());
        params.push(Param::Write("scores_ptr", a.scores));
        params.extend(sizes);
        params.extend([
            Param::Int("key", a.source.key_off),
            Param::Int("capacity", a.source.capacity),
            Param::Float("scale", a.scale),
            Param::Int("splits", splits),
        ]);
        launch(
            "index_score_candidates",
            params,
            &[
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(a.topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ("BLOCK", Value::Integer(128)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, splits, 1],
        )
    }
}

/// The arguments of [`SelectTopkCandidates`].
pub struct SelectTopkCandidatesArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Selects top-K entries from compact candidate scores and restores original entry indices.
pub struct SelectTopkCandidates;

impl Op for SelectTopkCandidates {
    const NAME: &'static str = "select_topk_candidates";
    type Args<'a> = SelectTopkCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.candidates)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([Arg::Integer(a.block_size), Arg::Write(a.out)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkCandidatesArgs<'a>> {
        let [
            scores,
            candidates,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkCandidatesArgs {
            scores: scores.read()?,
            candidates: candidates.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkCandidatesKernel;

impl Kernel<SelectTopkCandidates> for SelectTopkCandidatesKernel {
    fn launch(&self, a: SelectTopkCandidatesArgs<'_>) -> Result<()> {
        let tokens = a.out.len();
        if tokens == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let topk_blocks = a.candidates.width();
        let requests = a.place.offsets.len() - 1;
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_candidates")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.candidates),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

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
        // NVFP4/MXFP8 attention: 16-head v2.1 for low-BS (`tokens <= 8`) or non-32-head shapes,
        // and 32-head single-CTA persistent v3d (`2x` fewer KV loads/dequants) for `tokens >= 9`.
        if dim == 512 && heads.is_multiple_of(16) && (topk == 0 || topk.is_multiple_of(64)) {
            let requests = a.place.offsets.len() - 1;
            let width = a.win_plane.width();
            let page_size = a.win_plane.shape()[1];
            let pitch = a.place.tables.width();
            let use_v3d = heads == 32 && tokens >= 9;
            let parts = if topk == 0 {
                1
            } else if use_v3d {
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
            let kernel_name = if use_v3d {
                "attend_v3d_cuda"
            } else {
                "attend_cuda"
            };
            let grid_blocks = if use_v3d {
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
            // keep `attend_cuda` / `attend_v3d_cuda` with fused inv-RoPE + MXFP8 quant.
            let use_g4 = false;
            let use_v3d = heads == 32 && tokens >= 9;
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
            } else if use_v3d {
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
            } else if use_v3d {
                "attend_v3d_cuda"
            } else {
                "attend_cuda"
            };
            let grid_blocks = if use_g4 {
                [(tokens.div_ceil(4) * parts).min(DEVICE_SMS), 1, 1]
            } else if use_v3d {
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
        let lanes = request_lanes(a.offsets);
        let (layers, ngram) = (a.multipliers.shape()[0], a.multipliers.shape()[1]);
        let heads = a.primes.shape()[2];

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
                ("DIM", Value::from(a.table.width())),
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
    /// Concatenates mean-across-HC streams of three target layers into `[tokens, 3 * dim]` BF16.
    StreamMeanCat, StreamMeanCatArgs = "stream_mean_cat" {
        h0: read,
        h1: read,
        h2: read,
        out: write,
    }
}

struct StreamMeanCatKernel;

impl Kernel<StreamMeanCat> for StreamMeanCatKernel {
    fn launch(&self, a: StreamMeanCatArgs<'_>) -> Result<()> {
        let shape = a.h0.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        launch(
            "stream_mean_cat",
            vec![
                Param::Read("h0_ptr", a.h0),
                Param::Read("h1_ptr", a.h1),
                Param::Read("h2_ptr", a.h2),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Norms, RoPE-rotates, MXFP8-quantizes and writes DSpark context KV at `slots` in `plane`.
    DsparkWriteContext, DsparkWriteContextArgs = "dspark_write_context" {
        kv: read,
        kv_norm: read,
        positions: read,
        freq: read,
        slots: read,
        plane: write,
        stage_off: integer,
        eps: float,
    }
}

struct DsparkWriteContextKernel;

impl Kernel<DsparkWriteContext> for DsparkWriteContextKernel {
    fn launch(&self, a: DsparkWriteContextArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.kv.len(), a.kv.width());
        if tokens == 0 {
            return Ok(());
        }
        let width = a.plane.width();
        let rope = 2 * a.freq.len();
        launch(
            "dspark_write_context",
            vec![
                Param::Read("kv_ptr", a.kv),
                Param::Read("kv_norm_ptr", a.kv_norm),
                Param::Read("positions_ptr", a.positions),
                Param::Read("freq_ptr", a.freq),
                Param::Read("slots_ptr", a.slots),
                Param::Write("plane_ptr", a.plane),
                Param::Int("width", width),
                Param::Int("stage_off", a.stage_off),
                Param::Float("eps", a.eps),
            ],
            &[
                ("DIM", Value::from(dim)),
                ("ROPE", Value::from(rope)),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Builds DSpark block inputs `[anchor, noise, ..., noise]` and positions for each request.
    DsparkBuildBlock, DsparkBuildBlockArgs = "dspark_build_block" {
        ids: read,
        positions: read,
        last: read,
        anchor_ids: write,
        anchor_pos: write,
        block_ids: write,
        block_pos: write,
        noise_id: integer,
        drafts: integer,
    }
}

struct DsparkBuildBlockKernel;

impl Kernel<DsparkBuildBlock> for DsparkBuildBlockKernel {
    fn launch(&self, a: DsparkBuildBlockArgs<'_>) -> Result<()> {
        let rows = a.last.len();
        if rows == 0 {
            return Ok(());
        }
        launch(
            "dspark_build_block",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("last_ptr", a.last),
                Param::Write("anchor_ids_ptr", a.anchor_ids),
                Param::Write("anchor_pos_ptr", a.anchor_pos),
                Param::Write("block_ids_ptr", a.block_ids),
                Param::Write("block_pos_ptr", a.block_pos),
                Param::Int("rows", rows),
                Param::Int("noise_id", a.noise_id),
            ],
            &[("D", Value::from(a.drafts)), warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// DSpark non-causal block attention over sliding window in `draft_plane` + `D` block keys.
    DsparkAttend, DsparkAttendArgs = "dspark_attend" {
        query: read,
        block_k_codes: read,
        block_k_scales: read,
        draft_plane: read,
        tables: read,
        anchor_pos: read,
        sink: read,
        out: write,
        stage_off: integer,
        window: integer,
        drafts: integer,
        scale: float,
    }
}

struct DsparkAttendKernel;

impl Kernel<DsparkAttend> for DsparkAttendKernel {
    fn launch(&self, a: DsparkAttendArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let group = heads.min(16);
        let width = a.draft_plane.width();
        let page = a.draft_plane.shape()[1];
        let pitch = a.tables.width();
        launch(
            "dspark_attend",
            vec![
                Param::Read("q_ptr", a.query),
                Param::Read("block_k_codes_ptr", a.block_k_codes),
                Param::Read("block_k_scales_ptr", a.block_k_scales),
                Param::Read("draft_plane_ptr", a.draft_plane),
                Param::Read("tables_ptr", a.tables),
                Param::Read("anchor_pos_ptr", a.anchor_pos),
                Param::Read("sink_ptr", a.sink),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("pitch", pitch),
                Param::Int("stage_off", a.stage_off),
                Param::Float("scale", a.scale),
            ],
            &[
                ("D", Value::from(a.drafts)),
                ("HEADS", Value::from(heads)),
                ("GROUP", Value::from(group)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("BLOCK", Value::Integer(32)),
                ("PAGE", Value::from(page)),
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, heads / group, 1],
        )
    }
}

operator! {
    /// Blackwell `sm_100a` `tcgen05` fused DSpark non-causal block attention + inverse partial
    /// RoPE + per-32 MXFP8 quantization (`dspark_attend_inv_quant_sm100`), replacing Triton
    /// `dspark_attend` + `rope_heads_inv_quant` with one 4-warp `tcgen05` FP16-MMA launch.
    DsparkAttendInvQuant, DsparkAttendInvQuantArgs = "dspark_attend_inv_quant" {
        query: read,
        block_k_codes: read,
        block_k_scales: read,
        draft_plane: read,
        tables: read,
        anchor_pos: read,
        block_pos: read,
        sink: read,
        freq: read,
        codes: write,
        scales: write,
        stage_off: integer,
        window: integer,
        drafts: integer,
        scale: float,
    }
}

struct DsparkAttendInvQuantKernel;

impl Kernel<DsparkAttendInvQuant> for DsparkAttendInvQuantKernel {
    fn launch(&self, a: DsparkAttendInvQuantArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let requests = a.anchor_pos.len();
        let width = a.draft_plane.width();
        let page = a.draft_plane.shape()[1];
        let pitch = a.tables.width();
        let module = compute::module(
            ATTEND_SM100,
            &[
                ("kernel", Value::Text("dspark_attend_inv_quant_cuda")),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("PAGE", Value::from(page)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.query),
            Arg::Read(a.block_k_codes),
            Arg::Read(a.block_k_scales),
            Arg::Read(a.draft_plane),
            Arg::Read(a.tables),
            Arg::Read(a.anchor_pos),
            Arg::Read(a.block_pos),
            Arg::Read(a.sink),
            Arg::Read(a.freq),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Integer(requests),
            Arg::Integer(heads),
            Arg::Integer(width),
            Arg::Integer(pitch),
            Arg::Integer(a.stage_off),
            Arg::Integer(page),
            Arg::Integer(a.window),
            Arg::Integer(a.drafts),
            Arg::Float(a.scale),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [tokens, heads / 16, 1],
            },
            &mut args,
        )
    }
}

operator! {
    /// Rank-local top-1 `(max_val_bits, global_idx)` over sharded `local_base + local_mk`.
    DsparkLocalArgmax, DsparkLocalArgmaxArgs = "dspark_local_argmax" {
        local_base: read,
        local_mk: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
        step: integer,
        drafts: integer,
    }
}

struct DsparkLocalArgmaxKernel;

impl Kernel<DsparkLocalArgmax> for DsparkLocalArgmaxKernel {
    fn launch(&self, a: DsparkLocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.local_mk.len();
        let shard_stride = a.local_mk.width();
        if rows == 0 {
            return Ok(());
        }
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_dspark_local_argmax"))],
        )?;
        let mut args = vec![
            Arg::Read(a.local_base),
            Arg::Read(a.local_mk),
            Arg::Write(a.out_best),
            Arg::Integer(shard_stride),
            Arg::Integer(a.valid_cols),
            Arg::Integer(a.rank_base),
            Arg::Integer(a.step),
            Arg::Integer(a.drafts),
        ];
        compute::launch(&module, Grid::linear(rows), &mut args)
    }
}

operator! {
    /// Reduces rank-major `[ranks, rows, 2]` I32 `(val_bits, global_idx)` to `[rows]` U32 tokens.
    DsparkReduceArgmax, DsparkReduceArgmaxArgs = "dspark_reduce_argmax" {
        all_best: read,
        out_tok: write,
        ranks: integer,
        vocab: integer,
    }
}

struct DsparkReduceArgmaxKernel;

impl Kernel<DsparkReduceArgmax> for DsparkReduceArgmaxKernel {
    fn launch(&self, a: DsparkReduceArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_dspark_reduce_argmax"))],
        )?;
        let mut args = vec![
            Arg::Read(a.all_best),
            Arg::Write(a.out_tok),
            Arg::Integer(rows),
            Arg::Integer(a.ranks),
            Arg::Integer(a.vocab),
        ];
        compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args)
    }
}

operator! {
    /// Packs remaining drafts `(d1, d2)` into row `last[r]` of BF16 `carry`.
    DsparkPackDrafts, DsparkPackDraftsArgs = "dspark_pack_drafts" {
        d1: read,
        d2: read,
        last: read,
        carry: write,
    }
}

struct DsparkPackDraftsKernel;

impl Kernel<DsparkPackDrafts> for DsparkPackDraftsKernel {
    fn launch(&self, a: DsparkPackDraftsArgs<'_>) -> Result<()> {
        let rows = a.last.len();
        if rows == 0 {
            return Ok(());
        }
        let hidden_bf16 = a.carry.width();
        launch(
            "dspark_pack_drafts",
            vec![
                Param::Read("d1_ptr", a.d1),
                Param::Read("d2_ptr", a.d2),
                Param::Read("last_ptr", a.last),
                Param::Write("carry_ptr", a.carry),
                Param::Int("rows", rows),
                Param::Int("hidden_bf16", hidden_bf16),
            ],
            &[warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// Pops next packed draft from `carry_in[r, 0]` and shifts `carry_in[r, 1]` to `carry_out[r, 0]`.
    DsparkPopDraft, DsparkPopDraftArgs = "dspark_pop_draft" {
        carry_in: read,
        out_token: write,
        carry_out: write,
    }
}

struct DsparkPopDraftKernel;

impl Kernel<DsparkPopDraft> for DsparkPopDraftKernel {
    fn launch(&self, a: DsparkPopDraftArgs<'_>) -> Result<()> {
        let rows = a.carry_in.len();
        if rows == 0 {
            return Ok(());
        }
        let hidden_bf16 = a.carry_in.width();
        launch(
            "dspark_pop_draft",
            vec![
                Param::Read("carry_in_ptr", a.carry_in),
                Param::Write("out_token_ptr", a.out_token),
                Param::Write("carry_out_ptr", a.carry_out),
                Param::Int("rows", rows),
                Param::Int("hidden_bf16", hidden_bf16),
            ],
            &[warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// Computes each TP rank's exact local `(max_val_bits, global_idx)` over a single FP32 logit
    /// shard `[rows, shard_stride]` for pure-greedy distributed argmax (8 B/row all-gather).
    LocalArgmax, LocalArgmaxArgs = "local_argmax_f32" {
        local_logits: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
    }
}

struct LocalArgmaxKernel;

impl Kernel<LocalArgmax> for LocalArgmaxKernel {
    fn launch(&self, a: LocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_best.len();
        if rows == 0 {
            return Ok(());
        }
        let shard_stride = a.local_logits.width();
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_local_argmax_f32"))],
        )?;
        let mut args = vec![
            Arg::Read(a.local_logits),
            Arg::Write(a.out_best),
            Arg::Integer(shard_stride),
            Arg::Integer(a.valid_cols),
            Arg::Integer(a.rank_base),
        ];
        compute::launch(&module, Grid::linear(rows), &mut args)
    }
}

/// Registers each operator's kernel, which the model calls with the interface's `call`.
pub fn register() {
    register::kernel::<Quantize>("", QuantizeKernel);
    register::kernel::<BlockLinear>("", BlockLinearKernel);
    register::kernel::<BlockLinearQuant>("", BlockLinearQuantKernel);
    register::kernel::<Bf16Linear>("", Bf16LinearKernel);
    register::kernel::<SwigluQuant>("", SwigluQuantKernel);
    register::kernel::<Route>("", RouteKernel);
    register::kernel::<Align>("", AlignKernel);
    register::kernel::<AlignPacked>("", AlignPackedKernel);
    register::kernel::<ExpertUpPacked>("", ExpertUpPackedKernel);
    register::kernel::<ExpertDownPacked>("", ExpertDownPackedKernel);
    register::kernel::<ExpertUp>("", ExpertUpKernel);
    register::kernel::<ExpertDown>("", ExpertDownKernel);
    register::kernel::<SharedUpSwigluQuant>("", SharedUpSwigluQuantKernel);
    register::kernel::<SharedDownCombine>("", SharedDownCombineKernel);
    register::kernel::<Combine>("", CombineKernel);
    register::kernel::<HcSpread>("", HcSpreadKernel);
    register::kernel::<HcSpreadBf16>("", HcSpreadBf16Kernel);
    register::kernel::<HcReduce>("", HcReduceKernel);
    register::kernel::<HcReduceNormQuant>("", HcReduceNormQuantKernel);
    register::kernel::<HcPostReduceNormQuant>("", HcPostReduceNormQuantKernel);
    register::kernel::<HcPost>("", HcPostKernel);
    register::kernel::<HcExpand>("", HcExpandKernel);
    register::kernel::<RopeHeads>("", RopeHeadsKernel);
    register::kernel::<RopeHeadsInvQuant>("", RopeHeadsInvQuantKernel);
    register::kernel::<RopeHeadsIndex>("", RopeHeadsIndexKernel);
    register::kernel::<SplitQKvNorm>("", SplitQKvNormKernel);
    register::kernel::<SplitQKvNormCommit>("", SplitQKvNormCommitKernel);
    register::kernel::<Compress>("", CompressKernel);
    register::kernel::<IndexScoreFull>("", IndexScoreFullKernel);
    register::kernel::<SelectTopkFull>("", SelectTopkFullKernel);
    register::kernel::<SelectCandidateBlocks>("", SelectCandidateBlocksKernel);
    register::kernel::<SelectTopkAndBlocks>("", SelectTopkAndBlocksKernel);
    register::kernel::<IndexScoreFullBlkmax>("", IndexScoreFullBlkmaxKernel);
    register::kernel::<SelectTopkFullBlkmax>("", SelectTopkFullBlkmaxKernel);
    register::kernel::<SelectCandidateBlocksBlkmax>("", SelectCandidateBlocksBlkmaxKernel);
    register::kernel::<IndexScoreCandidates>("", IndexScoreCandidatesKernel);
    register::kernel::<SelectTopkCandidates>("", SelectTopkCandidatesKernel);
    register::kernel::<Attend>("", AttendKernel);
    register::kernel::<AttendInvQuant>("", AttendInvQuantKernel);
    register::kernel::<Commit>("", CommitKernel);
    register::kernel::<EngramHash>("", EngramHashKernel);
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
    register::kernel::<StreamMeanCat>("", StreamMeanCatKernel);
    register::kernel::<DsparkWriteContext>("", DsparkWriteContextKernel);
    register::kernel::<DsparkBuildBlock>("", DsparkBuildBlockKernel);
    register::kernel::<DsparkAttend>("", DsparkAttendKernel);
    register::kernel::<DsparkAttendInvQuant>("", DsparkAttendInvQuantKernel);
    register::kernel::<DsparkLocalArgmax>("", DsparkLocalArgmaxKernel);
    register::kernel::<DsparkReduceArgmax>("", DsparkReduceArgmaxKernel);
    register::kernel::<DsparkPackDrafts>("", DsparkPackDraftsKernel);
    register::kernel::<DsparkPopDraft>("", DsparkPopDraftKernel);
    register::kernel::<LocalArgmax>("", LocalArgmaxKernel);
}
