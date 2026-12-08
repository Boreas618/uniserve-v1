//! Core transformer and causal-LM built-in kernels compiled into `hlse-builtins`.

use hlse::compute::{Arg, Constant, File, Grid, Source, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, base, compute, register};
use layers::ops::{
    ActAndMul, ActAndMulArgs, Add, AddArgs, AddRmsNorm, AddRmsNormArgs, AllGatherRmsNorm,
    AllGatherRmsNormArgs, AllReduce, AllReduceAddRmsNorm, AllReduceAddRmsNormArgs, AllReduceArgmax,
    AllReduceArgmaxArgs, AllReduceArgs, AllReduceGatedResidualNorm, AllReduceGatedResidualNormArgs,
    Cat, CatArgs, Contiguous, ContiguousArgs, Embedding, EmbeddingArgs, GatedResidualNorm,
    GatedResidualNormArgs, GatedRmsNorm, GatedRmsNormArgs, Gemm, GemmArgs, IndexSelect,
    IndexSelectArgs, InvFreq, InvFreqArgs, LmHeadArgmax, LmHeadArgmaxArgs, LocalArgmax,
    LocalArgmaxArgs, Mxfp8Gemm, Mxfp8GemmArgs, QkNormRope, QkNormRopeArgs, ReduceArgmax,
    ReduceArgmaxArgs, RmsNorm, RmsNormArgs, Rotary, RotaryArgs, SiluAndMul, SiluAndMulArgs,
    VocabEmbedding, VocabEmbeddingArgs, VocabUnpad, VocabUnpadArgs,
};

use crate::gemm::{CUBLAS_WORKSPACE, launch_gemm};
use crate::triton::{
    F32_ARG, I32_ARG, I64_ARG, ROTARY_FACTORS_SOURCE, U32_ARG, U64_ARG, activation_name,
    capability_at_least, cols, copy, extent, launch_scaled_add, multiprocessors, numel, ptr,
    ptr_unaligned, row_major, row_stride, row_tile, row_warps, rows,
};

/// Whether the device executes the multimem instructions of a multicast all-reduce: compute
/// capability 9.0 (Hopper) and later. Otherwise a reduction takes the communicator's path.
pub(crate) fn multicast_capable() -> bool {
    capability_at_least(9, 0)
}

/// A symmetric buffer one of this package's collective modules lays out: its name, the bytes of
/// every rank's memory and of the rank's own its layout takes (the module's `kRegionBytes` and
/// `kLocalBytes`).
///
/// Ownership and sharing boundaries (serialized on one compute stream; Wave 2 migrates these to
/// `ops::collective::SymmetricArena`):
/// - `ALL_REDUCE_BUFFER` is shared sequentially by `all_reduce` and `vocab_embedding`.
/// - `ALL_REDUCE_ADD_RMS_NORM_BUFFER` is shared sequentially by `all_reduce_add_rms_norm` and
///   `all_gather_rms_norm` (sharing the 24 MiB two-shot window and `state2` barrier layout).
/// - `ALL_REDUCE_ARGMAX_BUFFER` is shared sequentially by `all_reduce_argmax` and
///   `lm_head_argmax`.
/// - `COLLECTIVE_LAMPORT_BUFFER` is shared sequentially by `vocab_embedding` and
///   `all_gather_rms_norm`.
/// - `ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER` is written by `quantized_moe`'s direct-publish
///   combine (via [`reserve_ar_grn_bt_buffer`]) and consumed by `all_reduce_gated_residual_norm`.
pub(crate) struct Buffer {
    pub(crate) name: &'static str,
    pub(crate) bytes: usize,
    pub(crate) local_bytes: usize,
}

impl Buffer {
    /// The buffer on `axis` (`collective::symmetric`), `None` where the axis has no symmetric
    /// buffers.
    pub(crate) fn reserve(&self, axis: Axis) -> Result<Option<collective::Symmetric>> {
        self.reserve_with(axis, collective::Fill::Zero)
    }

    /// Reserves this buffer on `axis` only when the device is multicast-capable (`SM >= 9.0`).
    pub(crate) fn reserve_if_multicast(&self, axis: Axis) -> Result<Option<collective::Symmetric>> {
        if multicast_capable() {
            self.reserve(axis)
        } else {
            Ok(None)
        }
    }

    /// Reserves this buffer on `axis` with an explicit initial fill pattern.
    pub(crate) fn reserve_with(
        &self,
        axis: Axis,
        fill: collective::Fill,
    ) -> Result<Option<collective::Symmetric>> {
        collective::symmetric(axis, self.name, self.bytes, self.local_bytes, fill)
    }

    /// Reserves this buffer on `axis` with `fill` only when the device is multicast-capable.
    pub(crate) fn reserve_with_if_multicast(
        &self,
        axis: Axis,
        fill: collective::Fill,
    ) -> Result<Option<collective::Symmetric>> {
        if multicast_capable() {
            self.reserve_with(axis, fill)
        } else {
            Ok(None)
        }
    }
}

/// Reserves `all_reduce_gated_residual_norm`'s 3-ring BT symmetric buffer for the paired
/// `quantized_moe` direct-publish producer (`skip_publish = 2` handoff).
pub(crate) fn reserve_ar_grn_bt_buffer(axis: Axis) -> Result<Option<collective::Symmetric>> {
    ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER
        .reserve_with_if_multicast(axis, collective::Fill::Bits16(0x8000))
}

const MIB: usize = 1024 * 1024;

/// `collective/all_reduce.cu`'s buffer: two 1 MiB one-shot slots, the 24 MiB two-shot window and
/// the barrier flags; one-shot and two-shot sequence state.
const ALL_REDUCE_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce",
    bytes: 26 * MIB + 256,
    local_bytes: 512,
};

/// `collective/all_reduce.cu`'s 3-ring zero-barrier BF16 buffer (`Fill::Bits16(0x8000)`):
/// three 4 MiB Multimem Lamport 1-shot slots (`12 MiB`) + three 8 MiB peer-unicast BT 2-shot
/// slots (`24 MiB`: `4 MiB` Stage-1 mailboxes + `4 MiB` Stage-2 multicast sums; payloads `> 4 MiB`
/// stay on SHARP hardware `multimem.ld_reduce` two-shot) and `512 B` local sequence state.
const ALL_REDUCE_BT_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_bt",
    bytes: 36 * MIB,
    local_bytes: 512,
};

/// `norm/all_reduce_add_rms_norm.cu`'s buffer: two 2 MiB one-shot slots, the 24 MiB two-shot
/// window, three 8 MiB Lamport slots and the barrier flags; one-shot, two-shot and Lamport state.
const ALL_REDUCE_ADD_RMS_NORM_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_add_rms_norm",
    bytes: 52 * MIB + 384,
    local_bytes: 768,
};

/// `norm/all_reduce_add_rms_norm.cu`'s 3-ring zero-barrier peer-unicast two-shot buffer
/// (`Fill::Bits16(0x8000)`): three 20 MiB slots (`10 MiB` Stage-1 peer mailboxes + `10 MiB`
/// Stage-2 multicast sums, covering full BS=64 wide `H=8192` without chunking) and 256 B local
/// sequence state.
const ALL_REDUCE_ADD_RMS_NORM_BT_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_add_rms_norm_bt",
    bytes: 60 * MIB,
    local_bytes: 256,
};

/// `norm/all_reduce_gated_residual_norm.cu`'s buffer: two 2 MiB one-shot slots, the 24 MiB
/// two-shot window, three 4 MiB Lamport slots and the barrier flags; one-shot, two-shot and
/// Lamport state.
const ALL_REDUCE_GATED_RESIDUAL_NORM_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_gated_residual_norm",
    bytes: 40 * MIB + 384,
    local_bytes: 768,
};

/// `norm/all_reduce_gated_residual_norm.cu`'s 3-ring zero-barrier peer-unicast two-shot buffer
/// (`Fill::Bits16(0x8000)`): three 36 MiB slots (`18 MiB` Stage-1 peer mailboxes + `18 MiB`
/// Stage-2 multicast sums, covering full BS=64 FFN without chunking) and 256 B local sequence
/// state.
const ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_gated_residual_norm_bt",
    bytes: 108 * MIB,
    local_bytes: 256,
};

/// `collective/all_reduce_argmax.cu`'s buffer: two 512 KiB key slots, three 512 KiB Lamport
/// slots and the barrier flags; barrier and Lamport state.
const ALL_REDUCE_ARGMAX_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/all_reduce_argmax",
    bytes: 5 * MIB / 2 + 256,
    local_bytes: 512,
};

/// Shared 3-ring zero-barrier Lamport buffer (`Fill::Bits16(0x8000)`, three 10 MiB slots + 256 B
/// local sequence/arrival state) used by both `vocab_embedding` and `all_gather_rms_norm` to
/// eliminate all global NVSwitch barriers across BS=1..64.
const COLLECTIVE_LAMPORT_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/collective_lamport",
    bytes: 30 * MIB,
    local_bytes: 256,
};

const EMBEDDING_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "embedding.py",
        "linear/embedding/embedding.py"
    )],
    module: "embedding",
    kernel: "_embedding_kernel",
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "rms_norm.py",
        "element/norm/rms_norm.py"
    )],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const ADD_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "add_rms_norm_inplace.py",
        "norm/add_rms_norm_inplace.py"
    )],
    module: "add_rms_norm_inplace",
    kernel: "_add_rms_norm_inplace_kernel",
};

const GATED_RESIDUAL_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "gated_residual_norm.py",
        "element/residual/gated_residual_norm.py"
    )],
    module: "gated_residual_norm",
    kernel: "_gated_residual_norm_kernel",
};

const ACT_AND_MUL_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "act_and_mul.py",
        "element/activation/act_and_mul.py"
    )],
    module: "act_and_mul",
    kernel: "_act_and_mul_kernel",
};

const GATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "gated_rms_norm.py",
        "element/norm/gated_rms_norm.py"
    )],
    module: "gated_rms_norm",
    kernel: "_gated_rms_norm_kernel",
};

const QK_NORM_ROPE_FILES: &[File] = &[hlse::kernel_file!(
    "qk_norm_rope.py",
    "sequence/rope/qk_norm_rope.py"
)];

const QK_NORM_ROPE_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_inplace_kernel",
};

const QK_NORM_ROPE_NARROWED_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_narrowed_inplace_kernel",
};

/// `qk_norm_rope` of a call without rotary factors (NoPE): the weighted norm alone, a program
/// with no factor ports.
const QK_NORM_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_inplace_kernel",
};

const LOGITS_GATHER_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "logits_gather.py",
        "linear/logits/logits_gather.py"
    )],
    module: "logits_gather",
    kernel: "_logits_gather_kernel",
};

const VOCAB_UNPAD_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("vocab_unpad_cuda.cu", "linear/logits/vocab_unpad_cuda.cu"),
        hlse::kernel_file!("vocab_unpad_build.py", "linear/logits/vocab_unpad_build.py"),
    ],
    module: "vocab_unpad_build",
};

const ACT_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("act_cuda.cu", "element/activation/act_cuda.cu"),
        hlse::kernel_file!("act_build.py", "element/activation/act_build.py"),
    ],
    module: "act_build",
};

const LOCAL_ARGMAX_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("local_argmax_cuda.cu", "collective/local_argmax_cuda.cu"),
        hlse::kernel_file!("local_argmax_build.py", "collective/local_argmax_build.py"),
    ],
    module: "local_argmax_build",
};

const CAT_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("cat_cuda.cu", "element/cat_cuda.cu"),
        hlse::kernel_file!("cat_build.py", "element/cat_build.py"),
    ],
    module: "cat_build",
};

pub(crate) const ROW_GATHER_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("row_gather_cuda.cu", "element/row_gather_cuda.cu"),
        hlse::kernel_file!("row_gather_build.py", "element/row_gather_build.py"),
    ],
    module: "row_gather_build",
};

const RMS_NORM_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("rms_norm_cuda.cu", "norm/rms_norm_cuda.cu"),
        hlse::kernel_file!("rms_norm_build.py", "norm/rms_norm_build.py"),
    ],
    module: "rms_norm_build",
};

const MXFP8_GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/mxfp8/build.py"),
        hlse::kernel_file!("mxfp8_gemm.cu", "linear/mxfp8/mxfp8_gemm.cu"),
        hlse::kernel_file!("mxfp8_gemm.h", "linear/mxfp8/mxfp8_gemm.h"),
    ],
    module: "build",
};

const ALL_REDUCE_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/all_reduce_build.py"),
        hlse::kernel_file!("all_reduce.cu", "collective/all_reduce.cu"),
        hlse::kernel_file!("all_reduce.h", "collective/all_reduce.h"),
    ],
    module: "build",
};

const VOCAB_EMBEDDING_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/vocab_embedding_build.py"),
        hlse::kernel_file!("vocab_embedding.cu", "collective/vocab_embedding.cu"),
        hlse::kernel_file!("vocab_embedding.h", "collective/vocab_embedding.h"),
    ],
    module: "build",
};

const ALL_REDUCE_ARGMAX_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/all_reduce_argmax_build.py"),
        hlse::kernel_file!("all_reduce_argmax.cu", "collective/all_reduce_argmax.cu"),
        hlse::kernel_file!("all_reduce_argmax.h", "collective/all_reduce_argmax.h"),
        hlse::kernel_file!("lamport.cuh", "collective/lamport.cuh"),
    ],
    module: "build",
};

const LM_HEAD_ARGMAX_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/lm_head_argmax_build.py"),
        hlse::kernel_file!("lm_head_argmax.cu", "collective/lm_head_argmax.cu"),
        hlse::kernel_file!("lm_head_argmax.h", "collective/lm_head_argmax.h"),
    ],
    module: "build",
};

const ALL_REDUCE_ADD_RMS_NORM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "norm/all_reduce_add_rms_norm_build.py"),
        hlse::kernel_file!(
            "all_reduce_add_rms_norm.cu",
            "norm/all_reduce_add_rms_norm.cu"
        ),
        hlse::kernel_file!(
            "all_reduce_add_rms_norm.h",
            "norm/all_reduce_add_rms_norm.h"
        ),
    ],
    module: "build",
};

const ALL_GATHER_RMS_NORM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "norm/all_gather_rms_norm_build.py"),
        hlse::kernel_file!("all_gather_rms_norm.cu", "norm/all_gather_rms_norm.cu"),
        hlse::kernel_file!("all_gather_rms_norm.h", "norm/all_gather_rms_norm.h"),
    ],
    module: "build",
};

const ALL_REDUCE_GATED_RESIDUAL_NORM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "norm/all_reduce_gated_residual_norm_build.py"),
        hlse::kernel_file!(
            "all_reduce_gated_residual_norm.cu",
            "norm/all_reduce_gated_residual_norm.cu"
        ),
        hlse::kernel_file!(
            "all_reduce_gated_residual_norm.h",
            "norm/all_reduce_gated_residual_norm.h"
        ),
    ],
    module: "build",
};

const ROTARY_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("rotary_build.py", "sequence/rope/rotary_build.py"),
        hlse::kernel_file!("rotary_cuda.cu", "sequence/rope/rotary_cuda.cu"),
    ],
    module: "rotary_build",
};

fn launch_act_and_mul(
    gate: &Tensor,
    value: &Tensor,
    out: &mut Tensor,
    activation_name: &'static str,
    stepwise: bool,
) -> Result<()> {
    const PACKED_BLOCK: usize = 4096;
    let out_shape = out.shape();
    let num_rows = rows(&out_shape);
    let width = cols(&out_shape);
    let elements = num_rows * width;
    if elements == 0 {
        return Ok(());
    }
    let gated = activation_name != "relu2";
    let gate_stride = row_stride(gate);
    let value_stride = if gated { row_stride(value) } else { 0 };
    let widest = elements.max(num_rows.saturating_mul(gate_stride.max(value_stride)));
    let wide = widest >= (1usize << 31);
    let word = |v: usize| Value::Type {
        name: if wide { "i64" } else { "i32" },
        aligned: v.is_multiple_of(16),
    };
    let dtype = out.dtype();
    if activation_name == "relu2"
        && !stepwise
        && dtype == DType::Bf16
        && gate.dtype() == DType::Bf16
        && gate.strides() == [width, 1]
        && out.strides() == [width, 1]
        && elements.is_multiple_of(8)
        && capability_at_least(9, 0)
    {
        let program = compute::module(
            ACT_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_relu2_bf16"))],
        )?;
        return compute::launch(
            &program,
            Grid::linear(elements.div_ceil(2048)),
            &mut [Arg::Read(gate), Arg::Write(out), Arg::from(elements)],
        );
    }
    if activation_name == "silu"
        && !stepwise
        && !wide
        && dtype == DType::Bf16
        && gate.dtype() == DType::Bf16
        && value.dtype() == DType::Bf16
        && num_rows <= i32::MAX as usize
        && width <= i32::MAX as usize
        && gate.shape().len() == 2
        && value.shape().len() == 2
        && out_shape.len() == 2
        && gate.strides()[1] == 1
        && value.strides()[1] == 1
        && out.strides() == [width, 1]
        && capability_at_least(9, 0)
    {
        let program = compute::module(
            ACT_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_silu_mul_bf16"))],
        )?;
        return compute::launch(
            &program,
            Grid::new([num_rows, width.div_ceil(2048), 1]),
            &mut [
                Arg::Read(gate),
                Arg::Read(value),
                Arg::Write(out),
                Arg::from(num_rows as i32),
                Arg::from(width as i32),
                Arg::from(gate_stride as i64),
                Arg::from(value_stride as i64),
            ],
        );
    }
    let constants: [Constant; 13] = [
        ("gate_ptr", ptr_unaligned(dtype)),
        (
            "value_ptr",
            ptr_unaligned(if gated { value.dtype() } else { dtype }),
        ),
        ("out_ptr", ptr_unaligned(dtype)),
        ("elements", word(elements)),
        ("gate_row_stride", word(gate_stride)),
        ("value_row_stride", word(value_stride)),
        ("n_cols", Value::from(width)),
        ("ACTIVATION", Value::Text(activation_name)),
        ("BLOCK", Value::from(PACKED_BLOCK)),
        ("WIDE", Value::Bool(wide)),
        ("PDL", Value::Bool(true)),
        ("stepwise", Value::Bool(stepwise)),
        ("num_warps", Value::Integer(8)),
    ];
    let program = compute::module(ACT_AND_MUL_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(elements.div_ceil(PACKED_BLOCK)),
        &mut [
            Arg::Read(gate),
            if gated {
                Arg::Read(value)
            } else {
                Arg::from(0)
            },
            Arg::Write(out),
            Arg::from(elements),
            Arg::from(gate_stride),
            Arg::from(value_stride),
        ],
    )
}

struct BuiltinAdd;
impl Kernel<Add> for BuiltinAdd {
    fn launch(&self, a: AddArgs<'_>) -> Result<()> {
        launch_scaled_add(a.into, a.x, 1.0, 1.0)
    }
}

struct BuiltinCat;
impl Kernel<Cat> for BuiltinCat {
    fn launch(&self, a: CatArgs<'_>) -> Result<()> {
        let left_width = a.left.width();
        let right_width = a.right.width();
        let out_shape = a.out.shape();
        let rank = out_shape.len();
        if rank == 0 {
            return Err(Error::new("cat requires at least 1 axis"));
        }

        let num_rows = rows(&out_shape);
        if num_rows == 0 || (left_width == 0 && right_width == 0) {
            return Ok(());
        }

        let left_shape = a.left.shape();
        let right_shape = a.right.shape();
        let elem_bytes = a.out.dtype().size();
        let left_bytes = left_width.saturating_mul(elem_bytes);
        let right_bytes = right_width.saturating_mul(elem_bytes);
        let total_bytes = left_bytes.saturating_add(right_bytes);

        let fast_eligible = a.left.dtype() == a.out.dtype()
            && a.right.dtype() == a.out.dtype()
            && left_shape.len() == rank
            && right_shape.len() == rank
            && left_shape[..rank - 1] == out_shape[..rank - 1]
            && right_shape[..rank - 1] == out_shape[..rank - 1]
            && left_width + right_width == out_shape[rank - 1]
            && left_bytes.is_multiple_of(16)
            && right_bytes.is_multiple_of(16)
            && row_major(&left_shape, &a.left.strides())
            && row_major(&right_shape, &a.right.strides())
            && row_major(&out_shape, &a.out.strides());

        if fast_eligible && capability_at_least(9, 0) {
            let total_vecs = total_bytes / 16;
            let tiles_per_row = total_vecs.div_ceil(256).max(1);
            let program = compute::module(
                CAT_CUDA_SOURCE,
                &[("KERNEL", Value::Text("hlse_cat2_last_axis_u128"))],
            )?;
            return compute::launch(
                &program,
                Grid::linear(num_rows * tiles_per_row),
                &mut [
                    Arg::Read(a.left),
                    Arg::Read(a.right),
                    Arg::Write(a.out),
                    Arg::from(num_rows),
                    Arg::from(left_bytes),
                    Arg::from(right_bytes),
                    Arg::from(tiles_per_row),
                ],
            );
        }

        let left_slice = a.out.narrow(rank - 1, 0, left_width)?;
        base::copy(left_slice.handle(), a.left.handle())?;
        let right_slice = a.out.narrow(rank - 1, left_width, right_width)?;
        base::copy(right_slice.handle(), a.right.handle())
    }
}

fn row_gather_kernel(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::U32 => Some("hlse_row_gather_u32_u128"),
        DType::I32 => Some("hlse_row_gather_i32_u128"),
        DType::I64 => Some("hlse_row_gather_i64_u128"),
        _ => None,
    }
}

pub(crate) fn batched_row_gather_kernel(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::U32 => Some("hlse_batched_row_gather_u32_u256"),
        DType::I64 => Some("hlse_batched_row_gather_i64_u256"),
        _ => None,
    }
}

pub(crate) fn elem_gather_kernel(index_dtype: DType, elem_size: usize) -> Option<&'static str> {
    match (index_dtype, elem_size) {
        (DType::U32, 1) => Some("hlse_elem_gather_u32_b1"),
        (DType::U32, 2) => Some("hlse_elem_gather_u32_b2"),
        (DType::U32, 4) => Some("hlse_elem_gather_u32_b4"),
        (DType::U32, 8) => Some("hlse_elem_gather_u32_b8"),
        (DType::I64, 1) => Some("hlse_elem_gather_i64_b1"),
        (DType::I64, 2) => Some("hlse_elem_gather_i64_b2"),
        (DType::I64, 4) => Some("hlse_elem_gather_i64_b4"),
        (DType::I64, 8) => Some("hlse_elem_gather_i64_b8"),
        _ => None,
    }
}

struct BuiltinEmbedding;
impl Kernel<Embedding> for BuiltinEmbedding {
    fn launch(&self, a: EmbeddingArgs<'_>) -> Result<()> {
        let tokens = a.ids.len();
        let table_shape = a.table.shape();
        if table_shape.len() != 2 {
            return Err(Error::new(format!(
                "embedding table expects 2D [vocab, hidden], got {table_shape:?}"
            )));
        }
        let (vocab_rows, hidden) = (table_shape[0], table_shape[1]);
        if tokens == 0 || hidden == 0 {
            return Ok(());
        }
        let row_bytes = hidden.saturating_mul(a.table.dtype().size());
        if let Some(kernel) = row_gather_kernel(a.ids.dtype())
            && a.table.dtype() == a.out.dtype()
            && row_bytes.is_multiple_of(16)
            && row_major(&a.ids.shape(), &a.ids.strides())
            && row_major(&table_shape, &a.table.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let tiles_per_row = (row_bytes / 16).div_ceil(256).max(1);
            let program =
                compute::module(ROW_GATHER_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(tokens * tiles_per_row),
                &mut [
                    Arg::Read(a.ids),
                    Arg::Read(a.table),
                    Arg::Write(a.out),
                    Arg::from(tokens),
                    Arg::from(row_bytes),
                    Arg::from(a.first),
                    Arg::from(vocab_rows),
                    Arg::from(tiles_per_row),
                    Arg::from(0i32),
                ],
            );
        }
        // Small batches launch 1 token per CTA with a 1024-column tile to avoid
        // masked rows and sequential column passes on single-request decode.
        let (block, tile): (usize, usize) = if tokens <= 16 { (1, 1024) } else { (4, 512) };
        let constants: [Constant; 11] = [
            ("ids_ptr", ptr_unaligned(a.ids.dtype())),
            ("weight_ptr", ptr_unaligned(a.table.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("tokens", I64_ARG),
            ("hidden", I64_ARG),
            ("first", I64_ARG),
            ("rows", I64_ARG),
            ("BLOCK", Value::from(block)),
            ("TILE", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(EMBEDDING_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(block)),
            &mut [
                Arg::Read(a.ids),
                Arg::Read(a.table),
                Arg::Write(a.out),
                Arg::from(tokens),
                Arg::from(hidden),
                Arg::from(a.first),
                Arg::from(vocab_rows),
            ],
        )
    }
}

struct BuiltinGemm;
impl Kernel<Gemm> for BuiltinGemm {
    fn launch(&self, a: GemmArgs<'_>) -> Result<()> {
        launch_gemm(
            a.input,
            a.weight,
            a.bias,
            None,
            a.out,
            a.order == layers::ops::WeightOrder::KxN,
            a.alpha,
        )
    }
}

struct BuiltinMxfp8Gemm;
impl Kernel<Mxfp8Gemm> for BuiltinMxfp8Gemm {
    fn launch(&self, a: Mxfp8GemmArgs<'_>) -> Result<()> {
        if a.groups == 0 {
            return Err(Error::new("mxfp8_gemm requires groups >= 1"));
        }
        let (out_type, out_bytes) = match a.out.dtype() {
            DType::Bf16 => ("CUDA_R_16BF", 2_i64),
            DType::F32 => ("CUDA_R_32F", 4_i64),
            other => {
                return Err(Error::new(format!(
                    "mxfp8_gemm supports bf16 or f32 output, not {}",
                    other.name()
                )));
            }
        };
        let m = rows(&a.codes.shape());
        let total_k = a.codes.width();
        let total_n = a.weight.len();
        let k = a.weight.width();
        if m == 0 || total_n == 0 || k == 0 {
            return Ok(());
        }
        if total_k != a.groups * k || !total_n.is_multiple_of(a.groups) {
            return Err(Error::new(format!(
                "mxfp8_gemm shape mismatch: codes [{m}, {total_k}], weight [{total_n}, {k}], groups {}",
                a.groups
            )));
        }
        if !k.is_multiple_of(32) {
            return Err(Error::new(format!(
                "mxfp8_gemm contraction width {k} must be a multiple of 32"
            )));
        }
        let n = total_n / a.groups;
        let k_sf = k / 32;
        let w_scale_rows = a.w_scale.len();
        // Weight scales either as the checkpoint states them (one row per weight row, or per
        // block of 32), which every call expands and swizzles, or already in cuBLASLt's 128x4
        // layout one row per weight row (`Mxfp8Gemm::WEIGHT_SCALES`, 1D), which it reads as they
        // are (`w_scale_block_n == 0`).
        let arranged = a.groups * n.next_multiple_of(128) * k_sf.next_multiple_of(4);
        let w_scale_block_n = if a.w_scale.shape().len() == 1 {
            if w_scale_rows != arranged || a.w_scale.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "mxfp8_gemm arranged 1D w_scale mismatch: got [{w_scale_rows}] ({}), expected \
                     [{arranged}] (e8m0)",
                    a.w_scale.dtype().name()
                )));
            }
            0usize
        } else if w_scale_rows == total_n {
            1usize
        } else if n.is_multiple_of(32) && w_scale_rows == a.groups * (n / 32) {
            32usize
        } else {
            return Err(Error::new(format!(
                "mxfp8_gemm w_scale rows {w_scale_rows} do not match total_n {total_n} (block 1 or 32)"
            )));
        };

        // Accept either row-major ND `[..., groups * k_sf]` activation scales (swizzled on stream)
        // or pre-swizzled 1D `[groups * ceil128(m) * ceil4(k_sf)]` NVIDIA 128x4 `VEC32_UE8M0`
        // scales (`a_scale_stride == 0` signals `mxfp8_gemm.cu` to skip `swizzle_a_scale`).
        let a_scale_shape = a.a_scale.shape();
        let a_scale_stride = if a_scale_shape.len() == 1 {
            let expected = a.groups * m.next_multiple_of(128) * k_sf.next_multiple_of(4);
            if a_scale_shape[0] != expected || a.a_scale.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "mxfp8_gemm pre-swizzled 1D a_scale mismatch: got {:?} ({}), expected [{expected}] (e8m0)",
                    a_scale_shape,
                    a.a_scale.dtype().name()
                )));
            }
            0usize
        } else {
            if rows(&a_scale_shape) != m
                || a.a_scale.width() != a.groups * k_sf
                || a.a_scale.dtype() != DType::E8m0
            {
                return Err(Error::new(format!(
                    "mxfp8_gemm a_scale mismatch: got {:?} ({}), expected [{m}, {}] (e8m0)",
                    a_scale_shape,
                    a.a_scale.dtype().name(),
                    a.groups * k_sf
                )));
            }
            let stride = row_stride(a.a_scale);
            if stride == 0 {
                return Err(Error::new(
                    "mxfp8_gemm non-1D a_scale must have non-zero row stride",
                ));
            }
            stride
        };

        let constants: [Constant; 2] = [
            ("HLSE_OUTPUT_TYPE", Value::Text(out_type)),
            ("HLSE_OUTPUT_BYTES", Value::Integer(out_bytes)),
        ];
        let a_row_stride = row_stride(a.codes);
        let out_row_stride = row_stride(a.out);

        // The module's device scratch is this forward's (`mxfp8_gemm.h`): both operands' scales
        // in cuBLASLt's 128x4 `VEC32_UE8M0` layout, rows padded to tiles of 128 and scale
        // columns to groups of 4, and the cuBLASLt workspace.
        let scale_columns = (k / 32).next_multiple_of(4);
        let mut swizzled_a_scale = Tensor::temporary(
            &[a.groups * m.next_multiple_of(128) * scale_columns],
            DType::E8m0,
        );
        let mut swizzled_w_scale = Tensor::temporary(
            &[match w_scale_block_n {
                0 => 1,
                _ => a.groups * n.next_multiple_of(128) * scale_columns,
            }],
            DType::E8m0,
        );
        let mut workspace = Tensor::temporary(&[CUBLAS_WORKSPACE], DType::U8);

        let program = compute::module(MXFP8_GEMM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Write(a.out),
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(&mut swizzled_a_scale),
                Arg::Write(&mut swizzled_w_scale),
                Arg::Write(&mut workspace),
                Arg::from(m),
                Arg::from(n),
                Arg::from(k),
                Arg::from(a.groups),
                Arg::from(a_row_stride),
                Arg::from(a_scale_stride),
                Arg::from(w_scale_block_n),
                Arg::from(out_row_stride),
                Arg::from(CUBLAS_WORKSPACE),
            ],
        )
    }
}

struct BuiltinIndexSelect;
impl Kernel<IndexSelect> for BuiltinIndexSelect {
    fn launch(&self, a: IndexSelectArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let count = a.indices.len();
        let width = a.x.width();
        if count == 0 || width == 0 {
            return Ok(());
        }
        let row_bytes = width.saturating_mul(a.x.dtype().size());
        if let Some(kernel) = row_gather_kernel(a.indices.dtype())
            && a.x.dtype() == a.out.dtype()
            && row_bytes.is_multiple_of(16)
            && row_major(&a.indices.shape(), &a.indices.strides())
            && row_major(&a.x.shape(), &a.x.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let tiles_per_row = (row_bytes / 16).div_ceil(256).max(1);
            let program =
                compute::module(ROW_GATHER_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(count * tiles_per_row),
                &mut [
                    Arg::Read(a.indices),
                    Arg::Read(a.x),
                    Arg::Write(a.out),
                    Arg::from(count),
                    Arg::from(row_bytes),
                    Arg::from(0i64),
                    Arg::from(a.x.len()),
                    Arg::from(tiles_per_row),
                    Arg::from(1i32),
                ],
            );
        }
        let constants: [Constant; 8] = [
            ("hidden_ptr", ptr_unaligned(a.x.dtype())),
            ("rows_ptr", ptr_unaligned(a.indices.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("count", I64_ARG),
            ("columns", I32_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(LOGITS_GATHER_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear((count * width).div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.indices),
                Arg::Write(a.out),
                Arg::from(count),
                Arg::from(width),
            ],
        )
    }
}

struct BuiltinRmsNorm;
impl Kernel<RmsNorm> for BuiltinRmsNorm {
    fn launch(&self, a: RmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let gain = numel(&a.weight.shape());
        let groups = gain.checked_div(columns).unwrap_or(1).max(1);
        if groups == 1
            && columns <= 8192
            && columns.is_multiple_of(8)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
            && row_major(&shape, &a.x.strides())
            && row_major(&a.weight.shape(), &a.weight.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let program = compute::module(
                RMS_NORM_CUDA_SOURCE,
                &[("KERNEL", Value::Text("hlse_rms_norm_bf16"))],
            )?;
            return compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Write(a.out),
                    Arg::from(num_rows),
                    Arg::from(columns as i32),
                    Arg::from(a.eps),
                    Arg::from(i32::from(a.centred)),
                ],
            );
        }
        let tile = row_tile(columns);
        let constants: [Constant; 10] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("CENTRED", Value::Bool(a.centred)),
            ("GROUPS", Value::from(groups)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

struct BuiltinAddRmsNorm;
impl Kernel<AddRmsNorm> for BuiltinAddRmsNorm {
    fn launch(&self, a: AddRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let tile = row_tile(columns);
        // Pass `a.residual` once as `Arg::Write` (exclusive read-write access) so the Triton
        // kernel updates the residual stream in place without violating `Handles` non-aliasing
        // or allocating a temporary buffer and copying it back.
        let constants: [Constant; 10] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("r_ptr", ptr(a.residual.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("CENTRED", Value::Bool(a.centred)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(ADD_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Write(a.residual),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

/// `gated_residual_norm` (`element/residual/gated_residual_norm.py`): one program a row, the
/// row one tile.
struct BuiltinGatedResidualNorm;
impl Kernel<GatedResidualNorm> for BuiltinGatedResidualNorm {
    fn launch(&self, a: GatedResidualNormArgs<'_>) -> Result<()> {
        let shape = a.residual.shape();
        let (num_rows, columns) = (rows(&shape), cols(&shape));
        let branch = a.branch.is_bound();
        let shared = branch && a.shared.is_bound();
        if a.residual.dtype() != DType::F32 || a.next.shape() != shape {
            return Err(Error::new(format!(
                "gated_residual_norm keeps an F32 residual {shape:?} and writes the next input of \
                 its extents, not {} and {:?}",
                a.residual.dtype().name(),
                a.next.shape()
            )));
        }
        for (name, tensor, read) in [("branch", a.branch, branch), ("shared", a.shared, shared)] {
            if read && (tensor.shape() != shape || tensor.dtype() != DType::Bf16) {
                return Err(Error::new(format!(
                    "gated_residual_norm reads a BF16 {name} {shape:?}, not {} {:?}",
                    tensor.dtype().name(),
                    tensor.shape()
                )));
            }
        }
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }

        // Vectorized 1-CTA-per-row Blackwell PDL CUDA path (`norm/rms_norm_cuda.cu`): preloads
        // FP32 weights via `__ldg` and precomputes `sigmoid(gate)`/`r(gate)` before the PDL wait.
        let contig_row = |t: &Tensor| t.strides() == [columns, 1];
        let fast_cuda = columns <= 8192
            && columns.is_multiple_of(8)
            && a.next.dtype() == DType::Bf16
            && a.next_weight.dtype() == DType::F32
            && a.next_weight.strides() == [1]
            && contig_row(a.residual)
            && contig_row(a.next)
            && (!branch
                || (contig_row(a.branch)
                    && a.post_weight.dtype() == DType::F32
                    && a.post_weight.strides() == [1]
                    && a.gate.dtype() == DType::F32
                    && a.gate.strides() == [1]))
            && (!shared
                || (contig_row(a.shared)
                    && a.shared_weight.dtype() == DType::F32
                    && a.shared_weight.strides() == [1]));
        if fast_cuda && capability_at_least(9, 0) {
            // For `4097..=8192`, `w32` (1024 threads, 1 CTA/SM) stays 100% register-resident in
            // one wave up to one CTA per SM; above that `w16c2` (512 threads, <=64 regs,
            // 2 CTAs/SM) halves wave count and beats both `w32` and Triton.
            let wide_chunked = num_rows > multiprocessors()?;
            let kernel = match (branch, shared, columns, wide_chunked) {
                (false, _, ..=2048, _) => "hlse_gated_residual_norm_plain_w8_bf16",
                (false, _, ..=4096, _) => "hlse_gated_residual_norm_plain_w16_bf16",
                (false, _, _, false) => "hlse_gated_residual_norm_plain_w32_bf16",
                (false, _, _, true) => "hlse_gated_residual_norm_plain_w16c2_bf16",
                (true, false, ..=2048, _) => "hlse_gated_residual_norm_branch_w8_bf16",
                (true, false, ..=4096, _) => "hlse_gated_residual_norm_branch_w16_bf16",
                (true, false, _, false) => "hlse_gated_residual_norm_branch_w32_bf16",
                (true, false, _, true) => "hlse_gated_residual_norm_branch_w16c2_bf16",
                (true, true, ..=2048, _) => "hlse_gated_residual_norm_shared_w8_bf16",
                (true, true, ..=4096, _) => "hlse_gated_residual_norm_shared_w16_bf16",
                (true, true, _, false) => "hlse_gated_residual_norm_shared_w32_bf16",
                (true, true, _, true) => "hlse_gated_residual_norm_shared_w16c2_bf16",
            };
            let program =
                compute::module(RMS_NORM_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            let opt_read = |tensor, present: bool| match present {
                true => Arg::Read(tensor),
                false => Arg::from(0),
            };
            return compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    opt_read(a.branch, branch),
                    opt_read(a.shared, shared),
                    opt_read(a.shared_weight, shared),
                    opt_read(a.post_weight, branch),
                    opt_read(a.gate, branch),
                    Arg::Write(a.residual),
                    Arg::Read(a.next_weight),
                    Arg::Write(a.next),
                    Arg::from(num_rows),
                    Arg::from(columns),
                    Arg::from(a.eps),
                ],
            );
        }

        // An operand the program does not read is passed as one it does: the residual, whose
        // pointer type the program's constants state, is never dereferenced through it.
        let unread = |tensor: &'_ Tensor, read: bool| -> Value {
            match read {
                true => ptr(tensor.dtype()),
                false => ptr(DType::F32),
            }
        };
        let tile = columns.next_power_of_two();
        let constants: [Constant; 16] = [
            ("branch_ptr", unread(a.branch, branch)),
            ("shared_ptr", unread(a.shared, shared)),
            ("shared_weight_ptr", ptr(DType::F32)),
            ("post_weight_ptr", ptr(DType::F32)),
            ("gate_ptr", ptr(DType::F32)),
            ("residual_ptr", ptr(DType::F32)),
            ("next_weight_ptr", ptr(a.next_weight.dtype())),
            ("next_ptr", ptr(a.next.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BRANCH", Value::Bool(branch)),
            ("SHARED", Value::Bool(shared)),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            (
                "num_warps",
                Value::Integer(if tile >= 4096 { 16 } else { row_warps(tile) }),
            ),
            ("num_stages", Value::Integer(1)),
        ];
        let program = compute::module(GATED_RESIDUAL_NORM_SOURCE, &constants)?;
        let next_weight = a.next_weight;
        let pick = |tensor, read: bool| match read {
            true => Arg::Read(tensor),
            false => Arg::Read(next_weight),
        };
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                pick(a.branch, branch),
                pick(a.shared, shared),
                pick(a.shared_weight, shared),
                pick(a.post_weight, branch),
                pick(a.gate, branch),
                Arg::Write(a.residual),
                Arg::Read(a.next_weight),
                Arg::Write(a.next),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

/// `all_reduce` (`collective/all_reduce.cu`): in-place sum over an axis's ranks through the
/// module's symmetric buffer when the axis has symmetric buffers and the device and buffer suit
/// the kernel (SM90+, aligned BF16 or FP32 buffers), falling back to `collective::all_reduce`
/// (`ncclAllReduce`) otherwise. The buffer is reserved whenever the device could launch the
/// kernel, whatever the call's operand, so every forward of the model reserves alike.
/// `vocab_embedding` (`collective/vocab_embedding.cu`): sparse-owner 1-shot NVSwitch multicast
/// vocabulary-parallel embedding lookup with optional F32 <-> BF16 conversion, sharing
/// `ALL_REDUCE_BUFFER`'s 24 MiB two-shot symmetric window and barrier state (zero extra GPU
/// memory). Falls back to `BuiltinEmbedding` + optional cast + `BuiltinAllReduce` when multicast
/// is unavailable or operands do not fit.
struct BuiltinVocabEmbedding;
impl Kernel<VocabEmbedding> for BuiltinVocabEmbedding {
    fn launch(&self, a: VocabEmbeddingArgs<'_>) -> Result<()> {
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("vocab_embedding: unknown axis {}", a.axis)))?;
        let tokens = a.ids.len();
        if tokens == 0 {
            return Ok(());
        }
        let table_shape = a.table.shape();
        if table_shape.len() != 2 {
            return Err(Error::new(format!(
                "vocab_embedding expects a 2-D table, got {table_shape:?}"
            )));
        }
        let (table_rows, hidden) = (table_shape[0], table_shape[1]);
        let ids_ok = matches!(a.ids.dtype(), DType::U32 | DType::I32 | DType::I64)
            && a.ids.shape() == [tokens]
            && (tokens <= 1 || a.ids.strides() == [1]);
        let dtypes_ok = matches!(a.table.dtype(), DType::F32 | DType::Bf16)
            && matches!(a.out.dtype(), DType::F32 | DType::Bf16);
        let fits = ids_ok
            && dtypes_ok
            && hidden > 0
            && hidden.is_multiple_of(8)
            && row_major(&table_shape, &a.table.strides())
            && a.out.shape() == [tokens, hidden]
            && a.out.strides() == [hidden, 1];

        let buffer = ALL_REDUCE_BUFFER.reserve_if_multicast(axis)?;
        match buffer.filter(|_| fits) {
            Some(mut buffer) => {
                let mut lamport = COLLECTIVE_LAMPORT_BUFFER
                    .reserve_with(axis, collective::Fill::Bits16(0x8000))?;
                let program = compute::module(VOCAB_EMBEDDING_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                let (lp_uc, lp_mc, lp_local, lp_region, lp_local_bytes) = match lamport.as_mut() {
                    Some(lp) => {
                        let (r, l) = (lp.unicast.len(), lp.local.len());
                        (
                            Arg::Write(&mut lp.unicast),
                            Arg::Write(&mut lp.multicast),
                            Arg::Write(&mut lp.local),
                            Arg::from(r),
                            Arg::from(l),
                        )
                    }
                    None => (
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                    ),
                };
                let ids_dtype = crate::triton::native_dtype_code(a.ids.dtype());
                let table_dtype = crate::triton::native_dtype_code(a.table.dtype());
                let out_dtype = crate::triton::native_dtype_code(a.out.dtype());
                collective::launch(
                    axis,
                    &program,
                    Grid::linear(1),
                    &mut [
                        Arg::Read(a.ids),
                        Arg::Read(a.table),
                        Arg::Write(a.out),
                        Arg::Write(&mut buffer.unicast),
                        Arg::Write(&mut buffer.multicast),
                        Arg::Write(&mut buffer.local),
                        Arg::from(region),
                        Arg::from(local),
                        Arg::from(buffer.rank),
                        Arg::from(buffer.ranks),
                        Arg::from(tokens),
                        Arg::from(hidden),
                        Arg::from(a.first),
                        Arg::from(table_rows),
                        Arg::from(a.vocab),
                        Arg::from(ids_dtype),
                        Arg::from(table_dtype),
                        Arg::from(out_dtype),
                        lp_uc,
                        lp_mc,
                        lp_local,
                        lp_region,
                        lp_local_bytes,
                    ],
                )
            }
            None => {
                if a.out.dtype() == a.table.dtype() {
                    BuiltinEmbedding.launch(EmbeddingArgs {
                        ids: a.ids,
                        table: a.table,
                        first: a.first,
                        out: a.out,
                    })?;
                } else {
                    use layers::ops::TensorExt;
                    let mut tmp = Tensor::temporary(&[tokens, hidden], a.table.dtype());
                    BuiltinEmbedding.launch(EmbeddingArgs {
                        ids: a.ids,
                        table: a.table,
                        first: a.first,
                        out: &mut tmp,
                    })?;
                    let cast = tmp.to_dtype(a.out.dtype())?;
                    copy(&cast, a.out)?;
                }
                BuiltinAllReduce.launch(AllReduceArgs {
                    axis: a.axis,
                    x: a.out,
                })
            }
        }
    }
}

struct BuiltinAllReduce;
impl Kernel<AllReduce> for BuiltinAllReduce {
    fn launch(&self, a: AllReduceArgs<'_>) -> Result<()> {
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("all_reduce: unknown axis {}", a.axis)))?;
        let count: usize = a.x.shape().iter().product();
        if count == 0 {
            return Ok(());
        }
        // The multimem kernel reduces 16-byte vectors: whole ones of BF16 or FP32 elements.
        let dtype_code = match a.x.dtype() {
            DType::Bf16 if count.is_multiple_of(8) => {
                Some(crate::triton::native_dtype_code(DType::Bf16))
            }
            DType::F32 if count.is_multiple_of(4) => {
                Some(crate::triton::native_dtype_code(DType::F32))
            }
            _ => None,
        };
        let buffer = ALL_REDUCE_BUFFER.reserve_if_multicast(axis)?;
        let bt_buffer = if buffer.is_some() {
            ALL_REDUCE_BT_BUFFER.reserve_with(axis, collective::Fill::Bits16(0x8000))?
        } else {
            None
        };
        match buffer.filter(|_| dtype_code.is_some()) {
            Some(mut buffer) => {
                let program = compute::module(ALL_REDUCE_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                match bt_buffer {
                    Some(mut bt) => {
                        let (bt_region, bt_local) = (bt.unicast.len(), bt.local.len());
                        collective::launch(
                            axis,
                            &program,
                            Grid::linear(1),
                            &mut [
                                Arg::Write(a.x),
                                Arg::Write(&mut buffer.unicast),
                                Arg::Write(&mut buffer.multicast),
                                Arg::Write(&mut buffer.local),
                                Arg::from(region),
                                Arg::from(local),
                                Arg::from(buffer.rank),
                                Arg::from(buffer.ranks),
                                Arg::from(count),
                                Arg::from(dtype_code.unwrap_or(0)),
                                Arg::Write(&mut bt.unicast),
                                Arg::Write(&mut bt.multicast),
                                Arg::Write(&mut bt.peers),
                                Arg::Write(&mut bt.local),
                                Arg::from(bt_region),
                                Arg::from(bt_local),
                            ],
                        )
                    }
                    None => collective::launch(
                        axis,
                        &program,
                        Grid::linear(1),
                        &mut [
                            Arg::Write(a.x),
                            Arg::Write(&mut buffer.unicast),
                            Arg::Write(&mut buffer.multicast),
                            Arg::Write(&mut buffer.local),
                            Arg::from(region),
                            Arg::from(local),
                            Arg::from(buffer.rank),
                            Arg::from(buffer.ranks),
                            Arg::from(count),
                            Arg::from(dtype_code.unwrap_or(0)),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                        ],
                    ),
                }
            }
            None => collective::all_reduce(axis, a.x),
        }
    }
}

/// `all_reduce_add_rms_norm` (`norm/all_reduce_add_rms_norm.cu`): the sum over the axis's ranks
/// reduced inside the residual add and the norm, through the module's symmetric buffer, when the
/// axis has symmetric buffers and the operands are the kernel's (BF16 rows of a multiple of 8
/// features, at most 8192); otherwise the axis's all-reduce, then `add_rms_norm`. The choice
/// reads the axis's capability, which the communicator fixed when it was created, and the
/// operands' extents and types, so a profile and a launch of the same step choose alike; the
/// buffer is reserved on every call, whatever its operands.
struct BuiltinAllReduceAddRmsNorm;
impl Kernel<AllReduceAddRmsNorm> for BuiltinAllReduceAddRmsNorm {
    fn launch(&self, a: AllReduceAddRmsNormArgs<'_>) -> Result<()> {
        const MAX_HIDDEN: usize = 8192;

        let axis = Axis::of(a.axis as u32).ok_or_else(|| {
            Error::new(format!("all_reduce_add_rms_norm: unknown axis {}", a.axis))
        })?;
        let skip_publish = !a.x.is_bound();
        let rows = a.residual.len();
        let hidden = a.residual.width();
        let bf16 = (skip_publish || a.x.dtype() == DType::Bf16)
            && a.residual.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16;
        let fits = bf16 && hidden > 0 && hidden <= MAX_HIDDEN && hidden.is_multiple_of(8);

        let buffer = ALL_REDUCE_ADD_RMS_NORM_BUFFER.reserve_if_multicast(axis)?;
        let bt_buffer = if buffer
            .as_ref()
            .is_some_and(|b| matches!(b.ranks, 2 | 4 | 8))
        {
            ALL_REDUCE_ADD_RMS_NORM_BT_BUFFER
                .reserve_with(axis, collective::Fill::Bits16(0x8000))?
        } else {
            None
        };
        match buffer.filter(|_| fits) {
            Some(mut buffer) => {
                let program = compute::module(ALL_REDUCE_ADD_RMS_NORM_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                let x_arg = if skip_publish {
                    Arg::from(0)
                } else {
                    Arg::Read(a.x)
                };
                let mut bt_buffer = bt_buffer;
                let (bt_uc, bt_mc, bt_peers, bt_local, bt_region, bt_local_bytes) =
                    match bt_buffer.as_mut() {
                        Some(bt) => {
                            let (bt_r, bt_l) = (bt.unicast.len(), bt.local.len());
                            (
                                Arg::Write(&mut bt.unicast),
                                Arg::Write(&mut bt.multicast),
                                Arg::Write(&mut bt.peers),
                                Arg::Write(&mut bt.local),
                                Arg::from(bt_r),
                                Arg::from(bt_l),
                            )
                        }
                        None => (
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                        ),
                    };
                collective::launch(
                    axis,
                    &program,
                    Grid::linear(1),
                    &mut [
                        x_arg,
                        Arg::Write(a.residual),
                        Arg::Read(a.weight),
                        Arg::Write(a.out),
                        Arg::Write(&mut buffer.unicast),
                        Arg::Write(&mut buffer.multicast),
                        Arg::Write(&mut buffer.local),
                        Arg::from(region),
                        Arg::from(local),
                        Arg::from(buffer.rank),
                        Arg::from(buffer.ranks),
                        Arg::from(rows),
                        Arg::from(hidden),
                        Arg::from(a.eps),
                        Arg::from(usize::from(a.centred)),
                        Arg::from(usize::from(skip_publish)),
                        bt_uc,
                        bt_mc,
                        bt_peers,
                        bt_local,
                        bt_region,
                        bt_local_bytes,
                    ],
                )
            }
            None => {
                if skip_publish {
                    return Err(Error::new(
                        "all_reduce_add_rms_norm: skip_publish requires the symmetric Lamport path",
                    ));
                }
                collective::all_reduce(axis, a.x)?;
                BuiltinAddRmsNorm.launch(AddRmsNormArgs {
                    x: a.x,
                    residual: a.residual,
                    weight: a.weight,
                    eps: a.eps,
                    centred: a.centred,
                    out: a.out,
                })
            }
        }
    }
}

/// `all_gather_rms_norm` (`norm/all_gather_rms_norm.cu`): gathers each rank's `[rows, block]`
/// BF16 column shard over NVSwitch multicast directly into `[rows, ranks * block]` and applies
/// RMSNorm in one PDL kernel, sharing `ALL_REDUCE_ADD_RMS_NORM_BUFFER`'s 24 MiB two-shot window
/// and barrier state (zero extra GPU memory). Falls back to `collective::all_gather`, transpose,
/// contiguous copy, and `BuiltinRmsNorm` when symmetric multicast is unavailable or operands do
/// not fit.
struct BuiltinAllGatherRmsNorm;
impl Kernel<AllGatherRmsNorm> for BuiltinAllGatherRmsNorm {
    fn launch(&self, a: AllGatherRmsNormArgs<'_>) -> Result<()> {
        const MAX_HIDDEN: usize = 8192;

        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("all_gather_rms_norm: unknown axis {}", a.axis)))?;
        let rows = a.x.len();
        if rows == 0 {
            return Ok(());
        }
        let block = a.x.width();
        let hidden = a.out.width();
        let ranks = if block > 0 && hidden.is_multiple_of(block) {
            hidden / block
        } else {
            return Err(Error::new(format!(
                "all_gather_rms_norm: out width {hidden} is not a multiple of block {block}"
            )));
        };
        let fits = a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
            && block > 0
            && block.is_multiple_of(8)
            && hidden <= MAX_HIDDEN
            && a.x.shape() == [rows, block]
            && a.x.strides() == [block, 1]
            && a.out.shape() == [rows, hidden]
            && a.out.strides() == [hidden, 1]
            && a.weight.shape() == [hidden]
            && a.weight.strides() == [1];

        let buffer = ALL_REDUCE_ADD_RMS_NORM_BUFFER.reserve_if_multicast(axis)?;
        match buffer.filter(|b| fits && b.ranks == ranks as u64) {
            Some(mut buffer) => {
                let mut lamport = COLLECTIVE_LAMPORT_BUFFER
                    .reserve_with(axis, collective::Fill::Bits16(0x8000))?;
                let program = compute::module(ALL_GATHER_RMS_NORM_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                let (lp_uc, lp_mc, lp_local, lp_region, lp_local_bytes) = match lamport.as_mut() {
                    Some(lp) => {
                        let (r, l) = (lp.unicast.len(), lp.local.len());
                        (
                            Arg::Write(&mut lp.unicast),
                            Arg::Write(&mut lp.multicast),
                            Arg::Write(&mut lp.local),
                            Arg::from(r),
                            Arg::from(l),
                        )
                    }
                    None => (
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                        Arg::from(0),
                    ),
                };
                collective::launch(
                    axis,
                    &program,
                    Grid::linear(1),
                    &mut [
                        Arg::Read(a.x),
                        Arg::Read(a.weight),
                        Arg::Write(a.out),
                        Arg::Write(&mut buffer.unicast),
                        Arg::Write(&mut buffer.multicast),
                        Arg::Write(&mut buffer.local),
                        Arg::from(region),
                        Arg::from(local),
                        Arg::from(buffer.rank),
                        Arg::from(buffer.ranks),
                        Arg::from(rows),
                        Arg::from(block),
                        Arg::from(a.eps),
                        Arg::from(usize::from(a.centred)),
                        lp_uc,
                        lp_mc,
                        lp_local,
                        lp_region,
                        lp_local_bytes,
                    ],
                )
            }
            None => {
                use layers::ops::TensorExt;
                let mut gathered = Tensor::temporary(&[ranks * rows, block], a.x.dtype());
                collective::all_gather(axis, a.x, &mut gathered)?;
                let projected = gathered
                    .reshape(&[ranks, rows, block])?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape(&[rows, hidden])?;
                drop(gathered);
                BuiltinRmsNorm.launch(RmsNormArgs {
                    x: &projected,
                    weight: a.weight,
                    eps: a.eps,
                    centred: a.centred,
                    out: a.out,
                })
            }
        }
    }
}

/// `all_reduce_gated_residual_norm` (`norm/all_reduce_gated_residual_norm.cu`): reduces the
/// partial sublayer output (and optional shared-expert partial packed as `[branch; shared]`)
/// inside the gated FP32 residual update and next-sublayer RMSNorm over NVSwitch multicast when
/// the axis carries symmetric buffers and operands fit (`BF16` partial/next, `F32` residual and
/// weights, contiguous rows of a multiple of 8 features up to 8192); otherwise reduces `partial`
/// once via `collective::all_reduce` and launches `BuiltinGatedResidualNorm`.
struct BuiltinAllReduceGatedResidualNorm;
impl Kernel<AllReduceGatedResidualNorm> for BuiltinAllReduceGatedResidualNorm {
    fn launch(&self, a: AllReduceGatedResidualNormArgs<'_>) -> Result<()> {
        const MAX_HIDDEN: usize = 8192;

        let axis = Axis::of(a.axis as u32).ok_or_else(|| {
            Error::new(format!(
                "all_reduce_gated_residual_norm: unknown axis {}",
                a.axis
            ))
        })?;
        let rows = a.residual.len();
        if rows == 0 {
            return Ok(());
        }
        let hidden = a.residual.width();
        let has_shared = a.shared_weight.is_bound();
        let expected_partial_rows = if has_shared { 2 * rows } else { rows };
        if a.partial.len() != expected_partial_rows || a.partial.width() != hidden {
            return Err(Error::new(format!(
                "all_reduce_gated_residual_norm: expected partial [{expected_partial_rows}, {hidden}], got {:?}",
                a.partial.shape()
            )));
        }
        let contig_row = |t: &Tensor, expected_rows: usize| {
            t.shape() == [expected_rows, hidden] && t.strides() == [hidden, 1]
        };
        let captured_fits = match a.captured.as_deref() {
            None => true,
            Some(cap) => {
                cap.dtype() == DType::Bf16
                    && cap.shape() == [rows, hidden]
                    && cap.strides().get(1) == Some(&1)
                    && (rows <= 1
                        || (cap.strides()[0] >= hidden && cap.strides()[0].is_multiple_of(8)))
            }
        };
        let fits = hidden > 0
            && hidden <= MAX_HIDDEN
            && hidden.is_multiple_of(8)
            && a.partial.dtype() == DType::Bf16
            && a.next.dtype() == DType::Bf16
            && a.residual.dtype() == DType::F32
            && a.post_weight.dtype() == DType::F32
            && a.gate.dtype() == DType::F32
            && a.next_weight.dtype() == DType::F32
            && (!has_shared || a.shared_weight.dtype() == DType::F32)
            && contig_row(a.partial, expected_partial_rows)
            && contig_row(a.residual, rows)
            && contig_row(a.next, rows)
            && a.post_weight.strides() == [1]
            && a.gate.strides() == [1]
            && a.next_weight.strides() == [1]
            && (!has_shared || a.shared_weight.strides() == [1])
            && captured_fits;

        let buffer = ALL_REDUCE_GATED_RESIDUAL_NORM_BUFFER.reserve_if_multicast(axis)?;
        let bt_buffer = if buffer
            .as_ref()
            .is_some_and(|b| matches!(b.ranks, 2 | 4 | 8))
        {
            ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER
                .reserve_with(axis, collective::Fill::Bits16(0x8000))?
        } else {
            None
        };
        match buffer.filter(|_| fits) {
            Some(mut buffer) => {
                let program = compute::module(ALL_REDUCE_GATED_RESIDUAL_NORM_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                let shared_w = if has_shared {
                    Arg::Read(a.shared_weight)
                } else {
                    Arg::from(0)
                };
                let captured_stride = a.captured.as_deref().map_or(0, |cap| cap.strides()[0]);
                let captured_arg = match a.captured {
                    Some(cap) => Arg::Write(cap),
                    None => Arg::from(0),
                };
                let mut bt_buffer = bt_buffer;
                let (bt_uc, bt_mc, bt_peers, bt_local, bt_region, bt_local_bytes) =
                    match bt_buffer.as_mut() {
                        Some(bt) => {
                            let (bt_r, bt_l) = (bt.unicast.len(), bt.local.len());
                            (
                                Arg::Write(&mut bt.unicast),
                                Arg::Write(&mut bt.multicast),
                                Arg::Write(&mut bt.peers),
                                Arg::Write(&mut bt.local),
                                Arg::from(bt_r),
                                Arg::from(bt_l),
                            )
                        }
                        None => (
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                            Arg::from(0),
                        ),
                    };
                collective::launch(
                    axis,
                    &program,
                    Grid::linear(1),
                    &mut [
                        Arg::Read(a.partial),
                        shared_w,
                        Arg::Read(a.post_weight),
                        Arg::Read(a.gate),
                        Arg::Write(a.residual),
                        Arg::Read(a.next_weight),
                        Arg::Write(a.next),
                        Arg::Write(&mut buffer.unicast),
                        Arg::Write(&mut buffer.multicast),
                        Arg::Write(&mut buffer.local),
                        Arg::from(region),
                        Arg::from(local),
                        Arg::from(buffer.rank),
                        Arg::from(buffer.ranks),
                        Arg::from(rows),
                        Arg::from(hidden),
                        Arg::from(a.eps),
                        Arg::from(usize::from(has_shared)),
                        captured_arg,
                        Arg::from(captured_stride),
                        bt_uc,
                        bt_mc,
                        bt_peers,
                        bt_local,
                        bt_region,
                        bt_local_bytes,
                        Arg::from(a.skip_publish),
                    ],
                )
            }
            None => {
                if a.skip_publish != 0 {
                    return Err(Error::new(format!(
                        "all_reduce_gated_residual_norm: skip_publish={} requires an eligible multicast symmetric buffer",
                        a.skip_publish
                    )));
                }
                collective::all_reduce(axis, a.partial)?;
                let unbound = Tensor::unbound();
                if has_shared {
                    let branch = a.partial.narrow(0, 0, rows)?;
                    let shared = a.partial.narrow(0, rows, rows)?;
                    BuiltinGatedResidualNorm.launch(GatedResidualNormArgs {
                        branch: &branch,
                        shared: &shared,
                        shared_weight: a.shared_weight,
                        post_weight: a.post_weight,
                        gate: a.gate,
                        residual: a.residual,
                        next_weight: a.next_weight,
                        eps: a.eps,
                        next: a.next,
                    })?;
                } else {
                    BuiltinGatedResidualNorm.launch(GatedResidualNormArgs {
                        branch: a.partial,
                        shared: &unbound,
                        shared_weight: &unbound,
                        post_weight: a.post_weight,
                        gate: a.gate,
                        residual: a.residual,
                        next_weight: a.next_weight,
                        eps: a.eps,
                        next: a.next,
                    })?;
                }
                if let Some(cap) = a.captured {
                    use layers::ops::TensorExt;
                    let cast = a.residual.to_dtype(cap.dtype())?;
                    copy(&cast, cap)?;
                }
                Ok(())
            }
        }
    }
}

struct BuiltinSiluAndMul;
impl Kernel<SiluAndMul> for BuiltinSiluAndMul {
    fn launch(&self, a: SiluAndMulArgs<'_>) -> Result<()> {
        launch_act_and_mul(a.gate, a.up, a.out, "silu", false)
    }
}

/// Computes inverse RoPE frequencies `1 / theta^(2*i / axis_dim)` repeated over `axes`
/// (`[axes * (dim / axes / 2)]` FP32 on device).
fn rope_inv_freq(dim: usize, theta: f32, axes: usize) -> Result<Tensor> {
    let axes = axes.max(1);
    let axis_dim = dim / axes;
    let pairs_per_axis = axis_dim / 2;
    let mut values = Vec::with_capacity(pairs_per_axis * axes);
    let theta = f64::from(theta);
    let denom = axis_dim as f64;
    for _ in 0..axes {
        for i in 0..pairs_per_axis {
            let exp = (2 * i) as f64 / denom;
            values.push((1.0 / theta.powf(exp)) as f32);
        }
    }
    let host = Tensor::host(&values, &[values.len()])?;
    let device = Tensor::new(&[values.len()], DType::F32);
    base::copy(device.handle(), host.handle())?;
    Ok(device)
}

struct BuiltinInvFreq;
impl Kernel<InvFreq> for BuiltinInvFreq {
    fn launch(&self, a: InvFreqArgs<'_>) -> Result<()> {
        *a.out = rope_inv_freq(a.dim, a.theta, a.axes.max(1))?;
        Ok(())
    }
}

struct BuiltinRotary;
impl Kernel<Rotary> for BuiltinRotary {
    fn launch(&self, a: RotaryArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;
        let tokens = a.positions.len();
        let pairs = a.inv_freq.len();
        let total = tokens * pairs;
        if total == 0 {
            return Ok(());
        }
        let cuda_kernel = match a.positions.dtype() {
            DType::I32 => Some("hlse_rotary_1d_f32_i32"),
            DType::I64 => Some("hlse_rotary_1d_f32_i64"),
            DType::U32 => Some("hlse_rotary_1d_f32_u32"),
            _ => None,
        };
        if let Some(kernel) = cuda_kernel
            && a.inv_freq.dtype() == DType::F32
            && a.cos.dtype() == DType::F32
            && a.sin.dtype() == DType::F32
            && row_major(&a.positions.shape(), &a.positions.strides())
            && row_major(&a.inv_freq.shape(), &a.inv_freq.strides())
            && row_major(&a.cos.shape(), &a.cos.strides())
            && row_major(&a.sin.shape(), &a.sin.strides())
            && capability_at_least(9, 0)
        {
            let program = compute::module(ROTARY_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(total.div_ceil(128)),
                &mut [
                    Arg::Read(a.positions),
                    Arg::Read(a.inv_freq),
                    Arg::Write(a.cos),
                    Arg::Write(a.sin),
                    Arg::from(total as i64),
                    Arg::from(pairs as i32),
                    Arg::from(1.0_f32),
                ],
            );
        }
        let constants: [Constant; 14] = [
            ("positions", ptr_unaligned(a.positions.dtype())),
            ("frequencies", ptr_unaligned(a.inv_freq.dtype())),
            ("cosine", ptr_unaligned(a.cos.dtype())),
            ("sine", ptr_unaligned(a.sin.dtype())),
            ("total", U64_ARG),
            ("columns", U32_ARG),
            ("scale", F32_ARG),
            ("AXES", Value::Integer(1)),
            ("HALVES", Value::List(vec![0])),
            ("CUTS", Value::List(vec![0])),
            ("INTERLEAVED", Value::Bool(false)),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(ROTARY_FACTORS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(total.div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.positions),
                Arg::Read(a.inv_freq),
                Arg::Write(a.cos),
                Arg::Write(a.sin),
                Arg::from(total),
                Arg::from(pairs),
                Arg::from(1.0),
            ],
        )
    }
}

/// In-place per-head Q/K RMS normalization and RoPE launcher (`qk_norm_rope.py`).
///
/// Serves both weighted (`weights = Some((q_weight, k_weight))`) and unweighted
/// (`weights = None`) invocations of [`BuiltinQkNormRope`] as well as fused attention kernels.
pub(crate) fn launch_qk_norm_rope(
    operator: &str,
    (query, key): (Option<&mut Tensor>, &mut Tensor),
    weights: Option<(&Tensor, &Tensor)>,
    (cos, sin): (&Tensor, &Tensor),
    eps: f32,
    (centred, interleaved, pdl): (bool, bool, bool),
) -> Result<()> {
    const QK_NORM_ROWS: usize = 16;
    let k_shape = key.shape();
    if k_shape.len() != 3 {
        return Err(Error::new(format!(
            "{operator} expects 3D [tokens, heads, head_dim] key, got {k_shape:?}"
        )));
    }
    let (tokens, k_heads, head_dim) = (k_shape[0], k_shape[1], k_shape[2]);
    let k_strides = key.strides();
    if k_strides[2] != 1 || (k_heads > 1 && k_strides[1] != head_dim) {
        return Err(Error::new(format!(
            "{operator}: key must be contiguous within each token's heads, got strides {k_strides:?}"
        )));
    }
    let k_token_stride = k_strides[0];
    let k_dtype = key.dtype();
    let affine = weights.is_some();
    let k_weight_dtype = match weights {
        Some((_, kw)) => {
            if !kw.is_bound() {
                return Err(Error::new(format!("{operator}: key_weight must be bound")));
            }
            kw.dtype()
        }
        None => k_dtype,
    };

    let (q_heads, q_token_stride, q_dtype, q_weight_dtype) = match query.as_deref() {
        Some(q) => {
            let q_shape = q.shape();
            if q_shape.len() != 3 || q_shape[0] != tokens || q_shape[2] != head_dim {
                return Err(Error::new(format!(
                    "{operator} expects 3D [{tokens}, q_heads, {head_dim}] query, got {q_shape:?}"
                )));
            }
            let q_heads = q_shape[1];
            let q_strides = q.strides();
            if q_strides[2] != 1 || (q_heads > 1 && q_strides[1] != head_dim) {
                return Err(Error::new(format!(
                    "{operator}: query must be contiguous within each token's heads, got strides {q_strides:?}"
                )));
            }
            let qw_dtype = match weights {
                Some((qw, _)) => {
                    if !qw.is_bound() {
                        return Err(Error::new(format!(
                            "{operator}: query_weight must be bound when query is present"
                        )));
                    }
                    qw.dtype()
                }
                None => q.dtype(),
            };
            (q_heads, q_strides[0], q.dtype(), qw_dtype)
        }
        None => (0, 0, k_dtype, k_weight_dtype),
    };
    if cos.is_bound() != sin.is_bound() {
        return Err(Error::new(format!(
            "{operator}: the cosine and sine factors are bound together or not at all"
        )));
    }
    if tokens == 0 {
        return Ok(());
    }
    let programs =
        (tokens * q_heads).div_ceil(QK_NORM_ROWS) + (tokens * k_heads).div_ceil(QK_NORM_ROWS);
    let has_query = query.is_some();

    // A call without factors (NoPE) normalizes and turns nothing: its own program, which
    // has no factor ports.
    if !cos.is_bound() {
        let Some((q_weight, k_weight)) = weights else {
            return Err(Error::new(format!(
                "{operator}: unweighted NoPE normalization is not supported"
            )));
        };
        let constants: [Constant; 15] = [
            ("query_ptr", ptr_unaligned(q_dtype)),
            ("key_ptr", ptr_unaligned(k_dtype)),
            ("q_weight_ptr", ptr_unaligned(q_weight_dtype)),
            ("k_weight_ptr", ptr_unaligned(k_weight_dtype)),
            ("tokens", I64_ARG),
            ("q_token_stride", I64_ARG),
            ("k_token_stride", I64_ARG),
            ("epsilon", F32_ARG),
            ("Q_HEADS", Value::from(q_heads)),
            ("K_HEADS", Value::from(k_heads)),
            ("DIM", Value::from(head_dim)),
            ("ROWS", Value::from(QK_NORM_ROWS)),
            ("CENTRED", Value::Bool(centred)),
            ("PDL", Value::Bool(pdl)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(QK_NORM_SOURCE, &constants)?;
        return compute::launch(
            &program,
            Grid::linear(programs),
            &mut [
                match query {
                    Some(q) => Arg::Write(q),
                    None => Arg::from(0),
                },
                Arg::Write(key),
                if has_query {
                    Arg::Read(q_weight)
                } else {
                    Arg::from(0)
                },
                Arg::Read(k_weight),
                Arg::from(tokens),
                Arg::from(q_token_stride),
                Arg::from(k_token_stride),
                Arg::from(eps),
            ],
        );
    }

    let pairs = cos.width();
    let rotated = 2 * pairs;
    if rotated == 0 || rotated > head_dim {
        return Err(Error::new(format!(
            "{operator}: rotated width {rotated} does not fit head_dim {head_dim}"
        )));
    }
    let narrowed = rotated != head_dim;

    let mut constants: Vec<Constant> = vec![
        ("query_ptr", ptr_unaligned(q_dtype)),
        ("key_ptr", ptr_unaligned(k_dtype)),
        ("q_weight_ptr", ptr_unaligned(q_weight_dtype)),
        ("k_weight_ptr", ptr_unaligned(k_weight_dtype)),
        ("cosine_ptr", ptr_unaligned(cos.dtype())),
        ("sine_ptr", ptr_unaligned(sin.dtype())),
        ("tokens", I64_ARG),
        ("q_token_stride", I64_ARG),
        ("k_token_stride", I64_ARG),
        ("epsilon", F32_ARG),
    ];
    if narrowed {
        constants.push(("rotated", U32_ARG));
    }
    constants.extend([
        ("Q_HEADS", Value::from(q_heads)),
        ("K_HEADS", Value::from(k_heads)),
        ("DIM", Value::from(head_dim)),
        ("ROTATED", Value::from(rotated)),
        ("PAIRS", Value::from((rotated / 2).next_power_of_two())),
        ("ROWS", Value::from(QK_NORM_ROWS)),
        ("INTERLEAVED", Value::Bool(interleaved)),
        ("AFFINE", Value::Bool(affine)),
        ("CENTRED", Value::Bool(centred)),
        ("PDL", Value::Bool(pdl)),
        ("num_warps", Value::Integer(4)),
    ]);
    let source = if narrowed {
        QK_NORM_ROPE_NARROWED_SOURCE
    } else {
        QK_NORM_ROPE_SOURCE
    };
    let program = compute::module(source, &constants)?;
    let (qw_arg, kw_arg) = match weights {
        Some((qw, kw)) => (
            if has_query {
                Arg::Read(qw)
            } else {
                Arg::from(0)
            },
            Arg::Read(kw),
        ),
        None => (Arg::from(0), Arg::from(0)),
    };
    let mut arguments = vec![
        match query {
            Some(q) => Arg::Write(q),
            None => Arg::from(0),
        },
        Arg::Write(key),
        qw_arg,
        kw_arg,
        Arg::Read(cos),
        Arg::Read(sin),
        Arg::from(tokens),
        Arg::from(q_token_stride),
        Arg::from(k_token_stride),
        Arg::from(eps),
    ];
    if narrowed {
        arguments.push(Arg::from(rotated));
    }
    compute::launch(&program, Grid::linear(programs), &mut arguments)
}

struct BuiltinQkNormRope;
impl Kernel<QkNormRope> for BuiltinQkNormRope {
    fn launch(&self, a: QkNormRopeArgs<'_>) -> Result<()> {
        let weights = if a.key_weight.is_bound() {
            Some((a.query_weight, a.key_weight))
        } else if a.query_weight.is_bound() {
            return Err(Error::new(
                "qk_norm_rope: query_weight cannot be bound without key_weight",
            ));
        } else {
            None
        };
        let pdl = weights.is_some();
        launch_qk_norm_rope(
            "qk_norm_rope",
            (a.query, a.key),
            weights,
            (a.cos, a.sin),
            a.eps,
            (a.centred, a.interleaved, pdl),
        )
    }
}

struct BuiltinVocabUnpad;
impl Kernel<VocabUnpad> for BuiltinVocabUnpad {
    fn launch(&self, a: VocabUnpadArgs<'_>) -> Result<()> {
        let num_rows = a.projected.len();
        let padded = a.projected.width();
        if num_rows == 0 || a.vocabulary == 0 || a.ranks == 0 {
            return Ok(());
        }
        let (kernel, tile_elems) = match (a.projected.dtype(), a.out.dtype()) {
            (DType::Bf16, DType::F32) => ("hlse_vocab_unpad_bf16_to_f32", 256 * 16),
            (DType::F16, DType::F32) => ("hlse_vocab_unpad_f16_to_f32", 256 * 16),
            (DType::F32, DType::F32) => ("hlse_vocab_unpad_f32_to_f32", 256 * 8),
            (DType::Bf16, DType::Bf16) => ("hlse_vocab_unpad_bf16_to_bf16", 256 * 16),
            (DType::F16, DType::F16) => ("hlse_vocab_unpad_f16_to_f16", 256 * 16),
            (DType::F32, DType::Bf16) => ("hlse_vocab_unpad_f32_to_bf16", 256 * 8),
            (DType::F32, DType::F16) => ("hlse_vocab_unpad_f32_to_f16", 256 * 8),
            (DType::Bf16, DType::F16) => ("hlse_vocab_unpad_bf16_to_f16", 256 * 16),
            (DType::F16, DType::Bf16) => ("hlse_vocab_unpad_f16_to_bf16", 256 * 16),
            (src, dst) => {
                return Err(Error::new(format!(
                    "vocab_unpad: unsupported conversion {src:?} -> {dst:?}"
                )));
            }
        };
        let shard = a.vocabulary.div_ceil(a.ranks);
        let tiles_per_shard = shard.div_ceil(tile_elems);
        let program = compute::module(VOCAB_UNPAD_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
        compute::launch(
            &program,
            Grid::new([num_rows * tiles_per_shard, a.ranks, 1]),
            &mut [
                Arg::Read(a.projected),
                Arg::Write(a.out),
                Arg::from(num_rows),
                Arg::from(padded as i32),
                Arg::from(a.vocabulary as i32),
                Arg::from(a.ranks as i32),
                Arg::from(tiles_per_shard as i32),
            ],
        )
    }
}

struct BuiltinContiguous;
impl Kernel<Contiguous> for BuiltinContiguous {
    fn launch(&self, a: ContiguousArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        copy(a.x, &mut out)?;
        *a.out = out;
        Ok(())
    }
}

pub(crate) struct BuiltinActAndMul;
impl Kernel<ActAndMul> for BuiltinActAndMul {
    fn launch(&self, a: ActAndMulArgs<'_>) -> Result<()> {
        let shape = a.gate.shape();
        let mut out = Tensor::temporary(&shape, a.gate.dtype());
        let name = activation_name(a.activation)?;
        launch_act_and_mul(a.gate, a.value, &mut out, name, a.stepwise != 0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinGatedRmsNorm;
impl Kernel<GatedRmsNorm> for BuiltinGatedRmsNorm {
    fn launch(&self, a: GatedRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let gate_shape = a.gate.shape();
        let (heads, gate_token_stride, gate_ptr) = if shape.len() == 3
            && gate_shape.len() == 2
            && gate_shape[0] == shape[0]
            && gate_shape[1] == shape[1] * columns
        {
            (shape[1], row_stride(a.gate), ptr_unaligned(a.gate.dtype()))
        } else {
            (1, columns, ptr(a.gate.dtype()))
        };
        let tile = row_tile(columns);
        let constants: [Constant; 12] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("gate_ptr", gate_ptr),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("heads", U32_ARG),
            ("gate_token_stride", I64_ARG),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("SIGMOID", Value::Bool(a.sigmoid)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(GATED_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.gate),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(heads),
                Arg::from(gate_token_stride),
                Arg::from(a.eps),
            ],
        )
    }
}

struct BuiltinLocalArgmax;
impl Kernel<LocalArgmax> for BuiltinLocalArgmax {
    fn launch(&self, a: LocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_best.len();
        if rows == 0 {
            return Ok(());
        }
        let kernel = match a.local_logits.dtype() {
            DType::Bf16 => "hlse_local_argmax_bf16",
            DType::F16 => "hlse_local_argmax_fp16",
            DType::F32 => "hlse_local_argmax_fp32",
            other => {
                return Err(Error::new(format!(
                    "local_argmax supports bf16/f16/f32 logits, got {}",
                    other.name()
                )));
            }
        };
        let shard_stride = a.local_logits.width();
        let program =
            compute::module(LOCAL_ARGMAX_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
        compute::launch(
            &program,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.local_logits),
                Arg::Write(a.out_best),
                Arg::from(shard_stride),
                Arg::from(a.valid_cols),
                Arg::from(a.rank_base),
            ],
        )
    }
}

struct BuiltinReduceArgmax;
impl Kernel<ReduceArgmax> for BuiltinReduceArgmax {
    fn launch(&self, a: ReduceArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let program = compute::module(
            LOCAL_ARGMAX_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_reduce_argmax"))],
        )?;
        compute::launch(
            &program,
            Grid::linear(rows.div_ceil(32)),
            &mut [
                Arg::Read(a.all_best),
                Arg::Write(a.out_tok),
                Arg::from(rows),
                Arg::from(a.ranks),
                Arg::from(a.vocab),
            ],
        )
    }
}

struct BuiltinAllReduceArgmax;
impl Kernel<AllReduceArgmax> for BuiltinAllReduceArgmax {
    fn launch(&self, a: AllReduceArgmaxArgs<'_>) -> Result<()> {
        const MAX_MULTICAST_ROWS: usize = 65_536;
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("all_reduce_argmax: unknown axis {}", a.axis)))?;
        let dtype_code = match a.local_logits.dtype() {
            dtype @ (DType::Bf16 | DType::F16 | DType::F32 | DType::I32) => {
                Some(crate::triton::native_dtype_code(dtype))
            }
            _ => None,
        };
        let pairs_input = a.local_logits.dtype() == DType::I32;
        // The buffer is reserved whenever the device could launch the kernel, whatever the
        // call's rows and logits, so every forward of the model reserves alike.
        let buffer = ALL_REDUCE_ARGMAX_BUFFER.reserve_if_multicast(axis)?;
        let fits = dtype_code.is_some()
            && rows <= MAX_MULTICAST_ROWS
            && (!pairs_input || a.local_logits.width() == 2);

        if let Some(mut buffer) = buffer.filter(|_| fits) {
            let program = compute::module(ALL_REDUCE_ARGMAX_SOURCE, &[])?;
            let (region, local) = (buffer.unicast.len(), buffer.local.len());
            let shard_stride = a.local_logits.width();
            return collective::launch(
                axis,
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.local_logits),
                    Arg::Write(a.out_tok),
                    Arg::Write(&mut buffer.unicast),
                    Arg::Write(&mut buffer.multicast),
                    Arg::Write(&mut buffer.local),
                    Arg::from(region),
                    Arg::from(local),
                    Arg::from(buffer.rank),
                    Arg::from(buffer.ranks),
                    Arg::from(rows),
                    Arg::from(shard_stride),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                    Arg::from(dtype_code.unwrap_or(0)),
                ],
            );
        }

        let ranks = a.ranks;
        if pairs_input {
            if ranks <= 1 {
                return BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                    all_best: a.local_logits,
                    out_tok: a.out_tok,
                    ranks: 1,
                    vocab: a.vocab,
                });
            }
            let mut all_best = Tensor::temporary(&[rows, 2 * ranks], DType::I32);
            collective::all_gather(axis, a.local_logits, &mut all_best)?;
            return BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &all_best,
                out_tok: a.out_tok,
                ranks,
                vocab: a.vocab,
            });
        }

        let mut local_best = Tensor::temporary(&[rows, 2], DType::I32);
        BuiltinLocalArgmax.launch(LocalArgmaxArgs {
            local_logits: a.local_logits,
            out_best: &mut local_best,
            valid_cols: a.valid_cols,
            rank_base: a.rank_base,
        })?;
        if ranks <= 1 {
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: a.out_tok,
                ranks: 1,
                vocab: a.vocab,
            })
        } else {
            let mut all_best = Tensor::temporary(&[rows, 2 * ranks], DType::I32);
            collective::all_gather(axis, &local_best, &mut all_best)?;
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &all_best,
                out_tok: a.out_tok,
                ranks,
                vocab: a.vocab,
            })
        }
    }
}

struct BuiltinLmHeadArgmax;
impl Kernel<LmHeadArgmax> for BuiltinLmHeadArgmax {
    fn launch(&self, a: LmHeadArgmaxArgs<'_>) -> Result<()> {
        const MAX_FUSED_ROWS: usize = 8;
        const MAX_LOCAL_CTAS: usize = 1024;
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("lm_head_argmax: unknown axis {}", a.axis)))?;
        let hidden_shape = a.hidden.shape();
        let weight_shape = a.weight.shape();
        let hidden_size = a.hidden.width();

        // Reserve `ALL_REDUCE_ARGMAX_BUFFER` unconditionally on multicast-capable multi-rank
        // devices so every forward of the model reserves identically across batch sizes.
        let buffer = if a.ranks > 1 {
            ALL_REDUCE_ARGMAX_BUFFER.reserve_if_multicast(axis)?
        } else {
            None
        };

        let blackwell = compute::properties()?.capability >= (10, 0);
        let fits = blackwell
            && rows <= MAX_FUSED_ROWS
            && a.hidden.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && hidden_size >= 64
            && hidden_size.is_multiple_of(64)
            && a.valid_cols > 0
            && a.weight.width() == hidden_size
            && a.weight.len() >= a.valid_cols
            && row_major(&hidden_shape, &a.hidden.strides())
            && row_major(&weight_shape, &a.weight.strides());

        if fits && a.ranks == 1 {
            let program = compute::module(LM_HEAD_ARGMAX_SOURCE, &[])?;
            let mut cta_keys = Tensor::temporary(&[MAX_LOCAL_CTAS * rows * 8], DType::U8);
            return compute::launch(
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.weight),
                    Arg::Write(&mut cta_keys),
                    Arg::Write(a.out_tok),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(1usize),
                    Arg::from(rows),
                    Arg::from(hidden_size),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                ],
            );
        }

        if fits
            && matches!(a.ranks, 2 | 4 | 8)
            && let Some(mut buffer) = buffer
        {
            let program = compute::module(LM_HEAD_ARGMAX_SOURCE, &[])?;
            let (region, local) = (buffer.unicast.len(), buffer.local.len());
            return collective::launch(
                axis,
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.weight),
                    Arg::from(0usize),
                    Arg::Write(a.out_tok),
                    Arg::Write(&mut buffer.unicast),
                    Arg::Write(&mut buffer.multicast),
                    Arg::Write(&mut buffer.local),
                    Arg::from(region),
                    Arg::from(local),
                    Arg::from(buffer.rank),
                    Arg::from(buffer.ranks),
                    Arg::from(rows),
                    Arg::from(hidden_size),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                ],
            );
        }

        // Fallback: materialize local logits via standard GEMM and reduce via AllReduceArgmax /
        // LocalArgmax + ReduceArgmax.
        let mut local_logits = Tensor::temporary(&[rows, a.weight.len()], a.hidden.dtype());
        launch_gemm(
            a.hidden,
            a.weight,
            None,
            None,
            &mut local_logits,
            false,
            1.0,
        )?;
        if a.ranks <= 1 {
            let mut local_best = Tensor::temporary(&[rows, 2], DType::I32);
            BuiltinLocalArgmax.launch(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols: a.valid_cols,
                rank_base: a.rank_base,
            })?;
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: a.out_tok,
                ranks: 1,
                vocab: a.vocab,
            })
        } else {
            BuiltinAllReduceArgmax.launch(AllReduceArgmaxArgs {
                axis: a.axis,
                local_logits: &local_logits,
                out_tok: a.out_tok,
                valid_cols: a.valid_cols,
                rank_base: a.rank_base,
                ranks: a.ranks,
                vocab: a.vocab,
            })
        }
    }
}

pub(crate) fn register() {
    register::kernel::<Add>("", BuiltinAdd);
    register::kernel::<Cat>("", BuiltinCat);
    register::kernel::<Embedding>("", BuiltinEmbedding);
    register::kernel::<VocabEmbedding>("", BuiltinVocabEmbedding);
    register::kernel::<Gemm>("", BuiltinGemm);
    register::kernel::<Mxfp8Gemm>("", BuiltinMxfp8Gemm);
    register::kernel::<IndexSelect>("", BuiltinIndexSelect);
    register::kernel::<RmsNorm>("", BuiltinRmsNorm);
    register::kernel::<AddRmsNorm>("", BuiltinAddRmsNorm);
    register::kernel::<GatedResidualNorm>("", BuiltinGatedResidualNorm);
    register::kernel::<AllReduce>("", BuiltinAllReduce);
    register::kernel::<AllReduceAddRmsNorm>("", BuiltinAllReduceAddRmsNorm);
    register::kernel::<AllGatherRmsNorm>("", BuiltinAllGatherRmsNorm);
    register::kernel::<AllReduceGatedResidualNorm>("", BuiltinAllReduceGatedResidualNorm);
    register::kernel::<AllReduceArgmax>("", BuiltinAllReduceArgmax);
    register::kernel::<LmHeadArgmax>("", BuiltinLmHeadArgmax);
    register::kernel::<SiluAndMul>("", BuiltinSiluAndMul);
    register::kernel::<InvFreq>("", BuiltinInvFreq);
    register::kernel::<Rotary>("", BuiltinRotary);
    register::kernel::<QkNormRope>("", BuiltinQkNormRope);
    register::kernel::<VocabUnpad>("", BuiltinVocabUnpad);
    register::kernel::<LocalArgmax>("", BuiltinLocalArgmax);
    register::kernel::<ReduceArgmax>("", BuiltinReduceArgmax);
    register::kernel::<Contiguous>("", BuiltinContiguous);
    register::kernel::<ActAndMul>("", BuiltinActAndMul);
    register::kernel::<GatedRmsNorm>("", BuiltinGatedRmsNorm);
}
