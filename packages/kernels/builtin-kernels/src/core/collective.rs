//! Symmetric NVSwitch multicast / Lamport buffer descriptors and fused tensor-parallel
//! collective kernels (`all_reduce`, `vocab_embedding`, `all_reduce_add_rms_norm`,
//! `all_gather_rms_norm`, `all_reduce_gated_residual_norm`).

use hlse::compute::{Arg, Grid, Source, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, compute, register};
use layers::ops::{
    AddRmsNormArgs, AllGatherRmsNorm, AllGatherRmsNormArgs, AllReduce, AllReduceAddRmsNorm,
    AllReduceAddRmsNormArgs, AllReduceArgs, AllReduceGatedResidualNorm,
    AllReduceGatedResidualNormArgs, EmbeddingArgs, GatedResidualNormArgs, RmsNormArgs,
    VocabEmbedding, VocabEmbeddingArgs,
};

use crate::triton::{capability_at_least, copy, row_major};

use super::element::BuiltinEmbedding;
use super::norm::{BuiltinAddRmsNorm, BuiltinGatedResidualNorm, BuiltinRmsNorm};

/// Whether the device executes the multimem instructions of a multicast all-reduce: compute
/// capability 9.0 (Hopper) and later. Otherwise a reduction takes the communicator's path.
pub(crate) fn multicast_capable() -> bool {
    capability_at_least(9, 0)
}

/// A symmetric buffer one of this package's collective modules lays out: its name, the bytes of
/// every rank's memory and of the rank's own its layout takes (the module's `kRegionBytes` and
/// `kLocalBytes`).
///
/// Ownership and sharing boundaries (serialized on one compute stream):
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
pub(super) const ALL_REDUCE_ARGMAX_BUFFER: Buffer = Buffer {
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

/// Packs an optional 3-ring Lamport buffer (`unicast`, `multicast`, `local`, `region_bytes`,
/// `local_bytes`) into launch arguments, emitting zeros when absent.
fn lamport_args(lamport: Option<&mut collective::Symmetric>) -> [Arg<'_>; 5] {
    match lamport {
        Some(lp) => {
            let (region, local) = (lp.unicast.len(), lp.local.len());
            [
                Arg::Write(&mut lp.unicast),
                Arg::Write(&mut lp.multicast),
                Arg::Write(&mut lp.local),
                Arg::from(region),
                Arg::from(local),
            ]
        }
        None => [
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
        ],
    }
}

/// Packs an optional 3-ring peer-unicast BT buffer (`unicast`, `multicast`, `peers`, `local`,
/// `region_bytes`, `local_bytes`) into launch arguments, emitting zeros when absent.
fn bt_args(bt: Option<&mut collective::Symmetric>) -> [Arg<'_>; 6] {
    match bt {
        Some(bt) => {
            let (region, local) = (bt.unicast.len(), bt.local.len());
            [
                Arg::Write(&mut bt.unicast),
                Arg::Write(&mut bt.multicast),
                Arg::Write(&mut bt.peers),
                Arg::Write(&mut bt.local),
                Arg::from(region),
                Arg::from(local),
            ]
        }
        None => [
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
            Arg::from(0),
        ],
    }
}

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
                let [lp_uc, lp_mc, lp_local, lp_region, lp_local_bytes] =
                    lamport_args(lamport.as_mut());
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

/// `all_reduce` (`collective/all_reduce.cu`): in-place sum over an axis's ranks through the
/// module's symmetric buffer when the axis has symmetric buffers and the device and buffer suit
/// the kernel (SM90+, aligned BF16 or FP32 buffers), falling back to `collective::all_reduce`
/// (`ncclAllReduce`) otherwise. The buffer is reserved whenever the device could launch the
/// kernel, whatever the call's operand, so every forward of the model reserves alike.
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
        let mut bt_buffer = if buffer.is_some() {
            ALL_REDUCE_BT_BUFFER.reserve_with(axis, collective::Fill::Bits16(0x8000))?
        } else {
            None
        };
        match buffer.filter(|_| dtype_code.is_some()) {
            Some(mut buffer) => {
                let program = compute::module(ALL_REDUCE_SOURCE, &[])?;
                let (region, local) = (buffer.unicast.len(), buffer.local.len());
                let [bt_uc, bt_mc, bt_peers, bt_local, bt_region, bt_local_bytes] =
                    bt_args(bt_buffer.as_mut());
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
                        bt_uc,
                        bt_mc,
                        bt_peers,
                        bt_local,
                        bt_region,
                        bt_local_bytes,
                    ],
                )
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
        let mut bt_buffer = if buffer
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
                let [bt_uc, bt_mc, bt_peers, bt_local, bt_region, bt_local_bytes] =
                    bt_args(bt_buffer.as_mut());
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
                let [lp_uc, lp_mc, lp_local, lp_region, lp_local_bytes] =
                    lamport_args(lamport.as_mut());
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
        let mut bt_buffer = if buffer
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
                let [bt_uc, bt_mc, bt_peers, bt_local, bt_region, bt_local_bytes] =
                    bt_args(bt_buffer.as_mut());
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

pub(super) fn register() {
    register::kernel::<VocabEmbedding>("", BuiltinVocabEmbedding);
    register::kernel::<AllReduce>("", BuiltinAllReduce);
    register::kernel::<AllReduceAddRmsNorm>("", BuiltinAllReduceAddRmsNorm);
    register::kernel::<AllGatherRmsNorm>("", BuiltinAllGatherRmsNorm);
    register::kernel::<AllReduceGatedResidualNorm>("", BuiltinAllReduceGatedResidualNorm);
}
