//! Shared device, placement, symmetric-staging, and weight-loading helpers for fused SM10x
//! decoder layers and collective-fused residual norms.

use hlse::checkpoint::Weights;
use hlse::compute::{self, collective};
use hlse::mesh::{Axis, DeviceMesh, Parallel, Split};
use hlse::tensor::Tensor;
use hlse::{Error, Result};

use super::gated_delta_moe::{ExpertShape, StreamShape};
use crate::ops::{NVFP4_BLOCK, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS};

/// Routed expert count and top-k served by the fused SM10x decoder layer modules.
const FUSED_EXPERTS: usize = 512;
const FUSED_TOP_K: usize = 10;
const FUSED_NORM_EPS: f32 = 1e-6;

/// Descriptor of a named multicast symmetric buffer of a fused all-reduce collective.
#[derive(Clone, Copy)]
pub struct SymmetricStaging {
    pub name: &'static str,
    pub region_bytes: usize,
    pub local_bytes: usize,
}

/// Symmetric staging descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_STAGING: SymmetricStaging = SymmetricStaging {
    name: "builtin-kernels/all_reduce_gated_residual_norm",
    region_bytes: 40 * 1024 * 1024 + 384,
    local_bytes: 768,
};

/// 3-ring BT two-shot symmetric descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_BT_STAGING: SymmetricStaging = SymmetricStaging {
    name: "builtin-kernels/all_reduce_gated_residual_norm_bt",
    region_bytes: 108 * 1024 * 1024,
    local_bytes: 256,
};

/// Returns the direct epilogue publish mode (`0` = none, `2` = Path 2 BT 2-shot) supported for a
/// `[2 * tokens, hidden]` (`[branch; shared]`) BF16 input immediately consumed by
/// [`crate::ops::AllReduceGatedResidualNorm`] along `axis`. Path 1 Lamport (`total_bytes * ranks
/// <= 4 MiB`, e.g. BS=1) returns `0` because `all_reduce_gated_residual_norm`'s 1024-thread
/// single-pass `multimem.st` beats publishing from 512-thread `combine_normed`.
pub fn ar_grn_direct_publish_mode(axis: Axis, tokens: usize, hidden: usize) -> Result<usize> {
    const MIB: usize = 1024 * 1024;
    const LAMPORT_SLOT_BYTES: usize = 4 * MIB;
    const BT_BYTES: usize = 18 * MIB;

    if tokens == 0
        || hidden == 0
        || hidden > 8192
        || !hidden.is_multiple_of(8)
        || !compute::properties().is_ok_and(|properties| properties.capability >= (9, 0))
    {
        return Ok(0);
    }
    let Some(sym) = collective::symmetric(
        axis,
        AR_GRN_STAGING.name,
        AR_GRN_STAGING.region_bytes,
        AR_GRN_STAGING.local_bytes,
        collective::Fill::Zero,
    )?
    else {
        return Ok(0);
    };
    let ranks = sym.ranks as usize;
    if !matches!(ranks, 2 | 4 | 8) {
        return Ok(0);
    }
    let row_bytes = hidden * 2;
    let total_rows = 2 * tokens;
    let total_bytes = total_rows * row_bytes;
    if total_bytes * ranks <= LAMPORT_SLOT_BYTES {
        return Ok(0);
    }
    let owned_rows = total_rows.div_ceil(ranks);
    if total_bytes <= BT_BYTES
        && owned_rows * row_bytes <= BT_BYTES / ranks
        && collective::symmetric(
            axis,
            AR_GRN_BT_STAGING.name,
            AR_GRN_BT_STAGING.region_bytes,
            AR_GRN_BT_STAGING.local_bytes,
            collective::Fill::Bits16(0x8000),
        )?
        .is_some()
    {
        return Ok(2);
    }
    Ok(0)
}

/// Whether the active device is a Blackwell-family (`sm_10x`, `major == 10`) GPU that supports
/// the fused SM10x decoder layer modules. Returns `false` when no GPU device is attached (e.g.
/// CPU-only runs).
pub(super) fn supports_sm10x() -> bool {
    compute::properties().is_ok_and(|properties| properties.capability.0 == 10)
}

/// Whether each rank of the tensor axis holds a block of every routed expert's columns (no expert
/// split across ranks).
fn has_tensor_expert_placement(mesh: &DeviceMesh) -> bool {
    let expert_tensor = mesh.expert_tensor();
    mesh.experts.parts == 1
        && (expert_tensor.parts, expert_tensor.index) == (mesh.tensor.parts, mesh.tensor.index)
}

/// Whether the device and the rank's place in `mesh` serve a fused decoder layer: SM10x device
/// and each rank of the tensor axis holding a block of every routed expert's columns.
pub(super) fn serves_placement(mesh: &DeviceMesh) -> bool {
    supports_sm10x() && has_tensor_expert_placement(mesh)
}

/// Validates that `mesh` places a block of every routed expert's columns on each tensor rank.
pub(super) fn check_expert_placement(mesh: &DeviceMesh, layer_name: &str) -> Result<()> {
    if has_tensor_expert_placement(mesh) {
        return Ok(());
    }
    Err(Error::new(format!(
        "{layer_name} holds a block of every expert's columns on each rank of its tensor axis, \
         not {} expert ranks of {} column blocks",
        mesh.experts.parts,
        mesh.expert_tensor().parts
    )))
}

/// Validates that this rank's share of `expert_width` columns aligns to whole NVFP4 blocks.
pub(super) fn check_nvfp4_columns(tensor: Split, expert_width: usize) -> Result<()> {
    let columns = tensor.range(expert_width);
    if !columns.start.is_multiple_of(NVFP4_BLOCK) || !columns.len().is_multiple_of(NVFP4_BLOCK) {
        return Err(Error::new(format!(
            "the experts' columns {columns:?} of the rank are no whole NVFP4 blocks"
        )));
    }
    Ok(())
}

/// Whether `streams` matches the fused SM10x hyper-connection stream geometry.
pub(super) const fn serves_streams(streams: StreamShape) -> bool {
    streams.streams == SPARSE_STREAMS
        && streams.hidden == SPARSE_HIDDEN
        && streams.rank == SPARSE_GATE_RANK
}

/// Whether `experts` matches the fused SM10x routed/shared expert dimensions for total intermediate
/// width `width`.
pub(super) const fn serves_experts(experts: ExpertShape, width: usize) -> bool {
    experts.experts == FUSED_EXPERTS
        && experts.top == FUSED_TOP_K
        && experts.width == width
        && experts.shared == width
}

/// Whether `eps` matches the fused SM10x RMSNorm variance floor (`1e-6`).
pub(super) const fn serves_eps(eps: f32) -> bool {
    eps.to_bits() == FUSED_NORM_EPS.to_bits()
}

/// Loads a hyper-connection's `[down | inject]` and `up` projection tensors for `streams`.
pub(super) fn load_hyper_projections(
    at: Weights<'_>,
    streams: StreamShape,
) -> Result<(Tensor, Tensor)> {
    let width = streams.streams * streams.hidden;
    let down = Weights::concat(
        &[streams.rank + streams.streams, width],
        &[
            (at.at("input_mix_weight_down").at("weight"), &[]),
            (at.at("block_inject_weight").at("weight"), &[]),
        ],
    )?;
    let up = at
        .at("input_mix_weight_up")
        .at("weight")
        .tensor(&[width, streams.rank], Parallel::None)?;
    Ok((down, up))
}

/// Loads the fused `[router | shared_gate_proj | shared_up_proj | shared_expert_gate]` input
/// matrix and the rank's `shared_down` projection from `mlp`.
pub(super) fn load_router_and_shared(
    mlp: Weights<'_>,
    experts: ExpertShape,
    hidden: usize,
    tensor: Split,
) -> Result<(Tensor, Tensor)> {
    let shared = mlp.at("shared_expert");
    let shared_columns = tensor.range(experts.shared);
    let shared_rows = [(0, std::slice::from_ref(&shared_columns))];
    let router = Weights::concat(
        &[experts.experts + 2 * shared_columns.len() + 1, hidden],
        &[
            (mlp.at("gate").at("weight"), &[]),
            (shared.at("gate_proj").at("weight"), &shared_rows),
            (shared.at("up_proj").at("weight"), &shared_rows),
            (mlp.at("shared_expert_gate").at("weight"), &[]),
        ],
    )?;
    let shared_down = shared.at("down_proj").at("weight").select(
        &[hidden, shared_columns.len()],
        &[(1, std::slice::from_ref(&shared_columns))],
    )?;
    Ok((router, shared_down))
}
