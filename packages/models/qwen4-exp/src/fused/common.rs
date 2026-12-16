//! Device, placement, and weight-loading helpers for Qwen3.8 Flash Next's fused SM10x decoder
//! layers.

use hlse::checkpoint::Weights;
use hlse::compute;
use hlse::mesh::{DeviceMesh, Parallel, Split};
use hlse::tensor::Tensor;
use hlse::{Error, Result};
use layers::ops::NVFP4_BLOCK;

use super::gated_delta_moe::{ExpertShape, StreamShape};
use super::ops::{SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS};

/// Routed expert count, top-k, and RMSNorm epsilon served by Qwen3.8 Flash Next's fused SM10x
/// decoder layer modules.
const FUSED_EXPERTS: usize = 512;
const FUSED_TOP_K: usize = 10;
const FUSED_NORM_EPS: f32 = 1e-6;

/// Whether the active device is an SM10x (`major == 10`) GPU that supports the `tcgen05`
/// (`sm_100a`) fused decoder layer modules. Returns `false` when no GPU device is attached (e.g.
/// CPU-only runs).
pub(crate) fn supports_tcgen05_sm10x() -> bool {
    compute::properties().is_ok_and(|properties| properties.capability.0 == 10)
}

/// Whether the active device meets at least `(major, minor)` compute capability. Returns `false`
/// when no GPU device is attached.
pub(crate) fn supports_capability_at_least(major: u32, minor: u32) -> bool {
    compute::properties().is_ok_and(|properties| properties.capability >= (major, minor))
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
    supports_tcgen05_sm10x() && has_tensor_expert_placement(mesh)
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

/// Whether `streams` matches Qwen3.8 Flash Next's fused SM10x hyper-connection stream dimensions.
pub(super) const fn serves_streams(streams: StreamShape) -> bool {
    streams.streams == SPARSE_STREAMS
        && streams.hidden == SPARSE_HIDDEN
        && streams.rank == SPARSE_GATE_RANK
}

/// Whether `experts` matches Qwen3.8 Flash Next's fused SM10x routed/shared expert dimensions for
/// total intermediate width `width`.
pub(super) const fn serves_experts(experts: ExpertShape, width: usize) -> bool {
    experts.experts == FUSED_EXPERTS
        && experts.top == FUSED_TOP_K
        && experts.width == width
        && experts.shared == width
}

/// Whether `eps` matches Qwen3.8 Flash Next's fused SM10x RMSNorm variance floor (`1e-6`).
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
