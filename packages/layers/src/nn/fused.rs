//! What the fused decoder layers' native modules ask of the device and of a rank's place in the
//! mesh, whatever the rank shape of the layer (which each layer's operator judges against the
//! shapes its module is built for).

use hlse::mesh::DeviceMesh;

/// Whether the device and the rank's place in `mesh` serve a fused decoder layer: compute
/// capability 10.0 (the modules are built for `sm_100a`), and each rank of the tensor axis a
/// block of every routed expert's columns (no expert split of the experts). Whether a forward's
/// axis has the symmetric buffers the layers reduce through (multicast memory of one host's
/// ranks) is the forward's to ask (`collective::symmetric_ranks`).
pub(super) fn serves_placement(mesh: &DeviceMesh) -> bool {
    let expert_tensor = mesh.expert_tensor();
    // A process that serves no GPU states no device properties (a CPU-only profile run): it
    // serves no fused layer.
    let sm100 =
        hlse::compute::properties().is_ok_and(|properties| properties.capability == (10, 0));
    sm100
        && mesh.experts.parts == 1
        && (expert_tensor.parts, expert_tensor.index) == (mesh.tensor.parts, mesh.tensor.index)
}
