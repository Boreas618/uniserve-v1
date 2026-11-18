"""The build module of `route_gemm_nvfp4`'s trtllm-gen kernel.

One set of constants -> one module.

The module is trtllm-gen's routed, block-scaled second matrix -- the launch
code FlashInfer calls `Gemm2::Runner` -- compiled out of the FlashInfer
distribution's data tree against the pinned `trtllm-gen-bmm` artifact, with
``entry.cu``, the module's C entry, in front of it and the artifact's cubins
published beside the module under `cubins/`, which its load entry reads
(``uniserve_trtllm/cubins.h``). The steps are the routed products' shared
build, ``uniserve_compile.trtllm.build_routed_gemm``.

The constants are the problem's hidden and intermediate widths, its expert
count and top-k expansion, the rows' block-scale layout and the MMA tile and
cluster (``mod.rs``). This product fuses no activation. The kernels the build
publishes are the library's built with :data:`SELECTED`'s options and that
tile and cluster, so the runner's configuration list is exactly this geometry;
the entry hands the per-column bias the artifact's kernels carry a null
pointer, which the runner takes as no bias.
"""

from uniserve_compile import trtllm

#: The options the published kernels were built with, as the library's table
#: states them. The down product applies no activation of its own: the gate
#: and the up product are the first GEMM's, and this one is linear, which is
#: what separates the plain cubin family from the `relu2` one.
SELECTED = {
    "mDtypeA": "Dtype::E2m1",
    "mDtypeB": "Dtype::E2m1",
    "mDtypeC": "Dtype::Bfloat16",
    "mDtypeAcc": "Dtype::Fp32",
    "mSfLayoutA": "SfLayout::R128c4",
    "mSfBlockSizeA": 16,
    "mSfBlockSizeB": 16,
    "mUsePerTokenSfA": 0,
    "mUsePerTokenSfB": 1,
    "mPerTokenSfDtype": "Dtype::Fp32",
    "mUseShuffledMatrix": 1,
    "mBiasType": "BiasType::M",
    "mBiasDtype": "Dtype::Fp32",
    "mFusedAct": 0,
    "mEltwiseActType": "EltwiseActType::None",
}

#: The rows' block-scale layout each layout constant selects: the plain family
#: this product selects is the one whose activation scales are the 128x4
#: swizzled form on both operands.
LAYOUTS = {"swizzled_128x4": "SfLayout::R128c4", "linear": "SfLayout::Linear"}


def compile(request):
    """Compile the module with its cubins."""
    selected = {**SELECTED, "mSfLayoutB": LAYOUTS[request.field("layout")]}
    trtllm.build_routed_gemm(request, "entry.cu", selected)
