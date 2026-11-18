"""The build module of `gather_gemm_nvfp4`'s trtllm-gen kernel.

One set of constants -> one module.

The module is trtllm-gen's routed, block-scaled first matrix -- the launch code
FlashInfer calls `PermuteGemm1::Runner` -- compiled out of the FlashInfer
distribution's data tree against the pinned `trtllm-gen-bmm` artifact, with
``entry.cu``, the module's C entry, in front of it and the artifact's cubins
published beside the module under `cubins/`, which its load entry reads
(``uniserve_trtllm/cubins.h``). The steps are the routed products' shared
build, ``uniserve_compile.trtllm.build_routed_gemm``.

The constants are the problem's hidden and intermediate widths, its expert
count and top-k expansion, the gated activation, the tokens' block-scale layout
and the MMA tile and cluster (``mod.rs``). The kernels the build publishes are
the library's built with :data:`SELECTED`'s options and that tile and cluster,
so the runner's configuration list is exactly this geometry. The BF16-output
gated kernels of this artifact all carry a per-expert, per-column f32 bias
(``mBiasType = M``); the operator has none, and the entry hands them a null
pointer, which the runner takes as no bias.
"""

from uniserve_compile import trtllm

#: The options the published kernels were built with, as the library's table
#: states them: a literal, or ``Enum::Name``, an enumerator of the library's
#: headers. A kernel built with another value of any of these is not published,
#: so a tactic the operator's geometry cannot use is not offerable.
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
    "mFusedAct": 1,
}

#: The tokens' block-scale layout each layout constant selects.
LAYOUTS = {"swizzled_128x4": "SfLayout::R128c4", "linear": "SfLayout::Linear"}

#: The library's gated epilogue each activation selects: `silu(gate) · up` is
#: its SwiGlu and `gelu_tanh(gate) · up` its GeGlu.
ACTIVATIONS = {"silu": "ActType::SwiGlu", "gelu_tanh": "ActType::GeGlu"}


def compile(request):
    """Compile the module with its cubins.

    The activation selects the gated epilogue twice: the library's kernels by
    their `mActType`, and the runner's activation in the entry unit, which
    reads `UNISERVE_GELU_TANH`.
    """
    activation = request.field("activation")
    selected = {
        **SELECTED,
        "mSfLayoutB": LAYOUTS[request.field("layout")],
        "mActType": ACTIVATIONS[activation],
    }
    trtllm.build_routed_gemm(
        request,
        "entry.cu",
        selected,
        entry_definitions={"UNISERVE_GELU_TANH": activation == "gelu_tanh"},
    )
