"""The options `nvfp4_fused_moe`'s two routed products select kernels by.

Both products are trtllm-gen's routed block-scaled batched GEMMs over the E2M1
codes of both operands (`MatrixLayout::MajorK`, `useShuffledMatrix = true`,
sixteen-element E4M3 block scales, the weights' in 128x4 tiles), compiled
against the pinned `trtllm-gen-bmm` artifact by
`evoserve_compile.trtllm.build_routed_gemm`. Their build modules
(`nvfp4_gate_up_build.py`, `nvfp4_down_build.py`) select the library's kernels
with :func:`gate_up` and :func:`down`, which agree on the layout of the gated
rows' block scales the first product writes and the second reads.
"""

#: The options both products' kernels were built with: no per-token factor
#: (their alphas are per expert), and the per-row bias table the library's
#: E2M1 cubins carry (`BiasType::M`), which the entries pass none of.
COMMON = {
    "mDtypeA": "Dtype::E2m1",
    "mDtypeB": "Dtype::E2m1",
    "mDtypeAcc": "Dtype::Fp32",
    "mLayoutA": "MatrixLayout::MajorK",
    "mUseShuffledMatrix": 1,
    "mEpilogueTileM": 128,
    "mTransposeMmaOutput": 1,
    "mSfLayoutA": "SfLayout::R128c4",
    "mSfBlockSizeA": 16,
    "mSfBlockSizeB": 16,
    "mUsePerTokenSfA": 0,
    "mUsePerTokenSfB": 0,
    "mBiasType": "BiasType::M",
    "mTileScheduler": "TileScheduler::Persistent",
}

#: The library's gated epilogue each activation selects: `silu(gate) · up` is
#: its SwiGlu and `gelu_tanh(gate) · up` its GeGlu.
ACTIVATIONS = {"silu": "ActType::SwiGlu", "gelu_tanh": "ActType::GeGlu"}


def gated_scales(tile: int) -> str:
    """The layout of the gated rows' block scales for a token tile of `tile`.

    The library's second products of a tile of 128 rows or more read their
    activations' scales in 128x4 tiles and those of a smaller tile in 8x4
    tiles (FlashInfer's `trtllm_fused_moe_runner.cu`); the first product
    writes them in the layout its tile's second product reads.
    """
    return "SfLayout::R128c4" if tile >= 128 else "SfLayout::R8c4"


def gate_up(tile: int, activation: str) -> dict:
    """The first product's options: it gathers the tokens' codes (their block
    scales row-major), fuses the gated activation and writes the gated rows as
    E2M1 codes with their block scales.
    """  # noqa: D205
    return {
        **COMMON,
        "mDtypeC": "Dtype::E2m1",
        "mSfLayoutB": "SfLayout::Linear",
        "mSfLayoutC": gated_scales(tile),
        "mFusedAct": 1,
        "mActType": ACTIVATIONS[activation],
        "mRouteImpl": "RouteImpl::Tma",
    }


def down(tile: int) -> dict:
    """The second product's options: it reads the gated rows' codes in place
    and writes BF16 rows, one a route.
    """  # noqa: D205
    return {
        **COMMON,
        "mDtypeC": "Dtype::Bfloat16",
        "mSfLayoutB": gated_scales(tile),
        "mFusedAct": 0,
        "mEltwiseActType": "EltwiseActType::None",
        "mRouteImpl": "RouteImpl::NoRoute",
    }
