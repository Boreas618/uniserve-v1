"""The options `mxfp4_fused_moe`'s two routed products select kernels by.

Both products are trtllm-gen's routed block-scaled batched GEMMs of MXFP4
weights (E2M1 codes, UE8M0 scales of 32 elements in 128x4 tiles,
`MatrixLayout::MajorK`, `useShuffledMatrix = true`) and MXFP8 activations (E4M3
codes, UE8M0 scales of 32), compiled against the pinned `trtllm-gen-bmm`
artifact by `evoserve_compile.trtllm.build_routed_gemm`. Their build modules
(`mxfp4_up_build.py`, `mxfp4_down_build.py`) select the library's kernels with
:func:`up` and :func:`down`, which agree on the layout of the activated rows'
block scales the first product writes and the second reads.
"""

#: The options both products' kernels were built with: no per-token factor,
#: and the per-row bias table the library's MXFP4 cubins carry (`BiasType::M`),
#: which the entries pass none of.
COMMON = {
    "mDtypeA": "Dtype::MxE2m1",
    "mDtypeB": "Dtype::MxE4m3",
    "mDtypeAcc": "Dtype::Fp32",
    "mLayoutA": "MatrixLayout::MajorK",
    "mUseShuffledMatrix": 1,
    "mEpilogueTileM": 128,
    "mTransposeMmaOutput": 1,
    "mSfLayoutA": "SfLayout::R128c4",
    "mSfBlockSizeA": 32,
    "mSfBlockSizeB": 32,
    "mUsePerTokenSfA": 0,
    "mUsePerTokenSfB": 0,
    "mBiasType": "BiasType::M",
    "mTileScheduler": "TileScheduler::Persistent",
}

#: The first product's epilogue each activation selects: `relu(up)²` is the
#: library's element-wise Relu2 over a non-gated product, `silu(gate) · up` its
#: fused SwiGlu over a gated one.
ACTIVATIONS = {
    "relu2": {"mFusedAct": 0, "mEltwiseActType": "EltwiseActType::Relu2"},
    "silu": {"mFusedAct": 1, "mActType": "ActType::SwiGlu"},
}


def activated_scales(tile: int) -> str:
    """The layout of the activated rows' block scales for token tile `tile`.

    The pinned library's MXFP4 kernels of token tiles 128 and 256 write
    (first product) and read (second product) the activated rows' scales in
    128x4 tiles, and those of every other tile (8 to 64, and 192) in 8x4
    tiles: the layout is a property of each tile's cubins, which FlashInfer's
    MoE runner pairs by tile without converting. Both products select it by
    the tile here, so they agree.
    """
    return "SfLayout::R128c4" if tile in (128, 256) else "SfLayout::R8c4"


def up(tile: int, activation: str) -> dict:
    """The first product's options.

    It gathers the tokens' codes (their block scales row-major), applies the
    activation in its epilogue and writes the activated rows as E4M3 codes
    with their UE8M0 block scales.
    """
    return {
        **COMMON,
        **ACTIVATIONS[activation],
        "mDtypeC": "Dtype::MxE4m3",
        "mSfLayoutB": "SfLayout::Linear",
        "mSfLayoutC": activated_scales(tile),
        "mRouteImpl": "RouteImpl::Tma",
    }


def down(tile: int) -> dict:
    """The second product's options.

    It reads the activated rows' codes in place and writes BF16 rows, one a
    route.
    """
    return {
        **COMMON,
        "mDtypeC": "Dtype::Bfloat16",
        "mSfLayoutB": activated_scales(tile),
        "mFusedAct": 0,
        "mEltwiseActType": "EltwiseActType::None",
        "mRouteImpl": "RouteImpl::NoRoute",
    }
