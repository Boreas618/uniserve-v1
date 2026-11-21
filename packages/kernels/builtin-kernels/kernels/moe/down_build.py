"""The build module of `fused_moe`'s routed BF16 second product (the down rows).

One set of constants -> one module.

Compiles trtllm-gen's routed BF16 second matrix (`Gemm2::Runner` with
`MatrixLayout::BlockMajorK`, `useShuffledMatrix = true`, linear output, and
dynamic `tile_tokens` in `{8, 16, 32, 64, 128}`) against the pinned
`trtllm-gen-bmm` artifact via `uniserve_compile.trtllm.build_routed_gemm`.
"""

import json

from uniserve_compile import trtllm

SELECTED = {
    "mDtypeA": "Dtype::Bfloat16",
    "mDtypeB": "Dtype::Bfloat16",
    "mDtypeC": "Dtype::Bfloat16",
    "mDtypeAcc": "Dtype::Fp32",
    "mLayoutA": "MatrixLayout::BlockMajorK",
    "mUseShuffledMatrix": 1,
    "mEpilogueTileM": 128,
    "mTransposeMmaOutput": 1,
    "mUsePerTokenSfA": 0,
    "mUsePerTokenSfB": 0,
    "mBiasType": "BiasType::None",
    "mFusedAct": 0,
    "mEltwiseActType": "EltwiseActType::None",
    "mTileScheduler": "TileScheduler::Persistent",
}


def write_metadata(request):
    """The positional signature of the module's entry."""
    # The fields of `uniserve_route_gemm_bf16_call` (`down.h`) in
    # declaration order, by which the compile base packs a launch's
    # arguments, the error buffer trailing them.
    metadata = {
        "name": "uniserve_launch",
        "signature": {
            "hidden": "*u8",
            "weights": "*u8",
            "tile_to_expert": "*i32",
            "tile_to_limit": "*i32",
            "permuted_to_expanded": "*i32",
            "num_non_exiting_tiles": "*i32",
            "total_padded_tokens": "*i32",
            "out": "*u8",
            "workspace": "*u8",
            "workspace_bytes": "i64",
            "tokens": "i64",
            "routes": "i64",
            "hidden_size": "i64",
            "intermediate": "i64",
            "experts": "i64",
            "top": "i64",
            "tile_m": "i64",
            "tile_n": "i64",
            "cluster_m": "i64",
            "cluster_n": "i64",
            "dtype": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )


def compile(request):
    """Compile the BF16 FC2 module with its selected cubins."""
    trtllm.build_routed_gemm(request, "down.cu", SELECTED)
    write_metadata(request)
