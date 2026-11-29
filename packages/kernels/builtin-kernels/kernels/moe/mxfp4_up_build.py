"""The build module of `mxfp4_fused_moe`'s routed first product.

One set of constants -> one module.

Compiles trtllm-gen's routed block-scaled first matrix (`PermuteGemm1::Runner`
with MXFP8 activations, MXFP4 weights and an MXFP8 output, the activation
fused) with the options :func:`mxfp4_options.up` selects, via
`evoserve_compile.trtllm.build_routed_gemm`. The constants are the block's
extents (`hidden`, `intermediate`, `experts`, `top`), the `activation`
(`relu2` or `silu`) and the MMA `tile` and `cluster` (`quantized_moe.rs`).
"""

import json

import mxfp4_options
from evoserve_compile import trtllm


def write_metadata(request):
    """The positional signature of the module's entry."""
    # The fields of `evoserve_gather_gemm_mxfp4_call` (`mxfp4_up.h`) in
    # declaration order, by which the compile base packs a launch's
    # arguments, the error buffer trailing them.
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "hidden": "*u8",
            "hidden_scale": "*u8",
            "weights": "*u8",
            "weight_scales": "*u8",
            "tile_to_expert": "*i32",
            "tile_to_limit": "*i32",
            "permuted_to_token": "*i32",
            "num_non_exiting_tiles": "*i32",
            "total_padded_tokens": "*i32",
            "out": "*u8",
            "out_scale": "*u8",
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
    """Compile the MXFP4 first product's module with its selected cubins.

    The activation selects the epilogue twice: the library's kernels by their
    options, and the runner's activation in the entry unit, which reads
    `EVOSERVE_RELU2`.
    """
    activation = request.field("activation")
    tile, _ = request.field("tile")
    trtllm.build_routed_gemm(
        request,
        "mxfp4_up.cu",
        mxfp4_options.up(tile, activation),
        entry_definitions={"EVOSERVE_RELU2": activation == "relu2"},
    )
    write_metadata(request)
