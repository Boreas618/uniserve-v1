"""Build module for DeepSeek-V4.1's low-batch routed experts on Blackwell `sm_100a`.

The route kernels, GEMM1 and the pipelined GEMM2 adapted from sgl-nvidia-mega
(`routed_route.cu`, `routed_route_wide.cu`, `routed_gemm1.cu`,
`routed_gemm2_pipe.cu`), each its own translation unit as upstream compiles
them, linked with their host launcher (`routed_moe_sm100.cu`, which encodes
the tensor maps with `cuTensorMapEncodeTiled`) into one `cuda.native` module
whose `evoserve_launch` runs the three launches.
"""

import json

from evoserve_compile import cuda

SOURCES = (
    "routed_moe_sm100.cu",
    "routed_route.cu",
    "routed_route_wide.cu",
    "routed_gemm1.cu",
    "routed_gemm2_pipe.cu",
)


def compile(request):
    """Compile the routed-expert chain into a `cuda.native` module."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"routed_moe requires a Blackwell target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )

    kernel = request.field("kernel")
    if kernel != "routed_experts":
        raise SystemExit(f"unknown routed_moe kernel {kernel!r}")

    units = [
        cuda.Unit(source=request.package / name, standard="c++17")
        for name in SOURCES
    ]
    cuda.native(request, units, libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "codes_ptr": "*u8",
            "scales_ptr": "*u8",
            "routes_ptr": "*i32",
            "w13_ptr": "*u8",
            "w13_scales_ptr": "*u8",
            "w2_ptr": "*u8",
            "w2_scales_ptr": "*u8",
            "record_ptr": "*i32",
            "permuted_ptr": "*i32",
            "h_ptr": "*u8",
            "h_scales_ptr": "*u8",
            "out_ptr": "*fp32",
            "tokens": "i64",
            "top": "i64",
            "held": "i64",
            "first": "i64",
            "limit_bits": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
