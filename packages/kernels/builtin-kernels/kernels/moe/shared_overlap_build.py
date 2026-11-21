"""Build module for two-stream overlapped shared-expert + routed-MoE combine."""

import json

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "shared_overlap.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "uniserve_launch",
        "signature": {
            "gate": "*u8",
            "up": "*u8",
            "router_gate": "*u8",
            "weight": "*u8",
            "products": "*u8",
            "expanded_to_permuted": "*i32",
            "route_weights": "*fp32",
            "shared_out": "*fp32",
            "out": "*u8",
            "tokens": "i64",
            "k": "i64",
            "n": "i64",
            "top": "i64",
            "gate_stride": "i64",
            "up_stride": "i64",
            "router_gate_stride": "i64",
            "phase": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
