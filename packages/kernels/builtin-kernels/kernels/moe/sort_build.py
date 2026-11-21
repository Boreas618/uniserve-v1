"""The build module of `moe_sort`'s kernel.

The C entry and TensorRT-LLM's routing pipeline, linked into a native module.

The kernels read every extent at launch, so the module takes no constant and
one object serves every sort.
"""

import json

from evoserve_compile import cuda


def compile(request):
    units = [
        cuda.Unit(source=request.package / name, standard="c++17")
        for name in ("sort.cpp", "sort_routing.cu")
    ]
    cuda.native(request, units)
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "ids": "*i32",
            "scales": "*u8",
            "tile_to_expert": "*i32",
            "tile_to_limit": "*i32",
            "expanded_to_permuted": "*i32",
            "permuted_to_expanded": "*i32",
            "total_padded_tokens": "*i32",
            "num_non_exiting_tiles": "*i32",
            "tokens": "i64",
            "top": "i64",
            "experts": "i64",
            "local_experts": "i64",
            "local_offset": "i64",
            "tile_tokens": "i64",
            "scales_dtype": "i64",
            "error": "char[512]",
            "live_tokens": "*i32",
            "permuted_to_token": "*i32",
        },
        "error_bytes": 0,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
