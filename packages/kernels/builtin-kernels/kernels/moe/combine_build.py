"""The build module of `moe_unpermute`'s kernel.

Trtllm-gen's combine kernel, compiled from the FlashInfer distribution's
sources (``evoserve_compile.trtllm.COMBINE``) into a native module with
``entry.cpp``, the module's C entry, in front of it.

The kernel reads every extent, the element types and the routes' row
convention at launch, so the module takes no constant and one object serves
every combine. The sources come from the FlashInfer distribution the compile
environment locks: the kernel is NVIDIA's.
"""

import json

from evoserve_compile import trtllm


def compile(request):
    trtllm.build(request, trtllm.COMBINE, "combine.cpp")
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "routes": "*u8",
            "out": "*u8",
            "expanded_to_permuted": "*i32",
            "scales": "*u8",
            "tokens": "i64",
            "top": "i64",
            "hidden": "i64",
            "routes_rows": "i64",
            "input_dtype": "i64",
            "scales_dtype": "i64",
            "output_dtype": "i64",
            "expanded": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
