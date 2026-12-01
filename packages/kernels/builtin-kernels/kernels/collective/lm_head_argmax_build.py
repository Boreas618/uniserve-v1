"""Build module for fused BF16 `lm_head` + local/NVSwitch greedy argmax.

One unit, the fused 256-bit streaming PDL BF16 `lm_head` + local/Lamport greedy
argmax kernels and their C entry (`lm_head_argmax.cu`), compiled into a native
module whose entry launches the appropriate kernel on the device's
multiprocessors. The module takes no constant: one object serves every call.
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "lm_head_argmax.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "hidden": "*u8",
            "weight": "*u8",
            "cta_keys": "*u8",
            "out_tok": "*u32",
            "unicast": "*u8",
            "multicast": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "rows": "i64",
            "hidden_size": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "vocab": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
