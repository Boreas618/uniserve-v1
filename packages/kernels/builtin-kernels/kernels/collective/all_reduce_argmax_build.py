"""The build module of `all_reduce_argmax`'s NVSwitch multicast module.

One unit, the fused local-scan + NVSwitch `multimem` max-u64 greedy argmax
kernels and their C entry, compiled into a native module whose entry launches
the appropriate kernel on the device's multiprocessors (`all_reduce_argmax.cu`).
The module takes no constant: one object serves every call.
"""

import json

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "all_reduce_argmax.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "uniserve_launch",
        "signature": {
            "local_logits": "*u8",
            "out_tok": "*u32",
            "unicast": "*u8",
            "multicast": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "rows": "i64",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "vocab": "i64",
            "dtype": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
