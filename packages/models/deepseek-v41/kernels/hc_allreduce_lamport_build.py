"""Build module for DeepSeek-V4.1's zero-barrier 3-ring Lamport collectives.

Compiles `hc_allreduce_lamport_sm100.cu` into one native module
(`evoserve_launch`) serving:
  - op 0: fused `AllReduce(BF16 [rows, 5120]) + hc_post + hc_reduce + norm +
    MXFP8 quant`
  - op 1: standalone in-place `AllReduce(BF16 [count])`
  - op 2: distributed `ReduceArgmax` over `[rows, 2]` I32 -> `[rows]` U32
  - op 3: fused all-reduce + hc_post + hc_reduce + norm (the final norm)
  - op 4: fused all-reduce + hc_post
  - op 5: `AllGather` of I32 shards
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "hc_allreduce_lamport_sm100.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "f": "*u8",
            "residual": "*u8",
            "weights": "*u8",
            "gamma": "*u8",
            "h_out": "*u8",
            "x_out": "*u8",
            "codes": "*u8",
            "scales": "*u8",
            "unicast": "*u8",
            "multicast": "*u8",
            "peers": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "two_shot_unicast": "*u8",
            "two_shot_multicast": "*u8",
            "two_shot_local": "*u8",
            "two_shot_bytes": "i64",
            "two_shot_local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "rows_or_count": "i64",
            "vocab": "i64",
            "eps": "fp32",
            "op": "i64",
            "routes": "*u8",
            "top": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
