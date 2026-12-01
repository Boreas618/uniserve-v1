"""The build module of `all_gather_rms_norm`'s module.

One unit, the NVSwitch multicast column-gather + RMSNorm kernel and its C entry,
compiled into a native module (`all_gather_rms_norm.cu`). The module takes no
constant: one object serves every call.
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "all_gather_rms_norm.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "local_in": "*u8",
            "weight": "*u8",
            "out": "*u8",
            "unicast": "*u8",
            "multicast": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "rows": "i64",
            "block": "i64",
            "eps": "fp32",
            "centred": "i64",
            "lamport_unicast": "*u8",
            "lamport_multicast": "*u8",
            "lamport_local": "*u8",
            "lamport_region_bytes": "i64",
            "lamport_local_bytes": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
