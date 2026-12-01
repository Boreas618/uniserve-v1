"""The build module of `all_reduce_add_rms_norm`'s module.

One unit, the kernels and their C entry, compiled into a native module whose
entry launches the kernel the call's extents choose on the device's
multiprocessors (`all_reduce_add_rms_norm.cu`). The module takes no constant:
one object serves every call.
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "all_reduce_add_rms_norm.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    # The fields of `evoserve_all_reduce_add_rms_norm_call` in declaration
    # order, by which the compile base packs a launch's arguments, the
    # error buffer trailing them.
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "x": "*u8",
            "residual": "*u8",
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
            "hidden": "i64",
            "eps": "fp32",
            "centred": "i64",
            "skip_publish": "i64",
            "bt_unicast": "*u8",
            "bt_multicast": "*u8",
            "bt_peers": "*u8",
            "bt_local": "*u8",
            "bt_region_bytes": "i64",
            "bt_local_bytes": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
