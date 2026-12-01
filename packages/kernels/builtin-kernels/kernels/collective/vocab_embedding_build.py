"""Build module for `vocab_embedding`'s NVSwitch multicast CUDA kernel."""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "vocab_embedding.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "ids": "*u8",
            "table": "*u8",
            "out": "*u8",
            "unicast": "*u8",
            "multicast": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "tokens": "i64",
            "hidden": "i64",
            "first": "i64",
            "table_rows": "i64",
            "vocab": "i64",
            "ids_dtype": "i64",
            "table_dtype": "i64",
            "out_dtype": "i64",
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
