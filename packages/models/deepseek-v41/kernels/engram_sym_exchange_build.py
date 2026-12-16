"""Build module for sm_100a single-kernel NVSwitch symmetric Engram exchange."""

import json

from hlse_compile import cuda


def compile(request):
    """Compile engram_sym_exchange_sm100.cu into module.so."""
    unit = cuda.Unit(
        source=request.package / "engram_sym_exchange_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "hashes_ptr": "*u8",
            "live_ptr": "*u8",
            "table0_ptr": "*u8",
            "scale0_ptr": "*u8",
            "table1_ptr": "*u8",
            "scale1_ptr": "*u8",
            "table2_ptr": "*u8",
            "scale2_ptr": "*u8",
            "table3_ptr": "*u8",
            "scale3_ptr": "*u8",
            "out_ptr": "*u8",
            "unicast_ptr": "*u8",
            "peers_ptr": "*u8",
            "local_ptr": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "first0": "i64",
            "rows0": "i64",
            "total_rows0": "i64",
            "first1": "i64",
            "rows1": "i64",
            "total_rows1": "i64",
            "first2": "i64",
            "rows2": "i64",
            "total_rows2": "i64",
            "first3": "i64",
            "rows3": "i64",
            "total_rows3": "i64",
            "tokens": "i64",
            "hash_layers": "i64",
            "layer_offset": "i64",
            "num_layers": "i64",
            "cols": "i64",
            "dim": "i64",
            "rank": "i64",
            "ranks": "i64",
            "tile_tokens": "i64",
            "grid_ctas": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
