"""Build module for sm_100a cross-rank Engram lookup via ExpertExchange."""

import json

from hlse_compile import cuda


def compile(request):
    """Compile engram_exchange_sm100.cu into module.so."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "engram_exchange_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "engram_exchange_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "hashes_ptr": "*u8",
            "table_ptr": "*u8",
            "scale_ptr": "*u8",
            "states_ptr": "*u8",
            "ids_ptr": "*u8",
            "weights_ptr": "*u8",
            "live_ptr": "*u8",
            "out_ptr": "*u8",
            "tokens": "i64",
            "hidden": "i64",
            "top": "i64",
            "experts": "i64",
            "ranks": "i64",
            "rank_start": "i64",
            "rank_end": "i64",
            "num_layers": "i64",
            "layer_idx": "i64",
            "col_start": "i64",
            "col_count": "i64",
            "cols": "i64",
            "dim": "i64",
            "first": "i64",
            "rows": "i64",
            "accumulate": "i64",
            "op": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
