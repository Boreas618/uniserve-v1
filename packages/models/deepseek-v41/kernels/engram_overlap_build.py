"""Build module for Blackwell sm_100a Engram prefetch and mailbox exchange."""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile engram_overlap_sm100.cu into module.so."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "engram_overlap_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    # The forked hash + lookup (`op = 0`) is built for the hashing's shape; a module without
    # these fields serves the other ops.
    definitions = {}
    if "layers" in request.fields:
        definitions = {
            "EVOSERVE_ENGRAM_HASH": 1,
            "EVOSERVE_LAYERS": int(request.field("layers")),
            "EVOSERVE_NGRAM": int(request.field("ngram")),
            "EVOSERVE_HEADS": int(request.field("heads")),
            "EVOSERVE_PER_TOKEN_HISTORY": (
                1 if bool(request.field("per_token_history")) else 0
            ),
        }
    unit = cuda.Unit(
        source=request.package / "engram_overlap_sm100.cu",
        standard="c++20",
        definitions=definitions,
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "hashes_ptr": "*u8",
            "table0_ptr": "*u8",
            "scale0_ptr": "*u8",
            "table1_ptr": "*u8",
            "scale1_ptr": "*u8",
            "table2_ptr": "*u8",
            "scale2_ptr": "*u8",
            "table3_ptr": "*u8",
            "scale3_ptr": "*u8",
            "out_ptr": "*u8",
            "aux_ptr": "*u8",
            "unicast_ptr": "*u8",
            "multicast_ptr": "*u8",
            "peers_ptr": "*u8",
            "local_ptr": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "first0": "i64",
            "rows0": "i64",
            "first1": "i64",
            "rows1": "i64",
            "first2": "i64",
            "rows2": "i64",
            "first3": "i64",
            "rows3": "i64",
            "tokens": "i64",
            "num_layers": "i64",
            "cols": "i64",
            "dim": "i64",
            "rank": "i64",
            "ranks": "i64",
            "eps": "fp32",
            "op": "i64",
            "ids_ptr": "*u8",
            "positions_ptr": "*u8",
            "offsets_ptr": "*u8",
            "history_ptr": "*u8",
            "map_ptr": "*u8",
            "multipliers_ptr": "*u8",
            "primes_ptr": "*u8",
            "starts_ptr": "*u8",
            "requests": "i64",
            "vocabulary": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
