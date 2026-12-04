"""Build module of the sm_100a fused candidate consumer (scores + top-k).

Adapted from sgl-nvidia-mega's `reindex_select` (`attn_indexer_fused`),
commit c77ff2e.
"""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile reindex_select_sm100.cu into module.so."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "reindex_select_sm100 requires a Blackwell sm_100+ target, "
            f"not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "reindex_select_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit])
    # The call structure `evoserve_reindex_select_call`, in field order.
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "q_codes": "*u8",
            "q_scales": "*u8",
            "weights": "*u8",
            "candidates": "*u8",
            "plane": "*u8",
            "tables": "*u8",
            "slots": "*u8",
            "positions": "*u8",
            "offsets": "*u8",
            "out": "*u8",
            "rows": "i64",
            "q_offset": "i64",
            "requests": "i64",
            "pages": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "topk": "i64",
            "scale": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
