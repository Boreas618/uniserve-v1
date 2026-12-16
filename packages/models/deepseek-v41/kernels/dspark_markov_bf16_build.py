"""Build module for `sm_100a` cuBLASLt-backed BF16 DSpark Markov helpers.

Compiles `dspark_markov_bf16_sm100.cu` (anchor gather, coalesced 2x-unrolled
streaming BF16 `base + bias` partial argmax, and fused single-pass reduction
plus next-depth gather) paired with `layers::ops::Gemm` (Blackwell cuBLASLt).
"""

import json

from hlse_compile import cuda


def compile(request):
    """Compile `dspark_markov_bf16_sm100.cu` into a `cuda.native` module."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "dspark_markov_bf16_sm100 requires a Blackwell target with "
            f"tcgen05 tensor memory, not {request.target.name}"
        )

    unit = cuda.Unit(
        source=request.package / "dspark_markov_bf16_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "markov_embed_ptr": "*bf16",
            "anchors_ptr": "*u32",
            "local_base_ptr": "*bf16",
            "bias_ptr": "*bf16",
            "prev_embeds_ptr": "*bf16",
            "partial_ptr": "*i32",
            "prop_tokens_ptr": "*u32",
            "prop_parents_ptr": "*i32",
            "rows": "i64",
            "shard_stride": "i64",
            "bias_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
            "vocab": "i64",
            "parts": "i64",
            "phase": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
