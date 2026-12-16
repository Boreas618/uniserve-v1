"""Build module for `sm_100a` multi-depth BF16-base DSpark Markov chain.

Compiled as a standalone `cuda.native` module so host-encoded 2D TMA tensor maps
(`CUtensorMap`, `SWIZZLE_128B`) stream `markov_weight` into `tcgen05` SMEM while
keeping `markov_weight` L2-resident across depths `0 .. drafts - 2` and evicting
on the final depth.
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
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "markov_embed_ptr": "*bf16",
            "anchors_ptr": "*u32",
            "markov_weight_ptr": "*bf16",
            "local_base_ptr": "*bf16",
            "partial_ptr": "*i32",
            "prop_tokens_ptr": "*u32",
            "prop_parents_ptr": "*i32",
            "rows": "i64",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "drafts": "i64",
            "vocab": "i64",
            "parts": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
