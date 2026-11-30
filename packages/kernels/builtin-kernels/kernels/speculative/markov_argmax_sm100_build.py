"""Build module for Blackwell `sm_100a` zero-VRAM 2D-TMA DSpark Markov argmax.

The fused greedy step of `layers::nn::dspark::Markov` (`markov_argmax`).

Kept in its own standalone `cuda.native` unit so host-encoded 2D TMA tensor maps
(`CUtensorMap`, `SWIZZLE_128B`, `L2_EVICT_FIRST`) can stream immutable
`markov_weight` directly into `tcgen05` SMEM with `0 B` persistent VRAM and zero
impact on other module build digests across hot updates.
"""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile `markov_argmax_sm100.cu` into a `cuda.native` module."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"markov_argmax_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )

    kernel = request.field("kernel")
    if kernel != "markov_argmax":
        raise SystemExit(f"unknown markov_argmax_sm100 kernel {kernel!r}")
    rounded = bool(request.fields.get("rounded", False))

    unit = cuda.Unit(
        source=request.package / "markov_argmax_sm100.cu",
        standard="c++20",
        definitions={"EVOSERVE_MARKOV_ROUNDED": rounded},
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "markov_embed_ptr": "*bf16",
            "prev_ids_ptr": "*u32",
            "markov_weight_ptr": "*bf16",
            "local_base_ptr": "*fp32",
            "partial_ptr": "*i32",
            "out_best_ptr": "*i32",
            "rows": "i64",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
            "vocab": "i64",
            "parts": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
