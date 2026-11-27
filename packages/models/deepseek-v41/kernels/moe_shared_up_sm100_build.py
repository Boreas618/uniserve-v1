"""Build module for Blackwell `sm_100a` standalone `SharedUpSwigluQuant`.

Kept in its own source unit separate from `moe_sm100.cu` so updates to
`SharedUpSwigluQuant` (zero static SMEM, warp-coalesced `w_scale` preload,
and 1D `128x4 VEC32_UE8M0` pre-swizzled `h_scales`) never invalidate
`moe_sm100.cu`'s `expert_up_native` module digest or duplicate its
packed-scale cache across hot updates.
"""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile `moe_shared_up_sm100.cu` into a `cuda.native` module."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"moe_shared_up_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )

    kernel = request.field("kernel")
    if kernel != "shared_up_native":
        raise SystemExit(f"unknown moe_shared_up_sm100 kernel {kernel!r}")

    unit = cuda.Unit(
        source=request.package / "moe_shared_up_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "a_ptr": "*u8",
            "a_sc_ptr": "*u8",
            "w_ptr": "*u8",
            "w_sc_ptr": "*u8",
            "h_codes_ptr": "*u8",
            "h_scales_ptr": "*u8",
            "part_ptr": "*fp32",
            "rows": "i64",
            "inter": "i64",
            "depth": "i64",
            "limit_bits": "i64",
            "splits": "i64",
            "chunk_k": "i64",
            "bm": "i64",
            "grid_blocks": "i64",
            "swizzle_scales": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
