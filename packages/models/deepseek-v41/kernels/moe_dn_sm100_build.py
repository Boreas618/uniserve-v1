"""Build module for Blackwell `sm_100a` 1D-TMA ExpertDownAccum and its combine.

One native module serves both operations, selected by the call's `mode`: the
routed down projection into per-route FP32 rows (`mode = 0`) and the
route-order combine of those rows with the shared expert's output (`mode = 1`).

Kept in its own source unit separate from `moe_sm100.cu` so updates to high-BS
`ExpertDownAccum` never invalidate `moe_sm100.cu`'s `expert_up_native` module
digest across hot updates.
"""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile `moe_dn_sm100.cu` into a `cuda.native` module."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"moe_dn_sm100 requires a Blackwell target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )

    kernel = request.field("kernel")
    if kernel != "expert_dn_accum_native":
        raise SystemExit(f"unknown moe_dn_sm100 kernel {kernel!r}")

    unit = cuda.Unit(
        source=request.package / "moe_dn_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "h_codes_ptr": "*u8",
            "h_scales_ptr": "*u8",
            "aligned_ptr": "*i32",
            "w_ptr": "*u8",
            "ws_raw_ptr": "*u8",
            "accum_ptr": "*fp32",
            "out_ptr": "*bf16",
            "partials_ptr": "*fp32",
            "width": "i64",
            "depth": "i64",
            "held": "i64",
            "capacity": "i64",
            "num_tiles": "i64",
            "block_m": "i64",
            "grid_blocks": "i64",
            "top": "i64",
            "tokens": "i64",
            "mode": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
