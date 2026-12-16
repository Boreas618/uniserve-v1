"""Build module for sm_100a MoE TEP/DEP route and masked-combine helpers."""

import json

from hlse_compile import cuda


def compile(request):
    """Compile moe_exchange_sm100.cu into module.so."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "moe_exchange_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "moe_exchange_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "routes_ptr": "*u8",
            "slots_ptr": "*u8",
            "ids_ptr": "*u8",
            "weights_ptr": "*u8",
            "live_ptr": "*u8",
            "products_ptr": "*u8",
            "shared_ptr": "*u8",
            "out_ptr": "*u8",
            "scales_ptr": "*u8",
            "work_ctr_ptr": "*u8",
            "tokens": "i64",
            "hidden": "i64",
            "top": "i64",
            "first": "i64",
            "held": "i64",
            "experts": "i64",
            "op": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
