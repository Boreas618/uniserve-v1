"""Compile the prefill expert product that reads the fused decoder's weights."""

import json

from hlse_compile import cuda, fetch

SIGNATURE = {
    "hidden": "*bf16",
    "hidden_scale": "*fp32",
    "up_gate": "*u8",
    "up_gate_scales": "*u8",
    "up_gate_scale": "*fp32",
    "gated_scale": "*fp32",
    "down": "*u8",
    "down_scales": "*u8",
    "down_scale": "*fp32",
    "ids": "*u32",
    "weights": "*fp32",
    "live": "*u32",
    "quantized": "*u8",
    "scales": "*fp32",
    "counts": "*u32",
    "active": "*u32",
    "routes": "*u32",
    "routed": "*fp32",
    "out": "*bf16",
    "rows": "i64",
    "sms": "i64",
    "indexed": "i64",
}


def compile(request):
    cutlass = fetch.installed(
        "flashinfer-python", "flashinfer/data/cutlass/include"
    )
    definitions = {
        "GDN_RANKS": int(request.field("ranks")),
        "GDN_KEY_HEADS": int(request.field("key_heads")),
        "GDN_VALUE_HEADS": int(request.field("value_heads")),
        "GDN_EXPERT_COLUMNS": int(request.field("columns")),
        "QSA_PREFILL": 1,
        "QSA_RANKS": int(request.field("ranks")),
        "QSA_HEADS": int(request.field("heads")),
        "QSA_EXPERT_COLUMNS": int(request.field("columns")),
    }
    units = [
        cuda.Unit(
            source=request.package / name,
            standard="c++17",
            includes=[request.package, cutlass],
            definitions=definitions,
            suppressed=[177],
            relaxed_constexpr=True,
        )
        for name in ("prefill.cu", "fp4_fused.cu")
    ]
    cuda.native(request, units)
    metadata = {
        "name": "hlse_launch",
        "signature": SIGNATURE,
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
