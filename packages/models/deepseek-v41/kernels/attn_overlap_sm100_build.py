"""Build module for Blackwell sm_100a non-TMEM attention overlap library."""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile attn_overlap_sm100.cu into module.so."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "attn_overlap_sm100 requires a Blackwell sm_100+ target, "
            f"not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "attn_overlap_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "p0": "*u8",
            "p1": "*u8",
            "p2": "*u8",
            "p3": "*u8",
            "p4": "*u8",
            "p5": "*u8",
            "p6": "*u8",
            "p7": "*u8",
            "p8": "*u8",
            "p9": "*u8",
            "p10": "*u8",
            "out0": "*u8",
            "i0": "i64",
            "i1": "i64",
            "i2": "i64",
            "i3": "i64",
            "i4": "i64",
            "i5": "i64",
            "i6": "i64",
            "i7": "i64",
            "i8": "i64",
            "f0": "fp32",
            "f1": "fp32",
            "f2": "fp32",
            "f3": "fp32",
            "op": "i64",
            "flags": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
