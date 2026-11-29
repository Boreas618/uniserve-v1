"""Build module for Blackwell sm_100a native tcgen05 MXFP8 linear."""

import json

from evoserve_compile import cuda


def compile(request):
    """Compile block_linear_sm100.cu into module.so with CUDA driver TMA."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "block_linear_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "block_linear_sm100.cu",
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
            "out_ptr": "*u8",
            "out_scales_ptr": "*u8",
            "part_ptr": "*fp32",
            "tile_cnt_ptr": "*u32",
            "rows": "i64",
            "width": "i64",
            "depth": "i64",
            "a_pitch": "i64",
            "s_pitch": "i64",
            "out_pitch": "i64",
            "groups": "i64",
            "splits": "i64",
            "chunk_k": "i64",
            "bm": "i64",
            "grid_blocks": "i64",
            "op": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
