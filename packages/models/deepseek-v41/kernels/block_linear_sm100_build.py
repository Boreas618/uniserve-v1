"""Build module for Blackwell sm_100a native tcgen05 MXFP8 linear."""

import json

from hlse_compile import cuda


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
    # The fused q-LoRA `wq_b` (op 14) reads `q_kv` before its wait after the
    # split kernel launched directly before it, which releases its dependents
    # only after its own wait: the variants the attention launches there,
    # without compressed pools or swizzled scales, with or without YaRN.
    split = [
        cuda.Unit(
            source=request.package / "hc_rope_quant_sm100.cu",
            standard="c++20",
            definitions={
                "HLSE_KERNEL_SPLIT_Q_KV_NORM_COMMIT": 1,
                "HLSE_YARN": yarn,
                "HLSE_RATIO": 0,
                "HLSE_SWIZZLE_SCALES": 0,
            },
        )
        for yarn in (0, 1)
    ]
    cuda.native(request, [unit], libraries=["cuda"], predecessors=split)
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "a_ptr": "*u8",
            "a_sc_ptr": "*u8",
            "w_ptr": "*u8",
            "w_sc_ptr": "*u8",
            "out_ptr": "*u8",
            "out_scales_ptr": "*u8",
            "part_ptr": "*u8",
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
