"""Build module for DeepSeek-V4.1 Blackwell `sm_100a` MoE/shared kernels.

`align_sm100` compiles to a standalone PDL cubin (`cuda.cubin`). All seven
`tcgen05` routed/shared MoE kernels and their fused split-K/gather helpers
compile into focused native libraries (`cuda.native`, linked with `-lcuda`)
that encode TMA `CUtensorMap` descriptors on the host via
`cuTensorMapEncodeTiled` and pass them as `__grid_constant__` parameters —
eliminating per-CTA GPU `tensormap.cp_fenceproxy` / `UTMACCTL` / `tmap_ws`
workspaces and enabling cycle-1 pre-`ACQBULK` `UTMAPF.L2.2D` static weight
prefetches in the shared-expert kernels.
"""

import json

from hlse_compile import cuda


def _write_native_metadata(request, signature: dict[str, str]) -> None:
    """Write `metadata.json` for a `cuda.native` `hlse_launch` module."""
    metadata = {
        "name": "hlse_launch",
        "signature": signature,
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


def compile(request):
    """Compile the requested `moe_sm100.cu` cubin or native library."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"moe_sm100 requires a Blackwell target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )

    kernel = request.field("kernel")
    source = request.package / "moe_sm100.cu"

    if kernel == "align_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        warps = 32 if int(block_m) >= 32 else 8
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "HLSE_KERNEL_ALIGN": 1,
                "HLSE_TOP": top,
                "HLSE_BLOCK_M": block_m,
                "HLSE_ALIGN_THREADS": warps * 32,
            },
        )
        signature = {
            "routes_ptr": "*i32",
            "out_ptr": "*i32",
            "routes": "i64",
            "capacity": "i64",
            "block_count": "i64",
            "first": "i64",
            "held": "i64",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, warps, signature, pdl=True)
        )
        return

    if kernel == "expert_up_native":
        top = request.field("top")
        # The weight scales the launch reads: checkpoint rows, or the 512-byte
        # `tcgen05.cp` slabs arranged at model load (`moe::up_gate_scales`).
        packed_scales = bool(request.fields.get("packed_scales", False))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_NATIVE_EXPERT_UP": 1,
                "HLSE_TOP": top,
                "HLSE_UP_PACKED_SCALES": 1 if packed_scales else 0,
            },
        )
        cuda.native(request, [unit], libraries=["cuda"])
        _write_native_metadata(
            request,
            {
                "codes_ptr": "*u8",
                "scales_ptr": "*u8",
                "aligned_ptr": "*i32",
                "routes_ptr": "*i32",
                "w_ptr": "*u8",
                "ws_raw_ptr": "*u8",
                "h_codes_ptr": "*u8",
                "h_scales_ptr": "*u8",
                "scratch0_ptr": "*u8",
                "scratch1_ptr": "*u8",
                "inter": "i64",
                "depth": "i64",
                "limit_bits": "i64",
                "held": "i64",
                "capacity": "i64",
                "num_tiles": "i64",
                "block_m": "i64",
                "split_k": "i64",
                "grid_blocks": "i64",
                "mode": "i64",
            },
        )
        return

    if kernel == "expert_dn_native":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_NATIVE_EXPERT_DN": 1},
        )
        cuda.native(request, [unit], libraries=["cuda"])
        _write_native_metadata(
            request,
            {
                "h_codes_ptr": "*u8",
                "h_scales_ptr": "*u8",
                "aligned_ptr": "*i32",
                "w_ptr": "*u8",
                "ws_raw_ptr": "*u8",
                "accum_ptr": "*fp32",
                "out_ptr": "*u8",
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
        )
        return

    if kernel == "shared_up_native":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_NATIVE_SHARED_UP": 1},
        )
        cuda.native(request, [unit], libraries=["cuda"])
        _write_native_metadata(
            request,
            {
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
            },
        )
        return

    if kernel == "shared_dn_native":
        top = request.field("top")
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_NATIVE_SHARED_DN": 1,
                "HLSE_TOP": top,
            },
        )
        cuda.native(request, [unit], libraries=["cuda"])
        _write_native_metadata(
            request,
            {
                "a_ptr": "*u8",
                "a_sc_ptr": "*u8",
                "w_ptr": "*u8",
                "w_sc_ptr": "*u8",
                "prod_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rows": "i64",
                "width": "i64",
                "depth": "i64",
                "bm": "i64",
                "grid_blocks": "i64",
            },
        )
        return

    raise SystemExit(f"unknown moe_sm100 kernel {kernel!r}")
