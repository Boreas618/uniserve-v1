"""Build module for DeepSeek-V4.1 Blackwell `sm_100a` MoE/shared cubins.

Each kernel in `moe_sm100.cu` is compiled into its own standalone cubin with
zero global scratch (`cuda.cubin`) and zero local stack/spills, parameterized
by the compile constants stated in `kernels.rs`. UE8M0 expert scales are packed
once into persistent writable model tables inside `align_and_pack_sm100`.
"""

from evoserve_compile import cuda


def _smem_bytes(
    stages: int, block_m: int, epi_bytes: int, extra_bars: int = 6
) -> int:
    """Dynamic shared memory matching `moe_sm100.cu`'s routed expert layout."""
    per_stage = 32768 + block_m * 128 + 1024 + 512
    raw_off = stages * per_stage + epi_bytes + (2 * stages + extra_bars) * 8
    return ((raw_off + 127) & ~127) + 256


def _smem_shared_up(stages: int, bm: int, split_k: bool) -> int:
    """Dynamic shared memory matching `shared_up_*_sm100`'s layout."""
    epi = 0 if split_k else 2048
    return stages * (16384 + bm * 128 + 1024) + epi + (2 * stages + 2) * 8 + 64


def _smem_shared_dn(stages: int, bm: int) -> int:
    """Dynamic shared memory matching `shared_down_combine_sm100`'s layout."""
    return stages * (16384 + bm * 128 + 1024) + 4096 + (2 * stages + 4) * 8 + 64


def compile(request):
    """Compile the requested `moe_sm100.cu` kernel into `module.cubin`."""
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
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_ALIGN": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature))
        return

    if kernel == "align_and_pack_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_ALIGN_AND_PACK": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
            },
        )
        signature = {
            "routes_ptr": "*i32",
            "out_ptr": "*i32",
            "up_raw": "*u8",
            "up_pack": "*u8",
            "dn_raw": "*u8",
            "dn_pack": "*u8",
            "state": "*i32",
            "routes": "i64",
            "capacity": "i64",
            "block_count": "i64",
            "first": "i64",
            "held": "i64",
            "inter": "i64",
            "up_ks": "i64",
            "dn_rows": "i64",
            "dn_ks": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature))
        return

    if kernel == "gather_a_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_GATHER_A": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
            },
        )
        signature = {
            "x_codes": "*fp8e4nv",
            "x_scales": "*u8",
            "aligned_ptr": "*i32",
            "g_codes": "*fp8e4nv",
            "g_scales": "*u8",
            "depth": "i64",
            "held": "i64",
            "capacity": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature))
        return

    if kernel == "expert_up_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        stages = request.field("stages")
        min_ctas = request.field("min_ctas")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_EXPERT_UP": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
                "EVOSERVE_STAGES": stages,
                "EVOSERVE_MIN_CTAS": min_ctas,
            },
        )
        signature = {
            "g_codes_ptr": "*fp8e4nv",
            "g_scales_ptr": "*u8",
            "aligned_ptr": "*i32",
            "routes_ptr": "*i32",
            "w_ptr": "*u8",
            "ws_pack_ptr": "*u8",
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "tmap_ws_ptr": "*u8",
            "inter": "i64",
            "depth": "i64",
            "limit": "fp32",
            "held": "i64",
            "capacity": "i64",
            "num_tiles": "i64",
        }
        shared = _smem_bytes(stages, block_m, 2048)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    if kernel == "expert_up_direct_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        stages = request.field("stages")
        min_ctas = request.field("min_ctas")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_EXPERT_UP_DIRECT": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
                "EVOSERVE_STAGES": stages,
                "EVOSERVE_MIN_CTAS": min_ctas,
            },
        )
        signature = {
            "x_codes_ptr": "*fp8e4nv",
            "x_scales_ptr": "*u8",
            "aligned_ptr": "*i32",
            "routes_ptr": "*i32",
            "w_ptr": "*u8",
            "ws_pack_ptr": "*u8",
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "tmap_ws_ptr": "*u8",
            "inter": "i64",
            "depth": "i64",
            "limit": "fp32",
            "held": "i64",
            "capacity": "i64",
            "num_tiles": "i64",
        }
        shared = _smem_bytes(stages, block_m, 2048)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 7, signature, shared=shared)
        )
        return

    if kernel == "expert_up_direct_sk_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        stages = request.field("stages")
        min_ctas = request.field("min_ctas")
        split_k = request.field("split_k")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_EXPERT_UP_DIRECT_SK": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
                "EVOSERVE_STAGES": stages,
                "EVOSERVE_MIN_CTAS": min_ctas,
                "EVOSERVE_SPLIT_K": split_k,
            },
        )
        signature = {
            "x_codes_ptr": "*fp8e4nv",
            "x_scales_ptr": "*u8",
            "aligned_ptr": "*i32",
            "w_ptr": "*u8",
            "ws_pack_ptr": "*u8",
            "part_ptr": "*fp32",
            "tmap_ws_ptr": "*u8",
            "inter": "i64",
            "depth": "i64",
            "held": "i64",
            "capacity": "i64",
            "num_tiles": "i64",
        }
        shared = _smem_bytes(stages, block_m, 2048)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 7, signature, shared=shared)
        )
        return

    if kernel == "expert_up_sk_reduce_sm100":
        top = request.field("top")
        block_m = request.field("block_m")
        split_k = request.field("split_k")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_EXPERT_UP_SK_REDUCE": 1,
                "EVOSERVE_TOP": top,
                "EVOSERVE_BLOCK_M": block_m,
                "EVOSERVE_SPLIT_K": split_k,
            },
        )
        signature = {
            "part_ptr": "*fp32",
            "aligned_ptr": "*i32",
            "routes_ptr": "*i32",
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "inter": "i64",
            "limit": "fp32",
            "held": "i64",
            "capacity": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature))
        return

    if kernel == "expert_dn_sm100":
        block_m = request.field("block_m")
        stages = request.field("stages")
        min_ctas = request.field("min_ctas")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_EXPERT_DN": 1,
                "EVOSERVE_BLOCK_M": block_m,
                "EVOSERVE_STAGES": stages,
                "EVOSERVE_MIN_CTAS": min_ctas,
            },
        )
        signature = {
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "aligned_ptr": "*i32",
            "w_ptr": "*u8",
            "ws_pack_ptr": "*u8",
            "out_ptr": "*bf16",
            "tmap_ws_ptr": "*u8",
            "width": "i64",
            "depth": "i64",
            "held": "i64",
            "capacity": "i64",
            "num_tiles": "i64",
        }
        shared = _smem_bytes(stages, block_m, 4096, extra_bars=7)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    if kernel == "shared_up_swiglu_quant_sm100":
        bm = request.field("bm")
        stages = request.field("stages")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_SHARED_UP": 1,
                "EVOSERVE_BM": bm,
                "EVOSERVE_STAGES": stages,
            },
        )
        signature = {
            "a_ptr": "*fp8e4nv",
            "a_sc_ptr": "*u8",
            "w_ptr": "*fp8e4nv",
            "w_sc_ptr": "*u8",
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "tmap_ws_ptr": "*u8",
            "rows": "i64",
            "inter": "i64",
            "depth": "i64",
            "limit": "fp32",
        }
        shared = _smem_shared_up(stages, bm, split_k=False)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    if kernel == "shared_up_sk_sm100":
        bm = request.field("bm")
        stages = request.field("stages")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_SHARED_UP_SK": 1,
                "EVOSERVE_BM": bm,
                "EVOSERVE_STAGES": stages,
            },
        )
        signature = {
            "a_ptr": "*fp8e4nv",
            "a_sc_ptr": "*u8",
            "w_ptr": "*fp8e4nv",
            "w_sc_ptr": "*u8",
            "part_ptr": "*fp32",
            "tmap_ws_ptr": "*u8",
            "rows": "i64",
            "inter": "i64",
            "depth": "i64",
            "splits": "i64",
            "chunk_k": "i64",
        }
        shared = _smem_shared_up(stages, bm, split_k=True)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    if kernel == "shared_swiglu_quant_reduce_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={"EVOSERVE_KERNEL_SHARED_SWIGLU_REDUCE": 1},
        )
        signature = {
            "part_ptr": "*fp32",
            "h_codes_ptr": "*fp8e4nv",
            "h_scales_ptr": "*u8",
            "rows": "i64",
            "inter": "i64",
            "limit": "fp32",
            "splits": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature))
        return

    if kernel == "shared_down_combine_sm100":
        bm = request.field("bm")
        stages = request.field("stages")
        top = request.field("top")
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                "EVOSERVE_KERNEL_SHARED_DOWN_COMBINE": 1,
                "EVOSERVE_BM": bm,
                "EVOSERVE_STAGES": stages,
                "EVOSERVE_TOP": top,
            },
        )
        signature = {
            "a_ptr": "*fp8e4nv",
            "a_sc_ptr": "*u8",
            "w_ptr": "*fp8e4nv",
            "w_sc_ptr": "*u8",
            "prod_ptr": "*bf16",
            "out_ptr": "*bf16",
            "tmap_ws_ptr": "*u8",
            "rows": "i64",
            "width": "i64",
            "depth": "i64",
        }
        shared = _smem_shared_dn(stages, bm)
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    raise SystemExit(f"unknown moe_sm100 kernel {kernel!r}")
