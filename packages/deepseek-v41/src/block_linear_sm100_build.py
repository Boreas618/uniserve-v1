"""Build module for Blackwell sm_100a tcgen05 MXFP8 dense/grouped cubins."""

from uniserve_compile import cuda


def compile(request):
    """Compile the requested block_linear_sm100.cu kernel into module.cubin."""
    kernel = str(request.field("kernel"))
    source = request.package / "block_linear_sm100.cu"

    if kernel == "block_linear_tcgen05_sm100":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"block_linear_sm100 requires a Blackwell target with tcgen05 "
                f"tensor memory, not {request.target.name}"
            )
        bm = int(request.field("bm"))
        stages = int(request.fields.get("stages", 3))
        split_k = 1 if bool(request.field("split_k")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "UNISERVE_KERNEL_BLOCK_LINEAR_TCGEN05": 1,
                "UNISERVE_BM": bm,
                "UNISERVE_STAGES": stages,
                "UNISERVE_SPLIT_K": split_k,
            },
        )
        signature = {
            "a_ptr": "*fp8e4nv",
            "a_sc_ptr": "*u8",
            "w_ptr": "*fp8e4nv",
            "w_sc_ptr": "*u8",
            "out_ptr": "*bf16",
            "part_ptr": "*fp32",
            "tmap_ws_ptr": "*u8",
            "rows": "i64",
            "width": "i64",
            "depth": "i64",
            "a_pitch": "i64",
            "s_pitch": "i64",
            "out_pitch": "i64",
            "groups": "i64",
            "splits": "i64",
            "chunk_k": "i64",
        }
        shared = stages * (16384 + bm * 128 + 1024) + 128
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 6, signature, shared=shared)
        )
        return

    if kernel == "linear_sum_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"UNISERVE_KERNEL_LINEAR_SUM": 1},
        )
        signature = {
            "part_ptr": "*fp32",
            "out_ptr": "*bf16",
            "count": "i64",
            "splits": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    if kernel == "linear_sum_quant_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"UNISERVE_KERNEL_LINEAR_SUM_QUANT": 1},
        )
        signature = {
            "part_ptr": "*fp32",
            "out_codes_ptr": "*fp8e4nv",
            "out_scales_ptr": "*u8",
            "count": "i64",
            "splits": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    raise SystemExit(f"unknown block_linear_sm100 kernel {kernel!r}")
