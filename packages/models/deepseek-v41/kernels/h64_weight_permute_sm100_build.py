"""Build module for DeepSeek-V4.1 H64 load-time weight permutations."""

from hlse_compile import cuda


def compile(request):
    """Compile the requested H64 load-time weight permutation cubin."""
    kernel = request.field("kernel")
    source = request.package / "h64_weight_permute_sm100.cu"

    if kernel == "permute_h64_wq_b_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_KERNEL_PERMUTE_H64_WQ_B": 1},
        )
        signature = {
            "raw_weight_ptr": "*u8",
            "raw_scale_ptr": "*u8",
            "weight_ptr": "*u8",
            "scale_ptr": "*u8",
            "k_dim": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=0, pdl=False),
        )
        return

    if kernel == "permute_h64_wo_a_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_KERNEL_PERMUTE_H64_WO_A": 1},
        )
        signature = {
            "raw_weight_ptr": "*u8",
            "raw_scale_ptr": "*u8",
            "weight_ptr": "*u8",
            "scale_ptr": "*u8",
            "rows": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=0, pdl=False),
        )
        return

    raise SystemExit(f"unknown h64_weight_permute_sm100 kernel {kernel!r}")
