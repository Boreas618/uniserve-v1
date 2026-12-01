"""Build module for fused Blackwell PDL E4M3 KV-cache writes.

Source: `kv_write_scaled_cuda.cu`. `KERNEL` selects
`evoserve_kv_write_scaled_bf16` or `evoserve_kv_write_scaled_f32`.
"""

from evoserve_compile import cuda


def _signature(src_ptr: str) -> dict[str, str]:
    return {
        "key_src": src_ptr,
        "value_src": src_ptr,
        "slots": "*u32",
        "key_scales": "*fp32",
        "value_scales": "*fp32",
        "key_cache": "*u8",
        "value_cache": "*u8",
        "key_initialized": "*u8",
        "value_initialized": "*u8",
        "tokens": "i64",
        "key_row_stride": "i64",
        "value_row_stride": "i64",
        "page": "i32",
        "key_pages": "i64",
        "value_pages": "i64",
        "key_page_stride": "i64",
        "value_page_stride": "i64",
        "row_width": "i32",
    }


KERNELS = {
    "evoserve_kv_write_scaled_bf16": _signature("*bf16"),
    "evoserve_kv_write_scaled_f32": _signature("*fp32"),
}


def compile(request):
    name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "kv_write_scaled_cuda.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=8,
            signature=KERNELS[name],
            pdl=True,
        ),
    )
