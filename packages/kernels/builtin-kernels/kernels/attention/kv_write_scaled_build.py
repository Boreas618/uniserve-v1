"""Build module for fused Blackwell PDL E4M3 KV-cache writes.

Source: `kv_write_scaled_cuda.cu`. `KERNEL` selects
`hlse_kv_write_scaled_bf16` or `hlse_kv_write_scaled_f32`, the write
of a step's rows, or `hlse_kv_commit_scaled`, the commit of a
verification's standing drafts.
"""

from hlse_compile import cuda

#: The views one `hlse_kv_commit_scaled` launch commits (`kCommitViews`).
VIEWS = 32


def _write(src_ptr: str) -> dict[str, str]:
    return {
        "key_src": src_ptr,
        "value_src": src_ptr,
        "key_entries": "*fp32",
        "value_entries": "*fp32",
        "slots": "*u32",
        "key_scales": "*fp32",
        "value_scales": "*fp32",
        "key_cache": "*u8",
        "value_cache": "*u8",
        "key_written": "*u8",
        "value_written": "*u8",
        "tokens": "i64",
        "key_row_stride": "i64",
        "value_row_stride": "i64",
        "page": "i32",
        "key_pages": "i64",
        "value_pages": "i64",
        "key_page_stride": "i64",
        "value_page_stride": "i64",
        "row_width": "i32",
        "span": "i32",
        "ahead": "i32",
    }


def _commit() -> dict[str, str]:
    signature: dict[str, str] = {}
    for view in range(VIEWS):
        signature[f"c{view}"] = "*u8"
        signature[f"s{view}"] = "*fp32"
        signature[f"e{view}"] = "*fp32"
        signature[f"l{view}"] = "i64"
    signature.update(
        {
            "written": "*u8",
            "rows": "*u32",
            "slots": "*u32",
            "committed": "*u32",
            "cache_from": "*i32",
            "tokens": "i64",
            "page": "i32",
            "units": "i64",
            "page_stride": "i64",
            "row_width": "i32",
        }
    )
    return signature


KERNELS = {
    "hlse_kv_write_scaled_bf16": _write("*bf16"),
    "hlse_kv_write_scaled_f32": _write("*fp32"),
    "hlse_kv_commit_scaled": _commit(),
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
