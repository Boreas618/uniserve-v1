"""Build module for vectorized CUDA `vocab_unpad` cubin."""

from uniserve_compile import cuda

DTYPE_INFO = {
    "fp32": (4, "*fp32"),
    "bf16": (2, "*bf16"),
    "fp16": (2, "*fp16"),
}


def compile(request):
    raw_dtype = request.field("dtype")
    dtype_name = (
        raw_dtype["type"] if isinstance(raw_dtype, dict) else str(raw_dtype)
    ).lstrip("*")
    if dtype_name not in DTYPE_INFO:
        raise SystemExit(f"unsupported vocab_unpad dtype {dtype_name!r}")
    elem_bytes, ptr_ty = DTYPE_INFO[dtype_name]
    unit = cuda.Unit(
        source=request.package / "vocab_unpad.cu",
        standard="c++20",
        definitions={"UNISERVE_ELEM_BYTES": elem_bytes},
    )
    signature = {
        "gathered": ptr_ty,
        "out": ptr_ty,
        "rows": "i64",
        "width": "i32",
        "shard": "i32",
        "vocabulary": "i32",
        "ranks": "i32",
    }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(name="uniserve_vocab_unpad", warps=8, signature=signature),
    )
