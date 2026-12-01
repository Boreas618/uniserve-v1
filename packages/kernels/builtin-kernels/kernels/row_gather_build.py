"""Build module for vectorized 16-byte Blackwell PDL row-gather CUDA kernels."""

from evoserve_compile import cuda

ID_TYPES = {
    "evoserve_row_gather_u32_u128": "*u32",
    "evoserve_row_gather_i32_u128": "*i32",
    "evoserve_row_gather_i64_u128": "*i64",
}

ELEM_GATHER_TYPES = {
    "evoserve_elem_gather_u32_b1": ("*u32", "*u8"),
    "evoserve_elem_gather_u32_b2": ("*u32", "*u16"),
    "evoserve_elem_gather_u32_b4": ("*u32", "*u32"),
    "evoserve_elem_gather_u32_b8": ("*u32", "*u64"),
    "evoserve_elem_gather_i64_b1": ("*i64", "*u8"),
    "evoserve_elem_gather_i64_b2": ("*i64", "*u16"),
    "evoserve_elem_gather_i64_b4": ("*i64", "*u32"),
    "evoserve_elem_gather_i64_b8": ("*i64", "*u64"),
}

BATCHED_GATHER_TYPES = {
    "evoserve_batched_row_gather_u32_u256": "*u32",
    "evoserve_batched_row_gather_i64_u256": "*i64",
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name in ID_TYPES:
        signature = {
            "ids": ID_TYPES[name],
            "table": "*u8",
            "out": "*u8",
            "tokens": "i64",
            "row_bytes": "i64",
            "first": "i64",
            "table_rows": "i64",
            "tiles_per_row": "i64",
            "clamp_neg": "i32",
        }
    elif name in ELEM_GATHER_TYPES:
        id_ty, elem_ty = ELEM_GATHER_TYPES[name]
        signature = {
            "ids": id_ty,
            "src": elem_ty,
            "out": elem_ty,
            "count": "i64",
            "src_len": "i64",
        }
    elif name in BATCHED_GATHER_TYPES:
        signature = {
            "ids": BATCHED_GATHER_TYPES[name],
            "src": "*u8",
            "out": "*u8",
            "outer": "i64",
            "count": "i64",
            "src_rows": "i64",
            "row_bytes": "i64",
            "tiles_per_row": "i64",
        }
    else:
        raise ValueError(f"unknown row_gather kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "row_gather_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=8, signature=signature, shared=0, pdl=True
        ),
    )
