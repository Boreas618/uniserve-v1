"""Build module for native PDL CUDA `compact_entries`."""

from evoserve_compile import cuda

VIEWS = 32

KERNELS = {
    "evoserve_compact_entries_u32": "*u32",
    "evoserve_compact_entries_u8": "*u8",
}


def signature_for(ptr_ty: str) -> dict[str, str]:
    """Each view's words, slots and layout in turn, then the step's."""
    sig: dict[str, str] = {}
    for i in range(VIEWS):
        sig[f"v{i}"] = ptr_ty
        sig[f"s{i}"] = "*u32"
        sig[f"unit_stride{i}"] = "i64"
        sig[f"slot_stride{i}"] = "i64"
        sig[f"units{i}"] = "i64"
        sig[f"entry{i}"] = "i64"
        sig[f"page{i}"] = "i64"
    sig.update(
        {
            "rows": "*u32",
            "cache_into": "*i32",
            "cache_from": "*i32",
            "token_count": "i64",
        }
    )
    return sig


def compile(request):
    name = str(request.field("KERNEL"))
    ptr_ty = KERNELS.get(name)
    if ptr_ty is None:
        raise ValueError(f"unknown compact_entries CUDA kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "compact_entries.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=1,
            signature=signature_for(ptr_ty),
            shared=0,
            pdl=True,
        ),
    )
