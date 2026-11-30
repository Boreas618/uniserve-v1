"""Build module for native PDL CUDA `compact_entries`."""

from evoserve_compile import cuda

VIEWS = 32

KERNELS = {
    "evoserve_compact_entries_u32": "*u32",
    "evoserve_compact_entries_u8": "*u8",
}


def signature_for(ptr_ty: str) -> dict[str, str]:
    sig: dict[str, str] = {}
    for i in range(VIEWS):
        sig[f"v{i}"] = ptr_ty
    for i in range(VIEWS):
        sig[f"l{i}"] = "i64"
    sig.update(
        {
            "rows": "*u32",
            "slots": "*u32",
            "cache_into": "*i32",
            "cache_from": "*i32",
            "unit_stride": "i64",
            "slot_stride": "i64",
            "units": "i64",
            "token_count": "i64",
            "entry": "i64",
            "page": "i64",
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
            constant=(),
        ),
    )
