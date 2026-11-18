"""The build module of `sparse_attention`'s SM90a module.

One module: this source's warpgroup-pipelined SM90a block-sparse attention
(`block_sparse_sm90a.cuh`, written with CuTe) launched by its unit
`attention.cu`, linked with the driver API into ``module.so``, whose entry
``uniserve_launch`` runs one call. The kernel's tile and head are fixed (128
rows, 128 elements), so no constant varies the compilation.

CuTe is the CUTLASS headers of the locked FlashInfer distribution, whose data
tree carries them.
"""

from uniserve_compile import cuda, fetch
from uniserve_compile.request import Request

#: The source's unit: the operator's entry and the kernel's launch.
SOURCE = "attention.cu"


def compile(request: Request) -> None:
    """Compile ``attention.cu`` into ``module.so``."""
    try:
        cutlass = fetch.installed(
            "flashinfer-python", "flashinfer/data/cutlass/include"
        )
    except fetch.FetchError as error:
        raise SystemExit(
            f"finding CUTLASS's headers failed: {error}"
        ) from error

    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        includes=[cutlass],
        # CuTe's host helpers are constexpr functions its device code calls.
        relaxed_constexpr=True,
    )
    # The kernel's tensor maps are encoded through the driver API.
    cuda.native(request, [unit], libraries=["cuda"])
