"""The build module of `dense_attention`'s FP32 kernel.

One set of constants -> one module: `dense.cu` compiled with the call's mask
and sequence layout and linked with cuBLASLt into ``module.so``, whose entry
``uniserve_launch`` runs one call. The compile cache compiles it by calling
:func:`compile` with the compile request.

The constants are the kernel's (`crates/kernels/src/attention/dense.rs`):

- ``mask``: ``causal`` or ``dense``, compiled in as the ``uniserve_mask``
  enumerator of that name (``UNISERVE_MASK``);
- ``sequences``: whether a call carries ``[batch + 1]`` sequence offsets
  (``UNISERVE_SEQUENCES``); a call without them attends one sequence.
"""

from uniserve_compile import cuda
from uniserve_compile.request import Request

#: The module's one translation unit.
SOURCE = "dense.cu"


def compile(request: Request) -> None:
    """Compile ``dense.cu`` for the request's constants into ``module.so``."""
    mask = request.field("mask")
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        definitions={
            "UNISERVE_MASK": f"UNISERVE_MASK_{mask.upper()}",
            "UNISERVE_SEQUENCES": request.field("sequences"),
        },
    )
    # The two products are cuBLASLt's.
    cuda.native(request, [unit], libraries=["cublasLt"])
