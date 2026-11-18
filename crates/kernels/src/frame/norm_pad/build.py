"""The build module of `frame_norm_pad`'s native kernel.

``norm_pad.cu`` is compiled into ``module.so``, whose entry
``uniserve_launch`` runs one call. Host code is compiled without contraction,
so its expressions round as PyTorch's do. The module states no constant: the
storage order, the normalization branch and every extent travel in the call.
"""

from uniserve_compile import cuda
from uniserve_compile.request import Request

#: The module's one translation unit.
SOURCE = "norm_pad.cu"


def compile(request: Request) -> None:
    """Compile ``norm_pad.cu`` into ``module.so``."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        host_contraction=False,
    )
    cuda.native(request, [unit])
