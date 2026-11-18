"""The build module of `frame_moments`' native kernel.

``moments.cu`` is compiled against ATen's headers into ``module.so``, whose
entry ``uniserve_launch`` runs one call. The unit reuses ATen's Welford
operator and block reduction from the headers the compile environment's locked
torch distribution installs (``torch/include``), header only: the module links
nothing of torch. Host code is compiled without contraction, so its
expressions round as PyTorch's do. The module states no constant: every extent
and the epsilon travel in the call.
"""

from uniserve_compile import cuda, fetch
from uniserve_compile.request import Request

#: The module's one translation unit.
SOURCE = "moments.cu"


def compile(request: Request) -> None:
    """Compile ``moments.cu`` into ``module.so``."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        includes=[fetch.installed("torch", "torch/include")],
        host_contraction=False,
    )
    cuda.native(request, [unit])
