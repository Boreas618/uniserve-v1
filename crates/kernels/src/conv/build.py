"""The build module of `conv`'s cuDNN kernel: `conv.cu` compiled against
cuDNN's headers and linked with its library into ``module.so``, whose entry
``uniserve_launch`` runs one call.

The constants are the kernel's (`crates/kernels/src/conv/mod.rs`): cuDNN's
data types of the input, the filter and the output, defined by their own names
(``UNISERVE_CONV_INPUT``, ``UNISERVE_CONV_WEIGHT``, ``UNISERVE_CONV_OUTPUT``).
Every extent, the window, the groups, the direction, the bias, the TF32
permission and the storage order travel in the call.
"""

from uniserve_compile import cuda
from uniserve_compile.request import Request

#: The module's one translation unit.
SOURCE = "conv.cu"


def compile(request: Request) -> None:
    """Compile ``conv.cu`` for the request's element types into ``module.so``."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cudnn"])
