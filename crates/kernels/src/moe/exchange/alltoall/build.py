"""The build module of `expert_exchange`'s alltoall kernel.

One unit, every entry and the kernels, linked against the CUDA driver into a
native module.

The transport calls the driver's virtual-memory API directly. Every extent is a
launch value the kernels read from the call, so the module takes no constant
and one object serves every group; ``exchange.cu``'s create refuses a row that
is not whole 16-byte vectors, more than 64 ranks or more than 32 routes per
token.
"""

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(source=request.package / "exchange.cu", standard="c++17")
    cuda.native(request, [unit], libraries=["cuda"])
