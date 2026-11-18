"""The build module of `moe_sort`'s kernel.

The C entry and TensorRT-LLM's routing pipeline, linked into a native module.

The kernels read every extent at launch, so the module takes no constant and
one object serves every sort.
"""

from uniserve_compile import cuda


def compile(request):
    units = [
        cuda.Unit(source=request.package / name, standard="c++17")
        for name in ("entry.cpp", "routing.cu")
    ]
    cuda.native(request, units)
