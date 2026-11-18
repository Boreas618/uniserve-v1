"""The build module of `moe_unpermute`'s kernel.

Trtllm-gen's combine kernel, compiled from the FlashInfer distribution's
sources (``uniserve_compile.trtllm.COMBINE``) into a native module with
``entry.cpp``, the module's C entry, in front of it.

The kernel reads every extent, the element types and the routes' row
convention at launch, so the module takes no constant and one object serves
every combine. The sources come from the FlashInfer distribution the compile
environment locks: the kernel is NVIDIA's.
"""

from uniserve_compile import trtllm


def compile(request):
    trtllm.build(request, trtllm.COMBINE, "entry.cpp")
