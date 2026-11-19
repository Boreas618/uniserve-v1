"""The shared sources of UniServe's built-in kernel package.

A kernel source of the built-in kernel package (``crates/kernels/src``, beside
the module that compiles it) imports what several sources compile from here:

- :mod:`uniserve_kernels.dependent_launch`: the programmatic dependent launch
  prologue every Triton kernel that may launch dependently runs first;
- :mod:`uniserve_kernels.strided`: the address arithmetic of the tensor
  primitives' strided operands, and the launch words it takes;
- :mod:`uniserve_kernels.grouped_gemm`: the CuTe DSL computation the routed
  experts' grouped GEMMs (``gather_gemm`` and ``route_gemm``) share, which
  calls FlashInfer's pipelines and device functions;
- ``include/``, C++ headers a native source's units include: the C ABI
  headers, each operator's call structure (``uniserve_<operator>.h``) and what
  they share (``uniserve_abi.h``), generated from the call structures'
  definitions (``ops::abi``) and compared with them by the package's
  ``headers`` check (``cargo test -p kernels headers``);
  ``uniserve_cute_dsl.h``, what every CuTe DSL module's entry shares;
  ``uniserve_trtllm/cubins.h``, the cubin loader and load entry of the modules
  that launch trtllm-gen kernels; and ``uniserve_trtllm/routed_gemm.h``, the
  entry of the routed NVFP4 products, whose sources state what differs.

The compile environment (``crates/compile/python``) installs this library,
digests its files into every module's key and passes ``include/`` as the
include directory of every native compilation (``uniserve_compile.toolchain``).
"""
