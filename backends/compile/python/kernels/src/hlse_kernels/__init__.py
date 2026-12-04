"""The shared sources of HLSE's built-in kernel package.

A kernel source of the built-in kernel package
(``packages/kernels/builtin-kernels/kernels``, beside the module that compiles
it) imports what several sources compile from here:

- :mod:`hlse_kernels.dependent_launch`: the programmatic dependent launch
  prologue every Triton kernel that may launch dependently runs first;
- :mod:`hlse_kernels.strided`: the address arithmetic of the tensor
  primitives' strided operands, and the launch words it takes;
- ``include/``, C++ headers a native source's units include: the C ABI
  headers, each operator's call structure (``hlse_<operator>.h``) and what
  they share (``hlse_abi.h``), generated from the call structures'
  definitions (``ops::abi``) and compared with them by the package's
  ``headers`` check (``cargo test -p kernels headers``);
  ``hlse_cute_dsl.h``, what every CuTe DSL module's entry shares;
  and ``hlse_trtllm/cubins.h``, the cubin loader and load entry of the
  modules that launch trtllm-gen kernels.

The compile environment (``backends/compile/python``) installs this library,
digests its files into every module's key and passes ``include/`` as the
include directory of every native compilation (``hlse_compile.toolchain``).
"""
