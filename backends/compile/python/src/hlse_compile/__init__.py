"""The compile environment: what compiles a kernel source.

Python appears in the system only as the compiler of kernel sources. The
environment under ``backends/compile/python`` locks the compilers and the
external packages a kernel source imports; the compile cache
(``backends/compile``) reads its toolchain description once and runs every
compile job through it, and a source's build module states what is particular
to it: which kernel its constants compile, and how.

- :mod:`hlse_compile.__main__`: the ``hlse-compile`` program
  (``toolchain --json``, ``compile``, ``provision``);
- :mod:`hlse_compile.toolchain`: the toolchain description;
- :mod:`hlse_compile.request`: the compile request and the target's
  hardware facts (``targets.toml``);
- :mod:`hlse_compile.triton`: the Triton compile driver, which turns a
  kernel and its constants into ``module.cubin`` and ``metadata.json``;
- :mod:`hlse_compile.cute_dsl`: the CuTe DSL compile driver, which turns
  a build module's ``spec`` into a native ``module.so``;
- :mod:`hlse_compile.cuda`: the CUDA compile driver's routines, which a
  CUDA source's build module compiles its units with;
- :mod:`hlse_compile.fetch`: the pinned third-party sources (trtllm-gen's
  kernel libraries, DeepEP, NCCL's headers, FlashInfer's MegaMoE), one data
  file each under ``pins/``, fetched, verified and cached by one
  content-addressed pattern;
- :mod:`hlse_compile.trtllm`: the build of the sources that launch
  trtllm-gen kernels.
"""
