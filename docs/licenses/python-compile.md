<!-- Third-party license inventory (enforced by `cargo-deny` via `just licenses`). -->

# Compile environment

The compile environment (`backends/builder/python`), which an engine creates with `uv sync --locked` from the installed sysroot the first time it compiles a kernel: the compilers and the libraries kernel sources import, installed from the package index on the host that compiles. HLSE does not redistribute them.

60 distributions.

| Distribution | Version | License | Declared by | Machines |
|---|---|---|---|---|
| apache-tvm-ffi | 0.1.15.post2 | Apache 2.0 | License | x86_64, aarch64 |
| certifi | 2026.10.23 | MPL-2.0 | License | x86_64, aarch64 |
| charset-normalizer | 3.5.2 | MIT | License | x86_64, aarch64 |
| click | 8.5.0 | BSD-3-Clause | License-Expression | x86_64, aarch64 |
| cuda-bindings | 13.4.4 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| cuda-core | 1.2.2 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| cuda-pathfinder | 1.8.5 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| cuda-python | 13.4.4 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| cuda-tile | 1.7.0 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| cuda-toolkit | 13.0.3.0 | not declared |  | x86_64, aarch64 |
| einops | 0.8.2 | MIT | License | x86_64, aarch64 |
| filelock | 4.2.8 | MIT | License-Expression | x86_64, aarch64 |
| flash-attn-4 | 4.0.0b30 | BSD 3-Clause License | License | x86_64, aarch64 |
| flashinfer-python | 0.7.3 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| fsspec | 2026.9.0 | BSD-3-Clause | License-Expression | x86_64, aarch64 |
| idna | 3.20 | BSD-3-Clause | License-Expression | x86_64, aarch64 |
| jinja2 | 3.1.6 | BSD License | Classifier | x86_64, aarch64 |
| markupsafe | 3.0.4 | BSD-3-Clause | License-Expression | x86_64, aarch64 |
| mpmath | 1.3.0 | BSD | License | x86_64, aarch64 |
| nccl-extensions | 0.2.0 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| nccl4py | 0.6.0 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| networkx | 3.7 | BSD-3-Clause | License-Expression | x86_64, aarch64 |
| ninja | 1.13.2 | Apache-2.0 | License-Expression | x86_64, aarch64 |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | License-Expression | x86_64, aarch64 |
| nvidia-cublas | 13.1.1.3 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-cuda-cupti | 13.0.85 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cuda-nvrtc | 13.0.88 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cuda-runtime | 13.0.96 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-cudnn-cu13 | 9.20.0.48 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-cudnn-frontend | 1.33.0 | Apache-2.0 AND MIT | License | x86_64, aarch64 |
| nvidia-cufft | 12.0.0.61 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cufile | 1.15.1.6 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-curand | 10.4.0.35 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cusolver | 12.0.4.66 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cusparse | 12.6.3.3 | LicenseRef-NVIDIA-Proprietary | License | x86_64, aarch64 |
| nvidia-cusparselt-cu13 | 0.8.1 | NVIDIA Proprietary Software | License | x86_64, aarch64 |
| nvidia-cutlass-dsl | 4.8.0 | Other/Proprietary License | Classifier | x86_64, aarch64 |
| nvidia-cutlass-dsl-libs-base | 4.8.0 | Other/Proprietary License | Classifier | x86_64, aarch64 |
| nvidia-cutlass-dsl-libs-core | 4.8.0 | Other/Proprietary License | Classifier | x86_64, aarch64 |
| nvidia-cutlass-dsl-libs-cu12 | 4.8.0 | Other/Proprietary License | Classifier | x86_64, aarch64 |
| nvidia-cutlass-dsl-libs-cu13 | 4.8.0 | Other/Proprietary License | Classifier | x86_64, aarch64 |
| nvidia-ml-py | 13.615.71 | BSD | License | x86_64, aarch64 |
| nvidia-nccl-cu13 | 2.29.7 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-nvjitlink | 13.4.92 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-nvshmem-cu13 | 3.4.5 | LicenseRef-NVIDIA-Proprietary | License-Expression | x86_64, aarch64 |
| nvidia-nvtx | 13.0.85 | Apache 2.0 | License | x86_64, aarch64 |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | License-Expression | x86_64, aarch64 |
| patch-ng | 1.19.1 | MIT | License | x86_64, aarch64 |
| protobuf | 6.33.6 | 3-Clause BSD License | License | x86_64, aarch64 |
| quack-kernels | 0.6.5 | the wheel's LICENSE | License-File | x86_64, aarch64 |
| requests | 2.34.2 | Apache-2.0 | License | x86_64, aarch64 |
| setuptools | 84.2.1 | MIT | License-Expression | x86_64, aarch64 |
| sympy | 1.14.0 | BSD | License | x86_64, aarch64 |
| tabulate | 0.10.0 | MIT | License-Expression | x86_64, aarch64 |
| torch | 2.13.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT | License-Expression | x86_64, aarch64 |
| torch-c-dlpack-ext | 0.1.5 | Apache Software License | Classifier | x86_64, aarch64 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | License | x86_64, aarch64 |
| triton | 3.7.1 | MIT License | Classifier | x86_64, aarch64 |
| typing-extensions | 4.16.0 | PSF-2.0 | License-Expression | x86_64, aarch64 |
| urllib3 | 2.8.0 | MIT | License-Expression | x86_64, aarch64 |
