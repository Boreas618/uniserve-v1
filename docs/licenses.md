# Licenses

EvoServe is licensed under the Apache License, Version 2.0 ([LICENSE](../LICENSE)). This page states what each distribution of a release contains and under which licenses, the third-party code the source tree holds, the policy every third-party crate is checked against, the inventory of the crates and Python distributions each program is built with or installs, and the obligations of whoever distributes the GPL-licensed media component. [NOTICE](../NOTICE) carries the attributions the source requires.

## Distributions

| Distribution | Contents | License |
|---|---|---|
| Source release | The repository's tracked files at a revision (`git archive`) | Apache-2.0, except the third-party files [Third-party source](#third-party-source) lists, each under its own license |
| `evoserve` (Python distribution, `pyproject.toml`) | The `evoserve` and `evoserve-download` executables, and the sysroot `<prefix>/share/evoserve`: the packages' sources, the interface crates, the lockfile and the compile environment's project ([configuration](configuration.md#sysroot)) | Apache-2.0 (`License-Expression: Apache-2.0`, with LICENSE and NOTICE); the executables link the crates of [rust-evoserve](licenses/rust-evoserve.md) and [rust-evoserve-download](licenses/rust-evoserve-download.md) |
| `evoserve-media` (`backends/media/package`) | The `evoserve-media` executable and the FFmpeg 8.1.2 and libx264 shared libraries it links | GPL-3.0-or-later as a whole ([media component](#media-component)); its Rust crates are [rust-evoserve-media](licenses/rust-evoserve-media.md) |
| Tools built from the source release | `evoserve-eval` ([rust-evoserve-eval](licenses/rust-evoserve-eval.md)) and `evoserve-profile` | Apache-2.0 |

What a host installs or fetches at run time is not part of any distribution: EvoServe names it by a lock or a pin, and the host obtains it from its publisher under the publisher's license.

| Obtained at run time | By | License |
|---|---|---|
| The crates.io crates the sysroot's packages build into a deployment's module | Cargo, when a deployment's package is built ([rust-packages](licenses/rust-packages.md)) | Each crate's own, held to the base policy below |
| The compile environment's Python distributions | `uv sync --locked` of `backends/compile/python`, when an engine first compiles a kernel ([python-compile](licenses/python-compile.md)) | Each distribution's own; NVIDIA's CUDA, cuDNN, NCCL, NVSHMEM, cuSPARSELt and CUTLASS DSL wheels are under NVIDIA's proprietary license terms, which the host accepts by installing them |
| The compile environment's pinned sources (`backends/compile/python/src/evoserve_compile/pins/`) | The compile environment's fetcher, when a module that builds against them is compiled | DeepEP at `deepseek-ai/DeepEP` b306af06afd4: MIT; FastVideo at `hao-ai-lab/FastVideo` d4ed61cc7c81: Apache-2.0; NCCL 2.30.4 from the `nvidia-nccl-cu13` wheels: NVIDIA's license; the trtllm-gen kernel libraries the locked FlashInfer names: their publisher's terms |
| Mooncake (`libmooncake_store.so`, `libtransfer_engine.so`) | The Storage Server, which opens them with `dlopen` when a deployment uses Mooncake; the `mooncake_store` crate is built with its `dlopen` feature and links no Mooncake code | Apache-2.0 |
| The CUDA driver, CUPTI, NCCL and NIXL (`libnixl_capi.so`) | `backends/platform` and the Storage Server, which open the host's libraries at run time | Their publishers' |

A compile cache root holds modules compiled from the pinned sources, FlashInfer's and CUTLASS's sources and the trtllm-gen cubins, and linked against NCCL. Copying a populated root to another party (`compile_config.read_only_roots`) distributes those works in object form, under each one's license.

## Third-party source

The source tree holds these third-party files; NOTICE carries their attributions.

| Path | Origin | License |
|---|---|---|
| `backends/tensor/` | Derived from candle-core of [huggingface/candle](https://github.com/huggingface/candle) at `cfcbd7186d13` | MIT OR Apache-2.0 (`backends/tensor/LICENSE-MIT`, `backends/tensor/LICENSE-APACHE`) |
| `backends/tensor/src/cpu/erf.rs` | [statrs](https://github.com/statrs-dev/statrs), Copyright (c) 2016 Michael Ma | MIT |
| `packages/kernels/builtin-kernels/kernels/moe/sort_routing.cu` | Modified from TensorRT-LLM's `cpp/tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingKernel.cuh`, Copyright (c) 2022-2026 NVIDIA CORPORATION | Apache-2.0 |
| `packages/kernels/builtin-kernels/kernels/linear/nvfp4/nvfp4_gemm.py` | Modified from CUTLASS's CuTe DSL example `examples/python/CuTeDSL/blackwell/tutorial_gemm/nvfp4_gemm_0.py`, Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES | BSD-3-Clause, whose text the file carries |
| `packages/kernels/builtin-kernels/kernels/attention/tcgen05/unpaired-tile.patch` | A patch of FastVideo's `fastvideo-kernel/csrc/attention/block_sparse_kernel_blackwell.cuh`, which quotes its lines | Apache-2.0 |
| `tools/cases/scripts/vendor/vllm-v0.34.0-toy_proxy_server.py` | vLLM v0.34.0's `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`, one line changed, Copyright contributors to the vLLM project | Apache-2.0 |

Every other source file is EvoServe's, Apache-2.0. A kernel source that implements a published method or launches a library it does not carry (FlashInfer's launch code, FlashAttention-4, DeepEP's kernels, FastVideo's attention) states that library in its header and builds against the pinned or installed copy, which the tables above list.

## Policy

`just licenses` checks the policy with [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) and the inventory with `tools/release/licenses.py`:

- **Base licenses** ([`deny.toml`](../deny.toml), `[licenses]`): every crate the workspace builds with its default features, which is every crate of `evoserve`, `evoserve-download`, the tools and the sysroot's packages, has a license expression satisfiable by the allowed licenses alone: 0BSD, Apache-2.0 (also WITH LLVM-exception), BSD-2-Clause, BSD-3-Clause, BSL-1.0, CC0-1.0, CDLA-Permissive-2.0, ISC, MIT, MIT-0, MPL-2.0, Unicode-3.0, Unlicense and Zlib. No GPL, AGPL or LGPL license is allowed: Cargo links every crate statically. A crate that offers one only as an alternative is taken under a permissive alternative. A crate that builds bundled native code licensed apart from it is clarified in `deny.toml` (`onig_sys` builds Oniguruma, BSD-2-Clause).
- **MPL-2.0**: `option-ext` (in `evoserve-download` and `evoserve-eval`, through `dirs`) and `smartstring` (in the packages, through `serde-json-fmt`) are used unmodified from crates.io, where their source is published; a binary distribution that includes them states that.
- **Media component** ([`backends/media/deny.toml`](../backends/media/deny.toml)): the crates of `evoserve-media`, built with the `vendored` feature, may also carry GPL-2.0-or-later, GPL-3.0-or-later, LGPL-2.1-or-later or LGPL-3.0-or-later, the licenses a GPL-3.0-or-later work can combine; GPL-2.0-only, GPL-3.0-only and AGPL are not allowed.
- **Advisories**: no crate of the workspace, with every feature, has a RustSec vulnerability, unsound or yanked release; a crate the workspace depends on directly is not unmaintained. `deny.toml` lists each ignored advisory with its reason.
- **Sources**: every crate comes from crates.io, except the Mooncake Store bindings, from Mooncake's repository.
- **Duplicates**: several releases of one crate in the graph are reported as warnings.

## Inventory

`docs/licenses/` holds one generated table per program or environment: each crate or distribution, its version, its license and where it comes from.

| File | Covers |
|---|---|
| [rust-evoserve.md](licenses/rust-evoserve.md) | `evoserve`, built without its default features, as an installation builds it |
| [rust-evoserve-download.md](licenses/rust-evoserve-download.md) | `evoserve-download` |
| [rust-evoserve-eval.md](licenses/rust-evoserve-eval.md) | `evoserve-eval` |
| [rust-evoserve-media.md](licenses/rust-evoserve-media.md) | `evoserve-media`, built with the `vendored` feature |
| [rust-packages.md](licenses/rust-packages.md) | The sysroot's packages, for a deployment's `wasm32-unknown-unknown` module |
| [python-evoserve.md](licenses/python-evoserve.md) | The runtime dependencies of the `evoserve` distribution (none) |
| [python-compile.md](licenses/python-compile.md) | The compile environment, for `x86_64` and `aarch64` Linux and CPython 3.12 |

A Rust table lists every crate `cargo tree` resolves for the program's packages and features on `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`. A crate is `linked` when its code is in the program and `build` when only the build runs it (a build script's dependency or a procedural macro); `Native library` is the crate's `links` key, the native library it builds or binds. A Python table lists every distribution `uv export` selects from the lock for a machine, with the license the wheel's core metadata declares and the field it is declared in: `cuda-toolkit` is NVIDIA's metapackage of the CUDA wheels and declares none, and `quack-kernels` declares only its license file, the Apache License, Version 2.0.

Regenerate the tables after a change to `Cargo.lock`, a crate's manifest or a Python lock, from the repository's environment, which provides `packaging`:

```bash
.venv/bin/python -I tools/release/licenses.py --write
```

The script needs `cargo`, `uv` and access to the package index; `just licenses` runs it without `--write` and fails when a table differs from what the locks give.

## Media component

`evoserve-media` links FFmpeg 8.1.2, configured with `--enable-gpl --enable-version3 --enable-libx264`, and libx264 at commit `0480cb05`, so the package as a whole is licensed under the GNU GPL, version 3 or later (`backends/media/package/COPYING`); its NOTICE names the works it combines. The EvoServe sources it is built from remain Apache-2.0, which permits their combination into a GPL-3.0 work. The `evoserve` distribution contains none of it and starts it as a separate program; `tools/release/install_check.sh` checks that an installation of `evoserve` holds and links no GPL component.

Whoever conveys the media component in object form (its wheel, an installed environment, a container image holding it) conveys it under section 6 of the GPL, version 3:

- The Corresponding Source is the source release `tools/release/media_source.sh` makes from the revision the object code is built from: the media crate and the workspace crates it depends on, the lockfile, toolchain file and Cargo configuration, every crate `cargo vendor` places (with each crate's own license files), the FFmpeg and libx264 source archives `backends/media/sources.toml` pins, and the scripts that control the build (`backends/media/build.rs`, the package's `pyproject.toml` and `setup.py`).
- The Corresponding Source is offered from the same place as the object code, at no further charge, for as long as the object code is offered (section 6(d)), as `backends/media/package/CORRESPONDING-SOURCE` states; a distributor who cannot do so accompanies the object code with the source release itself (section 6(a)) or a written offer valid for three years (section 6(b)).
- The object code carries the license texts and notices: `COPYING`, `COPYING.GPLv2`, `LICENSE`, `NOTICE` and `CORRESPONDING-SOURCE` (`tools/release/media_check.sh` checks that an installation carries them).
- No further restriction is added to the recipients' rights under the GPL, version 3.

A user who builds the component from the repository or the source release (`pip install ./backends/media/package`) receives no object code from EvoServe, and none of these obligations arise until that user conveys what they built.
