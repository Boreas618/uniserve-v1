# The compile environment

The compile environment is the locked Python project through which the compile cache (`backends/compile`) compiles kernel sources. No serving process carries a Python interpreter: in a deployment Python appears here alone, in compile jobs, the processes an engine starts while it prepares, before its first serving step or an update's switch, each compiling one module its profile runs named that no root of the cache holds (`docs/architecture.md`, The compile cache). The engine never imports the environment, and the environment never runs on the serving path.

It is **not** the repository's `.venv`, which holds the `evoserve` executable with the development, test and evaluation tools; this one holds only what compiles a kernel, so a kernel source cannot depend by accident on a distribution another environment happens to have.

## Creating it

```text
uv sync --locked --project backends/compile/python
```

writes `backends/compile/python/.venv` (git-ignored) from `pyproject.toml` and `uv.lock` with an interpreter that meets `requires-python`, or brings an existing environment to the lock, and installs the environment's program, `evoserve-compile`, in its `bin` directory, together with the built-in kernel package's shared library `evoserve-kernels` (`backends/compile/python/kernels`, installed editable from the repository).

An engine finds the environment in its `evoserve` executable's sysroot (`compile::sysroot`, [configuration](../../../docs/configuration.md#sysroot)): `backends/compile/python` of the checkout a development build was compiled in, of the installation's `<prefix>/share/evoserve`, or of the directory `EVOSERVE_SYSROOT` names (`compile::PROJECT`, `backends/engine/src/modules/kernels.rs`). The engine's start runs the same `uv sync` itself as it makes its compile jobs (`compile::Environment::sync`), so a host with the sysroot, uv and an interpreter creates it unasked. Processes of one sysroot share the environment, on every host that mounts it, and sync it once per lock: a process holds an exclusive lock of `backends/compile/python/.venv.lock` (`flock`) while it decides and syncs, records the SHA-256 of the `uv.lock` it brought the environment to in `.venv/evoserve-synced-lock`, and leaves an environment that records the project's lock as it is. uv itself does not leave every environment at its lock unchanged: it reinstalls NVIDIA's aarch64 cuSPARSELt wheel, whose `WHEEL` file states the platform tag `manylinux2014_sbsa`, on every sync, and a process that lists the environment's distributions during that reinstall would find one without metadata. A `uv sync` run by hand while engines of the sysroot compile changes the environment under them; run it while nothing compiles, or let the next engine start sync it.

## A host without it

A host whose executable locates no sysroot that holds this project, or where uv cannot create the environment, compiles nothing, and that is no error by itself: its engines compute every key against the toolchain identity the first read-only root of the cache records (the root's `toolchain` file) and serve the modules the roots hold. A module the roots lack fails the start, or the update that needs it, naming the source and why the host compiles nothing. Such a host serves a deployment whose `compile_config.read_only_roots` names a root populated on a host of the same GPU model that has the environment (for example by running `evoserve serve <ADDRESS>` with that directory configured as `compile_config.writable_root`): the root holds every module the deployment's start loads and the `toolchain` record of the identity they were compiled with (`docs/configuration.md`, `compile_config`).

## The toolchain description

```text
evoserve-compile toolchain --json
```

prints what this environment compiles with, which the compile cache reads once per process (`compile::Environment::describe`) and hands back to every compile job in its request:

| entry | how it is found |
|---|---|
| `interpreter` | the environment's own interpreter, which runs every compile job |
| `driver` | the SHA-256 of this package's files (`evoserve_compile`: the compile drivers, the pins and the target description), read through `importlib.resources` |
| `drivers` | per-compiler-kind SHA-256 digests (`triton`, `cute_dsl`, `cuda`) covering only the driver files and pins relevant to each compiler kind |
| `kernels` | the built-in kernel package's shared library (`evoserve_kernels`, `backends/compile/python/kernels`), which kernel sources import or include: the SHA-256 of all its files (`digest`), the SHA-256 of its Python modules excluding C headers (`python_digest`, used by Triton), and the directory of the C ABI headers it ships (`include/`, generated from the operators' call structures by `cargo test -p ops --test headers`), which every native compilation passes as an include directory |
| `distributions` | every installed distribution and its version, through `importlib.metadata` |
| `triton`, `cute_dsl` | the versions of the locked `triton` and `nvidia-cutlass-dsl` distributions |
| `cuda` | the CUDA toolkit of the release the lock fixes (the release of the locked `nvidia-cuda-runtime`, such as `13.0`), through the `cudart-<release>` and `cuda-<release>` pkg-config modules NVIDIA's distribution packages register: its root, `nvcc`, include and library directories and the driver stub's directory; nvcc's version is read from the macros it predefines (`__CUDACC_VER_MAJOR__` and its siblings) |
| `cudnn` | cuDNN of the release the lock fixes (the major release of the locked `nvidia-cudnn-cu13`, such as `9`), as NVIDIA's distribution packages (`libcudnn9-dev-cuda-13`) install it on the host's default search paths: the host C++ compiler preprocesses an include of `cudnn_version.h`, whose line markers name its directory and whose macros its version, and resolves `libcudnn.so` on the linker's search path. A module links the library by its soname, and the serving process's loader finds the same file by the same default search, so no path is recorded in a module and none is patched at run time |
| `host_compiler` | the host C++ compiler the program `c++` names on the search path, resolved to its file |

A toolchain the host lacks is `{"missing": "<reason>"}` instead of `{"available": ...}`: a host without a CUDA toolkit still compiles Triton sources, and only a job of a source that needs the missing toolchain fails, naming the reason. The cache digests the description into a combined **toolchain identity** (`compile::Toolchain::identity`) and per-compiler-kind scoped identities (`compile::Toolchain::identity_for`): each kind's identity digests only that compiler's driver subset, kernel-library subset, compiler version(s), installed distributions, and path-normalized installation metadata, leaving out sysroot paths, venv shebang paths, and build timestamps. A module's key carries its compiler kind's scoped identity, so moving to another sysroot directory reuses every unchanged module, and editing a CUDA-only driver or C header leaves Triton modules cached. The writable root records both the combined and per-kind identities in its `toolchain` file as JSON.

## What it locks

| distribution | version | used by |
|---|---|---|
| `triton` | 3.7.1 | the Triton driver: `triton.compile` writes the cubin and its metadata |
| `nvidia-cutlass-dsl[cu13]` | 4.6.2 | the CuTe DSL driver: `cute.compile` and `export_to_c` write the host launcher that is linked into a native module |
| `flashinfer-python` | 0.6.18 | the trtllm-gen launch code (`paged_attention`'s trtllm-gen kernel, the routed NVFP4 products), the `moe_sort` and `moe_unpermute` sources, the MegaMoE kernel (the `megamoe` pin), and the CUTLASS headers `sparse_attention`'s SM90a module compiles against |
| `flash-attn-4[cu13]` | 4.0.0b30 | FlashAttention-4's forward pass, `dense_attention`'s kernel at `bf16` and `f16` |
| `urllib3`, `patch-ng` | 2.8.0, 1.19.1 | the pinned sources' fetcher and its patch of a staged copy |
| `torch` | 2.13.0 | required by FlashInfer and FlashAttention-4, and the ATen headers `frame_moments` compiles against; never imported by the compile drivers themselves |
| `evoserve-kernels` | the repository's | the built-in kernel package's shared library, which kernel sources import as they import Triton |

A kernel source states no toolchain version: the versions this lock fixes compile it, and the toolchain identity in its key records them.

## How a module is compiled

A compile job is one process,

```text
<interpreter> -m evoserve_compile compile
```

run in a workspace directory beside the module's temporary directory in the writable root, into which the cache has written the source's files at the paths the source names (`compile::Source`); `-m` puts the workspace first on the import path, so the source's modules import as any program's own. The compile request arrives as one JSON object on standard input (`evoserve_compile.request.Request`) and is the whole interface: a compilation reads no environment variable and looks nothing up, so what it builds is a function of the request and of the workspace's files, which is what the key digests.

| field | value |
|---|---|
| `kind` | the source's kind: `triton`, `cute_dsl` or `cuda` |
| `key` | the key the module is stored under, which the job's log names it by |
| `module`, `kernel` | the module the compilation imports from the workspace (a Triton program's kernel module, or a CuTe DSL or CUDA source's build module) and, for Triton, the `@triton.jit` function it compiles |
| `fields` | the constants the kernel's `launch` passed to `module(source, constants)`, by name: an integer, a float, a boolean, a name, a list of integers, or a type (`{"type": "*bf16", "aligned": true}`) for a Triton argument's launch type |
| `package` | the workspace, the compilation's working directory |
| `output` | the temporary directory the module's files are written into; a dot directory in it is the compilation's own scratch, removed before publication |
| `target` | the target's name and its architecture's hardware facts (`targets.toml`: capability, warp size, families, shared and tensor memory, the warpgroup matrix instructions, dependent launch, FP8), so a source states requirements instead of hardware facts; `str(target)` is its name |
| `jobs` | the compiler processes the compilation may run, `compile_config.max_jobs` |
| `cache` | the cache of pinned third-party sources, `pins` of the deployment's cache directory, which the compilation only reads |
| `misses` | the file the compilation records each pinned file it finds the cache lacking in, one JSON object a line (`{"pin": name, "files": [path, ...]}`) |
| `toolchain` | the toolchain description the cache read, as above |

The kind selects how a source states its compilation:

- **Triton**: no build code. The kernel is a `@triton.jit` function of the request's module, whose parameter list states the names and order of its arguments, and the constants state everything the list does not, by the names Triton's launch takes them by: each argument's launch type (an aligned argument being one Triton may assume a multiple of sixteen), each compile-time parameter's value (a value stated as a type is that Triton type), and `triton.compile`'s options (`num_warps`, `num_stages`, `num_ctas`, `maxnreg`, `enable_fp_fusion`). The kernel's `PDL` parameter is its programmatic dependent launch, true exactly when the constant is and the target has dependent launch. `evoserve_compile.triton` compiles with `triton.compile` on the target, which needs no GPU, and writes `module.cubin` and `metadata.json`, Triton's own metadata with the launch signature and the compile-time definitions added;
- **CuTe DSL**: the build module states `spec(request)`, returning the exported launcher's `name`, a `compile` callable (`cute_dsl.kernel(launcher, args, options)`: the source's own kernel, or a vendor's kernel class it constructs with an explicit configuration), the entry `unit` (the source's C++ file that defines the module's C entry) and optional preprocessor `definitions` of it by macro name. A compilation describes the launcher's runtime arguments with `cute_dsl.pointer(dtype, align)`, `cute_dsl.tensor(dtype, rank, leading, align)` (a fake device tensor whose extents and strides but the unit one are runtime words) and `cute_dsl.scalar(dtype)`, and reads tuning data among its files with `request.tuned(file)`, the first `[[configuration]]` whose `constants` the request's constants equal. `evoserve_compile.cute_dsl` states the target to the DSL, exports the launcher, compiles the entry unit (with the shared entry header `evoserve_cute_dsl.h` of the kernel library on its include path) and links it with the launcher and the CuTe DSL's dialect runtime into `module.so`;
- **CUDA**: the build module states `compile(request)`, which decides its translation units, their definitions and include directories and calls the CUDA driver's routines instead of writing a command line: `cuda.Unit` (one translation unit and what it is compiled with), `cuda.native` (units compiled into objects and linked into `module.so`, a native library launched through its C entries), `cuda.cubin` (one unit compiled into `module.cubin`, with its `metadata.json` written from a `cuda.Kernel`; a kernel launched with programmatic dependent launch is also compiled to PTX and refused, naming each offending instruction, its PTX line and the parameter it reaches, when it reads a pointer parameter other than those its `Kernel.constant` declares (model parameters and constant tables) or writes global memory before its `griddepcontrol.wait`, or reads such a parameter through the non-coherent read-only path after it, `evoserve_compile.pdl`), `cuda.objects` and `cuda.link` (the two steps of `native`), `cuda.scratch`, `cuda.includes` and `cuda.library`. Every compilation runs the description's nvcc at `-O3` for the target, compiles position-independent host code with the kernel library's `include/` (the generated C ABI headers and the shared entry headers) on its include path, runs at most `jobs` compiler processes at once, and prints each command and the compiler's whole output.

A native module that ships files beside itself reads them through its load entry, `evoserve_load` (`ops::compute::LOAD_ENTRY`), which `ops` calls with the module's directory once it has opened the library.

A job's standard output and error are its log, `.logs/<key>.log` in the writable root; a job that fails fails the start or the update that needed its module, with the log's last lines. A job that succeeds leaves its output to the cache, which writes the record `.committed` last, syncs every file and renames the temporary directory into place as the module's directory in one step. `python -m evoserve_compile` and `evoserve-compile` are one program.

## Pinned third-party sources

A source that builds against code it does not own names that code by a pin of `evoserve_compile.fetch` instead of carrying a copy. Every pin is one data file, `src/evoserve_compile/pins/<name>.toml`: its identity, the SHA-256 of a manifest listing each file with its own SHA-256, and its origin. The manifest is published beside the files or kept beside the pin's data file as `<name>.sha256`; every file is verified against it before use and cached content-addressed in the request's cache of pins (`<cache>/<identity>/<path>`), so a cached file is reused offline and one that does not verify is fetched again. The cache of pins is shared by every compile job of the host, and a job runs a package's code, so a job only reads it (`fetch.read_only`): a file the cache lacks, or holds with other content than the manifest states, is a miss, which the job records in its request's `misses` and fails with. The compile cache then runs `evoserve-compile provision` for each miss, which runs no package code and verifies each file as it places it, and runs the job again; so no job writes a file another job verified and uses. A build stages a cached file into its own scratch as a copy of its own, never a link to the cached file.

| pin | what | origin |
|---|---|---|
| `trtllm-gen-fmha` | TensorRT-LLM's FMHA cubins and generated table, as FlashInfer pins them | NVIDIA's kernel artifact repository, with its published `checksums.txt` |
| `trtllm-gen-bmm` | trtllm-gen's batched-GEMM cubins, table and export headers (the routed NVFP4 MoE products) | the same repository |
| `deepep` | DeepEP's elastic dispatch and combine kernels, deepseek-ai/DeepEP commit `b306af06afd4` | each file from the commit's raw tree |
| `nccl` | NCCL 2.30.4's headers, the device API DeepEP is built against, and its library, which a module that calls NCCL links against | the `nvidia-nccl-cu13==2.30.4` wheel of each machine the serving environment locks (the headers are the same in both, the library is the machine's); read out of the archive, which is not kept |
| `megamoe` | FlashInfer's fused MegaMoE CuTe DSL kernel | the `flashinfer-python` distribution this environment locks |
| `cutlass-nvfp4-gemm` | CUTLASS's CuTe DSL tutorial NVFP4 GEMM (`nvfp4_gemm_0.py`), the kernel of `nvfp4_gemm` | the CUTLASS examples among the data files of the `flashinfer-python` distribution this environment locks |
| `fastvideo` | FastVideo's block-sparse attention forward pass for data-center Blackwell (`sparse_attention`'s tcgen05 module), hao-ai-lab/FastVideo commit `d4ed61cc7c81`, with the project's licence | each file from the commit's raw tree |

```text
evoserve-compile provision PIN --cache DIR [--file NAME ...] [--all] [--jobs N] [--offline]
```

fetches the named files (`--all`: all of them; the FMHA library has 35 324 cubins) into a cache of pins, such as a deployment's `pins` before a host goes offline, and prints a JSON description of the pin; the compile cache runs it for what a job missed. A build calls the same functions with the request's cache: `fetch.fetch(pin, cache, names, jobs)`, `fetch.stage` and `fetch.apply_patch`, which applies a source's own unified diff to a staged copy and refuses one that does not apply. A pin of Python sources states in `packages` the directories of its files that are packages, and `fetch.load(pin, tree)` imports each from a build's staged copy under its directory's name, without adding to the interpreter's search path. `sparse_attention`'s tcgen05 module compiles a staged copy of the `fastvideo` pin with `unpaired-tile.patch` (`packages/kernels/builtin-kernels/kernels/attention/tcgen05`) applied. A pin of C++ sources states what a compilation against it is given, so no build restates the layout of a tree it does not own: its include roots (`include`, `fetch.includes(pin, tree)`), the shared library a module that calls it links against (`library`, `fetch.library(pin, tree)`, which `cuda.link` takes in `shared`: the module needs the library by the soname the file states), and how upstream compiles its sources (`[compile]`, options of a `cuda.Unit`, each with its provenance in the data file). A pin whose files differ between machines, as a native library does, states its identity and origin per machine (`[machine.<name>]`, by Python's `platform.machine()`), each with its own manifest `<name>.<machine>.sha256`. A header set a locked distribution installs (ATen's in `torch`, CUTLASS in `flashinfer-python`) is not pinned again, since the lock fixes the distribution's content by its wheel's hash: `fetch.installed(distribution, path)` names where the distribution installs it.

### The trtllm-gen sources

`evoserve_compile.trtllm` is the one statement of what the sources compiling FlashInfer's TensorRT-LLM code share (`paged_attention`'s trtllm-gen kernel, the MoE combine and the routed NVFP4 products): FlashInfer's data tree (found through the locked distribution's metadata) and its include directories, the vendor's compile definitions, the translation units of each part of the launch code with the definitions it is compiled with (`COMBINE`, `FMHA`, `ROUTED_GEMM`), copying a pinned trtllm-gen library into a scratch directory, and the one build routine, `build`, which hands a source's entry unit and the launch code's units to the CUDA driver (`cuda.native`), linked with the driver API into `module.so`. A source's kernels are selected from the library's generated table by the options the table states they were built with, never by their names: `fmha_table` and `bmm_table` read the two libraries' tables into typed kernels (an enumerated option as its vendor enumeration and value, read from the vendor's own headers by `enumerations`), and `select` keeps the kernels built with every option a build module states (a literal, `Enum::Name` for an enumerator, or a list of either) for one of the target's architecture families; `publish` publishes their cubins. The attention kernel states its options as a function of its constants; the routed NVFP4 products state theirs in their build modules (`SELECTED`), and their whole build, `build_routed_gemm`, is the helper's: `gather_gemm_nvfp4` and `route_gemm_nvfp4` call it with what differs between them, over one shared entry, `evoserve_trtllm/routed_gemm.h` in `evoserve_kernels`. The launch code compiles against the staged library with nvcc alone, without a GPU. A module publishes the cubins its constants can select under `cubins/` (`CUBINS`, which the build defines as the launch code's cubin path), each only after `publish` verified it against the hash the library's table states for its kernel; at run time the launch code loads them through `flashinfer::trtllm_cubin_loader::getCubin`, which the kernel library's shared cubin loader defines (`evoserve_trtllm/cubins.h`) over the directory `ops` hands the module's load entry.
