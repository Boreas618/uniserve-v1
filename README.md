# EvoServe

EvoServe is a Rust inference serving system for large language models and video-with-audio diffusion models on NVIDIA Hopper and Blackwell GPUs. No serving process embeds a Python interpreter: Rust owns the control plane, storage, scheduling, CUDA execution, and numerical runtime, while models, protocols, schedules, runners, probes, and controllers run as sandboxed WebAssembly packages.

## Architecture

EvoServe is organized into three strict layers linked by a shared SDK ([docs/architecture.md](docs/architecture.md)):

| Layer | Location | Responsibility |
| --- | --- | --- |
| **Verified core** | `core/` (`evoserve-core`) | Pure, `unsafe`-free state machines (`BufferPool`, `DeviceStorage`, `Updater`, `Contexts`, `Scheduler`/`Executor`, `Registry`/`Handles`, `Connections`, `Requests`). Depends only on `vstd`, `verus_builtin`, and `verus_builtin_macros`. |
| **Cross-layer SDK** | `sdk/` (`evoserve`, `proto`, `service`, `storage`) | Contracts shared across native backends and WebAssembly packages: public package interface (`sdk/evoserve`), Protobuf/IPC schemas (`sdk/proto`), host/framing services (`sdk/service`), and buffer-pool/manifest protocols (`sdk/storage`). |
| **Native backends** | `backends/` (`daemon`, `engine`, `registry`, `storage-server`, `platform`, `tensor`, `ops`, `nn`, `compile`, `download`, `media`) | OS sockets and shared-memory buffers, Storage Server and Transfer Server (CUDA VMM, host tier, NIXL/Mooncake RDMA), CUDA streams/graphs/NCCL, `wasmtime` package runtime (`backends/registry`), kernel compilation cache, checkpoint download, tokenization/parsing, and media codecs. |
| **WebAssembly packages** | `packages/` (`builtins`, `layers`, `chat`, `models/*`, `protocols/*`, `schedules/*`, `allocators/*`, `runners/*`, `probes/*`, `controllers/*`, `kernels/*`) | Every model (`qwen3`, `qwen3-vl`, `qwen36` with its MTP drafter, `qwen4-exp`, `deepseek-v41` with its DSpark drafter, `minimax-h3`), shared neural layers (`packages/layers`) and chat formats (`packages/chat`), protocol handler (`http-api`, `openai`, `sql-query`, `telemetry`, `dynamo`, `kv-events`), schedule (`arrival`, `pd-schedule`, `priority`, `hierarchical`, …), allocator (`slab`, `bands`), runner (`graph-runner`), probe (`request-probes`, `step-probes`, `latency`), controller (`chunk`, `layout`, `agreement`, `trial`), and kernel package (`accept`, `builtin-kernels`), executed on one `wasmtime` path (`evoserve-builtins` + deployment module). |

Each node runs two processes from the single `evoserve` binary:

- **`evoserve serve` (daemon)** — owns listening sockets, shared-memory connection buffers, durable request records, and the Storage Server (`backends/storage-server`). It executes no package code (`wasmtime` is absent from `daemon`) and upgrades in place via `exec` without dropping connections, records, or cached blocks.
- **`evoserve engine`** — spawned by the daemon per epoch; owns CUDA contexts, communicators, compiled kernels, captured graphs, and the WebAssembly `Registry`. Configuration and code updates launch a new generation or epoch on trial and switch without failing in-flight requests ([docs/admin.md](docs/admin.md)).

## Formal Verification

The shipped source files in `core/src/` are verified directly in place under Verus with zero `assume`, `admit`, `external_body`, `unsafe`, or `serde`, and zero duplicate model copies. One command verifies the whole crate; [tools/verification/README.md](tools/verification/README.md) publishes its count for a stated revision and Verus release, and what each model's proof covers:

```bash
VERUS_THREADS=16 tools/verification/scripts/verus_core.sh
```

Every core machine also carries:

- **Unbounded TLAPS safety proofs** (`9/9` models, `0` failed obligations).
- **Bidirectional TLC ↔ Rust cross-checks and dual-side hazards** (`8/8` state-machine suites: Rust traces accepted by TLC, TLC traces driving shipped Rust with exact output agreement, and every hazard breaking its invariant on both the TLA+ and Rust sides).

## Requirements

| Component | Requirement |
| --- | --- |
| OS / Arch | Linux on `x86_64` or `aarch64` |
| GPU | NVIDIA Hopper or Blackwell (validated on H200, GB200, RTX PRO 6000 Blackwell) |
| CUDA / NCCL / CUPTI | CUDA 13+, `libnccl.so.2` ≥ 2.30.4, `libcupti.so.13` ≥ 13.4.92 on the default loader path |
| Media component (optional) | `evoserve-media`, for video generation and its audio and video inputs (image inputs need none): a package of its own under the GPL-3.0-or-later, whose build compiles FFmpeg 8.1.2 and libx264 from source (a C compiler, `make`, `nasm` on x86-64) ([backends/media/README.md](backends/media/README.md)) |
| Build tools | `rustup` (toolchain and `wasm32-unknown-unknown` pinned by `rust-toolchain.toml`), `libclang` ≥ 18, `uv`, Python 3.12 (for kernel compilation and Python tests) |

For multi-host RDMA KV transfers, see [docs/nixl.md](docs/nixl.md) and [docs/mooncake.md](docs/mooncake.md).

## Installation

EvoServe installs into a Python environment, a prefix the serving user can write. From the repository root:

```bash
rustup toolchain install
uv venv --python /usr/bin/python3.12 /opt/evoserve
uv pip install --python /opt/evoserve/bin/python .
export PATH=/opt/evoserve/bin:$PATH
cargo fetch --manifest-path "$(evoserve sysroot)/Cargo.toml"
# For video generation, the media component beside it:
# uv pip install --python /opt/evoserve/bin/python ./backends/media/package
```

The installation holds the executables in `/opt/evoserve/bin` and their sysroot in `/opt/evoserve/share/evoserve`: the built-in packages, the packages a deployment composes, and the compile environment's project, which the engines create on their first kernel compile. `evoserve sysroot` prints it. The installation depends on no checkout: the repository it was installed from can be moved, edited or removed. `cargo fetch` puts the registry crates the packages build with into Cargo's cache, from which the engines build every package module offline ([docs/configuration.md](docs/configuration.md#sysroot)).

For development, from the repository root:

```bash
rustup toolchain install
uv sync --locked --python /usr/bin/python3.12 --extra dev --extra test
# Add --extra gpu for GPU/FastH3 Python dependencies
# Add --extra media for the media component (video generation)
```

`uv run evoserve ...` builds and runs the `evoserve` binary in `.venv`, an editable install: a development build, which serves this checkout as its live source, as every Cargo build of `evoserve` here does (`target/release/evoserve`). `EVOSERVE_SYSROOT=<directory>` names another sysroot for any build. Native libraries (NVIDIA driver, NCCL, CUPTI) are discovered through the standard loader paths; see [backends/compile/python/README.md](backends/compile/python/README.md) for the compile environment.

EvoServe serves text, and chat with image inputs (PNG, JPEG, WebP and GIF, decoded in the engine's process by EvoServe's own Apache-licensed image reader), without the media component. Video generation and its audio and video inputs need it: `evoserve-media`, a separate GPL-3.0-or-later package ([License](#license)) that `--extra media` builds and installs into the environment beside `evoserve` (or `uv pip install ./backends/media/package` into any environment). Without it, a video deployment's start is refused and an audio or video input fails, each with an error naming the component and how to install it ([docs/configuration.md](docs/configuration.md#media-component)).

## Quickstart

A deployment is a Rust package whose `[package.metadata.evoserve]` table in `Cargo.toml` states the model, parallelism, and serving options, and whose `src/main.rs` (optional) registers custom WebAssembly packages ([docs/configuration.md](docs/configuration.md)).

### Serve a chat model

```bash
cargo new qwen3 && cd qwen3
cat >> Cargo.toml <<'TOML'

[package.metadata.evoserve]
model = "Qwen/Qwen3-8B"
admin_config = { host = "127.0.0.1", port = 8000 }
TOML

evoserve serve .
```

Send a chat completion:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Hello"}]}'
```

To update a running deployment (options, schedules, models, or a new `evoserve` binary), edit the package and run `evoserve serve .` again. The daemon computes the minimal effect (step, generation, epoch, or in-place daemon `exec`), runs a trial, and commits automatically or rolls back on fault ([docs/admin.md](docs/admin.md)).

### Serve FastH3 video generation

Video generation needs the media component installed ([Installation](#installation)). A video deployment composes the MiniMax-H3 package, which the sysroot holds, by path: on four GPUs of one host, a Ulysses4 denoiser and a TP4 text encoder,

```bash
cargo new fasth3 && cd fasth3
sysroot=$(evoserve sysroot)
cat >> Cargo.toml <<TOML
evoserve = { path = "$sysroot/sdk/evoserve" }
minimax-h3 = { path = "$sysroot/packages/models/minimax-h3" }

[package.metadata.evoserve]
model = "FastVideo/FastVideo-FastH3-8-Step-V2"
served_model_name = "FastH3"
admin_config = { host = "127.0.0.1", port = 8000 }

[[package.metadata.evoserve.worker_groups]]
id = "model"
ranks = ["cuda:0-3"]
queue_depth = 6

[package.metadata.evoserve.worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }

[package.metadata.evoserve.worker_groups.blocks.text_encoder]
tensor_parallel_size = 4

[package.metadata.evoserve.worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[package.metadata.evoserve.worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
TOML
echo 'fn main() { minimax_h3::register(); }' > src/main.rs

evoserve serve .

curl --fail-with-body --max-time 600 \
  http://127.0.0.1:8000/v1/videos/sync \
  -H 'Content-Type: application/json' \
  -d '{"model":"FastH3","prompt":"A clear stream flows through a green forest while birds sing.","size":"1344x768","seconds":5,"seed":1000}' \
  --output forest.mp4
```

The published multi-GPU layouts under `configs/minimax_h3/` (see [docs/minimax_h3/minimax_h3.md](docs/minimax_h3/minimax_h3.md) for deployment sizing, precision, and two-host setup) are packages of a checkout, which name the packages beside them by relative paths: serve one where it lies (`evoserve serve configs/minimax_h3/ulysses8`, with its `admin_config` set), or state its options in a package of your own as above.

## HTTP and Admin API

Routes are served by the built-in WebAssembly protocol handlers (`packages/protocols/http-api`, `packages/protocols/openai`, `packages/protocols/telemetry`, `packages/protocols/sql-query`) and can be overridden or extended by a deployment's package ([docs/configuration.md](docs/configuration.md#handlers)):

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /version` | Readiness and build metadata |
| `GET /v1/models` | Served model identity |
| `POST /v1/chat/completions` | Streaming and non-streaming chat, vision inputs, reasoning, and tool calls |
| `POST /v1/completions` | Streaming and non-streaming text completion of a text or token-id prompt, or of a list of prompts with `n` samples each, with `echo`, logprobs and usage, as vLLM's completions endpoint |
| `GET /v1/capabilities`, `POST /v1/videos/sync`, `/v1/videos[/{id}[/content]]` | Synchronous and asynchronous video generation |
| `GET /metrics` | Prometheus metrics exposition |
| `GET` / `POST /admin/query` (admin Unix socket) | Read-only SQL over the deployment's `stats` and `events` observation store ([docs/admin.md](docs/admin.md)) |

## Development, Testing, and Evaluation

```bash
just lint                                               # cargo fmt, clippy -D warnings, ruff
just test-rust                                          # Rust unit and integration tests
just test-python-fast                                   # CPU-only Python unit tests
just test-python-kernels                                # GPU checks of the built-in kernel package
just test-python-gpu                                    # GPU e2e suite (1 xdist worker per GPU)
VERUS_THREADS=16 tools/verification/scripts/verus_core.sh  # In-place Verus verification of core/
```

For benchmarking and reproducible quality/resilience evaluation, build `evoserve-eval` ([docs/testing.md](docs/testing.md), [docs/minimax_h3/evaluation.md](docs/minimax_h3/evaluation.md)):

```bash
cargo build --release -p eval
target/release/evoserve-eval plan --config <profile.toml> <point>
target/release/evoserve-eval run  --config <profile.toml> <point>
```

## Repository Layout

```text
cli/                    `evoserve` CLI entrypoint (`serve`, `engine`, `storage-server`, `stats`)
core/                   In-place Verus-verified pure state machines (`evoserve-core`, zero unsafe/serde)
sdk/
  evoserve/             Public package interface crate (`#[interface]` objects and package traits)
  proto/                Cross-build Protobuf/IPC schemas and configuration types
  service/              Deployment runtime directories, owner locks, detached starts, and framing
  storage/              Storage Server protocol/client, queue pair, and copy manifests
backends/
  daemon/               State-holding node daemon: connections, request records, updates, supervision (no wasmtime)
  engine/               Per-epoch main process: schedulers, executor, device workers, wasm Registry hosts
  registry/             `wasmtime` package runtime (`evoserve-builtins` embedding, fuel/epoch interruption, package builds)
  storage-server/       Multi-tier buffer pool, Storage Server, Transfer Server (NIXL / Mooncake)
  platform/, tensor/, ops/, nn/  CUDA driver/VMM/NCCL, tensor runtime, operators, shared computation library
  compile/, download/, media/  Kernel compile cache and compile environment, checkpoint fetch, FFmpeg
packages/
  builtins/             Precompiled `evoserve-builtins` WebAssembly bundle of built-in packages
  layers/               Reusable neural layers linked by model packages
  chat/                 Chat templates, conversations, and reasoning/tool-call formats for model processors
  models/               Model packages (`deepseek-v41` with DSpark, `minimax-h3`, `qwen3`, `qwen3-vl`, `qwen36` with its MTP drafter, `qwen4-exp`)
  protocols/            Protocol packages (`dynamo`, `http-api`, `kv-events`, `openai`, `sql-query`, `telemetry`)
  schedules/            Schedule packages (`arrival`, `cache-aware`, `chunked-prefill`, `deadline`, `disaggregation`, `hierarchical`, `pd-schedule`, `prefill-share`, `priority`, `reclaim`, `shortest-first`, `speculation`)
  allocators/           Allocator packages (`slab`, `bands`)
  runners/              Runner policy packages (`graph-runner`)
  tiers/                Storage tier packages (`host-tier`)
  probes/               Built-in and reference probe packages (`latency`, `request-probes`, `step-probes`)
  controllers/          Controller and validation packages (`agreement`, `chunk`, `layout`, `trial`)
  kernels/              Kernel packages (`accept`, `builtin-kernels`)
configs/                Published deployment packages (`minimax_h3/`, `qwen3_moe/`, `afd/`)
tests/                  Rust test crates (`crates/`), test-only packages (`packages/`), deployments (`deployments/`), and Python suites (`python/`, `support/`)
tools/
  verification/         TLA+ models, TLAPS proofs, bidirectional TLC↔Rust checkers, Verus verification script
  eval/                 `evoserve-eval` benchmark and timeline-change evaluator
  profile/              Profiling session reader (`evoserve-profile`)
  cases/                Case studies and measured experiments: launchers, generators, protocols, reports
  ownership/            Layer rules (`just rules`), crate layering (`just verify-arch`), and the defect experiment
  naming/               The identifier rename tool and its naming decisions
  release/              Source-release, installation and media-component checks (CI)
docs/                   User and architecture documentation
```

## Documentation

| Document | Topic |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Three-layer architecture, processes, request path, epochs, and transfers |
| [docs/ownership.md](docs/ownership.md) | The ownership model of the base and its plugins, its enforcement, verified guarantees, and measured cost |
| [docs/configuration.md](docs/configuration.md) | Deployment packages, option tree, schedules, runners, handlers, and controllers |
| [docs/admin.md](docs/admin.md) | Live updates, daemon `exec`, revisions, and `/admin/query` SQL observability |
| [docs/profiling.md](docs/profiling.md) | Built-in probes, `evoserve stats`, and native/timeline profiling |
| [docs/testing.md](docs/testing.md) | Test suites, GPU leasing, sanitizer runs, and fixtures |
| [docs/licenses.md](docs/licenses.md) | What each distribution contains under which license, third-party code, the license policy and inventory |
| [docs/expert_parallelism.md](docs/expert_parallelism.md) | Data-parallel attention and expert-parallel MoE serving |
| [docs/nixl.md](docs/nixl.md), [docs/mooncake.md](docs/mooncake.md) | Multi-host RDMA and Mooncake KV transfer tiers |
| [docs/minimax_h3/minimax_h3.md](docs/minimax_h3/minimax_h3.md) | FastH3 / MiniMax-H3 video deployment and evaluation guides |
| [docs/qwen3_moe/](docs/qwen3_moe/) | Qwen3-MoE serving and quality confirmation |
| [tools/verification/README.md](tools/verification/README.md) | Formal verification matrix (Verus, TLAPS, TLC ↔ Rust, assumption composition) |

## License

EvoServe is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)); [NOTICE](NOTICE) names the third-party code the source includes and its licenses, and [docs/licenses.md](docs/licenses.md) states what each distribution contains under which license, with the inventory of the third-party crates and Python distributions each program is built with or installs. The source contains no FFmpeg or libx264 code, and EvoServe's distribution (the `evoserve` package: `evoserve` and `evoserve-download`) contains no media component and links no FFmpeg or libx264 library; it reads image inputs with the permissively licensed (MIT OR Apache-2.0) Rust decoders of the `image` crate.

The media component, `evoserve-media`, is a separate, optional component. It links an FFmpeg configured with libx264 (`--enable-gpl --enable-version3 --enable-libx264`), so as a whole it is licensed under the GNU GPL, version 3 or later, while the EvoServe sources it is built from remain Apache-2.0. It is its own package, [`backends/media/package`](backends/media/package), with its own license texts and notice; a binary distribution of it is offered with its Corresponding Source, the source release that [`tools/release/media_source.sh`](tools/release/media_source.sh) makes (its sources, the vendored Rust crates, and the FFmpeg and libx264 source archives). Users may instead build it from source ([backends/media/README.md](backends/media/README.md)). `evoserve` starts it as a separate program when it is installed.
