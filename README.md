# HLSE

HLSE (Humanity's Last Serving Engine) is a Rust inference serving system for large language models and video-with-audio diffusion models on NVIDIA Hopper and Blackwell GPUs. No serving process embeds a Python interpreter: Rust owns the control plane, storage, scheduling, CUDA execution, and numerical runtime, while models, protocols, schedules, runners, probes, and controllers run as sandboxed WebAssembly packages.

## Architecture

HLSE is organized into three strict layers linked by a shared SDK ([docs/architecture.md](docs/architecture.md)):

| Layer | Location | Responsibility |
| --- | --- | --- |
| **Verified core** | `core/` (`hlse-core`) | Pure, `unsafe`-free state machines (`BufferPool`, `DeviceStorage`, `Updater`, `Contexts`, `Scheduler`/`Executor`, `Registry`/`Handles`, `Connections`, `Requests`, `PermissionMap`) and the shared `core::replay` trace driver. Depends only on `vstd`, `verus_builtin`, and `verus_builtin_macros`. |
| **Cross-layer SDK** | `sdk/` (`hlse`, `proto`, `service`, `storage`) | Contracts shared across native backends and WebAssembly packages: public package interface with 6 registration families and 9 capability host APIs (`sdk/hlse`), Protobuf/IPC schemas (`sdk/proto`), `Checkpointable`/`FdTable`/`shm` and host framing services (`sdk/service`), and buffer-pool/manifest/`ByteSpan`/storage protocols (`sdk/storage`). |
| **Native backends** | `backends/` (`daemon`, `engine`, `registry`, `storage-server`, `platform`, `tensor`, `ops`, `weights`, `builder`, `download`, `media`) | OS sockets and shared-memory buffers, `StorageServer` and Transfer Server (CUDA VMM, `HostCache`, NIXL/Mooncake RDMA `Transport`), CUDA streams/graphs/NCCL, `wasmtime` package runtime (`backends/registry`), three-layer compute stack (`tensor` → `ops` + `weights`), kernel builder cache (`backends/builder`), checkpoint download, tokenization/parsing, and media codecs. |
| **WebAssembly packages** | `packages/` (`builtins`, `layers`, `chat`, `models/*`, `protocols/*`, `schedules`, `allocators`, `runners/*`, `tiers/*`, `probes`, `controllers`, `kernels/*`) | Every model (`qwen3`, `qwen3-vl`, `qwen36` with its MTP drafter, `qwen4-exp`, `deepseek-v41` with its DSpark drafter, `ergo` with DSpark, `minimax-h3`), sole neural layers library (`packages/layers`) and chat formats (`packages/chat`), protocol handlers (`http-api`, `openai`, `sql-query`, `telemetry`, `dynamo`, `kv-events`), composable `SchedClass` schedules (`packages/schedules`), `Arena` allocators (`packages/allocators`), runner policies (`graph-runner`), storage tiers (`HostCache`), probes (`packages/probes`), controllers (`packages/controllers`), and kernel packages (`accept`, `builtin-kernels`, `fused-layers`), executed on one `wasmtime` path (`hlse-builtins` + deployment module). |

Each node runs two processes from the single `hlse` binary:

- **`hlse serve` (daemon)** — owns listening sockets, shared-memory connection buffers, the single zero-clone in-memory `Wal` (`Recovery`) and `ReplayBuffer`, and `StorageServer` (`backends/storage-server`). It executes no package code (`wasmtime` is absent from `daemon`) and upgrades in place via dual-process `Switchover` (`Checkpoint`/`Restore` over `serve --succeed FD`) without dropping connections, request records, or cached blocks.
- **`hlse engine` (`EngineHost`)** — persistent multi-slot host process for the daemon's current build (`--host-control FD`), multiplexing concurrent same-build logical `EpochSlot`s over one shared `DeviceRuntime` (primary CUDA contexts, `SlabPool` with `adaptive_slab_bytes` 16–128 MiB coarse slabs, and in-process zero-IPC `CopyEngine` / `LocalCopy` protocol v57) with per-slot thread-scoped `ops::SourceScope` isolation; cross-build upgrades run in an isolated standalone `hlse engine` process. Owns hardware read-only `WeightStore`, single-pool dynamic `Arena` (`[ImmutableArena | GuardPage | MutableArena]`) with hardware-RO `TableRing`, communicators, compiled kernels, captured graphs (`ModelRunner`/`MediaRunner`), the WebAssembly `Registry`, and the on-demand colocated `Sanitizer` (`hlse engine --sanitizer`, 0 idle workers at cold start). Configuration and code updates verify candidates on real `ReplayBuffer` traffic (`NumericGate`) and switch without failing in-flight requests ([docs/admin.md](docs/admin.md)).

## Formal Verification

The shipped source files in `core/src/` are verified directly in place under Verus with zero `assume`, `admit`, `external_body`, `external_fn_specification`, `external_type_specification`, `verifier::external`, `unsafe`, or `serde`, and zero duplicate model copies. One command verifies the whole crate; [tools/verification/README.md](tools/verification/README.md) publishes the single crate-wide count for a stated revision and Verus release (`3,774 verified, 0 errors` at revision `61ed9aff7` with Verus `0.2026.11.22.1ce6a59`) and details what each model covers:

```bash
VERUS_THREADS=16 tools/verification/scripts/verus_core.sh
```

Across the **13 formal models** in [`tools/verification/`](tools/verification/README.md):

- **Unbounded TLAPS safety proofs** (`11/13` models proved unboundedly with `0` failed obligations: `buffer-pool`, `data-plane`, `convergence`, `device-storage`, `context-layer`, `scheduler`, `registry`, `connections`, `requests`, `request-events`, and `device` including `ResourceOwnership.tla`; the remaining `2` models — `client-release` and `graph-lease` — are checked exhaustively by TLC).
- **Bidirectional TLC ↔ Rust cross-checks and dual-side hazards** (`8/8` core state-machine suites — `buffer-pool`, `convergence`, `device-storage`, `context-layer`, `scheduler`, `registry`, `connections`, `requests` — plus live `DeviceLedger` / `device-verify --pool` + `trace.py` on `device` and serving handoff trace replay on `data-plane`, alongside TLC hazards/witnesses across all 13 models: Rust traces accepted by TLC, TLC traces driving shipped Rust with exact output agreement, and every hazard breaking its invariant on both the TLA+ and Rust sides).

## Requirements

| Component | Requirement |
| --- | --- |
| OS / Arch | Linux on `x86_64` or `aarch64` |
| GPU | NVIDIA Hopper or Blackwell (validated on H200, GB200, RTX PRO 6000 Blackwell) |
| CUDA / NCCL / CUPTI | CUDA 13+, `libnccl.so.2` ≥ 2.30.4, `libcupti.so.13` ≥ 13.4.92 on the default loader path |
| Media component (optional) | `hlse-media`, for video generation and its audio and video inputs (image inputs need none): a package of its own under the GPL-3.0-or-later, whose build compiles FFmpeg 8.1.2 and libx264 from source (a C compiler, `make`, `nasm` on x86-64) ([backends/media/README.md](backends/media/README.md)) |
| Build tools | `rustup` (toolchain and `wasm32-unknown-unknown` pinned by `rust-toolchain.toml`), `libclang` ≥ 18, `uv`, Python 3.12 (for kernel compilation and Python tests) |

For multi-host RDMA KV transfers, each host needs the NIXL and UCX packages, or Mooncake for Mooncake transfers and Mooncake Store ([docs/configuration.md](docs/configuration.md), `storage_config` and `kv_cache_config`).

## Installation

HLSE installs into a Python environment, a prefix the serving user can write. From the repository root:

```bash
rustup toolchain install
uv venv --python /usr/bin/python3.12 /opt/hlse
uv pip install --python /opt/hlse/bin/python .
export PATH=/opt/hlse/bin:$PATH
cargo fetch --manifest-path "$(hlse sysroot)/Cargo.toml"
# For video generation, the media component beside it:
# uv pip install --python /opt/hlse/bin/python ./backends/media/package
```

The installation holds the executables in `/opt/hlse/bin` and their sysroot in `/opt/hlse/share/hlse`: the built-in packages, the packages a deployment composes, and the compile environment's project, which the engines create on their first kernel compile. `hlse sysroot` prints it. The installation depends on no checkout: the repository it was installed from can be moved, edited or removed. `cargo fetch` puts the registry crates the packages build with into Cargo's cache, from which the engines build every package module offline ([docs/configuration.md](docs/configuration.md#sysroot)).

For development, from the repository root:

```bash
rustup toolchain install
uv sync --locked --python /usr/bin/python3.12 --extra dev --extra test
# Add --extra gpu for GPU/FastH3 Python dependencies
# Add --extra media for the media component (video generation)
```

`uv run hlse ...` builds and runs the `hlse` binary in `.venv`, an editable install: a development build, which serves this checkout as its live source, as every Cargo build of `hlse` here does (`target/release/hlse`). `HLSE_SYSROOT=<directory>` names another sysroot for any build. Native libraries (NVIDIA driver, NCCL, CUPTI) are discovered through the standard loader paths; see [backends/builder/python/README.md](backends/builder/python/README.md) for the kernel builder environment.

HLSE serves text, and chat with image inputs (PNG, JPEG, WebP and GIF, decoded in the engine's process by HLSE's own Apache-licensed image reader), without the media component. Video generation and its audio and video inputs need it: `hlse-media`, a separate GPL-3.0-or-later package ([License](#license)) that `--extra media` builds and installs into the environment beside `hlse` (or `uv pip install ./backends/media/package` into any environment). Without it, a video deployment's start is refused and an audio or video input fails, each with an error naming the component and how to install it ([docs/configuration.md](docs/configuration.md#media-component)).

## Quickstart

A deployment is a Rust package whose `[package.metadata.hlse]` table in `Cargo.toml` states the model, parallelism, and serving options, and whose `src/main.rs` (optional) registers custom WebAssembly packages ([docs/configuration.md](docs/configuration.md)).

### Serve a chat model

```bash
cargo new qwen3 && cd qwen3
cat >> Cargo.toml <<'TOML'

[package.metadata.hlse]
model = "Qwen/Qwen3-8B"
admin_config = { host = "127.0.0.1", port = 8000 }
TOML

hlse serve .
```

Send a chat completion:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Hello"}]}'
```

To update a running deployment (options, schedules, models, or a new `hlse` binary), edit the package and run `hlse serve .` again. The daemon computes the minimal effect (`step`, `program`, `order`, `generation`, `epoch`, or dual-process daemon `Switchover`), verifies kernel/epoch candidates via the on-demand `Sanitizer`, runs a trial, and commits automatically or rolls back on fault ([docs/admin.md](docs/admin.md)).

### Serve FastH3 video generation

Video generation needs the media component installed ([Installation](#installation)). A video deployment composes the MiniMax-H3 package, which the sysroot holds, by path: on four GPUs of one host, a Ulysses4 denoiser and a TP4 text encoder,

```bash
cargo new fasth3 && cd fasth3
sysroot=$(hlse sysroot)
cat >> Cargo.toml <<TOML
hlse = { path = "$sysroot/sdk/hlse" }
minimax-h3 = { path = "$sysroot/packages/models/minimax-h3" }

[package.metadata.hlse]
model = "FastVideo/FastVideo-FastH3-8-Step-V2"
served_model_name = "FastH3"
admin_config = { host = "127.0.0.1", port = 8000 }

[[package.metadata.hlse.worker_groups]]
id = "model"
ranks = ["cuda:0-3"]
queue_depth = 6

[package.metadata.hlse.worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }

[package.metadata.hlse.worker_groups.blocks.text_encoder]
tensor_parallel_size = 4

[package.metadata.hlse.worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[package.metadata.hlse.worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
TOML
echo 'fn main() { minimax_h3::register(); }' > src/main.rs

hlse serve .

curl --fail-with-body --max-time 600 \
  http://127.0.0.1:8000/v1/videos/sync \
  -H 'Content-Type: application/json' \
  -d '{"model":"FastH3","prompt":"A clear stream flows through a green forest while birds sing.","size":"1344x768","seconds":5,"seed":1000}' \
  --output forest.mp4
```

The published multi-GPU layouts under `configs/minimax_h3/` are packages of a checkout, which name the packages beside them by relative paths: serve one where it lies (`hlse serve configs/minimax_h3/ulysses8`, with its `admin_config` set), or state its options in a package of your own as above.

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

For benchmarking and reproducible quality evaluation, build `hlse-eval`:

```bash
cargo build --release -p eval
target/release/hlse-eval plan --config <profile.toml> <point>
target/release/hlse-eval run  --config <profile.toml> <point>
```

## Repository Layout

```text
cli/                    `hlse` CLI entrypoint (`serve`, `engine`, `storage-server`, `stats`)
core/                   In-place Verus-verified pure state machines (`hlse-core`, zero unsafe/serde)
sdk/
  hlse/                 Public package interface crate (6 registration families, 9 capability host APIs)
  proto/                Cross-build Protobuf/IPC schemas and configuration types (`builder_config`, `sanitizer_config`, `kv_cache_config`)
  service/              Deployment runtime directories, owner locks, detached starts, `Checkpointable`/`FdTable`, `shm`, and framing
  storage/              `StorageServer` protocol (v57 `LocalCopy`) and client, `QuotaClass`/`StorageTag`, `ByteSpan`, queue pair, and copy manifests
backends/
  daemon/               the node daemon: supervision, GPU claims, dual-process `Switchover`, `Wal`/`Recovery`, `ReplayBuffer`, routing, updates, observation
  engine/               persistent multi-slot `EngineHost` (`--host-control FD`, `EpochSlot`s) and standalone cross-build engines: `process/{control,ingress,topology,updates,sanitizer}`, `storage/` (`KvStorage`, `Arena`, `DeviceBufferRegistry`, `PageTable<B>`, `CapacityPlanner`), `ModelRunner`/`MediaRunner`, `executor`, `worker`
  registry/             `wasmtime` package runtime (`HostObject`, `Tracer`, `hlse-builtins` embedding, fuel/epoch interruption, package builds)
  storage-server/       Multi-tier buffer pool, `StorageServer`, Transfer Server (`Transport` for NIXL/Mooncake)
  platform/, tensor/, ops/, weights/  CUDA driver/VMM/NCCL (`DualMapping`, `GuardPage`, `Lease<A>`, `Event<S, T>`, `StorageAccounting`, `SlabPool`/`adaptive_slab_bytes`, `CopyEngine`, `driver_gate`), tensor runtime, GPU/Meta operators (`SourceScope`), checkpoint/Safetensors weight loader
  builder/, download/, media/  Kernel builder cache and compile environment (`builder_config`), checkpoint fetch, FFmpeg
packages/
  builtins/             Precompiled `hlse-builtins` WebAssembly bundle of built-in packages
  layers/               Sole reusable neural layers library linked by model packages
  chat/                 Chat templates, conversations, and reasoning/tool-call formats for model processors
  models/               Model packages (`deepseek-v41` with DSpark, `ergo` with DSpark, `minimax-h3`, `qwen3`, `qwen3-vl`, `qwen36` with its MTP drafter, `qwen4-exp`)
  protocols/            Protocol packages (`dynamo`, `http-api`, `kv-events`, `openai`, `sql-query`, `telemetry`)
  schedules/            Composable schedule library (`SchedClass` + `Compose`: `arrival`, `cache-aware`, `chunked-prefill`, `deadline`, `disaggregation`, `hierarchical`, `pd-schedule`, `prefill-share`, `priority`, `reclaim`, `shortest-first`, `speculation`)
  allocators/           Allocator library (`arena`, `slab`, `bands`)
  runners/              Runner policy packages (`graph-runner`)
  tiers/                Storage tier packages (`HostCache`)
  probes/               Built-in and reference probe library (`latency`, `request`, `step`)
  controllers/          Controller and validation library (`agreement`, `chunk`, `layout`, `trial`)
  kernels/              Kernel packages (`accept`, `builtin-kernels`, `fused-layers`)
configs/                Published deployment packages (`minimax_h3/`, `qwen3_moe/`, `afd/`)
tests/                  Rust test crates (`crates/`), test-only packages (`packages/`), deployments (`deployments/`), and Python suites (`python/`, `support/`)
tools/
  verification/         TLA+ models, TLAPS proofs, bidirectional TLC↔Rust checkers, Verus verification script
  eval/                 `hlse-eval` benchmark and timeline-change evaluator
  profile/              Profiling session reader (`hlse-profile`)
  bench/                128K decode Pareto benchmark (`pareto_bench_128k.py`)
  ownership/            Layer rules (`just rules`) and crate layering (`just verify-arch`)
  release/              License inventory, installation and media-component source-release checks (CI)
docs/                   User and architecture documentation
```

## Documentation

| Document | Topic |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Three-layer architecture, `EngineHost`/`EpochSlot`/`SourceScope`, `SlabPool` & `LocalCopy` v57, hardware-protected `Arena`, `Wal`/`Recovery`, `Sanitizer`, transfers, and the system-wide concurrency & consistency model |
| [docs/configuration.md](docs/configuration.md) | Deployment packages, option tree (`builder_config`, `sanitizer_config`, `kv_cache_config`), schedules, runners, handlers, and controllers |
| [docs/admin.md](docs/admin.md) | Live updates, on-demand `Sanitizer`, dual-process daemon `Switchover`, revisions, `/admin/query` SQL observability, request timelines and `hlse stats` |
| [docs/release-notes.md](docs/release-notes.md) | Release summary, upgrade boundaries, hardware/operational disclosures, and Wave 3/4 gate and benchmark tables |
| [docs/precision-table.md](docs/precision-table.md) | Model precision matrix, greedy near-tie and `Sanitizer` `NumericGate` records, disclosed numerics, and stop-token differences |
| [docs/licenses.md](docs/licenses.md) | What each distribution contains under which license, third-party code, the license policy and inventory |
| [tools/verification/README.md](tools/verification/README.md) | Formal verification matrix (Verus, TLAPS, TLC ↔ Rust, assumption composition) |

## License

HLSE is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)); [NOTICE](NOTICE) names the third-party code the source includes and its licenses, and [docs/licenses.md](docs/licenses.md) states what each distribution contains under which license, with the inventory of the third-party crates and Python distributions each program is built with or installs. The source contains no FFmpeg or libx264 code, and HLSE's distribution (the `hlse` package: `hlse` and `hlse-download`) contains no media component and links no FFmpeg or libx264 library; it reads image inputs with the permissively licensed (MIT OR Apache-2.0) Rust decoders of the `image` crate.

The media component, `hlse-media`, is a separate, optional component. It links an FFmpeg configured with libx264 (`--enable-gpl --enable-version3 --enable-libx264`), so as a whole it is licensed under the GNU GPL, version 3 or later, while the HLSE sources it is built from remain Apache-2.0. It is its own package, [`backends/media/package`](backends/media/package), with its own license texts and notice; a binary distribution of it is offered with its Corresponding Source, the source release that [`tools/release/media_source.sh`](tools/release/media_source.sh) makes (its sources, the vendored Rust crates, and the FFmpeg and libx264 source archives). Users may instead build it from source ([backends/media/README.md](backends/media/README.md)). `hlse` starts it as a separate program when it is installed.
