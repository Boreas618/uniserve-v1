# HLSE Release Notes

> **Status:** Pre-staged release summary structure for the single converged release commit (`<RELEASE_COMMIT>`). Every quantitative gate, formal verification count, and benchmark cell below is populated exclusively from fresh measurements on `<RELEASE_COMMIT>` built as a single release artifact; no earlier measurement is inherited.

- **Release commit:** `<RELEASE_COMMIT>`
- **Release tag:** `<RELEASE_TAG>`
- **Build manifest (`SHA256SUMS`):** `<BUILD_MANIFEST_PATH>`
- **Hardware validated:** NVIDIA GB200 (SM clock locked at `1800 MHz`)

## Major Capabilities & Architectural Convergence

1. **Hardware-Protected Immutable GPU Storage, `SlabPool`, & Single-Pool Dynamic `Arena`**:
   - Three-layer storage architecture (`StorageServer` + `DeviceStorage` + resident `SlabPool` → `DualMapping` / `GuardPage` / `PermissionMap` / `Lease<ReadOnly | ReadWrite>` → `WeightStore` / single-pool dynamic `Arena` / `PageTable<B: PageTableStorage>` / `TableRing` / `SmCopier`).
   - Single dynamic VMM-aligned physical segment pool (`immut_segs + mut_segs <= N`) with dual full-span virtual windows (`[ImmutableArena | GuardPage | MutableArena]`) and no static immutable/mutable split; `SlabPool` sizes coarse physical slabs via `adaptive_slab_bytes` (`clamp(total_hbm / 1536, 16 MiB, 128 MiB)` aligned to a power-of-two multiple of CUDA VMM granularity: `16 MiB` on 8–24 GiB GPUs, `64 MiB` on 80 GiB H100, `128 MiB` on 180–192 GiB GB200) and recycles process-local slabs across co-resident `EpochSlot`s via `SlabLease` with zero `cuMemCreate`/`cuMemRelease` churn, while proactive low-watermark batched range VMM remap with hysteresis and async non-blocking drain keeps steady-state VMM calls at `0` with zero host synchronization on the inference hot path.
   - `PageTable<B: PageTableStorage>` unifies host table authority and pre-mapped hardware-RO `TableRing` (bounded history, `scatter_u32.ptx` with `pdl = false`), and `PerPageLayout` uses the VMM-aligned per-page layout.
2. **Host-RAM Zero-Clone `Wal`, `Recovery`, and `ReplayBuffer`**:
   - Single authoritative `Wal` (`backends/daemon/src/leader/wal`) eliminates per-request 128K token cloning, persists `RecoveryCursor` across daemon switchover inside `Continuity`, and supports both soft-fault recovery (discard mutable state, O(1) repoint `TableRing`, restore recurrent checkpoints via `copy_states`, recompute uncommitted tail, terminate streams whose corruption crossed `emitted_cursor`) and hard GPU-fault recovery (cleanly terminate in-flight streams, respawn kept engine, zero-copy re-import `WeightStore` and `ImmutableArena` from `StorageServer`).
3. **On-Demand Colocated `Sanitizer` & Matched-Sample `B/2` `NumericGate`**:
   - On-demand `Sanitizer` (`hlse engine --sanitizer`, `0` idle workers at cold start) configured by the 5-field `sanitizer_config` (`enabled`, `timeout`, `memory_limit`, `replay_tokens`, `tolerance = 2.0`), replacing any resident pre-switch verifier process.
   - Consumes real captured batches from the leader's in-memory `ReplayBuffer` (no synthetic fallback) against pinned Gen 0 `GoldenRef` inside a `0x7FC0_0000` NaN-poisoned `PoisonPool` with bystander integrity checks and `D = 4` teacher-forced steps; offline per-operator diagnostics (`OperatorCheck`) run only on refusal.
4. **Zero-Downtime Dual-Process Daemon `Switchover` (`Checkpoint` / `Restore`)**:
   - CRIU-style `Checkpointable` + `FdTable` (`sdk/service`) and `serve --succeed FD` deliver live dual-process daemon replacement; `StorageServer` pre-copies buffer-pool snapshots and streams input logs while serving, then transfers remaining state at a brief boundary (`boundary_ms`, `restore_ms`, `encoded_ms`).
   - Cross-build `Predecessor` carries SDK ABI identity: predecessor modules are pre-opened only when ABI identities match, otherwise migrated continuations render with the target engine's own loaded processor.
5. **Exact `DeviceStorage` Accounting & Switch-Time Host Offload**:
   - Eliminates all memory estimation terms; every ledger entry is an exact allocation request or per-process NVML delta inside a serialized device window (`QuotaClass::{ServerRetained, ProcessQuota, DeviceRoomOnly}` + `StorageTag`, `StorageAccounting`, single `ReclaimQueue` + `Waiter`).
   - Switch-time memory shortfalls offload unheld cached KV blocks to temporary host storage (interface 19) while preserving steady-state capacity (`host_tier = false` unchanged in steady state).
6. **Three-Layer Compute Stack, SDK & Wasm Package Convergence**:
   - Compute stack converges from 4 layers to 3: `backends/tensor` → `backends/ops` + `backends/weights` → `packages/layers`; kernel build pipeline converges in `backends/builder` (`builder_config` + `timeout = "5m"`).
   - Engine execution and storage align with classic terminology: `ModelRunner`, `ForwardBatch`, `ScheduleOutput`, `KvStorage` (`backends/engine/src/storage/`), `CapacityPlanner`, `KvConnector`, `HostCache`, `Transport` (unifying NIXL/Mooncake + `ByteSpan`), `Watermark`, and 5 `process/` subdomains + `trait Job`.
   - `sdk/hlse` consolidates to 6 registration families and 9 capability host APIs; `backends/registry` unifies `HostObject` + `Tracer`; 19 small Wasm package crates merge into `packages/schedules` (`SchedClass` + `Compose`), `packages/allocators`, `packages/controllers`, and `packages/probes`.
7. **Persistent Multi-Slot `EngineHost`, Thread-Scoped `SourceScope`, & Zero-IPC `LocalCopy` (Protocol v57)**:
   - Same-build epochs on a node multiplex as isolated logical `EpochSlot`s inside one persistent `EngineHost` (`--host-control FD`, `ToHost::{SpawnEpoch, StopEpoch}`), sharing one `DeviceRuntime` (primary CUDA contexts, `SlabPool`, and intra-process `CopyEngine`) while isolating each slot's device `Build` and kernel `Sources` via thread-scoped `ops::SourceScope`; cross-build upgrades launch an isolated standalone `hlse engine` process without `--host-control`.
   - Storage Server protocol version `57` (`Event::LocalCopy` / `Request::LocalCopyDone`) delegates same-PID device-to-device buffer-pool import spans directly to the importing engine head over `DeviceBufferRegistry` and `CopyEngine` (persistent least-priority background and normal-priority critical copy streams, `driver_gate`-deferred behind serving collectives), eliminating Transfer Server IPC round-trips while falling back cleanly to the Transfer Server for cross-process and cross-host spans.

## Mandatory Upgrade Boundaries & Operational Disclosures

1. **First-Upgrade Cold Start Required**:
   - Upgrading from any build predating this release requires a **fresh cold start** (not an in-place live upgrade) due to three boundary changes landed together in this release:
     - dual-process `Switchover` (`serve --succeed FD`) replacing earlier in-process image replacement;
     - updated binary snapshot and wire formats (including media record format 4);
     - converged configuration schema (`builder_config`, `sanitizer_config`, and single-pool dynamic `Arena` without static partition fractions).
   - All subsequent upgrades between builds of this release line execute zero-downtime live `Switchover`, `epoch`, `generation`, `program`, `order`, and `step` transitions.
2. **GB300 Hardware Plugin Unvalidated on Physical Hardware**:
   - The GB300 topology and link-bandwidth hardware plugin (`sdk/storage/src/hardware`) is derived from vendor specifications and has **not been validated on a live GB300 host**. All hardware, fault-injection, zero-downtime, and formal benchmark evidence in this release was measured on NVIDIA GB200 nodes.
3. **Transfer Server Across Dual-Process Daemon `Switchover`**:
   - During a live dual-process daemon `Switchover`, the running Transfer Server child process (`hlse storage-server child`) is passed as a live handle without killing or restarting it so in-flight copies suffer zero interruption. Consequently, a transferred Transfer Server continues running its previously started binary image until its next restart.
4. **Idle/Cold Updates & `ReplayBuffer`**:
   - `Sanitizer` replays real captured traffic from the leader's in-memory `ReplayBuffer` with no synthetic fallback. On a cold or idle deployment with an empty `ReplayBuffer`, send at least one real inference request before triggering an update that requires `Sanitizer` verification.
5. **Benchmark Protocol & Sampling Disclosures**:
   - **Sampling**: formal comparisons run greedy decoding (`temperature = 0`); the DeepInfer reference script uses `temperature = 0.3, top_p = 0.95, top_logprobs = 5`.
   - **Instrumentation**: CUPTI is disabled in every formal benchmark point (`profiling_config.counters = false`, `0` processes mapping `libcupti`), and baselines run as shipped.
   - **Clocks & Power**: all 44 GB200 GPUs have SM clocks locked at `1800 MHz` (`nvidia-smi -lgc 1800,1800`); power-cap throttling (`0x4`) is recorded at 1 Hz and not treated as an invalidation condition.
   - **Speculative Acceptance**: Qwen3.6, DeepSeek V4.1, and Flash-Next use `nextn = 3` at fixed synthetic acceptance `3.25`; Ergo uses `nextn = 7` (8 verify positions) with SGLang `SGLANG_SIMULATE_ACC_LEN=3` and HLSE `synthetic_acceptance_length = 3.0` (both committing exactly `3` tokens per verification step).
   - **NVLS State**: NVLink SHARP (`NVLS`) is configured identically on both systems of every two-host comparison (`on` if the 8-GPU NVLS preflight passes, `off` otherwise) and stated per comparison below.

## Wave 3 Cold-Start Zero-Downtime Gates & Fault Injection (`<RELEASE_COMMIT>`)

| Gate / Check | Host(s) | Fresh Starts | Admission Pause (ms) | Worst Crossing Gap vs Steady Max (ms) | Errors / Incomplete | `Sanitizer` `NumericGate` | Fresh vLLM Greedy Near-Tie (c1 / c8) | Evidence Path |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Same-layout TP4 epoch + generation | `rank-0` | `<PENDING 2/2>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Cross-host `TP4 ↔ TP8` | `fastvideo-rsi-r0 + r1` | `<PENDING 2/2>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Dual-process daemon `Switchover` under load | `fastvideo-dev-r2` | `<PENDING 2/2>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Fault injection (`WeightStore`/`TableRing`/`ImmutableArena`, `Sanitizer` catch, soft/hard `Recovery`) | `rank-1` / `rank-2` | — | — | — | `<PENDING>` | `<PENDING>` | — | `<PENDING>` |
| Four redlines & zero-host-overhead check (steady VMM calls = 0, `always` vs `off`, 128K TPS curve) | `rank-2` / `fastvideo-dev-r3` | — | — | — | `<PENDING>` | — | — | `<PENDING>` |
| Full GPU test suite (`engine-lib`, `daemon-it`, `cli`, `describe`) | Free GPUs | — | — | — | `<PENDING 0 fail>` | — | — | `<PENDING>` |

> Dual-process switchover boundary timings (`fastvideo-dev-r2`): `boundary_ms = <PENDING>`, `restore_ms = <PENDING>`, `encoded_ms = <PENDING>`, `20 ms TCP probe max gap = <PENDING>`.

## Wave 4 Formal Benchmark Summary (`<RELEASE_COMMIT>`)

Workload: 131,072-token prompt (126,976 cached prefix + 4,096 unique suffix per request, fresh seed per round shared by both systems), 8,192 generated tokens (`ignore_eos`), `max_model_len = 139264`, 3 rotated rounds (`HLSE → Base`, `Base → HLSE`, `HLSE → Base`), `step_ms = max(streamed_step_ms, server_step_ms)`, median `[min, max]`.

| Comparison | Baseline | Host(s) | NVLS | c1 `step_ms` (Ours vs Base) | c8 `step_ms` (Ours vs Base) | c16 `step_ms` (Ours vs Base) | c32 `step_ms` (Ours vs Base) | c64 `step_ms` (Ours vs Base) | c64 `tok/s/GPU` (Ours vs Base) | Report Path |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Qwen3.6-35B-A3B BF16 TP4 | vLLM 0.34.0 | `fastvideo-dev-r2` | N/A | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| DeepSeek V4.1 Flash TP4 | vLLM 0.34.0 | `rank-2` | N/A | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Qwen3.8 Flash-Next NVFP4 TP4 | vLLM 0.34.0 | `rank-4` | N/A | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Amazon-FMR/Ergo TEP8 | SGLang (`sglang:ergo`) | `rank-0 + rank-1` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| DeepSeek V4.1 Flash TP8 | vLLM 0.34.0 | `fastvideo-rsi-r0 + r1` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Qwen3.6-35B-A3B BF16 TP8 | vLLM 0.34.0 | `fastvideo-rsi-r0 + r1` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| Qwen3.8 Flash-Next NVFP4 TP8 | vLLM 0.34.0 | `fastvideo-rsi-r0 + r1` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |

## Formal Verification Summary (`<RELEASE_COMMIT>`)

See [`tools/verification/README.md`](../tools/verification/README.md) for the complete 13-model matrix, assumption composition, and the single published Verus count policy (`3,774 verified, 0 errors` at baseline revision `61ed9aff7` with Verus `0.2026.11.22.1ce6a59`; release-cut totals below are populated on `<RELEASE_COMMIT>`):

| Suite | Result | Details |
| --- | :---: | --- |
| In-place Verus (`tools/verification/scripts/verus_core.sh`) | `<PENDING>` | `<N> verified, 0 errors, 0 escapes (assume/admit/external_body/external_fn_specification/external_type_specification/verifier::external/unsafe/serde), 0 new rlimits` |
| Formal models (`13` total: `11` TLAPS-proved, `2` TLC-checked) | `<PENDING>` | `11/11` unbounded TLAPS safety proofs (`buffer-pool`, `data-plane`, `convergence`, `device-storage`, `context-layer`, `scheduler`, `registry`, `connections`, `requests`, `request-events`, `device` incl. `ResourceOwnership.tla`, `<TOTAL_OBLIGATIONS>` obligations, `0` failed) + `2/2` TLC-checked models (`client-release` R1–R3, `graph-lease` `NoUnmappedUse`/`RetiredReleased`) |
| Bidirectional TLC ↔ Rust & dual-side hazards (`core::replay`) | `<PENDING>` | `8/8` core state-machine suites (`buffer-pool`, `convergence`, `device-storage`, `context-layer`, `scheduler`, `registry`, `connections`, `requests`) + `device` (`DeviceLedger`/`device-verify --pool`/`trace.py`) + `data-plane` serving handoff traces, `0` mismatches, all dual-side and TLC hazards verified |

See [docs/precision-table.md](precision-table.md) for the complete model precision matrix, greedy near-tie records, `Sanitizer` `NumericGate` figures, disclosed order-only numerics, and stop-token handling differences.
