---
name: hlse-inference-optimization
description: >-
  Operational playbook, full-spectrum GPU/runtime optimization catalog, and first-principles
  performance intuitions for deploying, profiling, and tuning models and kernels on a live
  HLSE server. Use this skill when starting or hot-updating a deployment with
  `hlse serve`, profiling live kernels with `%globaltimer` and `hlse stats`,
  diagnosing latency, throughput, Blackwell PDL, or SASS regressions, optimizing CUDA,
  Triton, or CuTe DSL kernels and model/runtime paths, or validating lossless speculative
  decoding and long-context Pareto benchmarks.
---

# HLSE Inference Optimization & Live Server Operations

This skill distills production GPU systems engineering patterns for operating and tuning HLSE deployments on modern GPUs (including NVIDIA Blackwell `sm_100a` / NVSwitch systems). It covers **live-server hot-update operations**, a **full-spectrum optimization catalog from millisecond-class architectural wins down to 5–30 µs compounding micro-optimizations**, and **first-principles hardware/SASS diagnostic methods**.

## Core Engineering Principles

1. **Validate on the Live Server**: Run every code change, kernel profile, and benchmark through the sole running live server via `hlse serve <package-dir>`. Standalone offline microbenchmarks miss CUDA Graph replay boundaries, PDL co-residency, stream contention, host scheduling bubbles, and KV cache pressure.
2. **Preserve Numerical Fidelity & Lossless Speculation**: Every optimization maintains numerical parity within strict tolerance and preserves greedy equivalence under speculative decoding (MTP) with real rejection sampling (`exact = N/N`, `prefix_agree = 1.0` against `num_draft_tokens = 0`).
3. **Dispatch by Physical Quantities, Never Workload Hacks**: Gate kernel and tactic selection on general physical quantities (`pairs / sms`, `routes / held`, `m / n / k`, `bytes`, `rows / grid`), never model-name branches or benchmark-specific shortcuts (such as Cascade Attention or shared-prefix exploitation).
4. **State Long-Context Benchmarks Precisely**: When measuring 128K steady-state decode with prefix caching enabled, distinguish cached vs. uncached tokens explicitly—for example, `124,940` shared cached prefix tokens + `4,096` unique non-cached suffix tokens per request—so prefill cost and KV scan work remain transparent and reproducible.

---

## 1. Live Server Tuning Loop

See [references/live-server-playbook.md](./references/live-server-playbook.md) for full command templates, quiet-period timestamp parsing, `/admin/query` SQL recipes, measurement artifact checks, and runtime troubleshooting.

### Environment Isolation & Serialization

Pin identical XDG directories across startup, hot updates, and `hlse stats`, and serialize every live-server operation (updates, probe toggles, benchmarks, lossless checks) with `flock`:

```bash
export XDG_RUNTIME_DIR=<runtime-dir>
export XDG_STATE_HOME=<state-dir>
export XDG_CACHE_HOME=<cache-dir>

flock <ops.lock> <command>
```

### Update Effect Hierarchy

Running `hlse serve <package-dir>` against an active `<deployment-name>` computes the minimal effect required:

| Effect | Trigger | Engine Behavior | Typical Duration |
| :--- | :--- | :--- | :--- |
| `step` | Step/scheduling tuning (`chunked_prefill_size`, `max_batch`, `paused`, `flush`, `rejection_sample_method`, `sanitizer_config.*`, `kv_cache_config.checkpoint_interval`, etc.) | Applies on next step boundary, zero trial wait | `< 0.2 s` |
| `program` | Host-side Wasm code only (`Schedule`, `Handler`, `Processor`, `Controller`, `KvConnector`, `Allocator`, `Probe`; identical device slice) | Built once on replica 0, broadcast as `.wasm`, swapped at next step boundary | `~1–3 s` |
| `order` | `[moe_config.expert_order]` permutation | Prepared concurrently, committed at one step boundary | Seconds |
| `generation` | Kernel sources (`kernels/`), device-side Wasm package code, device probes, or graph-shaping options | **Zero-copy reuse of retained GPU weights** (`WeightStore`); kernel-source-only edits with unchanged ABI patch graphs in place (`Graph::with_functions`), otherwise hot buckets switch first while cold buckets recapture in background (`CaptureCoordinator` / `TwoTierGate`); verified first by the on-demand colocated `Sanitizer` (`sanitizer_config`), then a trial | `~10–60 s` (cache warm) |
| `epoch` | Different `hlse` binary digest, `builder_config`, parallel topology, KV layout, checkpoint, or quantization | Same-build epoch updates multiplex a new logical `EpochSlot` inside the node's persistent `EngineHost` (`--host-control FD`, thread-scoped `ops::SourceScope`), reusing primary CUDA contexts, recycling `SlabPool` adaptive coarse slabs (`adaptive_slab_bytes`, 16–128 MiB aligned to VMM granularity), and running same-PID KV imports in-process via `CopyEngine` / `LocalCopy` (v57); cross-build updates spawn an isolated standalone `hlse engine` process. Accounted strictly in `DeviceStorage` (`ReclaimQueue` + switch-time host offload), verified via `Sanitizer` against Gen 0 `GoldenRef`, then migrates/drains traffic | `~100–150 s` (faster for same-build `EpochSlot` reuse) |
| `daemon` | Startup-only daemon options or a new `hlse` executable | Dual-process `Switchover` (`Checkpointable` + `FdTable` + `serve --succeed FD`, pre-copying `StorageServer` while serving, brief boundary), then converges the `epoch` update | Included in `epoch` |

### Standard Iteration Cadence

1. **Compile Gate**: Run `cargo check --release --workspace --all-targets` and offline `wasm32-unknown-unknown` package checks before pushing to the live server.
2. **Hot Update**: When editing only package code or `kernels/`, push `hlse serve <package-dir>` directly without rebuilding the native `hlse` CLI so the update stays on `effect generation` (retaining GPU weights and prefix cache). Rebuild `hlse-cli` in `--release` only when native host crates change.
3. **On-Demand `Sanitizer` Verification**: Before a `generation` loads (or a target `epoch` promotes), the engine spawns the colocated `Sanitizer` (`hlse engine --sanitizer`, `0` idle workers at cold start, outside-quota `QuotaClass::DeviceRoomOnly` / `StorageTag::Sanitizer` up to `sanitizer_config.memory_limit = "2GiB"`). It replays real captured batches from the leader's in-memory `ReplayBuffer` (no synthetic fallback — on a cold or idle deployment, send at least one real inference request first) against pinned Gen 0 `GoldenRef` inside a `0x7FC0_0000` NaN-poisoned `PoisonPool` with `D = 4` teacher-forced steps. Admission requires `0` crashes/timeouts/faults, `0` non-finite logits, `0` tampered bystander poison bytes, and matched-sample `B/2 + B/2` self-calibrated JSD gating (`d_max <= tolerance * max(eps_nat_max, 1e-4)` and `d_mean <= tolerance * max(eps_nat_mean, 1e-4)` below `0.25`, with `sanitizer_config.tolerance = 2.0`, fixed and never relaxed). Per-operator `OperatorCheck` runs only offline on refusal as a diagnostic aid, naturally admitting cross-operator fusions. Read `the sanitizer evaluated the candidate generation on real ReplayBuffer traffic` in the server log for every metric.
4. **Wait for Background Cold-Bucket Quiet Period (`>= 28 s`)**: Convergence switches hot buckets first; background worker threads continue capturing cold CUDA Graph buckets (`capture.rs` `a bucket was captured beside the serving graphs`) and completing any post-switch KV `Arena` segment expansions. Wait until background capture/segment logs are silent for at least `28 s` before starting any benchmark. Note that `<server.log>` timestamps omit the year (`MM-DD HH:MM:SS`), so prepend the current year when computing elapsed silence.
5. **Live `%globaltimer` Kernel Profiling**: Hot-switch to a sibling probe package (`<probe-package-dir>` with the same `package.name` and `latency::register()`), drive steady traffic at the target batch size, collect per-kernel timings, and **immediately hot-switch back to `<package-dir>`**:
   ```bash
   hlse stats --last 30 --every 10 <probe-package-dir> kernel_seconds
   hlse serve <package-dir>
   ```
   Device probe stamps break Blackwell PDL overlap and inflate wall step latency (by ~2–3 ms at mid batch sizes), so never publish throughput or latency numbers collected with probes attached.
6. **Zero-Probe Stall Diagnosis & Artifact-Free Measurement**: Inspect host/driver stalls without perturbing steady-state runs via `service::span` rings (`/admin/query` `events WHERE kind = 'span'` + `hlse-profile timeline`), `hlse stats` / `/metrics` Prometheus histograms (plus CUPTI `hlse_stream_seconds_total` when `profiling_config.counters = true`), `service::lock` slow-contention `tracing::warn!` logs, and `platform::set_slow_op_sink` slow CUDA FFI / `driver_gate` holder warnings in `<server.log>`. Cross-check benchmark `step_ms` against `client_overlap_s`, steady-state plateau duration (`running_requests == BS`, `plateau_s >= 1.8 s`, jump-to-jump sampling to neutralize `report_period = "250ms"` tick aliasing), and server-side `inter_token_latency_seconds`.
7. **Lossless Verification**: After any change touching numerics, state layouts, routing, or speculative drafting, run a three-step live greedy check: `<nospec-package-dir>` (`num_draft_tokens = 0`) → `<spec-package-dir>` (real rejection sampling, asserting exact match on every prompt) → restore `<package-dir>`.

### Frequent Operational Pitfalls

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| `effect generation` refused by `Sanitizer` (`Verdict::Refused`) | Candidate exceeded the `B/2` self-calibrated JSD gate (`d_max > max_bound` or `d_mean > mean_bound`), triggered a poison-pool tamper, or timed out waiting for an empty `ReplayBuffer` | On a cold/idle deployment, send one real request first to populate `ReplayBuffer`. On a numerical refusal, inspect `d_max`, `eps_nat_max`, `d_mean`, `eps_nat_mean`, `poison_tampered_bytes`, and offline `worst_operator`; fix the defect or verify order-only equivalence against a fresh greedy baseline — **never relax `sanitizer_config.tolerance`** to pass a candidate |
| GPU memory shortfall during an update after adding replicated weights | Exact `DeviceStorage` accounting (`mem_fraction_static = 0.85–0.88`, `SlabPool` `adaptive_slab_bytes` 16–128 MiB slabs) reclaims unheld cached KV via `ReclaimQueue` (offloading to temporary host storage) or refuses cleanly if active reservations exceed quota | Account for per-rank weight delta in `mem_fraction_static` and confirm the update remained `generation` rather than escalating to `epoch` |
| Kernel edit escalates to 120 s+ `effect daemon` | Rebuilt `hlse` binary (new executable digest) or hardcoded kernel tactic inside native host code | Keep kernel sources and tactic dispatch in Wasm packages; skip rebuilding `hlse-cli` for kernel-only iterations |
| Sudden host scheduling bubbles | Invoked a debug build (`target/debug/hlse`) or stale binary | Always run `target/release/hlse` and rebuild `--release` after native edits |
| `trtllm-gen` fails inside CUDA Graph capture (`runner is built on first use`) | First-use runner initialization performs host cubin loading disallowed during capture | Warm up target dtypes once outside graph capture |
| Symbol interposition or unload leaks across hot-updated `.so` generations | Global C++ template symbols or `STB_GNU_UNIQUE` across concurrent modules | Compile shared kernel libraries with `-fno-gnu-unique` and a version script exporting only `hlse_*` symbols |
| Live server left in diagnostic mode | Forgot to hot-switch back from `<probe-package-dir>` or `<spec-package-dir>` | End every profiling or verification script by pushing `<package-dir>` |

---

## 2. Full-Spectrum Optimization Map

See [references/optimization-catalog.md](./references/optimization-catalog.md) for concrete kernel architectures, PTX/SASS mechanics, physical dispatch formulas, and situational crossover points.

**Core View**: Structural transformations (eliminating collective barriers, fusing multi-launch pipelines, unlocking Blackwell PDL) create order-of-magnitude headroom, while **stacking many 5–30 µs micro-optimizations** across 40–86 decoder layers per step frequently builds an additional 0.5–1.5 ms/step of pure Pareto gain. Both tiers belong in the toolkit.

| Optimization Layer | Key Techniques & Mechanisms | Typical Leverage | Primary BS Regimes |
| :--- | :--- | :--- | :--- |
| **1. Collectives, Fused Norm & Argmax** | 3-Ring Zero-Barrier NVSwitch Multimem Lamport, single-packet GPU-aggregated barrier, `st.relaxed.gpu` local ring clear (removing `STRONG.SYS`), branchless parallel peer `LDG`, hoisted `atom.relaxed.gpu` eliminating 3× `MEMBAR`/`CCTL.IVALL`, `AllReduceArgmax`, replicated untied `embed_tokens` | **Very high**: 25–40 µs → **~11–12 µs/call** (over 80+ calls/step, >1 ms saved); SASS cleanup alone saves ~2 µs × 86 ≈ **170 µs/step** | All BS (specialized 1-row, 2-row, pipe2, and 2-shot paths) |
| **2. Blackwell PDL End-to-End Pipeline** | `griddepcontrol.wait` prologue preloading (weights, residuals, recurrent states, RoPE tables, routing metadata), early `launch_dependents` with deferred tail writebacks, keeping chains unbroken across streams and GEMMs | **Very high**: hides **~1.8–2.5 ms/step** of inter-kernel gaps and tails across 350–400+ graph launches | Strongest at BS=1–32; remains effective at BS=64–128 |
| **3. MoE & Shared-Expert Scheduling** | Two-stream `shared_overlap` with `StreamRegistry` (1-to-1 per `(device, main_stream)` for `CaptureMode::Relaxed`), placing `join` between FC1 and FC2 to preserve an unbroken FC2 → combine PDL edge, single-CTA bitmask `__popc` `topk_sort` (32/64 specialization), `Tactic::Routes` vs `Tactic::Tiles`, SM100 `routed_gemm` SMEM / unroll tuning | **High**: cuts MoE block median by **~8 µs/layer** (~350 µs/step across 43 layers) and prevents duplicate weight reads under Zipfian skew | All BS (dispatched by `routes / held` and `tokens`) |
| **4. Linear Attention / GDN Fusion & State** | Single-kernel zero-spill `Conv1d + Recurrent + GatedRMSNorm`, BF16 HBM state with per-token rounding parity for lossless multi-token verify, Pass-2 inline `st.global.cs` async writeback reusing packed `bf16x2`, 4-CTA Blackwell DSMEM cluster (`pairs * 8 <= sms`), SMEM conv history | **High**: Triton 60–97 µs/layer → CUDA **~21–28 µs/layer** (>1 ms/step); inline Pass-2 and DSMEM cluster add 50–300 µs in their target regimes | BS=1–2 (4-CTA DSMEM cluster); BS>=8 (single CTA) |
| **5. Small-M Dense GEMM/GEMV & Fused Projections** | Zero-SMEM 2-deep register-prefetched BF16 GEMV (`m <= 4`), zero-mainloop-barrier 3-stage `cp.async`+`ldmatrix`+`mma.sync` PDL GEMM (`m <= 16`: `m16n8`/`m16n16`/`m32n16`), load-time de-interleaved `Q\|Gate\|K\|V` and `fused_moe_in` projections | **Medium-high**: eliminates non-PDL cuBLASLt barriers at small `m` (yielding to cuBLASLt `tcgen05` UMMA at `m >= 32` for large `k`); cuts projection launches 2×–3× across all BS | BS=1–4 (small-M kernels); all BS (projection fusion) |
| **6. Attention, RoPE & Speculative MTP** | Fused `RopeKvStage` (zero-SMEM `__shfl_sync` 256 / w4) + `StagedAttention` + `GatedScatter`, 1-wave KV-split FMHA (`mMultiCtasKvScratchBytes = 0`), batched 1D/3D M-RoPE in a single launch across MTP draft steps + native PDL CUDA `mtp_step` | **Medium-high**: removes per-layer norm/RoPE/cache-write/gating boundaries and redundant draft-step `rotary` launches | All BS (`w4` variants for larger BS; 1-wave FMHA across all BS) |
| **7. Compounding Micro-Optimization Library (5–30 µs)** | 16B `uint4` vectorized `rms_norm` / `row_gather` / `copy_rows_batch` (+ skip-same-row), `__launch_bounds__` & 0-spill register selectors, warp shuffles & partial `bar.sync`, branchless hot loops & template specialization, `__ldg` / `st.global.cs` L2 stewardship, eliminating temporary tensors, O(1) `/metrics` aggregation, static graph buckets + `queue_depth = 2` | **Compounding**: 5–30 µs per item sums to **0.5–1.5 ms/step** across a deep stack; host O(1) `/metrics` alone can reclaim >15 ms at BS=128 under lock contention | All BS (each item has clear physical scope) |

---

## 3. First-Principles Tuning Intuitions

See [references/first-principles-intuition.md](./references/first-principles-intuition.md) for worked GB200/Blackwell calculations, SM100a SASS case studies, BS regime crossover tables, and compounding progression data.

1. **Sum of `%globaltimer` Kernels Minus Wall Step = Real PDL Overlap**: Probe timings measure isolated kernel spans while breaking PDL. Summing `p50 × launches_per_step` and subtracting non-probed wall `step_ms` quantifies real hardware overlap. Always watch for **"locally faster, globally slower"**: saving 2 µs in one kernel while inflating registers/SMEM or dropping PDL can regress wall step time by hundreds of microseconds.
2. **Treat `nvcc --ptxas-options=-v` and `cuobjdump --dump-sass` as Ground Truth**: Never guess SM100a codegen from C++ or PTX alone. `volatile` lowers to `STRONG.SYS` fabric operations; post-store atomics/releases can emit triple `MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR + CCTL.IVALL` (flushing L1); dynamically indexed local arrays silently spill to `LDL`/`STL`. Inspect register counts, local memory bytes, and hot-loop SASS on every kernel change.
3. **Measure Against Three Hardware Rulers**:
   - **HBM Byte Floor**: `(bytes_read + bytes_written) / effective_BW` tells you whether to shrink bytes, hide fetches behind PDL, or stop chasing diminishing arithmetic gains.
   - **SM Waves & Tail Effect**: `ceil(grid_ctas / (sms * blocks_per_sm))` (e.g., 148–152 SMs on Blackwell). Going from 152 to 153 CTAs nearly doubles wave cost; single-CTA routing kernels leave 151 SMs free for overlapped auxiliary work.
   - **Register, SMEM & Barrier Budgets**: `64K` 32-bit regs/SM and `~228 KB` SMEM/SM govern both self-occupancy and whether a downstream PDL kernel can co-reside on the same SM.
4. **Respect Batch-Size Regime Crossovers**: Optimizations frequently invert sign between BS=1 (latency/SM-starved), BS=8–16 (PDL + collective + single-wave sensitive), BS=32–64 (Zipfian skew + multi-row transition), and BS=128 (HBM bandwidth + L2 pressure + host contention). Express dispatch boundaries via physical formulas and benchmark the entire BS sweep every iteration.
5. **Maintain Disciplined Causal Iteration**: Profile first → isolate one causal change → verify `ptxas`/SASS → hot-push on the live server → wait quiet period → measure BS=1..128 → keep gains or revert/narrow regressions immediately → run lossless greedy verification on any numerical or scheduling change.

---

## Reference Documentation

- **[Live Server Playbook](./references/live-server-playbook.md)**: Deployment packages, effect hierarchy, XDG isolation, `flock` serialization, compile gates, on-demand `Sanitizer` verification, cold-bucket quiet-period scripts, `%globaltimer` probing, `/admin/query` SQL, measurement hygiene, lossless verification, and runtime pitfalls.
- **[Full-Spectrum Optimization Catalog](./references/optimization-catalog.md)**: Detailed 7-layer optimization reference covering collectives/Lamport SASS, Blackwell PDL, MoE two-stream overlap & routing, fused linear attention/GDN & DSMEM clusters, small-M GEMV/GEMM & fused projections, attention/M-RoPE, and the 5–30 µs micro-optimization library.
- **[First-Principles Tuning Intuitions](./references/first-principles-intuition.md)**: Worked PDL overlap accounting, SM100a SASS myth-busters, three hardware rulers, BS regime crossover matrix, and compounding optimization case studies.
