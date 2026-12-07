# First-Principles GPU Tuning Intuitions & Case Studies

This reference lays out the mental models, hardware rulers, SASS verification habits, and batch-size crossover dynamics distilled from tuning large hybrid MoE + linear-attention models on multi-GPU Blackwell systems.

---

## 1. Sum of `%globaltimer` Kernels vs. Wall Step = Real PDL Overlap

Device probes (`kernel_seconds`) bracket every kernel launch with single-thread `range_marker` stamps. Never equate the summed isolated kernel times—or the probed wall step time—with production latency. The gap between the three numbers directly measures hardware overlap.

### Illustrative Breakdown (4×Blackwell TP4, 35B MoE + Hybrid GDN, 128K Context, MTP=3, BS=8)

| Kernel Family | Launches / Step | Probed `p50` | Isolated Sum |
| :--- | ---: | ---: | ---: |
| `kernel::gemm` | ~137 | 9.8 µs (`p99` 42.8 µs) | ~1.50–1.80 ms |
| `kernel::sparse_experts` | 43 | 39.3 µs | ~1.69 ms |
| `kernel::all_reduce_add_rms_norm` | 86 | 11.6 µs | ~1.00 ms |
| `kernel::staged_attention` | 13 | 71.8 µs | ~0.93 ms |
| `kernel::gated_delta_conv` | 30 | 27.8 µs | ~0.83 ms |
| Remaining fused & control ops (`rope_kv_stage`, `gated_scatter`, `all_reduce_argmax`, `copy_rows_batch`, `verify_commit`, `rms_norm`, `rotary`, `embedding`, `index_select`, `accept`, `prepare_inputs`, etc.) | ~80 | 6–14 µs | ~0.75 ms |
| **Sum of Isolated Kernels** | **~390** | — | **~6.7–7.0 ms** |
| **Probed Wall Step** | — | — | **~8.15 ms** |
| **Non-Probed Production Wall Step** | — | — | **~4.83–4.90 ms** |

Reading the two deltas:
- **Probed wall (~8.15 ms) − Isolated sum (~6.9 ms) ≈ 1.25 ms**: Stamp launch and pinned-memory write overhead across ~390 marker pairs.
- **Isolated sum (~6.9 ms) − Production wall (~4.85 ms) ≈ 2.05 ms**: Real **Blackwell PDL inter-kernel overlap** reclaimed per step.

### Diagnosing "Locally Faster, Globally Slower"

When a kernel's probed `p50` drops by 2–3 µs yet non-probed wall `step_ms` regresses by 0.2–0.5 ms, inspect four suspects in order:
1. **Register or SMEM bloat kills PDL co-residency**: Pushing SMEM past ~200 KB or registers to `104/thread` prevents the downstream PDL kernel's CTAs from launching onto the same SM before the upstream tail finishes.
2. **Accidental fallback to a non-PDL path**: Routing a shape back to cuBLASLt or a non-PDL kernel inserts a hard grid barrier that breaks overlap across both adjacent boundaries.
3. **Cross-stream event wait placed on a PDL edge**: Putting `cudaStreamWaitEvent` between two PDL kernels severs their hardware launch edge (move the join earlier, e.g., between FC1 and FC2).
4. **Tail-wave or L2 thrashing**: Spawning extra CTAs to accelerate one kernel can push the grid over `SMs × blocks_per_SM` or evict upcoming weights from L2.

---

## 2. Treat `ptxas` and `cuobjdump --dump-sass` as Ground Truth

C++ syntax and even PTX mnemonics regularly conceal expensive `sm_100a` hardware instructions. Verify every hot-path kernel directly:

```bash
# Check register count, static SMEM, constant memory, and local-memory spills (demand 0 bytes spill)
nvcc -arch=sm_100a -O3 -std=c++20 --ptxas-options=-v -cubin kernel.cu -o /tmp/k.cubin

# Disassemble SASS and inspect LDG/STG/ATOM/MEMBAR/CCTL/BAR instructions in the hot loop
cuobjdump --dump-sass /tmp/k.cubin > /tmp/k.sass
```

### Four SM100a SASS Myth-Busters

| Source Pattern / Intuition | Actual SM100a SASS Codegen | Real Impact & Fix |
| :--- | :--- | :--- |
| Using `st.volatile.global` to clear a local Lamport ring slot "just to prevent compiler elision" | Lowers to **`STRONG.SYS`** system-scope fabric store across NVSwitch | Replace with **`st.relaxed.gpu.global`** (cross-GPU happens-before is already established by step `seq + 1`), slashing collective tail latency |
| Updating `lstate` via `atom.acq_rel.gpu` *after* storing `out_u4` | Emits **3× `MEMBAR.ALL.GPU` + `ERRBAR` + `CGAERRBAR` + `CCTL.IVALL`** (full SM L1 cache invalidation) | Hoist **`atom.relaxed.gpu.global.add.u64`** right after `__syncthreads()` to overlap `rsqrtf` + `out_u4` writes; cuts fused AR+Norm median from ~13.6 µs → ~11.6 µs |
| Declaring `void* ptrs[32]` in a kernel and indexing by `blockIdx.z` | Register file cannot dynamically index arrays; silently allocates **256 B/thread local-memory stack** with `LDL`/`STL` | Replace with a register-only `switch` selector (`select_ptr32`); local memory drops to 0 bytes |
| Merging narrow CTA and wide warp collective paths into one 512-thread kernel | Allocates **104 regs/thread × 512t = 53K regs/SM**, leaving zero headroom for PDL co-residency | Split into dedicated low-register 256t narrow and 512t warp kernels; restores ~3–4 ms/step at BS=1 |

---

## 3. Three Hardware Rulers

Before editing any kernel, calculate three physical bounds (illustrative numbers for Blackwell GB200: 148–152 SMs, ~7.5–8 TB/s HBM3e peak, 64K 32-bit regs/SM, ~228 KB SMEM/SM):

### Ruler 1: HBM Byte Floor

$$t_{\text{floor}} = \frac{\text{Bytes}_{\text{read}} + \text{Bytes}_{\text{write}}}{\text{BW}_{\text{effective}}}$$

- **Recurrent state bandwidth**: Moving recurrent GDN state in HBM from FP32 to BF16 halves the physical byte floor immediately; overlapping intermediate writes inside Pass 2 and skipping redundant `last_tb == block_id` writes approaches the remaining limit.
- **Small-M dense weights**: When a `m = 1..4` projection already runs near `weight_bytes / effective_BW + launch_floor`, arithmetic tweaks yield little—shift leverage to **PDL prologue weight preloading** and **load-time projection fusion**.
- **Data movement vs. VMM remapping**: On Blackwell, copying a ~61 MiB recurrent state D2D takes ~26 µs (~2.5 TB/s), whereas `cuMemMap` costs ~71 µs of host time per 2 MiB segment with zero batching gain—so serving-time data relocation belongs in device copies within mapped ranges, not VMM remapping.

### Ruler 2: SM Waves & Tail Effect

$$\text{Waves} = \left\lceil \frac{\text{GridCTAs}}{\text{SMs} \times \text{BlocksPerSM}} \right\rceil$$

- **The 152 vs. 153 cliff**: At 1 block/SM on 152 SMs, launching 153 CTAs pays nearly **2×** the wave latency of 152 CTAs.
- **Rescuing SM starvation**: At BS=1, `pairs = 1 × 8 = 8` GDN heads use ~5% of the GPU; a 4-CTA hardware DSMEM cluster boosts concurrency 4× while cutting state registers 4×.
- **Harvesting idle SMs**: A single-CTA `topk_sort` leaves 151 SMs idle—free compute for an auxiliary stream executing the shared expert in parallel.

### Ruler 3: Register, SMEM & Barrier Budgets

- Targeting `2 blocks/SM` (or reserving 1 block/SM for a co-resident downstream PDL kernel) with 256-thread CTAs caps registers at **`<= 128 regs/thread`** and demands SMEM well under half of `~228 KB`.
- Choosing minimum-SMEM valid configs for single-K-tile MoE FC2 unlocks downstream PDL combine co-residency even when isolated GEMM throughput looks identical.

---

## 4. Batch-Size Regime Crossovers & Physical Dispatch

Optimizations routinely invert sign across batch sizes. Never generalize a BS=1 result to BS=128, and always gate dispatch on physical quantities rather than model names or hardcoded batch checks:

| BS Regime | Dominant Physics | High-Return Moves | Moves That Invert / Regress | General Physical Gate |
| :--- | :--- | :--- | :--- | :--- |
| **BS=1** (e.g., 4 verify tokens) | Extreme latency & SM starvation; launch & NVSwitch RTT dominated | 4-CTA DSMEM GDN cluster, zero-SMEM 2-prefetch GEMV, `Tactic::Routes`, 3-ring Lamport, unbroken PDL chain | Large-tile MMA zero-padding, sort+combine overhead, multi-stage pipelines | `pairs * 8 <= sms`, `m <= 4`, `routes < held` |
| **BS=8–16** (32–64 tokens) | PDL + collective + single-wave sensitivity; just above `routes >= held` | Two-stream `shared_overlap` with FC1/FC2 join, single-CTA bitmask `topk_sort` (32/64), Lamport SASS overhaul, 1-row Lamport, 1-wave FMHA, `mTileN<=8` unroll off | Multi-CTA GDN cluster sync (`pairs*8 > sms`), unclustered split-V, high-reg monolithic kernels | `routes >= held && even < 4`, `tokens <= 32 / 64`, `rows <= grid` |
| **BS=32–64** (128–256 tokens) | Zipfian routing skew, multi-row transition, growing KV scan | Raise `token_tile` `min_tile=16`, 2-row `lamport_multirow2`, minimum-SMEM FC2 for PDL, 1024-thread `sort_routing`, Pass-2 inline state writeback, cuBLASLt `tcgen05` UMMA (`m >= 32`) | Forced multi-wave FMHA (`GmemReduction` regression), custom `mma.sync` GEMM at large `k` | `even >= 4`, `grid < rows <= 2*grid`, `mMultiCtasKvScratchBytes = 0`, `m >= 32` |
| **BS=128** (512 tokens) | HBM bandwidth, 128K KV scan, multi-row pipelining, L2 & host lock contention | `lamport_multirow_pipe2`, `rope_kv_stage_256_w4` / `gated_scatter_w4`, 64×64 shared expert, O(1) `/metrics`, `.cs` streaming cold writes, `queue_depth = 2` | Small weight tiles causing repeated weight reads, O(history) host locks, L2-polluting cold state writes | `rows > 2*grid`, `tokens >= 128`, `bytes * ranks <= 8 MiB` |

---

## 5. The Compounding Effect of Micro-Optimizations & Causal Discipline

### Illustrative End-to-End Progression (4×Blackwell TP4, 35B MoE + Hybrid GDN, 128K `124,940` cached + `4,096` uncached, MTP=3)

| Stage | Primary Engineering Lever | BS=1 | BS=8 | BS=16 | BS=32 | BS=64 | BS=128 (Total) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Initial Baseline** | Pre-fix serving path (host streaming IPC bottleneck + memory leak) | 43.4 ms | 237.4 ms | — | — | — | — |
| **Clean Fused Baseline** | Leak fixed, fused GDN/MoE/AR+Norm, zero workload hacks | 7.20 ms | 8.79 ms | 11.13 ms | 14.67 ms | 26.35 ms | 52.27 ms (8.0K tok/s) |
| **Host Lock Elimination** | O(1) `/metrics` aggregation (~928 ms → ~2.3 ms) | 5.73 ms | — | — | 14.14 ms | 22.24 ms | 33.83 ms (12.4K tok/s) |
| **Full PDL + Lamport + CUDA MTP** | End-to-end Blackwell PDL, 3-ring Lamport, load-time projection fusion, CUDA MTP | 3.68 ms | 4.94 ms | 6.62 ms | 8.82 ms | 14.14 ms | 23.34 ms (17.8K tok/s) |
| **Compounding Micro-Optimization Waves** | Stacking 10+ targeted 5–40 µs/layer & SASS wins (`shared_overlap` unbroken PDL, GDN Pass-2 inline & 4-CTA cluster, `topk_sort` 32/64, `small_bf16` GEMV/GEMM, vectorized `rms_norm`/`row_gather`, batched 3D M-RoPE, Lamport SASS overhaul) | **3.24 ms** (1,004/u) | **4.83 ms** (671/u) | **5.95 ms** (548/u) | **8.18 ms** (397/u) | **12.88 ms** (252/u) | **22.35 ms** (**18.6K tok/s**) |

Notice the final row: once a serving stack already runs at ~3.7–23.3 ms, there is rarely another single 2× silver bullet—yet disciplined compounding of 5–40 µs improvements still extracts another **4% to 12%** across every batch size on the Pareto frontier.

### Seven-Step Causal Iteration Loop

1. **Profile Before Guessing**: Attach `<probe-package-dir>`, collect `kernel_seconds` and launch counts, and compare against hardware byte floors.
2. **Isolate One Causal Change**: Group edits into attributable units so regressions and gains have unambiguous owners.
3. **Inspect `ptxas` and SASS**: Confirm zero spill, target register budget, and clean `LDG`/`STG`/`ATOM`/`MEMBAR` emission before deploying.
4. **Hot-Push on the Live Server**: Deploy via `effect generation` and read the on-demand `Sanitizer` verdict (`d_max`/`max_bound`, `d_mean`/`mean_bound`, `eps_nat_max`/`eps_nat_mean`, `poison_tampered_bytes`, and offline `worst_operator` on refusal) to catch numerical drift before the update loads.
5. **Wait Quiet Period & Sweep Full BS Range**: Enforce `>= 28 s` quiet time after background `capture.rs`/VMM activity, then benchmark BS=1..128.
6. **Peel Back or Narrow Regressions Immediately**: Never hide a per-BS regression behind an aggregate score—either tighten the physical dispatch gate or revert cleanly.
7. **Close with Lossless Verification**: Run the `<nospec-package-dir>` vs. `<spec-package-dir>` greedy exactness suite on every numerical, state, routing, or drafting change, and return the live server to `<package-dir>`.
