# Full-Spectrum GPU & Runtime Optimization Catalog

This catalog organizes proven EvoServe optimizations across seven architectural layers. Each layer includes both large structural levers and smaller 5–30 µs micro-optimizations, along with the physical crossover conditions that determine where each technique wins or loses.

---

## Layer 1: Collectives, Fused Norm & Distributed Argmax

> **Typical Leverage**: Very high. In a 40+ layer decoder running two TP collectives per layer (~80–90 calls/step), cutting each collective from 25–40 µs down to **~11–12 µs** removes **>1.2–2.0 ms/step**; SASS-level refinements alone shave ~2 µs × 86 ≈ **170 µs/step**.

### 1.1 Zero-Barrier 3-Ring NVSwitch Multimem Lamport (`all_reduce_add_rms_norm`)

- **Multicast Window Layout**: Reserve a 2 MiB-aligned lent multicast region (e.g., 58 MiB total):
  - `[0, 32)` MiB: classic ping-pong one-shot, two-shot chunk window, and barrier flags;
  - `[32, 56)` MiB: `3 × 8 MiB` 3-ring Lamport slots (`all_reduce_add_rms_norm`), divided into fixed per-rank lanes covering `NRanks × bytes <= 8 MiB` (up to BS=128 / 512 BF16 tokens at TP4, hidden `<= 2048`);
  - `[56, 57.5)` MiB: `3 × 512 KiB` 3-ring Lamport slots dedicated to `all_reduce_argmax`.
- **Zero-Barrier Protocol**:
  1. Scrub `-0.0bf16` (`0x8000`) from local inputs so `-0.0bf16` acts as the unready sentinel;
  2. Broadcast local vectors to `slot = seq % 3` via one `multimem.st.relaxed.sys.global.v4.bf16x2`;
  3. **During NVSwitch flight time**, reset `clear_slot = (seq + 2) % 3` back to `-0.0bf16`;
  4. Poll peer lanes in `uc_slot` until non-sentinel, accumulate `x_self + peers + residual` in FP32 registers, write updated `residual`, run warp+CTA RMSNorm reduction, and store `out`.
- **Row-Count Physical Dispatch** (sharing one 3-ring state layout):
  - `rows <= grid` (e.g., BS=1–32): single-row low-register `lamport_narrow_bf16`;
  - `grid < rows <= 2 * grid` (e.g., BS=64): register-resident 2-row `lamport_multirow2_bf16` (eliminates second `src` read and fuses both rows' RMSNorm into one `__syncthreads()` over `smem[2][8]`);
  - `rows > 2 * grid` (e.g., BS=128): 2-row-pipelined `lamport_multirow_pipe2_bf16`;
  - `bytes * NRanks > 8 MiB` (prefill chunks): chunked `twoshot_warp_bf16` / `twoshot_bf16`.

### 1.2 SM100a SASS Overhaul for Lamport Collectives (~2 µs/call × 86 ≈ 170 µs/step)

Inspecting `cuobjdump --dump-sass` on `all_reduce_add_rms_norm` and `all_reduce_argmax` exposes three high-impact hardware wins:

1. **Replace `st.volatile.global` with `st.relaxed.gpu.global` for Local Ring Clear**:
   - On SM100a, `st.volatile` lowers to `.sys`-scope fabric flushes (`STRONG.SYS`). Clearing local unicast receive lanes of `(seq + 2) % 3` needs only **`st.relaxed.gpu.global.v4.b32`** (or `.u64` for argmax): the intervening `seq + 1` collective establishes cross-GPU happens-before before any peer ever writes `clear_slot` at `seq + 2`.
2. **Branchless Parallel Peer `LDG` Polling**:
   - Precompute peer rank indices without branches (`peer_ranks[i] = (rank + 1 + i) & (NRanks - 1)`, removing `if (r == rank) continue`);
   - Issue all `NRanks - 1` `ld.relaxed.sys.global.v4.b32` loads back-to-back in flight before testing sentinels, then retry only remaining peers tracked in a `pending` bitmask.
3. **Hoist Relaxed L2 Arrival Atomic to Eliminate Triple `MEMBAR` + `CCTL.IVALL`**:
   - Issuing `atom.acq_rel.gpu` / `st.release` *after* `out_u4` writes causes SM100a to emit **3× `MEMBAR.ALL.GPU` + `ERRBAR` + `CGAERRBAR` + `CCTL.IVALL`** (invalidating the entire SM L1 cache).
   - Once threads pass the RMSNorm `__syncthreads()`, every warp has finished reading `lstate[0..1]` and `clear_n_u4`. Issue **`atom.relaxed.gpu.global.add.u64`** on `tid == 0` right there so its L2 round-trip overlaps `rsqrtf`, `norm_scale`, and `out_u4` stores; the final arriving CTA writes `lstate[5 + slot]` and `lstate[1]` with `st.relaxed.gpu.global.u64` and immediately emits `griddepcontrol.launch_dependents`.

### 1.3 Single-Packet GPU-Aggregated Barrier (Non-Lamport Path)

For init barriers and classic one-shot/two-shot paths (`gpu_mc_barrier`): every CTA arrives locally via `atom.acq_rel.gpu.global.add.u64`; only the **single final CTA** emits one `multimem.red.release.sys.global.add.u64` across NVSwitch, spins alone on `local_flag`, and wakes sibling CTAs via local L2 `st.release.gpu` (preventing up to 127 CTAs from hammering `.sys` bandwidth). Passing weighted `arrive_inc` summing to a fixed `arrival_stride` keeps `state == seq * arrival_stride` invariant across variable grid sizes.

### 1.4 Split Low-Register Kernels Over Monolithic Dispatch

Merging narrow CTA and wide warp collective paths into a single 512-thread kernel bloats allocation to the worst branch (e.g., `104 regs/thread × 512t = 53K regs/SM`), blocking co-resident PDL execution. Keeping dedicated low-register 256-thread narrow kernels separate from 512-thread warp kernels restores full PDL overlap.

### 1.5 Fused `AllReduceArgmax` & Replicated Untied `embed_tokens`

- **`AllReduceArgmax`**: For greedy decoding/verification across vocab-parallel TP shards, each rank computes its local `(max_logit, token_id)` packed into one order-preserving `uint64_t` (ordered logit bits in high 32 bits, `~token_id` in low 32 bits for deterministic lowest-ID tie-breaking), reduces 8 bytes/row across ranks via 3-ring Lamport (with split-vocab support for small `rows`), and writes `out_tok` directly—eliminating full-vocab `all_gather` + `Sample` (~10–14 µs/step). Omit `launch_dependents` when downstream consumers (`Accept`) do not use PDL.
- **Replicated Untied `embed_tokens`**: Holding the full untied embedding matrix on every TP rank trades modest HBM capacity to eliminate `1 + D` AllReduce barriers per step across backbone and MTP drafting.

---

## Layer 2: Blackwell PDL (Programmatic Dependent Launch) Pipeline

> **Typical Leverage**: Very high. Across 350–400+ CUDA Graph kernel launches per decode step, unbroken PDL hides **~1.8–2.5 ms/step** of kernel launch tails and memory latency.

### 2.1 Three-Stage PDL Kernel Structure

Compile kernels with `pdl = True` (`launch_pdl: true`, `cudaLaunchAttributeProgrammaticStreamSerialization = 1`) and structure each kernel into three explicit zones:

```cuda
// 1. Prologue overlap (BEFORE griddepcontrol.wait):
//    Load upstream-independent data: weights, residuals, static tables, prior states, routing metadata.
preload_independent_operands();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

// 2. Critical path: consume upstream output and write primary output.
compute_and_store_primary_output();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

// 3. Epilogue shadow (AFTER launch_dependents):
//    Deferred writebacks not consumed by the immediately following kernel (checkpoints, state history).
write_deferred_state();
```

### 2.2 High-Value Prologue & Epilogue Placements

- **Prologue preloading before `wait`**:
  - `rms_norm`: preload full gain vector `w` (`4 × uint4`) into registers;
  - `small_bf16`: preload first two `uint4` weight tiles (GEMV) or stage-0 `weight` (MMA GEMM);
  - `all_reduce_add_rms_norm`: preload norm `weight` and `residual` rows;
  - `gdn_cuda`: preload `conv_weight` into SMEM and initial `MATRICES` state;
  - `rope_kv_stage`: preload `q/k_weight`, `queries`, `slots`, and vectorized `float4` `cos`/`sin`;
  - `shared_overlap` combine: preload FP32 `shared_out`, `expanded_to_permuted`, and `route_weights` behind FC2's tail.
- **Epilogue deferral after `launch_dependents`**:
  - `gdn_conv_recurrent_norm`: release downstream `out_proj` immediately after storing `out_ptr`, hiding final-token `WINDOW` and `MATRICES` state writebacks under `out_proj`'s weight fetch.

### 2.3 Four PDL Chain Breakers to Eliminate

1. **Non-PDL library calls** (e.g., cuBLASLt at small `m`) inject full grid drains on the stream.
2. **Misplaced cross-stream event waits** (`cudaStreamWaitEvent`) between two PDL kernels sever the hardware dependency edge.
3. **Excessive SMEM or register footprints** (e.g., 218–230 KB SMEM in an upstream GEMM) physically prevent the downstream PDL kernel's CTAs from co-residing on the SM even when PDL is enabled.
4. **Device probe markers** (`range_marker`) intentionally serialize around each kernel for measurement; evaluate real PDL gains only without probes.

---

## Layer 3: MoE & Shared-Expert Scheduling

> **Typical Leverage**: High. Across 40+ MoE layers, two-stream shared-expert overlap, bitmask fused routing, and SM100 tactic tuning shave **~8 µs/layer** (~350 µs/step at mid-BS) and prevent multi-read weight amplification at larger BS.

### 3.1 Two-Stream Shared-Expert Overlap with Unbroken FC2 → Combine PDL (`shared_overlap`)

- **Physical Opportunity**: `topk_sort` / `sort_routing` occupy only 1 SM, leaving 151 SMs idle, whereas routed `FC1`/`FC2` use ~255 regs/thread across the whole GPU. Running the independent shared-expert MLP serially after `FC2` adds 4–5 µs/layer directly to the critical path.
- **Three-Phase Execution**:
  - **Phase 0 (fork before `topk_sort`)**: Obtain a dedicated `(device, main_stream)` non-blocking auxiliary stream and event pair from `StreamRegistry` (1-to-1 per main stream so concurrent background `CaptureMode::Relaxed` captures never collide with the serving stream). Fork via `cudaEventRecord` + `cudaStreamWaitEvent`, run 4-warp double-buffered `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` into an **unrounded FP32 buffer** `shared_out[tokens, n]` (preserving bit-exact fused FP32 accumulation precision), and record `join_ev`.
  - **Phase 2 (join between FC1 and FC2)**: Issue `cudaStreamWaitEvent(main_stream, join_ev)` **between `FC1` (`gate_up`) and `FC2` (`down`)**. Because `shared_expert_write_f32` already finished during `topk_sort + FC1`, this join incurs zero wait and leaves a **direct, unbroken Blackwell PDL edge from `FC2` into the combine kernel**.
  - **Phase 1 (PDL combine after FC2)**: Zero-SMEM, zero-barrier, 64-thread (2-warp), 1-token-per-CTA kernel (`evoserve_combine_add_f32_bf16`) covering 512 contiguous BF16 columns per CTA (4 full 128B cache lines per warp). Because all threads in a CTA share one token `m`, `perm[m, r]` and `rw[m, r]` are **warp-uniform** (zero divergent gathers). Preloads `shared_out`/`perm`/`rw` before `griddepcontrol.wait`, accumulates all `top` routed outputs into FP32, and rounds once to BF16.

### 3.2 Fused Single-CTA Bitmask `topk_sort` & Wide `sort_routing`

- **`topk_sort`** (`tokens <= 64`, 256 experts, `top = 8`): Single-CTA 32-warp (1024-thread) PDL kernel fusing `topk_softmax` and `sort_routing`. Stores expert presence in `uint32_t expert_mask[256][kMaxWords]` (1–2 KiB SMEM), turning Phase-2 counts and Phase-3 ranks into **single-cycle `__popc`** instructions with zero bank conflicts, while occupying only 1 SM so the auxiliary shared-expert stream gets 151 SMs. Specialize `kMaxWords = 1` (`tokens <= 32`, 1 pass, lower register pressure) separately from `kMaxWords = 2` (`32 < tokens <= 64`, 2 passes).
- **`sort_routing`** (`tokens > 64`): Scale to 1024 threads (32 warps), pack intra-chunk warp counts in `uint16_t` (`kChunk = 4096 < 65535`, 16 KiB SMEM, 32-bit vectorized zeroing), pre-zero `warp_counts` before `pdl_wait`, and deduplicate per-warp expert hits with `__match_any_sync`.

### 3.3 Physical MoE Tactic Selection (`Tactic::Routes` vs. `Tactic::Tiles`)

- **`routes < held` (fewer than 1 route per expert on average, e.g., BS=1–4)**: Select `Tactic::Routes` (per-route GEMM with shared expert fused into the down-projection epilogue). Avoids running mostly empty 8-row tiles plus sort and combine overhead.
- **`routes >= held`**: Select `Tactic::Tiles` (grouped GEMM):
  - Once `even = routes / held >= 4` (e.g., BS=32 at 128 tokens), raise `min_tile` from `8` to **`16`** so Zipfian hot experts do not spill across two 8-row tiles and read weights twice; keep `even <= 2` (BS=8/16) on tight 8-row tiles;
  - Enable `(2, 1)` thread-block clusters only when `tile >= 64` and `(2 * width) % 256 == 0 && hidden % 256 == 0`.

### 3.4 SM100 `routed_gemm` Tactic Refinements & Shared-Expert CTA Sizing

- **Single-K-tile routed GEMM** (`contraction_k <= mTileK && mTileN >= 16`, e.g., FC2 with `K = 128`): 4 pipeline stages already hide TMA latency; deeper pipelines consume 218–230 KB SMEM and block downstream PDL co-residency. Select the **minimum `mSharedMemSize`** valid configuration matching the tile/cluster geometry.
- **Narrow bandwidth-bound multi-K-tile GEMM** (`mTileN <= 8 && mUseUnrollLoop2xForMma`, e.g., FC1 with `K = 2048`): Disable 2× MMA loop unrolling (`mUseUnrollLoop2xForMma = false`) to remove double-stage stall/register overhead while preserving maximum persistent TMA prefetch depth.
- **Persistent Scheduling**: Use `TileScheduler::Persistent` to eliminate tail-wave imbalance across experts.
- **Shared-expert CTA granularity**: Match tile size to token count—`small` (`<=8`, SMEM-staged activations, 1 warp/output channel), `narrow` (`<=32`, 32×16×64), `med` (`<=512`, 32×32×64), `large` (`>512`, 64×64×64 cutting weight reads 4×); inside `shared_overlap`, use `32×32` for `<=128` tokens (leaving SMs free for routing) and `64×64` above `128`.

---

## Layer 4: Linear Attention / GDN Fusion & State Management

> **Typical Leverage**: High. Replacing register-spilling Triton recurrent kernels (255 regs + 104B spill, 60–97 µs/layer) with zero-spill fused CUDA kernels cuts latency to **~21–28 µs/layer** (>1.2 ms/step across 30 layers).

### 4.1 Single-Kernel `Conv1d + Recurrent + GatedRMSNorm` Fusion (`gdn_cuda`)

- Fuse `causal_conv1d(WIDTH=4, SiLU)` + recurrent Gated Delta Rule (`K=V=128`) + `gated_rms_norm` into one kernel, eliminating 30 `causal_conv1d` launches and `[tokens, channels]` HBM round-trips per step.
- Hold conv history (`s_hv`/`s_ha`) and prefetched `conv_weight` in SMEM under `__launch_bounds__(256, 2)` to stay **`<= 128 regs/thread` with 0 bytes spill**.
- During the 4-warp RMSNorm epilogue (`tid < 128`), use partial PTX barrier **`bar.sync 1, 128`** instead of full-CTA `__syncthreads()`.

### 4.2 BF16 HBM State with Single-Step Rounding Parity

- Store recurrent state matrices in BF16 in HBM (halving state footprint and bandwidth via coalesced 64-bit `uint2` loads/stores) while executing all recurrence arithmetic in FP32 registers.
- **Lossless multi-token verification invariant**: At the end of each token inside a multi-token verify loop, explicitly round register state `s[ki][0..3]` via `__floats2bfloat162_rn` → `__bfloat1622float2` so multi-token verify trajectories match single-token decode state rounding bit-for-bit.

### 4.3 Pass-2 Inline Async BF16 Writeback & Deferred Tail Stores

- **Inline Pass-2 writeback**: Reuse the already-packed `b0`/`b1` (`__nv_bfloat162` → `uint2`) directly inside Pass 2 to issue **`st.global.cs.v2.u32`** for intermediate `per_token` and `checkpoint` blocks—zero redundant BF16 conversions and full overlap of 32 KiB/head HBM writes with `partial_q` reduction, `__syncthreads()`, and `RMSNorm`.
- **Deferred final writeback + redundant-write skip**: Emit `griddepcontrol.launch_dependents` right after writing `out_ptr` to launch `out_proj` early, then write final `WINDOW` and `MATRICES` states (`st.global.cs` for non-live snapshots to spare L2, standard store for LIVE blocks, skipping redundant writes when `last_tb == block_id`).

### 4.4 Situational Crossover: 4-CTA DSMEM Cluster vs. Single-CTA vs. Non-Clustered Split-V

- **4-CTA Blackwell DSMEM Cluster (`EVOSERVE_CLUSTER_V = 4`, `pairs * 8 <= sms`)**: At extreme SM under-subscription (`pairs = rows * value_heads`, e.g., BS=1–2 with 8–16 pairs on 152 SMs), splitting `V = 128` across a 4-CTA hardware thread-block cluster multiplies active SMs 4×, slashes state registers from 64 to 16/thread, keeps full 64-bit `uint2` coalesced I/O, and reduces RMSNorm across CTAs via `barrier.cluster` + `mapa.shared::cluster` (~40 ns) using double-buffered `s_cta_ss[2]`.
- **Single-CTA (`pairs * 8 > sms`, e.g., BS >= 8)**: Once SMs are sufficiently subscribed, single-CTA execution wins by avoiding all inter-CTA synchronization.
- **Avoid non-clustered 2-CTA split-V**: Splitting `V` across unclustered CTAs duplicates Q/K/conv work and forces L2/GMEM cross-block synchronization whose overhead outweighs SM occupancy gains.

---

## Layer 5: Dense Small-M GEMM/GEMV & Load-Time Projection Fusion

> **Typical Leverage**: Medium-high. Eliminates non-PDL cuBLASLt barriers at small `m` and collapses 2×–3× separate projections into single GEMMs across all batch sizes.

### 5.1 Blackwell PDL Small-M BF16 Kernels (`small_bf16`) & Crossover Boundary

- **`m <= 4` (Zero-SMEM 2-Deep Register-Prefetched GEMV)**: `evoserve_gemv_bf16_m{1,4,8}_r{1,2,4}` streams `uint4` weights straight into registers with L1-cached inputs and FP32 `fmaf`, preloading the first two `uint4` weight tiles before `griddepcontrol.wait`. Dynamically selects `rows_per_cta ∈ {1, 2, 4}` from `(n, k)` (`r=4` uses 1 warp/row with **zero `__syncthreads()`**).
- **`5 <= m <= 16` (Zero-Mainloop-Barrier Tensor-Core GEMM)**: 4-warp (128-thread) intra-CTA split-K (`kBK = 32`, 128 K/iter), per-warp independent 3-stage `cp.async` rings (`kSmemStride = 40` BF16 for bank-conflict-free `cp.async` + `ldmatrix`) + `mma.sync.m16n8k16` with **zero mainloop `__syncthreads()`**; epilogue reuses spent stage SMEM for a single-barrier 4-warp FP32 reduction (`m16n8` for `n <= 1024`, `m16n16` for `n > 1024`, and `m32n16` under `__launch_bounds__(128, 2)`).
- **Situational Crossover vs. cuBLASLt**: Custom `mma.sync` small-M kernels shine at `m <= 16` where cuBLASLt wastes MMA tiles and breaks PDL; at **`m >= 32` with large `k`**, cuBLASLt's Blackwell `tcgen05` UMMA pipelines deliver substantially higher tensor-core throughput and typically win.

### 5.2 Load-Time De-Interleaving & Projection Fusion

- **Attention `Q|Gate|K|V`**: De-interleave `[q_0, g_0, q_1, g_1, ...]` rows at checkpoint load time and concatenate `[Q | Gate | K | V]` into one `Linear`—3 GEMMs → 1 GEMM with zero runtime `Contiguous` copy.
- **MoE `fused_moe_in`**: Concatenate `router gate` + `shared_expert_gate` (padded to a multiple of 8 rows to preserve 16-byte alignment and Blackwell `tcgen05` constraints) + `shared_expert.{gate_proj, up_proj}` into one GEMM.
- **GDN input projection & MTP `dual_norm_cat`**: Fuse multi-branch input projections and dual-input RMSNorm + concatenation into single PDL launches.

---

## Layer 6: Attention, Positional Encoding & Speculative MTP

> **Typical Leverage**: Medium-high. Removes multiple memory-bound pre/post attention launches per layer and keeps 128K KV scanning optimal across BS=1..128.

### 6.1 Fused Attention Pre/Post Kernels (`fused_attention`)

- **`RopeKvStage`**: Fuses Q/K per-head RMSNorm + split-half partial/full RoPE + paged K/V cache writes (with page init flags) + verify query right-alignment staging. When `head_dim == 256 && pairs % 8 == 0`, uses a **zero-SMEM warp path** exchanging split-half partners via **`__shfl_sync`**, preloading weights, `slots`, and `float4` `cos`/`sin` before `griddepcontrol.wait`. At `tokens >= 64 && tokens % 4 == 0`, switches to `256_w4` (4 tokens/CTA).
- **`GatedScatter`**: Fuses verify output left-alignment un-staging (zeroing padding past `queries[row]`) + `attended * sigmoid(gate)`. At `tokens >= 128 && width >= 1024`, switches to `w4` (1024 columns/CTA).

### 6.2 `trtllm-gen` FMHA Scheduling Policy

- **Decode / Verify**: Keep `mMultiCtasKvMode = true`, `mMultiCtasKvScratchBytes = 0`, and `enable_pdl = true` (**1-wave KV-split**). Small batches split KV within one wave (`CgaSmemReduction` / 1-wave `GmemReduction`) to fill SMs, while BS=64/128 walk long contexts in lockstep without multi-wave GMEM reduction overhead. Forcing 4-wave split-KV trades a small BS=1 gain (~0.1 ms) for heavy BS=64/128 regressions (+1–2.6 ms).
- **Prefill**: Use `TileScheduler::Persistent`.

### 6.3 Batched 1D/3D M-RoPE & Native PDL CUDA MTP Step Kernels

- Lay out chained MTP draft positions as **`[pos_axes, chain_steps * rows]`** rather than `[chain_steps, pos_axes, rows]` so both 1D RoPE and 3D M-RoPE evaluate across all chained draft steps in a **single `rotary` launch**, followed by zero-copy `narrow` slices per draft step.
- Replace Triton draft preparation / proposal-packing scripts with native PDL CUDA kernels (`mtp_step`) to lower launch latency and keep the drafting chain PDL-contiguous.

---

## Layer 7: Compounding Micro-Optimization Library (5–30 µs Each)

> **Compounding Leverage**: Each item below typically saves 1–30 µs per invocation or tens of microseconds per step. Stacked across 40–86 layers and hot runtime loops, they routinely deliver **0.5–1.5 ms/step**—and eliminating host-side lock bottlenecks can unlock >15 ms at high BS.

1. **16-Byte `uint4` Vectorized Loads/Stores with Aligned Fast Paths**:
   - `rms_norm` (256 threads, `4 × uint4`/thread covering up to 8192 cols, register-resident allowing in-place `y == x` aliasing, ~6–7 µs median);
   - `row_gather` (byte-generic 16B `uint4` kernel replacing Triton `embedding` and `index_select`, ~6–7 µs);
   - `copy_rows_batch` (4-way unrolled `uint4` copy + **skip-same-row** eliminating ~50% of verify state copies + `ld.global.cs` / large-copy `st.global.cs`).
2. **`__launch_bounds__` & Zero-Spill Discipline**:
   - Replace dynamically indexed pointer/accumulator arrays with register-only `switch` selectors (`select_ptr32` in `copy_rows_batch` removes 256B local-memory stack per thread);
   - `#pragma unroll` all fixed-size register arrays and offload small read-only tables (`conv_weight`) to SMEM to stay `<= 128 regs` with 0 spill bytes.
3. **Warp Shuffles & Partial Barriers Over `__syncthreads()`**:
   - Prefer `__shfl_xor_sync` / `__shfl_sync` for reductions and channel exchanges; use `bar.sync 1, 128` when only 4 warps participate; design 1-warp/row or 1-token/CTA kernels (`gemv_r4`, `norm_rope_head_bf16`, `combine_add_f32_bf16`) with **zero `__syncthreads()`**.
4. **Branchless Hot Loops & Compile-Time Specialization**:
   - Replace `if (r == rank)` with modular ring indexing `(rank + 1 + i) & (NRanks - 1)`;
   - Specialize hot constants (`top == 8`, `NRanks ∈ {2, 4, 8}`, `kM ∈ {1, 4}`, `kMaxWords ∈ {1, 2}`) via templates to strip loop overhead and branches.
5. **Deliberate Cache-Hierarchy Hints (`__ldg`, `ld.global.cs`, `st.global.cs`)**:
   - Route read-only tables, weights, and routing indices through `__ldg`;
   - Stream one-shot snapshot reads and cold checkpoint/per-token state writes via `.cs` so L2 stays hot for upcoming layer weights and LIVE recurrent states.
6. **Eliminate Temporary Tensors & Redundant Copies**:
   - Fuse in-place writes, de-interleave at weight load time, slice with zero-copy `narrow`, and drop intermediate tensors promptly to keep peak workspace low.
7. **Host Control-Plane & Scheduler Bubble Removal**:
   - **O(1) `/metrics` aggregation**: Avoid O(history) scans under observation locks; cutting scrape time from ~900 ms to ~2 ms eliminates dramatic high-BS step stalls.
   - **Buffer-pool indexing & Storage Server quota/polling tightening**: Keeps host scheduling flat on 128K prefix caches.
   - **Static CUDA Graph buckets + `device_config.queue_depth = 2` + off-thread graph retargeting**: Hides CPU batch assembly and readback latency behind GPU execution (pairing with ring-buffered device `Slots` to remove implicit `stream.synchronize()` drains).
