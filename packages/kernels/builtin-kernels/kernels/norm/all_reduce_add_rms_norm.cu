// SPDX-License-Identifier: Apache-2.0
//
// `all_reduce_add_rms_norm`'s module: the sum over the ranks of an axis of each rank's addend,
// added into the residual stream and normalized, in one kernel that meets the other ranks
// through the axis's multicast memory (NVSwitch `multimem`), and the C entry that launches it.
//
//   x        = Σ_ranks partial
//   c        = float(x) + float(residual)
//   residual = bf16_rn(c)
//   out      = bf16_rn(c · rsqrt(mean(c²) + eps) · (centred ? 1 + weight : weight))
//
// The base lends the multicast memory (`collective::multicast`: one region every rank of the
// axis binds its memory to, and memory of the rank alone, zeroed when the communicator was
// created) and launches the module as a collective of the axis (`collective::launch`); this
// module owns how it divides the memory and the protocol of its barriers:
//
//   region  [0, 2 MiB)        one-shot slot 0       ping-pong by the call's sequence number
//           [2 MiB, 4 MiB)    one-shot slot 1
//           [4 MiB, 6 MiB)    `all_reduce` one-shot ping-pong slots (disjoint)
//           [6 MiB, 30 MiB)   two-shot window       whole rows of a chunk (shared, exit-barrier synced)
//           [30 MiB, 32 MiB)  flags                 one-shot flag at 0, two-shot flag at 128
//   local   [0, 256)          one-shot state        [0] the call sequence, [16] CTA arrivals
//           [256, 512)        two-shot state
//
// Barriers are single-packet and GPU-aggregated: every CTA of a launch arrives on the rank's
// local counter, the last one adds one to the flag through the multicast address, and every
// rank waits for the flag to reach the sequence number times the ranks. The kernels are
// launched with programmatic dependent launch (`griddepcontrol.wait` / `launch_dependents`), so
// a kernel overlaps the end of the product before it, with at most one CTA a multiprocessor so
// the arrival barrier's CTAs are co-resident.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce_add_rms_norm.h"

// GPU-wide + NVSwitch single-packet barrier.
// Every CTA calls once its prior writes are complete; the final arriving CTA on
// each GPU observes every local CTA's writes (`atom.acq_rel.gpu`), optionally
// publishes `new_seq` once all local CTAs have finished reading the old seq,
// and emits ONE `multimem.red.release.sys` packet across NVSwitch.
__device__ __forceinline__ void gpu_mc_barrier(
    uint64_t* local_arrive,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t target_arrive,
    uint64_t target_flag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                     : "=l"(prev)
                     : "l"(local_arrive)
                     : "memory");
        if (prev + 1ULL == target_arrive) {
            if (seq_update_ptr != nullptr) {
                *seq_update_ptr = new_seq;
            }
            asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                         :
                         : "l"(mc_flag)
                         : "memory");
        }
        uint64_t v = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(v)
                         : "l"(local_flag)
                         : "memory");
        } while (v < target_flag);
    }
    __syncthreads();
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t add_bf16x2_to_f32_and_pack(
    uint32_t x_raw,
    uint32_t r_raw,
    float& c0,
    float& c1,
    float& ss) {
    float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_raw));
    float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_raw));
    c0 = xf.x + rf.x;
    c1 = xf.y + rf.y;
    ss = fmaf(c0, c0, ss);
    ss = fmaf(c1, c1, ss);
    __nv_bfloat162 packed = __floats2bfloat162_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t norm_scale_bf16x2(
    float c0,
    float c1,
    uint32_t w_raw,
    float inv_rms,
    int32_t centred) {
    float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw));
    if (centred != 0) {
        wf.x += 1.0f;
        wf.y += 1.0f;
    }
    __nv_bfloat162 packed = __floats2bfloat162_rn(c0 * inv_rms * wf.x, c1 * inv_rms * wf.y);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

// Fused 1-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`bytes <= 2 MiB`,
// `hidden <= 2048`, `hidden % 8 == 0`):
//   x        = AllReduce_Sum(src_ptr)
//   c        = float(x) + float(residual)
//   residual = bf16_rn(c)
//   out      = bf16_rn(c * rsqrt(mean(c^2) + eps) * (centred ? 1 + weight : weight))
//
// Dedicated low-register narrow kernel (`float c[8]` only, 256 threads/CTA) so each CTA uses
// ~10K registers/SM (~15% of the SM register file), preserving full Blackwell PDL overlap with
// adjacent `o_proj`/`down_proj` and `qkv_proj`/`gate_up_proj` GEMMs across BS=1..128.
// Launched with `gridDim.x` the entry's CTA count, as every kernel of the module.
extern "C" __global__ void __launch_bounds__(256) uniserve_ar_add_rms_norm_oneshot_narrow_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    // Stage local partial buffer into this call's ping-pong unicast window.
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        seq * static_cast<uint64_t>(gridDim.x),
        seq * static_cast<uint64_t>(nranks));

    uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const bool active = tid < row_u4;
    const uint4 wv = active ? w_u4[tid] : make_uint4(0, 0, 0, 0);

    // One CTA reduces + adds + normalizes whole rows (1 uint4 per thread, 8 FP32 regs/thread).
    for (int64_t r = bid; r < rows; r += gridDim.x) {
        float c[8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        if (active) {
            const int64_t idx = row_base + tid;
            uint32_t a0, b0, c0, d0;
            asm volatile(
                "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                : "l"(mc_u32 + idx * 4));
            const uint4 rv = res_u4[idx];
            uint4 new_r;
            new_r.x = add_bf16x2_to_f32_and_pack(a0, rv.x, c[0], c[1], ss);
            new_r.y = add_bf16x2_to_f32_and_pack(b0, rv.y, c[2], c[3], ss);
            new_r.z = add_bf16x2_to_f32_and_pack(c0, rv.z, c[4], c[5], ss);
            new_r.w = add_bf16x2_to_f32_and_pack(d0, rv.w, c[6], c[7], ss);
            res_u4[idx] = new_r;
        }

        ss = warp_reduce_sum_f32(ss);
        if (lane == 0) {
            smem[warp] = ss;
        }
        __syncthreads();

        if (warp == 0) {
            float block_ss = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(block_ss * inv_hidden + eps);
            }
        }
        __syncthreads();
        const float inv_rms = smem[0];
        if (r + gridDim.x < rows) {
            // Ensure every thread read `smem[0]` before the next row overwrites `smem`.
            __syncthreads();
        }

        if (active) {
            uint4 ov;
            ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
            ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
            ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
            ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
            out_u4[row_base + tid] = ov;
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// General wide 1-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`bytes <= 2 MiB`,
// `2048 < hidden <= 8192`, `hidden % 8 == 0`).
extern "C" __global__ void __launch_bounds__(256) uniserve_ar_add_rms_norm_oneshot_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        seq * static_cast<uint64_t>(gridDim.x),
        seq * static_cast<uint64_t>(nranks));

    uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    for (int64_t r = bid; r < rows; r += gridDim.x) {
        float c[4][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                uint32_t a0, b0, c0, d0;
                asm volatile(
                    "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                    : "l"(mc_u32 + idx * 4));
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(a0, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(b0, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(c0, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(d0, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = warp_reduce_sum_f32(ss);
        if (lane == 0) {
            smem[warp] = ss;
        }
        __syncthreads();

        if (warp == 0) {
            float block_ss = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(block_ss * inv_hidden + eps);
            }
        }
        __syncthreads();
        const float inv_rms = smem[0];
        if (r + gridDim.x < rows) {
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused 2-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`2 MiB < bytes <= 24 MiB`,
// `hidden <= 2048`, `hidden % 8 == 0`): dedicated warp-per-row prefill kernel (8 warps/CTA =
// 1,024 independent warps, zero CTA barriers during normalization, ~22K regs/SM).
extern "C" __global__ void __launch_bounds__(256) uniserve_ar_add_rms_norm_twoshot_warp_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int64_t r_base = (rank * n_u4) / nranks;
    const int64_t r_end = ((rank + 1) * n_u4) / nranks;
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    v = r_base + static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < r_end; v += 2 * stride) {
        uint32_t* p0 = m + v * 4;
        uint32_t* p1 = m + (v + stride) * 4;
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(p1));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
    }
    if (v < r_end) {
        uint32_t* p0 = m + v * 4;
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        nullptr,
        0,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const int num_warps = gridDim.x * 8;
    const int warp_id = bid * 8 + warp;

    for (int64_t r = warp_id; r < rows; r += num_warps) {
        float c[8][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int col = lane + k * 32;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                const uint4 xv = u4[idx];
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = warp_reduce_sum_f32(ss);
        const float inv_rms = rsqrtf(ss * inv_hidden + eps);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int col = lane + k * 32;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// General wide 2-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`2 MiB < bytes <= 24 MiB`,
// `2048 < hidden <= 8192`, chunked by whole rows by the caller when payloads exceed 24 MiB).
extern "C" __global__ void __launch_bounds__(256) uniserve_ar_add_rms_norm_twoshot_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int64_t r_base = (rank * n_u4) / nranks;
    const int64_t r_end = ((rank + 1) * n_u4) / nranks;
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    v = r_base + static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < r_end; v += 2 * stride) {
        uint32_t* p0 = m + v * 4;
        uint32_t* p1 = m + (v + stride) * 4;
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(p1));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
    }
    if (v < r_end) {
        uint32_t* p0 = m + v * 4;
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        nullptr,
        0,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    for (int64_t r = bid; r < rows; r += gridDim.x) {
        float c[4][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                const uint4 xv = u4[idx];
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = warp_reduce_sum_f32(ss);
        if (lane == 0) {
            smem[warp] = ss;
        }
        __syncthreads();

        if (warp == 0) {
            float block_ss = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(block_ss * inv_hidden + eps);
            }
        }
        __syncthreads();
        const float inv_rms = smem[0];
        if (r + gridDim.x < rows) {
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kSlotBytes = 2 * kMiB;
constexpr int64_t kTwoShotOffset = 6 * kMiB;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr int64_t kFlagOffset = 30 * kMiB;
constexpr int64_t kRegionBytes = 32 * kMiB;
constexpr int64_t kTwoShotFlagOffset = 128;
constexpr int64_t kStateBytes = 256;
constexpr int64_t kLocalBytes = 2 * kStateBytes;
constexpr unsigned kThreads = 256;
// The widest hidden width a CTA's 256 threads hold whole: 4 vectors of 8 BF16 elements each.
constexpr int64_t kMaxHidden = 8192;
// The width up to which the low-register kernels apply: one vector of 8 elements a thread.
constexpr int64_t kNarrowHidden = 2048;
// The most CTAs a launch takes, at most one a multiprocessor.
constexpr int kMaxCtas = 128;

int32_t refuse(uniserve_all_reduce_add_rms_norm_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

// The CTAs of a launch on the current device: its multiprocessors, at most `kMaxCtas`, so every
// CTA of the arrival barrier is resident at once. Read once per device.
int ctas() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int cached = counts[device].load(std::memory_order_relaxed);
  if (cached == 0) {
    int multiprocessors = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) !=
        cudaSuccess) {
      return 0;
    }
    cached = multiprocessors < kMaxCtas ? multiprocessors : kMaxCtas;
    counts[device].store(cached, std::memory_order_relaxed);
  }
  return cached;
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), int grid, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t launch(uniserve_all_reduce_add_rms_norm_call* call, cudaStream_t stream) {
  if (call->rows <= 0) {
    return 0;
  }
  if (call->hidden <= 0 || call->hidden > kMaxHidden || call->hidden % 8 != 0) {
    return refuse(call, "all_reduce_add_rms_norm reduces rows of a multiple of 8 BF16 features, up to 8192");
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(call, "all_reduce_add_rms_norm divides 30 MiB of multicast memory and 512 bytes of the rank's own");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce_add_rms_norm meets two or more ranks");
  }
  if (!aligned(call->x) || !aligned(call->residual) || !aligned(call->weight) || !aligned(call->out)) {
    return refuse(call, "all_reduce_add_rms_norm reads and writes 16-byte vectors of its operands");
  }
  const int grid = ctas();
  if (grid <= 0) {
    return refuse(call, "all_reduce_add_rms_norm cannot read the device's multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset);
  auto* state1 = reinterpret_cast<uint64_t*>(local);
  auto* state2 = reinterpret_cast<uint64_t*>(local + kStateBytes);

  const int64_t row_bytes = call->hidden * 2;
  const int64_t bytes = call->rows * row_bytes;
  const float eps = call->eps;
  const int32_t centred = static_cast<int32_t>(call->centred);

  // A step's rows up to one slot reduce in one launch and one barrier: the slot of the call's
  // sequence number holds this rank's addends, and every rank reads the sums through the
  // multicast address. The narrow kernel keeps 8 FP32 values a thread, so it overlaps the
  // adjacent products under programmatic dependent launch.
  if (bytes <= kSlotBytes) {
    auto kernel = call->hidden <= kNarrowHidden ? uniserve_ar_add_rms_norm_oneshot_narrow_bf16
                                                : uniserve_ar_add_rms_norm_oneshot_bf16;
    cudaError_t status = launch_pdl(
        kernel, grid, stream, static_cast<const void*>(call->x), call->residual,
        static_cast<const void*>(call->weight), call->out, static_cast<void*>(uc),
        static_cast<void*>(uc + kSlotBytes), static_cast<void*>(mc),
        static_cast<void*>(mc + kSlotBytes), mc_flag, uc_flag, state1, call->ranks, call->rows,
        call->hidden, eps, centred);
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Larger steps (prefill chunks) go in chunks of whole rows through the two-shot window, so
  // each row's norm stays inside one launch.
  const int64_t chunk_rows = kTwoShotBytes / row_bytes > 0 ? kTwoShotBytes / row_bytes : 1;
  for (int64_t first = 0; first < call->rows; first += chunk_rows) {
    const int64_t rows = call->rows - first < chunk_rows ? call->rows - first : chunk_rows;
    const int64_t offset = first * row_bytes;
    auto kernel = call->hidden <= kNarrowHidden && rows >= 2 * grid
                      ? uniserve_ar_add_rms_norm_twoshot_warp_bf16
                      : uniserve_ar_add_rms_norm_twoshot_bf16;
    cudaError_t status = launch_pdl(
        kernel, grid, stream, static_cast<const void*>(static_cast<const char*>(call->x) + offset),
        static_cast<void*>(static_cast<char*>(call->residual) + offset),
        static_cast<const void*>(call->weight),
        static_cast<void*>(static_cast<char*>(call->out) + offset),
        static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
        reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(mc_flag) + kTwoShotFlagOffset),
        reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(uc_flag) + kTwoShotFlagOffset),
        state2, call->rank, call->ranks, rows, call->hidden, eps, centred);
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

/// The module's entry: the launch, and an exception turned into a message.
extern "C" int32_t uniserve_launch(uniserve_all_reduce_add_rms_norm_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_reduce_add_rms_norm's launch failed without stating why");
  }
}
