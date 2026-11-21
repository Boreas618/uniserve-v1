// Self-authored Blackwell sm_100a NVSwitch `multimem` All-Reduce kernels for
// UniServe `platform::Communicator` (compiled to `multicast_sm100.ptx` via
// `nvcc -ptx -O3 -std=c++17 -arch=compute_100a`).
//
// Operates transparently on arbitrary non-multicast user device buffers using
// single-packet GPU-aggregated NVSwitch barriers (`atom.acq_rel.gpu` across
// co-resident CTAs -> one `multimem.red.release.sys` per GPU) and Blackwell
// Programmatic Dependent Launch (`griddepcontrol.wait` / `launch_dependents`):
//
//   - `uniserve_ar_oneshot_{f32,bf16}` (<= 1 MiB, ping-pong 2 MiB slots):
//     stages `src_ptr` into `(seq & 1)` slot, runs ONE single-packet NVSwitch
//     barrier, and streams hardware-reduced sums via 2x-unrolled
//     `multimem.ld_reduce` straight into `dst_ptr` with zero exit barrier and
//     zero `multimem.st` traffic.
//   - `uniserve_ar_twoshot_{f32,bf16}` (1 MiB < bytes <= 24 MiB):
//     stages `src_ptr` into a disjoint 24 MiB multicast window, partitions the
//     global vector contiguously across `nranks` so every CTA stays 100%
//     utilized during 2x-unrolled `multimem.ld_reduce` + `multimem.st`, and
//     copies the reduced buffer into `dst_ptr`.
//
// `state_ptr` layout (256 B per kernel family, 128 B cache-line separated):
//   - `state_ptr[0]`  = monotonic call sequence counter (`seq`)
//   - `state_ptr[16]` = cumulative local CTA arrival counter (`local_arrive`)
//
// Caller contract: `gridDim.x` must not exceed the device's SM count so all
// CTAs are guaranteed co-resident for the GPU-wide arrival barrier.
// Safe for arbitrary mixed-size sequences, eager calls, and CUDA graph capture
// / replay with zero host synchronization or barrier resets between calls.

#include <cstdint>
#include <cuda_bf16.h>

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

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_oneshot_f32(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n_u4 = static_cast<int>(n_elems >> 2);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int v = bid * blockDim.x + tid;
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

    float* m = reinterpret_cast<float*>(mc_buf);
    float4* d = reinterpret_cast<float4*>(dst_ptr);
    v = bid * blockDim.x + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        float x0, y0, z0, w0, x1, y1, z1, w1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                     : "l"(m + v * 4));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x1), "=f"(y1), "=f"(z1), "=f"(w1)
                     : "l"(m + (v + stride) * 4));
        d[v] = make_float4(x0, y0, z0, w0);
        d[v + stride] = make_float4(x1, y1, z1, w1);
    }
    if (v < n_u4) {
        float x0, y0, z0, w0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                     : "l"(m + v * 4));
        d[v] = make_float4(x0, y0, z0, w0);
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_oneshot_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n_u4 = static_cast<int>(n_elems >> 3);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int v = bid * blockDim.x + tid;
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

    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    uint4* d = reinterpret_cast<uint4*>(dst_ptr);
    v = bid * blockDim.x + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(m + v * 4));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(m + (v + stride) * 4));
        d[v] = make_uint4(a0, b0, c0, d0);
        d[v + stride] = make_uint4(a1, b1, c1, d1);
    }
    if (v < n_u4) {
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(m + v * 4));
        d[v] = make_uint4(a0, b0, c0, d0);
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_twoshot_f32(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n_u4 = static_cast<int>(n_elems >> 2);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int v = bid * blockDim.x + tid;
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

    const int r_base = static_cast<int>((rank * n_u4) / nranks);
    const int r_end = static_cast<int>(((rank + 1) * n_u4) / nranks);
    float* m = reinterpret_cast<float*>(mc_buf);
    v = r_base + bid * blockDim.x + tid;
    for (; v + stride < r_end; v += 2 * stride) {
        float* p0 = m + v * 4;
        float* p1 = m + (v + stride) * 4;
        float x0, y0, z0, w0, x1, y1, z1, w1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                     : "l"(p0));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x1), "=f"(y1), "=f"(z1), "=f"(w1)
                     : "l"(p1));
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "f"(x0), "f"(y0), "f"(z0), "f"(w0));
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p1), "f"(x1), "f"(y1), "f"(z1), "f"(w1));
    }
    if (v < r_end) {
        float* p0 = m + v * 4;
        float x0, y0, z0, w0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "f"(x0), "f"(y0), "f"(z0), "f"(w0));
    }

    gpu_mc_barrier(
        state_ptr + 16,
        mc_flag,
        local_flag,
        nullptr,
        0,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
    v = bid * blockDim.x + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = u4[v];
        uint4 x1 = u4[v + stride];
        d4[v] = x0;
        d4[v + stride] = x1;
    }
    if (v < n_u4) {
        d4[v] = u4[v];
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_twoshot_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n_u4 = static_cast<int>(n_elems >> 3);

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int v = bid * blockDim.x + tid;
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

    const int r_base = static_cast<int>((rank * n_u4) / nranks);
    const int r_end = static_cast<int>(((rank + 1) * n_u4) / nranks);
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    v = r_base + bid * blockDim.x + tid;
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

    uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
    v = bid * blockDim.x + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = u4[v];
        uint4 x1 = u4[v + stride];
        d4[v] = x0;
        d4[v + stride] = x1;
    }
    if (v < n_u4) {
        d4[v] = u4[v];
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
