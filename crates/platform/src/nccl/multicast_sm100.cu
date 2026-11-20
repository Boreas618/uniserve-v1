// Self-authored Blackwell sm_100a NVSwitch `multimem` All-Reduce kernels for
// UniServe `platform::Communicator` (compiled to `multicast_sm100.ptx` via
// `nvcc -ptx -O3 -std=c++17 -arch=compute_100a`).
//
// Operates transparently on arbitrary non-multicast user device buffers:
//   - `uniserve_ar_oneshot_{f32,bf16}` (fixed 32 CTAs x 512 threads, <= 2 MiB):
//     copies `src_ptr` into a ping-pong multicast staging slot (`seq & 1`),
//     runs ONE per-CTA `multimem.red.release.sys` / `ld.acquire.sys` barrier,
//     and streams hardware-reduced sums via `multimem.ld_reduce` straight into
//     `dst_ptr` with zero exit barrier and zero `multimem.st` traffic.
//   - `uniserve_ar_twoshot_{f32,bf16}` (fixed 128 CTAs x 512 threads, <= 24 MiB):
//     partitions each CTA's contiguous slice across `nranks`, stages into a
//     disjoint multicast window, runs 2x-unrolled `multimem.ld_reduce` +
//     `multimem.st`, and copies the reduced slice into `dst_ptr`.
//
// Safe for arbitrary mixed-size sequences, eager calls, and CUDA graph capture
// / replay with zero host synchronization or barrier resets between calls.

#include <cstdint>

__device__ __forceinline__ void mc_barrier_u64(
    uint64_t* mc_flag,
    uint64_t* local_flag,
    int bid,
    uint64_t target) {
    if (threadIdx.x == 0) {
        uint64_t* m = mc_flag + bid;
        uint64_t* l = local_flag + bid;
        asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                     :
                     : "l"(m)
                     : "memory");
        uint64_t v = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(v)
                         : "l"(l)
                         : "memory");
        } while (v < target);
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
    uint64_t* __restrict__ seq_ptr,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    __shared__ uint64_t seq_s;
    if (tid == 0) {
        seq_s = seq_ptr[bid] + 1ULL;
        seq_ptr[bid] = seq_s;
    }
    __syncthreads();
    const uint64_t seq = seq_s;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const int n_u4 = static_cast<int>(n_elems >> 2);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    for (int v = bid * blockDim.x + tid; v < n_u4; v += stride) {
        u4[v] = s4[v];
    }
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, seq * static_cast<uint64_t>(nranks));

    float* m = reinterpret_cast<float*>(mc_buf);
    float4* d = reinterpret_cast<float4*>(dst_ptr);
    int v = bid * blockDim.x + tid;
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
    uint64_t* __restrict__ seq_ptr,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    __shared__ uint64_t seq_s;
    if (tid == 0) {
        seq_s = seq_ptr[bid] + 1ULL;
        seq_ptr[bid] = seq_s;
    }
    __syncthreads();
    const uint64_t seq = seq_s;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const int n_u4 = static_cast<int>(n_elems >> 3);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    for (int v = bid * blockDim.x + tid; v < n_u4; v += stride) {
        u4[v] = s4[v];
    }
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, seq * static_cast<uint64_t>(nranks));

    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    uint4* d = reinterpret_cast<uint4*>(dst_ptr);
    int v = bid * blockDim.x + tid;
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
}

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_twoshot_f32(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ seq_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_u4 = static_cast<int>(n_elems >> 2);
    const int cta_base = static_cast<int>((static_cast<int64_t>(bid) * n_u4) / gridDim.x);
    const int cta_end = static_cast<int>((static_cast<int64_t>(bid + 1) * n_u4) / gridDim.x);
    const int cta_len = cta_end - cta_base;

    __shared__ uint64_t seq_s;
    if (tid == 0) {
        seq_s = seq_ptr[bid] + 1ULL;
        seq_ptr[bid] = seq_s;
    }
    __syncthreads();
    const uint64_t seq = seq_s;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    for (int v = cta_base + tid; v < cta_end; v += blockDim.x) {
        u4[v] = s4[v];
    }
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int r_base = cta_base + static_cast<int>((rank * cta_len) / nranks);
    const int r_end = cta_base + static_cast<int>(((rank + 1) * cta_len) / nranks);
    float* m = reinterpret_cast<float*>(mc_buf);
    int v = r_base + tid;
    for (; v + blockDim.x < r_end; v += 2 * blockDim.x) {
        float* p0 = m + v * 4;
        float* p1 = m + (v + blockDim.x) * 4;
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
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
    for (int i = cta_base + tid; i < cta_end; i += blockDim.x) {
        d4[i] = u4[i];
    }
}

extern "C" __global__ void __launch_bounds__(512) uniserve_ar_twoshot_bf16(
    const void* __restrict__ src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ seq_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_u4 = static_cast<int>(n_elems >> 3);
    const int cta_base = static_cast<int>((static_cast<int64_t>(bid) * n_u4) / gridDim.x);
    const int cta_end = static_cast<int>((static_cast<int64_t>(bid + 1) * n_u4) / gridDim.x);
    const int cta_len = cta_end - cta_base;

    __shared__ uint64_t seq_s;
    if (tid == 0) {
        seq_s = seq_ptr[bid] + 1ULL;
        seq_ptr[bid] = seq_s;
    }
    __syncthreads();
    const uint64_t seq = seq_s;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    for (int v = cta_base + tid; v < cta_end; v += blockDim.x) {
        u4[v] = s4[v];
    }
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int r_base = cta_base + static_cast<int>((rank * cta_len) / nranks);
    const int r_end = cta_base + static_cast<int>(((rank + 1) * cta_len) / nranks);
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    int v = r_base + tid;
    for (; v + blockDim.x < r_end; v += 2 * blockDim.x) {
        uint32_t* p0 = m + v * 4;
        uint32_t* p1 = m + (v + blockDim.x) * 4;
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
    __syncthreads();
    mc_barrier_u64(mc_flag, local_flag, bid, (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
    for (int i = cta_base + tid; i < cta_end; i += blockDim.x) {
        d4[i] = u4[i];
    }
}
