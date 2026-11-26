#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Register-only 32-way pointer selector: avoids materializing a 256-byte local-memory stack array
// per thread when indexing by `blockIdx.z`.
template <typename Ptr>
__device__ __forceinline__ Ptr select_ptr32(
    int32_t idx,
    Ptr p0, Ptr p1, Ptr p2, Ptr p3, Ptr p4, Ptr p5, Ptr p6, Ptr p7,
    Ptr p8, Ptr p9, Ptr p10, Ptr p11, Ptr p12, Ptr p13, Ptr p14, Ptr p15,
    Ptr p16, Ptr p17, Ptr p18, Ptr p19, Ptr p20, Ptr p21, Ptr p22, Ptr p23,
    Ptr p24, Ptr p25, Ptr p26, Ptr p27, Ptr p28, Ptr p29, Ptr p30, Ptr p31) {
    switch (idx) {
        case 0: return p0;
        case 1: return p1;
        case 2: return p2;
        case 3: return p3;
        case 4: return p4;
        case 5: return p5;
        case 6: return p6;
        case 7: return p7;
        case 8: return p8;
        case 9: return p9;
        case 10: return p10;
        case 11: return p11;
        case 12: return p12;
        case 13: return p13;
        case 14: return p14;
        case 15: return p15;
        case 16: return p16;
        case 17: return p17;
        case 18: return p18;
        case 19: return p19;
        case 20: return p20;
        case 21: return p21;
        case 22: return p22;
        case 23: return p23;
        case 24: return p24;
        case 25: return p25;
        case 26: return p26;
        case 27: return p27;
        case 28: return p28;
        case 29: return p29;
        case 30: return p30;
        default: return p31;
    }
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint32_t x, y, z, w;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(ptr));
    return make_uint4(x, y, z, w);
}

__device__ __forceinline__ void st_global_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void copy_row_bytes(
    const uint8_t* __restrict__ s_ptr,
    uint8_t* __restrict__ d_ptr,
    int64_t row_bytes,
    int64_t lane_idx,
    int64_t stride,
    bool stream_dst) {
    // Fast path: 4-way unrolled 16-byte vectorized loads/stores with cache-streaming source reads
    // (source snapshots are read once) and optional cache-streaming destination writes when the
    // aggregate copy volume exceeds half of L2.
    if (((row_bytes & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 15) == 0)) {
        const int64_t vecs = row_bytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(s_ptr);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(d_ptr);
        int64_t i = lane_idx;
        if (stream_dst) {
            for (; i + stride < vecs; i += 2 * stride) {
                const uint4 v0 = ld_global_cs_u4(s4 + i);
                const uint4 v1 = ld_global_cs_u4(s4 + i + stride);
                st_global_cs_u4(d4 + i, v0);
                st_global_cs_u4(d4 + i + stride, v1);
            }
            if (i < vecs) {
                st_global_cs_u4(d4 + i, ld_global_cs_u4(s4 + i));
            }
        } else {
            for (; i + stride < vecs; i += 2 * stride) {
                const uint4 v0 = ld_global_cs_u4(s4 + i);
                const uint4 v1 = ld_global_cs_u4(s4 + i + stride);
                d4[i] = v0;
                d4[i + stride] = v1;
            }
            if (i < vecs) {
                d4[i] = ld_global_cs_u4(s4 + i);
            }
        }
        return;
    }

    // Medium path: 4-byte vectorized uint32 loads/stores.
    if (((row_bytes & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 3) == 0)) {
        const int64_t words = row_bytes >> 2;
        const uint32_t* __restrict__ s1 = reinterpret_cast<const uint32_t*>(s_ptr);
        uint32_t* __restrict__ d1 = reinterpret_cast<uint32_t*>(d_ptr);
        for (int64_t i = lane_idx; i < words; i += stride) {
            d1[i] = s1[i];
        }
        return;
    }

    // Generic byte fallback.
    for (int64_t i = lane_idx; i < row_bytes; i += stride) {
        d_ptr[i] = s_ptr[i];
    }
}

}  // namespace

// Vectorized direct row-to-row copy kernel:
//   destination[dst_idx[r]] = source[src_idx[r]]
// Skips rows where dst_idx[r] < 0, src_idx[r] < 0, an index names no row of its view
// (src_idx[r] >= src_rows, dst_idx[r] >= dst_rows), or (same_buf && dst_idx[r] == src_idx[r]).
// The indices come from the device (a verification's accepted token), so the bounds are what
// keeps a wrong index from reading or writing past the views.
// Grid: (count, blocks_per_row, 1), Block: 256 threads (8 warps).
extern "C" __global__ void __launch_bounds__(256) evoserve_copy_rows_bytes(
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ destination,
    const int32_t* __restrict__ src_indices,
    const int32_t* __restrict__ dst_indices,
    int32_t count,
    int64_t row_bytes,
    int32_t same_buf,
    int64_t src_rows,
    int64_t dst_rows) {
    const int32_t row = blockIdx.x;
    if (row >= count) {
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int32_t dst_row = dst_indices[row];
    const int32_t src_row = src_indices[row];
    if (dst_row < 0 || src_row < 0 || src_row >= src_rows || dst_row >= dst_rows) {
        return;
    }
    if (same_buf != 0 && dst_row == src_row) {
        return;
    }

    const uint8_t* s_ptr = source + static_cast<int64_t>(src_row) * row_bytes;
    uint8_t* d_ptr = destination + static_cast<int64_t>(dst_row) * row_bytes;
    const int64_t lane_idx = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
    const bool stream_dst = (static_cast<int64_t>(count) * row_bytes) > (64LL << 20);
    copy_row_bytes(s_ptr, d_ptr, row_bytes, lane_idx, stride, stream_dst);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Batched vectorized row-to-row copy across up to 32 equal-width `(dst, src)` view pairs sharing
// one `(src_indices, dst_indices)` mapping:
//   dsts[v][dst_idx[r]] = srcs[v][src_idx[r]]
// A null source view reads its destination: a copy within one view, which the caller passes once.
// Skips rows where dst_idx[r] < 0, src_idx[r] < 0, an index names no row of every view of its side
// (src_idx[r] >= src_rows, dst_idx[r] >= dst_rows: the fewest rows of the launch's source and
// destination views), or (dsts[v] == srcs[v] && dst_idx[r] == src_idx[r]).
// Grid: (count, blocks_per_row, num_views), Block: 256 threads (8 warps).
extern "C" __global__ void __launch_bounds__(256) evoserve_copy_rows_batch32_bytes(
    uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3,
    uint8_t* d4, uint8_t* d5, uint8_t* d6, uint8_t* d7,
    uint8_t* d8, uint8_t* d9, uint8_t* d10, uint8_t* d11,
    uint8_t* d12, uint8_t* d13, uint8_t* d14, uint8_t* d15,
    uint8_t* d16, uint8_t* d17, uint8_t* d18, uint8_t* d19,
    uint8_t* d20, uint8_t* d21, uint8_t* d22, uint8_t* d23,
    uint8_t* d24, uint8_t* d25, uint8_t* d26, uint8_t* d27,
    uint8_t* d28, uint8_t* d29, uint8_t* d30, uint8_t* d31,
    const uint8_t* s0, const uint8_t* s1, const uint8_t* s2, const uint8_t* s3,
    const uint8_t* s4, const uint8_t* s5, const uint8_t* s6, const uint8_t* s7,
    const uint8_t* s8, const uint8_t* s9, const uint8_t* s10, const uint8_t* s11,
    const uint8_t* s12, const uint8_t* s13, const uint8_t* s14, const uint8_t* s15,
    const uint8_t* s16, const uint8_t* s17, const uint8_t* s18, const uint8_t* s19,
    const uint8_t* s20, const uint8_t* s21, const uint8_t* s22, const uint8_t* s23,
    const uint8_t* s24, const uint8_t* s25, const uint8_t* s26, const uint8_t* s27,
    const uint8_t* s28, const uint8_t* s29, const uint8_t* s30, const uint8_t* s31,
    const int32_t* __restrict__ src_indices,
    const int32_t* __restrict__ dst_indices,
    int32_t count,
    int64_t row_bytes,
    int32_t num_views,
    int64_t src_rows,
    int64_t dst_rows) {
    const int32_t row = blockIdx.x;
    const int32_t view_idx = blockIdx.z;
    if (row >= count || view_idx >= num_views) {
        return;
    }

    // Resolve this CTA's view pointers in registers BEFORE waiting on the upstream `commit`.
    uint8_t* const d_base = select_ptr32(
        view_idx,
        d0, d1, d2, d3, d4, d5, d6, d7,
        d8, d9, d10, d11, d12, d13, d14, d15,
        d16, d17, d18, d19, d20, d21, d22, d23,
        d24, d25, d26, d27, d28, d29, d30, d31);
    const uint8_t* s_base = d_base;
    if (s0 != nullptr) {
        const uint8_t* const s_sel = select_ptr32(
            view_idx,
            s0, s1, s2, s3, s4, s5, s6, s7,
            s8, s9, s10, s11, s12, s13, s14, s15,
            s16, s17, s18, s19, s20, s21, s22, s23,
            s24, s25, s26, s27, s28, s29, s30, s31);
        if (s_sel != nullptr) {
            s_base = s_sel;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int32_t dst_row = dst_indices[row];
    const int32_t src_row = src_indices[row];
    if (dst_row < 0 || src_row < 0 || src_row >= src_rows || dst_row >= dst_rows) {
        return;
    }
    if (d_base == s_base && dst_row == src_row) {
        return;
    }

    const uint8_t* s_ptr = s_base + static_cast<int64_t>(src_row) * row_bytes;
    uint8_t* d_ptr = d_base + static_cast<int64_t>(dst_row) * row_bytes;
    const int64_t lane_idx = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
    const bool stream_dst =
        (static_cast<int64_t>(count) * static_cast<int64_t>(num_views) * row_bytes) > (64LL << 20);
    copy_row_bytes(s_ptr, d_ptr, row_bytes, lane_idx, stride, stream_dst);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
