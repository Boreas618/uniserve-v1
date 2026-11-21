#include <cuda_runtime.h>
#include <stdint.h>

// Vectorized direct row-to-row copy kernel:
//   destination[dst_idx[r]] = source[src_idx[r]]
// Skips rows where dst_idx[r] < 0, src_idx[r] < 0, or (same_buf && dst_idx[r] == src_idx[r]).
// Grid: (count, blocks_per_row, 1), Block: 256 threads (8 warps).
extern "C" __global__ void __launch_bounds__(256) uniserve_copy_rows_bytes(
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ destination,
    const int32_t* __restrict__ src_indices,
    const int32_t* __restrict__ dst_indices,
    int32_t count,
    int64_t row_bytes,
    int32_t same_buf) {
    const int32_t row = blockIdx.x;
    if (row >= count) {
        return;
    }

    const int32_t dst_row = dst_indices[row];
    const int32_t src_row = src_indices[row];
    if (dst_row < 0 || src_row < 0) {
        return;
    }
    if (same_buf != 0 && dst_row == src_row) {
        return;
    }

    const uint8_t* s_ptr = source + static_cast<int64_t>(src_row) * row_bytes;
    uint8_t* d_ptr = destination + static_cast<int64_t>(dst_row) * row_bytes;

    const int64_t lane_idx = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;

    // Fast path: 16-byte vectorized uint4 loads/stores when pointers and row width are 16B aligned.
    if (((row_bytes & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 15) == 0)) {
        const int64_t vecs = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(s_ptr);
        uint4* d4 = reinterpret_cast<uint4*>(d_ptr);
        for (int64_t i = lane_idx; i < vecs; i += stride) {
            d4[i] = s4[i];
        }
        return;
    }

    // Medium path: 4-byte vectorized uint32 loads/stores.
    if (((row_bytes & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 3) == 0)) {
        const int64_t words = row_bytes >> 2;
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_ptr);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(d_ptr);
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

// Batched vectorized row-to-row copy across up to 32 equal-width `(dst, src)` view pairs sharing
// one `(src_indices, dst_indices)` mapping:
//   dsts[v][dst_idx[r]] = srcs[v][src_idx[r]]
// A null source view reads its destination: a copy within one view, which the caller passes once.
// Skips rows where dst_idx[r] < 0, src_idx[r] < 0, or (dsts[v] == srcs[v] && dst_idx[r] == src_idx[r]).
// Grid: (count, blocks_per_row, num_views), Block: 256 threads (8 warps).
extern "C" __global__ void __launch_bounds__(256) uniserve_copy_rows_batch32_bytes(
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
    int32_t num_views) {
    const int32_t row = blockIdx.x;
    const int32_t view_idx = blockIdx.z;
    if (row >= count || view_idx >= num_views) {
        return;
    }

    const int32_t dst_row = dst_indices[row];
    const int32_t src_row = src_indices[row];
    if (dst_row < 0 || src_row < 0) {
        return;
    }

    uint8_t* const dsts[32] = {
        d0, d1, d2, d3, d4, d5, d6, d7,
        d8, d9, d10, d11, d12, d13, d14, d15,
        d16, d17, d18, d19, d20, d21, d22, d23,
        d24, d25, d26, d27, d28, d29, d30, d31,
    };
    const uint8_t* const srcs[32] = {
        s0, s1, s2, s3, s4, s5, s6, s7,
        s8, s9, s10, s11, s12, s13, s14, s15,
        s16, s17, s18, s19, s20, s21, s22, s23,
        s24, s25, s26, s27, s28, s29, s30, s31,
    };
    uint8_t* const d_base = dsts[view_idx];
    const uint8_t* const s_base = srcs[view_idx] != nullptr ? srcs[view_idx] : d_base;
    if (d_base == s_base && dst_row == src_row) {
        return;
    }
    const uint8_t* s_ptr = s_base + static_cast<int64_t>(src_row) * row_bytes;
    uint8_t* d_ptr = d_base + static_cast<int64_t>(dst_row) * row_bytes;

    const int64_t lane_idx = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;

    if (((row_bytes & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 15) == 0)) {
        const int64_t vecs = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(s_ptr);
        uint4* d4 = reinterpret_cast<uint4*>(d_ptr);
        for (int64_t i = lane_idx; i < vecs; i += stride) {
            d4[i] = s4[i];
        }
        return;
    }

    if (((row_bytes & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(s_ptr) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 3) == 0)) {
        const int64_t words = row_bytes >> 2;
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_ptr);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(d_ptr);
        for (int64_t i = lane_idx; i < words; i += stride) {
            d1[i] = s1[i];
        }
        return;
    }

    for (int64_t i = lane_idx; i < row_bytes; i += stride) {
        d_ptr[i] = s_ptr[i];
    }
}
