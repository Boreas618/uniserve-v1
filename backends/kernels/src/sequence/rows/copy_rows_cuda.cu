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
