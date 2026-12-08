// Vectorized single-launch last-axis concatenation for row-major contiguous tensors.
// Replaces two strided copy launches in `BuiltinCat` with one PDL-enabled 16-byte
// coalesced copy pass over `[rows, left_bytes + right_bytes]`.

#include <cstdint>

extern "C" __global__ void __launch_bounds__(256) hlse_cat2_last_axis_u128(
    const uint8_t* __restrict__ left,
    const uint8_t* __restrict__ right,
    uint8_t* __restrict__ out,
    int64_t rows,
    int64_t left_bytes,
    int64_t right_bytes,
    int64_t tiles_per_row) {
    int64_t bid = static_cast<int64_t>(blockIdx.x);
    int64_t row = bid / tiles_per_row;
    if (row >= rows) {
        return;
    }

    int64_t tile = bid - row * tiles_per_row;
    int64_t total_bytes = left_bytes + right_bytes;
    const uint8_t* l_row = left + row * left_bytes;
    const uint8_t* r_row = right + row * right_bytes;
    uint8_t* o_row = out + row * total_bytes;

    // Before `griddepcontrol.wait` this grid touches no memory: both inputs are produced within
    // the step, and `out` may still be in use by a predecessor until the wait returns.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    int64_t vec_idx = tile * 256 + static_cast<int64_t>(threadIdx.x);
    int64_t left_v = left_bytes >> 4;
    int64_t total_v = total_bytes >> 4;

    if (vec_idx < total_v) {
        bool aligned16 = ((((uintptr_t)l_row) | ((uintptr_t)r_row) | ((uintptr_t)o_row)) & 15u) == 0;
        if (aligned16) {
            uint4 val = (vec_idx < left_v)
                            ? reinterpret_cast<const uint4*>(l_row)[vec_idx]
                            : reinterpret_cast<const uint4*>(r_row)[vec_idx - left_v];
            reinterpret_cast<uint4*>(o_row)[vec_idx] = val;
        } else {
            int64_t byte_off = vec_idx << 4;
            const uint8_t* src = (byte_off < left_bytes)
                                     ? (l_row + byte_off)
                                     : (r_row + (byte_off - left_bytes));
            uint8_t* dst = o_row + byte_off;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = src[i];
            }
        }
    }
}
