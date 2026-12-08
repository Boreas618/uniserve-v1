// SPDX-License-Identifier: Apache-2.0
//
// Vectorized 16-byte (`uint4`) Blackwell PDL row-gather CUDA kernels for `embedding` and
// `index_select`:
//
//   out[t, :] = table[local, :]   where local = int64(ids[t]) - first
//
// - When `clamp_neg == 0` (`embedding`): rows outside `[0, table_rows)` write zeros.
// - When `clamp_neg != 0` (`index_select`): negative indices clamp to row `0`, matching
//   `logits_gather.py`.
//
// Operates on raw 16-byte vectors so one module serves any contiguous element type whose
// row width in bytes is a multiple of 16 (`tiles_per_row = ceil((row_bytes / 16) / 256)`).

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// `ids` and `table` are not `__restrict__`: both may be written within the step (an
// `index_select` source is an activation), and the compiler would otherwise turn their reads into
// read-only-path loads.
template <typename IndexT>
__device__ __forceinline__ void row_gather_u128_impl(
    const IndexT* ids,
    const uint8_t* table,
    uint8_t* __restrict__ out,
    int64_t tokens,
    int64_t row_bytes,
    int64_t first,
    int64_t table_rows,
    int64_t tiles_per_row,
    int32_t clamp_neg) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t token = bid / tiles_per_row;
    if (token >= tokens) {
        return;
    }
    const int64_t tile = bid - token * tiles_per_row;
    const int64_t row_vecs = row_bytes >> 4;
    const int64_t vec_idx = tile * 256 + static_cast<int64_t>(threadIdx.x);
    if (vec_idx >= row_vecs) {
        return;
    }

    // Before `griddepcontrol.wait` this grid touches no memory: `ids` (and an `index_select`
    // source) are produced within the step, and `out` may still be in use by a predecessor until
    // the wait returns. After it they are read with ordinary coherent loads: a read-only-path
    // (`__ldg` / `ld.global.nc`) load may be served from a non-coherent line fetched before the
    // predecessor's writes, and `ptxas` may move it above the wait.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs, and their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    int64_t local = static_cast<int64_t>(ids[token]) - first;
    if (clamp_neg != 0 && local < 0) {
        local = 0;
    }
    const bool inside = (local >= 0) && (local < table_rows);

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (inside) {
        const uint8_t* src_row = table + local * row_bytes;
        const bool aligned_src = ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u);
        if (aligned_src) {
            val = reinterpret_cast<const uint4*>(src_row)[vec_idx];
        } else {
            const uint8_t* s = src_row + (vec_idx << 4);
            auto* d = reinterpret_cast<uint8_t*>(&val);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                d[i] = s[i];
            }
        }
    }

    uint8_t* dst_row = out + token * row_bytes;
    const bool aligned_dst = ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    if (aligned_dst) {
        reinterpret_cast<uint4*>(dst_row)[vec_idx] = val;
    } else {
        uint8_t* d = dst_row + (vec_idx << 4);
        const auto* s = reinterpret_cast<const uint8_t*>(&val);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            d[i] = s[i];
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) hlse_row_gather_u32_u128(
    const uint32_t* ids,
    const uint8_t* table,
    uint8_t* __restrict__ out,
    int64_t tokens,
    int64_t row_bytes,
    int64_t first,
    int64_t table_rows,
    int64_t tiles_per_row,
    int32_t clamp_neg) {
    row_gather_u128_impl<uint32_t>(
        ids, table, out, tokens, row_bytes, first, table_rows, tiles_per_row, clamp_neg);
}

extern "C" __global__ void __launch_bounds__(256) hlse_row_gather_i32_u128(
    const int32_t* ids,
    const uint8_t* table,
    uint8_t* __restrict__ out,
    int64_t tokens,
    int64_t row_bytes,
    int64_t first,
    int64_t table_rows,
    int64_t tiles_per_row,
    int32_t clamp_neg) {
    row_gather_u128_impl<int32_t>(
        ids, table, out, tokens, row_bytes, first, table_rows, tiles_per_row, clamp_neg);
}

extern "C" __global__ void __launch_bounds__(256) hlse_row_gather_i64_u128(
    const int64_t* ids,
    const uint8_t* table,
    uint8_t* __restrict__ out,
    int64_t tokens,
    int64_t row_bytes,
    int64_t first,
    int64_t table_rows,
    int64_t tiles_per_row,
    int32_t clamp_neg) {
    row_gather_u128_impl<int64_t>(
        ids, table, out, tokens, row_bytes, first, table_rows, tiles_per_row, clamp_neg);
}

namespace {

template <typename IndexT, typename ElemT>
__device__ __forceinline__ void elem_gather_impl(
    const IndexT* ids,
    const ElemT* src,
    ElemT* __restrict__ out,
    int64_t count,
    int64_t src_len) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (idx >= count) {
        return;
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int64_t pos = static_cast<int64_t>(ids[idx]);
    out[idx] = (pos >= 0 && pos < src_len) ? src[pos] : static_cast<ElemT>(0);

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

#define HLSE_ELEM_GATHER_KERNEL(NAME, ID_T, ELEM_T)              \
    extern "C" __global__ void __launch_bounds__(256) NAME(          \
        const ID_T* ids,                                             \
        const ELEM_T* src,                                           \
        ELEM_T* __restrict__ out,                                    \
        int64_t count,                                               \
        int64_t src_len) {                                           \
        elem_gather_impl<ID_T, ELEM_T>(ids, src, out, count, src_len); \
    }

HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_u32_b1, uint32_t, uint8_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_u32_b2, uint32_t, uint16_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_u32_b4, uint32_t, uint32_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_u32_b8, uint32_t, uint64_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_i64_b1, int64_t, uint8_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_i64_b2, int64_t, uint16_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_i64_b4, int64_t, uint32_t)
HLSE_ELEM_GATHER_KERNEL(hlse_elem_gather_i64_b8, int64_t, uint64_t)

#undef HLSE_ELEM_GATHER_KERNEL

namespace {

// Generalized 256-bit (sm_100+) / 128-bit Blackwell PDL batched row-gather along any axis:
//
//   out[o, j, :] = src[o, ids[j], :]     for o in [0, outer), j in [0, count)
//
// Out-of-range / absent indices (`chosen < 0 || chosen >= src_rows`) write zeros.
// `ids` and `src` omit `__restrict__` so step-produced page tables and activations are never read
// through the non-coherent texture path or hoisted above `griddepcontrol.wait`.
template <typename IndexT>
__device__ __forceinline__ void batched_row_gather_u256_impl(
    const IndexT* ids,
    const uint8_t* src,
    uint8_t* __restrict__ out,
    int64_t outer,
    int64_t count,
    int64_t src_rows,
    int64_t row_bytes,
    int64_t tiles_per_row) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t pair = bid / tiles_per_row;
    if (pair >= outer * count) {
        return;
    }
    const int64_t tile = bid - pair * tiles_per_row;
    const int64_t o = pair / count;
    const int64_t j = pair - o * count;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs, and their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const int64_t chosen = static_cast<int64_t>(ids[j]);
    const bool inside = (chosen >= 0) && (chosen < src_rows);
    uint8_t* dst_row = out + pair * row_bytes;
    const uint8_t* src_row = inside ? (src + (o * src_rows + chosen) * row_bytes) : nullptr;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (((row_bytes & 31LL) == 0LL) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 31u) == 0u) &&
        (!inside || ((reinterpret_cast<uintptr_t>(src_row) & 31u) == 0u))) {
        const int64_t n_u8 = row_bytes >> 5;
        const int64_t tile_u8 = (n_u8 + tiles_per_row - 1) / tiles_per_row;
        const int64_t start_u8 = tile * tile_u8;
        const int64_t end_u8 = (start_u8 + tile_u8 < n_u8) ? (start_u8 + tile_u8) : n_u8;
        if (inside) {
            int64_t v = start_u8 + tid;
            for (; v + 256 < end_u8; v += 512) {
                uint64_t a0, b0, c0, d0, a1, b1, c1, d1;
                asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
                             : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                             : "l"(src_row + (v << 5)));
                asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
                             : "=l"(a1), "=l"(b1), "=l"(c1), "=l"(d1)
                             : "l"(src_row + ((v + 256) << 5)));
                asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_row + (v << 5)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                             : "memory");
                asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_row + ((v + 256) << 5)), "l"(a1), "l"(b1), "l"(c1), "l"(d1)
                             : "memory");
            }
            for (; v < end_u8; v += 256) {
                uint64_t a0, b0, c0, d0;
                asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
                             : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                             : "l"(src_row + (v << 5)));
                asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst_row + (v << 5)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                             : "memory");
            }
        } else {
            const uint64_t z = 0ULL;
            for (int64_t v = start_u8 + tid; v < end_u8; v += 256) {
                asm volatile("st.global.v4.u64 [%0], {%1,%1,%1,%1};"
                             :: "l"(dst_row + (v << 5)), "l"(z)
                             : "memory");
            }
        }
        return;
    }
#endif

    const int64_t n_u4 = row_bytes >> 4;
    const int64_t tile_u4 = (n_u4 + tiles_per_row - 1) / tiles_per_row;
    const int64_t start_u4 = tile * tile_u4;
    const int64_t end_u4 = (start_u4 + tile_u4 < n_u4) ? (start_u4 + tile_u4) : n_u4;
    const bool aligned_dst = ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    const bool aligned_src = inside && ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u);

    for (int64_t v = start_u4 + tid; v < end_u4; v += 256) {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (inside) {
            if (aligned_src) {
                val = reinterpret_cast<const uint4*>(src_row)[v];
            } else {
                const uint8_t* s = src_row + (v << 4);
                auto* d = reinterpret_cast<uint8_t*>(&val);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    d[i] = s[i];
                }
            }
        }
        if (aligned_dst) {
            reinterpret_cast<uint4*>(dst_row)[v] = val;
        } else {
            uint8_t* d = dst_row + (v << 4);
            const auto* s = reinterpret_cast<const uint8_t*>(&val);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                d[i] = s[i];
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) hlse_batched_row_gather_u32_u256(
    const uint32_t* ids,
    const uint8_t* src,
    uint8_t* __restrict__ out,
    int64_t outer,
    int64_t count,
    int64_t src_rows,
    int64_t row_bytes,
    int64_t tiles_per_row) {
    batched_row_gather_u256_impl<uint32_t>(
        ids, src, out, outer, count, src_rows, row_bytes, tiles_per_row);
}

extern "C" __global__ void __launch_bounds__(256) hlse_batched_row_gather_i64_u256(
    const int64_t* ids,
    const uint8_t* src,
    uint8_t* __restrict__ out,
    int64_t outer,
    int64_t count,
    int64_t src_rows,
    int64_t row_bytes,
    int64_t tiles_per_row) {
    batched_row_gather_u256_impl<int64_t>(
        ids, src, out, outer, count, src_rows, row_bytes, tiles_per_row);
}
