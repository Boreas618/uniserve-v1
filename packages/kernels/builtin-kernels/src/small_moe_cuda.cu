#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(a2[i]);
        float2 fb = __bfloat1622float2(b2[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

// Small-batch fused BF16 MoE FC1 + SiLU gate:
//   up_gate: [held, 2 * intermediate, hidden] BF16 (rows 0..I = up, rows I..2I = gate)
//   hidden:  [tokens, hidden] BF16
//   ids:     [tokens * top] U32 (global expert ids)
//   gated:   [tokens * top, intermediate] BF16
//
// Grid: (ceil(intermediate / 8), tokens * top, 1), Block: 256 threads (8 warps, 1 warp per output col).
// Requires hidden % 8 == 0 and hidden <= 8192 (cached cooperatively in shared memory).
extern "C" __global__ void __launch_bounds__(256) uniserve_small_moe_fc1_bf16(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ up_gate,
    const uint32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ gated,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t first_expert,
    int32_t held_experts) {
    const int32_t route = blockIdx.y;
    const int32_t total_routes = tokens * top;
    if (route >= total_routes) {
        return;
    }

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t col = blockIdx.x * 8 + warp_id;

    const uint32_t expert = ids[route];
    const int32_t local_e = static_cast<int32_t>(expert) - first_expert;
    if (local_e < 0 || local_e >= held_experts) {
        if (lane == 0 && col < intermediate) {
            gated[static_cast<int64_t>(route) * intermediate + col] = __float2bfloat16(0.0f);
        }
        return;
    }

    extern __shared__ uint4 s_x[];
    const int32_t token = route / top;
    const int32_t vecs = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(
        hidden + static_cast<int64_t>(token) * hidden_size);
    for (int32_t i = threadIdx.x; i < vecs; i += 256) {
        s_x[i] = x_row[i];
    }
    __syncthreads();

    if (col >= intermediate) {
        return;
    }

    const int64_t expert_stride = static_cast<int64_t>(2 * intermediate) * hidden_size;
    const int64_t up_off = static_cast<int64_t>(local_e) * expert_stride +
                           static_cast<int64_t>(col) * hidden_size;
    const int64_t gate_off = up_off + static_cast<int64_t>(intermediate) * hidden_size;
    const uint4* up_ptr = reinterpret_cast<const uint4*>(up_gate + up_off);
    const uint4* gate_ptr = reinterpret_cast<const uint4*>(up_gate + gate_off);

    float up_acc = 0.0f;
    float gate_acc = 0.0f;
    for (int32_t i = lane; i < vecs; i += 32) {
        uint4 xv = s_x[i];
        uint4 uv = __ldg(up_ptr + i);
        uint4 gv = __ldg(gate_ptr + i);
        up_acc += dot8_bf16(xv, uv);
        gate_acc += dot8_bf16(xv, gv);
    }

    up_acc = warp_reduce_sum(up_acc);
    gate_acc = warp_reduce_sum(gate_acc);

    if (lane == 0) {
        float silu_g = gate_acc / (1.0f + __expf(-gate_acc));
        gated[static_cast<int64_t>(route) * intermediate + col] =
            __float2bfloat16(silu_g * up_acc);
    }
}

// Small-batch fused BF16 MoE FC2 + weighted top-k reduction:
//   gated:   [tokens * top, intermediate] BF16
//   down:    [held, hidden, intermediate] BF16
//   ids:     [tokens, top] U32
//   weights: [tokens, top] F32
//   out:     [tokens, hidden] BF16
//
// Grid: (ceil(hidden / 16), tokens, 1), Block: 256 threads (16 half-warps, 1 half-warp per output channel).
// Each half-warp (16 threads) processes `intermediate / 8` uint4 loads cleanly (16 threads * 8 = 128 elems/iter,
// giving 100% lane utilization for intermediate=128 on TP4 and 512 on TP1).
extern "C" __global__ void __launch_bounds__(256) uniserve_small_moe_fc2_bf16(
    const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ down,
    const uint32_t* __restrict__ ids,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t first_expert,
    int32_t held_experts) {
    const int32_t token = blockIdx.y;
    if (token >= tokens) {
        return;
    }

    // Dynamic shared memory layout:
    //   uint4  s_gated[top * (intermediate / 8)]
    //   int32  s_local_e[top]
    //   float  s_weights[top]
    extern __shared__ uint8_t smem[];
    const int32_t i_vecs = intermediate >> 3;
    const int32_t total_g_vecs = top * i_vecs;
    uint4* s_gated = reinterpret_cast<uint4*>(smem);
    int32_t* s_local_e = reinterpret_cast<int32_t*>(s_gated + total_g_vecs);
    float* s_weights = reinterpret_cast<float*>(s_local_e + top);

    const uint4* g_base = reinterpret_cast<const uint4*>(
        gated + static_cast<int64_t>(token) * top * intermediate);
    for (int32_t i = threadIdx.x; i < total_g_vecs; i += 256) {
        s_gated[i] = g_base[i];
    }
    if (threadIdx.x < top) {
        const int32_t r = threadIdx.x;
        const int32_t local_e = static_cast<int32_t>(ids[token * top + r]) - first_expert;
        s_local_e[r] = (local_e >= 0 && local_e < held_experts) ? local_e : -1;
        s_weights[r] = weights[token * top + r];
    }
    __syncthreads();

    const int32_t group_id = threadIdx.x >> 4;   // 0..15
    const int32_t lane16 = threadIdx.x & 15;     // 0..15
    const int32_t h = blockIdx.x * 16 + group_id;
    if (h >= hidden_size) {
        return;
    }

    const int64_t expert_stride = static_cast<int64_t>(hidden_size) * intermediate;
    const int64_t row_off = static_cast<int64_t>(h) * intermediate;
    float total = 0.0f;

    for (int32_t r = 0; r < top; ++r) {
        const int32_t local_e = s_local_e[r];
        if (local_e < 0) {
            continue;
        }
        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            down + static_cast<int64_t>(local_e) * expert_stride + row_off);
        const uint4* gr_ptr = s_gated + static_cast<int64_t>(r) * i_vecs;
        float acc = 0.0f;
        for (int32_t i = lane16; i < i_vecs; i += 16) {
            acc += dot8_bf16(gr_ptr[i], __ldg(w_ptr + i));
        }
        acc = halfwarp_reduce_sum(acc);
        if (lane16 == 0) {
            total = fmaf(s_weights[r], acc, total);
        }
    }

    if (lane16 == 0) {
        out[static_cast<int64_t>(token) * hidden_size + h] = __float2bfloat16(total);
    }
}
