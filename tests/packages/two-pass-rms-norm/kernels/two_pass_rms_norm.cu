// SPDX-License-Identifier: Apache-2.0
//
// BF16 RMS normalization in two passes over a row, one block a row (`two_pass_rms_norm.cu`):
//
//   y[r, c] = bf16_rn(x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * (centred ? 1 + w[c] : w[c]))
//
// The first pass sums the row's squares into shared memory; the second reads the row again,
// scales it and rounds it into `y`. The kernel is launched as an ordinary grid: it reads nothing
// before the kernels launched before it have ended, and releases no dependent early.
//
// Its outputs are those of the built-in kernel `hlse_rms_norm_bf16`
// (`builtin-kernels/kernels/norm/rms_norm_cuda.cu`) bit for bit, because it performs that
// kernel's floating-point operations on the same operands in the same order:
//
// - The built-in kernel's block is 256 threads. Its thread `s` owns the 8-element vectors
//   `s`, `s + 256`, `s + 512` and `s + 768` of the row, and sums their squares in column order
//   with one fused multiply-add an element, starting from zero. Here those 256 sums are the
//   `kSlots` slots of `squares`, each summed the same way by whichever thread owns the slot.
// - The built-in kernel reduces the 32 sums of a warp with XOR shuffles at lane distances 16, 8,
//   4, 2 and 1, and lane 0 keeps the result: at each distance `d`, lane `l < d` gains lane
//   `l + d`. Here slot `l` of a warp's 32 gains slot `l + d` at the same distances.
// - The built-in kernel reduces the eight warp sums the same way at distances 4, 2 and 1, every
//   thread adding the same pairs in its own operand order, which changes no bit of a sum. Here
//   the first slot of warp `i < d` gains the first slot of warp `i + d`.
// - The mean, the reciprocal root and the scaling are the built-in kernel's expressions, and the
//   rounding into BF16 is its conversion of a pair of products.
//
// What differs is what no output depends on: the launch, the block's thread count (`THREADS`,
// a compile definition), where the partial sums are kept (shared memory instead of registers
// and shuffles), and how often the row is read (twice from memory instead of once into
// registers).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// The partial sums of a row's squares: one for each thread of the built-in kernel's block.
constexpr int kSlots = 256;

// The lanes of a warp of the built-in kernel's block, and the warps of that block.
constexpr int kLanes = 32;
constexpr int kWarps = kSlots / kLanes;

// The 8-element vectors of a row one slot sums at most: a row holds at most 8192 columns,
// which are 1024 vectors over 256 slots.
constexpr int kTurns = 4;

}  // namespace

// Grid: `(rows, 1, 1)`. Block: `(THREADS, 1, 1)`, `THREADS` a power of two from 32 to 256, so a
// thread owns the slots `threadIdx.x`, `threadIdx.x + THREADS`, and so on.
// Requires `0 < columns <= 8192`, `columns % 8 == 0` and contiguous rows. `y` may be `x`: a
// thread reads each element of the row for the last time before it writes that element.
extern "C" __global__ void __launch_bounds__(THREADS) two_pass_rms_norm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* y,
    int32_t columns,
    float eps,
    int32_t centred) {
    const int32_t thread = threadIdx.x;
    const int32_t vectors = columns >> 3;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const __nv_bfloat16* x_row = x + row * columns;
    __nv_bfloat16* y_row = y + row * columns;

    __shared__ float squares[kSlots];

    // First pass: each slot's sum of squares, its vectors in row order and the elements of a
    // vector in column order, one fused multiply-add an element. A slot the row gives no vector
    // keeps zero, as a thread of the built-in kernel without a vector does.
    for (int32_t slot = thread; slot < kSlots; slot += THREADS) {
        float sum = 0.0f;
        for (int32_t turn = 0; turn < kTurns; ++turn) {
            const int32_t vector = slot + turn * kSlots;
            if (vector < vectors) {
                const __nv_bfloat16* elements = x_row + (vector << 3);
                for (int32_t element = 0; element < 8; ++element) {
                    const float value = __bfloat162float(elements[element]);
                    sum = fmaf(value, value, sum);
                }
            }
        }
        squares[slot] = sum;
    }
    __syncthreads();

    // The 32 sums of each warp of the built-in kernel's block, reduced into the warp's first
    // slot. At one distance a slot is either written by its owner or read by the owner of the
    // slot it is added to, never both, and the barrier separates the distances.
    for (int32_t distance = kLanes / 2; distance > 0; distance >>= 1) {
        for (int32_t slot = thread; slot < kSlots; slot += THREADS) {
            if ((slot & (kLanes - 1)) < distance) {
                squares[slot] = squares[slot] + squares[slot + distance];
            }
        }
        __syncthreads();
    }

    // The eight warp sums, reduced into slot 0.
    for (int32_t distance = kWarps / 2; distance > 0; distance >>= 1) {
        for (int32_t slot = thread; slot < kSlots; slot += THREADS) {
            const bool first = (slot & (kLanes - 1)) == 0;
            if (first && slot / kLanes < distance) {
                squares[slot] = squares[slot] + squares[slot + distance * kLanes];
            }
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(squares[0] / static_cast<float>(columns) + eps);
    // Added to every weight, zero included: a negative zero weight becomes the positive zero
    // the built-in kernel scales by.
    const float bias = (centred != 0) ? 1.0f : 0.0f;

    // Second pass: the row read again, scaled and rounded once into BF16, a pair at a time.
    for (int32_t slot = thread; slot < kSlots; slot += THREADS) {
        for (int32_t turn = 0; turn < kTurns; ++turn) {
            const int32_t vector = slot + turn * kSlots;
            if (vector < vectors) {
                for (int32_t pair = 0; pair < 4; ++pair) {
                    const int32_t column = (vector << 3) + 2 * pair;
                    const float x0 = __bfloat162float(x_row[column]);
                    const float x1 = __bfloat162float(x_row[column + 1]);
                    const float w0 = __bfloat162float(w[column]);
                    const float w1 = __bfloat162float(w[column + 1]);
                    const float y0 = x0 * inv_rms * (w0 + bias);
                    const float y1 = x1 * inv_rms * (w1 + bias);
                    const __nv_bfloat162 rounded = __floats2bfloat162_rn(y0, y1);
                    y_row[column] = rounded.x;
                    y_row[column + 1] = rounded.y;
                }
            }
        }
    }
}
