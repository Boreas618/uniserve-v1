// SPDX-License-Identifier: Apache-2.0

// A gather of equal runs of bytes over a stack of matrices: the device form of a layout
// conversion of a weight (`nn::Runs`, `backends/engine/src/memory/convert.rs`), which moves each
// stretch of a row between its row-major place and the place a layout holds it at.
//
//   target[m][j] = source[m][index[j]]   (one run of `run_bytes` bytes), or zeros where
//   index[j] == 0xFFFFFFFF (a position the layout pads)
//
// for every matrix `m` of `matrices`, matrix `m` of the source at `m * input` bytes and of the
// target at `m * output`. Each thread moves one unit of a run: 16, 4 or 1 bytes, the widest that
// divides the run and both matrices' byte lengths (the entry point names it), so the threads of a
// block read and write consecutive units of consecutive runs.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kZero = 0xFFFFFFFFu;

template <typename Unit>
__device__ __forceinline__ void gather_runs_impl(
    const uint32_t* __restrict__ index,
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ target,
    int64_t runs,
    int64_t run_bytes,
    int64_t input,
    int64_t output,
    int64_t matrices) {
    const int64_t per_run = run_bytes / static_cast<int64_t>(sizeof(Unit));
    const int64_t per_matrix = runs * per_run;
    const int64_t unit =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (unit >= per_matrix * matrices) {
        return;
    }
    const int64_t matrix = unit / per_matrix;
    const int64_t within = unit - matrix * per_matrix;
    const int64_t run = within / per_run;
    const int64_t part = within - run * per_run;

    Unit value{};
    const uint32_t from = index[run];
    if (from != kZero) {
        const auto* held = reinterpret_cast<const Unit*>(
            source + matrix * input + static_cast<int64_t>(from) * run_bytes);
        value = held[part];
    }
    auto* into = reinterpret_cast<Unit*>(target + matrix * output + run * run_bytes);
    into[part] = value;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) evoserve_gather_runs_u128(
    const uint32_t* __restrict__ index,
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ target,
    int64_t runs,
    int64_t run_bytes,
    int64_t input,
    int64_t output,
    int64_t matrices) {
    gather_runs_impl<uint4>(index, source, target, runs, run_bytes, input, output, matrices);
}

extern "C" __global__ void __launch_bounds__(256) evoserve_gather_runs_u32(
    const uint32_t* __restrict__ index,
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ target,
    int64_t runs,
    int64_t run_bytes,
    int64_t input,
    int64_t output,
    int64_t matrices) {
    gather_runs_impl<uint32_t>(index, source, target, runs, run_bytes, input, output, matrices);
}

extern "C" __global__ void __launch_bounds__(256) evoserve_gather_runs_u8(
    const uint32_t* __restrict__ index,
    const uint8_t* __restrict__ source,
    uint8_t* __restrict__ target,
    int64_t runs,
    int64_t run_bytes,
    int64_t input,
    int64_t output,
    int64_t matrices) {
    gather_runs_impl<uint8_t>(index, source, target, runs, run_bytes, input, output, matrices);
}
