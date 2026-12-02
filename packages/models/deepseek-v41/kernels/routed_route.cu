// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Adapted from sgl-nvidia-mega deepseek_v41/sm103/moe/src/route.cu@c77ff2e:
// the ids are read from EvoServe's routes with a row stride (routed_route.cuh).
//
// Route kernel of the DeepSeek-V4.1 low-batch routed-expert GEMMs
// (routed_expert_gemm.py): builds the routing record (route.cuh) from
// precomputed top-k ids.
//
// PDL: dependents may launch at once (the trigger is the first instruction), so
// GEMM1's set-up overlaps this kernel; they read its outputs only after their
// own grid-dependency wait, which returns once this grid has completed. Every
// global access here follows this kernel's own grid-dependency wait.

#include "routed_route.cuh"

namespace {
constexpr int kThreads = 64; // >= rows * top_k (at most 8 * 8 slots)
} // namespace

// experts (local): a multiple of 32, at most 384; rows <= 8; rows * top_k <=
// 64. expert_offset: the global id of local expert 0.
extern "C" __global__
__launch_bounds__(kThreads) void dsv41_routed_expert_route(
    const int *ids, int ids_stride, int *__restrict__ permuted,
    int *__restrict__ record, unsigned int *barrier, int rows, int top_k,
    int experts, int expert_offset) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ route::Scratch scratch;
  const int thread = static_cast<int>(threadIdx.x);
  route::Clear(scratch, thread, kThreads);
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  route::Zero(record, rows, top_k, experts, thread, kThreads);
  route::Build(scratch, ids, ids_stride, permuted, record, barrier, rows, top_k,
               experts, expert_offset, thread);
}
