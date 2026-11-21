// SPDX-License-Identifier: Apache-2.0
//
// C ABI call structure for two-stream overlapped shared-expert + routed-MoE combine
// (`shared_overlap.cu`).

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct uniserve_shared_overlap_call {
  const void* gate;
  const void* up;
  const void* router_gate;
  const void* weight;
  const void* products;
  const int32_t* expanded_to_permuted;
  const float* route_weights;
  float* shared_out;
  void* out;
  int64_t tokens;
  int64_t k;
  int64_t n;
  int64_t top;
  int64_t gate_stride;
  int64_t up_stride;
  int64_t router_gate_stride;
  int64_t phase;
  char error[512];
} uniserve_shared_overlap_call;

#ifdef __cplusplus
static_assert(sizeof(uniserve_shared_overlap_call) == 648,
              "uniserve_shared_overlap_call size must match shared_overlap_build.py metadata");
}
#endif
