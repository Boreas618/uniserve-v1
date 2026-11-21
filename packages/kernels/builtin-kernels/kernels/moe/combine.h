// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the routes' weighted combine's module entry (`evoserve_launch`).
//
// The package launches the module positionally (`moe.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states (its build
// module), field after field in declaration order with C alignment. The assertions at the end
// hold this declaration to that packing, so a field added on one side and not the other fails
// the module's compilation instead of shifting every field after it.

#pragma once

#include <cstddef>
#include <cstdint>
#include "evoserve_abi.h"

/// The call structure the module's entry receives, declared to it as `evoserve_unpermute_call`
/// (`combine.h`).
struct evoserve_unpermute_call {
  const void *routes;
  void *out;
  const int32_t *expanded_to_permuted;
  const void *scales;
  int64_t tokens;
  int64_t top;
  int64_t hidden;
  int64_t routes_rows;
  int64_t input_dtype;
  int64_t scales_dtype;
  int64_t output_dtype;
  /// Nonzero when the routes are one row per expanded route (`token · top + route`), zero when
  /// they are permuted rows read through `expanded_to_permuted`.
  int64_t expanded;
  /// The entry's message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(evoserve_unpermute_call) == 608, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, routes) == 0, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, out) == 8, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, expanded_to_permuted) == 16, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, scales) == 24, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, tokens) == 32, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, top) == 40, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, hidden) == 48, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, routes_rows) == 56, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, input_dtype) == 64, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, scales_dtype) == 72, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, output_dtype) == 80, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, expanded) == 88, "the package's packing of evoserve_unpermute_call");
static_assert(offsetof(evoserve_unpermute_call, error) == 96, "the package's packing of evoserve_unpermute_call");
