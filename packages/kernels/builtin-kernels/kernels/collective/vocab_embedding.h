// SPDX-License-Identifier: Apache-2.0
//
// `vocab_embedding`'s launch call: sparse-owner 1-shot NVSwitch multicast vocabulary-parallel
// embedding gather (`out[t, :] = table[ids[t] - first, :]` broadcast only by the single owning
// rank per token, with optional F32 <-> BF16 conversion on the fly), reusing `all_reduce`'s
// 24 MiB two-shot symmetric window and barrier state (zero extra GPU memory).

#ifndef EVOSERVE_COLLECTIVE_VOCAB_EMBEDDING_H
#define EVOSERVE_COLLECTIVE_VOCAB_EMBEDDING_H

#include <stdint.h>

#include <evoserve_abi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct evoserve_vocab_embedding_call {
  const void* ids;
  const void* table;
  void* out;
  void* unicast;
  void* multicast;
  void* local;
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t rank;
  int64_t ranks;
  int64_t tokens;
  int64_t hidden;
  int64_t first;
  int64_t table_rows;
  int64_t vocab;
  int64_t ids_dtype;
  int64_t table_dtype;
  int64_t out_dtype;
  void* lamport_unicast;
  void* lamport_multicast;
  void* lamport_local;
  int64_t lamport_region_bytes;
  int64_t lamport_local_bytes;
  char error[512];
} evoserve_vocab_embedding_call;

int32_t evoserve_launch(evoserve_vocab_embedding_call* call, void* stream);

#ifdef __cplusplus
}
#endif

#endif
