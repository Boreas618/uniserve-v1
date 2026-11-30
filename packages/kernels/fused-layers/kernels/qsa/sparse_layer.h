// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the sparse layer module's entry (`evoserve_launch`, `sparse_layer.cu`).
//
// The package launches the module positionally (`src/qsa.rs`): the compile base packs a launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`sparse_layer_build.py`), field after field in declaration order with C alignment, and appends
// the error buffer. Every launch states every field; a stage reads the fields its comment names
// and ignores the others (the package passes zero for them). Pointers are device addresses.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

/// The stages of one layer step and of the model's open, by the code `stage` carries.
enum evoserve_sparse_layer_stage : int64_t {
    /// Open: the experts' first products repacked into the first kernels' tiles.
    EVOSERVE_SPARSE_PACK_FIRST = 1,
    /// Open: the experts' second products repacked into the down kernels' tiles.
    EVOSERVE_SPARSE_PACK_SECOND = 2,
    /// Open: a dense BF16 weight packed for four-token products.
    EVOSERVE_SPARSE_PACK_DENSE = 3,
    /// Open: a hyper-connection's up projection packed for four-token steps.
    EVOSERVE_SPARSE_PACK_STREAM_GATES = 4,
    /// Open: the experts' dequantization scales.
    EVOSERVE_SPARSE_PACK_SCALES = 5,
    /// Step: a hyper-connection's combine and norm, and for four rows its two products.
    EVOSERVE_SPARSE_HYPER_NORM = 10,
    /// Step: the stream gate's activation from the down product (not four rows).
    EVOSERVE_SPARSE_HYPER_LOW = 11,
    /// Step: the stream mixture from the up product (not four rows).
    EVOSERVE_SPARSE_HYPER_MIX = 12,
    /// Step: the attention block's dense projection of four rows.
    EVOSERVE_SPARSE_PROJECT = 13,
    /// Step: queries, staged keys and values, the indexer's keys and ring.
    EVOSERVE_SPARSE_PREPARE = 14,
    /// Step: index scores, selection, sparse attention and its gate.
    EVOSERVE_SPARSE_ATTEND = 15,
    /// Step (collective): the output projection of four rows and its all-reduce.
    EVOSERVE_SPARSE_OUTPUT = 16,
    /// Step (collective): the all-reduce of the output projection's product.
    EVOSERVE_SPARSE_REDUCE = 17,
    /// Step: routing, the input's quantization and the routed experts' products.
    EVOSERVE_SPARSE_EXPERTS = 18,
    /// Step (collective): the experts' combine with the shared expert, and its all-reduce.
    EVOSERVE_SPARSE_COMBINE = 19,
};

struct evoserve_sparse_layer_call {
    /// The stage (`evoserve_sparse_layer_stage`).
    int64_t stage;
    /// The step's rows (its tokens padded to at least four) and its tokens; the device's
    /// multiprocessors.
    int64_t rows;
    int64_t tokens;
    int64_t multiprocessors;

    /// HYPER_*: the streams `[tokens, 4 · 2560]`, the pending block output `[tokens, 2560]`, the
    /// pending combine logits `[tokens, ≥ 4]` at `logits_stride`, the norm gains `[4 · 2560]`,
    /// the down projection `[336, 4 · 2560]`, the up projection's tiles.
    void *hc_hidden;
    void *hc_block;
    void *hc_logits;
    int64_t hc_logits_stride;
    void *hc_norm;
    void *hc_down;
    void *hc_up_tiles;
    /// HYPER_*: the combined streams and their norms `[rows, 4 · 2560]`, the down product
    /// `[rows, 336]` F32, the gate's activation `[rows, 320]`, the next logits `[rows, 4]`, the
    /// up product `[rows, 4 · 2560]`, the block's input `[rows, 2560]`.
    void *hc_next;
    void *hc_normed;
    void *hc_product;
    void *hc_low;
    void *hc_injection;
    void *hc_gates;
    void *hc_mixed;

    /// PROJECT, EXPERTS: the block's input `[rows, 2560]`. PROJECT, PREPARE, ATTEND: the
    /// projected rows `[rows, 4224]`; PROJECT: the projection's four-row tiles.
    void *block_input;
    void *projected;
    void *qkv_tiles;

    /// PREPARE: the norm gains, the rotary inverse frequencies `[32]` F32, the step's per-token
    /// columns (I32 position, U32 entry and state entry, U8 live, I32 leading and trailing).
    void *q_norm;
    void *k_norm;
    void *index_q_norm;
    void *index_k_norm;
    void *inv_freq;
    void *position;
    void *entry;
    void *state_entry;
    void *live;
    void *leading;
    void *trailing;
    /// PREPARE writes, ATTEND reads: queries `[rows, 6, 256]`, index queries `[rows, 4, 128]`;
    /// the keys and values `[rows, 256]` staged for the runtime's cache write (an E4M3 cache).
    /// PREPARE writes the rows of a BF16 cache itself: the cache's key and value fields
    /// (`kv_keys`, `kv_values`, `kv_stride`, `page`) and their written flags.
    void *query;
    void *index_query;
    void *key;
    void *value;
    void *key_written;
    void *value_written;
    /// PREPARE, ATTEND: the layer's index keys (elements of BF16 blocks `index_stride` apart,
    /// `groups_per_block` keys a block), their tables `[table rows, index_width]` U32, their
    /// written flags (U8 a block, or zero), the cache slot of each token.
    void *index_keys;
    int64_t index_stride;
    int64_t groups_per_block;
    void *index_tables;
    int64_t index_width;
    void *index_written;
    void *slots;
    /// PREPARE: the ring's two fields as the arena's elements, each request's page of each field
    /// (I64 bytes, negative for none), each token's page of each field in a verification (or
    /// zero), the ring's rows, coordinate lanes and axes.
    void *ring_keys;
    void *ring_positions;
    void *ring_key_pages;
    void *ring_position_pages;
    void *token_key_pages;
    void *token_position_pages;
    int64_t capacity;
    int64_t lanes;
    int64_t axes;

    /// ATTEND: the scores `[rows, columns]` F32, the partition selector's two levels of
    /// `[rows, top_width]` scores and groups each, the selection `[rows, 2052]` I32, the radix
    /// selector's scratch.
    void *scores;
    int64_t columns;
    void *top_scores;
    void *top_indices;
    int64_t top_width;
    void *chosen;
    void *select_scratch;
    /// ATTEND: the cache's key and value fields (elements of blocks `kv_stride` apart, `page`
    /// positions a block), their scales for E4M3 (or zero), the tables, the cache's element type
    /// (`EVOSERVE_DTYPE_BF16` or `EVOSERVE_DTYPE_F8E4M3`), the blocks each field holds.
    void *kv_keys;
    void *kv_values;
    void *key_scales;
    void *value_scales;
    int64_t kv_stride;
    int64_t page;
    void *kv_tables;
    int64_t kv_width;
    int64_t kv_dtype;
    int64_t kv_blocks;
    /// ATTEND: the splits' partial outputs and log-sum-exps, the gated attention `[rows, 1536]`.
    void *partial;
    void *lse;
    void *attended;

    /// OUTPUT: the output projection's four-row tiles. REDUCE: the product to reduce. OUTPUT,
    /// REDUCE: the reduced block output `[rows, 2560]`.
    void *o_tiles;
    void *reduce_input;
    void *reduce_output;
    /// OUTPUT, REDUCE, COMBINE: the operator's symmetric buffer (its unicast and multicast
    /// ranges of `region_bytes`, its local state words), this rank.
    void *unicast;
    void *multicast;
    void *local;
    int64_t region_bytes;
    int64_t rank;
    int64_t ranks;

    /// EXPERTS: the gate matrix's four-row tiles, the router's product `[rows, 840]` F32, the
    /// routing tables, the shared expert's activation `[rows, 160]`, the quantized input
    /// `[rows, 1280]` and its scales `[rows, 160]`.
    void *gate_tiles;
    void *logits;
    void *counts;
    void *active;
    void *route_rows;
    void *route_slots;
    void *slot_experts;
    void *slot_indices;
    void *route_weights;
    void *route_scales;
    void *shared_mid;
    void *quantized;
    void *quantized_scales;
    /// EXPERTS: the experts' packed products and scales (`fp4.h`), the products' intermediates
    /// and the routed outputs `[rows · 10, 2560]` F32.
    void *first_tiles;
    void *first_stream;
    void *second_tiles;
    void *first_scales;
    void *second_scales;
    void *expert_partials;
    void *activation;
    void *activation_scales;
    void *routed;

    /// COMBINE: the shared expert's down projection `[2560, 160]`, its product `[rows, 2560]` F32
    /// (not four rows), the block output `[rows, 2560]`.
    void *shared_down;
    void *shared_product;
    void *combined;

    /// PACK_*: the source and its scales, the outputs, and the source's extents. PACK_FIRST and
    /// PACK_SECOND repack the experts into the start of `pack_stream` before they tile them, so
    /// the open keeps no intermediate.
    void *pack_source;
    void *pack_scales;
    void *pack_output;
    void *pack_output_scales;
    void *pack_tiles;
    void *pack_stream;
    /// PACK_SCALES: the input's and the intermediate's global scales, `[1]` F32 each.
    void *pack_input_scale;
    void *pack_intermediate_scale;
    int64_t pack_rows;
    int64_t pack_columns;

    /// PREPARE (chained drafter passes): `[tokens]` U32 token-page indices whose ring each token
    /// reads and updates in place, or zero for normal step/entry passes.
    void *ring_override;

    /// NUL-terminated refusal message on a nonzero return.
    char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_sparse_layer_call, stage) == 0, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, hc_norm) == 64, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, hc_gates) == 128, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, index_k_norm) == 192, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, query) == 256, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, groups_per_block) == 320, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, ring_position_pages) == 384, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, top_scores) == 448, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, value_scales) == 512, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, attended) == 584, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, rank) == 648, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, slot_experts) == 712, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, first_stream) == 776, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, shared_down) == 840, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, pack_stream) == 904, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, pack_columns) == 936, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, ring_override) == 944, "the package's packing of evoserve_sparse_layer_call");
static_assert(offsetof(evoserve_sparse_layer_call, error) == 952, "the package's packing of evoserve_sparse_layer_call");
static_assert(sizeof(evoserve_sparse_layer_call) == 1464, "the package's packing of evoserve_sparse_layer_call");
