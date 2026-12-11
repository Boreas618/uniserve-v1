// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the sparse layer module's entry (`hlse_launch`, `sparse_layer.cu`).
//
// The package launches the module positionally (`src/qsa.rs`): the compile base packs a launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`sparse_layer_build.py`), field after field in declaration order with C alignment, and appends
// the error buffer. Every launch states every field; a stage reads the fields its comment names
// and ignores the others (the package passes zero for them). Pointers are device addresses.

#pragma once

#include <cstddef>
#include <cstdint>

#include "hlse_abi.h"

/// The stages of one layer step and of the model's open, by the code `stage` carries.
enum hlse_sparse_layer_stage : int64_t {
    /// Open: the experts' first products repacked into the first kernels' tiles.
    HLSE_SPARSE_PACK_FIRST = 1,
    /// Open: the experts' second products repacked into the down kernels' tiles.
    HLSE_SPARSE_PACK_SECOND = 2,
    /// Open: a dense BF16 weight packed for four-token products.
    HLSE_SPARSE_PACK_DENSE = 3,
    /// Open: a hyper-connection's up projection packed for four-token steps.
    HLSE_SPARSE_PACK_STREAM_GATES = 4,
    /// Open: the experts' dequantization scales.
    HLSE_SPARSE_PACK_SCALES = 5,
    /// Step: a hyper-connection's combine and norm, and for four rows its two products.
    HLSE_SPARSE_HYPER_NORM = 6,
    /// Step: the stream gate's activation from the down product (not four rows).
    HLSE_SPARSE_HYPER_LOW = 7,
    /// Step: the stream mixture from the up product (not four rows).
    HLSE_SPARSE_HYPER_MIX = 8,
    /// Step: the attention block's dense projection of four rows.
    HLSE_SPARSE_PROJECT = 9,
    /// Step: queries, staged keys and values, the indexer's keys and ring.
    HLSE_SPARSE_PREPARE = 10,
    /// Step: index scores, selection, sparse attention and its gate.
    HLSE_SPARSE_ATTEND = 11,
    /// Step (collective): the output projection and its all-reduce.
    HLSE_SPARSE_OUTPUT = 12,
    /// Step: routing, the input's quantization and the routed experts' products.
    HLSE_SPARSE_EXPERTS = 13,
    /// Step (collective): the experts' combine with the shared expert, and its all-reduce.
    HLSE_SPARSE_COMBINE = 14,
};

/// The top-k selection algorithm chosen by the host for `HLSE_SPARSE_ATTEND`.
enum hlse_sparse_layer_select_mode : int64_t {
    /// Single-CTA histogram selection (`columns <= 20480`).
    HLSE_SPARSE_SELECT_HISTOGRAM = 1,
    /// Cluster radix selection (`radix_parts` blocks per row, `select_scratch` bound).
    HLSE_SPARSE_SELECT_RADIX = 2,
    /// Multi-level 4096->512 partition reduction (`top_scores` / `top_indices` bound).
    HLSE_SPARSE_SELECT_PARTITION = 3,
};

struct hlse_sparse_layer_call {
    /// The stage (`hlse_sparse_layer_stage`).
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
    /// partials `[rows, hc_k_splits · 336]` F32, the gate's activation `[rows, 320]`, the next
    /// logits `[rows, 4]`, the block's input `[rows, 2560]`, and the host-chosen split-K count.
    void *hc_next;
    void *hc_normed;
    void *hc_product;
    void *hc_low;
    void *hc_injection;
    void *hc_mixed;
    int64_t hc_k_splits;

    /// PROJECT, EXPERTS: the block's input `[rows, 2560]`. PROJECT, PREPARE, ATTEND: the
    /// projected rows `[rows, QKV]` (`HEADS · 512 + 1152`, `common.cuh`); PROJECT: the
    /// projection's four-row tiles.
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
    /// PREPARE writes, ATTEND reads: queries `[rows, HEADS, 256]`, index queries `[rows, 4, 128]`;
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
    /// selector's scratch, and the host-planned dispatch fields (`select_mode`, `shard_attend`,
    /// `radix_parts`, `attention_splits`).
    void *scores;
    int64_t columns;
    void *top_scores;
    void *top_indices;
    int64_t top_width;
    void *chosen;
    void *select_scratch;
    int64_t select_mode;
    int64_t shard_attend;
    int64_t radix_parts;
    int64_t attention_splits;
    /// ATTEND: the cache's key and value fields (elements of blocks `kv_stride` apart, `page`
    /// positions a block), their scales for E4M3 (or zero), the tables, the cache's element type
    /// (`HLSE_DTYPE_BF16` or `HLSE_DTYPE_F8E4M3`), the blocks each field holds.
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
    /// ATTEND: the splits' partial outputs and log-sum-exps, the gated attention `[rows, HEADS · 256]`.
    void *partial;
    void *lse;
    void *attended;

    /// OUTPUT: the output projection's four-row tiles (`rows == 4`), or the BF16 weight matrix
    /// (`reduce_input`, `rows > 4`), and the reduced block output `[rows, 2560]`.
    void *o_tiles;
    void *reduce_input;
    void *reduce_output;
    /// ATTEND (when `shard_attend`), OUTPUT, COMBINE: the operator's symmetric buffer (its
    /// unicast and multicast ranges of `region_bytes`, its local state words), this rank, and the
    /// ranks of the axis (the module's `RANKS`, `shape.h`).
    void *unicast;
    void *multicast;
    void *local;
    int64_t region_bytes;
    int64_t rank;
    int64_t ranks;

    /// EXPERTS: the gate matrix's four-row tiles, whether this stage computes the router product
    /// (`fuse_router`: 1 for fused 4/32-row routing, 0 when the host ran `Gemm`), the router's
    /// product `[rows, GATE_ROWS]` F32 (`512 + 2 · ED + 1` rounded up to 8), the routing tables,
    /// the shared expert's activation `[rows, ED]`, the quantized input `[rows, 1280]` and its
    /// scales `[rows, 160]`.
    void *gate_tiles;
    int64_t fuse_router;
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
    void *routed;

    /// COMBINE: the shared expert's down projection `[2560, ED]` and the block output
    /// `[rows, 2560]`.
    void *shared_down;
    void *combined;

    /// PACK_*: the source and its scales, the outputs, dedicated temporary repack scratch
    /// (`pack_scratch`, never aliasing `pack_stream`), and the source's extents.
    void *pack_source;
    void *pack_scales;
    void *pack_output;
    void *pack_output_scales;
    void *pack_tiles;
    void *pack_stream;
    void *pack_scratch;
    /// PACK_SCALES: the input's and the intermediate's global scales, `[1]` F32 each.
    void *pack_input_scale;
    void *pack_intermediate_scale;
    int64_t pack_rows;
    int64_t pack_columns;

    /// PREPARE (chained drafter passes): `[tokens]` U32 token-page indices whose ring each token
    /// reads and updates in place, or zero for normal step/entry passes.
    void *ring_override;

    /// NUL-terminated refusal message on a nonzero return.
    char error[HLSE_MESSAGE];
};

// Exhaustive layout checks verifying every field slot matches `qsa.rs` (`enum Field`) and
// `sparse_layer_build.py` (`FIELDS`): every field preceding `error` is an 8-byte slot.
#define HLSE_SPARSE_ASSERT_SLOT(field, index) \
    static_assert(offsetof(hlse_sparse_layer_call, field) == (index) * 8, \
        "hlse_sparse_layer_call layout drift at " #field)

HLSE_SPARSE_ASSERT_SLOT(stage, 0);
HLSE_SPARSE_ASSERT_SLOT(rows, 1);
HLSE_SPARSE_ASSERT_SLOT(tokens, 2);
HLSE_SPARSE_ASSERT_SLOT(multiprocessors, 3);
HLSE_SPARSE_ASSERT_SLOT(hc_hidden, 4);
HLSE_SPARSE_ASSERT_SLOT(hc_block, 5);
HLSE_SPARSE_ASSERT_SLOT(hc_logits, 6);
HLSE_SPARSE_ASSERT_SLOT(hc_logits_stride, 7);
HLSE_SPARSE_ASSERT_SLOT(hc_norm, 8);
HLSE_SPARSE_ASSERT_SLOT(hc_down, 9);
HLSE_SPARSE_ASSERT_SLOT(hc_up_tiles, 10);
HLSE_SPARSE_ASSERT_SLOT(hc_next, 11);
HLSE_SPARSE_ASSERT_SLOT(hc_normed, 12);
HLSE_SPARSE_ASSERT_SLOT(hc_product, 13);
HLSE_SPARSE_ASSERT_SLOT(hc_low, 14);
HLSE_SPARSE_ASSERT_SLOT(hc_injection, 15);
HLSE_SPARSE_ASSERT_SLOT(hc_mixed, 16);
HLSE_SPARSE_ASSERT_SLOT(hc_k_splits, 17);
HLSE_SPARSE_ASSERT_SLOT(block_input, 18);
HLSE_SPARSE_ASSERT_SLOT(projected, 19);
HLSE_SPARSE_ASSERT_SLOT(qkv_tiles, 20);
HLSE_SPARSE_ASSERT_SLOT(q_norm, 21);
HLSE_SPARSE_ASSERT_SLOT(k_norm, 22);
HLSE_SPARSE_ASSERT_SLOT(index_q_norm, 23);
HLSE_SPARSE_ASSERT_SLOT(index_k_norm, 24);
HLSE_SPARSE_ASSERT_SLOT(inv_freq, 25);
HLSE_SPARSE_ASSERT_SLOT(position, 26);
HLSE_SPARSE_ASSERT_SLOT(entry, 27);
HLSE_SPARSE_ASSERT_SLOT(state_entry, 28);
HLSE_SPARSE_ASSERT_SLOT(live, 29);
HLSE_SPARSE_ASSERT_SLOT(leading, 30);
HLSE_SPARSE_ASSERT_SLOT(trailing, 31);
HLSE_SPARSE_ASSERT_SLOT(query, 32);
HLSE_SPARSE_ASSERT_SLOT(index_query, 33);
HLSE_SPARSE_ASSERT_SLOT(key, 34);
HLSE_SPARSE_ASSERT_SLOT(value, 35);
HLSE_SPARSE_ASSERT_SLOT(key_written, 36);
HLSE_SPARSE_ASSERT_SLOT(value_written, 37);
HLSE_SPARSE_ASSERT_SLOT(index_keys, 38);
HLSE_SPARSE_ASSERT_SLOT(index_stride, 39);
HLSE_SPARSE_ASSERT_SLOT(groups_per_block, 40);
HLSE_SPARSE_ASSERT_SLOT(index_tables, 41);
HLSE_SPARSE_ASSERT_SLOT(index_width, 42);
HLSE_SPARSE_ASSERT_SLOT(index_written, 43);
HLSE_SPARSE_ASSERT_SLOT(slots, 44);
HLSE_SPARSE_ASSERT_SLOT(ring_keys, 45);
HLSE_SPARSE_ASSERT_SLOT(ring_positions, 46);
HLSE_SPARSE_ASSERT_SLOT(ring_key_pages, 47);
HLSE_SPARSE_ASSERT_SLOT(ring_position_pages, 48);
HLSE_SPARSE_ASSERT_SLOT(token_key_pages, 49);
HLSE_SPARSE_ASSERT_SLOT(token_position_pages, 50);
HLSE_SPARSE_ASSERT_SLOT(capacity, 51);
HLSE_SPARSE_ASSERT_SLOT(lanes, 52);
HLSE_SPARSE_ASSERT_SLOT(axes, 53);
HLSE_SPARSE_ASSERT_SLOT(scores, 54);
HLSE_SPARSE_ASSERT_SLOT(columns, 55);
HLSE_SPARSE_ASSERT_SLOT(top_scores, 56);
HLSE_SPARSE_ASSERT_SLOT(top_indices, 57);
HLSE_SPARSE_ASSERT_SLOT(top_width, 58);
HLSE_SPARSE_ASSERT_SLOT(chosen, 59);
HLSE_SPARSE_ASSERT_SLOT(select_scratch, 60);
HLSE_SPARSE_ASSERT_SLOT(select_mode, 61);
HLSE_SPARSE_ASSERT_SLOT(shard_attend, 62);
HLSE_SPARSE_ASSERT_SLOT(radix_parts, 63);
HLSE_SPARSE_ASSERT_SLOT(attention_splits, 64);
HLSE_SPARSE_ASSERT_SLOT(kv_keys, 65);
HLSE_SPARSE_ASSERT_SLOT(kv_values, 66);
HLSE_SPARSE_ASSERT_SLOT(key_scales, 67);
HLSE_SPARSE_ASSERT_SLOT(value_scales, 68);
HLSE_SPARSE_ASSERT_SLOT(kv_stride, 69);
HLSE_SPARSE_ASSERT_SLOT(page, 70);
HLSE_SPARSE_ASSERT_SLOT(kv_tables, 71);
HLSE_SPARSE_ASSERT_SLOT(kv_width, 72);
HLSE_SPARSE_ASSERT_SLOT(kv_dtype, 73);
HLSE_SPARSE_ASSERT_SLOT(kv_blocks, 74);
HLSE_SPARSE_ASSERT_SLOT(partial, 75);
HLSE_SPARSE_ASSERT_SLOT(lse, 76);
HLSE_SPARSE_ASSERT_SLOT(attended, 77);
HLSE_SPARSE_ASSERT_SLOT(o_tiles, 78);
HLSE_SPARSE_ASSERT_SLOT(reduce_input, 79);
HLSE_SPARSE_ASSERT_SLOT(reduce_output, 80);
HLSE_SPARSE_ASSERT_SLOT(unicast, 81);
HLSE_SPARSE_ASSERT_SLOT(multicast, 82);
HLSE_SPARSE_ASSERT_SLOT(local, 83);
HLSE_SPARSE_ASSERT_SLOT(region_bytes, 84);
HLSE_SPARSE_ASSERT_SLOT(rank, 85);
HLSE_SPARSE_ASSERT_SLOT(ranks, 86);
HLSE_SPARSE_ASSERT_SLOT(gate_tiles, 87);
HLSE_SPARSE_ASSERT_SLOT(fuse_router, 88);
HLSE_SPARSE_ASSERT_SLOT(logits, 89);
HLSE_SPARSE_ASSERT_SLOT(counts, 90);
HLSE_SPARSE_ASSERT_SLOT(active, 91);
HLSE_SPARSE_ASSERT_SLOT(route_rows, 92);
HLSE_SPARSE_ASSERT_SLOT(route_slots, 93);
HLSE_SPARSE_ASSERT_SLOT(slot_experts, 94);
HLSE_SPARSE_ASSERT_SLOT(slot_indices, 95);
HLSE_SPARSE_ASSERT_SLOT(route_weights, 96);
HLSE_SPARSE_ASSERT_SLOT(route_scales, 97);
HLSE_SPARSE_ASSERT_SLOT(shared_mid, 98);
HLSE_SPARSE_ASSERT_SLOT(quantized, 99);
HLSE_SPARSE_ASSERT_SLOT(quantized_scales, 100);
HLSE_SPARSE_ASSERT_SLOT(first_tiles, 101);
HLSE_SPARSE_ASSERT_SLOT(first_stream, 102);
HLSE_SPARSE_ASSERT_SLOT(second_tiles, 103);
HLSE_SPARSE_ASSERT_SLOT(first_scales, 104);
HLSE_SPARSE_ASSERT_SLOT(second_scales, 105);
HLSE_SPARSE_ASSERT_SLOT(expert_partials, 106);
HLSE_SPARSE_ASSERT_SLOT(routed, 107);
HLSE_SPARSE_ASSERT_SLOT(shared_down, 108);
HLSE_SPARSE_ASSERT_SLOT(combined, 109);
HLSE_SPARSE_ASSERT_SLOT(pack_source, 110);
HLSE_SPARSE_ASSERT_SLOT(pack_scales, 111);
HLSE_SPARSE_ASSERT_SLOT(pack_output, 112);
HLSE_SPARSE_ASSERT_SLOT(pack_output_scales, 113);
HLSE_SPARSE_ASSERT_SLOT(pack_tiles, 114);
HLSE_SPARSE_ASSERT_SLOT(pack_stream, 115);
HLSE_SPARSE_ASSERT_SLOT(pack_scratch, 116);
HLSE_SPARSE_ASSERT_SLOT(pack_input_scale, 117);
HLSE_SPARSE_ASSERT_SLOT(pack_intermediate_scale, 118);
HLSE_SPARSE_ASSERT_SLOT(pack_rows, 119);
HLSE_SPARSE_ASSERT_SLOT(pack_columns, 120);
HLSE_SPARSE_ASSERT_SLOT(ring_override, 121);
HLSE_SPARSE_ASSERT_SLOT(error, 122);

#undef HLSE_SPARSE_ASSERT_SLOT

static_assert(HLSE_SPARSE_COMBINE == 14, "hlse_sparse_layer_stage enum must stay contiguous 1..=14");
static_assert(sizeof(hlse_sparse_layer_call) == 122 * 8 + HLSE_MESSAGE,
    "the package's packing of hlse_sparse_layer_call");
