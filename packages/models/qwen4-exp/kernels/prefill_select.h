// SPDX-License-Identifier: Apache-2.0
// ABI between `src/kernels/prefill_select.rs` and `kernels/prefill_select.cu`.
//
// Three stages share one module compiled once for all TP rank counts:
//   PREPARE (1): fused index_query norm+RoPE, raw-key group pooling + compressed-key norm+RoPE
//                + INDEX_KEYS scatter, and ring key/position update.
//   TOPK    (2): 16-token x 64-group MMA index scoring for a rank's row slice `[sub_start, sub_end)`
//                followed by exact ascending top-512 group selection into `[local_rows, 512]`.
//   EXPAND  (3): fused expansion of `[tokens, 512]` ascending group indices into `[tokens, 2051]`
//                token positions (selected groups + unfinished group tail + `-1` padding).

#ifndef HLSE_QWEN4_EXP_PREFILL_SELECT_H
#define HLSE_QWEN4_EXP_PREFILL_SELECT_H

#include <stdint.h>

enum hlse_prefill_select_stage {
    HLSE_PREFILL_SELECT_PREPARE = 1,
    HLSE_PREFILL_SELECT_TOPK = 2,
    HLSE_PREFILL_SELECT_EXPAND = 3,
};

enum hlse_prefill_select_mode {
    HLSE_PREFILL_MODE_HISTOGRAM = 1,
    HLSE_PREFILL_MODE_RADIX = 2,
    HLSE_PREFILL_MODE_PARTITION = 3,
};

struct hlse_prefill_select_call {
    int64_t stage;
    int64_t tokens;
    int64_t multiprocessors;
    // Stage PREPARE inputs & outputs.
    void* projected;          // [tokens, 640] bf16: [index_q (4*128) | raw_key (128)]
    void* q_layernorm;        // [128] bf16
    void* k_layernorm;        // [128] bf16
    void* cos;                // [tokens, 32] f32
    void* sin;                // [tokens, 32] f32
    void* inv_freq;           // [32] f32
    void* coordinates;        // [axes, tokens] i32
    void* position;           // [tokens] i32
    void* entry;              // [tokens] u32
    void* state_entry;        // [tokens] u32
    void* live;               // [tokens] u8
    void* leading;            // [tokens] i32
    void* trailing;           // [tokens] i32
    void* slots;              // [tokens] i64
    void* ring_override;      // [tokens] u32 or null (chained drafter pass)
    void* queries;            // [rows] u32 or null (chained drafter pass)
    void* index_query;        // [tokens, 4, 128] bf16
    void* index_keys;         // [blocks, groups_per_block, 128] bf16 (strided by index_stride)
    int64_t index_stride;     // elements between consecutive blocks of index_keys
    int64_t groups_per_block; // compressed groups per KV block
    void* index_tables;       // [table_entries, index_width] u32
    int64_t table_entries;
    int64_t index_width;
    void* index_written;      // [blocks] u8 or null
    void* ring_keys;          // arena view [ring_rows, 128] bf16
    void* ring_positions;     // arena view [ring_rows, lanes] i32
    void* ring_key_pages;     // [requests] i64 byte offsets
    void* ring_pos_pages;     // [requests] i64 byte offsets
    void* token_key_pages;    // [tokens] i64 byte offsets or null
    void* token_pos_pages;    // [tokens] i64 byte offsets or null
    int64_t capacity;         // ring rows per request
    int64_t lanes;            // padded coordinate width per ring row (1, 2, or 4)
    int64_t axes;             // actual coordinate axes (1..=4)
    int64_t eps_bits;         // f32 bits of rms_norm_eps
    int64_t mrope_interleaved;// 1 if interleaved M-RoPE, 0 if contiguous
    int64_t mrope_half_0;     // frequency pairs owned by axis 0
    int64_t mrope_half_1;     // frequency pairs owned by axis 1
    int64_t mrope_half_2;     // frequency pairs owned by axis 2
    int64_t mrope_half_3;     // frequency pairs owned by axis 3
    // Stage TOPK inputs & outputs (for row sub-slice `[sub_start, sub_end)` within
    // rank slice `[row_start, row_start + local_rows)`).
    int64_t row_start;
    int64_t local_rows;
    int64_t sub_start;
    int64_t sub_end;
    int64_t columns;          // index_width * groups_per_block
    int64_t select_mode;      // hlse_prefill_select_mode
    int64_t radix_parts;      // cluster block count for radix mode (2, 4, 8, or 16)
    int64_t top_width;        // scratch width for partition mode
    int64_t fill_tail_start;  // first padding row in `[0, local_rows)` to fill with -1 (or local_rows)
    void* scores;             // [sub_end - sub_start, columns] f32 temporary
    void* top_scores;         // [2, sub_end - sub_start, top_width] f32 or null
    void* top_indices;        // [2, sub_end - sub_start, top_width] i32 or null
    void* best_out;           // [local_rows, 512] i32 (Stage TOPK write; Stage EXPAND read `[tokens, 512]`)
    // Stage EXPAND output.
    void* selection;          // [tokens, 2051] i32
    char error[512];
};

#endif
