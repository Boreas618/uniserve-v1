//! Fused prefill sparse-indexer operators: preparation ([`PrefillIndexPrepare`]), row-sharded
//! scoring and exact top-512 selection ([`PrefillIndexTopK`]), and selection expansion
//! ([`PrefillIndexExpand`]).

layers::operator! {
    /// Computes normalized and rotated index queries (`[tokens, 4, 128]` BF16), pools and writes
    /// compressed group keys to `INDEX_KEYS`, and updates `RING_KEYS` and `RING_POSITIONS` for
    /// non-per-token or chained steps.
    PrefillIndexPrepare, PrefillIndexPrepareArgs = "qwen4_prefill_index_prepare" {
        projected: read,
        q_layernorm: read,
        k_layernorm: read,
        cos: read,
        sin: read,
        inv_freq: read,
        coordinates: read,
        position: read,
        entry: read,
        state_entry: read,
        live: read,
        leading: read,
        trailing: read,
        slots: read,
        ring_override: read,
        queries: read,
        kv_present: write,
        ring_present: write,
        layer: integer,
        capacity: integer,
        eps_bits: integer,
        mrope_interleaved: integer,
        mrope_half_0: integer,
        mrope_half_1: integer,
        mrope_half_2: integer,
        mrope_half_3: integer,
        index_query: output,
    }
}

layers::operator! {
    /// Scores the compressed index keys for token rows `[row_start, row_end)` and writes each
    /// row's exact 512 best group indices in ascending order into `best_out` (`[local_rows, 512]`
    /// I32, trailing rows past `row_end - row_start` filled with `-1`).
    PrefillIndexTopK, PrefillIndexTopKArgs = "qwen4_prefill_index_topk" {
        index_query: read,
        kv_present: write,
        position: read,
        entry: read,
        live: read,
        layer: integer,
        row_start: integer,
        row_end: integer,
        local_rows: integer,
        best_out: output,
    }
}

layers::operator! {
    /// Expands `[tokens, 512]` ascending group indices into `[tokens, 2051]` token positions
    /// (selected groups' positions, followed by the token's unfinished group, then `-1`).
    PrefillIndexExpand, PrefillIndexExpandArgs = "qwen4_prefill_index_expand" {
        best: read,
        position: read,
        live: read,
        selection: output,
    }
}
