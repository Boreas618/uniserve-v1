//! One step of a decoder layer of indexed sparse attention and a sparse MoE over hyper-connected
//! streams at four tensor-parallel ranks, as one operator, and the open-time packs of its
//! weights.
//!
//! ```text
//! h1, n1   = combine_norm(streams, block_output, logits; attention.norm)
//! x1, i1   = mix(n1; attention.down, attention.up)
//! a        = all_reduce(o_proj(indexed_attention(x1)))           the layer's KV and ring updated
//! h2, n2   = combine_norm(h1, a, i1; moe.norm)
//! x2, i2   = mix(n2; moe.down, moe.up)
//! out      = all_reduce(routed_experts(x2) + shared_expert(x2))
//! returns (h2, out, i2): the streams, the pending block output and combine logits of the next
//! layer
//! ```
//!
//! `combine_norm` folds the previous block's output into each of the four streams by
//! `2·sigmoid(logit / 4)` and normalizes each stream (centred RMSNorm); `mix` is the low-rank
//! stream gate: `[d | i] = n · downᵀ` (320 gate and 4 logit rows, padded to 336 with zeros),
//! `x = mean over streams of sigmoid(bf16(silu(d / 4)) · upᵀ) · n`. The attention is the indexed
//! sparse attention of `ops::indexed`: six query heads of 256 with their sigmoid gates over the
//! rank's key/value head, an indexer of four heads of 128 that scores one compressed key per four
//! positions and attends each token to its 512 best groups and its unfinished group. The routed
//! experts are 512 NVFP4 experts of which a token takes ten (softmax over the ten chosen logits),
//! each rank holding 160 of every expert's intermediate columns; the shared expert is a rank's
//! 160 columns gated by the sigmoid of its own logit.
//!
//! A step is a decode or a verification: every request's tokens are consecutive, at most four a
//! request, at most 256 tokens. The operator writes the step's keys and values into the layer's
//! [`KEYS`](super::KEYS) and [`VALUES`](super::VALUES), the compressed index keys of the groups
//! the step completes into [`INDEX_KEYS`](super::INDEX_KEYS), and the request's last raw index
//! keys and their rotary coordinates into the ring ([`RING_KEYS`](super::RING_KEYS),
//! [`RING_POSITIONS`](super::RING_POSITIONS)), as `ops::indexed`'s operators and a model's
//! generic composition of them do.

/// The hidden features of a stream, the streams, and the gate's rank.
pub const SPARSE_HIDDEN: usize = 2560;
pub const SPARSE_STREAMS: usize = 4;
pub const SPARSE_GATE_RANK: usize = 320;

/// The rows of a hyper-connection's down projection: the gate's 320 rows, the next combine's 4
/// logit rows, and 12 zero rows.
pub const SPARSE_DOWN_ROWS: usize = 336;

/// The rows of the dense projection of the attention block: six heads of `[query | gate]`, the
/// key, the value, four index query heads and the raw index key.
pub const SPARSE_PROJECTION_ROWS: usize = 4224;

/// The rows of the router's product: 512 router rows, the shared expert's 160 gate and 160 up
/// rows, its gate's row, and seven zero rows.
pub const SPARSE_GATE_ROWS: usize = 840;

operator! {
    /// A step of the layer (module doc). Inputs, outputs and the step's per-token columns:
    ///
    /// - `hidden` `[tokens, 4 · 2560]` BF16, the four streams; `block_output` `[tokens, 2560]`
    ///   BF16 and `logits` `[tokens, 4]` BF16 (rows at any stride), the previous block's pending
    ///   output and combine logits;
    /// - `entry` (U32, the token's row of the block tables), `position` (I32), `state_entry`
    ///   (U32, its request's entry of the ring's pages), `live` (U8, whether it is a token of a
    ///   request), `leading` and `trailing` (I32, its request's tokens before and after it in the
    ///   step), `[tokens]` each, as a model's step columns state them;
    /// - `inv_freq` `[32]` F32: the rotary inverse frequencies of the first 64 channels of a head;
    ///   a token at position `p` turns channel `i` with `i + 32` by `p · inv_freq[i]` (a text
    ///   token's coordinates are its position on every rotary axis, `axes` of them, which the
    ///   ring keeps), the cosine and sine rounded to BF16;
    /// - `kv_past`/`kv_present`: the layer's appended context (BF16 or E4M3 keys and values of
    ///   one head of 256, BF16 index keys of 128), `ring`: the present half of the layer's
    ///   overwritten context holding the ring of `capacity` rows;
    /// - `axis`: the tensor-parallel axis of four ranks the two all-reduces run over;
    /// - outputs `hidden_out` `[tokens, 4 · 2560]`, `block_out` `[tokens, 2560]`, `logits_out`
    ///   `[tokens, 4]`, BF16.
    ///
    /// The weights are the rank's, packed at the model's open ([`PackDenseTiles`],
    /// [`PackStreamGates`], [`PackExperts`]): each hyper-connection's norm gains `[4 · 2560]`,
    /// down projection `[336, 4 · 2560]`, up projection `[4 · 2560, 320]` and its tiles; the
    /// attention block's projection `[4224, 2560]` (this rank's six heads' `[query | gate]` rows,
    /// its key/value head's key and value rows, the replicated index projection) and its tiles,
    /// the query, key, index query and index key norm gains, the output projection `[2560, 1536]`
    /// and its tiles; the MoE block's gate matrix `[840, 2560]` and its tiles, the shared
    /// expert's down projection `[2560, 160]`, and the experts' packed products and scales.
    SparseLayer, SparseLayerArgs = "sparse_layer" {
        hidden: read,
        block_output: read,
        logits: read,
        attention_norm: read,
        attention_down: read,
        attention_up: read,
        attention_up_tiles: read,
        projection: read,
        projection_tiles: read,
        q_norm: read,
        k_norm: read,
        index_q_norm: read,
        index_k_norm: read,
        o_proj: read,
        o_proj_tiles: read,
        moe_norm: read,
        moe_down: read,
        moe_up: read,
        moe_up_tiles: read,
        gate: read,
        gate_tiles: read,
        shared_down: read,
        first_tiles: read,
        first_stream: read,
        second_tiles: read,
        first_scales: read,
        second_scales: read,
        entry: read,
        position: read,
        state_entry: read,
        live: read,
        leading: read,
        trailing: read,
        inv_freq: read,
        axes: integer,
        kv_past: read,
        kv_present: write,
        ring: write,
        capacity: integer,
        layer: integer,
        axis: integer,
        hidden_out: output,
        block_out: output,
        logits_out: output,
    }
}

operator! {
    /// The attention and hyper-connection stages of [`SparseLayer`] without its routed experts:
    /// runs the attention hyper-connection, indexed sparse attention (with optional per-pass
    /// placement overrides `lengths`, `offsets`, `queries`, `slots`, `ring_override`), output
    /// projection + all-reduce, and the MoE hyper-connection, returning `(hidden_out, moe_input,
    /// logits_out)` so callers with non-NVFP4 routed experts (such as a BF16 MTP drafter) share
    /// the fused SM100a attention and hyper-connection kernels.
    SparseLayerAttention, SparseLayerAttentionArgs = "sparse_layer_attention" {
        hidden: read,
        block_output: read,
        logits: read,
        attention_norm: read,
        attention_down: read,
        attention_up: read,
        attention_up_tiles: read,
        projection: read,
        projection_tiles: read,
        q_norm: read,
        k_norm: read,
        index_q_norm: read,
        index_k_norm: read,
        o_proj: read,
        o_proj_tiles: read,
        moe_norm: read,
        moe_down: read,
        moe_up: read,
        moe_up_tiles: read,
        entry: read,
        position: read,
        state_entry: read,
        live: read,
        leading: read,
        trailing: read,
        lengths: read,
        offsets: read,
        queries: read,
        slots: read,
        ring_override: read,
        inv_freq: read,
        axes: integer,
        kv_past: read,
        kv_present: write,
        ring: write,
        capacity: integer,
        layer: integer,
        axis: integer,
        hidden_out: output,
        moe_input: output,
        logits_out: output,
    }
}

operator! {
    /// A dense BF16 weight `[columns, inner]` packed into the tiles of the layer's four-row
    /// products, `out` U8 (its own layout, `ceil(columns / 16) · 8 · ceil(inner / 128) · 512`
    /// bytes), at the model's open.
    PackDenseTiles, PackDenseTilesArgs = "pack_dense_tiles" {
        weight: read,
        out: output,
    }
}

operator! {
    /// A hyper-connection's up projection `[4 · 2560, 320]` BF16 packed into the tiles of the
    /// four-row stream mixture, `out` of the same bytes, at the model's open.
    PackStreamGates, PackStreamGatesArgs = "pack_stream_gates" {
        up: read,
        out: output,
    }
}

operator! {
    /// A rank's NVFP4 routed experts packed at the model's open into the layer's expert tiles.
    ///
    /// - `first` `[512, 384, 1280]` U8 in [`super::Nvfp4FusedMoe::UP_GATE`] and `first_scales`
    ///   `[512, 384, 160]` E4M3 in [`super::Nvfp4FusedMoe::UP_GATE_SCALES`], borrowed from the
    ///   layer's already-loaded routed stacks; `first_global` `[2, 512]` F32 their up then gate
    ///   weight scales;
    /// - `second` `[512, 2560, 96]` U8 in [`super::Nvfp4FusedMoe::DOWN`], `second_scales`
    ///   `[512, 2560, 12]` E4M3 in [`super::Nvfp4FusedMoe::DOWN_SCALES`], `second_global`
    ///   `[512]` F32: the second product over this rank's 160 columns;
    /// - `input_scale` and `intermediate_scale` `[1]` F32: the global scales of the block's
    ///   input and of the activation between the products (the largest of the experts').
    ///
    /// Outputs: `first_tiles` and `first_stream` (the first product's two tile layouts),
    /// `second_tiles`, and the dequantization scales `first_out_scales` `[514]` (each expert's
    /// weight scale times the input scale, then the intermediate and the input scale) and
    /// `second_out_scales` `[512]` (each expert's weight scale times the intermediate scale).
    PackExperts, PackExpertsArgs = "pack_experts" {
        first: read,
        first_scales: read,
        first_global: read,
        second: read,
        second_scales: read,
        second_global: read,
        input_scale: read,
        intermediate_scale: read,
        first_tiles: output,
        first_stream: output,
        second_tiles: output,
        first_out_scales: output,
        second_out_scales: output,
    }
}
