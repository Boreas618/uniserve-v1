//! One step of a decoder layer of indexed sparse attention and a sparse MoE over hyper-connected
//! streams, split over the ranks of a tensor-parallel axis ([`SparseShape`]), as one operator,
//! and the open-time packs of its weights.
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
//! sparse attention of `ops::indexed`: a rank's query heads of 256 ([`SparseShape::heads`]) with
//! their sigmoid gates over the rank's key/value head, an indexer of four heads of 128 that
//! scores one compressed key per four positions and attends each token to its 512 best groups
//! and its unfinished group. The routed experts are 512 NVFP4 experts of which a token takes ten
//! (softmax over the ten chosen logits), each rank holding a block of every expert's
//! intermediate columns ([`SparseShape::columns`]); the shared expert is a rank's block of its
//! columns gated by the sigmoid of its own logit.
//!
//! A step is a decode or a verification: every request's tokens are consecutive, at most four a
//! request, at most 256 tokens. The operator writes the step's keys and values into the layer's
//! [`KEYS`](super::KEYS) and [`VALUES`](super::VALUES), the compressed index keys of the groups
//! the step completes into [`INDEX_KEYS`](super::INDEX_KEYS), and the request's last raw index
//! keys and their rotary coordinates into the ring ([`RING_KEYS`](super::RING_KEYS),
//! [`RING_POSITIONS`](super::RING_POSITIONS)), as `ops::indexed`'s operators and a model's
//! generic composition of them do.

use layers::operator;

/// The hidden features of a stream, the streams, and the gate's rank.
pub const SPARSE_HIDDEN: usize = 2560;
pub const SPARSE_STREAMS: usize = 4;
pub const SPARSE_GATE_RANK: usize = 320;

/// The rows of a hyper-connection's down projection: the gate's 320 rows, the next combine's 4
/// logit rows, and 12 zero rows.
pub const SPARSE_DOWN_ROWS: usize = 336;

/// A rank's share of the layer, the shape its module is compiled for: the ranks of the
/// tensor-parallel axis its products are split over and its all-reduces and long-context index
/// selection meet, the query heads of 256 a rank holds, and the intermediate columns of every
/// routed expert, and of the shared expert, a rank holds. The module is built once a shape
/// (`kernels/qsa/shape.h`); a rank's expert columns that are no multiple of the NVFP4 products'
/// 64-value step are padded with zeros there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseShape {
    pub ranks: usize,
    pub heads: usize,
    pub columns: usize,
}

impl SparseShape {
    /// The shapes the module is built for: a layer of 24 query heads and experts of 640
    /// intermediate columns split over four or eight ranks.
    pub const SUPPORTED: [Self; 2] = [
        Self {
            ranks: 4,
            heads: 6,
            columns: 160,
        },
        Self {
            ranks: 8,
            heads: 3,
            columns: 80,
        },
    ];

    /// The shape of an axis of `ranks` ranks, if the module is built for one.
    #[must_use]
    pub fn of_ranks(ranks: usize) -> Option<Self> {
        Self::SUPPORTED
            .into_iter()
            .find(|shape| shape.ranks == ranks)
    }

    /// The rows of the attention block's dense projection: the rank's heads of `[query | gate]`
    /// (512 rows each), the key and the value (256 each), four index query heads and the raw
    /// index key (128 each).
    #[must_use]
    pub const fn projection_rows(self) -> usize {
        self.heads * 512 + 2 * 256 + 5 * 128
    }

    /// The rows of the router's product: 512 router rows, the rank's gate and up rows of the
    /// shared expert, its gate's row, and zero rows to a multiple of eight.
    #[must_use]
    pub const fn gate_rows(self) -> usize {
        (512 + 2 * self.columns + 1).next_multiple_of(8)
    }
}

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
    /// - `axis`: the tensor-parallel axis the two all-reduces run over, of the ranks of a
    ///   [`SparseShape`];
    /// - outputs `hidden_out` `[tokens, 4 · 2560]`, `block_out` `[tokens, 2560]`, `logits_out`
    ///   `[tokens, 4]`, BF16.
    ///
    /// The weights are the rank's, packed at the model's open ([`PackDenseTiles`],
    /// [`PackStreamGates`], [`PackExperts`]): each hyper-connection's norm gains `[4 · 2560]`,
    /// down projection `[336, 4 · 2560]`, up projection `[4 · 2560, 320]` and its tiles; the
    /// attention block's projection `[projection_rows, 2560]` (this rank's heads' `[query |
    /// gate]` rows, its key/value head's key and value rows, the replicated index projection) and
    /// its tiles, the query, key, index query and index key norm gains, the output projection
    /// `[2560, heads · 256]` and its tiles; the MoE block's gate matrix `[gate_rows, 2560]` and
    /// its tiles, the shared expert's down projection `[2560, columns]`, and the experts' packed
    /// products and scales ([`SparseShape`] of the axis).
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
    /// bytes), at the model's open, by the module of the layer's [`SparseShape`] of `ranks`.
    PackDenseTiles, PackDenseTilesArgs = "pack_dense_tiles" {
        weight: read,
        ranks: integer,
        out: output,
    }
}

operator! {
    /// A hyper-connection's up projection `[4 · 2560, 320]` BF16 packed into the tiles of the
    /// four-row stream mixture, `out` of the same bytes, at the model's open, by the module of
    /// the layer's [`SparseShape`] of `ranks`.
    PackStreamGates, PackStreamGatesArgs = "pack_stream_gates" {
        up: read,
        ranks: integer,
        out: output,
    }
}

operator! {
    /// A rank's NVFP4 routed experts packed at the model's open into the layer's expert tiles, by
    /// the module of the layer's [`SparseShape`] of `ranks`, whose `columns` the stacks hold
    /// (`padded` below is `columns` rounded up to a multiple of 64, as the stacks' layouts pad
    /// them with zeros).
    ///
    /// - `first` `[512, 2 · padded, 1280]` U8 in [`super::Nvfp4FusedMoe::UP_GATE`] and
    ///   `first_scales` `[512, 2 · padded, 160]` E4M3 in
    ///   [`super::Nvfp4FusedMoe::UP_GATE_SCALES`], borrowed from the layer's already-loaded
    ///   routed stacks; `first_global` `[2, 512]` F32 their up then gate weight scales;
    /// - `second` `[512, 2560, padded / 2]` U8 in [`super::Nvfp4FusedMoe::DOWN`],
    ///   `second_scales` `[512, 2560, padded / 16]` E4M3 in
    ///   [`super::Nvfp4FusedMoe::DOWN_SCALES`], `second_global` `[512]` F32: the second product
    ///   over this rank's columns;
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
        ranks: integer,
        first_tiles: output,
        first_stream: output,
        second_tiles: output,
        first_out_scales: output,
        second_out_scales: output,
    }
}
