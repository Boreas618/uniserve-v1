//! One gated delta + routed experts layer step over hyper-connected residual streams, as one
//! operator, and the packing of its weights that the operator's kernels read.
//!
//! ```text
//! streams'      = combine(streams, output, logits)              the pending block folded in
//! x, logits₁    = mix(norm(streams'))                            the token mixer's read
//! attention     = all_reduce(gated_delta(x))                     convolution, rule, gated norm, out projection
//! streams''     = combine(streams', attention, logits₁)
//! y, logits₂    = mix(norm(streams''))                           the routed block's read
//! output₂       = all_reduce(experts(y) + shared(y))             top-k routed experts and the gated shared expert
//! ```
//!
//! [`GatedDeltaMoe`] computes one step of the layer on one rank of its tensor axis and returns
//! `(streams', output₂, logits₂)`: the streams the routed block read and its output and combine
//! logits, pending on them as [`crate::nn::HyperConnection::forward`] leaves a block's. The
//! recurrent state is the layer's overwritten context ([`super::WINDOW`], [`super::MATRICES`]),
//! read and written through `evoserve::context::field` as [`super::GatedDelta`] does. Both sums
//! over the axis are part of the operator. [`GatedDeltaMoePack`] writes, once at a model's open,
//! the rank's packed weights from its checkpoint shards; their layout is the kernel package's,
//! and the step reads them whole.

operator! {
    /// One step of a gated delta + routed experts layer over hyper-connected streams on one rank
    /// of the tensor axis `axis`.
    ///
    /// `streams` are the residual streams, `[tokens, C · H]`; `output`, `[tokens, H]`, and
    /// `logits`, `[tokens, C]`, the pending block's output and combine logits (zero for none).
    /// `weights` are the layer's packed weights ([`GatedDeltaMoePack`]). `present` is the present
    /// half of the overwritten context whose layer `layer` holds the gated delta state, read and
    /// advanced in place. The kernel writes `streams_out` (`[tokens, C · H]`), `output_out`
    /// (`[tokens, H]`) and `logits_out` (`[tokens, C]`), every tensor in the activations' type.
    GatedDeltaMoe, GatedDeltaMoeArgs = "gated_delta_moe" {
        streams: read,
        output: read,
        logits: read,
        weights: read,
        present: write,
        layer: integer,
        axis: integer,
        streams_out: write,
        output_out: write,
        logits_out: write,
    }
}

operator! {
    /// The packed weights of one gated delta + routed experts layer on one rank, bound into
    /// `packed`, from the rank's shards of its checkpoint, each row-major:
    ///
    /// - each hyper-connection's (`attn_*` the token mixer's, `mlp_*` the routed block's)
    ///   `input_mix_weight_down` with `block_inject_weight` stacked under it, `[rank + C, C · H]`,
    ///   `input_mix_weight_up`, `[C · H, rank]`, and `hc_norm`, `[C · H]` F32;
    /// - the gated delta network's in-projection rows of the rank, its query, key and value
    ///   channels, gate, `b` and `a` rows in that order, `[channels + values + 2 · heads, H]`,
    ///   the convolution taps of its channels, `[channels, width]` F32, `A_log` and `dt_bias` of
    ///   its value heads, `[heads]` F32, the gated norm's gain, `[value_dim]` F32, and the out
    ///   projection's columns of its values, `[H, values]`;
    /// - the router's rows, then the rank's rows of the shared expert's gate and up projections,
    ///   then the shared expert's gate row, `[experts + 2 · shared + 1, H]`, and the shared
    ///   expert's down projection columns of the rank, `[H, shared]`;
    /// - every routed expert's NVFP4 share of the rank's intermediate columns: its gate rows then
    ///   its up rows, `[experts, 2 · width, H / 2]` U8 pairs of E2M1 values with their E4M3 block
    ///   scales `[experts, 2 · width, H / 16]`, its down projection's columns, `[experts, H,
    ///   width / 2]` with `[experts, H, width / 16]`; the tensor scales of the gate and up
    ///   projections, `[2, experts]` F32, and of the down projection, `[experts]` F32; and the
    ///   activation scales of the two products, `[1]` F32 each (`hidden_scale` the input's,
    ///   `gated_scale` the intermediate's), with which every token is encoded whichever experts
    ///   it routes to.
    GatedDeltaMoePack, GatedDeltaMoePackArgs = "gated_delta_moe_pack" {
        attn_down: read,
        attn_up: read,
        attn_norm: read,
        mlp_down: read,
        mlp_up: read,
        mlp_norm: read,
        in_proj: read,
        conv: read,
        a_log: read,
        dt_bias: read,
        norm: read,
        out_proj: read,
        router: read,
        shared_down: read,
        up_gate: read,
        up_gate_scales: read,
        down: read,
        down_scales: read,
        up_gate_scale: read,
        down_scale: read,
        hidden_scale: read,
        gated_scale: read,
        packed: output,
    }
}
