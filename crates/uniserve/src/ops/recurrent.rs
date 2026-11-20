//! The operators of a recurrent token mixer over an overwritten context: the short causal
//! convolution and the gated delta rule (Qwen3-Next's and Qwen3.5's gated delta network).
//!
//! Each reads and advances its layer of the context in place. The base lays the context out
//! from what these calls state of a layer (the window of a convolution's last inputs, a delta
//! rule's matrices), lends each request's state to the step that continues it, and keeps its
//! snapshots at block boundaries.

use super::core::Op;
use crate::ops::device::Arg;
use crate::tensor::Tensor;

/// The depthwise causal convolution of `x`, `[tokens, channels]`, each request continuing from
/// the last inputs its context holds: `out[t] = act(Σ_j weight[:, j] · x[t − (width − 1 − j) ·
/// dilation])`, `act` the SiLU with `silu` and the identity without, the sum in FP32 rounded once
/// into `x`'s type. A layer's window holds the last `(width − 1) · dilation` inputs.
pub struct CausalConv1d;

pub struct CausalConv1dArgs<'a> {
    /// `[tokens, channels]`.
    pub x: &'a Tensor,
    /// `[channels, width]`: each channel's taps, the oldest input's first.
    pub weight: &'a Tensor,
    pub silu: bool,
    /// Inputs between consecutive taps: one for adjacent inputs.
    pub dilation: usize,
    /// The context's halves: what earlier steps left and what this step writes.
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    /// Which of the context's layers this convolution's window is.
    pub layer: usize,
    /// `[tokens, channels]` in `x`'s type.
    pub out: &'a mut Tensor,
}

impl Op for CausalConv1d {
    const NAME: &'static str = "causal_conv1d";
    type Args<'a> = CausalConv1dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CausalConv1dArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::Integer(usize::from(arguments.silu)),
            Arg::Integer(arguments.dilation),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<CausalConv1dArgs<'a>> {
        let [x, weight, silu, dilation, past, present, layer, out] =
            super::core::listed(Self::NAME, arguments)?;
        Ok(CausalConv1dArgs {
            x: x.read()?,
            weight: weight.read()?,
            silu: silu.integer()? != 0,
            dilation: dilation.integer()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            out: out.write()?,
        })
    }
}

/// The gated delta rule over `query` and `key`, `[tokens, key_heads, key_dim]`, and `value`,
/// `[tokens, value_heads, value_dim]`, each request continuing from the FP32 matrices its
/// context holds, one a value head:
///
/// ```text
/// g = −exp(a_log) · softplus(a + dt_bias);   β = sigmoid(b)
/// S ← exp(g) · S + β · k̂ ⊗ (v − exp(g) · Sᵀ k̂);   o = Sᵀ q̂ / √key_dim
/// ```
///
/// with `q̂`, `k̂` the L2-normalized query and key of the key head that serves the value head.
/// A matrix is stored in the order [`axes`] names.
///
/// A call's key is `prefill` when a request of the batch computes several tokens and `decode`
/// when each computes one ([`Op::key`]), so a package replaces the kernel of either alone, at
/// `gated_delta_rule/prefill` or `gated_delta_rule/decode`. A kernel of a package reads and writes
/// the layer's state through the context's field ([`crate::context::field`]).
pub struct GatedDeltaRule;

/// The orders a delta rule's matrix `S` of one value head is stored in: the `axes` argument of
/// [`GatedDeltaRule`].
pub mod axes {
    /// `[key_dim, value_dim]`.
    pub const KEY_VALUE: usize = 0;
    /// `[value_dim, key_dim]`.
    pub const VALUE_KEY: usize = 1;
}

pub struct GatedDeltaRuleArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    /// `[tokens, value_heads]`: the decay's input.
    pub a: &'a Tensor,
    /// `[tokens, value_heads]`: the step size's input.
    pub b: &'a Tensor,
    /// `[value_heads]`: each head's log decay rate.
    pub a_log: &'a Tensor,
    /// `[value_heads]`: each head's time-step bias.
    pub dt_bias: &'a Tensor,
    /// The order of a matrix's axes, one of [`axes`].
    pub axes: usize,
    /// The context's halves: what earlier steps left and what this step writes.
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    /// Which of the context's layers these matrices are.
    pub layer: usize,
    /// `[tokens, value_heads, value_dim]` in the query's type.
    pub out: &'a mut Tensor,
}

impl Op for GatedDeltaRule {
    const NAME: &'static str = "gated_delta_rule";
    type Args<'a> = GatedDeltaRuleArgs<'a>;

    /// `prefill` for a step that computes several tokens of a request, `decode` for one that
    /// advances each request by one: an overwritten context's `past` holds one entry a request
    /// (the block its state continues from), so the step computes more tokens than it has
    /// requests exactly when it prefills.
    fn key(arguments: &GatedDeltaRuleArgs<'_>) -> String {
        match arguments.query.len() > arguments.past.len() {
            true => "prefill".to_owned(),
            false => "decode".to_owned(),
        }
    }

    fn arguments<'a>(arguments: &'a mut GatedDeltaRuleArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.key),
            Arg::Read(arguments.value),
            Arg::Read(arguments.a),
            Arg::Read(arguments.b),
            Arg::Read(arguments.a_log),
            Arg::Read(arguments.dt_bias),
            Arg::Integer(arguments.axes),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<GatedDeltaRuleArgs<'a>> {
        let [
            query,
            key,
            value,
            a,
            b,
            a_log,
            dt_bias,
            axes,
            past,
            present,
            layer,
            out,
        ] = super::core::listed(Self::NAME, arguments)?;
        Ok(GatedDeltaRuleArgs {
            query: query.read()?,
            key: key.read()?,
            value: value.read()?,
            a: a.read()?,
            b: b.read()?,
            a_log: a_log.read()?,
            dt_bias: dt_bias.read()?,
            axes: axes.integer()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            out: out.write()?,
        })
    }
}
