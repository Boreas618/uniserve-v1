//! Recurrent token-mixer operators: short causal convolution and gated delta rule.

use uniserve::kernel::{Arg, Op, listed};
use uniserve::tensor::Tensor;

/// Depthwise causal 1-D convolution advancing an overwritten context.
pub struct CausalConv1d;

pub struct CausalConv1dArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub silu: bool,
    pub dilation: usize,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub out: &'a mut Tensor,
}

impl Op for CausalConv1d {
    const NAME: &'static str = "causal_conv1d";
    type Args<'a> = CausalConv1dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CausalConv1dArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::from(usize::from(arguments.silu)),
            Arg::from(arguments.dilation),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<CausalConv1dArgs<'a>> {
        let [x, weight, silu, dilation, past, present, layer, out] = listed(Self::NAME, arguments)?;
        Ok(CausalConv1dArgs {
            x: x.read()?,
            weight: weight.read()?,
            silu: silu.integer::<u64>()? != 0,
            dilation: dilation.integer()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            out: out.write()?,
        })
    }
}

/// The field of a layer's overwritten context that a [`CausalConv1d`] keeps: each request's last
/// `(width − 1) · dilation` inputs of every channel, `[history, channels]`.
pub const WINDOW: &str = "conv";

/// The field of a layer's overwritten context that a [`GatedDeltaRule`] keeps: each request's
/// state matrices, `[heads, key_dim, value_dim]` or `[heads, value_dim, key_dim]` by [`axes`].
pub const MATRICES: &str = "recurrent";

/// Matrix axis layouts for [`GatedDeltaRule`].
pub mod axes {
    /// `[key_dim, value_dim]`.
    pub const KEY_VALUE: usize = 0;
    /// `[value_dim, key_dim]`.
    pub const VALUE_KEY: usize = 1;
}

/// Gated delta rule advancing an overwritten context.
pub struct GatedDeltaRule;

pub struct GatedDeltaRuleArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub axes: usize,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub out: &'a mut Tensor,
}

impl Op for GatedDeltaRule {
    const NAME: &'static str = "gated_delta_rule";
    type Args<'a> = GatedDeltaRuleArgs<'a>;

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
            Arg::from(arguments.axes),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<GatedDeltaRuleArgs<'a>> {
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
        ] = listed(Self::NAME, arguments)?;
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

/// Fused causal depthwise 1-D convolution, gated delta rule, and gated output RMS normalization
/// advancing an overwritten context (`WINDOW` and `MATRICES`).
///
/// Computes `q, k, v = split(silu(causal_conv1d(qkv, conv_weight)))` and
/// `y = rms_norm(gdn(q, k, v, a, b), norm_weight, eps) * act(gate)` (with `act` equal to
/// `sigmoid` when `sigmoid_gate` is true and `silu` otherwise), keeping the intermediate
/// convolution and delta outputs in registers/shared memory on recurrent steps.
pub struct GatedDelta;

pub struct GatedDeltaArgs<'a> {
    pub qkv: &'a Tensor,
    pub conv_weight: &'a Tensor,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub gate: &'a Tensor,
    pub norm_weight: &'a Tensor,
    pub eps: f32,
    pub sigmoid_gate: bool,
    pub axes: usize,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub out: &'a mut Tensor,
}

impl Op for GatedDelta {
    const NAME: &'static str = "gated_delta_conv";
    type Args<'a> = GatedDeltaArgs<'a>;

    fn key(arguments: &GatedDeltaArgs<'_>) -> String {
        match arguments.qkv.len() > arguments.past.len() {
            true => "prefill".to_owned(),
            false => "decode".to_owned(),
        }
    }

    fn arguments<'a>(arguments: &'a mut GatedDeltaArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.qkv),
            Arg::Read(arguments.conv_weight),
            Arg::from(arguments.key_heads),
            Arg::from(arguments.value_heads),
            Arg::from(arguments.key_dim),
            Arg::from(arguments.value_dim),
            Arg::Read(arguments.a),
            Arg::Read(arguments.b),
            Arg::Read(arguments.a_log),
            Arg::Read(arguments.dt_bias),
            Arg::Read(arguments.gate),
            Arg::Read(arguments.norm_weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.sigmoid_gate)),
            Arg::from(arguments.axes),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<GatedDeltaArgs<'a>> {
        let [
            qkv,
            conv_weight,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            a,
            b,
            a_log,
            dt_bias,
            gate,
            norm_weight,
            eps,
            sigmoid_gate,
            axes,
            past,
            present,
            layer,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(GatedDeltaArgs {
            qkv: qkv.read()?,
            conv_weight: conv_weight.read()?,
            key_heads: key_heads.integer()?,
            value_heads: value_heads.integer()?,
            key_dim: key_dim.integer()?,
            value_dim: value_dim.integer()?,
            a: a.read()?,
            b: b.read()?,
            a_log: a_log.read()?,
            dt_bias: dt_bias.read()?,
            gate: gate.read()?,
            norm_weight: norm_weight.read()?,
            eps: eps.float()?,
            sigmoid_gate: sigmoid_gate.integer::<u64>()? != 0,
            axes: axes.integer()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            out: out.write()?,
        })
    }
}
