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
            Arg::Integer(usize::from(arguments.silu)),
            Arg::Integer(arguments.dilation),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<CausalConv1dArgs<'a>> {
        let [x, weight, silu, dilation, past, present, layer, out] = listed(Self::NAME, arguments)?;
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
            Arg::Integer(arguments.axes),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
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
