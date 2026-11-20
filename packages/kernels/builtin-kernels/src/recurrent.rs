//! Recurrent token-mixer built-in kernels (`causal_conv1d`, `gated_delta_rule`).

use layers::ops::{CausalConv1d, CausalConv1dArgs, GatedDeltaRule, GatedDeltaRuleArgs};
use uniserve::kernel::Kernel;
use uniserve::{Error, Result, base, register};

struct BuiltinCausalConv1d;
impl Kernel<CausalConv1d> for BuiltinCausalConv1d {
    fn launch(&self, a: CausalConv1dArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "causal_conv1d",
            &[
                a.x.handle() as u64,
                a.weight.handle() as u64,
                u64::from(a.silu),
                a.dilation as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.out.handle() as u64,
            ],
        )?;
        if handled.is_empty() && base::device_kind() != "meta" {
            return Err(Error::new(
                "causal_conv1d requires an active recurrent step context",
            ));
        }
        Ok(())
    }
}

struct BuiltinGatedDeltaRule;
impl Kernel<GatedDeltaRule> for BuiltinGatedDeltaRule {
    fn launch(&self, a: GatedDeltaRuleArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "gated_delta_rule",
            &[
                a.query.handle() as u64,
                a.key.handle() as u64,
                a.value.handle() as u64,
                a.a.handle() as u64,
                a.b.handle() as u64,
                a.a_log.handle() as u64,
                a.dt_bias.handle() as u64,
                a.axes as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.out.handle() as u64,
            ],
        )?;
        if handled.is_empty() && base::device_kind() != "meta" {
            return Err(Error::new(
                "gated_delta_rule requires an active recurrent step context",
            ));
        }
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<CausalConv1d>("", BuiltinCausalConv1d);
    register::kernel::<GatedDeltaRule>("", BuiltinGatedDeltaRule);
}
