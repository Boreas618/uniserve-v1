//! Mixture-of-experts operators.

use uniserve::kernel::{Arg, Op, listed};
use uniserve::tensor::Tensor;

/// Each token's `top` experts and weights.
pub struct TopkSoftmax;

pub struct TopkSoftmaxArgs<'a> {
    pub scores: &'a Tensor,
    pub top: usize,
    pub renormalize: bool,
    pub block: &'a str,
    pub ids: &'a mut Tensor,
    pub weights: &'a mut Tensor,
}

impl Op for TopkSoftmax {
    const NAME: &'static str = "topk_softmax";
    type Args<'a> = TopkSoftmaxArgs<'a>;

    fn arguments<'a>(arguments: &'a mut TopkSoftmaxArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.scores),
            Arg::Integer(arguments.top),
            Arg::Integer(usize::from(arguments.renormalize)),
            Arg::Text(arguments.block),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.weights),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<TopkSoftmaxArgs<'a>> {
        let [scores, top, renormalize, block, ids, weights] = listed(Self::NAME, arguments)?;
        Ok(TopkSoftmaxArgs {
            scores: scores.read()?,
            top: top.integer()?,
            renormalize: renormalize.integer()? != 0,
            block: block.text()?,
            ids: ids.write()?,
            weights: weights.write()?,
        })
    }
}

/// Groups token routes by expert slot in tiles.
pub struct MoeSort;

pub struct MoeSortArgs<'a> {
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub held: usize,
    pub maps: &'a mut Tensor,
}

impl Op for MoeSort {
    const NAME: &'static str = "moe_sort";
    type Args<'a> = MoeSortArgs<'a>;

    fn arguments<'a>(arguments: &'a mut MoeSortArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.ids),
            Arg::Read(arguments.weights),
            Arg::Integer(arguments.experts),
            Arg::Integer(arguments.first),
            Arg::Integer(arguments.held),
            Arg::Output(arguments.maps),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<MoeSortArgs<'a>> {
        let [ids, weights, experts, first, held, maps] = listed(Self::NAME, arguments)?;
        Ok(MoeSortArgs {
            ids: ids.read()?,
            weights: weights.read()?,
            experts: experts.integer()?,
            first: first.integer()?,
            held: held.integer()?,
            maps: maps.output()?,
        })
    }
}

/// First grouped product of routed experts: `act(gate_e · hidden) · (up_e · hidden)`.
pub struct GatherGemm;

pub struct GatherGemmArgs<'a> {
    pub hidden: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub ids: &'a Tensor,
    pub maps: &'a Tensor,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for GatherGemm {
    const NAME: &'static str = "gather_gemm";
    type Args<'a> = GatherGemmArgs<'a>;

    fn key(arguments: &GatherGemmArgs<'_>) -> String {
        arguments.up_gate.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut GatherGemmArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.maps),
            Arg::Integer(arguments.activation),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<GatherGemmArgs<'a>> {
        let [hidden, up_gate, ids, maps, activation, out] = listed(Self::NAME, arguments)?;
        Ok(GatherGemmArgs {
            hidden: hidden.read()?,
            up_gate: up_gate.read()?,
            ids: ids.read()?,
            maps: maps.read()?,
            activation: activation.integer()?,
            out: out.output()?,
        })
    }
}

/// Second grouped product of routed experts: `down_e · gated`.
pub struct RouteGemm;

pub struct RouteGemmArgs<'a> {
    pub gated: &'a Tensor,
    pub down: &'a Tensor,
    pub ids: &'a Tensor,
    pub maps: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for RouteGemm {
    const NAME: &'static str = "route_gemm";
    type Args<'a> = RouteGemmArgs<'a>;

    fn key(arguments: &RouteGemmArgs<'_>) -> String {
        arguments.down.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut RouteGemmArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gated),
            Arg::Read(arguments.down),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.maps),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<RouteGemmArgs<'a>> {
        let [gated, down, ids, maps, out] = listed(Self::NAME, arguments)?;
        Ok(RouteGemmArgs {
            gated: gated.read()?,
            down: down.read()?,
            ids: ids.read()?,
            maps: maps.read()?,
            out: out.output()?,
        })
    }
}

/// Weighted sum of routed expert outputs per token.
pub struct MoeUnpermute;

pub struct MoeUnpermuteArgs<'a> {
    pub products: &'a Tensor,
    pub maps: &'a Tensor,
    pub weights: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for MoeUnpermute {
    const NAME: &'static str = "moe_unpermute";
    type Args<'a> = MoeUnpermuteArgs<'a>;

    fn arguments<'a>(arguments: &'a mut MoeUnpermuteArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.products),
            Arg::Read(arguments.maps),
            Arg::Read(arguments.weights),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<MoeUnpermuteArgs<'a>> {
        let [products, maps, weights, out] = listed(Self::NAME, arguments)?;
        Ok(MoeUnpermuteArgs {
            products: products.read()?,
            maps: maps.read()?,
            weights: weights.read()?,
            out: out.write()?,
        })
    }
}

/// Routed experts exchanged across an expert-parallel group.
pub struct ExpertExchange;

pub struct ExpertExchangeArgs<'a> {
    pub hidden: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub down: &'a Tensor,
    pub experts: usize,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for ExpertExchange {
    const NAME: &'static str = "expert_exchange";
    type Args<'a> = ExpertExchangeArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ExpertExchangeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.weights),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.down),
            Arg::Integer(arguments.experts),
            Arg::Integer(arguments.activation),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<ExpertExchangeArgs<'a>> {
        let [
            hidden,
            ids,
            weights,
            up_gate,
            down,
            experts,
            activation,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(ExpertExchangeArgs {
            hidden: hidden.read()?,
            ids: ids.read()?,
            weights: weights.read()?,
            up_gate: up_gate.read()?,
            down: down.read()?,
            experts: experts.integer()?,
            activation: activation.integer()?,
            out: out.write()?,
        })
    }
}

/// `target += sigmoid(gate) · update`.
pub struct SigmoidGatedAdd;

pub struct SigmoidGatedAddArgs<'a> {
    pub update: &'a Tensor,
    pub gate: &'a Tensor,
    pub target: &'a mut Tensor,
}

impl Op for SigmoidGatedAdd {
    const NAME: &'static str = "sigmoid_gated_add";
    type Args<'a> = SigmoidGatedAddArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SigmoidGatedAddArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.update),
            Arg::Read(arguments.gate),
            Arg::Write(arguments.target),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<SigmoidGatedAddArgs<'a>> {
        let [update, gate, target] = listed(Self::NAME, arguments)?;
        Ok(SigmoidGatedAddArgs {
            update: update.read()?,
            gate: gate.read()?,
            target: target.write()?,
        })
    }
}

/// Stacked expert weight loader for per-expert checkpoint layouts (`load/<format>/...`).
pub struct Experts;

pub struct ExpertsArgs<'a> {
    pub list: &'a str,
    pub projections: &'a str,
    pub experts: usize,
    pub block: &'a str,
    pub first: usize,
    pub held: usize,
    pub first_column: usize,
    pub columns: usize,
    pub hidden: usize,
    pub dtype: usize,
    pub up_gate: &'a mut Tensor,
    pub down: &'a mut Tensor,
}

impl Op for Experts {
    const NAME: &'static str = "experts";
    type Args<'a> = ExpertsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ExpertsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Text(arguments.list),
            Arg::Text(arguments.projections),
            Arg::Integer(arguments.experts),
            Arg::Text(arguments.block),
            Arg::Integer(arguments.first),
            Arg::Integer(arguments.held),
            Arg::Integer(arguments.first_column),
            Arg::Integer(arguments.columns),
            Arg::Integer(arguments.hidden),
            Arg::Integer(arguments.dtype),
            Arg::Output(arguments.up_gate),
            Arg::Output(arguments.down),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<ExpertsArgs<'a>> {
        let [
            list,
            projections,
            experts,
            block,
            first,
            held,
            first_column,
            columns,
            hidden,
            dtype,
            up_gate,
            down,
        ] = listed(Self::NAME, arguments)?;
        Ok(ExpertsArgs {
            list: list.text()?,
            projections: projections.text()?,
            experts: experts.integer()?,
            block: block.text()?,
            first: first.integer()?,
            held: held.integer()?,
            first_column: first_column.integer()?,
            columns: columns.integer()?,
            hidden: hidden.integer()?,
            dtype: dtype.integer()?,
            up_gate: up_gate.output()?,
            down: down.output()?,
        })
    }
}

/// Fused small-batch BF16 MoE (FC1 + SiLU + FC2 + weighted top-k reduction) bypassing sort/padding.
pub struct SmallMoe;

pub struct SmallMoeArgs<'a> {
    pub hidden: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub down: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub first: usize,
    pub held: usize,
    pub out: &'a mut Tensor,
}

impl Op for SmallMoe {
    const NAME: &'static str = "small_moe";
    type Args<'a> = SmallMoeArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SmallMoeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.down),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.weights),
            Arg::Integer(arguments.first),
            Arg::Integer(arguments.held),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<SmallMoeArgs<'a>> {
        let [hidden, up_gate, down, ids, weights, first, held, out] =
            listed(Self::NAME, arguments)?;
        Ok(SmallMoeArgs {
            hidden: hidden.read()?,
            up_gate: up_gate.read()?,
            down: down.read()?,
            ids: ids.read()?,
            weights: weights.read()?,
            first: first.integer()?,
            held: held.integer()?,
            out: out.write()?,
        })
    }
}
