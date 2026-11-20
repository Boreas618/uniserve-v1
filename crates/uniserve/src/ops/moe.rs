//! The operators of a mixture-of-experts block: the router's top-k, the sort of the routes by
//! expert, the two grouped products over the expert stacks and the weighted sum of each token's
//! routes, and the shared expert's gated addition.
//!
//! ```text
//! ids, weights = topk_softmax(router(x))           each token's experts and their weights
//! maps         = moe_sort(ids, weights)            the routes grouped by expert, in tiles
//! gated        = gather_gemm(x, up_gate, maps)     act(gate_e · x) · (up_e · x) per route
//! products     = route_gemm(gated, down, maps)     down_e · gated per route
//! out          = moe_unpermute(products, weights)  Σ_routes weight · product per token
//! ```
//!
//! Over an expert group whose ranks each hold a batch of their own, the sort, the products and
//! the sum run on the ranks that hold the routes' experts: [`ExpertExchange`] sends each route
//! there and takes each token's sum back.
//!
//! A route names the slot its expert is held in. Where each expert is held is the base's: the
//! base reads the block's expert order, writes each route as its slot, and counts the routes of
//! the block's live tokens into its expert load, by the block's name.

use super::core::Op;
use crate::ops::device::Arg;
use crate::tensor::Tensor;

/// Each token's `top` experts and their weights: the softmax of its router scores over the
/// experts, the largest `top` kept and, with `renormalize`, scaled to sum to one.
pub struct TopkSoftmax;

pub struct TopkSoftmaxArgs<'a> {
    /// `[tokens, experts]`: the router's scores.
    pub scores: &'a Tensor,
    pub top: usize,
    pub renormalize: bool,
    /// The block's name among the model's routed layers (`layers.<i>.mlp.experts`), by which
    /// the base keeps its expert order and counts its load; empty for a block outside the
    /// decoder stack, held in the checkpoint's order and counted nowhere.
    pub block: &'a str,
    /// `[tokens, top]` U32: the slot of each route's expert.
    pub ids: &'a mut Tensor,
    /// `[tokens, top]` FP32: each route's weight.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<TopkSoftmaxArgs<'a>> {
        let [scores, top, renormalize, block, ids, weights] =
            super::core::listed(Self::NAME, arguments)?;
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

/// The routes `ids` grouped by expert slot, in the tiles the grouped products read: the maps
/// from each permuted row to its route and back. Routes to the `experts` slots outside the
/// `held` slots from `first` on, which this rank holds, take no row.
pub struct MoeSort;

pub struct MoeSortArgs<'a> {
    /// `[tokens, top]` U32.
    pub ids: &'a Tensor,
    /// `[tokens, top]` FP32.
    pub weights: &'a Tensor,
    /// The slots of the block.
    pub experts: usize,
    /// The first slot this rank holds.
    pub first: usize,
    /// The slots this rank holds.
    pub held: usize,
    /// An unbound tensor the kernel binds: the maps, laid out as the sort's tiles need.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<MoeSortArgs<'a>> {
        let [ids, weights, experts, first, held, maps] =
            super::core::listed(Self::NAME, arguments)?;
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

/// The first product of the routed experts: for each permuted row of `maps`, of token `t` and
/// expert slot `e`, `act(gate_e · hidden[t]) · (up_e · hidden[t])`, accumulated in FP32 and
/// rounded once.
pub struct GatherGemm;

pub struct GatherGemmArgs<'a> {
    /// `[tokens, hidden]`.
    pub hidden: &'a Tensor,
    /// `[held, 2 · intermediate, hidden]`: each held expert's up rows, then its gate rows.
    pub up_gate: &'a Tensor,
    pub ids: &'a Tensor,
    pub maps: &'a Tensor,
    /// One of [`super::activation`].
    pub activation: usize,
    /// An unbound tensor the kernel binds: `[permuted rows, intermediate]`.
    pub out: &'a mut Tensor,
}

impl Op for GatherGemm {
    const NAME: &'static str = "gather_gemm";
    type Args<'a> = GatherGemmArgs<'a>;

    /// A stack's element type selects the kernel.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<GatherGemmArgs<'a>> {
        let [hidden, up_gate, ids, maps, activation, out] =
            super::core::listed(Self::NAME, arguments)?;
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

/// The second product of the routed experts: `down_e · gated[p]` for each permuted row `p`.
pub struct RouteGemm;

pub struct RouteGemmArgs<'a> {
    /// `[permuted rows, intermediate]`.
    pub gated: &'a Tensor,
    /// `[held, hidden, intermediate]`.
    pub down: &'a Tensor,
    pub ids: &'a Tensor,
    pub maps: &'a Tensor,
    /// An unbound tensor the kernel binds: `[permuted rows, hidden]`.
    pub out: &'a mut Tensor,
}

impl Op for RouteGemm {
    const NAME: &'static str = "route_gemm";
    type Args<'a> = RouteGemmArgs<'a>;

    /// A stack's element type selects the kernel.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<RouteGemmArgs<'a>> {
        let [gated, down, ids, maps, out] = super::core::listed(Self::NAME, arguments)?;
        Ok(RouteGemmArgs {
            gated: gated.read()?,
            down: down.read()?,
            ids: ids.read()?,
            maps: maps.read()?,
            out: out.output()?,
        })
    }
}

/// Each token's routes summed back: `out[t] = Σ_k weights[t, k] · products[row(t, k)]`, in FP32
/// and rounded once.
pub struct MoeUnpermute;

pub struct MoeUnpermuteArgs<'a> {
    /// `[permuted rows, hidden]`.
    pub products: &'a Tensor,
    pub maps: &'a Tensor,
    /// `[tokens, top]` FP32.
    pub weights: &'a Tensor,
    /// `[tokens, hidden]` in the products' type.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<MoeUnpermuteArgs<'a>> {
        let [products, maps, weights, out] = super::core::listed(Self::NAME, arguments)?;
        Ok(MoeUnpermuteArgs {
            products: products.read()?,
            maps: maps.read()?,
            weights: weights.read()?,
            out: out.write()?,
        })
    }
}

/// The routed experts of a block whose experts are split over an expert group of ranks that
/// each hold a batch of their own: each route of `hidden`'s tokens travels to the rank that
/// holds its expert, every rank runs its experts (`up_gate`, `down`, as [`GatherGemm`] and
/// [`RouteGemm`] read them) over the routes it received, and each token's weighted sum comes
/// back, `out` `[tokens, hidden]` in `hidden`'s type. The group is the base's: which ranks it
/// spans and the rows they exchange are execution's, and a module states the tensors alone.
pub struct ExpertExchange;

pub struct ExpertExchangeArgs<'a> {
    /// `[tokens, hidden]`.
    pub hidden: &'a Tensor,
    /// `[tokens, top]` U32: each route's slot, as [`TopkSoftmax`] wrote it.
    pub ids: &'a Tensor,
    /// `[tokens, top]` FP32.
    pub weights: &'a Tensor,
    /// `[held, 2 · intermediate, hidden]`: this rank's window of the experts.
    pub up_gate: &'a Tensor,
    /// `[held, hidden, intermediate]`.
    pub down: &'a Tensor,
    /// The router's experts, every rank's windows together.
    pub experts: usize,
    /// The activation of the gated product ([`activation`](crate::ops::activation)).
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<ExpertExchangeArgs<'a>> {
        let [
            hidden,
            ids,
            weights,
            up_gate,
            down,
            experts,
            activation,
            out,
        ] = super::core::listed(Self::NAME, arguments)?;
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

/// `target += sigmoid(gate) · update`, one gate logit a row: a shared expert's output added
/// into the routed block's.
pub struct SigmoidGatedAdd;

pub struct SigmoidGatedAddArgs<'a> {
    /// `[rows, width]`.
    pub update: &'a Tensor,
    /// `[rows, 1]`.
    pub gate: &'a Tensor,
    /// `[rows, width]`, added into in place.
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<SigmoidGatedAddArgs<'a>> {
        let [update, gate, target] = super::core::listed(Self::NAME, arguments)?;
        Ok(SigmoidGatedAddArgs {
            update: update.read()?,
            gate: gate.read()?,
            target: target.write()?,
        })
    }
}

/// The stacks of a routed block's experts that a rank holds, read from the checkpoint module
/// `list` that holds one module an expert (`<list>.<e>.<up>.weight` and so on for the up, gate
/// and down projections `projections` names), in the representation the checkpoint stores them
/// in and the grouped products read: for dense experts `up_gate`, `[held, 2 · width, hidden]`,
/// each expert's up rows before its gate rows, and `down`, `[held, hidden, width]`; for NVFP4
/// experts the calibrated packed stacks the base keeps with their scales, whose element type (U8)
/// keys the products' packed kernels, a block of each expert's width padded with zeros to the
/// width the packed products compute over, and laid out for the expert exchange's one launch
/// when the rank's mesh exchanges its routes.
///
/// The stacks hold the slots `first .. first + held` of the routed block `block`, each slot the
/// expert the deployment's order places there (`moe_config.expert_order`), the checkpoint's own
/// order for a block it does not name, and of each expert the columns `first_column ..
/// first_column + columns` of its intermediate width.
pub struct Experts;

pub struct ExpertsArgs<'a> {
    /// The checkpoint module holding the experts, `model.layers.3.mlp.experts`.
    pub list: &'a str,
    /// The up, gate and down projections' module names, written `"up_proj,gate_proj,down_proj"`.
    pub projections: &'a str,
    /// The block's experts.
    pub experts: usize,
    /// The routed block's name, which the deployment's order names its slots by (empty for a
    /// block outside the decoder stack, which keeps the checkpoint's order).
    pub block: &'a str,
    /// The first slot this rank holds, and how many it holds.
    pub first: usize,
    pub held: usize,
    /// The first column of each expert's intermediate width this rank holds, and how many.
    pub first_column: usize,
    pub columns: usize,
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
            Arg::Output(arguments.up_gate),
            Arg::Output(arguments.down),
        ]
    }
}
