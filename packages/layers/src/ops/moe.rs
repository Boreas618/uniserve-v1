//! Mixture-of-experts operators: the router's choice of experts ([`TopkSoftmax`]) and the
//! routed experts' products of the experts a rank holds ([`FusedMoe`]), over the rank's own rows
//! or over the rows an expert group dispatched to it (`collective::dispatch`).
//!
//! A routed block's weights are two stacks over the experts a rank holds, in the order of the
//! block's slots: `up_gate`, `[held, 2 · width, hidden]`, each expert's up rows then its gate
//! rows, and `down`, `[held, hidden, width]`. A route names its expert by slot: the router maps
//! each chosen expert to the slot the deployment's expert order puts it in, and a rank holds
//! the slots `first .. first + held`.

use uniserve::checkpoint::{Layout, Rows, Tiles};
use uniserve::kernel::{Arg, Op, listed};
use uniserve::tensor::Tensor;

/// Each token's `top` experts and their weights, by slot:
///
/// ```text
/// p       = softmax(scores)                    over the experts, in FP32
/// chosen  = the top largest p, descending; equal ones in ascending expert order
/// weights = p[chosen] / Σ p[chosen]            when `renormalize`
/// ids     = slots[chosen]
/// ```
///
/// `scores` is `[tokens, experts]`, `slots` the `[experts]` U32 slot of each expert, `ids`
/// `[tokens, top]` U32 and `weights` `[tokens, top]` FP32. `block` names the routed block, whose
/// expert load the kernel adds each live token's chosen experts into (`compute::expert_load`).
pub struct TopkSoftmax;

pub struct TopkSoftmaxArgs<'a> {
    pub scores: &'a Tensor,
    pub top: usize,
    pub renormalize: bool,
    pub slots: &'a Tensor,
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
            Arg::from(arguments.top),
            Arg::from(usize::from(arguments.renormalize)),
            Arg::Read(arguments.slots),
            Arg::Text(arguments.block),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.weights),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<TopkSoftmaxArgs<'a>> {
        let [scores, top, renormalize, slots, block, ids, weights] = listed(Self::NAME, arguments)?;
        Ok(TopkSoftmaxArgs {
            scores: scores.read()?,
            top: top.integer()?,
            renormalize: renormalize.integer::<u64>()? != 0,
            slots: slots.read()?,
            block: block.text()?,
            ids: ids.write()?,
            weights: weights.write()?,
        })
    }
}

/// The routed experts' sum of each token over the experts this rank holds (vLLM's and
/// FlashInfer's fused MoE):
///
/// ```text
/// out[t] = Σ_k  weights[t, k] · down_e · act(gate_e · hidden[t]) ⊙ (up_e · hidden[t]),
///          e = ids[t, k] − first, over the routes whose slot this rank holds
/// ```
///
/// `hidden` is `[tokens, hidden]`; `up_gate` and `down` the held experts' stacks (module
/// documentation) in the layout the kernel package reads them in, which the layer loads them in
/// (`checkpoint::Layout`); `ids` and `weights` the `[tokens, top]` slots and weights of each
/// row's routes; `live` the `[1]` U32 count of the leading rows that hold a token, unbound when
/// every row does: the step's (`compute::live_rows`) for the rank's own rows, the dispatch's
/// (`collective::Dispatched::live`) for the rows an expert group sent it. A kernel may skip the
/// rows after it, whose outputs are never read. `experts` is the block's slots, `first` the
/// first slot the stacks hold; `activation` the gate's ([`super::activation`]).
/// `out` is `[tokens, hidden]`, written whole: a route whose slot this rank does not hold adds
/// nothing, and a token none of whose routes it holds gets zeros.
pub struct FusedMoe;

impl FusedMoe {
    /// The layout the operator reads a BF16 block's `up_gate` stack in: trtllm-gen's
    /// `BlockMajorK` arrangement of a gated first product, whose kernels compute the products
    /// of every batch.
    pub const UP_GATE: Layout = Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK);

    /// The layout the operator reads a BF16 block's `down` stack in.
    pub const DOWN: Layout = Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK);
}

pub struct FusedMoeArgs<'a> {
    pub hidden: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub down: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub live: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for FusedMoe {
    const NAME: &'static str = "fused_moe";
    type Args<'a> = FusedMoeArgs<'a>;

    fn key(arguments: &FusedMoeArgs<'_>) -> String {
        arguments.up_gate.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut FusedMoeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.down),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.weights),
            Arg::read_bound(arguments.live),
            Arg::from(arguments.experts),
            Arg::from(arguments.first),
            Arg::from(arguments.activation),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<FusedMoeArgs<'a>> {
        let [
            hidden,
            up_gate,
            down,
            ids,
            weights,
            live,
            experts,
            first,
            activation,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(FusedMoeArgs {
            hidden: hidden.read()?,
            up_gate: up_gate.read()?,
            down: down.read()?,
            ids: ids.read()?,
            weights: weights.read()?,
            live: live.bound()?,
            experts: experts.integer()?,
            first: first.integer()?,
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
