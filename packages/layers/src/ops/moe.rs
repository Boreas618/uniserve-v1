//! Mixture-of-experts operators: the router's choice of experts ([`TopkSoftmax`]) and the
//! routed experts' products of the experts a rank holds ([`FusedMoe`]), over the rank's own rows
//! or over the rows an expert group dispatched to it (`collective::dispatch`).
//!
//! A routed block's weights are two stacks over the experts a rank holds, in the order of the
//! block's slots: `up_gate`, `[held, 2 · width, hidden]`, each expert's up rows then its gate
//! rows, and `down`, `[held, hidden, width]`. A route names its expert by slot: the router maps
//! each chosen expert to the slot the deployment's expert order puts it in, and a rank holds
//! the slots `first .. first + held`.

use hlse::checkpoint::{Layout, Rows, Tiles};
use hlse::kernel::{Arg, Op, listed};
use hlse::tensor::Tensor;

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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<TopkSoftmaxArgs<'a>> {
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

/// The router's choice of experts by sigmoid scores with a selection bias (DeepSeek-V3's
/// `noaux_tc` without expert groups, Ergo's `sigmoid_topk`), in FP32:
///
/// ```text
/// p       = sigmoid(scores)
/// chosen  = top-k of p + bias                 descending, equal keys in ascending expert order
/// weights = p[chosen] / (Σ p[chosen] + 1e-20) · scale     when `renormalize`, p[chosen] · scale otherwise
/// weights = f32(bf16(weights))                when `rounded`
/// ids     = slots[chosen]
/// ```
///
/// The bias chooses the experts and enters no weight. `scores` is `[tokens, experts]` (F32, BF16
/// or F16), `bias` `[experts]` F32, `slots` the `[experts]` U32 slot of each expert, `ids`
/// `[tokens, top]` U32 and `weights` `[tokens, top]` F32. `block` names the routed block, whose
/// expert load the kernel adds each live token's chosen experts into (`compute::expert_load`).
pub struct TopkSigmoid;

pub struct TopkSigmoidArgs<'a> {
    pub scores: &'a Tensor,
    pub bias: &'a Tensor,
    pub top: usize,
    pub renormalize: bool,
    pub scale: f32,
    pub rounded: bool,
    pub slots: &'a Tensor,
    pub block: &'a str,
    pub ids: &'a mut Tensor,
    pub weights: &'a mut Tensor,
}

impl Op for TopkSigmoid {
    const NAME: &'static str = "topk_sigmoid";
    type Args<'a> = TopkSigmoidArgs<'a>;

    fn arguments<'a>(arguments: &'a mut TopkSigmoidArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.scores),
            Arg::Read(arguments.bias),
            Arg::from(arguments.top),
            Arg::from(usize::from(arguments.renormalize)),
            Arg::from(arguments.scale),
            Arg::from(usize::from(arguments.rounded)),
            Arg::Read(arguments.slots),
            Arg::Text(arguments.block),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.weights),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<TopkSigmoidArgs<'a>> {
        let [
            scores,
            bias,
            top,
            renormalize,
            scale,
            rounded,
            slots,
            block,
            ids,
            weights,
        ] = listed(Self::NAME, arguments)?;
        Ok(TopkSigmoidArgs {
            scores: scores.read()?,
            bias: bias.read()?,
            top: top.integer()?,
            renormalize: renormalize.integer::<u64>()? != 0,
            scale: scale.float::<f32>()?,
            rounded: rounded.integer::<u64>()? != 0,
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
///
/// The BF16 products tile each stack's weight rows by 128 and contract whole blocks of 64
/// elements, so a stack holds whole tiles: an expert's width (the share of it a tensor split
/// leaves a rank) is padded with zeros to a multiple of 64 as the layouts arrange it, and the
/// stacks' `width` is the padded one. Its zero up and gate rows gate to `silu(0) · 0 = 0` and
/// its zero down columns multiply those zeros, so the padding adds nothing to any route.
pub struct FusedMoe;

impl FusedMoe {
    /// The layout the operator reads a BF16 block's `up_gate` stack in: trtllm-gen's
    /// `BlockMajorK` arrangement of a gated first product, whose kernels compute the products
    /// of every batch, each expert's `2 · width` rows padded to whole 128-row tiles (each half
    /// to a multiple of 64 rows, [`hlse::checkpoint::Padding`]).
    pub const UP_GATE: Layout =
        Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK).padded(128, 1);

    /// The layout the operator reads a BF16 block's `down` stack in, each row padded to whole
    /// blocks of 64 elements: the width [`Self::UP_GATE`]'s padding gives the gated rows.
    pub const DOWN: Layout =
        Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK).padded(1, 64);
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<FusedMoeArgs<'a>> {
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

/// Fused routed experts and sigmoid-gated shared expert:
///
/// ```text
/// ids, weights = topk_softmax(scores, top, renormalize, slots)
/// out[t]       = Σ_k weights[t, k] · down_e · act(gate_e · hidden[t]) ⊙ (up_e · hidden[t])
///              + sigmoid(router_gate[t]) · ((silu(shared_gate[t]) ⊙ shared_up[t]) · shared_downᵀ)
/// ```
///
/// Fuses the shared expert's down projection directly into the routed experts' output epilogue
/// (`routes_down_shared` on per-route steps and `combine_shared_expert` on tiled steps),
/// eliminating the separate combine / `shared_expert_add` kernel launch and output round-trip.
pub struct SparseExperts;

pub struct SparseExpertsArgs<'a> {
    pub hidden: &'a Tensor,
    pub scores: &'a Tensor,
    pub slots: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub down: &'a Tensor,
    pub shared_gate: &'a Tensor,
    pub shared_up: &'a Tensor,
    pub router_gate: &'a Tensor,
    pub shared_down: &'a Tensor,
    pub live: &'a Tensor,
    pub top: usize,
    pub renormalize: bool,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub block: &'a str,
    pub out: &'a mut Tensor,
}

impl Op for SparseExperts {
    const NAME: &'static str = "sparse_experts";
    type Args<'a> = SparseExpertsArgs<'a>;

    fn key(arguments: &SparseExpertsArgs<'_>) -> String {
        arguments.up_gate.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut SparseExpertsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.scores),
            Arg::Read(arguments.slots),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.down),
            Arg::Read(arguments.shared_gate),
            Arg::Read(arguments.shared_up),
            Arg::Read(arguments.router_gate),
            Arg::Read(arguments.shared_down),
            Arg::read_bound(arguments.live),
            Arg::from(arguments.top),
            Arg::from(usize::from(arguments.renormalize)),
            Arg::from(arguments.experts),
            Arg::from(arguments.first),
            Arg::from(arguments.activation),
            Arg::Text(arguments.block),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<SparseExpertsArgs<'a>> {
        let [
            hidden,
            scores,
            slots,
            up_gate,
            down,
            shared_gate,
            shared_up,
            router_gate,
            shared_down,
            live,
            top,
            renormalize,
            experts,
            first,
            activation,
            block,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SparseExpertsArgs {
            hidden: hidden.read()?,
            scores: scores.read()?,
            slots: slots.read()?,
            up_gate: up_gate.read()?,
            down: down.read()?,
            shared_gate: shared_gate.read()?,
            shared_up: shared_up.read()?,
            router_gate: router_gate.read()?,
            shared_down: shared_down.read()?,
            live: live.bound()?,
            top: top.integer()?,
            renormalize: renormalize.integer::<u64>()? != 0,
            experts: experts.integer()?,
            first: first.integer()?,
            activation: activation.integer()?,
            block: block.text()?,
            out: out.write()?,
        })
    }
}

/// [`SparseExperts`] over routes a router outside the operator already chose:
///
/// ```text
/// out[t] = Σ_k weights[t, k] · down_e · act(gate_e · hidden[t]) ⊙ (up_e · hidden[t])
///        + sigmoid(router_gate[t]) · ((silu(shared_gate[t]) ⊙ shared_up[t]) · shared_downᵀ)
/// ```
///
/// `ids` and `weights` are `[tokens, top]` as [`TopkSoftmax`] writes them: each route's slot
/// (U32) and weight (FP32). The operator reads them as data: a slot outside the held slots
/// `first .. first + held` adds nothing, whatever its value, so routes to slots another rank
/// holds, or of any other value, address nothing outside the step's tensors. `live` bounds the
/// rows the products route (`compute::live_rows`); the other operands are [`SparseExperts`]'.
pub struct RoutedExperts;

pub struct RoutedExpertsArgs<'a> {
    pub hidden: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub down: &'a Tensor,
    pub shared_gate: &'a Tensor,
    pub shared_up: &'a Tensor,
    pub router_gate: &'a Tensor,
    pub shared_down: &'a Tensor,
    pub live: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for RoutedExperts {
    const NAME: &'static str = "routed_experts";
    type Args<'a> = RoutedExpertsArgs<'a>;

    fn key(arguments: &RoutedExpertsArgs<'_>) -> String {
        arguments.up_gate.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut RoutedExpertsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.weights),
            Arg::Read(arguments.up_gate),
            Arg::Read(arguments.down),
            Arg::Read(arguments.shared_gate),
            Arg::Read(arguments.shared_up),
            Arg::Read(arguments.router_gate),
            Arg::Read(arguments.shared_down),
            Arg::read_bound(arguments.live),
            Arg::from(arguments.experts),
            Arg::from(arguments.first),
            Arg::from(arguments.activation),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<RoutedExpertsArgs<'a>> {
        let [
            hidden,
            ids,
            weights,
            up_gate,
            down,
            shared_gate,
            shared_up,
            router_gate,
            shared_down,
            live,
            experts,
            first,
            activation,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(RoutedExpertsArgs {
            hidden: hidden.read()?,
            ids: ids.read()?,
            weights: weights.read()?,
            up_gate: up_gate.read()?,
            down: down.read()?,
            shared_gate: shared_gate.read()?,
            shared_up: shared_up.read()?,
            router_gate: router_gate.read()?,
            shared_down: shared_down.read()?,
            live: live.bound()?,
            experts: experts.integer()?,
            first: first.integer()?,
            activation: activation.integer()?,
            out: out.write()?,
        })
    }
}

/// `target += sigmoid(router_gate) · ((silu(gate) · up) · weightᵀ)`.
///
/// Fuses a dense shared expert's gated activation, down projection, and sigmoid-gated
/// addition into the routed expert output in a single kernel launch.
pub struct SharedExpertAdd;

pub struct SharedExpertAddArgs<'a> {
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub router_gate: &'a Tensor,
    pub weight: &'a Tensor,
    pub target: &'a mut Tensor,
}

impl Op for SharedExpertAdd {
    const NAME: &'static str = "shared_expert_add";
    type Args<'a> = SharedExpertAddArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SharedExpertAddArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gate),
            Arg::Read(arguments.up),
            Arg::Read(arguments.router_gate),
            Arg::Read(arguments.weight),
            Arg::Write(arguments.target),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<SharedExpertAddArgs<'a>> {
        let [gate, up, router_gate, weight, target] = listed(Self::NAME, arguments)?;
        Ok(SharedExpertAddArgs {
            gate: gate.read()?,
            up: up.read()?,
            router_gate: router_gate.read()?,
            weight: weight.read()?,
            target: target.write()?,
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<SigmoidGatedAddArgs<'a>> {
        let [update, gate, target] = listed(Self::NAME, arguments)?;
        Ok(SigmoidGatedAddArgs {
            update: update.read()?,
            gate: gate.read()?,
            target: target.write()?,
        })
    }
}
