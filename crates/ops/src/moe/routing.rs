//! Expert routing: the router's softmax top-k, and the logical-to-physical expert map.
//!
//! # `topk_softmax`
//!
//! One warp routes one token: it takes the row's maximum, sums `expf(score − max)` over the warp by
//! xor butterflies, keeps the `top` largest probabilities in descending order with equal ones in
//! ascending expert order, and divides them by their sum clamped below by `FLT_EPSILON` when
//! [`TopkArgs::renormalize`] holds; an optional per-expert scale multiplies the result in FP32.
//! With a map, each route's id is written as the weight row the map names: the selection is over
//! logical ids, so which experts a token picks, and the order of equal scores, do not depend on
//! where the experts lie (`docs/admin.md`, Expert redistribution). The map is a launch value, a
//! null pointer without one, so a captured graph reads whatever the table at its address says.
//! The arithmetic and its order are those of PyTorch's warp softmax and row-sum composition.
//!
//! With an expert load ([`TopkArgs::load`]), each route of a live token adds one to its logical
//! expert's 64-bit counter, before the map: the counters hold the tokens each expert took, which
//! do not depend on where the experts lie. A token is live when its row lies below the `[1]` U32
//! live count ([`TopkArgs::live`]), or always without one, so a captured bucket's rows past its
//! batch count nothing. Both are launch values, so a graph captured with them adds into the
//! counters on every replay; counting adds no kernel and changes no module.
//!
//! The expert ids are exact: the descending-then-ascending order is part of the operator's rule,
//! not an implementation detail, so two correct implementations name the same experts in the same
//! slots. The weights are a scale of positive terms, rounded over the softmax's `experts` terms in
//! FP32.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one routing call.
#[derive(Clone, crate::Args)]
pub struct TopkArgs {
    /// `[tokens, experts]` router scores, unit stride on the expert axis.
    pub scores: Operand,
    /// `[experts]` per-expert scale multiplied into the weights, when the router has one.
    pub scale: Option<Operand>,
    /// `[tokens, top]` u32 expert ids, written.
    #[written]
    pub ids: Operand,
    /// `[tokens, top]` FP32 route weights, written.
    #[written]
    pub weights: Operand,
    /// `[experts]` u32 weight row of each logical expert, when the block's experts are not in
    /// logical order: `ids` then holds rows.
    pub map: Option<Operand>,
    /// `[1]` u32: the leading token rows the batch fills, whose routes the load counts; every
    /// row counts without it.
    pub live: Option<Operand>,
    /// `[experts]` i64 counters, by logical expert, to which each counted route adds one in
    /// place: execution's expert load of the block. Nothing is counted without it.
    #[written]
    pub load: Option<Operand>,
    /// Divide the selected probabilities by their sum.
    pub renormalize: bool,
}

/// The router's softmax top-k.
pub struct TopkSoftmax;

impl Operator for TopkSoftmax {
    const NAME: &'static str = proto::module::operator::TOPK_SOFTMAX;

    type Args<'a> = TopkArgs;
}
