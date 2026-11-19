//! The feed-forward block of every DeepSeek-V4 layer: 256 routed experts in FP4 and one shared
//! expert in E4M3 (the reference's `MoE`, `Gate` and `Expert`).
//!
//! ```text
//! scores       = sqrt(softplus(x · gateᵀ))                         FP32
//! ids          = tid2eid[token]  (a hashed layer)  |  top-6 of scores + bias
//! weights      = scores[ids] / Σ scores[ids] · 1.5
//! routed       = Σ_routes w2_e(weight · silu(min(w1_e x, 10)) · clamp(w3_e x, ±10))
//! out          = routed + shared(x)
//! ```
//!
//! Over a tensor-parallel group a rank holds a contiguous quarter of the experts whole, as the
//! reference does: every rank routes the same tokens, computes the routes to its experts, and
//! the group sums the ranks' shares in FP32 before the shared expert's output joins them.

use std::ops::Range;

use uniserve::checkpoint::Selection;
use uniserve::compute::collective;
use uniserve::prelude::*;

use crate::config::Config;
use crate::kernels::{
    AddRound, AddRoundArgs, Align, AlignArgs, Combine, CombineArgs, ExpertDown, ExpertDownArgs,
    ExpertUp, ExpertUpArgs, Grouping, Route, RouteArgs, Swiglu, SwigluArgs,
};
use crate::linear::BlockScaled;

/// How a layer chooses its tokens' experts.
enum Selector {
    /// By the token's id: `[vocabulary, top]` I32, each id's experts.
    Hashed(Tensor),
    /// By the scores plus each expert's bias, `[experts]` FP32.
    Scored(Tensor),
}

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: BlockScaled,
    selector: Selector,
    /// `[held, 2 · intermediate, hidden / 2]` U8: each held expert's FP4 `w1` rows, then its
    /// `w3` rows; `[held, 2 · intermediate, hidden / 32]` their scales.
    up_gate: (Tensor, Tensor),
    /// `[held, hidden, intermediate / 2]` U8 and `[held, hidden, intermediate / 32]`.
    down: (Tensor, Tensor),
    /// The shared expert's `[w1 | w3]` and `w2`, whole on every rank.
    shared_up_gate: BlockScaled,
    shared_down: BlockScaled,
    held: Range<usize>,
    top: usize,
    scale: f32,
    limit: f32,
    reduces: bool,
}

/// The stack of `name` (`w1`, `w2`, `w3` and their `scale`) over the experts `held` at
/// `experts`: one module an expert in the checkpoint, one tensor of `[held · rows, columns]`
/// here.
fn stack(
    experts: &Weights<'_>,
    held: &Range<usize>,
    names: &[&str],
    tensor: &str,
) -> Result<Tensor> {
    let whole: Selection<'_> = &[];
    let parts: Vec<(Weights<'_>, Selection<'_>)> = held
        .clone()
        .flat_map(|expert| {
            names
                .iter()
                .map(move |name| (experts.at(expert).at(name).at(tensor), whole))
        })
        .collect();

    Weights::concat(&parts)
}

impl Experts {
    /// The block at `weights` (`layers.<layer>.ffn`) of layer `layer`, at the rank `mesh`
    /// places.
    pub fn new(
        config: &Config,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        layer: usize,
    ) -> Result<Self> {
        let experts = config.n_routed_experts;
        let split = mesh.tensor;
        if !experts.is_multiple_of(split.parts as usize) || config.n_shared_experts != 1 {
            return Err(Error::new(format!(
                "{experts} experts over {} ranks, {} shared",
                split.parts, config.n_shared_experts
            )));
        }
        let held = split.range(experts);
        let hidden = config.hidden_size;
        let intermediate = config.moe_intermediate_size;
        let count = held.len();

        let gate = weights.at("gate");
        let selector = match layer < config.num_hash_layers {
            true => Selector::Hashed(gate.at("tid2eid").tensor(Parallel::None)?),
            false => Selector::Scored(gate.at("bias").tensor(Parallel::None)?),
        };

        let routed = weights.at("experts");
        let up_gate = (
            stack(&routed, &held, &["w1", "w3"], "weight")?.reshape(&[
                count,
                2 * intermediate,
                hidden / 2,
            ])?,
            stack(&routed, &held, &["w1", "w3"], "scale")?.reshape(&[
                count,
                2 * intermediate,
                hidden / 32,
            ])?,
        );
        let down = (
            stack(&routed, &held, &["w2"], "weight")?.reshape(&[
                count,
                hidden,
                intermediate / 2,
            ])?,
            stack(&routed, &held, &["w2"], "scale")?.reshape(&[
                count,
                hidden,
                intermediate / 32,
            ])?,
        );

        // The shared expert's two first maps as one product.
        let shared = weights.at("shared_experts");
        let whole: Selection<'_> = &[];
        let joined = |tensor: &str| {
            Weights::concat(&[
                (shared.at("w1").at(tensor), whole),
                (shared.at("w3").at(tensor), whole),
            ])
        };

        Ok(Self {
            gate: BlockScaled::new(gate, Parallel::None)?,
            selector,
            up_gate,
            down,
            shared_up_gate: BlockScaled::from_parts(joined("weight")?, Some(joined("scale")?)),
            shared_down: BlockScaled::new(shared.at("w2"), Parallel::None)?,
            held,
            top: config.num_experts_per_tok,
            scale: config.routed_scaling_factor,
            limit: config.swiglu_limit,
            reduces: split.parts > 1,
        })
    }

    /// The block over `x` `[tokens, hidden]` BF16, whose tokens are `ids`: `[tokens, hidden]`
    /// BF16.
    pub fn forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let tokens = x.len();
        let (top, held) = (self.top, self.held.len());

        let logits = self.gate.forward(x, DType::F32)?;
        let mut routes = Tensor::temporary(&[tokens, 2 * top], DType::I32);
        let (bias, table, hashed) = match &self.selector {
            Selector::Hashed(table) => (&logits, table, 1),
            Selector::Scored(bias) => (bias, &logits, 0),
        };
        call::<Route>(RouteArgs {
            logits: &logits,
            bias,
            table,
            ids,
            scale: self.scale,
            hashed,
            out: &mut routes,
        })?;
        drop(logits);

        // The routes to this rank's experts, grouped by expert in whole tiles.
        let grouping = Grouping::new(tokens * top, held);
        let mut aligned = Tensor::temporary(&[grouping.elements()], DType::I32);
        call::<Align>(AlignArgs {
            routes: &routes,
            first: self.held.start,
            held,
            out: &mut aligned,
        })?;

        let intermediate = self.down.0.width() * 2;
        let mut h = Tensor::temporary(&[grouping.capacity, intermediate], DType::Bf16);
        call::<ExpertUp>(ExpertUpArgs {
            x,
            aligned: &aligned,
            routes: &routes,
            up_gate: &self.up_gate.0,
            scale: &self.up_gate.1,
            limit: self.limit,
            out: &mut h,
        })?;
        let mut products = Tensor::temporary(&[tokens * top, x.width()], DType::Bf16);
        call::<ExpertDown>(ExpertDownArgs {
            h: &h,
            aligned: &aligned,
            down: &self.down.0,
            scale: &self.down.1,
            out: &mut products,
        })?;
        drop((h, aligned));

        let mut routed = Tensor::temporary(&[tokens, x.width()], DType::F32);
        call::<Combine>(CombineArgs {
            products: &products,
            routes: &routes,
            first: self.held.start,
            held,
            out: &mut routed,
        })?;
        drop((products, routes));
        if self.reduces {
            collective::all_reduce(&mut routed)?;
        }

        let shared = self.shared(x)?;
        let mut out = x.like();
        call::<AddRound>(AddRoundArgs {
            sum: &routed,
            x: &shared,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// The shared expert over `x`: `w2(silu(min(w1 x, limit)) · clamp(w3 x, ±limit))`, BF16.
    fn shared(&self, x: &Tensor) -> Result<Tensor> {
        let up_gate = self.shared_up_gate.forward(x, DType::Bf16)?;
        let mut h = Tensor::temporary(&[x.len(), up_gate.width() / 2], DType::Bf16);

        call::<Swiglu>(SwigluArgs {
            x: &up_gate,
            limit: self.limit,
            out: &mut h,
        })?;
        drop(up_gate);
        self.shared_down.forward(&h, DType::Bf16)
    }
}
