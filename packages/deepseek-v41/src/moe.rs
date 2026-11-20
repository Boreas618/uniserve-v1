//! The feed-forward block of every DeepSeek-V4.1 layer: 384 routed experts in FP4 and one
//! shared expert in E4M3 (the reference's `MoE`, `Gate` and `Expert`).
//!
//! ```text
//! scores       = sqrt(softplus(x · gateᵀ))                         FP32
//! ids          = top-6 of scores + bias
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
use crate::linear::{BlockScaled, quantize};

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: BlockScaled,
    /// `[experts]` FP32: each expert's bias in the choice of experts, not in their weights.
    bias: Tensor,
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
    /// The block at `weights` (`layers.<layer>.ffn`), at the rank `mesh` places.
    pub fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh) -> Result<Self> {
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
        let bias = gate.at("bias").tensor(Parallel::None)?;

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

        // The shared expert is sharded across the tensor-parallel group (column-parallel up/gate,
        // row-parallel down) so its partial sum adds locally to the routed partial before the
        // single all-reduce per layer.
        let shared = weights.at("shared_experts");
        let parts = split.parts as usize;
        if !intermediate.is_multiple_of(parts) || !(intermediate / 32).is_multiple_of(parts) {
            return Err(Error::new(format!(
                "shared expert intermediate {intermediate} over {parts} ranks"
            )));
        }
        let shared_rows = split.range(intermediate);
        let shared_scales = split.range(intermediate / 32);
        let shared_w_sel: [(usize, &[Range<usize>]); 1] = [(0, std::slice::from_ref(&shared_rows))];
        let shared_s_sel: [(usize, &[Range<usize>]); 1] =
            [(0, std::slice::from_ref(&shared_scales))];
        let shared_up_weight = Weights::concat(&[
            (shared.at("w1").at("weight"), shared_w_sel.as_slice()),
            (shared.at("w3").at("weight"), shared_w_sel.as_slice()),
        ])?;
        let shared_up_scale = Weights::concat(&[
            (shared.at("w1").at("scale"), shared_s_sel.as_slice()),
            (shared.at("w3").at("scale"), shared_s_sel.as_slice()),
        ])?;
        let row = match parts {
            1 => Parallel::None,
            _ => Parallel::Row(split),
        };

        Ok(Self {
            gate: BlockScaled::new(gate, Parallel::None)?,
            bias,
            up_gate,
            down,
            shared_up_gate: BlockScaled::from_parts(shared_up_weight, Some(shared_up_scale)),
            shared_down: BlockScaled::new(shared.at("w2"), row)?,
            held,
            top: config.num_experts_per_tok,
            scale: config.routed_scaling_factor,
            limit: config.swiglu_limit,
            reduces: split.parts > 1,
        })
    }

    /// The block over `x` `[tokens, hidden]` BF16: `[tokens, hidden]` BF16.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let tokens = x.len();
        let (top, held) = (self.top, self.held.len());

        let logits = self.gate.forward(x, DType::F32)?;
        let mut routes = Tensor::temporary(&[tokens, 2 * top], DType::I32);
        call::<Route>(RouteArgs {
            logits: &logits,
            bias: &self.bias,
            scale: self.scale,
            out: &mut routes,
        })?;
        drop(logits);

        // Quantize `x` once and share its E4M3 codes/scales between the routed and shared experts.
        let (x_codes, x_scales) = quantize(x)?;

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
        let mut h_codes = Tensor::temporary(&[grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[grouping.capacity, intermediate / 32], DType::U8);
        call::<ExpertUp>(ExpertUpArgs {
            codes: &x_codes,
            scales: &x_scales,
            aligned: &aligned,
            routes: &routes,
            up_gate: &self.up_gate.0,
            scale: &self.up_gate.1,
            limit: self.limit,
            h_codes: &mut h_codes,
            h_scales: &mut h_scales,
        })?;
        let mut products = Tensor::temporary(&[tokens * top, x.width()], DType::Bf16);
        call::<ExpertDown>(ExpertDownArgs {
            h_codes: &h_codes,
            h_scales: &h_scales,
            aligned: &aligned,
            down: &self.down.0,
            scale: &self.down.1,
            out: &mut products,
        })?;
        drop((h_codes, h_scales, aligned));

        let mut routed = Tensor::temporary(&[tokens, x.width()], DType::F32);
        call::<Combine>(CombineArgs {
            products: &products,
            routes: &routes,
            first: self.held.start,
            held,
            out: &mut routed,
        })?;
        drop((products, routes));

        // Add this rank's shared-expert partial locally to its routed partial in FP32, then
        // reduce once across the tensor-parallel group in FP32 before rounding to BF16.
        let shared = self.shared(&x_codes, &x_scales)?;
        drop((x_codes, x_scales));
        if self.reduces {
            let mut total = Tensor::temporary(&x.shape(), DType::F32);
            call::<AddRound>(AddRoundArgs {
                sum: &routed,
                x: &shared,
                out: &mut total,
            })?;
            drop((routed, shared));
            collective::all_reduce(Axis::Tensor, &mut total)?;
            total.to_dtype(DType::Bf16)
        } else {
            let mut out = x.like();
            call::<AddRound>(AddRoundArgs {
                sum: &routed,
                x: &shared,
                out: &mut out,
            })?;
            drop((routed, shared));
            Ok(out)
        }
    }

    /// This rank's share of the shared expert over pre-quantized `x`:
    /// `w2_local(silu(min(w1_local x, limit)) · clamp(w3_local x, ±limit))`, FP32.
    fn shared(&self, x_codes: &Tensor, x_scales: &Tensor) -> Result<Tensor> {
        let up_gate = self
            .shared_up_gate
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let mut h = Tensor::temporary(&[x_codes.len(), up_gate.width() / 2], DType::Bf16);

        call::<Swiglu>(SwigluArgs {
            x: &up_gate,
            limit: self.limit,
            out: &mut h,
        })?;
        drop(up_gate);
        self.shared_down.local(&h, 1, DType::F32)
    }
}
