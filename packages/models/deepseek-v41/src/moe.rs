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
//! Over a tensor-parallel group whose per-rank intermediate width is a multiple of 64 (TP2
//! `1152`, TP4 `576`), every rank holds all experts sliced along the intermediate dimension
//! (column-parallel `w1`/`w3`, row-parallel `w2`). Every rank therefore executes identical work
//! on every layer — eliminating cross-rank MoE straggler skew before the single `all_reduce`.
//! When intermediate-sharding is not aligned, ranks fall back to contiguous expert sharding.

use std::cell::RefCell;
use std::ops::Range;

use layers::prelude::*;
use evoserve::checkpoint::Selection;

use crate::config::Config;
use crate::kernels::{
    Align, AlignArgs, AlignPacked, AlignPackedArgs, Combine, CombineArgs, ExpertDown,
    ExpertDownArgs, ExpertDownPacked, ExpertDownPackedArgs, ExpertUp, ExpertUpArgs, ExpertUpPacked,
    ExpertUpPackedArgs, Grouping, Route, RouteArgs, SharedDownCombine, SharedDownCombineArgs,
    SharedUpSwigluQuant, SharedUpSwigluQuantArgs, SwigluQuant, SwigluQuantArgs, supports_sm100_moe,
};
use crate::linear::BlockScaled;

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: BlockScaled,
    /// `[experts]` FP32: each expert's bias in the choice of experts, not in their weights.
    bias: Tensor,
    /// `[held, 2 · inter_local, hidden / 2]` U8: each held expert's FP4 `w1` rows, then its
    /// `w3` rows; `[held, 2 · inter_local, hidden / 32]` their scales.
    up_gate: (Tensor, Tensor),
    /// `[held, hidden, inter_local / 2]` U8 and `[held, hidden, inter_local / 32]`.
    down: (Tensor, Tensor),
    /// Persistent writable model tables holding pre-packed `tcgen05` `32x128b` UE8M0 scales
    /// `(up_gate_packed, down_packed, init_state)` initialized once inside `AlignPacked`.
    packed_scales: Option<RefCell<(Tensor, Tensor, Tensor)>>,
    /// The shared expert's `[w1 | w3]` and `w2`, sharded identically to the routed experts.
    shared_up_gate: BlockScaled,
    shared_down: BlockScaled,
    held: Range<usize>,
    /// Whether this rank holds all `experts` (TP intermediate-sharding or TP=1).
    all_local: bool,
    top: usize,
    scale: f32,
    limit: f32,
    reduces: bool,
}

/// Stacks `names` (`w1`, `w2`, `w3` and their `scale`) over `held` experts with per-tensor slice
/// `selection` into one tensor of `shape`.
fn stack_selected(
    experts: &Weights<'_>,
    held: &Range<usize>,
    names: &[&str],
    tensor: &str,
    selection: Selection<'_>,
    shape: &[usize],
) -> Result<Tensor> {
    let parts: Vec<(Weights<'_>, Selection<'_>)> = held
        .clone()
        .flat_map(|expert| {
            names
                .iter()
                .map(move |name| (experts.at(expert).at(name).at(tensor), selection))
        })
        .collect();

    Weights::concat(shape, &parts)
}

impl Experts {
    /// The block at `weights` (`layers.<layer>.ffn`), at the rank `mesh` places.
    pub fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh) -> Result<Self> {
        Self::new_with(
            config,
            weights,
            mesh,
            config.n_routed_experts,
            config.num_experts_per_tok,
        )
    }

    /// An MoE block with explicit routed expert count `experts` and top-k `top` (shared between
    /// the 384/6 target layers and the 128/3 DSpark draft layers).
    pub fn new_with(
        config: &Config,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        experts: usize,
        top: usize,
    ) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        let hidden = config.hidden_size;
        let intermediate = config.moe_intermediate_size;
        if config.n_shared_experts != 1 {
            return Err(Error::new(format!(
                "{experts} experts over {parts} ranks, {} shared",
                config.n_shared_experts
            )));
        }

        // Prefer TP intermediate-sharding whenever each rank's intermediate slice is a multiple of
        // 64 (TP2: 1152, TP4: 576): every rank holds all experts and processes the exact same
        // routed tokens, eliminating cross-rank straggler skew inside `all_reduce`.
        let tp_intermediate = parts > 1
            && intermediate.is_multiple_of(parts)
            && (intermediate / parts).is_multiple_of(64);
        if !tp_intermediate && !experts.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "{experts} experts over {parts} ranks, {} shared",
                config.n_shared_experts
            )));
        }

        let (held, inter_local, all_local) = if tp_intermediate {
            (0..experts, intermediate / parts, true)
        } else {
            (split.range(experts), intermediate, parts == 1)
        };
        let count = held.len();

        let gate = weights.at("gate");
        let bias = gate
            .with_dtype(DType::F32)
            .at("bias")
            .tensor(&[experts], Parallel::None)?;

        let routed = weights.with_dtype(DType::U8).at("experts");
        let (up_gate, down) = if tp_intermediate {
            let row_slice = split.range(intermediate);
            let col_w_slice = split.range(intermediate / 2);
            let col_s_slice = split.range(intermediate / 32);
            let row_sel: [(usize, &[Range<usize>]); 1] = [(0, std::slice::from_ref(&row_slice))];
            let col_w_sel: [(usize, &[Range<usize>]); 1] =
                [(1, std::slice::from_ref(&col_w_slice))];
            let col_s_sel: [(usize, &[Range<usize>]); 1] =
                [(1, std::slice::from_ref(&col_s_slice))];
            (
                (
                    stack_selected(
                        &routed,
                        &held,
                        &["w1", "w3"],
                        "weight",
                        row_sel.as_slice(),
                        &[count * 2 * inter_local, hidden / 2],
                    )?
                    .reshape(&[count, 2 * inter_local, hidden / 2])?,
                    stack_selected(
                        &routed,
                        &held,
                        &["w1", "w3"],
                        "scale",
                        row_sel.as_slice(),
                        &[count * 2 * inter_local, hidden / 32],
                    )?
                    .reshape(&[count, 2 * inter_local, hidden / 32])?,
                ),
                (
                    stack_selected(
                        &routed,
                        &held,
                        &["w2"],
                        "weight",
                        col_w_sel.as_slice(),
                        &[count * hidden, inter_local / 2],
                    )?
                    .reshape(&[count, hidden, inter_local / 2])?,
                    stack_selected(
                        &routed,
                        &held,
                        &["w2"],
                        "scale",
                        col_s_sel.as_slice(),
                        &[count * hidden, inter_local / 32],
                    )?
                    .reshape(&[count, hidden, inter_local / 32])?,
                ),
            )
        } else {
            let whole: Selection<'_> = &[];
            (
                (
                    stack_selected(
                        &routed,
                        &held,
                        &["w1", "w3"],
                        "weight",
                        whole,
                        &[count * 2 * inter_local, hidden / 2],
                    )?
                    .reshape(&[count, 2 * inter_local, hidden / 2])?,
                    stack_selected(
                        &routed,
                        &held,
                        &["w1", "w3"],
                        "scale",
                        whole,
                        &[count * 2 * inter_local, hidden / 32],
                    )?
                    .reshape(&[count, 2 * inter_local, hidden / 32])?,
                ),
                (
                    stack_selected(
                        &routed,
                        &held,
                        &["w2"],
                        "weight",
                        whole,
                        &[count * hidden, inter_local / 2],
                    )?
                    .reshape(&[count, hidden, inter_local / 2])?,
                    stack_selected(
                        &routed,
                        &held,
                        &["w2"],
                        "scale",
                        whole,
                        &[count * hidden, inter_local / 32],
                    )?
                    .reshape(&[count, hidden, inter_local / 32])?,
                ),
            )
        };

        // The shared expert is sharded across the tensor-parallel group (column-parallel up/gate,
        // row-parallel down) so its partial sum adds locally to the routed partial before the
        // single all-reduce per layer.
        let shared = weights.at("shared_experts");
        let shared_fp8 = shared.with_dtype(DType::Fp8);
        let shared_u8 = shared.with_dtype(DType::U8);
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
        let shared_up_weight = Weights::concat(
            &[2 * shared_rows.len(), hidden],
            &[
                (shared_fp8.at("w1").at("weight"), shared_w_sel.as_slice()),
                (shared_fp8.at("w3").at("weight"), shared_w_sel.as_slice()),
            ],
        )?;
        let shared_up_scale = Weights::concat(
            &[2 * shared_scales.len(), hidden / 32],
            &[
                (shared_u8.at("w1").at("scale"), shared_s_sel.as_slice()),
                (shared_u8.at("w3").at("scale"), shared_s_sel.as_slice()),
            ],
        )?;
        let row = match parts {
            1 => Parallel::None,
            _ => Parallel::Row(split),
        };

        // Persistent 1D-TMA-packed UE8M0 scale tables initialized once inside `AlignPacked`:
        //   - up_pack: `[held, 2*(inter/128) + has_half, hidden/128, 512]`
        //   - dn_pack: `[held, hidden/128, ceil(inter/128), 512]`
        let packed_scales = if supports_sm100_moe(count, hidden, inter_local, 16) {
            let up_pack_tiles = 2 * (inter_local / 128) + usize::from(inter_local % 128 != 0);
            let dn_pack_slabs = (inter_local / 32).div_ceil(4);
            Some(RefCell::new((
                up_gate
                    .1
                    .zeros_on(&[count, up_pack_tiles, hidden / 128, 512], DType::U8)?,
                down.1
                    .zeros_on(&[count, hidden / 128, dn_pack_slabs, 512], DType::U8)?,
                bias.zeros_on(&[1], DType::I32)?,
            )))
        } else {
            None
        };

        Ok(Self {
            gate: BlockScaled::new(gate, hidden, experts, Parallel::None)?,
            bias,
            up_gate,
            down,
            packed_scales,
            shared_up_gate: BlockScaled::from_parts(shared_up_weight, Some(shared_up_scale))?,
            shared_down: BlockScaled::new(shared_fp8.at("w2"), intermediate, hidden, row)?,
            held,
            all_local,
            top,
            scale: config.routed_scaling_factor,
            limit: config.swiglu_limit,
            reduces: split.parts > 1,
        })
    }

    /// The block over BF16 `x` `[tokens, hidden]` and its pre-quantized MXFP8 `(x_codes, x_scales)`.
    pub fn forward_quantized(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
    ) -> Result<Tensor> {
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

        // The routes to this rank's experts, grouped by expert in whole tiles.
        let grouping = Grouping::new(tokens * top, held);
        let mut aligned = Tensor::temporary(&[grouping.elements()], DType::I32);

        let intermediate = self.down.0.width() * 2;
        let mut h_codes = Tensor::temporary(&[grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[grouping.capacity, intermediate / 32], DType::U8);
        let mut products = Tensor::temporary(&[tokens * top, x.width()], DType::Bf16);
        if let Some(packed) = &self.packed_scales {
            let mut packed = packed.borrow_mut();
            let (up_packed, down_packed, state) = &mut *packed;
            call::<AlignPacked>(AlignPackedArgs {
                routes: &routes,
                first: self.held.start,
                held,
                up_scale: &self.up_gate.1,
                down_scale: &self.down.1,
                up_packed,
                down_packed,
                state,
                out: &mut aligned,
            })?;
            call::<ExpertUpPacked>(ExpertUpPackedArgs {
                codes: x_codes,
                scales: x_scales,
                aligned: &aligned,
                routes: &routes,
                up_gate: &self.up_gate.0,
                scale: up_packed,
                limit: self.limit,
                h_codes: &mut h_codes,
                h_scales: &mut h_scales,
            })?;
            call::<ExpertDownPacked>(ExpertDownPackedArgs {
                h_codes: &h_codes,
                h_scales: &h_scales,
                aligned: &aligned,
                down: &self.down.0,
                scale: down_packed,
                out: &mut products,
            })?;
        } else {
            call::<Align>(AlignArgs {
                routes: &routes,
                first: self.held.start,
                held,
                out: &mut aligned,
            })?;
            call::<ExpertUp>(ExpertUpArgs {
                codes: x_codes,
                scales: x_scales,
                aligned: &aligned,
                routes: &routes,
                up_gate: &self.up_gate.0,
                scale: &self.up_gate.1,
                limit: self.limit,
                h_codes: &mut h_codes,
                h_scales: &mut h_scales,
            })?;
            call::<ExpertDown>(ExpertDownArgs {
                h_codes: &h_codes,
                h_scales: &h_scales,
                aligned: &aligned,
                down: &self.down.0,
                scale: &self.down.1,
                out: &mut products,
            })?;
        }
        drop((h_codes, h_scales, aligned));

        let mut out = x.like();
        let hidden = x.width();
        let shared_inter = self.shared_up_gate.features() / 2;
        if self.all_local
            && matches!(top, 3 | 6)
            && hidden.is_multiple_of(128)
            && shared_inter.is_multiple_of(64)
            && let (Some((su_w, su_s)), Some((sd_w, sd_s))) = (
                self.shared_up_gate.quantized_parts(),
                self.shared_down.quantized_parts(),
            )
        {
            let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
            let mut sh_scales = Tensor::temporary(&[tokens, shared_inter / 32], DType::U8);
            call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                codes: x_codes,
                scales: x_scales,
                weight: su_w,
                w_scale: su_s,
                limit: self.limit,
                h_codes: &mut sh_codes,
                h_scales: &mut sh_scales,
            })?;
            call::<SharedDownCombine>(SharedDownCombineArgs {
                h_codes: &sh_codes,
                h_scales: &sh_scales,
                weight: sd_w,
                w_scale: sd_s,
                products: &products,
                top,
                out: &mut out,
            })?;
            drop((sh_codes, sh_scales, products, routes));
        } else {
            let shared = self.shared(x_codes, x_scales)?;
            call::<Combine>(CombineArgs {
                products: &products,
                routes: &routes,
                shared: &shared,
                first: self.held.start,
                held,
                out: &mut out,
            })?;
            drop((products, routes, shared));
        }
        if self.reduces {
            call::<layers::ops::AllReduce>(layers::ops::AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut out,
            })?;
        }
        Ok(out)
    }

    /// This rank's share of the shared expert over pre-quantized `x`:
    /// `w2_local(silu(min(w1_local x, limit)) · clamp(w3_local x, ±limit))`, FP32.
    fn shared(&self, x_codes: &Tensor, x_scales: &Tensor) -> Result<Tensor> {
        let up_gate = self
            .shared_up_gate
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let width = up_gate.width() / 2;
        let mut h_codes = Tensor::temporary(&[x_codes.len(), width], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[x_codes.len(), width / 32], DType::U8);

        call::<SwigluQuant>(SwigluQuantArgs {
            x: &up_gate,
            limit: self.limit,
            codes: &mut h_codes,
            scales: &mut h_scales,
        })?;
        drop(up_gate);
        self.shared_down
            .local_quantized_input(&h_codes, &h_scales, 1, DType::F32)
    }
}
