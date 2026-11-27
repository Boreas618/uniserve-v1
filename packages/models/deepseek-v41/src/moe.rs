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

use std::ops::Range;

use layers::ops::{Gemm, GemmArgs};
use layers::prelude::*;
use evoserve::checkpoint::Selection;

use crate::config::Config;
use crate::kernels::{
    Align, AlignArgs, Combine, CombineArgs, ExpertDown, ExpertDownAccum, ExpertDownAccumArgs,
    ExpertDownArgs, ExpertUp, ExpertUpArgs, Grouping, Route, RouteArgs, RouterOverlap,
    RouterOverlapArgs, SharedDownCombine, SharedDownCombineArgs, SharedOverlapCombine,
    SharedOverlapCombineArgs, SharedOverlapFork, SharedOverlapForkArgs, SharedUpSwigluQuant,
    SharedUpSwigluQuantArgs, SwigluQuant, SwigluQuantArgs, router_is_overlapped,
    router_route_align_is_overlapped, shared_down_is_overlapped, shared_is_overlapped,
    supports_sm100_moe,
};
use crate::linear::BlockScaled;

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: Tensor,
    /// `[experts]` FP32: each expert's bias in the choice of experts, not in their weights.
    bias: Tensor,
    /// `[held, 2 · inter_local, hidden / 2]` U8: each held expert's FP4 `w1` rows, then its
    /// `w3` rows; `[held, 2 · inter_local, hidden / 32]` their scales.
    up_gate: (Tensor, Tensor),
    /// `[held, hidden, inter_local / 2]` U8 and `[held, hidden, inter_local / 32]`.
    down: (Tensor, Tensor),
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
        let gate_weight = gate
            .at("weight")
            .tensor(&[experts, hidden], Parallel::None)?;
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

        Ok(Self {
            gate: gate_weight,
            bias,
            up_gate,
            down,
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

    /// Whether this MoE block produces a tensor-parallel partial sum requiring reduction across
    /// `Axis::Tensor`.
    pub fn reduces(&self) -> bool {
        self.reduces
    }

    /// The block over BF16 `x` `[tokens, hidden]` and its pre-quantized MXFP8 `(x_codes, x_scales)`.
    pub fn forward_quantized(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
    ) -> Result<Tensor> {
        let mut out = self.forward_quantized_local(x, x_codes, x_scales, || Ok(()))?;
        if out.dtype() != x.dtype() {
            out = out.to_dtype(x.dtype())?;
        }
        if self.reduces {
            call::<layers::ops::AllReduce>(layers::ops::AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut out,
            })?;
        }
        Ok(out)
    }

    /// The block over BF16 `x` and pre-quantized MXFP8 `(x_codes, x_scales)`, returning this TP
    /// rank's pre-allreduce BF16 output so the caller can fuse `AllReduce` into hyper-connection
    /// post+reduce+norm+quant. Invokes `before_combine` right after `ExpertDown` (before
    /// `SharedUpSwigluQuant`/`SharedDownCombine` or `Combine`) so an overlapped spread stream
    /// joins without breaking the `SharedDownCombine` -> Lamport PDL edge.
    pub fn forward_quantized_local<F>(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        before_combine: F,
    ) -> Result<Tensor>
    where
        F: FnOnce() -> Result<()>,
    {
        let tokens = x.len();
        let hidden = x.width();
        let (top, held) = (self.top, self.held.len());
        let experts = self.gate.len();
        let grouping = Grouping::new(tokens * top, held);
        let intermediate = self.down.0.width() * 2;
        let shared_inter = self.shared_up_gate.features() / 2;

        let shared_fused = if self.all_local
            && matches!(top, 3 | 6)
            && hidden.is_multiple_of(128)
            && shared_inter.is_multiple_of(64)
            && let (Some((su_w, su_s)), Some((sd_w, sd_s))) = (
                self.shared_up_gate.quantized_parts(),
                self.shared_down.quantized_parts(),
            ) {
            Some((su_w, su_s, sd_w, sd_s))
        } else {
            None
        };

        let mut routes = Tensor::temporary(&[tokens, 2 * top], DType::I32);
        let mut aligned = Tensor::temporary(&[grouping.elements()], DType::I32);
        let mut shared_ready: Option<(Tensor, Tensor)> = None;
        let mut shared_in_flight: Option<(Tensor, Tensor, Tensor)> = None;
        let mut shared_out_ready: Option<Tensor> = None;
        let mut before_combine = Some(before_combine);

        let overlap_router = shared_fused.is_some()
            && router_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                self.held.start,
                held,
                x,
                &self.gate,
                &self.bias,
            )?;

        let overlap_route_align = !overlap_router
            && shared_fused.is_some()
            && router_route_align_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                self.held.start,
                held,
                &self.bias,
            )?;

        let overlap_shared = match shared_fused {
            Some((su_w, su_s, sd_w, sd_s)) => shared_is_overlapped(
                tokens,
                hidden,
                shared_inter,
                top,
                x_codes,
                x_scales,
                su_w,
                su_s,
                sd_w,
                sd_s,
            )?,
            None => false,
        };

        // At high BS (`tokens > 64`, `tile == 16`, TP4 `intermediate == 576`), skip allocating
        // `[tokens * top, hidden]` BF16 `products`: seed FP32 `accum_f32` and accumulate routed
        // experts directly via hardware `REDG.E.ADD.F32x4`. When `overlap_shared_down` is active
        // (`129 <= tokens <= 256`), `SharedUpSwigluQuant` writes linear 2D `[tokens, inter / 32]`
        // UE8M0 scales and `SharedDown -> accum_f32` overlaps concurrently with `ExpertUp` on
        // `shared_aux` (`phase = 3` fork / `phase = 1` join); otherwise `sh_scales` is pre-swizzled
        // into 1D `128x4 VEC32_UE8M0` for cuBLASLt `Mxfp8Gemm`.
        let use_down_accum = !overlap_shared
            && tokens > 64
            && grouping.tile == 16
            && intermediate == 576
            && x.dtype() == DType::Bf16
            && shared_fused.is_some()
            && supports_sm100_moe(held, hidden, intermediate, grouping.tile);
        let overlap_shared_down = use_down_accum
            && (overlap_router || overlap_route_align)
            && match shared_fused {
                Some((_, _, sd_w, sd_s)) => {
                    shared_down_is_overlapped(tokens, hidden, shared_inter, top, sd_w, sd_s)?
                }
                None => false,
            };
        let alloc_sh_scales = || {
            if use_down_accum && !overlap_shared_down {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128) * (shared_inter / 32).next_multiple_of(4)],
                    DType::U8,
                )
            } else {
                Tensor::temporary(&[tokens, shared_inter / 32], DType::U8)
            }
        };

        if let (true, Some((su_w, su_s, sd_w, sd_s))) = (overlap_shared, shared_fused) {
            // Fork the full non-TMEM MXFP8 shared expert (`SharedUpSwigluQuant + SharedDown ->
            // FP32 shared_out`) onto its isolated auxiliary stream (`shared_aux`), keeping
            // `sh_codes`, `sh_scales`, and `shared_out` alive across the join before `ExpertDown`.
            //
            // - At `tokens <= 64` (BS=1..16): fork BEFORE `RouterOverlap(phase=2)` so `shared_aux`
            //   overlaps both `Router` and `ExpertUp`.
            // - At `tokens > 64` (BS=32/64): run `RouterOverlap(phase=2)` FIRST (preserving the
            //   unbroken `AllReduceHc -> wave4r9` PDL chain and all 148 SMs uncontended by
            //   `shared_aux` SMEM/L1 carveout) and fork `SharedOverlapFork` immediately after
            //   (right before `ExpertUp`, where `shared_aux` hides 100% inside `ExpertUp`).
            let mut fork_shared = || -> Result<()> {
                let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
                let mut sh_scales = Tensor::temporary(&[tokens, shared_inter / 32], DType::U8);
                let mut shared_out = Tensor::temporary(&[tokens, hidden], DType::F32);
                call::<SharedOverlapFork>(SharedOverlapForkArgs {
                    x_codes,
                    x_scales,
                    up_weight: su_w,
                    up_scale: su_s,
                    down_weight: sd_w,
                    down_scale: sd_s,
                    sh_codes: &mut sh_codes,
                    sh_scales: &mut sh_scales,
                    shared_out: &mut shared_out,
                    top,
                    phase: 0,
                    limit: self.limit,
                })?;
                shared_in_flight = Some((sh_codes, sh_scales, shared_out));
                Ok(())
            };

            if tokens <= 64 {
                fork_shared()?;
            }

            if overlap_router
                || (overlap_route_align
                    && x.dtype() == DType::Bf16
                    && self.gate.dtype() == DType::Bf16)
            {
                // Synchronous PDL `gate + route + align` on the main stream (uses main-stream
                // 2D-TMA `tcgen05` W128xX32 split-K `gate` when `tokens > 64`).
                let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut aligned,
                    first: self.held.start,
                    held,
                    scale: self.scale,
                    phase: 2,
                })?;
                drop(logits);
            } else {
                let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
                call::<Route>(RouteArgs {
                    logits: &logits,
                    bias: &self.bias,
                    scale: self.scale,
                    out: &mut routes,
                })?;
                drop(logits);
                call::<Align>(AlignArgs {
                    routes: &routes,
                    first: self.held.start,
                    held,
                    out: &mut aligned,
                })?;
            }

            if tokens > 64 {
                fork_shared()?;
            }
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_router, shared_fused) {
            // Fallback when the router overlaps on its auxiliary stream while the main stream
            // runs TMEM `SharedUpSwigluQuant` concurrently.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            call::<RouterOverlap>(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: 0,
            })?;
            let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
            let mut sh_scales = alloc_sh_scales();
            call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                codes: x_codes,
                scales: x_scales,
                weight: su_w,
                w_scale: su_s,
                limit: self.limit,
                h_codes: &mut sh_codes,
                h_scales: &mut sh_scales,
            })?;
            call::<RouterOverlap>(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: 1,
            })?;
            drop(logits);
            shared_ready = Some((sh_codes, sh_scales));
            if let Some(join_spread) = before_combine.take() {
                join_spread()?;
            }
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_route_align, shared_fused) {
            // BS=32/64 hybrid (`65 <= tokens <= 256`, when `SharedOverlapFork` is not active):
            // run main-stream PDL 2D-TMA `tcgen05` (`W128xX32`) split-K `gate` (`phase = 4`,
            // zero aux-stream TMEM) directly into L2-resident partials, then fork non-TMEM
            // 1-launch `route_align_sk` onto `router_aux` concurrently with TMEM
            // `SharedUpSwigluQuant` on the main stream.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            if x.dtype() == DType::Bf16
                && self.gate.dtype() == DType::Bf16
                && hidden.is_multiple_of(64)
            {
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut aligned,
                    first: self.held.start,
                    held,
                    scale: self.scale,
                    phase: 4,
                })?;
            } else {
                call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut aligned,
                    first: self.held.start,
                    held,
                    scale: self.scale,
                    phase: 3,
                })?;
            }
            let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
            let mut sh_scales = alloc_sh_scales();
            call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                codes: x_codes,
                scales: x_scales,
                weight: su_w,
                w_scale: su_s,
                limit: self.limit,
                h_codes: &mut sh_codes,
                h_scales: &mut sh_scales,
            })?;
            call::<RouterOverlap>(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: 1,
            })?;
            drop(logits);
            shared_ready = Some((sh_codes, sh_scales));
            if tokens <= 128
                && let Some(join_spread) = before_combine.take()
            {
                join_spread()?;
            }
        } else {
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
            call::<Route>(RouteArgs {
                logits: &logits,
                bias: &self.bias,
                scale: self.scale,
                out: &mut routes,
            })?;
            drop(logits);
            call::<Align>(AlignArgs {
                routes: &routes,
                first: self.held.start,
                held,
                out: &mut aligned,
            })?;
        }

        // At BS=64 (`overlap_shared_down`), `(sh_codes, sh_scales)` are already ready from the
        // `RouterOverlap(phase=4) + SharedUpSwigluQuant` branch above: fork ONLY `20`-CTA `tcgen05`
        // `SharedDown -> accum_f32` (`phase = 3`) onto `shared_aux` right before `ExpertUp`, keeping
        // `(sh_codes, sh_scales, accum_f32)` alive until the join before `ExpertDownAccum`.
        let mut shared_dn_in_flight: Option<(Tensor, Tensor, Tensor)> = None;
        if overlap_shared_down
            && let (Some((mut sh_codes, mut sh_scales)), Some((su_w, su_s, sd_w, sd_s))) =
                (shared_ready.take(), shared_fused)
        {
            let mut accum_f32 = Tensor::temporary(&[tokens, hidden], DType::F32);
            call::<SharedOverlapFork>(SharedOverlapForkArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes: &mut sh_codes,
                sh_scales: &mut sh_scales,
                shared_out: &mut accum_f32,
                top,
                phase: 3,
                limit: self.limit,
            })?;
            shared_dn_in_flight = Some((sh_codes, sh_scales, accum_f32));
        }

        let mut h_codes = Tensor::temporary(&[grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[grouping.capacity, intermediate / 32], DType::U8);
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

        if use_down_accum && let Some((su_w, su_s, sd_w, sd_s)) = shared_fused {
            if let Some(join_spread) = before_combine.take() {
                join_spread()?;
            }
            let mut accum_f32 = if let Some((mut sh_codes, mut sh_scales, mut accum_f32)) =
                shared_dn_in_flight
            {
                call::<SharedOverlapFork>(SharedOverlapForkArgs {
                    x_codes,
                    x_scales,
                    up_weight: su_w,
                    up_scale: su_s,
                    down_weight: sd_w,
                    down_scale: sd_s,
                    sh_codes: &mut sh_codes,
                    sh_scales: &mut sh_scales,
                    shared_out: &mut accum_f32,
                    top,
                    phase: 1,
                    limit: self.limit,
                })?;
                drop((sh_codes, sh_scales));
                accum_f32
            } else {
                let (sh_codes, sh_scales) = match shared_ready {
                    Some(ready) => ready,
                    None => {
                        let mut sh_codes =
                            Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
                        let mut sh_scales = alloc_sh_scales();
                        call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                            codes: x_codes,
                            scales: x_scales,
                            weight: su_w,
                            w_scale: su_s,
                            limit: self.limit,
                            h_codes: &mut sh_codes,
                            h_scales: &mut sh_scales,
                        })?;
                        (sh_codes, sh_scales)
                    }
                };
                let accum_f32 = self.shared_down.local_quantized_input(
                    &sh_codes,
                    &sh_scales,
                    1,
                    DType::F32,
                )?;
                drop((sh_codes, sh_scales));
                accum_f32
            };
            // On TP > 1 with `hidden == 5120`, skip `cast_f32_to_bf16_kernel` (`mode = 2` via 1-elem
            // sentinel) and hand L2-hot FP32 `accum_f32` directly to `Streams::all_reduce_write*`,
            // which fuses bit-identical RN F32->BF16 into Lamport/TwoShot (`-43` launches/step and
            // `-225 MB/step` BF16 traffic at BS=64) while preserving an unbroken PDL chain.
            if self.reduces && hidden == 5120 {
                let mut skip_out = Tensor::temporary(&[1], DType::Bf16);
                call::<ExpertDownAccum>(ExpertDownAccumArgs {
                    h_codes: &h_codes,
                    h_scales: &h_scales,
                    aligned: &aligned,
                    down: &self.down.0,
                    scale: &self.down.1,
                    top,
                    accum: &mut accum_f32,
                    out: &mut skip_out,
                })?;
                drop((h_codes, h_scales, aligned, routes, skip_out));
                return Ok(accum_f32);
            }
            let mut out = x.like();
            call::<ExpertDownAccum>(ExpertDownAccumArgs {
                h_codes: &h_codes,
                h_scales: &h_scales,
                aligned: &aligned,
                down: &self.down.0,
                scale: &self.down.1,
                top,
                accum: &mut accum_f32,
                out: &mut out,
            })?;
            drop((h_codes, h_scales, aligned, routes, accum_f32));
            return Ok(out);
        }

        if let (
            Some((mut sh_codes, mut sh_scales, mut shared_out)),
            Some((su_w, su_s, sd_w, sd_s)),
        ) = (shared_in_flight, shared_fused)
        {
            // Join `shared_aux` (and `ffn_spread` via `before_combine`) BEFORE the down projection
            // so `shared_out` (`[tokens, hidden]` FP32) is visible and the trailing Blackwell PDL
            // chain into `LamportAllReduce` remains unbroken.
            call::<SharedOverlapFork>(SharedOverlapForkArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes: &mut sh_codes,
                sh_scales: &mut sh_scales,
                shared_out: &mut shared_out,
                top,
                phase: 1,
                limit: self.limit,
            })?;
            drop((sh_codes, sh_scales));
            // `shared_out` is already unrounded FP32 `[tokens, hidden]` hot in L2: accumulate
            // routed experts directly via 1D-TMA `S5C2` `REDG.E.ADD.F32x4` (`ExpertDownAccum`),
            // eliminating `[tokens * top, hidden]` BF16 `products`, `SharedOverlapCombine`, and
            // both intermediate BF16 roundings across BS=1..16 (`tokens <= 64`).
            if grouping.tile == 16
                && intermediate == 576
                && x.dtype() == DType::Bf16
                && supports_sm100_moe(held, hidden, intermediate, grouping.tile)
            {
                if let Some(join_spread) = before_combine.take() {
                    join_spread()?;
                }
                if self.reduces && hidden == 5120 {
                    let mut skip_out = Tensor::temporary(&[1], DType::Bf16);
                    call::<ExpertDownAccum>(ExpertDownAccumArgs {
                        h_codes: &h_codes,
                        h_scales: &h_scales,
                        aligned: &aligned,
                        down: &self.down.0,
                        scale: &self.down.1,
                        top,
                        accum: &mut shared_out,
                        out: &mut skip_out,
                    })?;
                    drop((h_codes, h_scales, aligned, routes, skip_out));
                    return Ok(shared_out);
                }
                let mut out = x.like();
                call::<ExpertDownAccum>(ExpertDownAccumArgs {
                    h_codes: &h_codes,
                    h_scales: &h_scales,
                    aligned: &aligned,
                    down: &self.down.0,
                    scale: &self.down.1,
                    top,
                    accum: &mut shared_out,
                    out: &mut out,
                })?;
                drop((h_codes, h_scales, aligned, routes, shared_out));
                return Ok(out);
            }
            shared_out_ready = Some(shared_out);
            if tokens <= 32
                && let Some(join_spread) = before_combine.take()
            {
                join_spread()?;
            }
        }

        let mut products = Tensor::temporary(&[tokens * top, hidden], DType::Bf16);
        call::<ExpertDown>(ExpertDownArgs {
            h_codes: &h_codes,
            h_scales: &h_scales,
            aligned: &aligned,
            down: &self.down.0,
            scale: &self.down.1,
            out: &mut products,
        })?;
        drop((h_codes, h_scales, aligned));
        if let Some(join_spread) = before_combine.take() {
            join_spread()?;
        }

        let mut out = x.like();
        if let Some(shared_out) = shared_out_ready {
            call::<SharedOverlapCombine>(SharedOverlapCombineArgs {
                shared_out: &shared_out,
                products: &products,
                top,
                out: &mut out,
            })?;
            drop((shared_out, products, routes));
        } else if let Some((su_w, su_s, sd_w, sd_s)) = shared_fused {
            let (sh_codes, sh_scales) = match shared_ready {
                Some(ready) => ready,
                None => {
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
                    (sh_codes, sh_scales)
                }
            };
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
