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

use hlse::checkpoint::{AxisRuns, Layout, Rows, Tiles};
use hlse::compute::Started;
use layers::ops::{Gemm, GemmArgs};
use layers::prelude::*;

use crate::config::MoeConfig;
use crate::hyper::Partial;
pub use crate::hyper::RoutedSum;
use crate::kernels::{
    Align, AlignArgs, Combine, CombineArgs, ExpertDown, ExpertDownAccum, ExpertDownAccumArgs,
    ExpertDownArgs, ExpertUp, ExpertUpArgs, Grouping, ROUTER_PARTIALS, Route, RouteArgs,
    RoutedExperts, RoutedExpertsArgs, RouterOverlap, RouterOverlapArgs, RouterPhase,
    SHARED_OVERLAP_MAX_TOKENS, SharedDownCombine, SharedDownCombineArgs, SharedOverlapArgs,
    SharedOverlapCombine, SharedOverlapCombineArgs, SharedUpSwigluQuant, SharedUpSwigluQuantArgs,
    SwigluQuant, SwigluQuantArgs, device_sms, expert_down_joins_before, routed_record_len,
    router_is_overlapped, router_records, router_route_align_is_overlapped, router_scratch,
    shared_down_is_overlapped, shared_is_overlapped, start_router, start_shared_down,
    start_shared_expert, supports_down_accum, supports_routed_experts, supports_sm100_moe,
};
use crate::linear::BlockScaled;

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: Tensor,
    /// `[experts]` FP32: each expert's bias in the choice of experts, not in their weights.
    bias: Tensor,
    /// `[held, 2 · inter_local, hidden / 2]` I8, the checkpoint's FP4 pairs: each held expert's
    /// FP4 `w1` rows, then its `w3` rows; and their UE8M0 scales ([`up_gate_scales`]):
    /// `[held, 2 · inter_local, hidden / 32]` in the checkpoint's order, or, where the native
    /// `ExpertUp` reads them, the 512-byte `tcgen05.cp` slabs `[held, tiles, hidden / 128, 512]`
    /// the load arranges once.
    up_gate: (Tensor, Tensor),
    /// `[held, hidden, inter_local / 2]` I8 and `[held, hidden, inter_local / 32]`.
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

/// StackedExpertWeights `names` (`w1`, `w2`, `w3` and their `scale`) over `held` experts with per-tensor slice
/// `selection` into one tensor of `shape`.
fn stack_selected(
    experts: &Weights<'_>,
    held: &Range<usize>,
    names: &[&str],
    tensor: &str,
    selection: AxisRuns<'_>,
    shape: &[usize],
) -> Result<Tensor> {
    let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held
        .clone()
        .flat_map(|expert| {
            names
                .iter()
                .map(move |name| (experts.at(expert).at(name).at(tensor), selection))
        })
        .collect();

    Weights::concat(shape, &parts)
}

/// The UE8M0 scales of the held experts' `w1` and `w3` rows `rows` (this rank's intermediate
/// slice), `hidden / 32` per row.
///
/// Where the native `sm_100a` `ExpertUp` serves them ([`supports_sm100_moe`]), the load
/// arranges them once into the 512-byte slabs that kernel copies into tensor memory with
/// `tcgen05.cp.32x128b`: per expert, its rows in fused 128-row tiles, one per 64 output columns
/// (those 64 `w1` rows, then the matching 64 `w3` rows), each tile's scales as one slab per 4
/// scale columns (128 depth channels), row `r` and column `c` of a slab at byte
/// `(r mod 32) · 16 + (r / 32) · 4 + c`. That is the 128x4 scale-factor atom
/// ([`Tiles::Swizzled`]) of the rows in this tile order, so the base produces it from a
/// selection in that order: `[held, rows / 64, hidden / 128, 512]`. The decode kernels run one
/// tile per slab; the prefill kernel's 128-column tile `p` takes slabs `2p` and `2p + 1` as the
/// operands of its two MMAs, and an odd count's last slab (TP4's 576 rows) is its 64-column
/// tail. Elsewhere they stay in the checkpoint's order, `w1` rows then `w3` rows:
/// `[held, 2 · rows, hidden / 32]`, as the portable expert GEMM reads them.
fn up_gate_scales(
    experts: &Weights<'_>,
    held: &Range<usize>,
    rows: Range<usize>,
    hidden: usize,
) -> Result<Tensor> {
    let count = held.len();
    let inter = rows.len();
    let columns = hidden / 32;

    if !supports_sm100_moe(count, hidden, inter, 16) {
        let whole: [(usize, &[Range<usize>]); 1] = [(0, std::slice::from_ref(&rows))];
        return stack_selected(
            experts,
            held,
            &["w1", "w3"],
            "scale",
            whole.as_slice(),
            &[count * 2 * inter, columns],
        )?
        .reshape(&[count, 2 * inter, columns]);
    }

    // Each expert's rows in the kernel's tile order: per 64 output columns, those 64 `w1` rows
    // then the matching 64 `w3` rows, one fused 128-row tile.
    let chunks: Vec<Range<usize>> = (rows.start..rows.end)
        .step_by(64)
        .map(|start| start..start + 64)
        .collect();
    let selections: Vec<_> = chunks
        .iter()
        .map(|chunk| [(0usize, std::slice::from_ref(chunk))])
        .collect();
    let order: Vec<_> = selections
        .iter()
        .flat_map(|selection| [(selection.as_slice(), "w1"), (selection.as_slice(), "w3")])
        .collect();

    let slabs = Layout::new(Rows::Stored, Tiles::Swizzled);
    let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held
        .clone()
        .flat_map(|expert| {
            order.iter().map(move |&(selection, name)| {
                let at = experts.at(expert).at(name).at("scale").layout(slabs);
                (at, selection)
            })
        })
        .collect();
    Weights::concat(&[count, 2 * inter, columns], &parts)?.reshape(&[
        count,
        2 * inter / 128,
        columns / 4,
        512,
    ])
}

impl Experts {
    /// The block at `weights` (`layers.<layer>.ffn`), at the rank `mesh` places.
    pub fn new(
        hidden: usize,
        moe: &MoeConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        Self::new_with(
            hidden,
            moe,
            weights,
            mesh,
            moe.routed.num_experts,
            moe.routed.num_experts_per_tok,
        )
    }

    /// An MoE block with explicit routed expert count `experts` and top-k `top` (shared between
    /// the 384/6 target layers and the 128/3 DSpark draft layers).
    pub fn new_with(
        hidden: usize,
        moe: &MoeConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        experts: usize,
        top: usize,
    ) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        let intermediate = moe.routed.moe_intermediate_size;
        if moe.n_shared_experts != 1 {
            return Err(Error::new(format!(
                "{experts} experts over {parts} ranks, {} shared",
                moe.n_shared_experts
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
                moe.n_shared_experts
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

        // The routed experts' weights are FP4 E2M1 pairs the checkpoint stores as I8
        // (`quantization_config.expert_dtype`, which `Config` requires to be `fp4`), each block of
        // 32 scaled by an E8M0 exponent.
        let routed = weights.with_dtype(DType::I8).at("experts");
        let routed_scales = weights.with_dtype(DType::E8m0).at("experts");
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
                    up_gate_scales(&routed_scales, &held, row_slice.clone(), hidden)?,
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
                        &routed_scales,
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
            let whole: AxisRuns<'_> = &[];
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
                    up_gate_scales(&routed_scales, &held, 0..inter_local, hidden)?,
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
                        &routed_scales,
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
        let shared_scale_weights = shared.with_dtype(DType::E8m0);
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
                (
                    shared_scale_weights.at("w1").at("scale"),
                    shared_s_sel.as_slice(),
                ),
                (
                    shared_scale_weights.at("w3").at("scale"),
                    shared_s_sel.as_slice(),
                ),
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
            scale: moe.routed_scaling_factor,
            limit: moe.swiglu_limit,
            reduces: split.parts > 1,
        })
    }

    /// Whether this MoE block produces a tensor-parallel partial sum requiring reduction across
    /// `Axis::Tensor`.
    pub fn reduces(&self) -> bool {
        self.reduces
    }

    /// The block over BF16 `x` and pre-quantized MXFP8 `(x_codes, x_scales)`, returning this TP
    /// rank's pre-allreduce output so the caller can fuse `AllReduce` into hyper-connection
    /// post+reduce+norm+quant: BF16 rows, or, on TP > 1 with `hidden == 5120` where the down
    /// projection lands beside the shared expert's output, a [`RoutedSum`] the fused collective
    /// sums. Invokes `before_combine` right after `ExpertDown` (before
    /// `SharedUpSwigluQuant`/`SharedDownCombine` or `Combine`) so an overlapped spread stream
    /// joins without breaking the `SharedDownCombine` -> Lamport PDL edge.
    pub fn forward_quantized_local<F>(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        before_combine: F,
    ) -> Result<Partial>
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
        let mut up_work_ctr: Option<Tensor> = None;
        let mut shared_ready: Option<(Tensor, Tensor)> = None;
        let mut shared_out_ready: Option<Tensor> = None;
        // The shared expert started beside the forward (`start_shared_expert`, or
        // `start_shared_down` over an activation the forward computed): its gated activation and
        // FP32 output, declared before the launch that holds them until it is waited for.
        let mut shared_buffers: Option<(Tensor, Tensor, Tensor)> = None;
        let mut shared_started: Option<Started<'_>> = None;
        let mut down_buffers: Option<(Tensor, Tensor, Tensor)> = None;
        let mut down_started: Option<Started<'_>> = None;
        let mut before_combine = Some(before_combine);

        let overlap_router = shared_fused.is_some()
            && router_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                self.held.clone(),
                x,
                (&self.gate, &self.bias),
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
                (x_codes, x_scales),
                (su_w, su_s),
                (sd_w, sd_s),
            )?,
            None => false,
        };

        // When the shared expert is not started whole beside the forward (`!overlap_shared`) and
        // `ExpertDownAccum` serves this expert layout, skip BF16 `products`: the shared expert's
        // FP32 `accum_f32` and the routed experts' FP32 rows ([`Self::down_onto_shared`]) are
        // summed in route order by their consumer. When `overlap_shared_down` is active,
        // `SharedUpSwigluQuant` writes linear 2D `[tokens, inter / 32]` UE8M0 scales and
        // `SharedDown -> accum_f32` runs concurrently with `ExpertUp` (`start_shared_down`);
        // otherwise `sh_scales` is pre-swizzled into 1D `128x4 VEC32_UE8M0` for cuBLASLt
        // `Mxfp8Gemm`.
        let use_down_accum = !overlap_shared
            && x.dtype() == DType::Bf16
            && shared_fused.is_some()
            && supports_down_accum(held, hidden, intermediate, top, grouping.tile);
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
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0)
            }
        };

        // Up to 48 tokens with the shared expert started beside the forward, the routed experts
        // run upstream's 8-row chain ([`RoutedExperts`]), which groups the rows by expert itself
        // from `routes`: the router then builds no `Grouping` tile layout (`phase = 6`, or no
        // `Align` after the fallback route).
        let routed_chain = overlap_shared
            && x.dtype() == DType::Bf16
            && supports_routed_experts(
                tokens,
                top,
                held,
                hidden,
                intermediate,
                self.up_gate.1.shape().len() == 4,
            );

        // At 1-8 tokens the router's one-cluster top-k also writes the chain's route record
        // (`phase = 7`, upstream's gate_route slot), so the chain's GEMM1 follows the router
        // directly. `aligned` then holds that record instead of the tile layout.
        let record_in_router = routed_chain
            && router_records(tokens, hidden, experts, top, held)
            && (overlap_router || (overlap_route_align && self.gate.dtype() == DType::Bf16));
        if record_in_router {
            aligned = Tensor::temporary(&[routed_record_len(tokens, top, held)], DType::I32);
        }

        if let (true, Some((su_w, su_s, sd_w, sd_s))) = (overlap_shared, shared_fused) {
            // Start the full non-TMEM MXFP8 shared expert (`SharedUpSwigluQuant + SharedDown ->
            // FP32 shared_out`) beside the forward; the launch holds `sh_codes`, `sh_scales` and
            // `shared_out` until it is waited for before `ExpertDown`.
            //
            // It starts BEFORE `RouterOverlap(phase=2)` at every `tokens <= 128` (BS=1..32), so it
            // overlaps both `Router` and `ExpertUp` and finishes before `ExpertUp` ends even on
            // skewed layers. At `65 <= tokens <= 128` both use tensor memory (the shared expert's
            // `<= 20`-CTA 128-column `tcgen05`, the router's 32-column gate), and their shared
            // memory (59,392 B and 83,200 B of a 233,472 B SM) caps the columns resident on an SM
            // at 384 of 512, so the two cannot exhaust tensor memory together.
            let route_on_stream =
                |routes: &mut Tensor, aligned: &mut Tensor| -> Result<Option<Tensor>> {
                    if overlap_router
                        || (overlap_route_align
                            && x.dtype() == DType::Bf16
                            && self.gate.dtype() == DType::Bf16)
                    {
                        // Synchronous PDL `gate + route + align` on the main stream (uses main-stream
                        // 2D-TMA `tcgen05` W128xX32 split-K `gate` when `tokens > 64`). Its zeroed
                        // `counters` buffer carries `counters[32] == 0` straight into dynamic
                        // `ExpertUp` with no extra memset or static allocation.
                        let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                        let (mut partials, mut counters) = router_scratch();
                        call::<RouterOverlap>(RouterOverlapArgs {
                            x,
                            weight: &self.gate,
                            bias: &self.bias,
                            logits: &mut logits,
                            routes,
                            aligned,
                            partials: &mut partials,
                            counters: &mut counters,
                            first: self.held.start,
                            held,
                            scale: self.scale,
                            phase: if record_in_router {
                                RouterPhase::RouteRecord
                            } else if routed_chain {
                                RouterPhase::RoutesOnly
                            } else {
                                RouterPhase::GateRouteAlign
                            },
                        })?;
                        drop(logits);
                        Ok(Some(counters))
                    } else {
                        let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                        call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
                        call::<Route>(RouteArgs {
                            logits: &logits,
                            bias: &self.bias,
                            scale: self.scale,
                            out: routes,
                        })?;
                        drop(logits);
                        if !routed_chain {
                            call::<Align>(AlignArgs {
                                routes,
                                first: self.held.start,
                                held,
                                out: aligned,
                            })?;
                        }
                        Ok(None)
                    }
                };

            let (sh_codes, sh_scales, shared_out) = shared_buffers.insert((
                Tensor::temporary(&[tokens, shared_inter], DType::Fp8),
                Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0),
                Tensor::temporary(&[tokens, hidden], DType::F32),
            ));
            shared_started = Some(start_shared_expert(SharedOverlapArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes,
                sh_scales,
                shared_out,
                top,
                limit: self.limit,
            })?);
            up_work_ctr = route_on_stream(&mut routes, &mut aligned)?;
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_router, shared_fused) {
            // Fallback when the router runs started beside the forward while the forward runs
            // TMEM `SharedUpSwigluQuant` concurrently.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            let (mut partials, mut counters) = router_scratch();
            let router = start_router(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                partials: &mut partials,
                counters: &mut counters,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: RouterPhase::OverlapGateRouteAlign,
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
            router.map(Started::wait).transpose()?;
            drop(logits);
            up_work_ctr = Some(counters);
            shared_ready = Some((sh_codes, sh_scales));
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_route_align, shared_fused) {
            // BS=32/64 hybrid (`65 <= tokens <= 256`, when the started shared expert is not
            // active): run main-stream PDL 2D-TMA `tcgen05` (`W128xX32`) split-K `gate`
            // (`phase = 4`, zero TMEM beside the forward) directly into L2-resident partials,
            // then start the non-TMEM 1-launch `route_align_sk` (`phase = 5`) beside TMEM
            // `SharedUpSwigluQuant` on the forward's stream. The gate and the reduce read the same
            // split-K scratch.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            let (mut partials, mut counters) = router_scratch();
            let split_gate = x.dtype() == DType::Bf16
                && self.gate.dtype() == DType::Bf16
                && hidden.is_multiple_of(64)
                && tokens * experts.next_multiple_of(128) <= ROUTER_PARTIALS;
            if split_gate {
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut aligned,
                    partials: &mut partials,
                    counters: &mut counters,
                    first: self.held.start,
                    held,
                    scale: self.scale,
                    phase: RouterPhase::SplitKGate,
                })?;
            } else {
                call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
            }
            let router = start_router(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                partials: &mut partials,
                counters: &mut counters,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: if split_gate {
                    RouterPhase::OverlapSplitKReduce
                } else {
                    RouterPhase::OverlapRouteAlign
                },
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
            router.map(Started::wait).transpose()?;
            drop(logits);
            up_work_ctr = Some(counters);
            shared_ready = Some((sh_codes, sh_scales));
            if tokens <= SHARED_OVERLAP_MAX_TOKENS
                && let Some(wait_spread) = before_combine.take()
            {
                wait_spread()?;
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
        // `RouterOverlap(phase=4) + SharedUpSwigluQuant` branch above: start ONLY the `20`-CTA
        // `tcgen05` `SharedDown -> accum_f32` beside the forward right before `ExpertUp`; the
        // launch holds `(sh_codes, sh_scales, accum_f32)` until it is waited for before
        // `ExpertDownAccum`.
        if overlap_shared_down
            && let (Some((sh_codes, sh_scales)), Some((su_w, su_s, sd_w, sd_s))) =
                (shared_ready.take(), shared_fused)
        {
            let (sh_codes, sh_scales, accum_f32) = down_buffers.insert((
                sh_codes,
                sh_scales,
                Tensor::temporary(&[tokens, hidden], DType::F32),
            ));
            down_started = Some(start_shared_down(SharedOverlapArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes,
                sh_scales,
                shared_out: accum_f32,
                top,
                limit: self.limit,
            })?);
        }

        // The routed chain ([`RoutedExperts`]: route kernel, GEMM1, GEMM2 back to back under PDL
        // in 8-row tiles; no route kernel when the router wrote the record), its FP32 route rows
        // summed onto the shared expert's output in route order. The started shared expert (and
        // `ffn_spread`) is waited for after the chain, so nothing stands between its launches.
        if routed_chain {
            drop(up_work_ctr);
            let unbound = Tensor::unbound();
            let mut routed = Tensor::temporary(&[tokens * top, hidden], DType::F32);
            call::<RoutedExperts>(RoutedExpertsArgs {
                codes: x_codes,
                scales: x_scales,
                routes: &routes,
                record: if record_in_router { &aligned } else { &unbound },
                up_gate: &self.up_gate.0,
                up_scale: &self.up_gate.1,
                down: &self.down.0,
                down_scale: &self.down.1,
                first: self.held.start,
                limit: self.limit,
                out: &mut routed,
            })?;
            drop((routes, aligned));
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
            // Waiting consumes the launch, whose borrow of `shared_buffers` ends there.
            shared_started.map(Started::wait).transpose()?;
            let Some((sh_codes, sh_scales, shared_out)) = shared_buffers.take() else {
                return Err(Error::new("a started shared expert holds no buffers"));
            };
            drop((sh_codes, sh_scales));
            return self.onto_shared(shared_out, routed);
        }

        let mut h_codes = Tensor::temporary(&[grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[grouping.capacity, intermediate / 32], DType::E8m0);
        let mut work_ctr = up_work_ctr.unwrap_or_else(|| Tensor::temporary(&[1], DType::U32));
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
            work_ctr: &mut work_ctr,
        })?;
        drop(work_ctr);

        if use_down_accum && let Some((su_w, su_s, _, _)) = shared_fused {
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
            // Waiting consumes the launch, whose borrow of `down_buffers` ends there.
            let accum_f32 = if down_started.map(Started::wait).transpose()?.is_some() {
                let Some((sh_codes, sh_scales, accum_f32)) = down_buffers.take() else {
                    return Err(Error::new(
                        "a started shared down projection holds no buffers",
                    ));
                };
                drop((sh_codes, sh_scales));
                accum_f32
            } else {
                let (sh_codes, sh_scales) = match shared_ready {
                    Some(ready) => ready,
                    None => {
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
                        (sh_codes, sh_scales)
                    }
                };
                let accum_f32 =
                    self.shared_down
                        .local_quantized_input(&sh_codes, &sh_scales, 1, DType::F32)?;
                drop((sh_codes, sh_scales));
                accum_f32
            };
            let out = self.down_onto_shared(&h_codes, &h_scales, &aligned, accum_f32)?;
            drop((h_codes, h_scales, aligned, routes));
            return Ok(out);
        }

        // Wait for the started shared expert (and `ffn_spread` via `before_combine`) BEFORE the
        // down projection so `shared_out` (`[tokens, hidden]` FP32) is visible and the trailing
        // Blackwell PDL chain into `LamportAllReduce` remains unbroken. Waiting consumes the
        // launch, whose borrow of `shared_buffers` ends there.
        if shared_started.map(Started::wait).transpose()?.is_some() {
            let Some((sh_codes, sh_scales, shared_out)) = shared_buffers.take() else {
                return Err(Error::new("a started shared expert holds no buffers"));
            };
            drop((sh_codes, sh_scales));
            // `shared_out` is already unrounded FP32 `[tokens, hidden]` hot in L2: when
            // `ExpertDownAccum` serves this expert layout, sum the routed experts' FP32 rows onto
            // it in route order ([`Self::down_onto_shared`]), eliminating `[tokens * top, hidden]`
            // BF16 `products`, `SharedOverlapCombine`, and both intermediate BF16 roundings.
            if x.dtype() == DType::Bf16
                && supports_down_accum(held, hidden, intermediate, top, grouping.tile)
            {
                if let Some(wait_spread) = before_combine.take() {
                    wait_spread()?;
                }
                let out = self.down_onto_shared(&h_codes, &h_scales, &aligned, shared_out)?;
                drop((h_codes, h_scales, aligned, routes));
                return Ok(out);
            }
            shared_out_ready = Some(shared_out);
            // When `ExpertDown`'s expert M-tiles fit inside its co-resident CTA capacity, join the
            // auxiliary spread now so `ExpertDown -> SharedOverlapCombine` stays back-to-back.
            if expert_down_joins_before(grouping, device_sms()?)
                && let Some(wait_spread) = before_combine.take()
            {
                wait_spread()?;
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
        if let Some(wait_spread) = before_combine.take() {
            wait_spread()?;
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
                    let mut sh_scales =
                        Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0);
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
        Ok(Partial::Rows(out))
    }

    /// The routed down projection ([`ExpertDownAccum`]) over `(h_codes, h_scales)` from
    /// `ExpertUp`, beside `accum`, the shared expert's FP32 output `[tokens, hidden]`.
    ///
    /// On TP > 1 with `hidden == 5120` the fused HC all-reduce sums the routed rows onto `accum`
    /// at its FP32 input load, so the pair is handed on unsummed ([`RoutedSum`]); every other
    /// path sums it here into BF16 rows ([`RoutedSum::sum`]). Both sums are the same bits.
    fn down_onto_shared(
        &self,
        h_codes: &Tensor,
        h_scales: &Tensor,
        aligned: &Tensor,
        accum: Tensor,
    ) -> Result<Partial> {
        let (tokens, hidden) = (accum.len(), accum.width());
        let mut routes = Tensor::temporary(&[tokens * self.top, hidden], DType::F32);
        call::<ExpertDownAccum>(ExpertDownAccumArgs {
            h_codes,
            h_scales,
            aligned,
            down: &self.down.0,
            scale: &self.down.1,
            top: self.top,
            routes: &mut routes,
        })?;
        self.onto_shared(accum, routes)
    }

    /// The routed experts' FP32 route rows `routes` `[tokens * top, hidden]` beside `accum`, the
    /// shared expert's FP32 output `[tokens, hidden]`: handed on unsummed to the fused HC
    /// all-reduce on TP > 1 with `hidden == 5120` ([`RoutedSum`]), else summed here into BF16 rows
    /// ([`RoutedSum::sum`]); both sums are the same bits.
    fn onto_shared(&self, accum: Tensor, routes: Tensor) -> Result<Partial> {
        let hidden = accum.width();
        let sum = RoutedSum {
            accum,
            routes,
            top: self.top,
        };
        if self.reduces && hidden == 5120 {
            return Ok(Partial::Routed(sum));
        }
        Ok(Partial::Rows(sum.sum()?))
    }

    /// This rank's share of the shared expert over pre-quantized `x`:
    /// `w2_local(silu(min(w1_local x, limit)) · clamp(w3_local x, ±limit))`, FP32.
    fn shared(&self, x_codes: &Tensor, x_scales: &Tensor) -> Result<Tensor> {
        let up_gate = self
            .shared_up_gate
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let width = up_gate.width() / 2;
        let mut h_codes = Tensor::temporary(&[x_codes.len(), width], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[x_codes.len(), width / 32], DType::E8m0);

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
