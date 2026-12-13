//! Algebraic `out_proj` + `route_lin` + `shared_gu` fusion with direct 3-ring zero-barrier
//! Lamport NVSwitch publish & RMSNorm epilogue for Qwen3.6-35B-A3B TP4 (`tokens <=`
//! [`MAX_TOKENS`]).
//!
//! Replaces each layer's `fused_in` GEMM (`[T, 2048] -> [T, 520]`) of a step of at most
//! [`MAX_TOKENS`] tokens by pre-folding the post-attention centred RMSNorm gain `(1 + w)` and
//! the `out_proj` weight into a per-rank `[1288, 1536]` BF16 matrix at model open:
//!
//! ```text
//! W_lin    = [router (256) | sg_pad (8) | shared_gu_r0..r3 (4 * 256)]   [1288, 2048]
//! A        = W_lin * diag(1 + w_norm)                                   [1288, 2048]
//! B_r      = A @ W_out_r^T                                              [1288, 1024]
//! C_r      = A[:, 512*r : 512*(r+1)]                                    [1288,  512]
//! W_rlin_r = [B_r | C_r]                                                [1288, 1536]
//! ```
//!
//! At step time (`1 <= tokens <=` [`MAX_TOKENS`]), one Tensor-Core (`mma.m16n8k16`) launch per
//! 64 tokens reads `W_out` and `W_rlin` once across its rows (`m=1..16` 0-ULP bit-exact
//! invariance) and directly publishes `out_r` + `router+sg` via `multimem.st` and each peer's
//! `shared_gu` via peer-unicast `st` into a dedicated symmetric buffer of three ring slots of
//! four rank lanes, each lane holding [`MAX_TOKENS`] tokens ([`SYMMETRIC_NAME`],
//! [`SYMMETRIC_BYTES`]). A single-phase 12-warp Lamport consumer then polls all 4 ranks
//! concurrently, updates `residual`, and emits both `out_norm [T, 2048]` and `combined [T, 520]`.
//!
//! The consumer also chooses the step's routes when the MoE block takes routes chosen outside it
//! ([`layers::nn::ChosenRoutes`]): each token's CTA holds the token's 256 router logits exactly
//! as `combined` stores them and chooses its 8 routes with the routers' shared selection
//! (`route_select.cuh` of the built-in kernels, the code `topk_sort` and `topk_softmax` choose
//! with), writing them as `topk_softmax` does, so the block's products follow the consumer with
//! no router launch between them. The block sorts them on the rank
//! ([`layers::ops::RoutedExperts`]): what the consumer writes is data the rank's products bound
//! by the slots the rank holds, never an index they trust.

use std::ops::Range;

use hlse::checkpoint::AxisRuns;
use hlse::compute::{self, Arg, File, Grid, Source, Value, collective};
use layers::nn::{ChosenRoutes, RmsNorm, SparseMoeConfig};
use layers::prelude::*;
use layers::quantization::{Quantization, Scheme};

const NRANKS: u32 = 4;
const HIDDEN: usize = 2048;
const CORE_K: usize = 1024;
const SLICE_K: usize = 512;
const RLIN_K: usize = CORE_K + SLICE_K;
const EXPERTS: usize = 256;
/// The routes of a token the consumer chooses (`route_select.cuh`).
const TOP: usize = 8;
const GATE_STRIDE: usize = 8;
const SHARED_INTERMEDIATE: usize = 512;
const LOCAL_SHARED: usize = SHARED_INTERMEDIATE / (NRANKS as usize);
/// `[router (256) | sg_pad (8) | shared_gu_r0..r3 (4 * 256)]` = 1288 rows.
const RLIN_ROWS: usize = EXPERTS + GATE_STRIDE + (NRANKS as usize) * 2 * LOCAL_SHARED;
/// `[router (256) | sg_pad (8) | own_shared_gu (256)]` = 520 columns.
const COMBINED_COLS: usize = EXPERTS + GATE_STRIDE + 2 * LOCAL_SHARED;

/// Column tile width of `hlse_fold_route_lin_bf16` (256 threads, one column per thread).
const FOLD_COL_TILE: usize = 256;
/// Number of column tiles covering `W_rlin [RLIN_ROWS, RLIN_K]` (`1536 / 256 = 6`).
const FOLD_COL_TILES: usize = RLIN_K / FOLD_COL_TILE;

/// `hlse_oproj_rlin_publish_bf16` grid (N=8 rows/CTA, `tokens <= 16`): `out_proj` + `router+sg`
/// + all ranks' `shared_gu` (`256 + 33 + 4 * 32 = 417` CTAs).
const PUBLISH_N8_MAX_TOKENS: usize = 16;
const PUBLISH_N8_CTAS: usize = OUT_UINT4 + ROUTER_GROUPS + (NRANKS as usize) * SHARED_GU_GROUPS;

/// `hlse_oproj_rlin_publish_{32,64}_bf16` grid (N=16 rows/CTA, matching `kRouterN16Ctas`,
/// `kSharedN16Ctas`, and `OUT_UINT4 / 2` in `route_lin.cu`: `17 + 64 + 128 = 209` CTAs).
const PUBLISH_N16_SINGLE_MAX_TOKENS: usize = 32;
const PUBLISH_N16_PASS_TOKENS: usize = 64;
const ROUTER_N16_CTAS: usize = ROUTER_GROUPS.div_ceil(2);
const SHARED_N16_CTAS: usize = (NRANKS as usize) * (SHARED_GU_GROUPS / 2);
const OUT_N16_CTAS: usize = OUT_UINT4 / 2;
const PUBLISH_N16_CTAS: usize = ROUTER_N16_CTAS + SHARED_N16_CTAS + OUT_N16_CTAS;

/// Maximum token count served by the fused Tensor-Core `route_lin` path: a verification of
/// three drafts (four tokens a row) over 32 rows.
pub(crate) const MAX_TOKENS: usize = 128;

/// Dedicated symmetric Lamport buffer name (strictly isolated from `all_reduce_add_rms_norm` and
/// sized for FP32 `rlin` partials).
const SYMMETRIC_NAME: &str = "qwen36/route_lin_ar_norm_f32_t128";
/// Ring slot count for the zero-barrier Lamport protocol (`route_lin.cu`).
const RING_SLOTS: usize = 3;
const UINT4_BYTES: usize = 16;
const BF16_PER_UINT4: usize = UINT4_BYTES / 2;
const F32_PER_UINT4: usize = UINT4_BYTES / 4;
/// `out_proj` BF16 elements per token (`HIDDEN / 8 = 256` uint4).
const OUT_UINT4: usize = HIDDEN / BF16_PER_UINT4;
/// Router + padded shared-expert gate 8-column CTA groups (`(EXPERTS + GATE_STRIDE) / 8 = 33`).
const ROUTER_GROUPS: usize = (EXPERTS + GATE_STRIDE) / BF16_PER_UINT4;
/// One rank's local `[shared_gate | shared_up]` 8-column CTA groups (`2 * LOCAL_SHARED / 8 = 32`).
const SHARED_GU_GROUPS: usize = (2 * LOCAL_SHARED) / BF16_PER_UINT4;
/// Router logits + padded shared-expert gate FP32 payload per token (`264 / 4 = 66` uint4).
const ROUTER_F32_UINT4: usize = (EXPERTS + GATE_STRIDE) / F32_PER_UINT4;
/// One rank's local `[shared_gate | shared_up]` FP32 payload per token (`256 / 4 = 64` uint4).
const SHARED_GU_F32_UINT4: usize = (2 * LOCAL_SHARED) / F32_PER_UINT4;
/// Per-token uint4 stride inside one rank lane, rounded up to an even count for 256-bit
/// (`v4.u64`) clear stores (`256 + 66 + 64 = 386` uint4).
const TOKEN_UINT4: usize = (OUT_UINT4 + ROUTER_F32_UINT4 + SHARED_GU_F32_UINT4).next_multiple_of(2);
/// Per-rank lane extent in uint4 (`MAX_TOKENS * TOKEN_UINT4 = 49408`).
const LANE_UINT4: usize = MAX_TOKENS * TOKEN_UINT4;
/// Total symmetric region bytes: `RING_SLOTS * NRANKS * LANE_UINT4 * UINT4_BYTES`.
const SYMMETRIC_BYTES: usize = RING_SLOTS * (NRANKS as usize) * LANE_UINT4 * UINT4_BYTES;
/// `lstate[0]` = seq, `lstate[1]` = arrive, `lstate[2..4]` = `slot_clear_tokens[3]`.
const SYMMETRIC_LOCAL_BYTES: usize = 256;
/// Pre-filled sentinel (`0x8000` in every 16-bit BF16 halfword and `0x8000_8000` in every 32-bit
/// FP32 word) -> zero init barrier needed.
const SENTINEL_FILL: collective::Fill = collective::Fill::Bits32(0x8000_8000);

const ROUTE_LIN_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "route_lin_build.py"),
        hlse::kernel_file!("route_lin.cu", "route_lin.cu"),
        // The MoE routers' shared selection and sort, owned by the built-in kernels.
        File {
            path: "route_select.cuh",
            package: "builtin-kernels",
            file: "moe/route_select.cuh",
        },
    ],
    module: "build",
};

type RowPart<'a> = (Weights<'a>, [(usize, &'a [Range<usize>]); 1]);

/// Pre-folded `[1288, 1536]` BF16 projection weights for one Qwen3.6 decoder layer.
pub(crate) struct FoldedProjection {
    w_rlin: Tensor,
    rank: i32,
}

impl FoldedProjection {
    /// Attempts to pre-fold `[1288, 1536]` BF16 weights for one TP4 Qwen3.6 decoder layer.
    ///
    /// Returns `Ok(None)` cleanly whenever the layer shape, TP degree, norm kind, or quantization
    /// scheme falls outside the exact dense BF16 TP4 contract.
    pub(crate) fn try_open(
        hidden_size: usize,
        moe: &SparseMoeConfig,
        mlp: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        post_attention_layernorm: &RmsNorm,
        out_proj_weight: Option<&Tensor>,
    ) -> Result<Option<Self>> {
        if !compute::properties().is_ok_and(|properties| properties.capability >= (9, 0))
            || mesh.tensor.parts != NRANKS
            || hidden_size != HIDDEN
            || moe.routed.num_experts != EXPERTS
            || moe.shared_expert_intermediate_size != SHARED_INTERMEDIATE
            || mlp.dtype() != DType::Bf16
            || !post_attention_layernorm.is_centred()
            || post_attention_layernorm.weight().dtype() != DType::Bf16
        {
            return Ok(None);
        }

        let Some(w_out) = out_proj_weight else {
            return Ok(None);
        };
        if w_out.dtype() != DType::Bf16 || w_out.shape() != [HIDDEN, CORE_K] {
            return Ok(None);
        }

        let gate = mlp.at("gate");
        let shared_gate = mlp.at("shared_expert_gate");
        let shared = mlp.at("shared_expert");
        let shared_gate_proj = shared.at("gate_proj");
        let shared_up_proj = shared.at("up_proj");

        if quantization.scheme(&gate)? != Scheme::Dense
            || quantization.scheme(&shared_gate)? != Scheme::Dense
            || quantization.scheme(&shared_gate_proj)? != Scheme::Dense
            || quantization.scheme(&shared_up_proj)? != Scheme::Dense
        {
            return Ok(None);
        }

        // Assemble `W_lin [1288, 2048]`:
        //   [router (256) | sg_pad (8) | rank0 (gate 128, up 128) | ... | rank3 (gate 128, up 128)]
        let router_run = 0..EXPERTS;
        let sg_runs: Vec<Range<usize>> = (0..GATE_STRIDE).map(|_| 0..1).collect();
        let rank_runs: [Range<usize>; NRANKS as usize] =
            std::array::from_fn(|r| r * LOCAL_SHARED..(r + 1) * LOCAL_SHARED);

        let mut parts: Vec<RowPart<'_>> = Vec::with_capacity(10);
        parts.push((gate.at("weight"), [(0, std::slice::from_ref(&router_run))]));
        parts.push((shared_gate.at("weight"), [(0, sg_runs.as_slice())]));
        for run in &rank_runs {
            let slice = std::slice::from_ref(run);
            parts.push((shared_gate_proj.at("weight"), [(0, slice)]));
            parts.push((shared_up_proj.at("weight"), [(0, slice)]));
        }
        let selected: Vec<(Weights<'_>, AxisRuns<'_>)> =
            parts.iter().map(|(w, sel)| (w.clone(), &sel[..])).collect();
        let w_lin = Weights::concat(&[RLIN_ROWS, HIDDEN], &selected)?;

        let rank = mesh.tensor.index as i32;
        let h0_slice_offset = rank * (SLICE_K as i32);
        let mut w_rlin = Tensor::new(&[RLIN_ROWS, RLIN_K], DType::Bf16);
        let fold = compute::module(
            ROUTE_LIN_SOURCE,
            &[("KERNEL", Value::Text("hlse_fold_route_lin_bf16"))],
        )?;
        compute::launch(
            &fold,
            Grid::new([RLIN_ROWS, FOLD_COL_TILES, 1]),
            &mut [
                Arg::Read(&w_lin),
                Arg::Read(post_attention_layernorm.weight()),
                Arg::Read(w_out),
                Arg::Write(&mut w_rlin),
                Arg::from(h0_slice_offset),
            ],
        )?;
        drop(w_lin);

        Ok(Some(Self { w_rlin, rank }))
    }

    /// Reserves the dedicated symmetric Lamport buffer on `Axis::Tensor` and returns it only when
    /// `tokens` and the activation/residual dtypes satisfy this fused path's contract.
    ///
    /// Reservation executes unconditionally before checking `tokens` or dtypes so every warmup /
    /// profile step reserves the buffer before CUDA-graph capture begins, eliminating any caller
    /// ordering hazard.
    pub(crate) fn symmetric_for(
        &self,
        tokens: usize,
        hidden_dtype: DType,
        stream_dtype: DType,
    ) -> Result<Option<collective::Symmetric>> {
        let Some(sym) = self.reserve_symmetric()? else {
            return Ok(None);
        };
        let eligible = tokens > 0
            && tokens <= MAX_TOKENS
            && sym.ranks == u64::from(NRANKS)
            && hidden_dtype == DType::Bf16
            && stream_dtype == DType::Bf16;
        Ok(eligible.then_some(sym))
    }

    fn reserve_symmetric(&self) -> Result<Option<collective::Symmetric>> {
        collective::symmetric(
            Axis::Tensor,
            SYMMETRIC_NAME,
            SYMMETRIC_BYTES,
            SYMMETRIC_LOCAL_BYTES,
            SENTINEL_FILL,
        )
    }

    /// Whether the consumer chooses and writes `routes`: a softmax over the 256 experts it
    /// holds the logits of, 8 renormalized routes a token.
    pub(crate) fn chooses(routes: &ChosenRoutes<'_>) -> bool {
        routes.experts == EXPERTS && routes.top == TOP && routes.renormalize
    }

    /// Executes the fused 2-kernel path (`out_proj + route_lin + shared_gu` direct Lamport publish
    /// followed by single-phase 12-warp Lamport AllReduce + AddRmsNorm + `combined` scaling).
    ///
    /// Updates `residual` in place (`h1 = sum_r(z_r @ W_out_r^T) + h0`) and returns
    /// `(out_norm [T, 2048], combined [T, 520])` in BF16. With `routes` ([`Self::chooses`]), the
    /// consumer also writes the step's routes into them.
    pub(crate) fn forward(
        &self,
        z_r: &Tensor,
        residual: &mut Tensor,
        w_out: &Tensor,
        norm: &RmsNorm,
        mut sym: collective::Symmetric,
        routes: Option<&mut ChosenRoutes<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let tokens = z_r.len();
        if tokens == 0 || tokens > MAX_TOKENS || sym.ranks != u64::from(NRANKS) {
            return Err(Error::new(format!(
                "route_lin requires 1..={MAX_TOKENS} tokens on {NRANKS} ranks, got {tokens} \
                 tokens on {} ranks",
                sym.ranks
            )));
        }
        let region_bytes = sym.unicast.len() as i64;

        // The publish kernel by token count. The 64-token kernel also takes the ring position of
        // its first token: a step of 65..=128 tokens launches it twice, rows `64..` second.
        let (publish_kernel, publish_grid, passes) = if tokens <= PUBLISH_N8_MAX_TOKENS {
            (
                "hlse_oproj_rlin_publish_bf16",
                Grid::linear(PUBLISH_N8_CTAS),
                None,
            )
        } else if tokens <= PUBLISH_N16_SINGLE_MAX_TOKENS {
            (
                "hlse_oproj_rlin_publish_32_bf16",
                Grid::linear(PUBLISH_N16_CTAS),
                None,
            )
        } else {
            (
                "hlse_oproj_rlin_publish_64_bf16",
                Grid::linear(PUBLISH_N16_CTAS),
                Some(tokens.div_ceil(PUBLISH_N16_PASS_TOKENS)),
            )
        };
        let publish =
            compute::module(ROUTE_LIN_SOURCE, &[("KERNEL", Value::Text(publish_kernel))])?;
        match passes {
            None => collective::launch(
                Axis::Tensor,
                &publish,
                publish_grid,
                &mut [
                    Arg::Read(z_r),
                    Arg::Read(residual),
                    Arg::Read(w_out),
                    Arg::Read(&self.w_rlin),
                    Arg::Write(&mut sym.multicast),
                    Arg::Write(&mut sym.peers),
                    Arg::Write(&mut sym.local),
                    Arg::from(region_bytes),
                    Arg::from(tokens as i32),
                    Arg::from(self.rank),
                ],
            )?,
            Some(passes) => {
                for pass in 0..passes {
                    let first = pass * PUBLISH_N16_PASS_TOKENS;
                    let count = PUBLISH_N16_PASS_TOKENS.min(tokens - first);
                    let z_pass = z_r.narrow(0, first, count)?;
                    let h0_pass = residual.narrow(0, first, count)?;
                    collective::launch(
                        Axis::Tensor,
                        &publish,
                        publish_grid,
                        &mut [
                            Arg::Read(&z_pass),
                            Arg::Read(&h0_pass),
                            Arg::Read(w_out),
                            Arg::Read(&self.w_rlin),
                            Arg::Write(&mut sym.multicast),
                            Arg::Write(&mut sym.peers),
                            Arg::Write(&mut sym.local),
                            Arg::from(region_bytes),
                            Arg::from(count as i32),
                            Arg::from(self.rank),
                            Arg::from(first as i32),
                        ],
                    )?;
                }
            }
        }

        let mut out_norm = Tensor::temporary(&[tokens, HIDDEN], DType::Bf16);
        let mut combined = Tensor::temporary(&[tokens, COMBINED_COLS], DType::Bf16);
        let ar_norm = compute::module(
            ROUTE_LIN_SOURCE,
            &[("KERNEL", Value::Text("hlse_lamport_ar_norm_rlin_bf16"))],
        )?;
        let mut arguments = vec![
            Arg::Write(residual),
            Arg::Read(norm.weight()),
            Arg::Write(&mut out_norm),
            Arg::Write(&mut combined),
            Arg::Write(&mut sym.unicast),
            Arg::Write(&mut sym.local),
            Arg::from(tokens as i32),
            Arg::from(norm.eps()),
        ];
        match routes {
            // An expert load the step does not count is unbound: a null pointer.
            Some(routes) => arguments.extend([
                Arg::read_bound(routes.slots),
                Arg::read_bound(&routes.live),
                match routes.load.is_bound() {
                    true => Arg::Write(&mut routes.load),
                    false => Arg::from(0),
                },
                Arg::Write(&mut routes.weights),
                Arg::Write(&mut routes.ids),
            ]),
            // No routes: five null route pointers.
            None => arguments.extend((0..5).map(|_| Arg::from(0))),
        }
        collective::launch(Axis::Tensor, &ar_norm, Grid::linear(tokens), &mut arguments)?;

        Ok((out_norm, combined))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_layout_constants_match_cuda_kernel_contract() {
        assert_eq!(RLIN_ROWS, 1288);
        assert_eq!(COMBINED_COLS, 520);
        assert_eq!(OUT_UINT4, 256);
        assert_eq!(ROUTER_GROUPS, 33);
        assert_eq!(SHARED_GU_GROUPS, 32);
        assert_eq!(ROUTER_F32_UINT4, 66);
        assert_eq!(SHARED_GU_F32_UINT4, 64);
        assert_eq!(PUBLISH_N8_CTAS, 417);
        assert_eq!(PUBLISH_N16_CTAS, 209);
        assert_eq!(TOKEN_UINT4, 386);
        assert_eq!(LANE_UINT4, 49_408);
        assert_eq!(SYMMETRIC_BYTES, 3 * 4 * 49_408 * 16);
    }
}
