//! Hyper-connections: a token carries `hc` streams of the hidden width between blocks, which
//! each sublayer reads through a learned weighted sum and writes back through a learned spread
//! (`Block.hc_mixes`, `hc_pre` and `hc_post` of the reference).
//!
//! ```text
//! mixes        = (flatten(h) · fnᵀ) · rsqrt(mean(flatten(h)²) + eps)       FP32
//! pre, post    = sigmoid(mixes · scale + base) + eps,  2 · sigmoid(·)
//! comb         = sinkhorn(softmax(mixes · scale + base))                    hc × hc
//! x            = Σ_i pre'_i · h_i;   sublayer output f
//! h'_j         = post_j · f + Σ_i comb[i, j] · h_i
//! ```
//!
//! Shares [`HyperStreams`] and [`SinkhornConfig`] with [`layers::nn`] while dispatching
//! DeepSeek-V4.1's custom Blackwell `sm_100a` fused Sinkhorn/RMSNorm/MXFP8 kernels.

use hlse::compute::{Started, collective};
use layers::nn::{Embedding, HyperStreams, RmsNorm, SinkhornConfig};
use layers::ops::{AllReduce, AllReduceArgs};
use layers::prelude::*;

use crate::kernels::{
    AllReduceHcPost, AllReduceHcPostArgs, AllReduceHcPostReduceNorm, AllReduceHcPostReduceNormArgs,
    AllReduceHcPostReduceNormQuant, AllReduceHcPostReduceNormQuantArgs, CombineRoutes,
    CombineRoutesArgs, DsparkReduceArgmax, DsparkReduceArgmaxArgs, HcEmbed, HcEmbedArgs, HcMix,
    HcMixArgs, HcMixOverlapArgs, HcPost, HcPostAddReduceNormQuant, HcPostAddReduceNormQuantArgs,
    HcPostArgs, HcPostReduceNormQuant, HcPostReduceNormQuantArgs, HcReduce, HcReduceArgs,
    HcReduceNormQuant, HcReduceNormQuantArgs, LamportAllGatherI32, LamportAllGatherI32Args,
    LamportAllReduce, LamportAllReduceArgs, LamportReduceArgmax, LamportReduceArgmaxArgs,
    MEGA_MOE_MAX_TOKENS, MegaMoeInputOffsets, capability_at_least, lamport_hc_fits,
    launch_add_bf16_f32, launch_hc_post_reduce_norm_stage_mega, narrow_spread_split,
    spread_is_overlapped, start_hc_mix,
};
use crate::linear::quantize;

/// The weights of one hyper-connection: its mixing projection, scales and biases.
pub struct Connection {
    /// `[mixes, hc · hidden]` FP32.
    weight: Tensor,
    /// `[3]`.
    scale: Tensor,
    /// `[mixes]`.
    base: Tensor,
}

impl Connection {
    /// The connection whose tensors are `<prefix>_fn`, `<prefix>_scale` and `<prefix>_base`
    /// at `weights` (`hc_attn`, `hc_ffn` of a block).
    pub fn new(weights: &Weights<'_>, prefix: &str, hc: usize, hidden: usize) -> Result<Self> {
        let layout = HyperStreams::new(hc, hidden);
        let mixes = layout.sinkhorn_mixes();
        let f32_weights = weights.with_dtype(DType::F32);
        let tensor = |suffix: &str, shape: &[usize]| {
            f32_weights
                .at(format!("{prefix}_{suffix}"))
                .tensor(shape, Parallel::None)
        };

        Ok(Self {
            weight: tensor("fn", &[mixes, layout.width()])?,
            scale: tensor("scale", &[3])?,
            base: tensor("base", &[mixes])?,
        })
    }
}

/// A connection's weights for a token's streams: `pre`, `post` and `comb`, FP32 `[tokens, (2 +
/// hc) · hc]`.
pub struct HcMixes {
    weights: Tensor,
    partial: Option<Tensor>,
}

/// Pre-normalized BF16 sublayer input alongside its per-32 MXFP8 `(codes, scales)`.
pub type NormQuant = (Tensor, Tensor, Tensor);

/// An MoE block's rank-local output whose routed rows are not yet summed: the shared expert's
/// FP32 output and each route's FP32 down-projected row (`ExpertDownAccum`).
///
/// The output is `accum[t] + routes[t · top + 0] + … + routes[t · top + top − 1]`, FP32 adds in
/// exactly this order, rounded once to BF16. Its consumer computes the sum where it reads the
/// rows: the fused HC all-reduce at its FP32 input load
/// ([`Streams::all_reduce_write_and_read_norm_quant`]), any other consumer through
/// [`RoutedSum::sum`]. Both give the same bits, whatever order the routes' rows were produced in.
pub struct RoutedSum {
    /// `[tokens, hidden]` FP32: this rank's share of the shared expert's output.
    pub accum: Tensor,
    /// `[tokens · top, hidden]` FP32: route `token · top + k`'s down-projected row.
    pub routes: Tensor,
    /// The routes of a token.
    pub top: usize,
}

impl RoutedSum {
    /// The summed rows, `[tokens, hidden]` BF16 ([`CombineRoutes`]).
    pub fn sum(&self) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[self.accum.len(), self.accum.width()], DType::Bf16);
        call::<CombineRoutes>(CombineRoutesArgs {
            accum: &self.accum,
            routes: &self.routes,
            top: self.top,
            out: &mut out,
        })?;
        Ok(out)
    }
}

/// A sublayer's rank-local output `f` before the tensor-parallel reduction the streams' fused
/// collectives perform ([`Streams::all_reduce_write_and_read_norm_quant`]).
pub enum Partial {
    /// `[tokens, hidden]` BF16 or FP32 rows.
    Rows(Tensor),
    /// `[tokens, hidden]` BF16 rows that the producer (`wo_b`,
    /// [`crate::linear::BlockScaled::local_quantized_publish`]) already stored into the Lamport
    /// data ring; only the fused HC all-reduce consumes it.
    Published(Tensor),
    /// An MoE block's shared-expert accumulator and its routed rows: the fused HC collective adds
    /// them in route order at its FP32 input load, every other consumer sums them first
    /// ([`Partial::into_rows`]), and both give the same bits.
    Routed(RoutedSum),
    /// A DEP MoE block's BF16 routed rows beside its FP32 shared-expert output: fused into
    /// `hc_post_reduce_norm_quant` with a single BF16 rounding before `hc_post`, or summed by
    /// [`Partial::into_rows`] when a non-fused consumer reads it.
    Added { rows: Tensor, add_f32: Tensor },
}

impl Partial {
    /// The summed `[tokens, hidden]` rows: the rows themselves, or a routed/added sum's BF16 rows.
    /// Fails for [`Partial::Published`] because only the fused Lamport HC all-reduce consumes
    /// rows already stored into the Lamport data ring.
    pub fn into_rows(self) -> Result<Tensor> {
        match self {
            Self::Rows(rows) => Ok(rows),
            Self::Published(_) => Err(Error::new(
                "the producer stored its output into the Lamport data ring, and only the fused \
                 HC all-reduce consumes it, which this batch cannot take",
            )),
            Self::Routed(sum) => sum.sum(),
            Self::Added { rows, add_f32 } => {
                let mut out = rows.like();
                launch_add_bf16_f32(&rows, &add_f32, &mut out)?;
                Ok(out)
            }
        }
    }

    /// Whether the producer already published the rows into the Lamport data ring.
    fn is_published(&self) -> bool {
        matches!(self, Self::Published(_))
    }

    /// The fused HC collective's operands: its input `f`, then the routed rows it adds to `f` and
    /// their count per row, or `none` (an unbound tensor) and 0 for plain or published rows.
    fn operands<'a>(&'a self, none: &'a Tensor) -> (&'a Tensor, &'a Tensor, usize) {
        match self {
            Self::Rows(rows) | Self::Published(rows) | Self::Added { rows, .. } => (rows, none, 0),
            Self::Routed(sum) => (&sum.accum, &sum.routes, sum.top),
        }
    }
}

/// DeepSeek-V4.1's Sinkhorn hyper-connection stream executor over [`SinkhornConfig`].
#[derive(Clone, Copy)]
pub struct Streams {
    config: SinkhornConfig,
}

impl Streams {
    /// Constructs a stream executor from shared [`SinkhornConfig`] parameters.
    pub const fn new(config: SinkhornConfig) -> Self {
        Self { config }
    }

    /// The streams of the tokens `ids`: each a copy of the token's row of `embedding`,
    /// `[tokens, hc, hidden]`, gathered once and written into every stream by one kernel.
    ///
    /// Errors when `embedding` is vocabulary-sharded, whose rows no rank holds whole.
    pub fn embed(&self, embedding: &Embedding, ids: &Tensor) -> Result<Tensor> {
        let table = embedding.table().ok_or_else(|| {
            Error::new("hyper-connection streams embed from a replicated embedding table")
        })?;
        let mut h = Tensor::temporary(
            &[ids.len(), self.config.streams.streams, table.width()],
            table.dtype(),
        );

        call::<HcEmbed>(HcEmbedArgs {
            ids,
            table,
            out: &mut h,
        })?;
        Ok(h)
    }

    /// The weights `connection` computes from the streams `h` `[tokens, hc, hidden]`.
    ///
    /// On Blackwell, a decode's few rows compute the mix and Sinkhorn kernels beside the forward:
    /// the spread returned holds their buffers, and [`Streams::start_spread`] starts them. Every
    /// other shape computes them in place.
    pub fn spread(&self, connection: &Connection, h: &Tensor) -> Result<HcMixes> {
        let mut weights = Tensor::temporary(&[h.len(), connection.weight.len()], DType::F32);
        let width = connection.weight.width();
        let mixes = connection.weight.len();
        if spread_is_overlapped(h.len(), width, mixes, h, &connection.weight)? {
            let padded = mixes.next_power_of_two().max(16) + 1;
            let (runs, _) = narrow_spread_split(h.len(), width)?;
            let partial = Tensor::temporary(&[runs, h.len(), padded], DType::F32);
            return Ok(HcMixes {
                weights,
                partial: Some(partial),
            });
        }

        call::<HcMix>(HcMixArgs {
            x: h,
            weight: &connection.weight,
            scale: &connection.scale,
            base: &connection.base,
            iterations: self.config.iterations,
            norm_eps: self.config.norm_eps,
            eps: self.config.eps,
            out: &mut weights,
        })?;
        Ok(HcMixes {
            weights,
            partial: None,
        })
    }

    /// Starts the kernels of a `spread` of `connection` over `h` that computes beside the forward
    /// ([`Streams::spread`]): the returned launch is waited for (`Started::wait`) before the
    /// spread's weights are read, and holds `h`, the connection's weights and the spread's
    /// buffers until then. `None` for a spread computed in place.
    pub fn start_spread<'a>(
        &self,
        connection: &'a Connection,
        h: &'a Tensor,
        spread: &'a mut HcMixes,
    ) -> Result<Option<Started<'a>>> {
        let Some(partial) = spread.partial.as_mut() else {
            return Ok(None);
        };
        start_hc_mix(HcMixOverlapArgs {
            x: h,
            weight: &connection.weight,
            scale: &connection.scale,
            base: &connection.base,
            iterations: self.config.iterations,
            norm_eps: self.config.norm_eps,
            eps: self.config.eps,
            partial,
            out: &mut spread.weights,
        })
        .map(Some)
    }

    /// A sublayer's input from the streams `h` `[tokens, hc, hidden]`, weighted by `pre`'s
    /// `pre`, or the first stream for none: `[tokens, hidden]` BF16.
    pub fn read(&self, h: &Tensor, pre: Option<&HcMixes>) -> Result<Tensor> {
        let mut x = Tensor::temporary(&[h.len(), h.width()], h.dtype());

        call::<HcReduce>(HcReduceArgs {
            weights: pre.map_or(h, |spread| &spread.weights),
            x: h,
            first: usize::from(pre.is_none()),
            out: &mut x,
        })?;
        Ok(x)
    }

    /// Fused `hc_reduce + rms_norm + quantize`: computes both the BF16 normalized sublayer input
    /// `x` and its MXFP8 `(codes, scales)` in one Blackwell `sm_100a` kernel when `hc == 4` and
    /// `hidden == 5120`, and through separate calls otherwise. `skip_x_out` elides the BF16
    /// `x_out` stores a caller does not read; `swizzle_scales` emits 1D NVIDIA
    /// `128x4 VEC32_UE8M0` scales with `127u` padding rows for single-group `Mxfp8Gemm`.
    pub fn read_norm_quant_opts(
        &self,
        h: &Tensor,
        pre: Option<&HcMixes>,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        if self.config.streams.streams == 4 && width == 5120 && h.dtype() == DType::Bf16 {
            let mut x = if skip_x_out {
                Tensor::temporary(&[1], DType::Bf16)
            } else {
                Tensor::temporary(&[tokens, width], DType::Bf16)
            };
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = if swizzle_scales {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::E8m0)
            };
            // The first sublayer has no spread and reads the first stream alone.
            call::<HcReduceNormQuant>(HcReduceNormQuantArgs {
                h,
                weights: pre.map(|spread| &spread.weights),
                gamma: norm.weight(),
                eps: norm.eps(),
                x_out: &mut x,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            return Ok((x, codes, scales));
        }

        let reduced = self.read(h, pre)?;
        let x = norm.forward(&reduced)?;
        let (codes, scales) = quantize(&x)?;
        Ok((x, codes, scales))
    }

    /// The streams after a sublayer whose output is `f` `[tokens, hidden]`, from the streams `h`
    /// it read and the spread its connection computed from them. Accepts either BF16 or FP32 `f`
    /// (fusing `cast(F32 -> BF16) + hc_post` when `f` is FP32 from `all_reduce`).
    pub fn write(&self, f: &Tensor, h: &Tensor, spread: &HcMixes) -> Result<Tensor> {
        let mut out = h.like();

        call::<HcPost>(HcPostArgs {
            f,
            residual: h,
            weights: &spread.weights,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Fused `hc_post + hc_reduce + rms_norm + quantize` over a rank-local [`Partial`] with no
    /// tensor-parallel reduction: fuses `Partial::Added { rows, add_f32 }` (DEP routed BF16 +
    /// shared FP32) directly into `HcPostReduceNormQuant` when `hc == 4` and `hidden == 5120`.
    pub fn write_partial_and_read_norm_quant_opts(
        &self,
        f: Partial,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        if let Partial::Added { rows, add_f32 } = f {
            let width = h.width();
            if self.config.streams.streams == 4
                && width == 5120
                && rows.dtype() == DType::Bf16
                && add_f32.dtype() == DType::F32
                && h.dtype() == DType::Bf16
            {
                return self.launch_write_and_read_norm_quant(
                    &rows,
                    Some(&add_f32),
                    h,
                    spread,
                    norm,
                    skip_x_out,
                    swizzle_scales,
                );
            }
            let summed = Partial::Added { rows, add_f32 }.into_rows()?;
            return self.write_and_read_norm_quant_opts(
                &summed,
                h,
                spread,
                norm,
                skip_x_out,
                swizzle_scales,
            );
        }
        let rows = f.into_rows()?;
        self.write_and_read_norm_quant_opts(&rows, h, spread, norm, skip_x_out, swizzle_scales)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_write_and_read_norm_quant(
        &self,
        f_bf16: &Tensor,
        add_f32: Option<&Tensor>,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        let mut h_out = h.like();
        let mut x_out = if skip_x_out {
            Tensor::temporary(&[1], DType::Bf16)
        } else {
            Tensor::temporary(&[tokens, width], DType::Bf16)
        };
        let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
        let mut scales = if swizzle_scales {
            Tensor::temporary(
                &[tokens.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
                DType::E8m0,
            )
        } else {
            Tensor::temporary(&[tokens, width / 32], DType::E8m0)
        };
        if let Some(add_f32) = add_f32 {
            call::<HcPostAddReduceNormQuant>(HcPostAddReduceNormQuantArgs {
                f: f_bf16,
                add_f32,
                residual: h,
                weights: &spread.weights,
                gamma: norm.weight(),
                eps: norm.eps(),
                h_out: &mut h_out,
                x_out: &mut x_out,
                codes: &mut codes,
                scales: &mut scales,
            })?;
        } else {
            call::<HcPostReduceNormQuant>(HcPostReduceNormQuantArgs {
                f: f_bf16,
                residual: h,
                weights: &spread.weights,
                gamma: norm.weight(),
                eps: norm.eps(),
                h_out: &mut h_out,
                x_out: &mut x_out,
                codes: &mut codes,
                scales: &mut scales,
            })?;
        }
        Ok((h_out, x_out, codes, scales))
    }

    /// Fused `hc_post + hc_reduce + rms_norm + quantize`: updates the hyper-connection streams
    /// `h_out` from `(f, h, spread)` and computes the next sublayer's BF16 normalized input `x`
    /// and MXFP8 `(codes, scales)` in one Blackwell `sm_100a` kernel when `hc == 4` and
    /// `hidden == 5120`, converting an FP32 `f` to BF16 first so TP1 and `tokens > 2457` paths
    /// stay single-launch. `skip_x_out` and `swizzle_scales` are
    /// [`Self::read_norm_quant_opts`]'s.
    pub fn write_and_read_norm_quant_opts(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let width = h.width();
        if self.config.streams.streams == 4
            && width == 5120
            && matches!(f.dtype(), DType::Bf16 | DType::F32)
            && h.dtype() == DType::Bf16
        {
            let cast_f = if f.dtype() == DType::F32 {
                Some(f.to_dtype(DType::Bf16)?)
            } else {
                None
            };
            let f_bf16 = cast_f.as_ref().unwrap_or(f);
            return self.launch_write_and_read_norm_quant(
                f_bf16,
                None,
                h,
                spread,
                norm,
                skip_x_out,
                swizzle_scales,
            );
        }

        let h_out = self.write(f, h, spread)?;
        let (x_out, codes, scales) =
            self.read_norm_quant_opts(&h_out, Some(spread), norm, skip_x_out, swizzle_scales)?;
        Ok((h_out, x_out, codes, scales))
    }

    /// Fused `hc_post + hc_reduce + rms_norm + quantize` writing FP8 activations, row-major UE8M0
    /// scales, and UTCCP-swizzled `shared_l1_sf` directly into DeepGEMM MegaMoE's symmetric
    /// `sym.unicast` buffer with `live` padding-row masking. Returns `Ok(None)` when the fused
    /// Blackwell `sm_100a` kernel preconditions do not hold so the caller falls back cleanly to
    /// [`Self::write_and_read_norm_quant_opts`].
    #[allow(clippy::too_many_arguments)]
    pub fn write_and_read_norm_stage_mega(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        sym: &mut collective::Symmetric,
        live: Option<&Tensor>,
        offsets: MegaMoeInputOffsets,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let (tokens, width) = (h.len(), h.width());
        if tokens == 0
            || tokens > MEGA_MOE_MAX_TOKENS
            || self.config.streams.streams != 4
            || width != 5120
            || !matches!(f.dtype(), DType::Bf16 | DType::F32)
            || h.dtype() != DType::Bf16
            || norm.weight().dtype() != DType::Bf16
            || !capability_at_least(10, 0)?
        {
            return Ok(None);
        }
        let cast_f = if f.dtype() == DType::F32 {
            Some(f.to_dtype(DType::Bf16)?)
        } else {
            None
        };
        let f_bf16 = cast_f.as_ref().unwrap_or(f);
        let mut h_out = h.like();
        let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
        launch_hc_post_reduce_norm_stage_mega(
            f_bf16,
            h,
            &spread.weights,
            norm.weight(),
            norm.eps(),
            &mut h_out,
            &mut x_out,
            sym,
            live,
            offsets,
        )?;
        Ok(Some((h_out, x_out)))
    }

    /// Fused `AllReduce + hc_post + hc_reduce + rms_norm + quantize` over a rank-local sublayer
    /// output `f` `[tokens, hidden]`: BF16 or FP32 rows, Lamport-ring [`Partial::Published`] rows,
    /// or an MoE's [`RoutedSum`]. Callers without tensor-parallel reduction call
    /// [`Self::write_and_read_norm_quant_opts`] instead.
    ///
    /// - When the tensor axis has the Lamport module's symmetric buffers (`hc == 4`,
    ///   `hidden == 5120`), launches [`AllReduceHcPostReduceNormQuant`] (zero-barrier Lamport
    ///   rings for decode batches, fused two-shot automatically chunked across the 24 MiB window
    ///   for prefill), which adds a routed sum's rows at its input load.
    /// - Otherwise sums a routed sum's rows ([`Partial::into_rows`]), reduces `f` in place via
    ///   `layers::ops::AllReduce` and runs [`Self::write_and_read_norm_quant_opts`].
    ///
    /// `skip_x_out` is for callers that do not consume BF16 `x_out`; `swizzle_scales` for callers
    /// that feed `codes`/`scales` straight into single-group `Mxfp8Gemm` (1D NVIDIA `128x4`
    /// `VEC32_UE8M0` scales with `127u` padding rows).
    pub fn all_reduce_write_and_read_norm_quant(
        &self,
        f: Partial,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let published = f.is_published();
        let (tokens, width) = (h.len(), h.width());
        let none = Tensor::unbound();
        let (rows, routes, top) = f.operands(&none);
        if self.config.streams.streams == 4
            && width == 5120
            && (rows.dtype() == DType::Bf16 || routes.is_bound())
            && h.dtype() == DType::Bf16
            && lamport_hc_fits(Axis::Tensor, tokens, width)?
        {
            let mut h_out = h.like();
            let mut x_out = if skip_x_out {
                Tensor::temporary(&[1], DType::Bf16)
            } else {
                Tensor::temporary(&[tokens, width], DType::Bf16)
            };
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = if swizzle_scales {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::E8m0)
            };
            call::<AllReduceHcPostReduceNormQuant>(AllReduceHcPostReduceNormQuantArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: &spread.weights,
                gamma: norm.weight(),
                eps: norm.eps(),
                published: usize::from(published),
                h_out: &mut h_out,
                x_out: &mut x_out,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            return Ok((h_out, x_out, codes, scales));
        }

        let mut f = f.into_rows()?;
        if f.dtype() == DType::F32 {
            // Preserve full FP32 precision across the tensor-parallel sum (used by TEP4 where
            // opposite-sign routed expert partials sit on different ranks) before the single BF16
            // rounding in `write_and_read_norm_quant_opts`.
            call::<AllReduce>(AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut f,
            })?;
            return self.write_and_read_norm_quant_opts(
                &f,
                h,
                spread,
                norm,
                skip_x_out,
                swizzle_scales,
            );
        }
        call::<AllReduce>(AllReduceArgs {
            axis: Axis::Tensor.code() as usize,
            x: &mut f,
        })?;
        self.write_and_read_norm_quant_opts(&f, h, spread, norm, skip_x_out, swizzle_scales)
    }

    /// Fused `AllReduce + hc_post` over a rank-local sublayer output `f` `[tokens, hidden]` (used
    /// immediately before Engram layers that consume `h_out` directly without norm+quant), a
    /// routed sum's rows added or summed as in [`Self::all_reduce_write_and_read_norm_quant`].
    pub fn all_reduce_write(
        &self,
        f: Partial,
        h: &Tensor,
        spread: &HcMixes,
        reduces: bool,
    ) -> Result<Tensor> {
        if !reduces {
            return self.write(&f.into_rows()?, h, spread);
        }
        let (tokens, width) = (h.len(), h.width());
        let none = Tensor::unbound();
        let (rows, routes, top) = f.operands(&none);
        if self.config.streams.streams == 4
            && width == 5120
            && (rows.dtype() == DType::Bf16 || routes.is_bound())
            && h.dtype() == DType::Bf16
            && lamport_hc_fits(Axis::Tensor, tokens, width)?
        {
            let mut h_out = h.like();
            call::<AllReduceHcPost>(AllReduceHcPostArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: &spread.weights,
                h_out: &mut h_out,
            })?;
            return Ok(h_out);
        }

        let mut f = f.into_rows()?;
        if f.dtype() == DType::F32 {
            call::<AllReduce>(AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut f,
            })?;
            return self.write(&f, h, spread);
        }
        lamport_all_reduce(&mut f)?;
        self.write(&f, h, spread)
    }

    /// Fused `AllReduce + hc_post + hc_reduce + rms_norm` over the final block's rank-local FFN
    /// output `f` `[tokens, hidden]`, skipping the dead `[tokens, hc, hidden]` `h_out` write; a
    /// routed sum's rows are added or summed as in [`Self::all_reduce_write_and_read_norm_quant`].
    pub fn all_reduce_write_and_read_norm(
        &self,
        f: Partial,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        reduces: bool,
    ) -> Result<Tensor> {
        if !reduces {
            let h_out = self.write(&f.into_rows()?, h, spread)?;
            let x = self.read(&h_out, Some(spread))?;
            return norm.forward(&x);
        }
        let (tokens, width) = (h.len(), h.width());
        let none = Tensor::unbound();
        let (rows, routes, top) = f.operands(&none);
        if self.config.streams.streams == 4
            && width == 5120
            && (rows.dtype() == DType::Bf16 || routes.is_bound())
            && h.dtype() == DType::Bf16
            && lamport_hc_fits(Axis::Tensor, tokens, width)?
        {
            let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
            call::<AllReduceHcPostReduceNorm>(AllReduceHcPostReduceNormArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: &spread.weights,
                gamma: norm.weight(),
                eps: norm.eps(),
                x_out: &mut x_out,
            })?;
            return Ok(x_out);
        }

        let mut f = f.into_rows()?;
        let h_out = if f.dtype() == DType::F32 {
            call::<AllReduce>(AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut f,
            })?;
            self.write(&f, h, spread)?
        } else {
            lamport_all_reduce(&mut f)?;
            self.write(&f, h, spread)?
        };
        let x = self.read(&h_out, Some(spread))?;
        norm.forward(&x)
    }
}

/// In-place BF16 tensor-parallel all-reduce through the zero-barrier 3-ring NVSwitch Multimem
/// Lamport data ring when the tensor axis has the Lamport module's symmetric buffer and the
/// tensor fits a ring slot, falling back to `layers::ops::AllReduce`.
pub fn lamport_all_reduce(x: &mut Tensor) -> Result<()> {
    call::<LamportAllReduce>(LamportAllReduceArgs {
        axis: Axis::Tensor.code() as usize,
        x,
    })
}

/// Zero-barrier 3-ring NVSwitch Multimem Lamport tensor-parallel all-gather for `I32` index
/// tensors (valid indices `>= -1` never collide with data-ring sentinel `0x80008000`), falling
/// back to `collective::all_gather` when the tensor axis has no Lamport symmetric buffer or the
/// shards do not fit a ring slot.
pub fn lamport_all_gather_i32(local: &Tensor, out: &mut Tensor) -> Result<()> {
    call::<LamportAllGatherI32>(LamportAllGatherI32Args {
        axis: Axis::Tensor.code() as usize,
        local,
        out,
    })
}

/// Distributed greedy argmax reduction over rank-local `[rows, 2]` I32 `(f32_bits, global_idx)`
/// pairs through the dedicated zero-barrier 3-ring NVSwitch Multimem Lamport argmax ring when
/// `ranks > 1` and the tensor axis has the Lamport module's symmetric buffer and the rows fit a
/// ring slot, falling back to `all_gather` + `DsparkReduceArgmax`.
pub fn lamport_reduce_argmax(local_best: &Tensor, ranks: usize, vocab: usize) -> Result<Tensor> {
    let rows = local_best.len();
    let mut out_tok = Tensor::temporary(&[rows], DType::U32);
    if ranks <= 1 {
        call::<DsparkReduceArgmax>(DsparkReduceArgmaxArgs {
            all_best: local_best,
            out_tok: &mut out_tok,
            ranks: 1,
            vocab,
        })?;
    } else {
        call::<LamportReduceArgmax>(LamportReduceArgmaxArgs {
            axis: Axis::Tensor.code() as usize,
            local_best,
            ranks,
            vocab,
            out_tok: &mut out_tok,
        })?;
    }
    Ok(out_tok)
}
