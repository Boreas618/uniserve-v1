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

use evoserve::compute::Started;
use layers::nn::{HyperStreams, RmsNorm, SinkhornConfig};
use layers::ops::{AllReduce, AllReduceArgs};
use layers::prelude::*;

use crate::kernels::{
    AllReduceHcPost, AllReduceHcPostArgs, AllReduceHcPostReduceNorm, AllReduceHcPostReduceNormArgs,
    AllReduceHcPostReduceNormQuant, AllReduceHcPostReduceNormQuantArgs, CombineRoutes,
    CombineRoutesArgs, DsparkReduceArgmax, DsparkReduceArgmaxArgs, HcExpand, HcExpandArgs, HcPost,
    HcPostArgs, HcPostReduceNormQuant, HcPostReduceNormQuantArgs, HcReduce, HcReduceArgs,
    HcReduceNormQuant, HcReduceNormQuantArgs, HcSpread, HcSpreadArgs, HcSpreadOverlapArgs,
    LamportAllGatherI32, LamportAllGatherI32Args, LamportAllReduce, LamportAllReduceArgs,
    LamportReduceArgmax, LamportReduceArgmaxArgs, lamport_hc_fits, narrow_spread_split,
    spread_is_overlapped, start_hc_spread,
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
pub struct Spread {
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
    /// An MoE block's shared-expert accumulator and its routed rows: the fused HC collective adds
    /// them in route order at its FP32 input load, every other consumer sums them first
    /// ([`Partial::into_rows`]), and both give the same bits.
    Routed(RoutedSum),
}

impl Partial {
    /// The summed `[tokens, hidden]` rows: the rows themselves, or a routed sum's BF16 rows
    /// ([`RoutedSum::sum`]).
    pub fn into_rows(self) -> Result<Tensor> {
        match self {
            Self::Rows(rows) => Ok(rows),
            Self::Routed(sum) => sum.sum(),
        }
    }

    /// The fused HC collective's operands: its input `f`, then the routed rows it adds to `f` and
    /// their count per row, or `none` (an unbound tensor) and 0 for plain rows.
    fn operands<'a>(&'a self, none: &'a Tensor) -> (&'a Tensor, &'a Tensor, usize) {
        match self {
            Self::Rows(rows) => (rows, none, 0),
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

    /// The streams of the embeddings `x` `[tokens, hidden]`: each a copy of the row.
    pub fn expand(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = Tensor::temporary(
            &[x.len(), self.config.streams.streams, x.width()],
            x.dtype(),
        );

        call::<HcExpand>(HcExpandArgs { x, out: &mut h })?;
        Ok(h)
    }

    /// The weights `connection` computes from the streams `h` `[tokens, hc, hidden]`.
    ///
    /// On Blackwell, a decode's few rows compute the mix and Sinkhorn kernels beside the forward:
    /// the spread returned holds their buffers, and [`Streams::start_spread`] starts them. Every
    /// other shape computes them in place.
    pub fn spread(&self, connection: &Connection, h: &Tensor) -> Result<Spread> {
        let mut weights = Tensor::temporary(&[h.len(), connection.weight.len()], DType::F32);
        let width = connection.weight.width();
        let mixes = connection.weight.len();
        if spread_is_overlapped(h.len(), width, mixes, h, &connection.weight)? {
            let padded = mixes.next_power_of_two().max(16) + 1;
            let (runs, _) = narrow_spread_split(h.len(), width)?;
            let partial = Tensor::temporary(&[runs, h.len(), padded], DType::F32);
            return Ok(Spread {
                weights,
                partial: Some(partial),
            });
        }

        call::<HcSpread>(HcSpreadArgs {
            x: h,
            weight: &connection.weight,
            scale: &connection.scale,
            base: &connection.base,
            iterations: self.config.iterations,
            norm_eps: self.config.norm_eps,
            eps: self.config.eps,
            out: &mut weights,
        })?;
        Ok(Spread {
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
        spread: &'a mut Spread,
    ) -> Result<Option<Started<'a>>> {
        let Some(partial) = spread.partial.as_mut() else {
            return Ok(None);
        };
        start_hc_spread(HcSpreadOverlapArgs {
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
    pub fn read(&self, h: &Tensor, pre: Option<&Spread>) -> Result<Tensor> {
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
    /// `hidden == 5120`, falling back to separate calls otherwise.
    pub fn read_norm_quant(
        &self,
        h: &Tensor,
        pre: Option<&Spread>,
        norm: &RmsNorm,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.read_norm_quant_opts(h, pre, norm, false, false)
    }

    /// Variant of [`Self::read_norm_quant`] with optional `skip_x_out` (elides dead BF16 `x_out`
    /// stores) and `swizzle_scales` (emits 1D NVIDIA `128x4 VEC32_UE8M0` scales with `127u`
    /// padding rows for single-group `Mxfp8Gemm`).
    pub fn read_norm_quant_opts(
        &self,
        h: &Tensor,
        pre: Option<&Spread>,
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
                    DType::U8,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::U8)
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
    pub fn write(&self, f: &Tensor, h: &Tensor, spread: &Spread) -> Result<Tensor> {
        let mut out = h.like();

        call::<HcPost>(HcPostArgs {
            f,
            residual: h,
            weights: &spread.weights,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Fused `hc_post + hc_reduce + rms_norm + quantize`: updates the hyper-connection streams
    /// `h_out` from `(f, h, spread)` and immediately computes the next sublayer's BF16 normalized
    /// input `x` and MXFP8 `(codes, scales)` in one Blackwell `sm_100a` kernel when `hc == 4`,
    /// `hidden == 5120`, and `f` is BF16.
    pub fn write_and_read_norm_quant(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &Spread,
        norm: &RmsNorm,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        self.write_and_read_norm_quant_opts(f, h, spread, norm, false, false)
    }

    /// Variant of [`Self::write_and_read_norm_quant`] with optional `skip_x_out` and
    /// `swizzle_scales`. Converts FP32 `f` to BF16 before launching the fused kernel when `hc == 4`
    /// and `hidden == 5120` so TP1 and `tokens > 2457` paths stay single-launch.
    pub fn write_and_read_norm_quant_opts(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &Spread,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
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
                    DType::U8,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::U8)
            };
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
            return Ok((h_out, x_out, codes, scales));
        }

        let h_out = self.write(f, h, spread)?;
        let (x_out, codes, scales) =
            self.read_norm_quant_opts(&h_out, Some(spread), norm, skip_x_out, swizzle_scales)?;
        Ok((h_out, x_out, codes, scales))
    }

    /// Fused `AllReduce + hc_post + hc_reduce + rms_norm + quantize` over a rank-local sublayer
    /// output `f` `[tokens, hidden]`: BF16 or FP32 rows, or an MoE's [`RoutedSum`]:
    /// - When `reduces` is true, the tensor axis has the Lamport module's symmetric buffers and the
    ///   batch fits them (`hc == 4`, `hidden == 5120`, BF16 payload `<= 24 MiB`), launches
    ///   [`AllReduceHcPostReduceNormQuant`] (zero-barrier Lamport rings for decode batches,
    ///   single-launch fused two-shot for prefill), which adds a routed sum's rows at its input
    ///   load.
    /// - Otherwise sums a routed sum's rows ([`Partial::into_rows`]), reduces `f` in place via
    ///   `layers::ops::AllReduce` and runs [`Self::write_and_read_norm_quant`].
    ///
    /// `skip_x_out` is for callers that do not consume BF16 `x_out`; `swizzle_scales` for callers
    /// that feed `codes`/`scales` straight into single-group `Mxfp8Gemm` (1D NVIDIA `128x4`
    /// `VEC32_UE8M0` scales with `127u` padding rows). `published` states that the producer of
    /// `f` (`wo_b`, [`crate::linear::BlockScaled::local_quantized_publish`]) already stored it
    /// into the Lamport data ring, which only the fused collective consumes: the launch fails
    /// rather than reduce `f` another way.
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_write_and_read_norm_quant(
        &self,
        f: Partial,
        h: &Tensor,
        spread: &Spread,
        norm: &RmsNorm,
        reduces: bool,
        skip_x_out: bool,
        swizzle_scales: bool,
        published: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        if !reduces {
            return self.write_and_read_norm_quant_opts(
                &f.into_rows()?,
                h,
                spread,
                norm,
                skip_x_out,
                swizzle_scales,
            );
        }
        let (tokens, width) = (h.len(), h.width());
        let none = Tensor::unbound();
        let (rows, routes, top) = f.operands(&none);
        if self.config.streams.streams == 4
            && width == 5120
            && matches!(rows.dtype(), DType::Bf16 | DType::F32)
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
                    DType::U8,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::U8)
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
        if published {
            return Err(Error::new(
                "the producer stored its output into the Lamport data ring, and only the fused \
                 HC all-reduce consumes it, which this batch cannot take",
            ));
        }

        let mut f = f.into_rows()?;
        if f.dtype() == DType::F32 {
            let mut bf16 = f.to_dtype(DType::Bf16)?;
            call::<AllReduce>(AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut bf16,
            })?;
            return self.write_and_read_norm_quant_opts(
                &bf16,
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
        spread: &Spread,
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
            && matches!(rows.dtype(), DType::Bf16 | DType::F32)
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
            let mut bf16 = f.to_dtype(DType::Bf16)?;
            lamport_all_reduce(&mut bf16)?;
            return self.write(&bf16, h, spread);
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
        spread: &Spread,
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
            && matches!(rows.dtype(), DType::Bf16 | DType::F32)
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
            let mut bf16 = f.to_dtype(DType::Bf16)?;
            lamport_all_reduce(&mut bf16)?;
            self.write(&bf16, h, spread)?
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
