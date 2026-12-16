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
    CombineRoutesArgs, DsparkReduceArgmax, DsparkReduceArgmaxArgs, HcEmbed, HcEmbedArgs,
    HcFinalNormArgs, HcMix, HcMixArgs, HcMixOverlapArgs, HcPost, HcPostAddReduceNormQuant,
    HcPostAddReduceNormQuantArgs, HcPostArgs, HcPostReduceNormQuant, HcPostReduceNormQuantArgs,
    HcReduce, HcReduceArgs, HcReduceNormQuant, HcReduceNormQuantArgs, HcWeights,
    LamportAllGatherI32, LamportAllGatherI32Args, LamportAllReduce, LamportAllReduceArgs,
    LamportReduceArgmax, LamportReduceArgmaxArgs, MEGA_MOE_MAX_TOKENS, MegaMhcOpArgs,
    MegaMoeInputOffsets, capability_at_least, lamport_hc_fits, launch_add_bf16_f32,
    launch_hc_post_reduce_norm_final, launch_hc_post_reduce_norm_stage_mega, launch_hc_post_split,
    launch_mega_mhc, mega_mhc_num_splits, mega_mhc_scratch_bytes, narrow_spread_split,
    spread_is_overlapped, start_hc_mix, supports_mega_mhc,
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

/// Backing layout of [`HcMixes`]: either packed `[tokens, 24]` FP32 (from `HcMix` /
/// `hc_spread_overlap`) or split `[tokens, 4] / [tokens, 4] / [tokens, 16]` FP32 (direct output
/// of Blackwell `sm100_mega_mhc_impl`, consumed zero-copy by the next boundary).
enum HcMixStorage {
    Packed(Tensor),
    Split {
        pre: Tensor,
        post: Tensor,
        comb: Tensor,
    },
}

enum PackedWeights<'a> {
    Borrowed(&'a Tensor),
    Owned(Tensor),
}

impl PackedWeights<'_> {
    fn as_tensor(&self) -> &Tensor {
        match self {
            Self::Borrowed(t) => t,
            Self::Owned(t) => t,
        }
    }
}

/// A connection's weights for a token's streams: `pre`, `post` and `comb`.
pub struct HcMixes {
    storage: HcMixStorage,
    partial: Option<Tensor>,
}

impl HcMixes {
    fn packed_weights(&self) -> Result<PackedWeights<'_>> {
        match &self.storage {
            HcMixStorage::Packed(weights) => Ok(PackedWeights::Borrowed(weights)),
            HcMixStorage::Split { pre, post, comb } => {
                let out = layers::ops::concat(&[pre, post, comb], 1)?;
                Ok(PackedWeights::Owned(out))
            }
        }
    }

    fn mega_mhc_inputs(&self) -> (&Tensor, &Tensor, &Tensor, usize, usize, usize, usize, usize) {
        match &self.storage {
            HcMixStorage::Packed(weights) => (weights, weights, weights, 96, 96, 96, 16, 32),
            HcMixStorage::Split { pre, post, comb } => (pre, post, comb, 16, 16, 64, 0, 0),
        }
    }

    /// Borrowed `pre` weight tensor (`[tokens, 4]` for `Split`, `[tokens, 24]` for `Packed`)
    /// for `HcReduceNormQuant` without triggering `concat` (`_copy_strided`).
    fn pre_tensor(&self) -> &Tensor {
        match &self.storage {
            HcMixStorage::Packed(weights) => weights,
            HcMixStorage::Split { pre, .. } => pre,
        }
    }

    fn as_hc_weights(&self) -> HcWeights<'_> {
        match &self.storage {
            HcMixStorage::Packed(weights) => HcWeights::Packed(weights),
            HcMixStorage::Split { pre, post, comb } => HcWeights::Split { pre, post, comb },
        }
    }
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
                storage: HcMixStorage::Packed(weights),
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
            storage: HcMixStorage::Packed(weights),
            partial: None,
        })
    }

    /// Computes `connection`'s mix and Sinkhorn weights synchronously on the main stream without
    /// using the branch stream (used when the branch stream is already busy overlapping a
    /// cross-rank symmetric Engram exchange).
    pub fn spread_inline(&self, connection: &Connection, h: &Tensor) -> Result<HcMixes> {
        let mut weights = Tensor::temporary(&[h.len(), connection.weight.len()], DType::F32);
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
            storage: HcMixStorage::Packed(weights),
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
        let HcMixStorage::Packed(weights) = &mut spread.storage else {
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
            out: weights,
        })
        .map(Some)
    }

    /// A sublayer's input from the streams `h` `[tokens, hc, hidden]`, weighted by `pre`'s
    /// `pre`, or the first stream for none: `[tokens, hidden]` BF16.
    pub fn read(&self, h: &Tensor, pre: Option<&HcMixes>) -> Result<Tensor> {
        let mut x = Tensor::temporary(&[h.len(), h.width()], h.dtype());
        let packed = pre.map(HcMixes::packed_weights).transpose()?;

        call::<HcReduce>(HcReduceArgs {
            weights: packed.as_ref().map_or(h, PackedWeights::as_tensor),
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
        self.read_norm_quant_with_layout(h, pre, norm, skip_x_out, swizzle_scales, false)
    }

    /// Like [`Self::read_norm_quant_opts`], additionally emitting DeepGEMM MN-major
    /// `[width / 128, align128(tokens)]` U32 scales directly when `mn_major_u32_scales` is true
    /// (eliminating standalone `deepgemm_repack_sfa` on L0/L2/L14/DSpark-0 `wq_kv`) and reading
    /// split `pre [tokens, 4]` tensors zero-copy without `concat`.
    pub fn read_norm_quant_with_layout(
        &self,
        h: &Tensor,
        pre: Option<&HcMixes>,
        norm: &RmsNorm,
        skip_x_out: bool,
        swizzle_scales: bool,
        mn_major_u32_scales: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        if self.config.streams.streams == 4 && width == 5120 && h.dtype() == DType::Bf16 {
            let mut x = if skip_x_out {
                Tensor::temporary(&[1], DType::Bf16)
            } else {
                Tensor::temporary(&[tokens, width], DType::Bf16)
            };
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = if mn_major_u32_scales {
                Tensor::temporary(&[width / 128, tokens.next_multiple_of(128)], DType::U32)
            } else if swizzle_scales {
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
                weights: pre.map(HcMixes::pre_tensor),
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
        if let HcMixStorage::Split { post, comb, .. } = &spread.storage
            && launch_hc_post_split(f, h, post, comb, &mut out)?
        {
            return Ok(out);
        }
        let packed = spread.packed_weights()?;

        call::<HcPost>(HcPostArgs {
            f,
            residual: h,
            weights: packed.as_tensor(),
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Fused final-boundary `hc_post + hc_reduce + rms_norm + quantize` for unsharded (`!reduces`)
    /// drafter final layers: reads split `(pre, post, comb)` weights zero-copy and skips writing
    /// the dead `[tokens, 4, 5120]` `h_out` streams and BF16 `x_out`.
    pub fn write_and_read_norm_final_quant(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &HcMixes,
        norm: &RmsNorm,
        swizzle_scales: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        if self.config.streams.streams == 4
            && width == 5120
            && matches!(f.dtype(), DType::Bf16 | DType::F32)
            && h.dtype() == DType::Bf16
            && capability_at_least(10, 0)?
        {
            let cast_f = if f.dtype() == DType::F32 {
                Some(f.to_dtype(DType::Bf16)?)
            } else {
                None
            };
            let f_bf16 = cast_f.as_ref().unwrap_or(f);
            let mut x_out = Tensor::temporary(&[1], DType::Bf16);
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = if swizzle_scales {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[tokens, width / 32], DType::E8m0)
            };
            launch_hc_post_reduce_norm_final(HcFinalNormArgs {
                f: f_bf16,
                residual: h,
                weights: spread.as_hc_weights(),
                gamma: norm.weight(),
                eps: norm.eps(),
                x_out: &mut x_out,
                quant: Some((&mut codes, &mut scales)),
            })?;
            return Ok((codes, scales));
        }
        let (_h_next, _x, codes, scales) =
            self.write_and_read_norm_quant_opts(f, h, spread, norm, true, swizzle_scales)?;
        Ok((codes, scales))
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
        let packed = spread.packed_weights()?;
        if let Some(add_f32) = add_f32 {
            call::<HcPostAddReduceNormQuant>(HcPostAddReduceNormQuantArgs {
                f: f_bf16,
                add_f32,
                residual: h,
                weights: packed.as_tensor(),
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
                weights: packed.as_tensor(),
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
        let packed = spread.packed_weights()?;
        launch_hc_post_reduce_norm_stage_mega(
            f_bf16,
            h,
            packed.as_tensor(),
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

    /// Persistent Blackwell `sm_100a` Mega-mHC boundary (`sm100_mega_mhc_impl`) targeting
    /// DeepGEMM MegaMoE: fuses `hc_post + next_connection mix/Sinkhorn + hc_reduce + rms_norm +
    /// MXFP8/UTCCP staging into sym.unicast` into one single kernel with zero side-stream
    /// `hc_mix` launches and zero per-launch barrier memsets.
    pub fn write_and_read_norm_mega_mhc_stage_mega(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &HcMixes,
        next: (&Connection, &RmsNorm),
        sym: &mut collective::Symmetric,
        offsets: MegaMoeInputOffsets,
    ) -> Result<Option<(Tensor, Tensor, HcMixes)>> {
        let (next_connection, norm) = next;
        let (tokens, width) = (h.len(), h.width());
        if tokens == 0
            || tokens > MEGA_MOE_MAX_TOKENS
            || !matches!(f.dtype(), DType::Bf16 | DType::F32)
            || h.dtype() != DType::Bf16
            || norm.weight().dtype() != DType::Bf16
            || !supports_mega_mhc(tokens, self.config.streams.streams, width)?
        {
            return Ok(None);
        }
        let cast_f = if f.dtype() == DType::F32 {
            Some(f.to_dtype(DType::Bf16)?)
        } else {
            None
        };
        let f_bf16 = cast_f.as_ref().unwrap_or(f);
        let sms = crate::kernels::device_sms()?;
        let splits = mega_mhc_num_splits(tokens, width, sms);
        let scratch_bytes = mega_mhc_scratch_bytes(tokens, splits);

        let mut h_out = h.like();
        let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
        let mut new_pre = Tensor::temporary(&[tokens, 4], DType::F32);
        let mut new_post = Tensor::temporary(&[tokens, 4], DType::F32);
        let mut new_comb = Tensor::temporary(&[tokens, 16], DType::F32);
        let mut scratch = Tensor::temporary(&[scratch_bytes], DType::U8);

        let (
            prev_mix,
            post_mix,
            comb_mix,
            prev_stride,
            post_stride,
            comb_stride,
            post_off,
            comb_off,
        ) = spread.mega_mhc_inputs();
        launch_mega_mhc(MegaMhcOpArgs {
            x: f_bf16,
            residual: h,
            prev_mix,
            post_mix,
            comb_mix,
            fn_weight: &next_connection.weight,
            mix_scales: &next_connection.scale,
            mix_bases: &next_connection.base,
            norm_weight: norm.weight(),
            new_residual: &mut h_out,
            new_prev_mix: &mut new_pre,
            new_post_mix: &mut new_post,
            new_comb_mix: &mut new_comb,
            y_bf16: &mut x_out,
            y_fp8: Some(&mut sym.unicast),
            y_primary_sf: None,
            y_shared_sf: None,
            scratch: &mut scratch,
            prev_stride_bytes: prev_stride,
            post_stride_bytes: post_stride,
            comb_stride_bytes: comb_stride,
            post_byte_offset: post_off,
            comb_byte_offset: comb_off,
            y_primary_sf_stride_token: width / 128,
            y_primary_sf_stride_word: 1,
            y_shared_sf_stride_word: offsets.shared_sf_tokens,
            y_fp8_byte_offset: offsets.input_token_bytes,
            y_primary_sf_byte_offset: offsets.input_sf_bytes,
            y_shared_sf_byte_offset: offsets.shared_l1_sf_bytes,
            store_bf16: 1,
            store_fp8: 1,
            sf_block_m: offsets.block_m,
            sinkhorn_iters: self.config.iterations,
            hc_norm_eps: self.config.norm_eps,
            hc_pre_eps: self.config.eps,
            hc_post_scale: 2.0,
            sinkhorn_eps: self.config.eps,
            norm_eps: norm.eps(),
            norm_scale: 1.0,
        })?;
        drop(scratch);
        let next_spread = HcMixes {
            storage: HcMixStorage::Split {
                pre: new_pre,
                post: new_post,
                comb: new_comb,
            },
            partial: None,
        };
        Ok(Some((h_out, x_out, next_spread)))
    }

    /// Persistent Blackwell `sm_100a` Mega-mHC boundary (`sm100_mega_mhc_impl`) emitting standalone
    /// MXFP8 `(codes, scales)` (either DeepGEMM MN-major `U32 [hidden/128, aligned_m]` when
    /// `mn_major_u32_scales` is set, or row-major `E8m0 [tokens, hidden/32]` for `BlockLinear`)
    /// alongside `next_connection`'s fused `(pre, post, comb)` spread.
    pub fn write_and_read_norm_mega_mhc_quant(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &HcMixes,
        next: (&Connection, &RmsNorm),
        skip_x_out: bool,
        mn_major_u32_scales: bool,
    ) -> Result<Option<(Tensor, NormQuant, HcMixes)>> {
        let (next_connection, norm) = next;
        let (tokens, width) = (h.len(), h.width());
        if tokens == 0
            || !matches!(f.dtype(), DType::Bf16 | DType::F32)
            || h.dtype() != DType::Bf16
            || norm.weight().dtype() != DType::Bf16
            || !supports_mega_mhc(tokens, self.config.streams.streams, width)?
        {
            return Ok(None);
        }
        let cast_f = if f.dtype() == DType::F32 {
            Some(f.to_dtype(DType::Bf16)?)
        } else {
            None
        };
        let f_bf16 = cast_f.as_ref().unwrap_or(f);
        let sms = crate::kernels::device_sms()?;
        let splits = mega_mhc_num_splits(tokens, width, sms);
        let scratch_bytes = mega_mhc_scratch_bytes(tokens, splits);

        let mut h_out = h.like();
        // `sm100_mega_mhc_impl` always materializes intermediate `x1` into `y_bf16` even when
        // `store_bf16 == 0` skips the final normalized BF16 writeback.
        let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
        let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
        let (mut scales, stride_token, stride_word) = if mn_major_u32_scales {
            let aligned_rows = tokens.next_multiple_of(128);
            (
                Tensor::temporary(&[width / 128, aligned_rows], DType::U32),
                1usize,
                aligned_rows,
            )
        } else {
            (
                Tensor::temporary(&[tokens, width / 32], DType::E8m0),
                width / 128,
                1usize,
            )
        };
        let mut new_pre = Tensor::temporary(&[tokens, 4], DType::F32);
        let mut new_post = Tensor::temporary(&[tokens, 4], DType::F32);
        let mut new_comb = Tensor::temporary(&[tokens, 16], DType::F32);
        let mut scratch = Tensor::temporary(&[scratch_bytes], DType::U8);

        let (
            prev_mix,
            post_mix,
            comb_mix,
            prev_stride,
            post_stride,
            comb_stride,
            post_off,
            comb_off,
        ) = spread.mega_mhc_inputs();
        launch_mega_mhc(MegaMhcOpArgs {
            x: f_bf16,
            residual: h,
            prev_mix,
            post_mix,
            comb_mix,
            fn_weight: &next_connection.weight,
            mix_scales: &next_connection.scale,
            mix_bases: &next_connection.base,
            norm_weight: norm.weight(),
            new_residual: &mut h_out,
            new_prev_mix: &mut new_pre,
            new_post_mix: &mut new_post,
            new_comb_mix: &mut new_comb,
            y_bf16: &mut x_out,
            y_fp8: Some(&mut codes),
            y_primary_sf: Some(&mut scales),
            y_shared_sf: None,
            scratch: &mut scratch,
            prev_stride_bytes: prev_stride,
            post_stride_bytes: post_stride,
            comb_stride_bytes: comb_stride,
            post_byte_offset: post_off,
            comb_byte_offset: comb_off,
            y_primary_sf_stride_token: stride_token,
            y_primary_sf_stride_word: stride_word,
            y_shared_sf_stride_word: 0,
            y_fp8_byte_offset: 0,
            y_primary_sf_byte_offset: 0,
            y_shared_sf_byte_offset: 0,
            store_bf16: usize::from(!skip_x_out),
            store_fp8: 1,
            sf_block_m: 0,
            sinkhorn_iters: self.config.iterations,
            hc_norm_eps: self.config.norm_eps,
            hc_pre_eps: self.config.eps,
            hc_post_scale: 2.0,
            sinkhorn_eps: self.config.eps,
            norm_eps: norm.eps(),
            norm_scale: 1.0,
        })?;
        drop(scratch);
        let next_spread = HcMixes {
            storage: HcMixStorage::Split {
                pre: new_pre,
                post: new_post,
                comb: new_comb,
            },
            partial: None,
        };
        Ok(Some((h_out, (x_out, codes, scales), next_spread)))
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
            let packed = spread.packed_weights()?;
            call::<AllReduceHcPostReduceNormQuant>(AllReduceHcPostReduceNormQuantArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: packed.as_tensor(),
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
            let packed = spread.packed_weights()?;
            call::<AllReduceHcPost>(AllReduceHcPostArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: packed.as_tensor(),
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
            let rows = f.into_rows()?;
            let (tokens, width) = (h.len(), h.width());
            if self.config.streams.streams == 4
                && width == 5120
                && matches!(rows.dtype(), DType::Bf16 | DType::F32)
                && h.dtype() == DType::Bf16
                && capability_at_least(10, 0)?
            {
                let cast_f = if rows.dtype() == DType::F32 {
                    Some(rows.to_dtype(DType::Bf16)?)
                } else {
                    None
                };
                let f_bf16 = cast_f.as_ref().unwrap_or(&rows);
                let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
                launch_hc_post_reduce_norm_final(HcFinalNormArgs {
                    f: f_bf16,
                    residual: h,
                    weights: spread.as_hc_weights(),
                    gamma: norm.weight(),
                    eps: norm.eps(),
                    x_out: &mut x_out,
                    quant: None,
                })?;
                return Ok(x_out);
            }
            let h_out = self.write(&rows, h, spread)?;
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
            let packed = spread.packed_weights()?;
            call::<AllReduceHcPostReduceNorm>(AllReduceHcPostReduceNormArgs {
                axis: Axis::Tensor.code() as usize,
                f: rows,
                routes,
                top,
                residual: h,
                weights: packed.as_tensor(),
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
