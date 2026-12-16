//! A linear map whose weight the checkpoint stores in E4M3 with one E8M0 scale a 32 × 32 block
//! (`<name>.weight`, `<name>.scale`), or in BF16: the reference's `Linear`.
//!
//! An E4M3 map multiplies already-quantized E4M3 activations (per 32 channels at a power-of-two
//! scale) by the block-scaled weight via MXFP8 tensor-core products; a BF16 map delegates to the
//! base's cuBLASLt `Gemm` operator with FP32 accumulation.

use hlse::compute::collective;
use layers::ops::{
    AllReduceArgmax, AllReduceArgmaxArgs, Gemm, GemmArgs, IndexSelect, IndexSelectArgs, Mxfp8Gemm,
    Mxfp8GemmArgs, VocabUnpad, VocabUnpadArgs,
};
use layers::prelude::*;

use crate::kernels::{
    BlockLinear, BlockLinearArgs, BlockLinearPublish, BlockLinearPublishArgs, BlockLinearQuant,
    BlockLinearQuantArgs, DEEPGEMM_MIN_FEATURES, DeepGemmBatchedQuant, DeepGemmBatchedQuantArgs,
    DeepGemmLinear, DeepGemmLinearArgs, DeepGemmPackWeightScales, DeepGemmPackWeightScalesArgs,
    DsparkReduceArgmax, DsparkReduceArgmaxArgs, H64_BLK, H64_DIM, H64_GROUPS, H64_HEADS,
    H64_WO_A_GROUP_K, LocalArgmax, LocalArgmaxArgs, PermuteH64WoA, PermuteH64WoAArgs,
    PermuteH64WqB, PermuteH64WqBArgs, Quantize, QuantizeArgs, capability_at_least,
    deepgemm_linear_eligible, device_sms, lamport_publish_fits, supports_tcgen05_sm10x,
};

/// Quantizes `x` `[rows, width]` BF16 to E4M3 codes `[rows, width]` and E8M0 exponent scales
/// `[rows, width / 32]` E8M0, once per shared activation tensor.
pub fn quantize(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = (x.len(), x.width());
    let mut codes = Tensor::temporary(&[rows, width], DType::Fp8);
    let mut scales = Tensor::temporary(&[rows, width / 32], DType::E8m0);

    call::<Quantize>(QuantizeArgs {
        x,
        codes: &mut codes,
        scales: &mut scales,
    })?;
    Ok((codes, scales))
}

/// Quantizes `x` `[rows, width]` BF16 directly into 1D `128×4` pre-swizzled `VEC32_UE8M0` scales
/// when `rows > 16` on `sm_100+` (`Mxfp8Gemm` path, skipping `swizzle_a_scale`), or 2D row-major
/// scales for `rows <= 16` (`BlockLinear` path).
pub fn quantize_swizzled(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = (x.len(), x.width());
    let mut codes = Tensor::temporary(&[rows, width], DType::Fp8);
    let use_swz = rows > 16
        && width.is_multiple_of(32)
        && x.dtype() == DType::Bf16
        && capability_at_least(10, 0).unwrap_or(false);
    let mut scales = if use_swz {
        Tensor::temporary(
            &[rows.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
            DType::E8m0,
        )
    } else {
        Tensor::temporary(&[rows, width / 32], DType::E8m0)
    };
    call::<Quantize>(QuantizeArgs {
        x,
        codes: &mut codes,
        scales: &mut scales,
    })?;
    Ok((codes, scales))
}

/// A linear map on one rank.
pub struct BlockScaled {
    /// `[out_features, in_features]` E4M3 or BF16, as this rank holds it.
    weight: Tensor,
    /// `[out / 32, in / 32]` E8M0 for an E4M3 weight.
    scale: Option<Tensor>,
    /// `scale` as the MXFP8 product reads it without arranging it per call, one row per weight
    /// row in the 128x4 scale atom ([`Mxfp8Gemm::WEIGHT_SCALES`], `[ceil128(out) · ceil4(in /
    /// 32)]` E8M0), arranged once as the weight loads: the single-group products of more rows than
    /// `BlockLinear` serves read it. `None` for a map read by its caller (`from_parts`).
    product_scale: Option<Tensor>,
    /// Pre-packed DeepGEMM MN-major `[in / 128, out]` U32 weight scales for 2SM `cta_group::2`
    /// dense MXFP8 projections (`wq_b`, `wo_b`, `engram.wkv`, `dspark.main_proj`, `indexer.wq_b`).
    dg_scale: Option<Box<Tensor>>,
    /// Whether the output is this rank's partial sum, which the group adds.
    reduces: bool,
    /// Whether this linear's FP8 weight and scales were offline-permuted at `Model::open` into the
    /// H64 32-dim interleaved attention layout (`[16_blk32, 64_h, 32_d]` for `wq_b` rows or
    /// `[8_g, rank, 16_blk32, 8_h, 32_d]` for `wo_a` columns).
    interleaved_h64: bool,
}

impl BlockScaled {
    /// The map at `weights` from `input` to `output` features, sharded as `parallel` states.
    pub fn new(
        weights: Weights<'_>,
        input: usize,
        output: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        Self::new_grouped(weights, input, output, 1, parallel)
    }

    /// Grouped linear map (`groups >= 1` independent `[output / groups, input]` weight blocks on
    /// this rank, e.g. `wo_a`). Pre-packs DeepGEMM MN-major U32 weight scales at load time in the
    /// exact `[groups * (input / 128), output / groups]` layout consumed by `DeepGemmLinear`
    /// (`groups == 1`) or `DeepGemmBatchedQuant` (`groups == 8`).
    pub fn new_grouped(
        weights: Weights<'_>,
        input: usize,
        output: usize,
        groups: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let weight = weights.at("weight").tensor(&[output, input], parallel)?;
        let scales = weights.with_dtype(DType::E8m0).at("scale");
        let (scale, product_scale, dg_scale) = match weight.dtype() {
            DType::Fp8 => {
                let scale = scales.tensor(&[output / 32, input / 32], parallel)?;
                let arranged = scales
                    .layout(Mxfp8Gemm::WEIGHT_SCALES)
                    .tensor(&[output / 32, input / 32], parallel)?;
                let elements = arranged.shape().iter().product();
                let shard_out = weight.len();
                let shard_in = weight.width();
                let groups = groups.max(1);
                let n_g = shard_out / groups;
                let dg_eligible = if groups == 1 {
                    shard_out >= DEEPGEMM_MIN_FEATURES
                        && shard_out.is_multiple_of(256)
                        && shard_in.is_multiple_of(128)
                } else {
                    groups == 8
                        && shard_out.is_multiple_of(groups)
                        && n_g.is_multiple_of(256)
                        && shard_in.is_multiple_of(128)
                };
                let dg_scale = if dg_eligible
                    && scale.len() == shard_out / 32
                    && scale.width() == shard_in / 32
                    && supports_tcgen05_sm10x().unwrap_or(false)
                {
                    let mut packed = Tensor::new(&[groups * (shard_in / 128), n_g], DType::U32);
                    call::<DeepGemmPackWeightScales>(DeepGemmPackWeightScalesArgs {
                        scale: &scale,
                        out: &mut packed,
                    })?;
                    Some(Box::new(packed))
                } else {
                    None
                };
                (Some(scale), Some(arranged.reshape(&[elements])?), dg_scale)
            }
            _ => (None, None, None),
        };

        Ok(Self {
            weight,
            scale,
            product_scale,
            dg_scale,
            reduces: matches!(parallel, Parallel::Row(split) if split.parts > 1),
            interleaved_h64: false,
        })
    }

    /// Permutes the leading `64 * 512` rows of an already-assembled FP8 `wq_b` (including merged
    /// `[36864, 1280]` `wq_b + indexer.wq_b` where trailing indexer rows stay verbatim) into the
    /// H64 32-dim interleaved layout on Blackwell `sm_100a`.
    pub fn from_parts_interleaved_h64_q(raw_weight: Tensor, raw_scale: Tensor) -> Result<Self> {
        let rows = raw_weight.len();
        let k_dim = raw_weight.width();
        if raw_weight.dtype() != DType::Fp8
            || raw_scale.dtype() != DType::E8m0
            || rows < H64_HEADS * H64_DIM
            || !rows.is_multiple_of(H64_BLK)
            || !k_dim.is_multiple_of(H64_BLK)
            || !supports_tcgen05_sm10x().unwrap_or(false)
        {
            return Self::from_parts(raw_weight, Some(raw_scale));
        }
        let mut weight = Tensor::new(&raw_weight.shape(), DType::Fp8);
        let mut scale = Tensor::new(&raw_scale.shape(), DType::E8m0);
        call::<PermuteH64WqB>(PermuteH64WqBArgs {
            raw_weight: &raw_weight,
            raw_scale: &raw_scale,
            weight: &mut weight,
            scale: &mut scale,
        })?;
        drop((raw_weight, raw_scale));
        let mut linear = Self::from_parts(weight, Some(scale))?;
        linear.interleaved_h64 = true;
        Ok(linear)
    }

    /// Loads an unsharded 64-head `wq_b` (`output == 64 * 512`) with 0-ULP load-time row
    /// permutation `[64_h, 16_blk32, 32_d, K] -> [16_blk32, 64_h, 32_d, K]` on Blackwell
    /// `sm_100a` FP8 checkpoints, falling back to [`Self::new`] when preconditions do not hold.
    pub fn new_interleaved_h64_q(
        weights: Weights<'_>,
        input: usize,
        output: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let unsharded = matches!(parallel, Parallel::None)
            || matches!(parallel, Parallel::Column(split) if split.parts == 1);
        if !unsharded
            || output != H64_HEADS * H64_DIM
            || !input.is_multiple_of(H64_BLK)
            || !supports_tcgen05_sm10x().unwrap_or(false)
        {
            return Self::new(weights, input, output, parallel);
        }
        let raw_weight = weights.at("weight").tensor(&[output, input], parallel)?;
        if raw_weight.dtype() != DType::Fp8 {
            return Self::from_parts(raw_weight, None);
        }
        let raw_scale = weights
            .with_dtype(DType::E8m0)
            .at("scale")
            .tensor(&[output / H64_BLK, input / H64_BLK], parallel)?;
        Self::from_parts_interleaved_h64_q(raw_weight, raw_scale)
    }

    /// Loads an unsharded 8-group `wo_a` (`groups == 8, input == 4096`) with 0-ULP load-time
    /// column permutation `[8_g, rank, 8_h, 16_blk32, 32_d] -> [8_g, rank, 16_blk32, 8_h, 32_d]`
    /// on Blackwell `sm_100a` FP8 checkpoints, falling back to [`Self::new_grouped`] when
    /// preconditions do not hold.
    pub fn new_interleaved_h64_wo_a(
        weights: Weights<'_>,
        input: usize,
        output: usize,
        groups: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let unsharded = matches!(parallel, Parallel::None)
            || matches!(parallel, Parallel::Column(split) if split.parts == 1);
        if !unsharded
            || groups != H64_GROUPS
            || input != H64_WO_A_GROUP_K
            || !output.is_multiple_of(H64_GROUPS * H64_BLK)
            || !supports_tcgen05_sm10x().unwrap_or(false)
        {
            return Self::new_grouped(weights, input, output, groups, parallel);
        }
        let raw_weight = weights.at("weight").tensor(&[output, input], parallel)?;
        if raw_weight.dtype() != DType::Fp8 {
            return Self::from_parts(raw_weight, None);
        }
        let raw_scale = weights
            .with_dtype(DType::E8m0)
            .at("scale")
            .tensor(&[output / H64_BLK, input / H64_BLK], parallel)?;
        let mut weight = Tensor::new(&raw_weight.shape(), DType::Fp8);
        let mut scale = Tensor::new(&raw_scale.shape(), DType::E8m0);
        call::<PermuteH64WoA>(PermuteH64WoAArgs {
            raw_weight: &raw_weight,
            raw_scale: &raw_scale,
            weight: &mut weight,
            scale: &mut scale,
        })?;
        drop((raw_weight, raw_scale));
        let n_g = output / H64_GROUPS;
        let dg_scale = if n_g.is_multiple_of(256) && input.is_multiple_of(128) {
            let mut packed = Tensor::new(&[H64_GROUPS * (input / 128), n_g], DType::U32);
            call::<DeepGemmPackWeightScales>(DeepGemmPackWeightScalesArgs {
                scale: &scale,
                out: &mut packed,
            })?;
            Some(Box::new(packed))
        } else {
            None
        };
        Ok(Self {
            weight,
            scale: Some(scale),
            product_scale: None,
            dg_scale,
            reduces: false,
            interleaved_h64: true,
        })
    }

    /// The map of `weight` and its `scale`, read by the caller, whole on this rank.
    pub fn from_parts(weight: Tensor, scale: Option<Tensor>) -> Result<Self> {
        Self::from_parts_arranged(weight, scale, None)
    }

    /// The map of `weight`, its `scale`, and optional load-arranged 1D `Mxfp8Gemm::WEIGHT_SCALES`
    /// (`product_scale`) so large-M `Mxfp8Gemm` dispatches skip per-call weight-scale swizzling.
    pub fn from_parts_arranged(
        weight: Tensor,
        scale: Option<Tensor>,
        product_scale: Option<Tensor>,
    ) -> Result<Self> {
        let dg_scale = if weight.dtype() == DType::Fp8
            && let Some(ref sc) = scale
            && weight.len() >= DEEPGEMM_MIN_FEATURES
            && weight.len().is_multiple_of(256)
            && weight.width().is_multiple_of(128)
            && sc.dtype() == DType::E8m0
            && sc.len() == weight.len() / 32
            && sc.width() == weight.width() / 32
            && supports_tcgen05_sm10x().unwrap_or(false)
        {
            let mut packed = Tensor::new(&[weight.width() / 128, weight.len()], DType::U32);
            call::<DeepGemmPackWeightScales>(DeepGemmPackWeightScalesArgs {
                scale: sc,
                out: &mut packed,
            })?;
            Some(Box::new(packed))
        } else {
            None
        };
        Ok(Self {
            weight,
            scale,
            product_scale,
            dg_scale,
            reduces: false,
            interleaved_h64: false,
        })
    }

    /// Whether this linear's FP8 weights and scales are stored in the H64 32-dim interleaved
    /// attention layout (`new_interleaved_h64_q` / `new_interleaved_h64_wo_a`).
    pub fn is_interleaved_h64(&self) -> bool {
        self.interleaved_h64
    }

    /// The output features on this rank.
    pub fn features(&self) -> usize {
        self.weight.len()
    }

    /// Whether this linear reduces its partial output across the tensor-parallel group.
    pub fn reduces(&self) -> bool {
        self.reduces
    }

    /// Raw `(weight, scale)` tensors when this linear is E4M3 block-scaled.
    pub fn quantized_parts(&self) -> Option<(&Tensor, &Tensor)> {
        self.scale.as_ref().map(|scale| (&self.weight, scale))
    }

    /// Whether this linear stores block-scaled E4M3 weights.
    pub fn is_fp8(&self) -> bool {
        self.scale.is_some()
    }

    /// Whether a single-group BF16 forward of `rows` tokens on this linear will dispatch to 2SM
    /// `DeepGemmLinear` (consuming pre-packed MN-major `[K / 128, align128(rows)]` U32 scales
    /// directly without `deepgemm_repack_sfa_sm100`).
    pub fn uses_deepgemm(&self, rows: usize) -> Result<bool> {
        Ok(self.dg_scale.is_some()
            && supports_tcgen05_sm10x().unwrap_or(false)
            && deepgemm_linear_eligible(rows, self.features(), self.weight.width(), device_sms()?))
    }

    /// Whether [`Self::local_quantized_publish`] for `(axis, rows)` falls through to 2SM
    /// `DeepGemmLinear` rather than taking the Lamport `BlockLinearPublish` epilogue.
    pub fn uses_deepgemm_publish(&self, axis: Axis, rows: usize) -> Result<bool> {
        let takes_lamport_publish = self.reduces
            && rows > 0
            && self.features() == 5120
            && self.weight.width() == 2048
            && self
                .scale
                .as_ref()
                .is_some_and(|s| s.len() == self.features() / 32)
            && supports_tcgen05_sm10x()?
            && lamport_publish_fits(axis, rows)?;
        if takes_lamport_publish {
            return Ok(false);
        }
        self.uses_deepgemm(rows)
    }

    /// Whether [`Self::forward_quantized_to_mxfp8`] for `(rows, groups, mn_major_u32)` dispatches
    /// to 2SM `DeepGemmBatchedQuant` (`op=2`, emitting MN-major U32 `out_scales` consumed
    /// zero-repack by downstream `DeepGemmLinear` `wo_b`).
    pub fn uses_deepgemm_batched_quant(
        &self,
        rows: usize,
        groups: usize,
        mn_major_u32: bool,
    ) -> Result<bool> {
        // Smallest Blackwell 2SM `DeepGemmBatchedQuant` MMA M-tile (`BLOCK_M = 32`).
        const DEEPGEMM_BATCHED_MIN_BM: usize = 32;
        let Some(scale) = &self.scale else {
            return Ok(false);
        };
        if self.reduces || groups != 8 || rows == 0 || !supports_tcgen05_sm10x().unwrap_or(false) {
            return Ok(false);
        }
        let columns = self.features() / groups;
        let depth = self.weight.width();
        let shape_ok = columns.is_multiple_of(256)
            && depth.is_multiple_of(128)
            && scale.len() == groups * (columns / 32);
        if !shape_ok {
            return Ok(false);
        }
        // Above `BLOCK_LINEAR_MAX_ROWS`, always use 2SM `DeepGemmBatchedQuant` (prefill).
        // Within decode/verify (`rows <= BLOCK_LINEAR_MAX_ROWS`), route to 2SM
        // `DeepGemmBatchedQuant` once `rows > DEEPGEMM_BATCHED_MIN_BM` and downstream `wo_b`
        // consumes MN-major U32 scales, avoiding 1SM `BlockLinearQuant`'s split-K FP32 partials
        // and second launch.
        Ok(rows > crate::kernels::BLOCK_LINEAR_MAX_ROWS
            || (mn_major_u32 && rows > DEEPGEMM_BATCHED_MIN_BM))
    }

    /// Local E4M3 `codes · weightᵀ` over `groups` groups fused with per-32 MXFP8 quantization
    /// of the BF16-rounded output (`wo_a -> wo_b`), eliminating the intermediate BF16 tensor
    /// and standalone `quantize` launch. When `mn_major_u32` is true, emits DeepGEMM MN-major
    /// `[features / 128, align128(rows)]` U32 scales directly to eliminate `repack_sfa`.
    pub fn forward_quantized_to_mxfp8(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        groups: usize,
        mn_major_u32: bool,
    ) -> Result<(Tensor, Tensor)> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "forward_quantized_to_mxfp8 called on a non-FP8 BlockScaled linear",
            ));
        };
        let rows = codes.len();
        let depth = codes.width() / groups.max(1);
        let columns = self.features() / groups.max(1);
        // Prefer 2SM `DeepGemmBatchedQuant` (`wo_a`, zero FP32 split-K partials, emitting MN-major
        // U32 `out_scales` consumed zero-repack by downstream `DeepGemmLinear` `wo_b`) whenever
        // `uses_deepgemm_batched_quant` holds.
        if self.uses_deepgemm_batched_quant(rows, groups, mn_major_u32)? {
            let mut out_codes = Tensor::temporary(&[rows, self.features()], DType::Fp8);
            let mut out_scales = Tensor::temporary(
                &[self.features() / 128, rows.next_multiple_of(128)],
                DType::U32,
            );
            let b_scale = match self.dg_scale.as_deref() {
                Some(packed)
                    if packed.dtype() == DType::U32
                        && packed.len() == groups * (depth / 128)
                        && packed.width() == columns =>
                {
                    packed
                }
                _ => scale,
            };
            call::<DeepGemmBatchedQuant>(DeepGemmBatchedQuantArgs {
                codes,
                a_scale,
                weight: &self.weight,
                scale: b_scale,
                groups,
                out_codes: &mut out_codes,
                out_scales: &mut out_scales,
            })?;
            return Ok((out_codes, out_scales));
        }
        // Otherwise use 1SM `BlockLinearQuant` up to `BLOCK_LINEAR_MAX_ROWS`.
        let max_fused_rows = if supports_tcgen05_sm10x().unwrap_or(false) {
            crate::kernels::BLOCK_LINEAR_MAX_ROWS
        } else {
            16usize
        };
        if !self.reduces
            && rows > 0
            && rows <= max_fused_rows
            && groups > 1
            && columns.is_multiple_of(128)
            && depth.is_multiple_of(128)
            && scale.len() == groups * (columns / 32)
        {
            let mut out_codes = Tensor::temporary(&[rows, self.features()], DType::Fp8);
            // Emit MN-major U32 scales directly when downstream `wo_b` runs 2SM `DeepGemmLinear`
            // (eliminating 43 `repack_sfa` launches/step); else 1D 128x4 swizzled E8M0 when
            // `rows > 16` (`BlockLinear`/`Mxfp8Gemm`), or 2D E8M0 for `rows <= 16`.
            let tcgen05 = supports_tcgen05_sm10x().unwrap_or(false);
            let emit_mn_major = mn_major_u32 && self.features().is_multiple_of(128) && tcgen05;
            let swizzle_scales =
                !emit_mn_major && rows > 16 && self.features().is_multiple_of(32) && tcgen05;
            let mut out_scales = if emit_mn_major {
                Tensor::temporary(
                    &[self.features() / 128, rows.next_multiple_of(128)],
                    DType::U32,
                )
            } else if swizzle_scales {
                Tensor::temporary(
                    &[rows.next_multiple_of(128) * (self.features() / 32).next_multiple_of(4)],
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[rows, self.features() / 32], DType::E8m0)
            };
            call::<BlockLinearQuant>(BlockLinearQuantArgs {
                codes,
                a_scale,
                weight: &self.weight,
                scale,
                groups,
                out_codes: &mut out_codes,
                out_scales: &mut out_scales,
            })?;
            return Ok((out_codes, out_scales));
        }
        let out = self.forward_quantized(codes, a_scale, groups, DType::Bf16)?;
        quantize_swizzled(&out)
    }

    /// Local `x · weightᵀ` over `groups` groups without tensor-parallel reduction.
    pub fn local(&self, x: &Tensor, groups: usize, dtype: DType) -> Result<Tensor> {
        if let Some(scale) = &self.scale {
            let (codes, a_scale) = if groups == 1 && matches!(dtype, DType::Bf16 | DType::F32) {
                quantize_swizzled(x)?
            } else {
                quantize(x)?
            };
            return self.local_quantized(&codes, &a_scale, scale, groups, dtype, false);
        }

        if groups != 1 {
            return Err(Error::new(format!(
                "grouped BF16 linear over {groups} groups is unsupported"
            )));
        }
        let mut out = Tensor::temporary(&[x.len(), self.features()], dtype);
        call::<Gemm>(GemmArgs::nxk(x, &self.weight, &mut out))?;
        Ok(out)
    }

    /// Local E4M3 `codes · weightᵀ` over 1 group for `wo_b` (`width == 5120, depth == 2048`),
    /// fusing NVSwitch Lamport `multimem.st` publish directly into the epilogue whenever the step
    /// fits the Lamport ring lane and the device's multiprocessor 1-shot cluster capacity
    /// (`rows <= 16` WarpSplitK `op=6` with 2D scales; `rows > 16` `tcgen05` `op=8` or split-K
    /// `op=9+10` with 1D swizzled scales) on Blackwell SM10x (`returns (out, true)`), or falling
    /// back to standard local linear (`returns (out, false)`).
    pub fn local_quantized_publish(
        &self,
        axis: Axis,
        codes: &Tensor,
        a_scale: &Tensor,
    ) -> Result<(Tensor, bool)> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "local_quantized_publish called on a non-FP8 BlockScaled linear",
            ));
        };
        let rows = codes.len();
        let depth = codes.width();
        let scale_layout_ok =
            (rows <= 16 && a_scale.shape().len() == 2) || (rows > 16 && a_scale.shape().len() == 1);
        if self.reduces
            && rows > 0
            && self.features() == 5120
            && depth == 2048
            && scale_layout_ok
            && codes.dtype() == DType::Fp8
            && a_scale.dtype() == DType::E8m0
            && scale.len() == self.features() / 32
            && supports_tcgen05_sm10x()?
            && lamport_publish_fits(axis, rows)?
        {
            let mut out = Tensor::temporary(&[rows, self.features()], DType::Bf16);
            call::<BlockLinearPublish>(BlockLinearPublishArgs {
                axis: axis.code() as usize,
                codes,
                a_scale,
                weight: &self.weight,
                scale,
                out: &mut out,
            })?;
            return Ok((out, true));
        }
        let out = self.local_quantized(codes, a_scale, scale, 1, DType::Bf16, false)?;
        Ok((out, false))
    }

    /// Local E4M3 `codes · weightᵀ` over `groups` groups using pre-quantized activations,
    /// without tensor-parallel reduction.
    pub fn local_quantized_input(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        groups: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "local_quantized_input called on a non-FP8 BlockScaled linear",
            ));
        };
        self.local_quantized(codes, a_scale, scale, groups, dtype, false)
    }

    /// This rank's BF16 `wq_b` rows `[rows, features]` over the q-LoRA part of `q_kv`
    /// (`[rows, >= 1280]` BF16, its first 1280 columns), normalized by `q_norm` (`eps`) and
    /// MXFP8-quantized inside the low-latency WarpSplitK GEMM (BlockLinear op 14) with
    /// `SplitQKvNormCommit`'s reduction tree and rounding, so the result is bitwise that of
    /// the split's `qr` through [`Self::forward_quantized`]. Serves 1-8 rows; errors on a
    /// non-FP8 weight (the kernel refuses other shapes).
    ///
    /// The caller launches it directly after the projection that writes `q_kv`
    /// ([`crate::kernels::BlockLinearQNorm`]), preferably through [`Self::forward_releasing`],
    /// so its weights stream in while that projection runs.
    pub fn forward_qnorm(&self, q_kv: &Tensor, q_norm: &Tensor, eps: f32) -> Result<Tensor> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "forward_qnorm called on a non-FP8 BlockScaled linear",
            ));
        };
        let rows = q_kv.len();
        let mut out = Tensor::temporary(&[rows, self.features()], DType::Bf16);
        call::<crate::kernels::BlockLinearQNorm>(crate::kernels::BlockLinearQNormArgs {
            q_kv,
            q_norm,
            weight: &self.weight,
            scale,
            out: &mut out,
            eps,
        })?;
        Ok(out)
    }

    /// Local E4M3 `codes · weightᵀ` over `groups` groups using pre-quantized activations.
    pub fn forward_quantized(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        groups: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "forward_quantized called on a non-FP8 BlockScaled linear",
            ));
        };
        let mut out = self.local_quantized(codes, a_scale, scale, groups, dtype, false)?;
        if self.reduces {
            call::<layers::ops::AllReduce>(layers::ops::AllReduceArgs {
                axis: Axis::Tensor.code() as usize,
                x: &mut out,
            })?;
        }
        Ok(out)
    }

    /// [`Self::forward_quantized`] over one group into BF16, for a caller whose next launch on
    /// the stream holds no tensor memory: the product may then release its programmatic
    /// dependents right after its dependency wait (the small-batch cluster split-K product does),
    /// so that launch becomes resident and loads its weights while the product runs. A product
    /// that reduces across the tensor axis releases as [`Self::forward_quantized`] does, since the
    /// all-reduce is then its next launch.
    pub fn forward_releasing(&self, codes: &Tensor, a_scale: &Tensor) -> Result<Tensor> {
        if self.reduces {
            return self.forward_quantized(codes, a_scale, 1, DType::Bf16);
        }
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "forward_releasing called on a non-FP8 BlockScaled linear",
            ));
        };
        self.local_quantized(codes, a_scale, scale, 1, DType::Bf16, true)
    }

    /// `release`: the caller's next launch holds no tensor memory ([`BlockLinear`]'s `release`).
    fn local_quantized(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        scale: &Tensor,
        groups: usize,
        dtype: DType,
        release: bool,
    ) -> Result<Tensor> {
        let rows = codes.len();
        let mut out = Tensor::temporary(&[rows, self.features()], dtype);
        let depth = codes.width() / groups.max(1);
        // On Blackwell sm_100a, route single-group BF16 dense MXFP8 projections whose natural
        // 2SM (`cta_group::2`) tile grid saturates >=75% of SMs without Split-K (`wq_b`,
        // `engram.wkv`, and `wo_b`/`main_proj` at `rows >= 129`) to DeepGEMM `1d1d`, cutting
        // weight HBM re-reads 2-4x over 1SM `BlockLinear` and replacing non-PDL cuBLASLt
        // `Mxfp8Gemm` at prefill/high-concurrency tiers.
        if groups == 1
            && dtype == DType::Bf16
            && let Some(dg_scale) = &self.dg_scale
            && dg_scale.len() == depth / 128
            && dg_scale.width() == self.features()
            && codes.dtype() == DType::Fp8
            && matches!(a_scale.dtype(), DType::E8m0 | DType::U32)
            && supports_tcgen05_sm10x().unwrap_or(false)
            && deepgemm_linear_eligible(rows, self.features(), depth, device_sms()?)
        {
            call::<DeepGemmLinear>(DeepGemmLinearArgs {
                codes,
                a_scale,
                weight: &self.weight,
                b_scale: dg_scale.as_ref(),
                out: &mut out,
            })?;
            return Ok(out);
        }
        // On Blackwell sm_100+, route dense 128-aligned BF16 MXFP8 projections through native
        // full-PDL `BlockLinear` (consuming 1D 128x4 pre-swizzled `a_scale` natively with zero
        // transpose) up to `rows <= BLOCK_LINEAR_MAX_ROWS` (`320`, covering BS=1..80 4-token
        // verify) for shallow single-pass shapes (`depth <= 2048`: `wq_b`, `wo_b`, `indexer.wq_b`
        // -> 0 splits, 0 partials, full PDL) and for wide deep shapes (`depth > 2048`,
        // `features >= 1024`, `depth % 512 == 0`: `wq_kv`, `engram.wkv_quarter`, `dspark.main_proj`),
        // keeping `rows <= 64` for narrow deep shapes (`indexer.wk`) and reserving 2SM cuBLASLt
        // `Mxfp8Gemm` for prefill.
        let max_block_linear_rows = if supports_tcgen05_sm10x().unwrap_or(false) {
            let shallow = depth <= 2048;
            let wide_deep = self.features() >= 1024 && depth.is_multiple_of(512);
            if shallow || wide_deep {
                crate::kernels::BLOCK_LINEAR_MAX_ROWS
            } else {
                64usize
            }
        } else {
            16usize
        };
        let columns = self.features() / groups.max(1);
        if !codes.is_empty()
            && groups >= 1
            && depth.is_multiple_of(32)
            && matches!(dtype, DType::Bf16 | DType::F32)
            && !(rows <= max_block_linear_rows
                && columns.is_multiple_of(128)
                && depth.is_multiple_of(128)
                && dtype == DType::Bf16
                && scale.len() == groups * (columns / 32))
        {
            if groups == 1 {
                let w_scale = self.product_scale.as_ref().unwrap_or(scale);
                call::<Mxfp8Gemm>(Mxfp8GemmArgs {
                    codes,
                    a_scale,
                    weight: &self.weight,
                    w_scale,
                    groups: 1,
                    out: &mut out,
                })?;
                return Ok(out);
            }
            // Dispatch each group independently (`groups = 1`) over strided slices so cuBLASLt's
            // `VEC32_UE8M0` scale pointers advance cleanly per group instead of reusing group 0's
            // scale pointers under strided-batched execution.
            let k_sf = depth / 32;
            let per_g_arranged = columns.next_multiple_of(128) * k_sf.next_multiple_of(4);
            let a_scale_1d = a_scale.shape().len() == 1;
            let a_per_g = rows.next_multiple_of(128) * k_sf.next_multiple_of(4);
            for g in 0..groups {
                let w_g = self.weight.narrow(0, g * columns, columns)?;
                let ws_g = match &self.product_scale {
                    Some(arranged) if columns.is_multiple_of(128) => {
                        arranged.narrow(0, g * per_g_arranged, per_g_arranged)?
                    }
                    _ => scale.narrow(0, g * (columns / 32), columns / 32)?,
                };
                let c_g = codes.narrow(1, g * depth, depth)?;
                let as_g = if a_scale_1d {
                    a_scale.narrow(0, g * a_per_g, a_per_g)?
                } else {
                    a_scale.narrow(1, g * k_sf, k_sf)?
                };
                let mut out_g = out.narrow(1, g * columns, columns)?;
                call::<Mxfp8Gemm>(Mxfp8GemmArgs {
                    codes: &c_g,
                    a_scale: &as_g,
                    weight: &w_g,
                    w_scale: &ws_g,
                    groups: 1,
                    out: &mut out_g,
                })?;
            }
            return Ok(out);
        }
        call::<BlockLinear>(BlockLinearArgs {
            codes,
            a_scale,
            weight: &self.weight,
            scale,
            groups,
            release: usize::from(release),
            out: &mut out,
        })?;
        Ok(out)
    }

    /// `x · weightᵀ` over `groups` groups.
    pub fn grouped(&self, x: &Tensor, groups: usize, dtype: DType) -> Result<Tensor> {
        if !self.reduces {
            return self.local(x, groups, dtype);
        }
        let mut out = self.local(x, groups, dtype)?;
        call::<layers::ops::AllReduce>(layers::ops::AllReduceArgs {
            axis: Axis::Tensor.code() as usize,
            x: &mut out,
        })?;
        Ok(out)
    }

    /// `x · weightᵀ` in `dtype`.
    pub fn forward(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        self.grouped(x, 1, dtype)
    }
}

/// Vocabulary projection head: FP32 logits sharded across the tensor-parallel group.
pub(crate) struct Head {
    projection: BlockScaled,
    vocabulary: usize,
    ranks: usize,
    rank: usize,
}

impl Head {
    pub(crate) fn new(
        projection: BlockScaled,
        vocabulary: usize,
        ranks: usize,
        rank: usize,
    ) -> Self {
        Self {
            projection,
            vocabulary,
            ranks,
            rank,
        }
    }

    pub(crate) fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    pub(crate) fn ranks(&self) -> usize {
        self.ranks
    }

    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// Computes only this TP rank's vocabulary shard (`[rows, shard]` FP32) with zero collectives.
    pub(crate) fn local_project(&self, hidden: &Tensor) -> Result<Tensor> {
        self.projection.forward(hidden, DType::F32)
    }

    /// Pure-greedy distributed argmax over TP-sharded logits: gathers 8 bytes/row instead of
    /// `[rows, vocab]` FP32 (eliminates 268 MB `all_gather` + `VocabUnpad` + `sampler.score`).
    pub(crate) fn greedy_argmax(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let count = rows.len();
        let mut gathered = Tensor::temporary(&[count, hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;
        let local_logits = self.local_project(&gathered)?;
        drop(gathered);

        let shard_step = self.vocabulary.div_ceil(self.ranks);
        let rank_base = self.rank * shard_step;
        let valid_cols = shard_step.min(self.vocabulary.saturating_sub(rank_base));

        let mut tokens = Tensor::temporary(&[count], DType::U32);
        if self.ranks == 1 {
            let mut local_best = Tensor::temporary(&[count, 2], DType::I32);
            call::<LocalArgmax>(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols,
                rank_base,
            })?;
            drop(local_logits);
            call::<DsparkReduceArgmax>(DsparkReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: &mut tokens,
                ranks: 1,
                vocab: self.vocabulary,
            })?;
        } else {
            call::<AllReduceArgmax>(AllReduceArgmaxArgs {
                axis: Axis::Tensor.code() as usize,
                local_logits: &local_logits,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            drop(local_logits);
        }
        Ok(tokens)
    }

    pub(crate) fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    pub(crate) fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        let rows = hidden.len();
        let projected = self.projection.forward(hidden, DType::F32)?;

        let shards = match self.ranks {
            1 if projected.width() == self.vocabulary => return Ok(projected),
            1 => projected,
            ranks => {
                let width = projected.width();
                let mut shards = Tensor::temporary(&[rows, width * ranks], DType::F32);
                collective::all_gather(Axis::Tensor, &projected, &mut shards)?;
                shards
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);
        call::<VocabUnpad>(VocabUnpadArgs {
            projected: &shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;
        Ok(logits)
    }
}
