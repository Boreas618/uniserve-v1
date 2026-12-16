//! Blackwell `sm_100a` 2SM (`cta_group::2`) DeepGEMM dense & batched MXFP8 linear operators.

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{device_sms, supports_tcgen05_sm10x};

const DEEPGEMM_LINEAR_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "deepgemm_linear_sm100_build.py",
            "deepgemm_linear_sm100_build.py"
        ),
        hlse::kernel_file!("deepgemm_linear_sm100.cu", "deepgemm_linear_sm100.cu"),
    ],
    module: "deepgemm_linear_sm100_build",
};

/// Minimum output width for load-time DeepGEMM weight-scale packing (`wq_b`, `wo_b`, `wq_kv`,
/// `engram.wkv`, `dspark.main_proj`, `indexer.wq_b`).
pub(crate) const DEEPGEMM_MIN_FEATURES: usize = 1792;

/// Minimum batch rows to route a single-group dense MXFP8 linear to 2SM DeepGEMM (`rows <= 16`
/// stays on low-latency WarpSplitK `BlockLinear`).
pub(crate) const DEEPGEMM_MIN_ROWS: usize = 32;

/// Whether a single-group dense MXFP8 linear `(rows, features, depth)` fills at least 75% of
/// Blackwell SMs without Split-K under 2SM `cta_group::2` DeepGEMM (`BLOCK_N = 128`,
/// `kNumMulticast = 2`).
pub(crate) fn deepgemm_linear_eligible(
    rows: usize,
    features: usize,
    depth: usize,
    sms: usize,
) -> bool {
    if rows < DEEPGEMM_MIN_ROWS
        || features < DEEPGEMM_MIN_FEATURES
        || !features.is_multiple_of(256)
        || depth == 0
        || !depth.is_multiple_of(128)
        || sms < 2
    {
        return false;
    }
    let even_sms = sms & !1;
    let num_n_blocks = features / 128;
    let min_m_blocks = rows.div_ceil(32);
    min_m_blocks.saturating_mul(num_n_blocks) >= (even_sms * 3) / 4
}

operator! {
    /// One-shot load-time conversion of checkpoint 2D `[N / 32, K / 32]` E8M0 weight scales into
    /// DeepGEMM's MN-major `[K / 128, N]` packed `u32` layout.
    DeepGemmPackWeightScales, DeepGemmPackWeightScalesArgs = "deepgemm_pack_weight_scales" {
        scale: read,
        out: write,
    }
}

struct DeepGemmPackWeightScalesKernel;

impl Kernel<DeepGemmPackWeightScales> for DeepGemmPackWeightScalesKernel {
    fn launch(&self, a: DeepGemmPackWeightScalesArgs<'_>) -> Result<()> {
        if !supports_tcgen05_sm10x()? {
            return Err(Error::new(
                "deepgemm_pack_weight_scales requires Blackwell sm_100a tcgen05",
            ));
        }
        // `scale` is `[groups * (N_g / 32), K_g / 32]` E8M0 and `out` is
        // `[groups * (K_g / 128), N_g]` U32, so `groups = (scale.len() * 32) / out.width()`.
        let n_g = a.out.width();
        let total_out = a.scale.len().saturating_mul(32);
        if n_g == 0 || !total_out.is_multiple_of(n_g) {
            return Err(Error::new(
                "deepgemm_pack_weight_scales: incompatible scale and output widths",
            ));
        }
        let groups = total_out / n_g;
        if groups == 0 || !a.out.len().is_multiple_of(groups) {
            return Err(Error::new(
                "deepgemm_pack_weight_scales: output rows not divisible by groups",
            ));
        }
        let k_g_sf_u32 = a.out.len() / groups;
        let k_g = k_g_sf_u32 * 128;
        if a.scale.dtype() != DType::E8m0
            || a.out.dtype() != DType::U32
            || a.scale.width() != k_g / 32
            || !n_g.is_multiple_of(256)
            || !k_g.is_multiple_of(128)
        {
            return Err(Error::new(
                "deepgemm_pack_weight_scales: incompatible scale shapes or dtypes",
            ));
        }
        let sms = (device_sms()? & !1).max(2);
        let module = compute::module(DEEPGEMM_LINEAR_SM100, &[("sms", Value::from(sms))])?;
        let mut args = [
            Arg::from(0usize), // a_codes_ptr
            Arg::from(0usize), // a_scales_ptr
            Arg::from(0usize), // b_codes_ptr
            Arg::Read(a.scale),
            Arg::from(0usize), // sfa_scratch_ptr
            Arg::from(0usize), // aux_ptr
            Arg::Write(a.out),
            Arg::from(0usize), // out_scales_ptr
            Arg::from(0usize), // m
            Arg::from(n_g),
            Arg::from(k_g),
            Arg::from(groups),
            Arg::from(0usize), // a_scale_layout
            Arg::from(0usize), // op = 0 (pack_weight_scales)
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// 2SM (`cta_group::2`) DeepGEMM dense MXFP8xMXFP8 -> BF16 linear projection
    /// (`out = codes · weight^T`), accepting 2D row-major `[M, K / 32]` E8M0, 1D `128x4` swizzled
    /// E8M0, or pre-packed MN-major `[K / 128, align128(M)]` U32 `a_scale` (zero-repack fast path).
    DeepGemmLinear, DeepGemmLinearArgs = "deepgemm_linear" {
        codes: read,
        a_scale: read,
        weight: read,
        b_scale: read,
        out: write,
    }
}

struct DeepGemmLinearKernel;

impl Kernel<DeepGemmLinear> for DeepGemmLinearKernel {
    fn launch(&self, a: DeepGemmLinearArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        if !supports_tcgen05_sm10x()? {
            return Err(Error::new(
                "deepgemm_linear requires Blackwell sm_100a tcgen05",
            ));
        }
        let depth = a.codes.width();
        let features = a.weight.len();
        let aligned_rows = rows.next_multiple_of(128);
        let a_scale_layout = if a.a_scale.dtype() == DType::U32 {
            2usize
        } else if a.a_scale.shape().len() == 1 {
            1usize
        } else {
            0usize
        };
        let a_scale_ok = match a_scale_layout {
            2 => {
                a.a_scale.shape().len() == 2
                    && a.a_scale.len() == depth / 128
                    && a.a_scale.width() == aligned_rows
            }
            1 => {
                a.a_scale.dtype() == DType::E8m0
                    && a.a_scale.len() == aligned_rows * (depth / 32).next_multiple_of(4)
            }
            _ => {
                a.a_scale.dtype() == DType::E8m0
                    && a.a_scale.shape().len() == 2
                    && a.a_scale.len() == rows
                    && a.a_scale.width() == depth / 32
            }
        };
        if a.codes.dtype() != DType::Fp8
            || a.weight.dtype() != DType::Fp8
            || a.b_scale.dtype() != DType::U32
            || a.out.dtype() != DType::Bf16
            || a.weight.width() != depth
            || a.b_scale.len() != depth / 128
            || a.b_scale.width() != features
            || a.out.len() != rows
            || a.out.width() != features
            || !a_scale_ok
            || !features.is_multiple_of(256)
            || !depth.is_multiple_of(128)
        {
            return Err(Error::new(
                "deepgemm_linear: incompatible operand shapes or dtypes",
            ));
        }

        let sms = (device_sms()? & !1).max(2);
        let module = compute::module(DEEPGEMM_LINEAR_SM100, &[("sms", Value::from(sms))])?;
        if a_scale_layout == 2 {
            let mut args = [
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.b_scale),
                Arg::from(0usize), // sfa_scratch_ptr (unused on layout=2)
                Arg::from(0usize), // aux_ptr
                Arg::Write(a.out),
                Arg::from(0usize), // out_scales_ptr
                Arg::from(rows),
                Arg::from(features),
                Arg::from(depth),
                Arg::from(1usize), // groups
                Arg::from(2usize), // a_scale_layout = MN-major u32
                Arg::from(1usize), // op = 1 (gemm_nt)
            ];
            return compute::launch(&module, Grid::linear(1), &mut args);
        }
        let mut sfa_scratch = Tensor::temporary(&[depth / 128, aligned_rows], DType::U32);
        let mut args = [
            Arg::Read(a.codes),
            Arg::Read(a.a_scale),
            Arg::Read(a.weight),
            Arg::Read(a.b_scale),
            Arg::Write(&mut sfa_scratch),
            Arg::from(0usize), // aux_ptr
            Arg::Write(a.out),
            Arg::from(0usize), // out_scales_ptr
            Arg::from(rows),
            Arg::from(features),
            Arg::from(depth),
            Arg::from(1usize), // groups
            Arg::from(a_scale_layout),
            Arg::from(1usize), // op = 1 (gemm_nt)
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// 8-group 2SM (`cta_group::2`) DeepGEMM batched MXFP8xMXFP8 -> MXFP8 projection (`wo_a`),
    /// emitting FP8 codes `[M, 8 * N_g]` and MN-major U32 scales `[8 * N_g / 128, align128(M)]`
    /// consumed zero-repack by downstream `DeepGemmLinear` (`wo_b`).
    DeepGemmBatchedQuant, DeepGemmBatchedQuantArgs = "deepgemm_batched_quant" {
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        groups: integer,
        out_codes: write,
        out_scales: write,
    }
}

struct DeepGemmBatchedQuantKernel;

impl Kernel<DeepGemmBatchedQuant> for DeepGemmBatchedQuantKernel {
    fn launch(&self, a: DeepGemmBatchedQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        if !supports_tcgen05_sm10x()? {
            return Err(Error::new(
                "deepgemm_batched_quant requires Blackwell sm_100a tcgen05",
            ));
        }
        if a.groups != 8 {
            return Err(Error::new(format!(
                "deepgemm_batched_quant supports 8 groups, got {}",
                a.groups
            )));
        }
        let depth_g = a.codes.width() / a.groups;
        let features = a.weight.len();
        let n_g = features / a.groups;
        let aligned_rows = rows.next_multiple_of(128);
        let a_scale_layout = if a.a_scale.dtype() == DType::U32 {
            2usize
        } else if a.a_scale.shape().len() == 1 {
            1usize
        } else {
            0usize
        };
        let total_depth = a.groups * depth_g;
        let a_scale_ok = match a_scale_layout {
            2 => {
                a.a_scale.shape().len() == 2
                    && a.a_scale.len() == total_depth / 128
                    && a.a_scale.width() == aligned_rows
            }
            1 => {
                a.a_scale.dtype() == DType::E8m0
                    && a.a_scale.len() == aligned_rows * (total_depth / 32).next_multiple_of(4)
            }
            _ => {
                a.a_scale.dtype() == DType::E8m0
                    && a.a_scale.shape().len() == 2
                    && a.a_scale.len() == rows
                    && a.a_scale.width() == total_depth / 32
            }
        };
        let b_scale_prepacked = a.scale.dtype() == DType::U32;
        let b_scale_ok = if b_scale_prepacked {
            a.scale.shape().len() == 2
                && a.scale.len() == total_depth / 128
                && a.scale.width() == n_g
        } else {
            a.scale.dtype() == DType::E8m0
                && a.scale.len() == features / 32
                && a.scale.width() == depth_g / 32
        };
        if a.codes.dtype() != DType::Fp8
            || a.weight.dtype() != DType::Fp8
            || !b_scale_ok
            || a.out_codes.dtype() != DType::Fp8
            || a.out_scales.dtype() != DType::U32
            || a.codes.width() != total_depth
            || a.weight.width() != depth_g
            || a.out_codes.len() != rows
            || a.out_codes.width() != features
            || a.out_scales.len() != features / 128
            || a.out_scales.width() != aligned_rows
            || !a_scale_ok
            || !n_g.is_multiple_of(256)
            || !depth_g.is_multiple_of(128)
        {
            return Err(Error::new(
                "deepgemm_batched_quant: incompatible operand shapes or dtypes",
            ));
        }

        let sms = (device_sms()? & !1).max(2);
        let module = compute::module(DEEPGEMM_LINEAR_SM100, &[("sms", Value::from(sms))])?;
        let mut sfa_scratch = (a_scale_layout != 2)
            .then(|| Tensor::temporary(&[total_depth / 128, aligned_rows], DType::U32));
        let mut sfb_scratch =
            (!b_scale_prepacked).then(|| Tensor::temporary(&[total_depth / 128, n_g], DType::U32));
        let mut args = [
            Arg::Read(a.codes),
            Arg::Read(a.a_scale),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            match &mut sfa_scratch {
                Some(t) => Arg::Write(t),
                None => Arg::from(0usize),
            },
            match &mut sfb_scratch {
                Some(t) => Arg::Write(t),
                None => Arg::from(0usize),
            },
            Arg::Write(a.out_codes),
            Arg::Write(a.out_scales),
            Arg::from(rows),
            Arg::from(n_g),
            Arg::from(depth_g),
            Arg::from(a.groups),
            Arg::from(a_scale_layout),
            Arg::from(2usize), // op = 2 (batched_quant_8g)
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

pub(super) fn register() {
    register::kernel::<DeepGemmPackWeightScales>("", DeepGemmPackWeightScalesKernel);
    register::kernel::<DeepGemmLinear>("", DeepGemmLinearKernel);
    register::kernel::<DeepGemmBatchedQuant>("", DeepGemmBatchedQuantKernel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligibility_matches_gb200_wave_physics() {
        let sms = 148;
        // wq_b (N=32768, K=1280), merged wq_b+indexer.wq_b (N=36864, K=1280), and engram.wkv
        // (N=25600, K=6144) saturate SMs for all M >= 32 (N=36864 is 288 N-blocks = 2 waves on
        // 148 SMs, same wave count as N=32768's 256 N-blocks).
        assert!(!deepgemm_linear_eligible(16, 32768, 1280, sms));
        assert!(deepgemm_linear_eligible(32, 32768, 1280, sms));
        assert!(deepgemm_linear_eligible(96, 32768, 1280, sms));
        assert!(deepgemm_linear_eligible(192, 32768, 1280, sms));
        assert!(deepgemm_linear_eligible(384, 32768, 1280, sms));
        assert!(!deepgemm_linear_eligible(16, 36864, 1280, sms));
        assert!(deepgemm_linear_eligible(32, 36864, 1280, sms));
        assert!(deepgemm_linear_eligible(192, 36864, 1280, sms));
        assert!(deepgemm_linear_eligible(288, 36864, 1280, sms));
        assert!(deepgemm_linear_eligible(32, 25600, 6144, sms));

        // wo_b (N=5120, K=2048): 40 N-blocks -> needs >= 3 BM=32 M-blocks (rows >= 65) for >= 75% SMs.
        assert!(!deepgemm_linear_eligible(64, 5120, 2048, sms));
        assert!(deepgemm_linear_eligible(65, 5120, 2048, sms));
        assert!(deepgemm_linear_eligible(96, 5120, 2048, sms));
        assert!(deepgemm_linear_eligible(192, 5120, 2048, sms));
        assert!(deepgemm_linear_eligible(384, 5120, 2048, sms));

        // wq_kv (N=1792, K=5120): 14 N-blocks -> needs >= 8 BM=32 M-blocks (rows >= 225) for >= 75% SMs
        // (`c=192` M=288 -> 9*14=126 CTAs = 1 wave in 2SM DeepGEMM BM=32/11st).
        assert!(!deepgemm_linear_eligible(192, 1792, 5120, sms));
        assert!(deepgemm_linear_eligible(225, 1792, 5120, sms));
        assert!(deepgemm_linear_eligible(288, 1792, 5120, sms));
        assert!(deepgemm_linear_eligible(512, 1792, 5120, sms));

        // Narrow projections (indexer.wk N=128) stay out.
        assert!(!deepgemm_linear_eligible(4096, 128, 5120, sms));
    }
}
