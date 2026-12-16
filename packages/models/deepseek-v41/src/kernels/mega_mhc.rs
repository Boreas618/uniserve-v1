//! Blackwell `sm_100a` DeepGEMM persistent Mega-mHC (`sm100_mega_mhc_impl`) for DeepSeek-V4.1.
//!
//! Fuses one full shifted hyper-connection boundary into a single persistent SM100 kernel:
//! - `new_residual = post_mix * x + comb_res_mix @ residual` (BF16)
//! - Next sublayer TF32 UMMA `hc_mix` + RMS + affine + Sinkhorn -> `(new_prev, new_post, new_comb)`
//! - `x1 = shifted_prev_mix @ new_residual` -> `rms_norm(x1, weight)` -> `y_bf16`
//! - Optional MXFP8 quantization (`y_fp8`, strided U32 `y_primary_sf`, optional UTCCP `y_shared_sf`
//!   directly into DeepGEMM MegaMoE's symmetric heap `sym.unicast`)
//!
//! Hardware `%gridid`-tagged split barriers (`sched::mega_mhc::SplitBarrier`) require zero
//! per-launch memsets once zero-initialized at per-device startup.

use hlse::compute::{self, Arg, Grid, Value, collective};
use hlse::kernel::{Kernel, call};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{MEGA_MHC_SM100, device_sms, supports_tcgen05_sm10x};

/// Hyper-connection stream count supported by `sm100_mega_mhc_impl`.
const MEGA_MHC_ROUTES: usize = 4;
/// Hidden width tile (`BLOCK_M` / `BLOCK_K`) of `sm100_mega_mhc_impl`.
const MEGA_MHC_BLOCK_M: usize = 64;
const MEGA_MHC_BLOCK_K: usize = 64;
/// Output channels of `hc_mix`: `4 (pre) + 4 (post) + 16 (comb) = 24`.
const MEGA_MHC_OUTPUTS: usize = MEGA_MHC_ROUTES * (MEGA_MHC_ROUTES + 2);
/// Maximum tokens supported by `sm100_mega_mhc_impl` (`kNumMaxTokens = 1 << 20`).
const MEGA_MHC_MAX_TOKENS: usize = 1 << 20;

/// Selects a compact, hardware-derived split-K count in `{16, 20, 27, 40}` (matching
/// `hidden / BLOCK_K = 80` K-blocks) so small/medium decode batches saturate SM100 SMs in one wave
/// without fragmenting the cubin cache.
pub(crate) const fn mega_mhc_num_splits(tokens: usize, hidden: usize, sms: usize) -> usize {
    let num_m_blocks = tokens.div_ceil(MEGA_MHC_BLOCK_M);
    if num_m_blocks == 0 {
        return 16;
    }
    let max_k_splits = hidden / MEGA_MHC_BLOCK_K;
    let target = sms.div_ceil(num_m_blocks);
    let tier = if target >= 34 {
        40
    } else if target >= 24 {
        27
    } else if target >= 18 {
        20
    } else {
        16
    };
    if tier > max_k_splits {
        max_k_splits
    } else {
        tier
    }
}

/// Exact byte size of `deep_gemm::layout::mega_mhc::Workspace<kNumSplits>` split-K partials.
pub(crate) const fn mega_mhc_scratch_bytes(tokens: usize, splits: usize) -> usize {
    let num_m_blocks = tokens.div_ceil(MEGA_MHC_BLOCK_M);
    let num_tasks = num_m_blocks * splits;
    let per_task_floats = MEGA_MHC_BLOCK_M * MEGA_MHC_OUTPUTS + 2 * MEGA_MHC_BLOCK_M;
    num_tasks * per_task_floats * 4
}

/// Whether `sm100_mega_mhc_impl` can serve this hyper-connection boundary on the current device.
pub(crate) fn supports_mega_mhc(tokens: usize, hc: usize, hidden: usize) -> Result<bool> {
    Ok(supports_tcgen05_sm10x()?
        && tokens > 0
        && tokens <= MEGA_MHC_MAX_TOKENS
        && hc == MEGA_MHC_ROUTES
        && hidden == 5120
        && device_sms()? >= 16)
}

operator! {
    /// Blackwell `sm_100a` DeepGEMM persistent Mega-mHC shifted boundary fusion.
    MegaMhc, MegaMhcOpArgs = "mega_mhc_sm100" {
        x: read,
        residual: read,
        prev_mix: read,
        post_mix: read,
        comb_mix: read,
        fn_weight: read,
        mix_scales: read,
        mix_bases: read,
        norm_weight: read,
        new_residual: write,
        new_prev_mix: write,
        new_post_mix: write,
        new_comb_mix: write,
        y_bf16: write,
        y_fp8: opt_write,
        y_primary_sf: opt_write,
        y_shared_sf: opt_write,
        scratch: write,
        prev_stride_bytes: integer,
        post_stride_bytes: integer,
        comb_stride_bytes: integer,
        post_byte_offset: integer,
        comb_byte_offset: integer,
        y_primary_sf_stride_token: integer,
        y_primary_sf_stride_word: integer,
        y_shared_sf_stride_word: integer,
        y_fp8_byte_offset: integer,
        y_primary_sf_byte_offset: integer,
        y_shared_sf_byte_offset: integer,
        store_bf16: integer,
        store_fp8: integer,
        sf_block_m: integer,
        sinkhorn_iters: integer,
        hc_norm_eps: float,
        hc_pre_eps: float,
        hc_post_scale: float,
        sinkhorn_eps: float,
        norm_eps: float,
        norm_scale: float,
    }
}

struct MegaMhcKernel;

impl Kernel<MegaMhc> for MegaMhcKernel {
    fn launch(&self, a: MegaMhcOpArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let hidden = a.x.width();
        if a.x.dtype() != DType::Bf16
            || a.residual.dtype() != DType::Bf16
            || a.norm_weight.dtype() != DType::Bf16
            || a.new_residual.dtype() != DType::Bf16
            || a.y_bf16.dtype() != DType::Bf16
        {
            return Err(Error::new(
                "launch_mega_mhc: requires BF16 x, residual, norm_weight, new_residual, and y_bf16",
            ));
        }
        if a.fn_weight.dtype() != DType::F32
            || a.mix_scales.dtype() != DType::F32
            || a.mix_bases.dtype() != DType::F32
        {
            return Err(Error::new(
                "launch_mega_mhc: requires F32 fn_weight, mix_scales, and mix_bases",
            ));
        }
        let sms = device_sms()?;
        let splits = mega_mhc_num_splits(tokens, hidden, sms);
        let constants = [
            ("hidden", Value::from(hidden)),
            ("splits", Value::from(splits)),
            ("sms", Value::from(sms)),
            ("store_bf16", Value::from(a.store_bf16)),
            ("store_fp8", Value::from(a.store_fp8)),
            ("sf_block_m", Value::from(a.sf_block_m)),
        ];
        let module = compute::module(MEGA_MHC_SM100, &constants)?;
        fn opt_write<'a>(tensor: Option<&'a mut Tensor>) -> Arg<'a> {
            match tensor {
                Some(t) if t.is_bound() => Arg::Write(t),
                _ => Arg::from(0usize),
            }
        }
        let mut args = [
            Arg::Read(a.x),
            Arg::Read(a.residual),
            Arg::Read(a.prev_mix),
            Arg::Read(a.post_mix),
            Arg::Read(a.comb_mix),
            Arg::Read(a.fn_weight),
            Arg::Read(a.mix_scales),
            Arg::Read(a.mix_bases),
            Arg::Read(a.norm_weight),
            Arg::Write(a.new_residual),
            Arg::Write(a.new_prev_mix),
            Arg::Write(a.new_post_mix),
            Arg::Write(a.new_comb_mix),
            Arg::Write(a.y_bf16),
            opt_write(a.y_fp8),
            opt_write(a.y_primary_sf),
            opt_write(a.y_shared_sf),
            Arg::Write(a.scratch),
            Arg::from(tokens),
            Arg::from(a.prev_stride_bytes),
            Arg::from(a.post_stride_bytes),
            Arg::from(a.comb_stride_bytes),
            Arg::from(a.post_byte_offset),
            Arg::from(a.comb_byte_offset),
            Arg::from(a.y_primary_sf_stride_token),
            Arg::from(a.y_primary_sf_stride_word),
            Arg::from(a.y_shared_sf_stride_word),
            Arg::from(a.y_fp8_byte_offset),
            Arg::from(a.y_primary_sf_byte_offset),
            Arg::from(a.y_shared_sf_byte_offset),
            Arg::from(a.sinkhorn_iters),
            Arg::from(a.hc_norm_eps),
            Arg::from(a.hc_pre_eps),
            Arg::from(a.hc_post_scale),
            Arg::from(a.sinkhorn_eps),
            Arg::from(a.norm_eps),
            Arg::from(a.norm_scale),
        ];
        // Writing directly into MegaMoE's symmetric `sym.unicast` buffer (`sf_block_m > 0`) must
        // launch along `Axis::Experts` because `compute::launch` forbids `collective::Symmetric`
        // arguments.
        if a.sf_block_m > 0 {
            collective::launch(Axis::Experts, &module, Grid::linear(1), &mut args)
        } else {
            compute::launch(&module, Grid::linear(1), &mut args)
        }
    }
}

/// Convenience launcher invoking the registered `MegaMhc` operator so `%globaltimer` profiling
/// captures `mega_mhc_sm100` natively when enabled.
pub(crate) fn launch_mega_mhc(args: MegaMhcOpArgs<'_>) -> Result<()> {
    call::<MegaMhc>(args)
}

pub(super) fn register() {
    register::kernel::<MegaMhc>("", MegaMhcKernel);
}

#[cfg(test)]
mod tests {
    use super::{mega_mhc_num_splits, mega_mhc_scratch_bytes};

    #[test]
    fn splits_and_scratch_match_deepgemm_layout() {
        // GB200 (148 SMs), hidden=5120 (80 K-blocks of 64):
        // c=64 decode (96 tok -> 2 M-blocks, target=74 -> 40 splits -> 80 tasks)
        assert_eq!(mega_mhc_num_splits(96, 5120, 148), 40);
        // c=128 decode (192 tok -> 3 M-blocks, target=50 -> 40 splits -> 120 tasks)
        assert_eq!(mega_mhc_num_splits(192, 5120, 148), 40);
        // c=192 decode (288 tok -> 5 M-blocks, target=30 -> 27 splits -> 135 tasks, 1 wave on 148 SMs)
        assert_eq!(mega_mhc_num_splits(288, 5120, 148), 27);
        // Verify batch (512 tok -> 8 M-blocks, target=19 -> 20 splits -> 160 tasks)
        assert_eq!(mega_mhc_num_splits(512, 5120, 148), 20);
        // Prefill (4096 tok -> 64 M-blocks, target=3 -> 16 splits)
        assert_eq!(mega_mhc_num_splits(4096, 5120, 148), 16);

        // Exact Workspace<kNumSplits>::get_num_scratch_bytes formula:
        // num_m_blocks * splits * (64*24 + 2*64) * 4 = num_tasks * 6656 bytes.
        assert_eq!(
            mega_mhc_scratch_bytes(288, 27),
            5 * 27 * (64 * 24 + 128) * 4
        );
        assert_eq!(mega_mhc_scratch_bytes(192, 40), 3 * 40 * 6656);
    }

    #[test]
    fn build_metadata_uses_valid_hlse_abi_types() {
        let src = include_str!("../../kernels/mega_mhc_sm100_build.py");
        let sig_start = src
            .find("\"signature\": {")
            .expect("mega_mhc_sm100_build.py must define metadata signature");
        let sig_body = &src[sig_start..];
        let sig_end = sig_body
            .find("\n        },")
            .expect("signature block must terminate");
        let fields: Vec<(&str, &str)> = sig_body[..sig_end]
            .lines()
            .skip(1)
            .filter_map(|line| {
                let mut parts = line.split('"');
                let _pre = parts.next()?;
                let name = parts.next()?;
                let _colon = parts.next()?;
                let ty = parts.next()?;
                Some((name, ty))
            })
            .collect();
        assert_eq!(
            fields.len(),
            37,
            "signature field count must match launch args"
        );
        for (name, ty) in fields {
            assert!(
                matches!(ty, "*bf16" | "*fp32" | "*u8" | "i64" | "fp32"),
                "field {name:?} has unsupported HLSE metadata type {ty:?}"
            );
        }
    }
}
