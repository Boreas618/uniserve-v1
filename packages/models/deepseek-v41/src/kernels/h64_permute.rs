//! Load-time (`Model::open`) 0-ULP lossless weight and E8M0 scale permutations for unsharded
//! 64-head DeepSeek-V4.1 attention (`heads = 64, head_dim = 512, groups = 8`).
//!
//! Layout contract shared between `BlockScaled` load-time permutation and `attend_h64_k64_cuda`:
//! - **`wq_b` interleaved query rows (`PermuteH64WqB`)**:
//!   - Weight: `[64_h, 16_blk32, 32_d, K]` -> `[16_blk32, 64_h, 32_d, K]` (aligned to the exact
//!     32-row E8M0 scale block boundary).
//!   - Scale: `[64_h, 16_blk32, K / 32]` -> `[16_blk32, 64_h, K / 32]`.
//!   - Resulting `Q = wq_b(qr)` in global memory: `[tokens, 16_blk32, 64_h, 32_bf16]`
//!     (`4096 B` contiguous per 32-dim chunk across all 64 heads -> coalesced 4-warp `LDG.256`).
//! - **`wo_a` interleaved output columns (`PermuteH64WoA`)**:
//!   - Weight: `[8_g, rank, 8_h, 16_blk32, 32_d]` -> `[8_g, rank, 16_blk32, 8_h, 32_d]`.
//!   - Scale: `[8_g, rank / 32, 8_h, 16_blk32]` -> `[8_g, rank / 32, 16_blk32, 8_h]`.
//!   - Expected `O` input (`att_codes`, `att_scales`):
//!     - `att_codes`: `[tokens, 8_g, 16_blk32, 8_h, 32_fp8]` (`256 B` contiguous per `(g, blk32)`
//!       -> coalesced 4-warp `STG.256` directly from TMEM epilogue with zero SMEM round-trip).
//!     - `att_scales`: row-major `[tokens, 8_g, 16_blk32, 8_h]` E8M0, or DeepGEMM MN-major
//!       `[256, align128(tokens)]` U32 where `word = g * 32 + blk32 * 2 + (h >> 2)` and
//!       `byte_lane = h & 3` (consumed zero-repack by `DeepGemmBatchedQuant`).

use hlse::compute::{self, Arg, Grid, Value};
use hlse::kernel::Kernel;
use hlse::tensor::DType;
use hlse::{Error, Result, register};

use super::H64_WEIGHT_PERMUTE_SM100;

/// Unsharded MQA head count for H64 interleaved attention.
pub(crate) const H64_HEADS: usize = 64;
/// Head width for H64 interleaved attention.
pub(crate) const H64_DIM: usize = 512;
/// 32-channel E8M0 scale block size (matches `wq_b` 32x32 and `wo_a` 32x32 scale granularity).
pub(crate) const H64_BLK: usize = 32;
/// Number of 32-channel chunks per 512-dim head (`512 / 32 = 16`).
pub(crate) const H64_CHUNKS: usize = H64_DIM / H64_BLK;
/// Grouped output projection group count (`wo_a` groups = 8).
pub(crate) const H64_GROUPS: usize = 8;
/// Heads per `wo_a` group (`64 / 8 = 8`).
pub(crate) const H64_HEADS_PER_GROUP: usize = H64_HEADS / H64_GROUPS;
/// Input width per `wo_a` group (`8_h * 512 = 4096`).
pub(crate) const H64_WO_A_GROUP_K: usize = H64_HEADS_PER_GROUP * H64_DIM;

/// Exact element offset of `(head, dim)` inside one token's interleaved `Q` row
/// (`[16_blk32, 64_h, 32_bf16]`, length `32,768`).
#[must_use]
pub const fn h64_q_interleaved_offset(head: usize, dim: usize) -> usize {
    let blk32 = dim / H64_BLK;
    let d = dim % H64_BLK;
    (blk32 * H64_HEADS + head) * H64_BLK + d
}

/// Exact element offset of `(head, dim)` inside one token's interleaved `O` row
/// (`[8_g, 16_blk32, 8_h, 32_fp8]`, length `32,768`).
#[must_use]
pub const fn h64_o_interleaved_offset(head: usize, dim: usize) -> usize {
    let g = head / H64_HEADS_PER_GROUP;
    let h = head % H64_HEADS_PER_GROUP;
    let blk32 = dim / H64_BLK;
    let d = dim % H64_BLK;
    (((g * H64_CHUNKS + blk32) * H64_HEADS_PER_GROUP) + h) * H64_BLK + d
}

/// Exact byte offset of `(head, blk32)` inside one token's row-major interleaved `O` scale row
/// (`[8_g, 16_blk32, 8_h]`, length `1024`).
#[must_use]
pub const fn h64_o_scale_interleaved_offset(head: usize, blk32: usize) -> usize {
    let g = head / H64_HEADS_PER_GROUP;
    let h = head % H64_HEADS_PER_GROUP;
    (g * H64_CHUNKS + blk32) * H64_HEADS_PER_GROUP + h
}

/// Exact `(word_idx, byte_lane)` inside DeepGEMM MN-major U32 `a_scale`
/// (`[256, align128(tokens)]` U32) for `(head, blk32)` in interleaved `O` layout.
#[must_use]
pub const fn h64_o_scale_mn_major_u32_coords(head: usize, blk32: usize) -> (usize, usize) {
    let g = head / H64_HEADS_PER_GROUP;
    let h = head % H64_HEADS_PER_GROUP;
    let word_idx = g * (H64_CHUNKS * 2) + blk32 * 2 + (h / 4);
    let byte_lane = h % 4;
    (word_idx, byte_lane)
}

operator! {
    /// One-shot load-time permutation of unsharded 64-head `wq_b` FP8 weights and E8M0 scales from
    /// `[64_h, 16_blk32, 32_d, K]` to `[16_blk32, 64_h, 32_d, K]`.
    PermuteH64WqB, PermuteH64WqBArgs = "permute_h64_wq_b" {
        raw_weight: read,
        raw_scale: read,
        weight: write,
        scale: write,
    }
}

operator! {
    /// One-shot load-time permutation of unsharded 8-group `wo_a` FP8 weights and E8M0 scales from
    /// `[8_g, rank, 8_h, 16_blk32, 32_d]` to `[8_g, rank, 16_blk32, 8_h, 32_d]`.
    PermuteH64WoA, PermuteH64WoAArgs = "permute_h64_wo_a" {
        raw_weight: read,
        raw_scale: read,
        weight: write,
        scale: write,
    }
}

struct PermuteH64WqBKernel;

impl Kernel<PermuteH64WqB> for PermuteH64WqBKernel {
    fn launch(&self, a: PermuteH64WqBArgs<'_>) -> Result<()> {
        let rows = a.raw_weight.len();
        let k_dim = a.raw_weight.width();
        if rows < H64_HEADS * H64_DIM
            || !rows.is_multiple_of(H64_BLK)
            || k_dim == 0
            || !k_dim.is_multiple_of(H64_BLK)
            || a.raw_weight.dtype() != DType::Fp8
            || a.weight.dtype() != DType::Fp8
            || a.weight.shape() != a.raw_weight.shape()
            || a.raw_scale.dtype() != DType::E8m0
            || a.scale.dtype() != DType::E8m0
            || a.raw_scale.shape() != [rows / H64_BLK, k_dim / H64_BLK]
            || a.scale.shape() != a.raw_scale.shape()
        {
            return Err(Error::new(
                "permute_h64_wq_b: incompatible weight or scale shapes/dtypes",
            ));
        }
        let module = compute::module(
            H64_WEIGHT_PERMUTE_SM100,
            &[("kernel", Value::Text("permute_h64_wq_b_sm100"))],
        )?;
        let mut args = [
            Arg::Read(a.raw_weight),
            Arg::Read(a.raw_scale),
            Arg::Write(a.weight),
            Arg::Write(a.scale),
            Arg::from(k_dim),
        ];
        compute::launch(&module, Grid::linear(rows / H64_BLK), &mut args)
    }
}

struct PermuteH64WoAKernel;

impl Kernel<PermuteH64WoA> for PermuteH64WoAKernel {
    fn launch(&self, a: PermuteH64WoAArgs<'_>) -> Result<()> {
        let rows = a.raw_weight.len();
        let k_dim = a.raw_weight.width();
        if rows == 0
            || !rows.is_multiple_of(H64_GROUPS * H64_BLK)
            || k_dim != H64_WO_A_GROUP_K
            || a.raw_weight.dtype() != DType::Fp8
            || a.weight.dtype() != DType::Fp8
            || a.weight.shape() != a.raw_weight.shape()
            || a.raw_scale.dtype() != DType::E8m0
            || a.scale.dtype() != DType::E8m0
            || a.raw_scale.shape() != [rows / H64_BLK, k_dim / H64_BLK]
            || a.scale.shape() != a.raw_scale.shape()
        {
            return Err(Error::new(
                "permute_h64_wo_a: incompatible weight or scale shapes/dtypes",
            ));
        }
        let module = compute::module(
            H64_WEIGHT_PERMUTE_SM100,
            &[("kernel", Value::Text("permute_h64_wo_a_sm100"))],
        )?;
        let mut args = [
            Arg::Read(a.raw_weight),
            Arg::Read(a.raw_scale),
            Arg::Write(a.weight),
            Arg::Write(a.scale),
            Arg::from(rows),
        ];
        compute::launch(&module, Grid::linear(rows), &mut args)
    }
}

pub(super) fn register() {
    register::kernel::<PermuteH64WqB>("", PermuteH64WqBKernel);
    register::kernel::<PermuteH64WoA>("", PermuteH64WoAKernel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wq_b_and_wo_a_permutations_are_exact_bijections_preserving_32_block_scales() {
        // 1. `wq_b`: every (head, dim) maps bijectively into [0, 32768) and preserves 32-element
        //    scale block integrity (all 32 dims of (head, blk32) land in one contiguous 32-row
        //    scale block `dst_srow = blk32 * 64 + head`).
        let mut seen_q = vec![false; H64_HEADS * H64_DIM];
        for h in 0..H64_HEADS {
            for blk32 in 0..H64_CHUNKS {
                let dst_srow = blk32 * H64_HEADS + h;
                for d in 0..H64_BLK {
                    let off = h64_q_interleaved_offset(h, blk32 * H64_BLK + d);
                    assert_eq!(off / H64_BLK, dst_srow);
                    assert_eq!(off % H64_BLK, d);
                    assert!(!seen_q[off], "duplicate Q offset {off}");
                    seen_q[off] = true;
                }
            }
        }
        assert!(seen_q.iter().all(|&v| v));

        // 2. `wo_a`: every (head, dim) maps bijectively within its group [g*4096, (g+1)*4096),
        //    preserves 32-element scale block integrity, and matches MN-major U32 scale packing.
        let mut seen_o = vec![false; H64_HEADS * H64_DIM];
        let mut seen_sc = vec![false; H64_HEADS * H64_CHUNKS];
        for head in 0..H64_HEADS {
            let g = head / H64_HEADS_PER_GROUP;
            for blk32 in 0..H64_CHUNKS {
                let sc_off = h64_o_scale_interleaved_offset(head, blk32);
                assert_eq!(sc_off / (H64_WO_A_GROUP_K / H64_BLK), g);
                assert!(!seen_sc[sc_off], "duplicate O scale offset {sc_off}");
                seen_sc[sc_off] = true;

                let (word_idx, byte_lane) = h64_o_scale_mn_major_u32_coords(head, blk32);
                assert_eq!(word_idx * 4 + byte_lane, sc_off);

                for d in 0..H64_BLK {
                    let off = h64_o_interleaved_offset(head, blk32 * H64_BLK + d);
                    assert_eq!(off / H64_BLK, sc_off);
                    assert_eq!(off % H64_BLK, d);
                    assert!(!seen_o[off], "duplicate O offset {off}");
                    seen_o[off] = true;
                }
            }
        }
        assert!(seen_o.iter().all(|&v| v));
        assert!(seen_sc.iter().all(|&v| v));
    }

    #[test]
    fn merged_wq_b_permutation_preserves_trailing_indexer_rows() {
        // `MERGE_INDEX_Q` concatenates `[32768, 1280]` `wq_b` + `[4096, 1280]` `indexer.wq_b`
        // (`1024 + 128 = 1152` 32-row scale blocks). Leading 1024 blocks permute bijectively;
        // trailing 128 indexer blocks stay identity-mapped.
        let total_srows = (H64_HEADS * H64_DIM + 4096) / H64_BLK;
        let q_srows = (H64_HEADS * H64_DIM) / H64_BLK;
        let mut seen = vec![false; total_srows];
        for dst_srow in 0..total_srows {
            let src_srow = if dst_srow < q_srows {
                ((dst_srow & 63) << 4) | (dst_srow >> 6)
            } else {
                dst_srow
            };
            assert!(!seen[src_srow], "duplicate src_srow {src_srow}");
            seen[src_srow] = true;
            if dst_srow >= q_srows {
                assert_eq!(src_srow, dst_srow);
            }
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn wo_a_permuted_dot_product_is_bit_exact_with_block_scales() {
        // Verify that permuting both `O` activations + scales and `wo_a` weights + scales
        // produces the exact same group dot product sum (modulo addition associativity -> exact
        // integer sum here to prove zero index/scale mismatch).
        let group_k = H64_WO_A_GROUP_K;
        let group_ks = group_k / H64_BLK;
        let mut o_raw = vec![0i64; group_k];
        let mut w_raw = vec![0i64; group_k];
        let mut os_raw = vec![0i64; group_ks];
        let mut ws_raw = vec![0i64; group_ks];
        for h in 0..H64_HEADS_PER_GROUP {
            for blk32 in 0..H64_CHUNKS {
                let sc_idx = h * H64_CHUNKS + blk32;
                os_raw[sc_idx] = ((h * 7 + blk32 * 3) % 11 + 1) as i64;
                ws_raw[sc_idx] = ((h * 5 + blk32 * 13) % 9 + 1) as i64;
                for d in 0..H64_BLK {
                    let col = sc_idx * H64_BLK + d;
                    o_raw[col] = ((col * 17 + 5) % 23) as i64 - 11;
                    w_raw[col] = ((col * 31 + 3) % 19) as i64 - 9;
                }
            }
        }

        let mut o_perm = vec![0i64; group_k];
        let mut w_perm = vec![0i64; group_k];
        let mut os_perm = vec![0i64; group_ks];
        let mut ws_perm = vec![0i64; group_ks];
        for h in 0..H64_HEADS_PER_GROUP {
            for blk32 in 0..H64_CHUNKS {
                let src_sc = h * H64_CHUNKS + blk32;
                let dst_sc = h64_o_scale_interleaved_offset(h, blk32);
                os_perm[dst_sc] = os_raw[src_sc];
                ws_perm[dst_sc] = ws_raw[src_sc];
                for d in 0..H64_BLK {
                    let src_col = src_sc * H64_BLK + d;
                    let dst_col = h64_o_interleaved_offset(h, blk32 * H64_BLK + d);
                    o_perm[dst_col] = o_raw[src_col];
                    w_perm[dst_col] = w_raw[src_col];
                }
            }
        }

        let dot = |a: &[i64], a_sc: &[i64], b: &[i64], b_sc: &[i64]| -> i64 {
            (0..group_ks)
                .map(|blk| {
                    let inner: i64 = (0..H64_BLK)
                        .map(|d| a[blk * H64_BLK + d] * b[blk * H64_BLK + d])
                        .sum();
                    inner * a_sc[blk] * b_sc[blk]
                })
                .sum()
        };
        assert_eq!(
            dot(&o_raw, &os_raw, &w_raw, &ws_raw),
            dot(&o_perm, &os_perm, &w_perm, &ws_perm)
        );
    }

    #[test]
    fn build_metadata_uses_valid_hlse_abi_types() {
        let src = include_str!("../../kernels/h64_weight_permute_sm100_build.py");
        for (kernel, expected_fields) in [
            ("permute_h64_wq_b_sm100", 5usize),
            ("permute_h64_wo_a_sm100", 5usize),
        ] {
            let k_pos = src
                .find(&format!("kernel == \"{kernel}\""))
                .expect("kernel branch must exist");
            let sig_start = src[k_pos..]
                .find("signature = {")
                .expect("signature dict must exist")
                + k_pos;
            let sig_end = src[sig_start..]
                .find("\n        }")
                .expect("signature dict must close")
                + sig_start;
            let fields: Vec<(&str, &str)> = src[sig_start..sig_end]
                .lines()
                .skip(1)
                .filter_map(|line| {
                    let mut parts = line.split('"');
                    let _ = parts.next()?;
                    let name = parts.next()?;
                    let _ = parts.next()?;
                    let ty = parts.next()?;
                    Some((name, ty))
                })
                .collect();
            assert_eq!(fields.len(), expected_fields);
            for (name, ty) in fields {
                assert!(
                    matches!(ty, "*u8" | "i64"),
                    "{kernel}.{name} has unsupported HLSE metadata type {ty:?}"
                );
            }
        }
    }
}
