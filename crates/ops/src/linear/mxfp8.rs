//! Block-scaled MXFP8 (`E4M3` + `UE8M0` per-32 block scales) dense matrix products:
//!
//! ```text
//! codes    [m, groups * k]                   E4M3 row-major activations
//! a_scale  [m, groups * k / 32]              U8 UE8M0 per-32 activation scales
//! weight   [groups * n, k]                   E4M3 row-major weights
//! w_scale  [groups * (n / block_n), k / 32]  U8 UE8M0 weight scales (block_n = 1 or 32)
//! out      [m, groups * n]                   BF16 or F32 row-major product
//! ```
//!
//! Computes `out[:, g] = (codes[:, g] * a_scale[:, g]) · (weight[g] * w_scale[g])ᵀ` in FP32
//! accumulation and rounds once to `out`'s element type.

use crate::Op;
use crate::abi;
use crate::operand::Operand;

/// The arguments of `mxfp8_gemm`.
#[derive(Clone, crate::Args)]
pub struct Mxfp8GemmArgs {
    /// `[m, groups * k]` E4M3 activations.
    pub codes: Operand,
    /// `[m, groups * k / 32]` U8 UE8M0 per-32 activation scales.
    pub a_scale: Operand,
    /// `[groups * n, k]` E4M3 weights.
    pub weight: Operand,
    /// `[groups * (n / block_n), k / 32]` U8 UE8M0 weight scales (`block_n` is `1` or `32`).
    pub w_scale: Operand,
    /// `[m, groups * n]` BF16 or F32 output.
    #[written]
    pub out: Operand,
    /// Number of independent channel groups (`1` for a standard projection).
    pub groups: u64,
}

/// Block-scaled MXFP8 dense matrix product.
pub struct Mxfp8Gemm;

impl Op for Mxfp8Gemm {
    const NAME: &'static str = proto::module::operator::MXFP8_GEMM;

    type Args<'a> = Mxfp8GemmArgs;

    fn key(args: &Mxfp8GemmArgs) -> String {
        abi::name(args.out.dtype).to_owned()
    }
}
