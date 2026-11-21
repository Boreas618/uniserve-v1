//! Weight-only products: a 16-bit activation times a weight stored encoded, the weight decoded
//! tile by tile inside the product.
//!
//! A weight-only export keeps its activations in their own 16-bit type and encodes only the
//! weights, so no operator encodes an activation and the product reads the activation as it is:
//!
//! ```text
//! dequant_gemm         out[m, n] = Σ_k x[m, k] · decode(w)[n, k]  (+ bias[n])
//! ```
//!
//! Two encodings ([`Packing`]) are decoded:
//!
//! - **NVFP4** (ModelOpt's `W4A16_NVFP4`): two E2M1 codes a byte along the contraction, one E4M3
//!   scale per sixteen elements in the checkpoint's linear layout, and one FP32 tensor scale per
//!   matrix: `decode(w) = code · block_scale · tensor_scale`.
//! - **FP8 blocks** (ModelOpt's `FP8_PB_WO`): E4M3 codes and one FP32 scale per block of `rows`
//!   by `columns` elements: `decode(w)[n, k] = code · scale[n / rows, k / columns]`.
//!
//! A code times its block scale is exact in BF16 and FP16, so the product's only roundings are
//! its FP32 accumulation and the one write into the output type: the result is the dense
//! product of the decoded matrix to that accumulation's order.

use crate::Op;
use crate::operand::Operand;

/// How a weight-only matrix is encoded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Packing {
    /// Packed E2M1 codes, E4M3 scales per sixteen elements in the linear layout, and an FP32
    /// tensor scale.
    Nvfp4,
    /// E4M3 codes and an FP32 scale per block of `rows` output channels by `columns` elements
    /// of the contraction, the scales row-major `[cdiv(n, rows), cdiv(k, columns)]`.
    Fp8Blocks {
        /// Output channels one scale covers.
        rows: u32,
        /// Contraction elements one scale covers.
        columns: u32,
    },
}

impl Packing {
    /// The name the kernels' packing parameter takes.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Fp8Blocks { .. } => "fp8_blocks",
        }
    }
}

/// The arguments of `dequant_gemm`.
#[derive(Clone, crate::Args)]
pub struct DequantGemmArgs {
    /// `[m, k]` BF16 or FP16, unit-strided per row, rows any stride apart: the activation.
    pub input: Operand,
    /// The encoded weight, `[n, k / 2]` U8 for NVFP4 and `[n, k]` E4M3 for FP8 blocks,
    /// contiguous.
    pub values: Operand,
    /// The weight's scales: `[n, k / 16]` one-byte E4M3 (or the same bytes labelled U8) for
    /// NVFP4, `[cdiv(n, rows), cdiv(k, columns)]` F32 for FP8 blocks; contiguous.
    pub scales: Operand,
    /// `[1]` F32: an NVFP4 matrix's tensor scale, which multiplies the FP32 sum; absent for FP8
    /// blocks.
    pub tensor_scale: Option<Operand>,
    /// `[n]` in the output type: added to every row when present.
    pub bias: Option<Operand>,
    /// `[m, n]` in the activation's type, contiguous: receives the product.
    #[written]
    pub out: Operand,
    /// The weight's encoding.
    pub packing: Packing,
}

/// The weight-only dense product; see the module documentation.
pub struct DequantGemm;

impl Op for DequantGemm {
    const NAME: &'static str = "dequant_gemm";

    type Args<'a> = DequantGemmArgs;
}
