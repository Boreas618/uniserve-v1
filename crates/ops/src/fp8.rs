//! The per-tensor FP8 product: a 16-bit activation encoded to E4M3 by its scale, times an E4M3
//! weight, accumulated in FP32 and dequantized by the two scales.
//!
//! ```text
//! fp8_quantize  q[m, k]   = e4m3(clamp(x[m, k] · encode, ±448))           nearest even
//! fp8_gemm      out[m, n] = (Σ_k q[m, k] · w[n, k]) · alpha  (+ bias[n])
//!                                                     alpha = input_scale · weight_scale
//! ```
//!
//! `encode` is the reciprocal of the activation's scale. The arithmetic is the reference's
//! (`scaled_fp8_quant` followed by a scaled `fp8 × fp8 → fp32` product), in two launches: the
//! activation is encoded once into a buffer of codes, and the product loads both operands as
//! stored E4M3 tiles, which runs at twice the rate of a loop that encodes each tile it loads (a
//! 32768 × 28672 × 5376 product: 1525 TFLOPS against 671 to 721) for one more byte written and
//! read per activation element.
//!
//! Both operators load whole vectors of a row along the contraction, so a contraction and a row
//! stride are multiples of sixteen elements ([`VECTOR`]: one vector of E4M3, two of a 16-bit
//! type): their kernels compile them as such, and a call of another is refused. A product compiled
//! without that statement ran forty times slower.
//!
//! Both factors are read from device memory. A calibrated export's static scale (ModelOpt's
//! `FP8`) is published at load as two constants; a scale measured from the activation on every
//! call is written by the launch before the encode ([`crate::dynamic_scale`]), which a host
//! scalar could not follow without a synchronization.

use crate::Operator;
use crate::operand::Operand;

/// The largest finite E4M3 magnitude, where an encoded activation saturates.
pub const E4M3_MAX: f32 = 448.0;

/// The elements of one vector a row is loaded in: a contraction and an activation's row stride
/// are multiples of it (module documentation).
pub const VECTOR: u64 = 16;

/// The arguments of `fp8_quantize`.
#[derive(Clone, crate::Args)]
pub struct Fp8QuantizeArgs {
    /// `[m, k]` BF16 or FP16, unit-strided per row, rows any stride apart: the activation.
    pub input: Operand,
    /// `[m, k]` E4M3, contiguous: receives the codes.
    #[written]
    pub out: Operand,
    /// `[1]` F32: the reciprocal of the activation's scale, which an element is multiplied by
    /// before it is rounded.
    pub encode: Operand,
}

/// Encoding a 16-bit activation into per-tensor E4M3; see the module documentation.
pub struct Fp8Quantize;

impl Operator for Fp8Quantize {
    const NAME: &'static str = proto::module::operator::FP8_QUANTIZE;

    type Args<'a> = Fp8QuantizeArgs;
}

/// The arguments of `fp8_gemm`.
#[derive(Clone, crate::Args)]
pub struct Fp8GemmArgs {
    /// `[m, k]` E4M3, unit-strided per row, rows any stride apart: the encoded activation.
    pub input: Operand,
    /// `[n, k]` E4M3, contiguous: the weight, one row per output column.
    pub weight: Operand,
    /// `[n]` in the output type: added to every row when present.
    pub bias: Option<Operand>,
    /// `[m, n]` BF16 or FP16, contiguous: receives the product.
    #[written]
    pub out: Operand,
    /// `[1]` F32: `input_scale · weight_scale`, the factor the FP32 accumulator is dequantized by.
    pub alpha: Operand,
}

/// The per-tensor FP8 product; see the module documentation.
pub struct Fp8Gemm;

impl Operator for Fp8Gemm {
    const NAME: &'static str = proto::module::operator::FP8_GEMM;

    type Args<'a> = Fp8GemmArgs;
}
