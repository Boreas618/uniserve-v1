//! `dynamic_scale`: the two factors a product over an encoded activation reads, measured from the
//! activation itself.
//!
//! ```text
//! amax   = max(max_i partials[i], floor)                 the activation's largest magnitude
//! encode = range / amax                                  the encoder's multiplier
//! alpha  = (amax / range) · (weight_amax / range)        the product's dequantization factor
//! ```
//!
//! `partials` are the largest magnitudes of parts of the activation (each row's, from `reduce`'s
//! `absmax`), `weight_amax` the largest magnitude of the weight the activation is multiplied by,
//! and `range` the format's largest code times its largest scale: `448` for per-tensor E4M3, and
//! `6 · 448` for NVFP4, whose E2M1 codes reach 6 under an E4M3 block scale of at most 448. An
//! activation divided by `amax / range` spans the format exactly, and the product of two operands
//! encoded that way is dequantized by the two scales' product.
//!
//! The divisions round to nearest (IEEE), as does the one product, so every implementation writes
//! the same bits: the weight's scale `weight_amax / range` is the number the loader encoded the
//! weight with. `floor` keeps `encode` finite for an activation of zeros, whose codes are zeros at
//! any multiplier.
//!
//! One program reads every partial, `tile` at a time: the count is a row count, a few tens of
//! thousands at most, and the result is two words that the encode and the product wait for.

use crate::Operator;
use crate::operand::Operand;

/// The range of per-tensor E4M3: its largest finite magnitude.
pub const FP8_RANGE: f32 = crate::fp8::E4M3_MAX;

/// The range of NVFP4: the largest E2M1 code under the largest E4M3 block scale, `6 · 448`.
pub const NVFP4_RANGE: f32 = crate::fp4::E2M1_MAX * crate::fp8::E4M3_MAX;

/// The least largest magnitude the factors are computed from: below every magnitude a trained
/// network's 16-bit activation carries that is not zero, and small enough that both ranges'
/// multipliers stay finite.
pub const FLOOR: f32 = 1e-12;

/// The arguments of one `dynamic_scale`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[count]`, contiguous, at least one, BF16, FP16 or FP32: the largest magnitudes of the
    /// activation's parts.
    pub partials: Operand,
    /// `[1]` F32: the largest magnitude of the weight.
    pub weight_amax: Operand,
    /// `[1]` F32: receives the encoder's multiplier `range / amax`.
    #[written]
    pub encode: Operand,
    /// `[1]` F32: receives the product's factor `(amax / range) · (weight_amax / range)`.
    #[written]
    pub alpha: Operand,
    /// The format's largest code times its largest scale.
    pub range: f32,
    /// The least `amax` the factors are computed from.
    pub floor: f32,
}

/// The factors of a product over an activation encoded at its own measured scale.
pub struct DynamicScale;

impl Operator for DynamicScale {
    const NAME: &'static str = proto::module::operator::DYNAMIC_SCALE;

    type Args<'a> = Args;
}
