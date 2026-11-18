//! Rotary position factors and the query/key normalization fused with their rotation.
//!
//! Two operators, because the factors are shared by every layer and the rotation is not:
//!
//! - `rotary_factors` turns a position per token into the cosine and sine factors of that position,
//!   once per forward. The frequency table itself is a device tensor: it is computed once at the
//!   loading boundary from the checkpoint's rope parameters (`inv_freq`) and
//!   never recomputed per step.
//! - `qk_norm_rope` normalizes each head's row by its RMS, applies the rotation in FP32 and rounds
//!   once into the output dtype, for queries and keys in one launch.
//!
//! The rotation this operator expresses is the one the checkpoint's model uses: a rotation of
//! `rotated` dimensions of each head, in either the half-split pairing (`x[i]` against
//! `x[i + d/2]`, GPT-NeoX) or the interleaved pairing (`x[2i]` against `x[2i+1]`).
//! A model that rotates several axes with different factors (multimodal position embeddings) cuts
//! the rotated columns into one section per position axis ([`FactorsArgs::sections`]).

use crate::Operator;
use crate::operand::Operand;

/// How the rotation pairs the elements of a head.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Rotation {
    /// `x[i]` rotates against `x[i + d/2]`.
    Half,
    /// `x[2i]` rotates against `x[2i + 1]`.
    Interleaved,
}

/// The most position axes a sectioned rotation reads.
///
/// The M-RoPE layout cuts the head into three (time, height, width); a fourth is room for a
/// model that adds a modality axis, and the kernels' per-column search is a scan over four entries.
pub const MAX_AXES: usize = 4;

/// The axis each compact frequency reads under a contiguous cut: axis `a` takes the next
/// `widths[a]` frequencies, in axis order.
///
/// `widths` are rotated elements per axis, as [`FactorsArgs::sections`] carries them, and the
/// answer has one entry per *frequency* — half a section, because a frequency drives one rotation
/// pair. It is the host statement of the rule the sectioned `rotary_factors` program applies, so a
/// model and its test can agree with the kernel without a device call.
pub fn section_axes(widths: &[u32]) -> Vec<u32> {
    let mut axes = Vec::new();
    for (axis, width) in widths.iter().enumerate() {
        // A section of `w` rotated elements is `w / 2` frequencies.
        axes.extend(std::iter::repeat_n(axis as u32, (*width / 2) as usize));
    }
    axes
}

/// The axis each compact frequency reads under interleaved M-RoPE.
///
/// Frequency `j` reads axis `j % n` while `j < widths[axis] · n`, and axis 0 otherwise, where `n` is
/// the number of axes: every axis keeps frequencies from the whole spectrum, each receives exactly
/// its section width, and the frequencies a narrow section cannot claim fall to the first axis.
pub fn interleaved_axes(widths: &[u32]) -> Vec<u32> {
    let count = widths.len() as u32;
    if count == 0 {
        return Vec::new();
    }
    let total: u32 = widths.iter().map(|width| width / 2).sum();
    (0..total)
        .map(|frequency| {
            let axis = frequency % count;
            if frequency < (widths[axis as usize] / 2) * count {
                axis
            } else {
                0
            }
        })
        .collect()
}

/// The arguments of `rotary_factors`.
#[derive(Clone, crate::Args)]
pub struct FactorsArgs<'a> {
    /// `[…, tokens]` positions, in any leading shape; every element is one token's position.
    ///
    /// A sectioned rotation's positions are `[axes, tokens]` (or `[axes, …, tokens]`): one
    /// coordinate per axis per token, contiguous, so axis `a`'s coordinates start at `a * tokens`.
    pub positions: Operand,
    /// `[columns]`, the angle per rotated dimension, in radians per position unit.
    pub frequencies: Operand,
    /// `[tokens, columns]`, the cosine factors.
    #[written]
    pub cosine: Operand,
    /// `[tokens, columns]`, the sine factors.
    #[written]
    pub sine: Operand,
    /// The factor every cosine and sine is multiplied by.
    pub scale: f32,
    /// Rotated elements each position axis owns, in axis order, at most [`MAX_AXES`] of them;
    /// empty for one-dimensional positions.
    ///
    /// A multimodal transformer's positions are one coordinate per axis (time, height, width), and
    /// the head's columns are cut into one section per axis, so column `j` rotates by the
    /// coordinate of the axis its section belongs to (M-RoPE).
    pub sections: &'a [u32],
    /// Whether the axes interleave over the frequencies instead of cutting them in order.
    ///
    /// The default, a contiguous cut, gives axis `a` the next `sections[a]` frequencies.
    /// Interleaved M-RoPE instead cycles the axes over the whole spectrum: frequency `j` reads axis
    /// `j % axes` while `j < sections[axis] · axes` and axis 0 otherwise, so every axis keeps
    /// frequencies from the whole range (see [`interleaved_axes`]). One axis has no cycle.
    pub interleaved: bool,
}

/// Position to rotary factor.
pub struct RotaryFactors;

impl Operator for RotaryFactors {
    const NAME: &'static str = proto::module::operator::ROTARY_FACTORS;

    type Args<'a> = FactorsArgs<'a>;
}

/// The arguments of `qk_norm_rope`.
#[derive(Clone, crate::Args)]
pub struct QkNormRopeArgs {
    /// `[tokens, q_heads, head_dim]` queries, before normalization.
    pub query: Operand,
    /// `[tokens, k_heads, head_dim]` keys, before normalization.
    pub key: Operand,
    /// `[head_dim]`, the query normalization's scale; `None` for a normalization with no learned
    /// scale.
    pub q_weight: Option<Operand>,
    /// `[head_dim]`, the key normalization's scale; `None` exactly when `q_weight` is.
    pub k_weight: Option<Operand>,
    /// `[tokens, rotated/2]`, the cosine factors of each token's position.
    ///
    /// A multimodal transformer rotates the leading channels of a head and leaves the rest as they
    /// are — e.g. 96 of 128 — so the tables carry `rotated / 2` pair columns rather than
    /// `head_dim / 2`, and the program copies the trailing channels through. FP32 is the trained
    /// transformers' form; a block may rotate with factors rounded to its activation type, as a
    /// reference's `.to(compute_dtype)` does.
    pub cosine: Operand,
    /// `[tokens, rotated/2]`, the sine factors of each token's position.
    pub sine: Operand,
    /// `[tokens, q_heads, head_dim]` normalized, rotated queries.
    #[written]
    pub q_out: Operand,
    /// `[tokens, k_heads, head_dim]` normalized, rotated keys.
    #[written]
    pub k_out: Operand,
    /// How the rotation pairs the elements of a head.
    pub rotation: Rotation,
    /// The RMS floor of the per-head normalization.
    pub epsilon: f32,
    /// Whether the learned scales are stored zero-centred: each normalized head is multiplied by
    /// `1 + weight`, the one added in FP32. Only a weighted normalization has scales to centre.
    pub centred: bool,
    /// Whether the queries and keys are views into wider rows, and the factor table repeats.
    ///
    /// `false` is the packed form: `[tokens, heads, head_dim]` contiguous, one factor row per
    /// token. `true` is the strided form. Its queries and keys are column ranges of one merged
    /// projection, turned where they lie: a token's row advances by the view's own stride, and the
    /// attention reads the same ranges, whose keys and values share that stride. One launch may
    /// cover many tiles that share a position table, so token `t` reads factor row
    /// `t % table rows`. The form has no learned scale and its outputs are its inputs.
    pub strided: bool,
}

/// Per-head RMS normalization fused with the rotary rotation.
pub struct QkNormRope;

impl Operator for QkNormRope {
    const NAME: &'static str = proto::module::operator::QK_NORM_ROPE;

    type Args<'a> = QkNormRopeArgs;
}

/// The arguments of `rope_apply`.
#[derive(Clone, crate::Args)]
pub struct RopeApplyArgs {
    /// `[tokens, heads, head_dim]`: the values to rotate.
    pub x: Operand,
    /// `[tokens, rotated/2]` FP32: the cosine factors of each token's position. The channels of
    /// each head past `rotated` pass through.
    pub cosine: Operand,
    /// `[tokens, rotated/2]` FP32: the sine factors of each token's position.
    pub sine: Operand,
    /// `[tokens, heads, head_dim]`, in the output's element type.
    #[written]
    pub out: Operand,
    /// How the rotation pairs the elements of a head.
    pub rotation: Rotation,
}

/// The rotary rotation alone: no normalization, and the unit-modulus scale is in the tables.
///
/// A vision tower rotates its queries and keys without the per-head RMS norm that a text decoder
/// fuses into [`QkNormRope`], and a host may prepare the cosine and sine tables itself (one image's
/// positions are cheap to evaluate), so the operator takes the tables as views rather than
/// positions and frequencies. The rotation is the same program shape: a head's first `rotated`
/// channels rotate in the call's pairing, the rest pass through, and the arithmetic is FP32 with
/// one rounding into the output type.
pub struct RopeApply;

impl Operator for RopeApply {
    const NAME: &'static str = proto::module::operator::ROPE_APPLY;

    type Args<'a> = RopeApplyArgs;
}
