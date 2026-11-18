//! `position_interpolate`: resample a learned position table to another grid, on the device.
//!
//! A vision tower is trained at one image resolution and runs at several. Its position table is a
//! learned `[in_side · in_side, channels]` tensor, and the reference resamples it bilinearly to the
//! grid the image actually has
//! (`F.interpolate(pos_embed.reshape(1, side, side, -1), scale, mode="bilinear",
//! align_corners=False)`), per image, inside the forward pass. That cannot be host math: the table
//! lives on the device (it is a weight), and a host round trip per image would synchronize the
//! stream in the middle of a captured graph.
//!
//! The host still does what it is good at — four tap indices and four `f32` weights per output point
//! — and the program gathers and weights:
//!
//! ```text
//! out[j] = Σ_{t < 4} weight[j, t] · table[indices[j, t]]
//! ```
//!
//! **Which resampling rule this is, the program does not know.** Corner alignment or half-pixel
//! alignment, edge clamping or edge extension — those are the caller's convention, and each tower has
//! its own: one tower may resample with corner alignment and a clamped last sample
//! (`torch.linspace(0, extent - 1, size)` with
//! `upper = (lower + 1).clamp(max = extent - 1)`), which is *not* the `align_corners = false` rule
//! any one framework defaults to. So the caller computes the four tap indices and four f32 weights
//! for every output point, once per grid, and the program applies them: no alignment rule, no
//! clamping, no division by a side — a shared operator must not bake one caller's convention in.
//!
//! The program multiplies in FP32 and rounds once into the output's dtype. The weights of one output
//! point are the caller's normalization too: a clamped point is not a uniform four-way average.

use crate::Operator;
use crate::operand::Operand;

/// Taps one output point reads: four for a bilinear resample of a two-dimensional grid.
pub const TAPS: u64 = 4;

/// The arguments of one resample.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[in_side · in_side, channels]` the learned table, row-major.
    pub table: Operand,
    /// `[points, 4]` i32 tap indices into the table's points.
    ///
    /// Every index must be below `in_side²`: the program does not range-check a table it cannot read
    /// on the host, so building taps inside the table is the caller's obligation and a table that
    /// violates it reads a neighbouring point rather than failing.
    pub indices: Operand,
    /// `[points, 4]` FP32 tap weights, normalized by the caller.
    pub weights: Operand,
    /// `[points, channels]` the resampled table, row-major, of the table's element type.
    #[written]
    pub out: Operand,
}

/// Bilinear resample of a learned position table.
pub struct PositionInterpolate;

impl Operator for PositionInterpolate {
    const NAME: &'static str = proto::module::operator::POSITION_INTERPOLATE;

    type Args<'a> = Args;
}
