//! `transpose`: a row-major `[rows, columns]` matrix written as a row-major `[columns, rows]` one.
//!
//! The audio encoder keeps `[batch, channels, frames]` throughout and attends over frames, so it has
//! to move frames to the leading axis before its qkv projection and back after it. No view can stand
//! in: the layers on either side read contiguous rows, and a transposed view is not one.
//!
//! ```text
//! out[i, o] = input[o, i]                    out [columns, rows], input [rows, columns]
//! ```
//!
//! Both sides are contiguous, which is what makes this a *layout* operator rather than a general
//! gather: a strided side is refused with the offending stride in the message. A program reads a
//! `block × block` tile of the source coalesced along its columns, transposes it through shared
//! memory, and writes it coalesced along the destination's columns, bounds-checking the edges — the
//! textbook tiled transpose, chosen because the naive one writes one element per cache line.
//!
//! **Both extents are launch values.** The frame count varies per request while the arithmetic does
//! not, so a program compiled for an extent would recompile the audio encoder for every clip
//! length: a program is compiled for the element type and the tile alone.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one transpose.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[rows, columns]` the source, contiguous, of FP32, BF16 or F16 elements.
    pub input: Operand,
    /// `[columns, rows]` the destination, contiguous, of the source's element type.
    #[written]
    pub out: Operand,
}

/// Write a row-major matrix into the transposed row-major matrix.
pub struct Transpose;

impl Operator for Transpose {
    const NAME: &'static str = proto::module::operator::TRANSPOSE;

    type Args<'a> = Args;
}
