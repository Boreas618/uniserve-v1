//! `arange`: every element of a row-major window set to its own position in the window.
//!
//! ```text
//! destination[i] = i
//! ```
//!
//! `i` counts the window's elements in row-major order from zero, so a `[n]` destination holds
//! `0, 1, .., n − 1` and a `[2, 3]` one holds `0 .. 6` row by row. The destination holds an
//! integer element (`u8`, `i16`, `u32`, `i32` or `i64`), and a position wider than it wraps as
//! the host's `as` conversion of the position does. The positions are computed on the device, so
//! a forward that needs `0 .. n` moves no host value for it, and a captured graph of it has no
//! input copy to compute before a replay. Another offset or step is an affine map of the result.

use crate::Op;
use crate::Operand;

/// The arguments of one `arange`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args {
    /// The elements to set: a row-major window of an integer element type.
    #[written]
    pub destination: Operand,
}

/// Each element of a row-major window set to its row-major position.
pub struct Arange;

impl Op for Arange {
    const NAME: &'static str = "arange";

    type Args<'a> = Args;
}
