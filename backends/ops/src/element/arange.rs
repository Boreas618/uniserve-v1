//! `arange`: every element of a row-major window set to its zero-based row-major position.
//!
//! ```text
//! destination[i] = i
//! ```
//!
//! The destination is a row-major integer window (`u8`, `i16`, `u32`, `i32`, or `i64`), matching
//! `hlse::primitives::Arange`. Computing `0 .. len` on the device avoids host-to-device input
//! copies inside captured graphs so replays need no per-step meta forward to stage constant index
//! tables.

use crate::Op;
use crate::Operand;

/// The arguments of one `arange`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args {
    /// The integer elements to set to `0 .. destination.numel()`: a row-major window.
    #[written]
    pub destination: Operand,
}

/// Zero-based row-major positions stored over a row-major integer window.
pub struct Arange;

impl Op for Arange {
    const NAME: &'static str = "arange";

    type Args<'a> = Args;
}
