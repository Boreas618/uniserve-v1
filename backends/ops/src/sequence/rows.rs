//! `rows`: place or accumulate the rows a model picks out by index.
//!
//! Two modalities feed rows into a sequence: an image's vision tokens replace the placeholder rows
//! the text has reserved for them, and a deep-stack tap adds a tower's rows into rows that already
//! hold a residual. They differ in one operation and share everything else — the index of the
//! destination row, the width of a row, and the order the rows are copied in — so they are one
//! operator with a mode rather than two, and the mode is compiled in:
//!
//! ```text
//! replace: destination[indices[j]] = source[j]          (a copy)
//! add:     destination[indices[j]] += source[j]         (one rounding into the output's dtype)
//! place:   destination[indices[j]] = source[j]          for indices[j] ≥ 0; a negative index
//!                                                       names no row and writes nothing
//! ```
//!
//! `place` is the write of per-request state a batch's tokens leave (a ring of recent rows, the
//! key of a group a token completes): a token that leaves none, or a padding token of a bucket
//! wider than its batch, states a negative index, which is `u32::MAX`, the slot that addresses
//! nothing, read as i32.
//!
//! `indices` is `[count]` i32 and may repeat: a repeated index is written, or added, more than once,
//! in the order it appears, so the caller controls the sum order and repeated calls of one launch
//! agree bit for bit. The rows themselves are `[rows, columns]`, the source is `[count, columns]` and
//! the index view is `[count]`, which is the one relation a call can hold.
//!
//! # What an index outside `[0, rows)` does
//!
//! **It writes there.** The kernel takes the index as an address, `destination[indices[j]]`, and masks
//! only the columns: an index of 16 127 against a 1 797-row destination stores into whatever the arena
//! put next, because a device value cannot be checked on the host and this kernel states no bound.
//!
//! The guard is therefore **the object that builds the table**: its provenance must be the same buffer
//! as the destination it is launched against, and a caller that cannot say which buffer a table came
//! from must not launch it. A kernel-side assert was considered and rejected: it would put one
//! instruction per scatter on every launch to detect a table a refusal upstream already makes
//! unrepresentable.
//!
//! The program covers one (row, element block) of the source per block, so a row's elements are
//! never split across two blocks that could race on the same destination row. A replace moves
//! elements and is exact; an add performs one addition in the output's dtype.

use crate::Op;
use crate::operand::Operand;

/// What a call does with the rows it picks out.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mode {
    /// The destination row becomes the source row.
    Replace,
    /// The destination row gains the source row.
    Add,
    /// The destination row becomes the source row, and a negative index writes nothing.
    Place,
}

/// The arguments of one `rows`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[count, columns]` the rows to place (or `[src_rows, columns]` when `source_indices` is set).
    pub source: Operand,
    /// `[rows, columns]` the sequence the rows land in, row-major, of the source's element type.
    #[written]
    pub destination: Operand,
    /// `[count]` i32: the destination row of each source row.
    pub indices: Operand,
    /// Optional `[count]` i32: source row index for each copy (`destination[indices[j]] =
    /// source[source_indices[j]]`), avoiding an intermediate gather allocation.
    pub source_indices: Option<Operand>,
    /// What the call does with the picked-out rows.
    pub mode: Mode,
}

/// Row writes and accumulation.
pub struct Rows;

impl Op for Rows {
    const NAME: &'static str = "rows";

    type Args<'a> = Args;
}
