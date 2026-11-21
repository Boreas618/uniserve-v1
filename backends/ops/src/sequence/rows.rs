//! `copy_rows_batch`: the copies of rows between blocks of an overwritten context's fields, many
//! fields in one call (`evoserve::context::CopyRowsBatch`, whose kernel a package registers).
//!
//! ```text
//! views[v][dst_indices[j]] = sources[v][src_indices[j]]     both indices non-negative
//! ```
//!
//! With no sources each view copies within itself, skipping a row copied onto itself. Every view
//! is `[rows, columns]`, row-major, of one row width in bytes; the indices are `[count]` I32 and a
//! negative one names no row.

use crate::Op;
use crate::operand::Operand;

/// The arguments of `copy_rows_batch`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct BatchArgs {
    /// The views written, in place.
    #[written]
    pub views: Vec<Operand>,
    /// The views read, one for each written view, or none to read each written view itself.
    pub sources: Vec<Operand>,
    /// The destination row of each copy.
    pub dst_indices: Operand,
    /// The source row of each copy.
    pub src_indices: Operand,
}

/// Copies rows of many fields between blocks in one call.
pub struct CopyRowsBatch;

impl Op for CopyRowsBatch {
    const NAME: &'static str = "copy_rows_batch";

    type Args<'a> = BatchArgs;
}
