//! `index`: elements read or written at positions an index tensor names along one axis.
//!
//! ```text
//! gather        destination[.., j, ..]              = source[.., indices[.., j, ..], ..]
//! scatter_set   destination[.., indices[.., j, ..], ..]  = source[.., j, ..]
//! scatter_add   destination[.., indices[.., j, ..], ..] += source[.., j, ..]
//! ```
//!
//! The dots are the same positions on both sides: only the position along `axis` goes through the
//! indices. The source and the indices are read through their strides; the destination is
//! contiguous, the output of a `gather` and the tensor a scatter updates in place. Indices are
//! `u8`, `u32` or `i64`.
//!
//! A `gather` and a `scatter_set` convert nothing, so their elements are any a primitive moves: an
//! FP8 (`f8e4m3`) table is looked up as the bytes its elements are. A `scatter_add` computes, on
//! the element types the primitives compute with.
//!
//! # The five backend primitives
//!
//! The indices have the shape of the side that is traversed — the destination of a `gather`, the
//! source of a scatter — and an index vector that applies to every position off the axis is that
//! shape with a zero stride off the axis, as every broadcast operand is stated. So three functions
//! serve five primitives:
//!
//! | Primitive | Function | Indices |
//! | --- | --- | --- |
//! | `gather` | `gather` | one per destination element |
//! | `index_select` | `gather` | one per position along the axis, repeated off it |
//! | `scatter_set` | `scatter_set` | one per source element |
//! | `scatter_add_set` | `scatter_add` | one per source element |
//! | `index_add` | `scatter_add` | one per position along the axis, repeated off it |
//!
//! # What an index means
//!
//! An index equal to its type's largest value names no element: a `gather` stores zero for it and
//! a scatter skips it, which is the tensor library's host rule. Any other index is a position
//! along the axis and **is not checked**: a device value cannot be read on the host, so an index at
//! or past the extent reads or writes outside the operand. The caller holds its indices to the
//! extent.
//!
//! # Order
//!
//! A scatter traverses the axis in order within each column — the positions off the axis — and no
//! two columns share a destination element. Repeated indices are therefore well defined: the last
//! source along the axis is the one a `scatter_set` leaves, and a `scatter_add` adds its sources in
//! the order they lie along the axis, each addition evaluated in FP32 (FP64 for an FP64 element,
//! the element's own wrapping arithmetic for an integer) and rounded to nearest even into the
//! element type. That order and that arithmetic are the operator's, so two implementations agree
//! bit for bit. The cost of the order is that a column is sequential: a scatter's work is spread
//! over its columns, not along its axis.


use std::fmt;

use crate::Operator;
use crate::operand::Operand;

/// The function an `index` performs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Function {
    /// The destination reads the source at the indexed positions: `gather` and `index_select`.
    Gather,
    /// The source is stored at the indexed positions of the destination.
    ScatterSet,
    /// The source is added at the indexed positions of the destination: `scatter_add` and
    /// `index_add`.
    ScatterAdd,
}

impl Function {
    /// Every function.
    pub const ALL: [Self; 3] = [Self::Gather, Self::ScatterSet, Self::ScatterAdd];
}

impl fmt::Display for Function {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Gather => "gather",
            Self::ScatterSet => "scatter_set",
            Self::ScatterAdd => "scatter_add",
        })
    }
}

/// The arguments of one `index`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// The elements read, at any strides. A `gather` reads it at the indexed positions and it has
    /// the destination's shape off the axis; a scatter reads all of it.
    pub source: Operand,
    /// The positions along `axis`, at any strides, of `u8`, `u32` or `i64` elements: the shape of
    /// the destination for a `gather` and of the source for a scatter, with a zero stride wherever
    /// one index serves a whole axis.
    pub indices: Operand,
    /// The elements written, contiguous: all of them by a `gather`, the indexed ones by a
    /// scatter, which updates it in place and has the source's shape off the axis.
    #[written]
    pub destination: Operand,
    /// The axis the indices are positions along.
    pub axis: usize,
    /// The function performed.
    pub function: Function,
}

/// Elements read or written at indexed positions along one axis.
pub struct Index;

impl Operator for Index {
    const NAME: &'static str = proto::module::operator::INDEX;

    type Args<'a> = Args;
}
