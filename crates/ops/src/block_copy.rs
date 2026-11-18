//! Moving whole cache blocks: the snapshot and the scatter of a block copy.
//!
//! A state buffer stores each field block-major: axis 0 selects a block and the trailing axes are the
//! block's own rows, of any strides. A copy names its blocks with a device `int64` vector, so no
//! host read stands between two launches and a captured graph replays it:
//!
//! ```text
//! cache_block_snapshot   snapshot[row, :] = field[blocks[row], :]
//! cache_block_scatter    field[blocks[row], :] = snapshot[row, :]
//! ```
//!
//! The two launches run in that order: every source block is read into the snapshot before any
//! target is written, so the vectors may name overlapping blocks. A field that stores an encoded
//! format one byte wide is copied as bytes, which is why the element type here is the storage's.
//! The field's shape and strides are compiled into the copy, which unrolls the trailing axes'
//! address arithmetic.
//! A negative index reads block zero (the
//! inactive pair's placeholder) and writes nothing.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `cache_block_snapshot`.
#[derive(Clone, crate::Args)]
pub struct SnapshotArgs {
    /// The field's block-major storage, at any strides: axis 0 selects a block.
    pub field: Operand,
    /// `[count]` i64 device indices, at any stride: the block each row of the snapshot takes.
    pub blocks: Operand,
    /// `[count, width]`, contiguous, of the field's element type: receives the selected blocks,
    /// `width` the elements of one block.
    #[written]
    pub snapshot: Operand,
}

/// Read selected blocks of a state buffer into a contiguous snapshot.
pub struct CacheBlockSnapshot;

impl Operator for CacheBlockSnapshot {
    const NAME: &'static str = proto::module::operator::CACHE_BLOCK_SNAPSHOT;

    type Args<'a> = SnapshotArgs;
}

/// The arguments of `cache_block_scatter`.
#[derive(Clone, crate::Args)]
pub struct ScatterArgs {
    /// The field's block-major storage, at any strides; the selected blocks are overwritten.
    #[written]
    pub field: Operand,
    /// `[count]` i64 device indices, at any stride: the block each row of the snapshot goes to.
    pub blocks: Operand,
    /// `[count, width]`, contiguous, of the field's element type: the blocks to write.
    pub snapshot: Operand,
}

/// Write a contiguous snapshot into selected blocks of a state buffer.
pub struct CacheBlockScatter;

impl Operator for CacheBlockScatter {
    const NAME: &'static str = proto::module::operator::CACHE_BLOCK_SCATTER;

    type Args<'a> = ScatterArgs;
}
