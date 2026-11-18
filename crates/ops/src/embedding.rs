//! Masked vocabulary embedding.
//!
//! The vocabulary is sharded across tensor-parallel ranks, and the mathematical embedding of a
//! token that lies in another rank's shard is zero on this rank: every rank adds its own rows and
//! the ranks then all-reduce, which the layer performs. The operator
//! is therefore a gather with a mask, and two implementations of it agree bit for bit.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `embedding`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[tokens]` token ids, U32, I32 or I64.
    pub ids: Operand,
    /// `[rows, hidden]`, this shard's vocabulary rows.
    pub weight: Operand,
    /// `[tokens, hidden]`, of the weight's element type; a token outside this shard's range is
    /// written as zeros.
    #[written]
    pub out: Operand,
    /// The first vocabulary id this shard holds: the shard's rows are ids `first..first + rows`.
    pub first: u32,
}

/// Vocabulary-sharded embedding lookup.
pub struct Embedding;

impl Operator for Embedding {
    const NAME: &'static str = proto::module::operator::EMBEDDING;

    type Args<'a> = Args;
}
