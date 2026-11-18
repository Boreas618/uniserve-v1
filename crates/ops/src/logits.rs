//! The rows of a vocabulary matrix the logits head consumes, and the un-padding of a gathered
//! sharded vocabulary.
//!
//! `lm_head` computes the last position of every request only: `logits_gather` packs those rows of
//! the final hidden state into one matrix, and after the tensor-parallel head has gathered the
//! sharded logits, `vocab_unpad` drops the padding the sharded vocabulary carries.
//! Both operators only move values, so two implementations of either
//! agree bit for bit.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `logits_gather`.
#[derive(Clone, crate::Args)]
pub struct GatherArgs {
    /// `[tokens, columns]` hidden state of the whole batch.
    pub hidden: Operand,
    /// `[count]` i32 indices of the rows to keep, in request order.
    pub rows: Operand,
    /// `[count, columns]` the packed rows, of the hidden state's element type.
    #[written]
    pub out: Operand,
}

/// Gather the last position of every request into one matrix.
pub struct LogitsGather;

impl Operator for LogitsGather {
    const NAME: &'static str = proto::module::operator::LOGITS_GATHER;

    type Args<'a> = GatherArgs;
}

/// The arguments of `vocab_unpad`.
#[derive(Clone, crate::Args)]
pub struct UnpadArgs {
    /// `[rows, padded]` the gathered logits: `ranks` shards of `[rows, padded / ranks]`, rank by
    /// rank, as a collective gather lays them.
    pub gathered: Operand,
    /// `[rows, vocabulary]`: the vocabulary the model uses, at most `padded` wide.
    ///
    /// Its element type is its own: this operator is the last one before the sampler, whose
    /// candidate buffer is FP32 by design, so the head's product in the model's type is widened
    /// here, once, exactly. A narrowing pair (FP32 logits into a BF16 output) rounds once.
    #[written]
    pub out: Operand,
    /// The ranks whose shards the gather holds; one for an unsharded head.
    pub ranks: u32,
}

/// Drop the padding of a gathered sharded vocabulary.
pub struct VocabUnpad;

impl Operator for VocabUnpad {
    const NAME: &'static str = proto::module::operator::VOCAB_UNPAD;

    type Args<'a> = UnpadArgs;
}
