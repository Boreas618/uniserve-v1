//! `logprobs`: the scores of one token per row under the row's raw logits, and each row's most
//! likely candidates (`uniserve::sampling::Logprobs`, whose kernel a package registers).
//!
//! A step's sampled tokens are scored by its `sample` operator's kernel over the sampling record
//! the step lends; the base calls this operator for the tokens a prompt's positions are scored
//! against, from the step's hidden states a few rows at a time.

use crate::Op;
use crate::operand::Operand;

/// The arguments of `logprobs`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct LogprobsArgs {
    /// `[rows, vocabulary]` raw logits.
    pub logits: Operand,
    /// `[rows]` U32: the token of each row scored; `u32::MAX` names no position.
    pub tokens: Operand,
    /// `[rows]` F32: each token's log-probability.
    #[written]
    pub logprobs: Operand,
    /// `[rows]` I32: each token's one-based competition rank.
    #[written]
    pub ranks: Operand,
    /// `[rows, candidates]` F32: each row's most likely log-probabilities; zero wide for a call
    /// that reports no candidates.
    #[written]
    pub values: Operand,
    /// `[rows, candidates]` U32: their tokens.
    #[written]
    pub ids: Operand,
}

/// Scores one token per row.
pub struct Logprobs;

impl Op for Logprobs {
    const NAME: &'static str = "logprobs";

    type Args<'a> = LogprobsArgs;
}
