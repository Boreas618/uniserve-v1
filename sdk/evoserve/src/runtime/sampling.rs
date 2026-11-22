//! What a step does with the tokens it chooses, and the tables the base and the kernels that
//! choose them share.
//!
//! A row of a step carries its request's sampling parameters ([`parameters`]); the `sample`
//! operator's kernel chooses each row's token from its logits under them and the record the
//! step lends ([`Sampling`]). The base commits the chosen tokens into the slots' progress after
//! the step's forward (`crate::progress::Commit`). The base writes the tables and calls the
//! operators; a package's kernels read them, so the tables are stated here, once, for both.

use crate::kernel::{Arg, Op, listed};
use crate::tensor::Tensor;
use crate::{Error, Result, base};

/// The sampling parameters of one row, `[rows, PARAMETER_COLUMNS]` FP32, which a step's producer
/// writes and the sampling kernels read, each at its fixed offset.
pub mod parameters {
    /// The columns of one row.
    pub const PARAMETER_COLUMNS: u32 = 8;

    /// The temperature; zero chooses the largest shaped logit.
    pub const TEMPERATURE: u32 = 0;
    /// The top-k width, 0 to keep every candidate.
    pub const TOP_K: u32 = 1;
    /// The nucleus threshold.
    pub const TOP_P: u32 = 2;
    /// The min-p threshold.
    pub const MIN_P: u32 = 3;
    /// The repetition penalty, 1 for none.
    pub const REPETITION_PENALTY: u32 = 4;
    /// The frequency penalty, 0 for none.
    pub const FREQUENCY_PENALTY: u32 = 5;
    /// The presence penalty, 0 for none.
    pub const PRESENCE_PENALTY: u32 = 6;
    /// The log-probabilities the row reports: 0 for none, and otherwise one more than the most
    /// likely candidates it reports beside its token's. A step that scores its rows scores only
    /// the rows of a positive value, and selects candidates only for rows above one.
    pub const LOGPROBS: u32 = 7;
}

/// What the base lends the `sample` operator's kernel of the rows of a step: every row's
/// sampling parameters and the state of the slot it continues, which shape its logits, and the
/// draws a sampled step takes its tokens by.
///
/// A kernel chooses each row's token from its logits under the record: a step with no draws
/// takes each row's largest shaped logit; any other draws from each row's shaped distribution
/// and states which rows' draws are valid. Every field but the draws, the extra tokens, the
/// validity, the scores and a strided step's tree is lent by every step that lends a record.
///
/// In a step whose bucket has a stride above one ([`Bucket::stride`]), every token is a sampling
/// row: row `r · stride + u` is token `u` of request `r`, whose `stride` tokens form a tree
/// ([`Self::inputs`], [`Self::parents`]). Its penalties weigh its slot's counts plus the ids of
/// the tokens on its path to the root, `inputs[r, v]` for `v = u`, `parents[r, u]`, … up to the
/// root, which is not added: the slot's counts already hold the root, the token the commit before
/// installed.
///
/// [`Bucket::stride`]: crate::schedule::Bucket::stride
pub struct Sampling {
    /// `[rows, PARAMETER_COLUMNS]` F32: each row's parameters ([`parameters`]).
    pub parameters: Tensor,
    /// `[rows]` U32: the slot each row continues, whose counts and bias it reads; `u32::MAX`,
    /// read as -1, for a row of no slot.
    pub slots: Tensor,
    /// `[slots, vocabulary]` I32: how often each slot's request has seen each token, which its
    /// penalties weigh.
    pub counts: Tensor,
    /// `[slots, vocabulary]` F32: each slot's bias row, its request's logit bias and `-inf`
    /// outside its allowed set; read only by a row whose adjustment flag names it.
    pub bias: Tensor,
    /// `[rows, 2]` U32: whether each row adds its slot's bias row, and the index of its ban mask
    /// among `bans` (`u32::MAX`, read as -1, for none).
    pub adjustments: Tensor,
    /// `[masks, ceil(vocabulary / 32)]` U32: ban masks, bit `t % 32` of word `t / 32` banning
    /// token `t`.
    pub bans: Tensor,
    /// `[rows]` F32 uniform draws in `[0, 1)`; unbound for a step that takes the largest logits.
    pub draws: Tensor,
    /// `[rows, extras]` U32: tokens each row counts besides its slot's (a verification's drafts
    /// before it), `u32::MAX` counting nothing; unbound for a step that counts none.
    pub extras: Tensor,
    /// `[rows]` I32, written: whether each row's draw is valid; unbound for a step with no draws.
    pub valid: Tensor,
    /// `[rows]` F32, written: each chosen token's log-probability under its row's raw logits;
    /// unbound for a step that reports no scores.
    pub logprobs: Tensor,
    /// `[rows]` I32, written: each chosen token's one-based competition rank in its row.
    pub ranks: Tensor,
    /// `[rows, candidates]` F32, written: each row's most likely log-probabilities, the largest
    /// first; unbound for a step that reports scores but no candidates.
    pub values: Tensor,
    /// `[rows, candidates]` U32, written: their tokens.
    pub ids: Tensor,
    /// `[rows]` U32: the token a verification's row drafted, which it commits where it accepts
    /// it (`u32::MAX` for a row that drafted none); unbound outside a verification that reports
    /// scores.
    pub drafts: Tensor,
    /// `[rows]` F32, written: each draft's log-probability under its row's raw logits.
    pub draft_logprobs: Tensor,
    /// `[rows]` I32, written: each draft's rank in its row.
    pub draft_ranks: Tensor,
    /// `[requests, stride]` U32: each request's token ids in a strided step (`Batch::ids`), the
    /// tree its rows' penalty histories follow; unbound for a step of stride one or a packed
    /// step.
    pub inputs: Tensor,
    /// `[requests, stride]` I32: each token's parent among its request's tokens
    /// (`Batch::parents`), −1 for the root and for a column of no proposal; unbound with
    /// `inputs`.
    pub parents: Tensor,
}

/// The sampling record the step in progress lends, `None` where it lends none (a step outside
/// the base's selection, such as a drafter's, which takes each row's largest logit).
///
/// # Errors
///
/// The base's refusal of the lending, or a record of another number of fields.
pub fn lent() -> Result<Option<Sampling>> {
    let Some(handles) = base::sampling()? else {
        return Ok(None);
    };
    let tensor = |handle: u32| match handle {
        0 => Tensor::unbound(),
        handle => Tensor::from_handle(handle),
    };
    let [
        parameters,
        slots,
        counts,
        bias,
        adjustments,
        bans,
        draws,
        extras,
        valid,
        logprobs,
        ranks,
        values,
        ids,
        drafts,
        draft_logprobs,
        draft_ranks,
        inputs,
        parents,
    ] = handles[..]
    else {
        return Err(Error::new(format!(
            "a sampling record of {} fields, where it has eighteen",
            handles.len()
        )));
    };
    Ok(Some(Sampling {
        parameters: tensor(parameters),
        slots: tensor(slots),
        counts: tensor(counts),
        bias: tensor(bias),
        adjustments: tensor(adjustments),
        bans: tensor(bans),
        draws: tensor(draws),
        extras: tensor(extras),
        valid: tensor(valid),
        logprobs: tensor(logprobs),
        ranks: tensor(ranks),
        values: tensor(values),
        ids: tensor(ids),
        drafts: tensor(drafts),
        draft_logprobs: tensor(draft_logprobs),
        draft_ranks: tensor(draft_ranks),
        inputs: tensor(inputs),
        parents: tensor(parents),
    }))
}

/// The words of one ban mask over a `vocabulary`-wide row: one bit per token.
pub const fn ban_words(vocabulary: u32) -> u32 {
    vocabulary.div_ceil(32)
}

/// The scores of one token per row under the row's raw logits: its log-probability and its
/// one-based competition rank (one plus the entries strictly above it), and each row's most likely
/// candidates.
///
/// A token that names no position (`u32::MAX`) scores 0 at rank 0. A call whose candidate outputs
/// are zero wide scores the tokens alone.
pub struct Logprobs;

/// The arguments of [`Logprobs`].
pub struct LogprobsArgs<'a> {
    /// `[rows, vocabulary]` F32, BF16 or F16 raw logits, unit-strided along a row.
    pub logits: &'a Tensor,
    /// `[rows]` U32: the token of each row scored.
    pub tokens: &'a Tensor,
    /// `[rows]` F32, written: each token's log-probability.
    pub logprobs: &'a mut Tensor,
    /// `[rows]` I32, written: each token's rank.
    pub ranks: &'a mut Tensor,
    /// `[rows, candidates]` F32, written: each row's most likely log-probabilities, the largest
    /// first.
    pub values: &'a mut Tensor,
    /// `[rows, candidates]` U32, written: their tokens.
    pub ids: &'a mut Tensor,
}

impl Op for Logprobs {
    const NAME: &'static str = "logprobs";
    type Args<'a> = LogprobsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut LogprobsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.logits),
            Arg::Read(arguments.tokens),
            Arg::Write(arguments.logprobs),
            Arg::Write(arguments.ranks),
            Arg::Write(arguments.values),
            Arg::Write(arguments.ids),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<LogprobsArgs<'a>> {
        let [logits, tokens, logprobs, ranks, values, ids] = listed(Self::NAME, arguments)?;
        Ok(LogprobsArgs {
            logits: logits.read()?,
            tokens: tokens.read()?,
            logprobs: logprobs.write()?,
            ranks: ranks.write()?,
            values: values.write()?,
            ids: ids.write()?,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::base::test_objects::{Dispatcher, scope};
    use crate::interface::{Interface, output};
    use crate::objects::{DeviceObject, TensorObject};

    /// Lends a step's sampling record of the handles `record`, and releases what it lent.
    struct Step {
        record: Vec<u32>,
    }

    impl Dispatcher for Step {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            _input: &[u8],
        ) -> Result<Vec<u8>> {
            let method = method as usize;
            match interface {
                "Device" if <dyn DeviceObject as Interface>::METHODS[method] == "sampling" => {
                    output(&Some(self.record.clone()))
                }
                "Tensor" if <dyn TensorObject as Interface>::METHODS[method] == "release" => {
                    output(&())
                }
                other => panic!("a sampling record's lending calls no {other} method {method}"),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            assert_eq!(interface, "Device");
            Ok(1)
        }
    }

    #[test]
    fn a_sampling_record_lends_a_strided_steps_tree_last_and_unbound_elsewhere() {
        // A strided step: every field bound, the tree last.
        let strided = Step {
            record: (1..=18).collect(),
        };
        let _ = scope(Box::new(strided), || {
            let record = lent().unwrap().unwrap();
            let fields = [
                &record.parameters,
                &record.slots,
                &record.counts,
                &record.bias,
                &record.adjustments,
                &record.bans,
                &record.draws,
                &record.extras,
                &record.valid,
                &record.logprobs,
                &record.ranks,
                &record.values,
                &record.ids,
                &record.drafts,
                &record.draft_logprobs,
                &record.draft_ranks,
                &record.inputs,
                &record.parents,
            ]
            .map(Tensor::handle);
            assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        });

        // A decode lends no tree: its handles are 0, and the record holds them unbound.
        let mut handles: Vec<u32> = (1..=16).collect();
        handles.extend([0, 0]);
        let _ = scope(Box::new(Step { record: handles }), || {
            let record = lent().unwrap().unwrap();
            assert!(!record.inputs.is_bound());
            assert!(!record.parents.is_bound());
            assert_eq!(record.draft_ranks.handle(), 16);
        });

        // A record of the sixteen fields before the tree is refused.
        let short = Step {
            record: (1..=16).collect(),
        };
        let _ = scope(Box::new(short), || assert!(lent().is_err()));
    }
}
