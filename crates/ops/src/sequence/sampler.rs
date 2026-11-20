//! Sampling: shaping the logits of a request, choosing among its candidates, and reading back the
//! selected values.
//!
//! The steps are separate operators because each is replaced on its own during an update; the
//! `Sampler` layer calls them in this order:
//!
//! 1. `logits_shape` applies the request's logit adjustments, then its penalties, and divides by its
//!    temperature. The adjustments come first, in vLLM's order (allowed set, bad words and the
//!    `min_tokens` floor, then the logit bias, then the penalties): a row that reads its slot's bias
//!    row adds it, which is `-inf` outside the request's allowed set, and a token the row bans
//!    becomes `-inf`. A `-inf` logit passes the penalties and the temperature unchanged, so masking
//!    before or after them is the same, and the bias is the one adjustment whose place matters: the
//!    repetition penalty scales the biased logit. A row that reads no bias row and bans nothing is
//!    shaped exactly as without the adjustments, rounding for rounding. **A row whose
//!    temperature is zero divides by one**, not by zero: callers select those rows by argmax, and
//!    without that rule every greedy request would be shaped into `inf` and `nan` logits. The
//!    shaped row is then the penalized logits themselves, so the row's largest candidate is its
//!    greedy token.
//! 2. `sampling_from_logits` draws one token per row from one uniform draw, under the row's top-k
//!    width, its nucleus threshold and its min-p threshold, and reports whether the row's kept
//!    candidates form a usable distribution. It inverts the kept candidates' cumulative
//!    distribution **in ascending token id**, so a draw is deterministic for a fixed random value
//!    whatever order equal logits are kept in. A consequence worth stating: a draw of zero selects
//!    the *lowest token id* of each row's kept candidates, not its largest logit — no draw path
//!    produces a greedy token.
//! 3. `argmax` picks the largest shaped logit, which is a row's greedy token: with the divide-by-one
//!    rule the shaped row keeps the logits' order, so its largest entry is the temperature-zero
//!    token. The layer computes it separately — an argmax, gathered across the tensor-parallel
//!    ranks — because no draw produces it.
//! 4. `top_k` keeps the `width` largest entries of each row, sorted, with the vocabulary id of
//!    each: a selection of a model's own (Qwen4's kept attention groups), not a step of the draw.
//! 5. `log_softmax` and `logprob_gather` report the log-probability of the tokens the caller asks
//!    for, and `top_logprobs` the largest log-probabilities of a row.
//!
//! A chosen token id is exact: two implementations that disagree about a token disagree about the
//! sample.

pub use proto::module::sampler::PARAMETER_COLUMNS;
use tensor::DType;

use crate::operand::Operand;
use crate::{Error, Op, Result};

/// The element type the sampling kernels read an index as: a token id, a slot or a mask index
/// reaches them as `I32`, where the entry that names nothing is `-1`.
pub const INDEX: DType = DType::I32;

/// The arguments of `logits_shape`.
#[derive(Clone, ops::Args)]
pub struct ShapeArgs {
    /// `[rows, vocabulary]` raw logits.
    pub logits: Operand,
    /// `[slots, vocabulary]` i32 counts of the tokens every slot has already seen.
    pub counts: Operand,
    /// `[rows]` i32: the slot whose counts each row reads.
    pub slots: Operand,
    /// `[rows, PARAMETER_COLUMNS]` f32 request parameters.
    pub parameters: Operand,
    /// `[rows, extras]` i32 tokens counted besides the slot's, `-1` counting nothing.
    pub extras: Option<Operand>,
    /// `[slots, vocabulary]` f32 each slot's bias row: its request's logit bias, `-inf` outside its
    /// allowed set, `0` elsewhere. Read only by a row whose adjustment flag names it.
    pub bias: Operand,
    /// `[rows, 2]` i32 each row's adjustments: whether it adds its slot's bias row (`1`) or not
    /// (`0`), and the index of its ban mask among `bans`, `-1` for none.
    pub adjustments: Operand,
    /// `[masks, ceil(vocabulary / 32)]` i32 ban masks: bit `t % 32` of word `t / 32` set bans token
    /// `t`. Read only through a row's mask index.
    pub bans: Operand,
    /// `[rows, vocabulary]` FP32 shaped logits.
    #[written]
    pub out: Operand,
}

/// The words of one ban mask over a `vocabulary`-wide row: one bit per token.
pub const fn ban_words(vocabulary: u32) -> u32 {
    vocabulary.div_ceil(32)
}

/// Adjust, penalize and temperature-scale the logits of every row.
pub struct LogitsShape;

impl Op for LogitsShape {
    const NAME: &'static str = proto::module::operator::LOGITS_SHAPE;

    type Args<'a> = ShapeArgs;
}

/// The arguments of `greedy_sample`: fused `logits_shape` + `argmax` directly from raw logits.
#[derive(Clone, ops::Args)]
pub struct GreedySampleArgs {
    /// `[rows, vocabulary]` raw logits (F32, BF16, or F16).
    pub logits: Operand,
    /// `[slots, vocabulary]` i32 counts of the tokens every slot has already seen.
    pub counts: Operand,
    /// `[rows]` i32: the slot whose counts each row reads (`-1` for none).
    pub slots: Operand,
    /// `[rows, PARAMETER_COLUMNS]` f32 request parameters.
    pub parameters: Operand,
    /// `[rows, extras]` i32 tokens counted besides the slot's, `-1` counting nothing.
    pub extras: Option<Operand>,
    /// `[slots, vocabulary]` f32 each slot's additive bias row.
    pub bias: Operand,
    /// `[rows, 2]` i32 each row's `(biased_flag, ban_mask_row)`.
    pub adjustments: Operand,
    /// `[masks, ceil(vocabulary / 32)]` i32 ban masks.
    pub bans: Operand,
    /// `[rows]` i32: the index of each row's largest shaped logit (lowest index on tie;
    /// `vocabulary` when no numeric logit exists).
    #[written]
    pub out: Operand,
}

/// Fused logit shaping and greedy argmax without materializing `[rows, vocabulary]` shaped logits.
pub struct GreedySample;

impl Op for GreedySample {
    const NAME: &'static str = proto::module::operator::GREEDY_SAMPLE;

    type Args<'a> = GreedySampleArgs;
}

/// The bins of one ordering pass of `top_k`: a nibble of the order-preserving key.
pub const TOP_K_BINS: u32 = 16;

/// The scratch one `top_k` launch of `rows` rows keeps: for every row two key planes, two id
/// planes, and then two `TOP_K_BINS`-element tables - the descending base of each nibble and the
/// count of it the pass has already placed.
///
/// The planes are the kept count wide, not the vocabulary's: the ordering works on the compacted
/// candidates. It is one tensor per launch rather than five because a launch's operands are its
/// arguments, and the program addresses the planes by offset from its own row.
pub fn top_k_workspace(rows: u64, width: u64) -> [u64; 2] {
    [rows, 4 * width + 2 * u64::from(TOP_K_BINS)]
}

/// The arguments of `top_k`.
#[derive(Clone, ops::Args)]
pub struct TopKArgs {
    /// `[rows, vocabulary]` shaped logits.
    pub logits: Operand,
    /// `[rows, width]` FP32: the kept logits, descending; a tie keeps the lower vocabulary id
    /// first.
    #[written]
    pub values: Operand,
    /// `[rows, width]` i32: the vocabulary ids of the kept logits.
    #[written]
    pub ids: Operand,
    /// The ordering's scratch, [`top_k_workspace`]'s shape: `[rows, 4 · width + 2 · TOP_K_BINS]`
    /// i32. The caller allocates it; the program never grows one.
    #[written]
    pub workspace: Operand,
}

/// The `width` largest logits of every row, sorted.
pub struct TopK;

impl Op for TopK {
    const NAME: &'static str = proto::module::operator::TOP_K;

    type Args<'a> = TopKArgs;
}

/// The arguments of `sampling_from_logits`.
#[derive(Clone, ops::Args)]
pub struct SamplingArgs {
    /// `[rows, vocabulary]` FP32 shaped logits, unit stride along the vocabulary.
    pub logits: Operand,
    /// `[rows, PARAMETER_COLUMNS]` FP32 request parameters: the top-k width, the nucleus
    /// threshold and the min-p threshold are read.
    pub parameters: Operand,
    /// `[rows]` FP32 uniform draws in `[0, 1)`.
    pub draws: Operand,
    /// `[rows]` i32: the drawn token of each row.
    #[written]
    pub tokens: Operand,
    /// `[rows]` i32: `1` for a row whose kept candidates form a distribution.
    #[written]
    pub valid: Operand,
}

/// One token per row, drawn from the row's shaped logits under its top-k width, its nucleus
/// threshold and its min-p threshold.
///
/// In the row's descending order (equal logits in ascending token id; `+0.0` above `-0.0`), the
/// three filters each keep a prefix, applied in this order:
///
/// ```text
/// limit    = top_k > 0 ? floor(min(top_k, vocabulary)) : vocabulary
/// kept     = the first `limit` positions                               the top-k width
/// m_j      = exp(x_j − max x) in units of 2⁻⁴⁰, rounded                each position's mass
/// kept     = kept positions j with Σ_{i<j} m_i ≤ floor(top_p · Σ_kept m)  the nucleus (top_p < 1)
/// kept     = kept positions with x_j ≥ max x + ln(min_p)               min-p (min_p > 0)
/// token    = the first kept token by id whose cumulative mass exceeds floor(draw · Σ_kept m)
/// ```
///
/// The draw inverts the kept candidates' cumulative distribution in ascending token id, so a fixed
/// draw selects the same token whatever order equal logits are kept in, and a draw of zero selects
/// the lowest kept token id with mass. The masses are integers, so the nucleus's comparison and
/// the cumulative are exact and a launch is deterministic. A row reports `0` and holds token `0`
/// when it keeps nothing (a width below one, a negative nucleus, a min-p threshold above the
/// largest logit or NaN, no finite logit) or when its kept candidates hold a NaN or `+inf`.
pub struct SamplingFromLogits;

impl Op for SamplingFromLogits {
    const NAME: &'static str = proto::module::operator::SAMPLING_FROM_LOGITS;

    type Args<'a> = SamplingArgs;
}

/// The arguments of `argmax`.
#[derive(Clone, ops::Args)]
pub struct ArgMaxArgs {
    /// `[rows, width]` logits or candidates.
    pub values: Operand,
    /// `[rows]` i32: the index of each row's largest value, the lowest index among ties.
    #[written]
    pub out: Operand,
}

/// The largest value's index, per row.
///
/// **A row with no numeric value returns the row's width, not an index.** A row whose elements
/// are all NaN or all `-inf` returns `width`, one past the last column. When the row is a
/// vocabulary that value is the vocabulary itself — a number a caller can mistake for a token id.
/// So a reader of `out` refuses `index >= width` where it reads a token, and the refusal names the
/// row, because only the reader can say that the row it sampled had no finite logit.
pub struct ArgMax;

impl Op for ArgMax {
    const NAME: &'static str = proto::module::operator::ARGMAX;

    type Args<'a> = ArgMaxArgs;
}

/// The arguments of `log_softmax`.
#[derive(Clone, ops::Args)]
pub struct LogSoftmaxArgs {
    /// `[rows, columns]`.
    pub x: Operand,
    /// `[rows, columns]` FP32 log-probabilities.
    #[written]
    pub out: Operand,
}

/// `log_softmax` over the last axis.
pub struct LogSoftmax;

impl Op for LogSoftmax {
    const NAME: &'static str = proto::module::operator::LOG_SOFTMAX;

    type Args<'a> = LogSoftmaxArgs;
}

/// The arguments of `logprob_gather`.
#[derive(Clone, ops::Args)]
pub struct LogprobArgs {
    /// `[rows, columns]` FP32 log-probabilities.
    pub logprobabilities: Operand,
    /// `[rows]` i32: the tokens whose log-probability is reported; a negative token names no
    /// position.
    pub tokens: Operand,
    /// `[rows]` FP32: the token's log-probability, `0` for a row whose token names no position.
    #[written]
    pub out: Operand,
    /// `[rows]` i32: the token's one-based competition rank in its row - one plus the entries
    /// strictly above it, so tied entries share a rank - and `0` for a row whose token names no
    /// position.
    #[written]
    pub ranks: Operand,
}

/// The log-probability of one chosen token per row, and its rank in the row.
pub struct LogprobGather;

impl Op for LogprobGather {
    const NAME: &'static str = proto::module::operator::LOGPROB_GATHER;

    type Args<'a> = LogprobArgs;
}

/// The arguments of `logprob_score`: single-pass log-probability and rank directly from raw logits.
#[derive(Clone, ops::Args)]
pub struct LogprobScoreArgs {
    /// `[rows, columns]` raw logits.
    pub logits: Operand,
    /// `[rows]` i32: the tokens whose log-probability is reported; a negative token names no
    /// position.
    pub tokens: Operand,
    /// `[rows]` FP32: the token's log-probability, `0` for a row whose token names no position.
    #[written]
    pub out: Operand,
    /// `[rows]` i32: the token's one-based competition rank in its row, and `0` for a row whose
    /// token names no position.
    #[written]
    pub ranks: Operand,
}

/// Fused single-pass chosen-token log-probability and rank directly from raw logits, avoiding
/// materializing `[rows, vocabulary]` log-probabilities when no top-k candidates are requested.
pub struct LogprobScore;

impl Op for LogprobScore {
    const NAME: &'static str = proto::module::operator::LOGPROB_SCORE;

    type Args<'a> = LogprobScoreArgs;
}

/// Columns one chunk of a direct `top_logprobs` selection reads: a vocabulary-wide row is selected
/// in chunks of this many columns in parallel.
pub const TOP_LOGPROBS_CHUNK: u64 = 4096;

/// The widest row one `top_logprobs` selection that reads ids selects from in one chunk, which
/// bounds the first selection's candidates of a row.
pub const TOP_LOGPROBS_MAX_CHUNK: u64 = 8192;

/// The entries a `top_logprobs` launch of `candidates` writes for each row of `width` entries:
/// `candidates` for each chunk, a selection that reads ids reading its row as one chunk and a
/// direct one in chunks of [`TOP_LOGPROBS_CHUNK`].
pub fn top_logprobs_written(width: u64, candidates: u32, indirect: bool) -> u64 {
    let chunks = if indirect {
        1
    } else {
        width.div_ceil(TOP_LOGPROBS_CHUNK)
    };
    chunks * u64::from(candidates)
}

/// The entries the first of the two selections of the `candidates` largest entries of rows
/// `width` wide keeps of a row, which the second, indirect selection reads whole.
///
/// # Errors
///
/// [`Error::Argument`] when `candidates` is zero, or when the chunks' candidates of a row are more
/// than one chunk of the second selection holds ([`TOP_LOGPROBS_MAX_CHUNK`]).
pub fn top_logprobs_chunks(width: u64, candidates: u32) -> Result<u64> {
    let kept = top_logprobs_written(width, candidates, false);
    if candidates == 0 || kept > TOP_LOGPROBS_MAX_CHUNK {
        return Err(Error::argument(
            TopLogprobs::NAME,
            format!(
                "{candidates} candidates keep {kept} of the chunks of a row of {width}: one to \
                 {TOP_LOGPROBS_MAX_CHUNK} expected"
            ),
        ));
    }
    Ok(kept)
}

/// The arguments of `top_logprobs`.
#[derive(Clone, ops::Args)]
pub struct TopLogprobsArgs {
    /// `[rows, width]` FP32 entries: log-probabilities, or a first selection's candidates.
    pub values: Operand,
    /// `[rows, width]` i32 each entry's id, for a selection over a first selection's candidates;
    /// `None` when each entry's id is its column.
    pub ids: Option<Operand>,
    /// `[rows, top_logprobs_written(width, candidates, ids.is_some())]` FP32: each chunk's kept
    /// entries, the largest first.
    #[written]
    pub out_values: Operand,
    /// Of `out_values`' shape, i32: their ids, `-1` past a chunk's entries.
    #[written]
    pub out_ids: Operand,
    /// The entries each chunk keeps: the deployment's `max_logprobs`.
    pub candidates: u32,
}

/// The `candidates` largest entries of every chunk of every row, with their ids.
///
/// Each chunk's are in descending order, ties by ascending id; a launch whose row is one chunk
/// wide is the row's own selection, and a launch over a first launch's output that reads its ids
/// selects the row's from its chunks' (`nn::functional::top_logprobs`).
pub struct TopLogprobs;

impl Op for TopLogprobs {
    const NAME: &'static str = proto::module::operator::TOP_LOGPROBS;

    type Args<'a> = TopLogprobsArgs;
}
