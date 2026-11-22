//! Model context views and the loaded model wrapper.

use std::sync::Arc;

use tensor::Tensor;

/// A loaded model served by execution (`crate::package::PackageModel`).
#[derive(Clone)]
pub struct Model(Arc<crate::package::PackageModel>);

impl Model {
    /// Wraps a loaded model package.
    pub(crate) fn from_text(model: Arc<crate::package::PackageModel>) -> Self {
        Self(model)
    }

    /// The underlying model package.
    pub(crate) fn text(&self) -> Option<&Arc<crate::package::PackageModel>> {
        Some(&self.0)
    }
}

/// What a step lends the `sample` operator's kernel of its rows (`evoserve::sampling::Sampling`,
/// in whose field order the host lends them): every row's sampling parameters and the state of
/// the slot it continues, the draws of a sampled step, the tokens each row counts besides its
/// slot's, and the validity a sampled step writes.
pub struct Sampling {
    /// `[rows, PARAMETER_COLUMNS]` F32.
    pub parameters: Tensor,
    /// `[rows]` U32.
    pub slots: Tensor,
    /// `[slots, vocabulary]` I32 penalty counts.
    pub counts: Tensor,
    /// `[slots, vocabulary]` F32 bias rows.
    pub bias: Tensor,
    /// `[rows, 2]` U32.
    pub adjustments: Tensor,
    /// `[masks, ceil(vocabulary / 32)]` U32 ban masks.
    pub bans: Tensor,
    /// `[rows]` F32, for a step that draws.
    pub draws: Option<Tensor>,
    /// `[rows, extras]` U32, for a step whose rows count tokens besides their slots'.
    pub extras: Option<Tensor>,
    /// `[rows]` I32, written by a step that draws.
    pub valid: Option<Tensor>,
    /// What a step that reports scores has its chosen tokens scored into.
    pub scores: Option<Scores>,
    /// The token after each row in its row's tree, which a strided step that reports scores
    /// has scored beside its chosen tokens (`u32::MAX` for a row followed by none): `[rows]`
    /// U32, and their log-probabilities and ranks, written.
    pub successors: Option<[Tensor; 3]>,
    /// A strided step's token ids, `[requests, stride]` U32, the tree whose path to each token
    /// its penalties count (`evoserve::sampling::Sampling::inputs`); `None` for a step of
    /// stride one or a packed step.
    pub inputs: Option<Tensor>,
    /// Each of those tokens' parent among its request's tokens, `[requests, stride]` I32;
    /// `None` with `inputs`.
    pub parents: Option<Tensor>,
}

/// The scores of a step's chosen tokens (`evoserve::sampling::Sampling`): `[rows]` F32
/// log-probabilities and `[rows]` I32 ranks, and for a step that reports candidates each row's
/// most likely `[rows, candidates]` F32 log-probabilities and U32 tokens, all written.
pub struct Scores {
    pub logprobs: Tensor,
    pub ranks: Tensor,
    pub candidates: Option<(Tensor, Tensor)>,
}

impl Sampling {
    /// The record of the sampled rows `rows` of this one: what one part of a step cut into
    /// microbatches samples under. Every per-row column is a view of its rows, so what the part's
    /// step writes (its validity, its scores) lands in this record's rows, and a strided step's
    /// tree is a view of the requests whose tokens they are; the slots' penalty
    /// counts, the bias rows and the ban masks are the step's whole, which the rows address by
    /// slot and by mask.
    ///
    /// # Errors
    ///
    /// Rows the record does not hold.
    pub fn part(&self, rows: std::ops::Range<usize>) -> tensor::Result<Self> {
        let (first, count) = (rows.start, rows.len());
        let narrow = |column: &Tensor| column.narrow(0, first, count);
        let optional = |column: &Option<Tensor>| column.as_ref().map(narrow).transpose();
        // A strided step's tree is `[requests, stride]`: the requests whose tokens the rows are.
        let tree = |column: &Option<Tensor>| {
            column
                .as_ref()
                .map(|tree| {
                    let stride = tree.dims().get(1).copied().unwrap_or(1).max(1);
                    tree.narrow(0, first / stride, count / stride)
                })
                .transpose()
        };

        Ok(Self {
            parameters: narrow(&self.parameters)?,
            slots: narrow(&self.slots)?,
            counts: self.counts.clone(),
            bias: self.bias.clone(),
            adjustments: narrow(&self.adjustments)?,
            bans: self.bans.clone(),
            draws: optional(&self.draws)?,
            extras: optional(&self.extras)?,
            valid: optional(&self.valid)?,
            scores: self
                .scores
                .as_ref()
                .map(|scores| scores.part(first, count))
                .transpose()?,
            successors: self
                .successors
                .as_ref()
                .map(|successors| -> tensor::Result<[Tensor; 3]> {
                    Ok([
                        narrow(&successors[0])?,
                        narrow(&successors[1])?,
                        narrow(&successors[2])?,
                    ])
                })
                .transpose()?,
            inputs: tree(&self.inputs)?,
            parents: tree(&self.parents)?,
        })
    }
}

impl Scores {
    /// The scores in the order a step's outputs state them: the log-probabilities and the ranks,
    /// then the candidates' values and tokens when the step reports any.
    pub fn into_outputs(self) -> Vec<Tensor> {
        let mut outputs = vec![self.logprobs, self.ranks];
        if let Some((values, ids)) = self.candidates {
            outputs.extend([values, ids]);
        }
        outputs
    }

    /// The scores of the `count` rows from `first`, views of these.
    fn part(&self, first: usize, count: usize) -> tensor::Result<Self> {
        let narrow = |column: &Tensor| column.narrow(0, first, count);

        Ok(Self {
            logprobs: narrow(&self.logprobs)?,
            ranks: narrow(&self.ranks)?,
            candidates: self
                .candidates
                .as_ref()
                .map(|(values, ids)| -> tensor::Result<(Tensor, Tensor)> {
                    Ok((narrow(values)?, narrow(ids)?))
                })
                .transpose()?,
        })
    }
}

/// The fields of a model's overwritten contexts as a step is lent them, one entry per layer of
/// every overwritten context (the first context's first), each the layer's fields as views of
/// the pool, `[frames, frame_elements]`: the state of block `b` starts at element
/// `b · frame_elements` (`crate::memory::pool::KvCacheMemory::state_views`), and the batch's
/// state columns name each row's blocks (`TokenBatch::state_blocks`).
pub type StateViews = Vec<Vec<Tensor>>;
