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

/// What a step lends the `sample` operator's kernel of its rows (`uniserve::sampling::Sampling`,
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
    /// The drafted tokens a verification that reports scores has scored beside its chosen
    /// tokens: `[rows]` U32, and their log-probabilities and ranks, written.
    pub drafts: Option<[Tensor; 3]>,
}

/// The scores of a step's chosen tokens (`uniserve::sampling::Sampling`): `[rows]` F32
/// log-probabilities and `[rows]` I32 ranks, and for a step that reports candidates each row's
/// most likely `[rows, candidates]` F32 log-probabilities and U32 tokens, all written.
pub struct Scores {
    pub logprobs: Tensor,
    pub ranks: Tensor,
    pub candidates: Option<(Tensor, Tensor)>,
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
}

/// The fields of a model's overwritten contexts as a step is lent them, one entry per layer of
/// every overwritten context (the first context's first), each the layer's fields as views of
/// the pool, `[frames, frame_elements]`: the state of block `b` starts at element
/// `b · frame_elements` (`crate::memory::pool::KvCacheMemory::state_views`), and the batch's
/// state columns name each row's blocks (`TokenBatch::state_blocks`).
pub type StateViews = Vec<Vec<Tensor>>;
