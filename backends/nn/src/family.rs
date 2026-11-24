//! What a deployment states to a model it builds: how the model is split across ranks
//! ([`TextSplit`], [`SequenceSplit`]), which checkpoint expert each routed layer's slot holds
//! ([`ExpertOrder`]) and the shape of its routed experts ([`ExpertShape`]), and the token history
//! its layers read beside the embeddings ([`TokenHistory`]).

use std::collections::BTreeMap;

use crate::collective::Split;

/// The expert slots of each routed layer, by module path: entry `i` is the checkpoint expert
/// held in slot `i`.
pub type ExpertOrder = BTreeMap<String, Vec<u32>>;

/// How a deployment splits a model, and this rank's place in the split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextSplit {
    pub tensor: Split,
    pub pipeline: Split,
    pub sequence: SequenceSplit,
    pub experts: Split,
    pub tensor_experts: bool,
    pub drafter: bool,
    pub vision: bool,
    pub draft_tokens: u32,
}

impl TextSplit {
    /// One rank holding the whole model.
    pub const WHOLE: Self = Self {
        tensor: Split::WHOLE,
        pipeline: Split::WHOLE,
        sequence: SequenceSplit::WHOLE,
        experts: Split::WHOLE,
        tensor_experts: false,
        drafter: false,
        vision: false,
        draft_tokens: 0,
    };
}

/// The token ids before each token a model's layers read beside the embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenHistory {
    pub width: u32,
    pub fill: u32,
}

/// The routed experts of a model, as an expert exchange carries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    pub experts: u32,
    pub intermediate: u32,
    pub top: u32,
    /// The width of a routed token's row, which the exchange moves between ranks: the hidden
    /// state the experts read, which need not be the width of the model's forward output (a
    /// hyper-connected model returns several streams of it).
    pub hidden: u32,
}

/// A Ulysses sequence split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceSplit {
    pub split: Split,
    pub projection: Projection,
}

impl SequenceSplit {
    pub const WHOLE: Self = Self {
        split: Split::WHOLE,
        projection: Projection::Exchange,
    };
}

/// How the members of a sequence split reach their merged head projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Gather,
    Exchange,
}
