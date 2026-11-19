//! The device mesh: where one rank stands on each axis of parallelism within its group.

use std::ops::Range;

use serde::{Deserialize, Serialize};

/// One axis of the mesh: into how many parts it is split, and which part this rank is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Split {
    pub parts: u32,
    pub index: u32,
}

impl Split {
    /// An axis that is not split.
    pub const WHOLE: Self = Self { parts: 1, index: 0 };

    /// This rank's share of `total` items along the axis: `ceil(total / parts)` items a part,
    /// the last part holding what remains (Megatron's and vLLM's vocabulary shards). For a
    /// total the parts divide, every part holds `total / parts` items.
    pub fn range(&self, total: usize) -> Range<usize> {
        let share = total.div_ceil(self.parts.max(1) as usize);
        let start = (share * self.index as usize).min(total);

        start..(start + share).min(total)
    }

    /// The split of `items`, such as an attention's key/value heads, that this split's ranks
    /// hold: this split when its parts divide the items, and when the parts outnumber them,
    /// each item held whole by `parts / items` consecutive ranks (vLLM's replicated key/value
    /// heads), rank `r` holding item `r / (parts / items)`.
    ///
    /// # Errors
    ///
    /// Parts that neither divide the items nor are a multiple of them.
    pub fn over(&self, items: usize) -> crate::Result<Split> {
        let parts = self.parts.max(1) as usize;
        if items.is_multiple_of(parts) {
            return Ok(*self);
        }
        if items == 0 || !parts.is_multiple_of(items) {
            return Err(crate::Error::new(format!(
                "a split of {parts} neither divides nor replicates {items} items evenly"
            )));
        }

        let replicas = (parts / items) as u32;
        Ok(Split {
            parts: items as u32,
            index: self.index / replicas,
        })
    }
}

/// The mesh the base hands a model in `open`: this rank's part of the tensor, pipeline, sequence
/// and expert axes. Data parallelism is not an axis of it: it is several groups, which a
/// schedule chooses among.
///
/// The expert axis divides a model's routed experts into windows, one a rank. Its ranks are
/// either the tensor axis's own (`experts == tensor`: each rank of the tensor group holds whole
/// experts of its window and runs them over the group's tokens, the group summing the ranks'
/// outputs), or a group whose ranks each hold a batch of their own (`tensor` whole), which
/// exchange each token's routes with the ranks that hold its experts. Any other rank of a
/// tensor group holds its block of every expert's width ([`DeviceMesh::expert_tensor`]).
///
/// A rank of a sequence split (Ulysses) holds its share of a batch's rows and attends its share
/// of the heads of every row; `projection` states how its attention reaches those heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMesh {
    pub tensor: Split,
    pub pipeline: Split,
    pub sequence: Split,
    pub experts: Split,
    pub projection: Projection,
    /// Whether the rank is a member of an expert union: its routed layers exchange each token's
    /// routes with the members that hold its experts, as many as the expert axis's parts, beside
    /// any leading members that hold none (dedicated expert ranks serve the experts of attention
    /// ranks that hold none).
    pub exchange: bool,
}

/// How a member of a sequence split reaches its heads of every row of the sequence around an
/// attention. Both compute the same values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    /// Every member gathers every member's rows and projects them onto its own heads.
    Gather,
    /// Every member projects its own rows onto every head and sends each member its heads.
    Exchange,
}

impl DeviceMesh {
    /// One rank holding the whole model.
    pub const WHOLE: Self = Self {
        tensor: Split::WHOLE,
        pipeline: Split::WHOLE,
        sequence: Split::WHOLE,
        experts: Split::WHOLE,
        projection: Projection::Gather,
        exchange: false,
    };

    /// The split of each routed expert's intermediate width: the tensor axis, or whole when the
    /// expert axis divides the experts over the tensor group's own ranks.
    pub fn expert_tensor(&self) -> Split {
        match self.experts == self.tensor {
            true => Split::WHOLE,
            false => self.tensor,
        }
    }

    /// Whether the rank's routed layers exchange each token's routes with the ranks that hold
    /// its experts: the rank is a member of an expert union ([`DeviceMesh::exchange`]).
    pub fn exchanges_experts(&self) -> bool {
        self.exchange
    }
}

/// How a layer shards its weight along the tensor axis.
#[derive(Clone, Copy, Debug)]
pub enum Parallel {
    /// The whole weight on every rank.
    None,
    /// The output features are split: each rank computes its columns, nothing is reduced.
    Column(Split),
    /// The input features are split: each rank computes a partial sum, which is all-reduced.
    Row(Split),
}

impl Parallel {
    /// The axis of a `[out_features, in_features]` weight this sharding splits, and the split:
    /// the output features' rows for a column-parallel layer, the input features' columns for a
    /// row-parallel one, and none of them whole.
    pub fn shard(self) -> (u32, Split) {
        match self {
            Self::None => (0, Split::WHOLE),
            Self::Column(split) => (0, split),
            Self::Row(split) => (1, split),
        }
    }
}
