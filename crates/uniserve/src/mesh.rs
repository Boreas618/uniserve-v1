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

    /// This rank's share of `total` equal items along the axis.
    pub fn range(&self, total: usize) -> Range<usize> {
        let share = total / self.parts as usize;
        let start = share * self.index as usize;

        start..start + share
    }
}

/// The mesh the base hands a model in `open`: this rank's part of the tensor, pipeline, sequence
/// and expert axes. Data parallelism is not an axis of it: it is several groups, which a
/// schedule chooses among.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMesh {
    pub tensor: Split,
    pub pipeline: Split,
    pub sequence: Split,
    pub experts: Split,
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
