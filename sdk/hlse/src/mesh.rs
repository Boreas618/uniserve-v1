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

    /// Place `index` in a partition of `parts` parts.
    ///
    /// # Errors
    ///
    /// A partition of no part (`parts == 0`), or an index outside the partition
    /// (`index >= parts`).
    pub fn new(parts: u32, index: u32) -> crate::Result<Self> {
        if parts == 0 || index >= parts {
            return Err(crate::Error::new(format!(
                "index {index} is no place of a partition of {parts} parts"
            )));
        }
        Ok(Self { parts, index })
    }

    /// The partition that divides each place of this one into the places of `inner`, `inner`'s
    /// place varying fastest: `parts · inner.parts` places, this rank at
    /// `index · inner.parts + inner.index`.
    ///
    /// # Panics
    ///
    /// Panics if `parts * inner.parts` or the combined index overflows `u32`.
    pub const fn nest(self, inner: Self) -> Self {
        let Some(parts) = self.parts.checked_mul(inner.parts) else {
            panic!("nested Split parts overflows u32");
        };
        let Some(base) = self.index.checked_mul(inner.parts) else {
            panic!("nested Split index overflows u32");
        };
        let Some(index) = base.checked_add(inner.index) else {
            panic!("nested Split index overflows u32");
        };
        Self { parts, index }
    }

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

/// The mesh the base hands a model in `open`: this rank's part of the tensor, pipeline, sequence,
/// gather and expert axes. Data parallelism is not an axis of it: it is several groups, which a
/// schedule chooses among.
///
/// A sequence is split along two axes. The gather axis cuts it into contiguous intervals, one a
/// group of the sequence axis, whose queries attend the whole sequence's keys and values, which
/// the groups gather (Megatron's context parallelism with its all-gather exchange). The
/// sequence axis splits an interval further over members that trade their rows for their heads
/// of every row around each attention (DeepSpeed-Ulysses), as [`DeviceMesh::projection`]
/// states. A rank's interval of the sequence is [`DeviceMesh::rows`].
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
    pub gather: Split,
    pub experts: Split,
    /// How the members of the sequence axis reach their heads of every row.
    pub projection: Projection,
    /// Whether the rank is a member of an expert union: its routed layers exchange each token's
    /// routes with the members that hold its experts, as many as the expert axis's parts, beside
    /// any leading members that hold none (dedicated expert ranks serve the experts of attention
    /// ranks that hold none).
    pub exchange: bool,
}

/// How the members of a Ulysses sequence split reach their heads of every row, which decides
/// the weights a member holds and the communication its attention runs. Both compute the same
/// values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    /// Every member gathers every member's rows and projects its own heads of them: one
    /// all-gather of the normalized rows per layer, each member holding its heads' rows of the
    /// input projections.
    Gather,
    /// Every member projects its own rows for every member's heads and sends each member its
    /// block: one all-to-all per projection, each member holding the whole input projections.
    Exchange,
}

/// An axis of the mesh, which a collective runs along: the group of the ranks that share this
/// rank's place on every other axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    Tensor,
    Pipeline,
    Sequence,
    Gather,
    Experts,
}

impl Axis {
    /// The axis's code at the module boundary.
    pub const fn code(self) -> u32 {
        match self {
            Self::Tensor => 0,
            Self::Pipeline => 1,
            Self::Sequence => 2,
            Self::Gather => 3,
            Self::Experts => 4,
        }
    }

    /// The axis of the code `code`.
    pub const fn of(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Tensor),
            1 => Some(Self::Pipeline),
            2 => Some(Self::Sequence),
            3 => Some(Self::Gather),
            4 => Some(Self::Experts),
            _ => None,
        }
    }
}

impl DeviceMesh {
    /// One rank holding the whole model.
    pub const WHOLE: Self = Self {
        tensor: Split::WHOLE,
        pipeline: Split::WHOLE,
        sequence: Split::WHOLE,
        gather: Split::WHOLE,
        experts: Split::WHOLE,
        projection: Projection::Gather,
        exchange: false,
    };

    /// The places of the whole sequence split (the gather axis's intervals, each split over the
    /// sequence axis) and this rank's, the sequence axis's place varying fastest: the interval of
    /// a sequence's rows the rank holds is this split's [`Split::range`] of them.
    pub fn rows(&self) -> Split {
        self.gather.nest(self.sequence)
    }

    /// The split of `axis`.
    pub fn split(&self, axis: Axis) -> Split {
        match axis {
            Axis::Tensor => self.tensor,
            Axis::Pipeline => self.pipeline,
            Axis::Sequence => self.sequence,
            Axis::Gather => self.gather,
            Axis::Experts => self.experts,
        }
    }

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

    /// This rank's local tensor shape for a full weight of `shape` under this sharding.
    pub fn shard_shape(self, shape: &[usize]) -> Vec<usize> {
        let mut local = shape.to_vec();
        let (axis, split) = self.shard();
        if split.parts > 1
            && let Some(extent) = local.get_mut(axis as usize)
        {
            *extent = split.range(*extent).len();
        }
        local
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_places_its_rank_among_at_least_one() {
        assert!(Split::new(0, 0).is_err(), "a partition of no rank");
        assert!(Split::new(4, 4).is_err(), "a rank past the partition");

        let split = Split::new(4, 3).expect("a place of four ranks");
        assert_eq!((split.parts, split.index), (4, 3));
    }

    #[test]
    fn a_nested_split_varies_its_inner_place_fastest() {
        let outer = Split::new(2, 1).unwrap();
        let inner = Split::new(4, 3).unwrap();

        assert_eq!(outer.nest(inner), Split::new(8, 7).unwrap());
        assert_eq!(Split::WHOLE.nest(inner), inner);

        let mesh = DeviceMesh {
            gather: outer,
            sequence: inner,
            ..DeviceMesh::WHOLE
        };
        assert_eq!(mesh.rows(), Split::new(8, 7).unwrap());
    }
}
