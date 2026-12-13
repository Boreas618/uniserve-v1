//! `SegmentRange`: deterministic verified machine for single-arena contiguous mapped segment
//! tracking (`[0, mapped)` out of `total` segments).
//!
//! `backends/engine/src/storage/pool/arena/` wraps this machine in single-arena mode (`dual = None`)
//! so segment release, restoration, and partial-failure reconciliation pass exclusively through
//! [`Machine::take`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Input accepted by [`SegmentRange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentRangeInput {
    /// Release the tail starting at segment `first`, clamping `mapped` down to `min(mapped, first)`.
    Release { first: u32 },
    /// Restore leading segments up to `up_to`, clamping `mapped` up to `min(total, max(mapped, up_to))`.
    Restore { up_to: u32 },
    /// Reconcile `mapped` from the observed contiguous mapped prefix after a partial VMM failure.
    Reconcile { observed: u32 },
}

/// Output emitted by [`SegmentRange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentRangeOutput {
    /// New contiguous mapped segment count (`0..=total`).
    Updated { mapped: u32 },
}

/// Verified state machine owning the contiguous mapped prefix `[0, mapped)` of a single-arena
/// segmented storage of length `total`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentRange {
    total: u32,
    mapped: u32,
    outputs: FifoQueue<SegmentRangeOutput>,
}

impl SegmentRange {
    /// Structural invariant: `mapped <= total` and `outputs.wf()`.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.mapped <= self.total
        &&& self.outputs.wf()
    }

    pub closed spec fn spec_total(&self) -> u32 {
        self.total
    }

    pub closed spec fn spec_mapped(&self) -> u32 {
        self.mapped
    }

    pub closed spec fn spec_outputs(&self) -> Seq<SegmentRangeOutput> {
        self.outputs.view()
    }

    /// Creates a new `SegmentRange` with `total` segments and `mapped` initially mapped segments
    /// (clamped to `total`).
    pub fn new(total: u32, mapped: u32) -> (range: Self)
        ensures
            range.inv(),
            range.spec_total() == total,
            range.spec_mapped() == (if mapped <= total { mapped } else { total }),
            range.spec_outputs().len() == 0,
    {
        let initial = if mapped <= total { mapped } else { total };
        SegmentRange {
            total,
            mapped: initial,
            outputs: FifoQueue::new(),
        }
    }

    /// Total number of segments in the arena.
    pub fn total(&self) -> (n: u32)
        requires
            self.inv(),
        ensures
            n == self.spec_total(),
    {
        self.total
    }

    /// Exclusive end of the contiguous mapped prefix `[0, mapped)` (first released segment).
    pub fn mapped(&self) -> (n: u32)
        requires
            self.inv(),
        ensures
            n == self.spec_mapped(),
            n <= self.spec_total(),
    {
        self.mapped
    }
}

impl Machine for SegmentRange {
    type Input = SegmentRangeInput;
    type Output = SegmentRangeOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.spec_total() == pre.spec_total()
        &&& post.spec_mapped() <= post.spec_total()
        &&& post.spec_outputs() == pre.spec_outputs().push(SegmentRangeOutput::Updated {
            mapped: post.spec_mapped(),
        })
        &&& match input {
            SegmentRangeInput::Release { first } => {
                post.spec_mapped() == (if first < pre.spec_mapped() {
                    first
                } else {
                    pre.spec_mapped()
                })
            }
            SegmentRangeInput::Restore { up_to } => {
                let bounded = if up_to <= pre.spec_total() { up_to } else { pre.spec_total() };
                post.spec_mapped() == (if bounded > pre.spec_mapped() {
                    bounded
                } else {
                    pre.spec_mapped()
                })
            }
            SegmentRangeInput::Reconcile { observed } => {
                post.spec_mapped() == (if observed <= pre.spec_total() {
                    observed
                } else {
                    pre.spec_total()
                })
            }
        }
    }

    fn take(&mut self, input: SegmentRangeInput) {
        match input {
            SegmentRangeInput::Release { first } => {
                if first < self.mapped {
                    self.mapped = first;
                }
            }
            SegmentRangeInput::Restore { up_to } => {
                let bounded = if up_to <= self.total { up_to } else { self.total };
                if bounded > self.mapped {
                    self.mapped = bounded;
                }
            }
            SegmentRangeInput::Reconcile { observed } => {
                self.mapped = if observed <= self.total { observed } else { self.total };
            }
        }
        self.outputs.push_back(SegmentRangeOutput::Updated { mapped: self.mapped });
    }

    fn next(&mut self) -> Option<SegmentRangeOutput> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_range_clamps_release_restore_and_reconcile() {
        let mut range = SegmentRange::new(8, 12);
        assert_eq!(range.total(), 8);
        assert_eq!(range.mapped(), 8);

        range.take(SegmentRangeInput::Release { first: 5 });
        assert_eq!(
            range.next(),
            Some(SegmentRangeOutput::Updated { mapped: 5 })
        );
        assert_eq!(range.mapped(), 5);

        // Releasing above `mapped` is a no-op.
        range.take(SegmentRangeInput::Release { first: 7 });
        assert_eq!(
            range.next(),
            Some(SegmentRangeOutput::Updated { mapped: 5 })
        );

        // Restore clamps to `total`.
        range.take(SegmentRangeInput::Restore { up_to: 20 });
        assert_eq!(
            range.next(),
            Some(SegmentRangeOutput::Updated { mapped: 8 })
        );

        // Reconcile adopts observed contiguous prefix clamped to `total`.
        range.take(SegmentRangeInput::Reconcile { observed: 3 });
        assert_eq!(
            range.next(),
            Some(SegmentRangeOutput::Updated { mapped: 3 })
        );
        range.take(SegmentRangeInput::Reconcile { observed: 99 });
        assert_eq!(
            range.next(),
            Some(SegmentRangeOutput::Updated { mapped: 8 })
        );
    }
}
