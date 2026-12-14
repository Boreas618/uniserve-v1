//! `StepChunks`: deterministic verified machine for arbitrary-order `column = 1` step-page chunk
//! mapping and release coordination.
//!
//! Each step-page chunk maps and releases independently off the inference worker threads, so the
//! mapped chunks form an arbitrary subset of `0..total`. `backends/engine/src/storage/pool/arena/split.rs`
//! wraps this machine inside `StepChunkState` so every chunk visibility transition passes
//! exclusively through [`Machine::take`], emitting the exact verified `highest_mapped` index (which
//! drives `Extent::step_end`) and `leading_mapped` prefix count.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Input accepted by [`StepChunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepChunksInput {
    /// Publish `chunk` as mapped and zeroed (`mapped = true`), or hide it before waiting on live
    /// launch leases and unmapping (`mapped = false`). Out-of-range indices are refused without
    /// mutating any chunk state.
    SetMapped { chunk: usize, mapped: bool },
}

/// Output emitted by [`StepChunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepChunksOutput {
    /// State updated for `chunk`.
    /// - `highest_mapped`: highest index `h < total` currently mapped (`None` if no chunk is
    ///   mapped), which uniquely determines `Extent::step_end`.
    /// - `leading_mapped`: length of the contiguous mapped prefix `0..leading_mapped`.
    Updated {
        chunk: usize,
        mapped: bool,
        highest_mapped: Option<usize>,
        leading_mapped: usize,
    },
    /// Rejected because `chunk >= total`.
    OutOfRange { chunk: usize, total: usize },
}

/// Specification predicate: `highest` is the exact highest index `i < s.len()` with `s[i]`.
pub open spec fn spec_is_highest_mapped(s: Seq<bool>, highest: Option<usize>) -> bool {
    match highest {
        Some(h) => {
            &&& (h as int) < s.len()
            &&& s[h as int]
            &&& forall|i: int| (h as int) < i < s.len() ==> !s[i]
        }
        None => forall|i: int| 0 <= i < s.len() ==> !s[i],
    }
}

/// Specification predicate: `leading` is the exact contiguous mapped prefix length starting at 0.
pub open spec fn spec_is_leading_mapped(s: Seq<bool>, leading: usize) -> bool {
    &&& (leading as int) <= s.len()
    &&& forall|i: int| 0 <= i < (leading as int) ==> s[i]
    &&& (leading as int) < s.len() ==> !s[leading as int]
}

/// Verified state machine owning per-chunk step-page visibility and extent-bound invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepChunks {
    mapped: Vec<bool>,
    outputs: FifoQueue<StepChunksOutput>,
}

impl StepChunks {
    /// Structural invariant: the output queue is well-formed.
    pub closed spec fn spec_inv(&self) -> bool {
        self.outputs.wf()
    }

    pub closed spec fn spec_mapped(&self) -> Seq<bool> {
        self.mapped@
    }

    pub closed spec fn spec_total(&self) -> usize {
        self.mapped@.len() as usize
    }

    pub closed spec fn spec_outputs(&self) -> Seq<StepChunksOutput> {
        self.outputs.view()
    }

    /// Creates a new `StepChunks` machine initialized with the exact per-chunk `mapped` flags.
    pub fn new(mapped: Vec<bool>) -> (state: Self)
        ensures
            state.inv(),
            state.spec_mapped() == mapped@,
            state.spec_outputs().len() == 0,
    {
        StepChunks {
            mapped,
            outputs: FifoQueue::new(),
        }
    }

    /// Total number of step-page chunks.
    pub fn total(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n as int == self.spec_mapped().len(),
    {
        self.mapped.len()
    }

    /// Whether `chunk` is currently mapped (`false` if out of range).
    pub fn is_mapped(&self, chunk: usize) -> (flag: bool)
        requires
            self.inv(),
        ensures
            flag == (chunk < self.spec_mapped().len() && self.spec_mapped()[chunk as int]),
    {
        if chunk < self.mapped.len() {
            self.mapped[chunk]
        } else {
            false
        }
    }

    /// Highest chunk index currently mapped, or `None` if no chunk is mapped.
    pub fn highest_mapped(&self) -> (highest: Option<usize>)
        requires
            self.inv(),
        ensures
            spec_is_highest_mapped(self.spec_mapped(), highest),
    {
        let mut i: usize = self.mapped.len();
        while i > 0
            invariant
                i <= self.mapped@.len(),
                forall|j: int| (i as int) <= j < self.mapped@.len() ==> !self.mapped@[j],
            decreases i,
        {
            i = i - 1;
            if self.mapped[i] {
                return Some(i);
            }
        }
        None
    }

    /// Length of the contiguous prefix of mapped chunks starting at index `0`.
    pub fn leading_mapped(&self) -> (leading: usize)
        requires
            self.inv(),
        ensures
            spec_is_leading_mapped(self.spec_mapped(), leading),
    {
        let mut i: usize = 0;
        while i < self.mapped.len()
            invariant
                i <= self.mapped@.len(),
                forall|j: int| 0 <= j < (i as int) ==> self.mapped@[j],
            decreases self.mapped@.len() - i,
        {
            if !self.mapped[i] {
                return i;
            }
            i = i + 1;
        }
        i
    }
}

impl Machine for StepChunks {
    type Input = StepChunksInput;
    type Output = StepChunksOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.spec_mapped().len() == pre.spec_mapped().len()
        &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
        &&& match input {
            StepChunksInput::SetMapped { chunk, mapped } => {
                if (chunk as int) < pre.spec_mapped().len() {
                    &&& post.spec_mapped() == pre.spec_mapped().update(chunk as int, mapped)
                    &&& match post.spec_outputs().last() {
                        StepChunksOutput::Updated {
                            chunk: c,
                            mapped: m,
                            highest_mapped,
                            leading_mapped,
                        } => {
                            &&& c == chunk
                            &&& m == mapped
                            &&& spec_is_highest_mapped(post.spec_mapped(), highest_mapped)
                            &&& spec_is_leading_mapped(post.spec_mapped(), leading_mapped)
                        }
                        _ => false,
                    }
                } else {
                    &&& post.spec_mapped() == pre.spec_mapped()
                    &&& post.spec_outputs().last()
                        == StepChunksOutput::OutOfRange {
                            chunk,
                            total: pre.spec_mapped().len() as usize,
                        }
                }
            }
        }
    }

    fn take(&mut self, input: StepChunksInput) {
        match input {
            StepChunksInput::SetMapped { chunk, mapped } => {
                if chunk < self.mapped.len() {
                    self.mapped.set(chunk, mapped);
                    let highest_mapped = self.highest_mapped();
                    let leading_mapped = self.leading_mapped();
                    self.outputs.push_back(StepChunksOutput::Updated {
                        chunk,
                        mapped,
                        highest_mapped,
                        leading_mapped,
                    });
                } else {
                    let total = self.mapped.len();
                    self.outputs.push_back(StepChunksOutput::OutOfRange { chunk, total });
                }
            }
        }
    }

    fn next(&mut self) -> Option<StepChunksOutput> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_chunks_tracks_arbitrary_order_highest_and_leading_bounds() {
        let mut chunks = StepChunks::new(vec![true, false, false, false]);
        assert_eq!(chunks.total(), 4);
        assert_eq!(chunks.highest_mapped(), Some(0));
        assert_eq!(chunks.leading_mapped(), 1);

        // Mapping chunk 2 out of order raises highest_mapped without extending leading_mapped.
        chunks.take(StepChunksInput::SetMapped {
            chunk: 2,
            mapped: true,
        });
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::Updated {
                chunk: 2,
                mapped: true,
                highest_mapped: Some(2),
                leading_mapped: 1,
            })
        );

        // Mapping chunk 1 bridges the gap so leading_mapped advances to 3.
        chunks.take(StepChunksInput::SetMapped {
            chunk: 1,
            mapped: true,
        });
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::Updated {
                chunk: 1,
                mapped: true,
                highest_mapped: Some(2),
                leading_mapped: 3,
            })
        );

        // Unmapping chunk 2 drops highest_mapped to 1 and leading_mapped to 2.
        chunks.take(StepChunksInput::SetMapped {
            chunk: 2,
            mapped: false,
        });
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::Updated {
                chunk: 2,
                mapped: false,
                highest_mapped: Some(1),
                leading_mapped: 2,
            })
        );

        // Out-of-range indices are refused without modifying state.
        chunks.take(StepChunksInput::SetMapped {
            chunk: 9,
            mapped: true,
        });
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::OutOfRange { chunk: 9, total: 4 })
        );
        assert_eq!(chunks.highest_mapped(), Some(1));
        assert_eq!(chunks.leading_mapped(), 2);
    }
}
