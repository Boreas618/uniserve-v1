//! `StepChunks`: deterministic verified machine for off-hotpath `column = 1` step-page chunk
//! mapping, lease-drained release, and partial-failure reconciliation.
//!
//! `backends/engine/src/storage/pool/arena/split.rs` wraps this machine inside `StepChunkState` so
//! all step-chunk mapping and release coordination passes exclusively through [`Machine::take`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Input accepted by [`StepChunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepChunksInput {
    /// Request to map the next leading chunk toward `target` chunks. Granted with the chunk index
    /// `mapped` iff `releasing == 0 && mapped < min(target, total)`.
    TryBeginMap { target: usize },
    /// Commit completion of mapping and zeroing the chunk returned by `TryBeginMap`.
    FinishMapChunk,
    /// Record an active `release_all` invocation entering its drain/release loop.
    EnterRelease,
    /// Record a `release_all` invocation exiting (on normal return, error, or unwind).
    LeaveRelease,
    /// Record a `release_all` invocation parking outside the VMM gate to await live leases.
    EnterWaitLeases,
    /// Record a `release_all` invocation waking from lease wait.
    LeaveWaitLeases,
    /// Atomically hide all mapped chunks (`mapped = 0`) once zero live launch leases are observed.
    ClearMapped,
    /// Restore only the contiguous leading mapped prefix observed after a partial release failure.
    ReconcileMapped { surviving: usize },
}

/// Output emitted by [`StepChunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepChunksOutput {
    /// Mapping the next chunk at `index` may proceed.
    MapChunk { index: usize },
    /// Mapping stopped cleanly (either `mapped >= target` or `releasing > 0`).
    MapStopped { mapped: usize, releasing: usize },
    /// Updated state snapshot after a lifecycle transition.
    State { mapped: usize, releasing: usize, waiting_leases: usize },
}

/// Verified state machine owning chunked step-page mapping and release coordination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepChunks {
    total: usize,
    mapped: usize,
    releasing: usize,
    waiting_leases: usize,
    outputs: FifoQueue<StepChunksOutput>,
}

impl StepChunks {
    /// Structural invariant:
    /// - `mapped <= total`
    /// - `waiting_leases <= releasing`
    /// - `outputs.wf()`
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.mapped <= self.total
        &&& self.waiting_leases <= self.releasing
        &&& self.outputs.wf()
    }

    pub closed spec fn spec_total(&self) -> usize {
        self.total
    }

    pub closed spec fn spec_mapped(&self) -> usize {
        self.mapped
    }

    pub closed spec fn spec_releasing(&self) -> usize {
        self.releasing
    }

    pub closed spec fn spec_waiting_leases(&self) -> usize {
        self.waiting_leases
    }

    pub closed spec fn spec_outputs(&self) -> Seq<StepChunksOutput> {
        self.outputs.view()
    }

    /// Creates a new `StepChunks` machine with `total` chunks and `mapped` initially mapped
    /// leading chunks (clamped to `total`).
    pub fn new(total: usize, mapped: usize) -> (state: Self)
        ensures
            state.inv(),
            state.spec_total() == total,
            state.spec_mapped() == (if mapped <= total { mapped } else { total }),
            state.spec_releasing() == 0,
            state.spec_waiting_leases() == 0,
            state.spec_outputs().len() == 0,
    {
        let initial = if mapped <= total { mapped } else { total };
        StepChunks {
            total,
            mapped: initial,
            releasing: 0,
            waiting_leases: 0,
            outputs: FifoQueue::new(),
        }
    }

    /// Total number of step-page chunks.
    pub fn total(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_total(),
    {
        self.total
    }

    /// Leading step-page chunks currently mapped and zeroed.
    pub fn mapped(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_mapped(),
            n <= self.spec_total(),
    {
        self.mapped
    }

    /// Number of active `release_all` invocations draining step-page leases.
    pub fn releasing(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_releasing(),
    {
        self.releasing
    }

    /// Number of active `release_all` invocations currently awaiting live launch leases.
    pub fn waiting_leases(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_waiting_leases(),
            n <= self.spec_releasing(),
    {
        self.waiting_leases
    }

    fn emit_state(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_total() == old(self).spec_total(),
            final(self).spec_mapped() == old(self).spec_mapped(),
            final(self).spec_releasing() == old(self).spec_releasing(),
            final(self).spec_waiting_leases() == old(self).spec_waiting_leases(),
            final(self).spec_outputs()
                == old(self).spec_outputs().push(StepChunksOutput::State {
                    mapped: old(self).spec_mapped(),
                    releasing: old(self).spec_releasing(),
                    waiting_leases: old(self).spec_waiting_leases(),
                }),
    {
        self.outputs.push_back(StepChunksOutput::State {
            mapped: self.mapped,
            releasing: self.releasing,
            waiting_leases: self.waiting_leases,
        });
    }
}

impl Machine for StepChunks {
    type Input = StepChunksInput;
    type Output = StepChunksOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.spec_total() == pre.spec_total()
        &&& post.spec_mapped() <= post.spec_total()
        &&& post.spec_waiting_leases() <= post.spec_releasing()
        &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
        &&& match input {
            StepChunksInput::TryBeginMap { target } => {
                let capped = if target <= pre.spec_total() { target } else { pre.spec_total() };
                &&& post.spec_mapped() == pre.spec_mapped()
                &&& post.spec_releasing() == pre.spec_releasing()
                &&& post.spec_waiting_leases() == pre.spec_waiting_leases()
                &&& if pre.spec_releasing() == 0 && pre.spec_mapped() < capped {
                    post.spec_outputs().last() == StepChunksOutput::MapChunk {
                        index: pre.spec_mapped(),
                    }
                } else {
                    post.spec_outputs().last() == StepChunksOutput::MapStopped {
                        mapped: pre.spec_mapped(),
                        releasing: pre.spec_releasing(),
                    }
                }
            }
            StepChunksInput::ClearMapped => {
                &&& post.spec_mapped() == 0
                &&& post.spec_releasing() == pre.spec_releasing()
                &&& post.spec_waiting_leases() == pre.spec_waiting_leases()
            }
            StepChunksInput::ReconcileMapped { surviving } => {
                &&& post.spec_mapped() == (if surviving <= pre.spec_total() {
                    surviving
                } else {
                    pre.spec_total()
                })
                &&& post.spec_releasing() == pre.spec_releasing()
                &&& post.spec_waiting_leases() == pre.spec_waiting_leases()
            }
            _ => true,
        }
    }

    fn take(&mut self, input: StepChunksInput) {
        match input {
            StepChunksInput::TryBeginMap { target } => {
                let capped = if target <= self.total { target } else { self.total };
                if self.releasing == 0 && self.mapped < capped {
                    self.outputs.push_back(StepChunksOutput::MapChunk { index: self.mapped });
                } else {
                    self.outputs.push_back(StepChunksOutput::MapStopped {
                        mapped: self.mapped,
                        releasing: self.releasing,
                    });
                }
            }
            StepChunksInput::FinishMapChunk => {
                if self.mapped < self.total {
                    self.mapped = self.mapped + 1;
                }
                self.emit_state();
            }
            StepChunksInput::EnterRelease => {
                if self.releasing < usize::MAX {
                    self.releasing = self.releasing + 1;
                }
                self.emit_state();
            }
            StepChunksInput::LeaveRelease => {
                if self.releasing > 0 {
                    self.releasing = self.releasing - 1;
                    if self.waiting_leases > self.releasing {
                        self.waiting_leases = self.releasing;
                    }
                }
                self.emit_state();
            }
            StepChunksInput::EnterWaitLeases => {
                if self.waiting_leases < self.releasing {
                    self.waiting_leases = self.waiting_leases + 1;
                }
                self.emit_state();
            }
            StepChunksInput::LeaveWaitLeases => {
                if self.waiting_leases > 0 {
                    self.waiting_leases = self.waiting_leases - 1;
                }
                self.emit_state();
            }
            StepChunksInput::ClearMapped => {
                self.mapped = 0;
                self.emit_state();
            }
            StepChunksInput::ReconcileMapped { surviving } => {
                self.mapped = if surviving <= self.total { surviving } else { self.total };
                self.emit_state();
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
    fn step_chunks_gates_map_during_release_and_tracks_lease_waits() {
        let mut chunks = StepChunks::new(4, 1);
        assert_eq!(chunks.mapped(), 1);
        assert_eq!(chunks.releasing(), 0);
        assert_eq!(chunks.waiting_leases(), 0);

        // Mapping proceeds when `releasing == 0` and `mapped < target`.
        chunks.take(StepChunksInput::TryBeginMap { target: 3 });
        assert_eq!(chunks.next(), Some(StepChunksOutput::MapChunk { index: 1 }));
        chunks.take(StepChunksInput::FinishMapChunk);
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::State {
                mapped: 2,
                releasing: 0,
                waiting_leases: 0,
            })
        );

        // Entering release pauses mapping and allows lease wait tracking.
        chunks.take(StepChunksInput::EnterRelease);
        let _ = chunks.next();
        chunks.take(StepChunksInput::TryBeginMap { target: 4 });
        assert_eq!(
            chunks.next(),
            Some(StepChunksOutput::MapStopped {
                mapped: 2,
                releasing: 1,
            })
        );

        chunks.take(StepChunksInput::EnterWaitLeases);
        let _ = chunks.next();
        assert_eq!(chunks.waiting_leases(), 1);

        chunks.take(StepChunksInput::LeaveWaitLeases);
        let _ = chunks.next();
        assert_eq!(chunks.waiting_leases(), 0);

        chunks.take(StepChunksInput::ClearMapped);
        let _ = chunks.next();
        assert_eq!(chunks.mapped(), 0);

        chunks.take(StepChunksInput::ReconcileMapped { surviving: 2 });
        let _ = chunks.next();
        assert_eq!(chunks.mapped(), 2);

        chunks.take(StepChunksInput::LeaveRelease);
        let _ = chunks.next();
        assert_eq!(chunks.releasing(), 0);
    }
}
