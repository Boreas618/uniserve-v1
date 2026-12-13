//! Dual-generation hot-first / lazy-cold graph lifecycle and region-lease state machine
//! (`GraphLifecycle`).
//!
//! Formally unifies:
//! 1. **Graph region-lease & stream retirement** (`GraphLease.tla`):
//!    - Mapped/owned/retiring/unmapped direct address ranges (`ranges`);
//!    - Captured graphs (`graphs`, `graph_names`, `graph_leases`) and in-order stream queue
//!      (`stream_queue`: `Replay` and `Point` items);
//!    - In-place retargeting (`retarget`) inheriting the full range-lease set of the source graph;
//!    - Inductive proof of `NoUnmappedUse` and `RetargetLeaseInherited`.
//! 2. **Dual-generation hot-first / lazy-cold bucket lifecycle** (`runner/graphs/update.rs`):
//!    - `Phase::{Steady, Preparing, Trial}`, `serving`, `next_gen`, `kept_gen`;
//!    - Single `roles: DenseMap<BucketId, BucketRole>` table assigning each in-flight bucket at
//!      most one mutually exclusive role (`Pending`, `Held`, `Switched`, or `Unexamined`);
//!    - Inductive proofs of `UnexaminedNeverServedAsTrial`, `UnexaminedEvictedOnCommit`,
//!      `UnexaminedPreservedOnRollback`, `PendingEmptyBeforeCommit`, and `IdempotentInstall`.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::graph_lease::capture::{BucketId, Generation};
use crate::machine::Machine;

verus! {

/// Directly addressed device memory range identifier.
pub type RangeId = u64;

/// Unique captured-graph handle identifier within a [`GraphLifecycle`] instance.
pub type GraphId = u64;

/// Lifecycle phase of a generation update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// One generation serves and no update is in flight.
    Steady,
    /// `next_gen` is being prepared beside `serving`.
    Preparing,
    /// `serving` (the newly switched generation) serves on trial while `kept_gen` is retained.
    Trial,
}

/// Role of a bucket within an in-flight generation update (`Preparing` or `Trial`).
///
/// Every bucket holds at most one role at any time (buckets not participating in the update are
/// absent from [`GraphLifecycle::roles`]), making subset and disjointness invariants structural.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketRole {
    /// Examined bucket whose capture or retarget result is not yet installed; continues to serve
    /// the previous generation (`serving` in `Preparing`, `kept_gen` in `Trial`).
    Pending,
    /// Examined bucket whose result is installed but still held on the previous generation until
    /// switched via [`GraphLifecycle::switch_buckets`].
    Held,
    /// Examined bucket switched ahead to `next_gen` during `Preparing` (cleared when entering
    /// `Trial`, where `serving` is the new generation).
    Switched,
    /// Cold bucket captured on-demand under the previous generation after preparation began and
    /// never examined for the preparing/trial generation.
    Unexamined,
}

/// Lifecycle state of an individual captured graph handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphState {
    /// Installed and eligible to replay.
    Live,
    /// Evicted/superseded; waiting for its stream observation point before returning leases.
    Dropped,
}

/// Mapping state of one directly addressed range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeMapping {
    /// Whether the range's addresses are currently mapped on the device.
    pub mapped: bool,
    /// Monotonic mapping generation incremented on each remap.
    pub epoch: u64,
    /// Whether the owner still keeps the range (`false` = retiring until unmapped).
    pub owned: bool,
}

/// Metadata of one captured graph handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphRecord {
    pub state: GraphState,
    /// Whether at least one replay of this graph was enqueued on the stream.
    pub launched: bool,
    /// Whether the stream point recorded at drop has been observed (or none was needed).
    pub observed: bool,
}

/// Kind of item queued on the execution stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamItemKind {
    Replay,
    Point,
}

/// One item in the FIFO execution stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamItem {
    pub kind: StreamItemKind,
    pub graph: GraphId,
}

/// Outcome of installing a background or on-demand graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallOutcome {
    /// Newly installed graph assigned `graph_id` (or `None` for an unchanged bucket marker).
    Installed(Option<GraphId>),
    /// Idempotent no-op because `(bucket, generation)` was already installed.
    AlreadyInstalled,
}

/// Linear eviction plan returned by [`GraphLifecycle::commit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitPlan {
    /// `(bucket, generation)` entries removed from the active table (both superseded and
    /// unexamined cold buckets of older generations).
    pub evict: Vec<(BucketId, Generation)>,
}

/// Linear rollback plan returned by [`GraphLifecycle::rollback`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackPlan {
    /// The generation serving after rollback (`kept` when rolling back from `Trial`).
    pub restored_serving: Generation,
    /// `(bucket, generation)` entries of the rolled-back generation removed from the active table.
    pub evict: Vec<(BucketId, Generation)>,
}

/// Error returned when a [`GraphLifecycle`] transition violates a contract precondition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleError {
    UpdateInFlight,
    SameGeneration,
    WrongGeneration,
    NotPreparing,
    NotTrial,
    NotInFlight,
    PendingNotEmpty,
    BucketNotPending,
    BucketPending,
    WarmupMissingGraph,
    RangeNotAvailable,
    RangeNotRetiring,
    RangeStillLeased,
    RangeStillMapped,
    GraphNotLive,
    GraphNotDropped,
    GraphPointUnobserved,
    SourceGraphMissing,
    StreamEmpty,
    Overflow,
}

/// Inputs to [`GraphLifecycle`] as a [`Machine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LifecycleInput {
    MapRange { range: RangeId },
    GiveBackRange { range: RangeId },
    ReleaseRange { range: RangeId },
    RemapRange { range: RangeId },
    Prepare { next: Generation, buckets: Vec<BucketId> },
    PrepareShape { next: Generation },
    InstallBackground {
        bucket: BucketId,
        generation: Generation,
        has_graph: bool,
        ranges: Vec<RangeId>,
    },
    InstallOnDemand {
        bucket: BucketId,
        generation: Generation,
        ranges: Vec<RangeId>,
    },
    RetargetGraph {
        source: GraphId,
    },
    Retarget {
        bucket: BucketId,
        next: Generation,
    },
    SwitchBuckets {
        generation: Generation,
        buckets: Vec<BucketId>,
    },
    Switch { generation: Generation },
    Commit { generation: Generation },
    Rollback { generation: Generation },
    Launch { bucket: BucketId, stamp: Option<Generation> },
    LaunchGraph { graph: GraphId },
    DropGraph { graph: GraphId },
    PassStream,
    ReturnLeases { graph: GraphId },
}

/// Outputs emitted by [`GraphLifecycle`] as a [`Machine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LifecycleOutput {
    Ok,
    Installed(InstallOutcome),
    Retargeted(GraphId),
    Launched(GraphId),
    Passed(StreamItem),
    Committed(CommitPlan),
    RolledBack(RollbackPlan),
    Refused(LifecycleError),
}

/// Authoritative dual-generation graph lifecycle and region-lease state machine.
#[derive(Debug, PartialEq, Eq)]
pub struct GraphLifecycle {
    /// Currently serving generation.
    pub(crate) serving: Generation,
    /// Current update phase.
    pub(crate) phase: Phase,
    /// Generation being prepared (`Some` iff `phase == Phase::Preparing`).
    pub(crate) next_gen: Option<Generation>,
    /// Generation replaced when entering trial (`Some` iff `phase == Phase::Trial`).
    pub(crate) kept_gen: Option<Generation>,
    /// Per-bucket update role table (empty in `Steady`; never contains `Switched` in `Trial`).
    pub(crate) roles: DenseMap<BucketId, BucketRole>,
    /// Active installed graphs: `(bucket, generation) -> GraphId`.
    pub(crate) active: DenseMap<(BucketId, Generation), GraphId>,
    /// Monotonic counter allocating unique [`GraphId`] values.
    pub(crate) next_graph_id: GraphId,
    /// Direct address ranges tracked for graph leases.
    pub(crate) ranges: DenseMap<RangeId, RangeMapping>,
    /// All created graph handles by [`GraphId`].
    pub(crate) graphs: DenseMap<GraphId, GraphRecord>,
    /// Ranges addressed by each graph: `(graph, range) -> range_epoch_at_capture`.
    pub(crate) graph_names: DenseMap<(GraphId, RangeId), u64>,
    /// Live leases held by each graph: `(graph, range) -> true`.
    pub(crate) graph_leases: DenseMap<(GraphId, RangeId), bool>,
    /// Execution stream carrying queued replays and drop observation points.
    pub(crate) stream_queue: FifoQueue<StreamItem>,
    /// FIFO output queue for [`Machine::next`].
    pub(crate) outputs: FifoQueue<LifecycleOutput>,
}

impl GraphLifecycle {
    /// Spec helper: whether `bucket` currently holds `role` in [`Self::roles`].
    pub open(in crate::graph_lease) spec fn spec_role_is(&self, bucket: BucketId, role: BucketRole) -> bool {
        self.roles.dom_spec().contains(bucket) && self.roles.map_view()[bucket] == role
    }

    /// Spec helper: whether any bucket currently has role [`BucketRole::Pending`].
    pub open(in crate::graph_lease) spec fn spec_has_pending(&self) -> bool {
        exists|b: BucketId|
            self.roles.dom_spec().contains(b) && self.roles.map_view()[b] == BucketRole::Pending
    }

    /// Spec helper: generation `bucket` computes at under optional batch `stamp`.
    pub closed spec fn spec_computes_at(&self, bucket: BucketId, stamp: Option<Generation>) -> Generation {
        let base = match self.phase {
            Phase::Preparing => {
                match self.next_gen {
                    Some(next) => if self.spec_role_is(bucket, BucketRole::Switched) {
                        next
                    } else {
                        self.serving
                    },
                    None => self.serving,
                }
            }
            Phase::Trial => {
                match self.kept_gen {
                    Some(kept) => if self.spec_role_is(bucket, BucketRole::Pending)
                        || self.spec_role_is(bucket, BucketRole::Held)
                    {
                        kept
                    } else {
                        self.serving
                    },
                    None => self.serving,
                }
            }
            Phase::Steady => self.serving,
        };
        match stamp {
            Some(s) => if s < base { s } else { base },
            None => base,
        }
    }

    /// Spec predicate (`Addressable(g)` in `GraphLease.tla`): every range addressed by graph `gid`
    /// is currently mapped at the exact mapping epoch recorded when `gid` was captured.
    pub open(in crate::graph_lease) spec fn spec_addressable(&self, gid: GraphId) -> bool {
        forall|r: RangeId|
            #![trigger self.graph_names.dom_spec().contains((gid, r))]
            self.graph_names.dom_spec().contains((gid, r)) ==> {
                &&& self.ranges.dom_spec().contains(r)
                &&& self.ranges.map_view()[r].mapped
                &&& self.ranges.map_view()[r].epoch == self.graph_names.map_view()[(gid, r)]
            }
    }

    /// Spec safety property (`NoUnmappedUse` in `GraphLease.tla`): every live graph and every
    /// queued replay addresses only mapped ranges at their captured mapping epoch.
    pub open(in crate::graph_lease) spec fn spec_no_unmapped_use(&self) -> bool {
        &&& forall|gid: GraphId|
            #![trigger self.graphs.dom_spec().contains(gid)]
            self.graphs.dom_spec().contains(gid)
                && self.graphs.map_view()[gid].state == GraphState::Live
                ==> self.spec_addressable(gid)
        &&& forall|i: int|
            0 <= i < self.stream_queue@.len()
                && (#[trigger] self.stream_queue@[i]).kind == StreamItemKind::Replay
                ==> self.spec_addressable(self.stream_queue@[i].graph)
    }

    /// Spec inductive invariant linking graph states, leases, ranges, and stream queue.
    pub open(in crate::graph_lease) spec fn spec_lease_inv(&self) -> bool {
        // Every graph ID is below `next_graph_id`.
        &&& forall|gid: GraphId|
            #![trigger self.graphs.dom_spec().contains(gid)]
            self.graphs.dom_spec().contains(gid) ==> gid < self.next_graph_id
        // Every named or leased graph exists in `graphs`.
        &&& forall|gid: GraphId, r: RangeId|
            #![trigger self.graph_names.dom_spec().contains((gid, r))]
            self.graph_names.dom_spec().contains((gid, r)) ==> self.graphs.dom_spec().contains(gid)
        &&& forall|gid: GraphId, r: RangeId|
            #![trigger self.graph_leases.dom_spec().contains((gid, r))]
            self.graph_leases.dom_spec().contains((gid, r)) ==> self.graphs.dom_spec().contains(gid)
        // Every live or unobserved-dropped graph leases every range it addresses.
        &&& forall|gid: GraphId, r: RangeId|
            #![trigger self.graph_names.dom_spec().contains((gid, r))]
            self.graph_names.dom_spec().contains((gid, r)) ==> (
                match self.graphs.map_view()[gid].state {
                    GraphState::Live => self.graph_leases.dom_spec().contains((gid, r)),
                    GraphState::Dropped => !self.graphs.map_view()[gid].observed
                        ==> self.graph_leases.dom_spec().contains((gid, r)),
                }
            )
        // Every leased range is currently mapped and matches any named epoch of that graph.
        &&& forall|gid: GraphId, r: RangeId|
            #![trigger self.graph_leases.dom_spec().contains((gid, r))]
            self.graph_leases.dom_spec().contains((gid, r)) ==> {
                &&& self.ranges.dom_spec().contains(r)
                &&& self.ranges.map_view()[r].mapped
                &&& (self.graph_names.dom_spec().contains((gid, r))
                    ==> self.ranges.map_view()[r].epoch == self.graph_names.map_view()[(gid, r)])
            }
        // Stream queue items refer to existing launched graphs; replays belong to live or
        // unobserved dropped graphs; points belong to unobserved dropped graphs and follow all
        // items of that graph (no later replay or duplicate point for the same graph).
        &&& forall|i: int|
            0 <= i < self.stream_queue@.len() ==> {
                let it = #[trigger] self.stream_queue@[i];
                &&& self.graphs.dom_spec().contains(it.graph)
                &&& self.graphs.map_view()[it.graph].launched
                &&& (it.kind == StreamItemKind::Replay ==> (
                    self.graphs.map_view()[it.graph].state == GraphState::Live
                        || (self.graphs.map_view()[it.graph].state == GraphState::Dropped
                            && !self.graphs.map_view()[it.graph].observed)
                ))
                &&& (it.kind == StreamItemKind::Point ==> (
                    self.graphs.map_view()[it.graph].state == GraphState::Dropped
                        && !self.graphs.map_view()[it.graph].observed
                ))
            }
        &&& forall|i: int, j: int|
            #![trigger self.stream_queue@[i], self.stream_queue@[j]]
            0 <= i < j < self.stream_queue@.len()
                && self.stream_queue@[i].kind == StreamItemKind::Point
                ==> self.stream_queue@[j].graph != self.stream_queue@[i].graph
    }

    /// Spec inductive invariant for active graph table and generation phase sets.
    pub open(in crate::graph_lease) spec fn spec_update_inv(&self) -> bool {
        // Every active `(bucket, gen)` maps to a `Live` graph ID, injectively.
        &&& forall|b: BucketId, g: Generation|
            #![trigger self.active.dom_spec().contains((b, g))]
            self.active.dom_spec().contains((b, g)) ==> {
                let gid = self.active.map_view()[(b, g)];
                &&& self.graphs.dom_spec().contains(gid)
                &&& self.graphs.map_view()[gid].state == GraphState::Live
            }
        &&& forall|k1: (BucketId, Generation), k2: (BucketId, Generation)|
            #![trigger self.active.dom_spec().contains(k1), self.active.dom_spec().contains(k2)]
            self.active.dom_spec().contains(k1)
                && self.active.dom_spec().contains(k2)
                && k1 != k2
                ==> self.active.map_view()[k1] != self.active.map_view()[k2]
        // Phase-specific structural invariants. Disjointness among `Pending`, `Held`, `Switched`,
        // and `Unexamined` holds automatically from the single `roles` map.
        &&& match self.phase {
            Phase::Steady => {
                &&& self.next_gen.is_none()
                &&& self.kept_gen.is_none()
                &&& self.roles.dom_spec().is_empty()
            }
            Phase::Preparing => {
                &&& match self.next_gen {
                    Some(n) => n != self.serving,
                    None => false,
                }
                &&& self.kept_gen.is_none()
            }
            Phase::Trial => {
                &&& self.next_gen.is_none()
                &&& match self.kept_gen {
                    Some(k) => k != self.serving,
                    None => false,
                }
                &&& forall|b: BucketId|
                    #![trigger self.roles.dom_spec().contains(b)]
                    self.roles.dom_spec().contains(b)
                        ==> self.roles.map_view()[b] != BucketRole::Switched
            }
        }
    }

    /// Proof that the inductive invariant implies `NoUnmappedUse`.
    pub proof fn lemma_inv_implies_no_unmapped_use(&self)
        requires
            self.inv(),
        ensures
            self.spec_no_unmapped_use(),
    {
        assert forall|gid: GraphId|
            self.graphs.dom_spec().contains(gid)
                && self.graphs.map_view()[gid].state == GraphState::Live
            implies self.spec_addressable(gid) by {
            assert forall|r: RangeId|
                self.graph_names.dom_spec().contains((gid, r)) implies {
                    &&& self.ranges.dom_spec().contains(r)
                    &&& self.ranges.map_view()[r].mapped
                    &&& self.ranges.map_view()[r].epoch == self.graph_names.map_view()[(gid, r)]
                } by {
                assert(self.graph_leases.dom_spec().contains((gid, r)));
            };
        };
        assert forall|i: int|
            0 <= i < self.stream_queue@.len()
                && self.stream_queue@[i].kind == StreamItemKind::Replay
            implies self.spec_addressable(self.stream_queue@[i].graph) by {
            let gid = self.stream_queue@[i].graph;
            assert forall|r: RangeId|
                self.graph_names.dom_spec().contains((gid, r)) implies {
                    &&& self.ranges.dom_spec().contains(r)
                    &&& self.ranges.map_view()[r].mapped
                    &&& self.ranges.map_view()[r].epoch == self.graph_names.map_view()[(gid, r)]
                } by {
                assert(self.graph_leases.dom_spec().contains((gid, r)));
            };
        };
    }

    /// Unfolds `<GraphLifecycle as Machine>::inv` for sibling proofs in `graph_lease::refinement`.
    pub(in crate::graph_lease) proof fn lemma_inv_facts(&self)
        requires
            self.inv(),
        ensures
            self.roles.wf(),
            self.active.wf(),
            self.ranges.wf(),
            self.graphs.wf(),
            self.graph_names.wf(),
            self.graph_leases.wf(),
            self.stream_queue.wf(),
            self.outputs.wf(),
            self.spec_lease_inv(),
            self.spec_update_inv(),
    {}

    /// Unfolds `<GraphLifecycle as Machine>::spec_step` for sibling proofs in
    /// `graph_lease::refinement`.
    pub(in crate::graph_lease) proof fn lemma_spec_step_facts(
        pre: Self,
        post: Self,
        input: LifecycleInput,
    )
        requires
            <Self as Machine>::spec_step(pre, post, input),
        ensures
            pre.inv(),
            post.inv(),
            post.outputs.view().len() == pre.outputs.view().len() + 1,
            Self::spec_step_out(pre, post, input, post.outputs.view().last()),
    {}

    /// Spec predicate: initial steady state for [`Self::new`].
    pub open(in crate::graph_lease) spec fn spec_is_initial(&self, serving: Generation) -> bool {
        &&& self.serving == serving
        &&& self.phase == Phase::Steady
        &&& self.ranges.dom_spec() =~= Set::empty()
        &&& self.graphs.dom_spec() =~= Set::empty()
        &&& self.graph_names.dom_spec() =~= Set::empty()
        &&& self.graph_leases.dom_spec() =~= Set::empty()
        &&& self.stream_queue@ =~= Seq::empty()
    }

    /// Creates a steady [`GraphLifecycle`] starting at serving generation `serving`.
    pub fn new(serving: Generation) -> (res: Self)
        ensures
            res.inv(),
            res.spec_is_initial(serving),
    {
        Self {
            serving,
            phase: Phase::Steady,
            next_gen: None,
            kept_gen: None,
            roles: DenseMap::new(),
            active: DenseMap::new(),
            next_graph_id: 1,
            ranges: DenseMap::new(),
            graphs: DenseMap::new(),
            graph_names: DenseMap::new(),
            graph_leases: DenseMap::new(),
            stream_queue: FifoQueue::new(),
            outputs: FifoQueue::new(),
        }
    }

    // ---- Range lifecycle (GraphLease.tla: Map / GiveBack / Release / Remap) ----

    /// Currently serving generation.
    pub fn serving(&self) -> Generation {
        self.serving
    }

    /// Current update phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Generation currently being prepared (`Some` iff `phase == Phase::Preparing`).
    pub fn next_gen(&self) -> Option<Generation> {
        self.next_gen
    }

    /// Generation replaced when entering trial (`Some` iff `phase == Phase::Trial`).
    pub fn kept_gen(&self) -> Option<Generation> {
        self.kept_gen
    }

    /// Read-only view of per-bucket update roles.
    pub fn roles(&self) -> &DenseMap<BucketId, BucketRole> {
        &self.roles
    }

    /// Read-only view of active installed graphs: `(bucket, generation) -> GraphId`.
    pub fn active(&self) -> &DenseMap<(BucketId, Generation), GraphId> {
        &self.active
    }

    /// Read-only view of direct address ranges tracked for graph leases.
    pub fn ranges(&self) -> &DenseMap<RangeId, RangeMapping> {
        &self.ranges
    }

    /// Read-only view of all created graph records.
    pub fn graphs(&self) -> &DenseMap<GraphId, GraphRecord> {
        &self.graphs
    }

    /// Read-only view of ranges addressed by each graph.
    pub fn graph_names(&self) -> &DenseMap<(GraphId, RangeId), u64> {
        &self.graph_names
    }

    /// Read-only view of live range leases held by each graph.
    pub fn graph_leases(&self) -> &DenseMap<(GraphId, RangeId), bool> {
        &self.graph_leases
    }

    /// Read-only view of the queued execution stream.
    pub fn stream_queue(&self) -> &FifoQueue<StreamItem> {
        &self.stream_queue
    }

    pub(crate) fn map_range(&mut self, range: RangeId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (!old(self).ranges.dom_spec().contains(range)
                && final(self).ranges.dom_spec() =~= old(self).ranges.dom_spec().insert(range)
                && final(self).ranges.map_view() =~= old(self).ranges.map_view().insert(
                    range,
                    RangeMapping { mapped: true, epoch: 0, owned: true },
                )),
            res.is_err() ==> final(self).ranges == old(self).ranges,
    {
        if self.ranges.contains_key(&range) {
            return Err(LifecycleError::RangeStillMapped);
        }
        let _ = self.ranges.insert(
            range,
            RangeMapping {
                mapped: true,
                epoch: 0,
                owned: true,
            },
        );
        Ok(())
    }

    /// Owner gives back `range`; it enters the retiring state until all graph leases return.
    pub(crate) fn give_back_range(&mut self, range: RangeId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (old(self).ranges.dom_spec().contains(range)
                && old(self).ranges.map_view()[range].mapped
                && old(self).ranges.map_view()[range].owned
                && final(self).ranges.dom_spec() =~= old(self).ranges.dom_spec()
                && final(self).ranges.map_view() =~= old(self).ranges.map_view().insert(
                    range,
                    RangeMapping {
                        mapped: true,
                        epoch: old(self).ranges.map_view()[range].epoch,
                        owned: false,
                    },
                )),
            res.is_err() ==> final(self).ranges == old(self).ranges,
    {
        let Some(rec) = self.ranges.get(&range) else {
            return Err(LifecycleError::RangeNotAvailable);
        };
        if !rec.mapped || !rec.owned {
            return Err(LifecycleError::RangeNotAvailable);
        }
        let updated = RangeMapping {
            mapped: true,
            epoch: rec.epoch,
            owned: false,
        };
        let _ = self.ranges.insert(range, updated);
        Ok(())
    }

    /// Spec predicate: whether `graph_leases` is well-formed.
    pub open(in crate::graph_lease) spec fn spec_leases_wf(&self) -> bool {
        self.graph_leases.wf()
    }

    /// Spec predicate: whether any graph currently holds a live lease on `range`.
    pub open(in crate::graph_lease) spec fn spec_is_range_leased(&self, range: RangeId) -> bool {
        exists|gid: GraphId| self.graph_leases.dom_spec().contains((gid, range))
    }

    /// Whether any graph currently holds a live lease on `range`.
    pub fn is_range_leased(&self, range: RangeId) -> (res: bool)
        requires
            self.spec_leases_wf(),
        ensures
            res <==> self.spec_is_range_leased(range),
    {
        let n = self.graph_leases.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.graph_leases.wf(),
                n == self.graph_leases.keys_spec().len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < i ==> self.graph_leases.keys_spec()[j].1 != range,
            decreases n - i,
        {
            let entry = *self.graph_leases.key_at(i);
            if entry.1 == range {
                proof {
                    assert(self.graph_leases.keys_spec()[i as int] == (entry.0, range));
                    assert(self.graph_leases.dom_spec().contains((entry.0, range)));
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            assert forall|gid: GraphId| !self.graph_leases.dom_spec().contains((gid, range)) by {
                if self.graph_leases.dom_spec().contains((gid, range)) {
                    let idx = choose|j: int|
                        0 <= j < self.graph_leases.keys_spec().len()
                            && self.graph_leases.keys_spec()[j] == (gid, range);
                    assert(self.graph_leases.keys_spec()[idx].1 != range);
                }
            };
        }
        false
    }

    /// Unmaps a retiring range once no graph holds a lease of it (`Release` in `GraphLease.tla`).
    pub(crate) fn release_range(&mut self, range: RangeId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (old(self).ranges.dom_spec().contains(range)
                && old(self).ranges.map_view()[range].mapped
                && !old(self).ranges.map_view()[range].owned
                && (forall|gid: GraphId| !old(self).graph_leases.dom_spec().contains((gid, range)))
                && final(self).ranges.dom_spec() =~= old(self).ranges.dom_spec()
                && final(self).ranges.map_view() =~= old(self).ranges.map_view().insert(
                    range,
                    RangeMapping {
                        mapped: false,
                        epoch: old(self).ranges.map_view()[range].epoch,
                        owned: false,
                    },
                )),
            res.is_err() ==> final(self).ranges == old(self).ranges,
    {
        let Some(rec) = self.ranges.get(&range) else {
            return Err(LifecycleError::RangeNotRetiring);
        };
        if !rec.mapped || rec.owned {
            return Err(LifecycleError::RangeNotRetiring);
        }
        // Guard (`IgnoreLeases`): never unmap while any graph holds a lease of this range.
        if self.is_range_leased(range) {
            return Err(LifecycleError::RangeStillLeased);
        }
        let updated = RangeMapping {
            mapped: false,
            epoch: rec.epoch,
            owned: false,
        };
        let _ = self.ranges.insert(range, updated);
        Ok(())
    }

    /// Remaps a previously unmapped range at `epoch + 1` for a new owner (`Remap`).
    pub(crate) fn remap_range(&mut self, range: RangeId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (old(self).ranges.dom_spec().contains(range)
                && !old(self).ranges.map_view()[range].mapped
                && old(self).ranges.map_view()[range].epoch < u64::MAX
                && final(self).ranges.dom_spec() =~= old(self).ranges.dom_spec()
                && final(self).ranges.map_view() =~= old(self).ranges.map_view().insert(
                    range,
                    RangeMapping {
                        mapped: true,
                        epoch: (old(self).ranges.map_view()[range].epoch + 1) as u64,
                        owned: true,
                    },
                )),
            res.is_err() ==> final(self).ranges == old(self).ranges,
    {
        let Some(rec) = self.ranges.get(&range) else {
            return Err(LifecycleError::RangeNotAvailable);
        };
        if rec.mapped {
            return Err(LifecycleError::RangeStillMapped);
        }
        if rec.epoch == u64::MAX {
            return Err(LifecycleError::Overflow);
        }
        let updated = RangeMapping {
            mapped: true,
            epoch: rec.epoch + 1,
            owned: true,
        };
        let _ = self.ranges.insert(range, updated);
        Ok(())
    }

    // ---- Internal graph allocation, drop, and lease helpers ----

    /// Checks that every range in `ranges` is currently mapped and owned.
    fn ranges_available(&self, ranges: &[RangeId]) -> (res: bool)
        requires
            self.ranges.wf(),
        ensures
            res <==> forall|i: int|
                0 <= i < ranges@.len() ==> {
                    let r = #[trigger] ranges@[i];
                    self.ranges.dom_spec().contains(r)
                        && self.ranges.map_view()[r].mapped
                        && self.ranges.map_view()[r].owned
                },
    {
        let mut i: usize = 0;
        while i < ranges.len()
            invariant
                self.ranges.wf(),
                0 <= i <= ranges@.len(),
                forall|j: int|
                    0 <= j < i ==> {
                        let r = #[trigger] ranges@[j];
                        self.ranges.dom_spec().contains(r)
                            && self.ranges.map_view()[r].mapped
                            && self.ranges.map_view()[r].owned
                    },
            decreases ranges@.len() - i,
        {
            let r = ranges[i];
            match self.ranges.get(&r) {
                Some(rec) if rec.mapped && rec.owned => {}
                _ => return false,
            }
            i = i + 1;
        }
        true
    }

    /// Allocates a new `Live` graph ID recording names and leases for every range in `ranges`.
    fn create_live_graph(&mut self, ranges: &[RangeId]) -> (res: Result<GraphId, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).serving == old(self).serving,
            final(self).phase == old(self).phase,
            final(self).next_gen == old(self).next_gen,
            final(self).kept_gen == old(self).kept_gen,
            final(self).roles == old(self).roles,
            final(self).active == old(self).active,
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            match res {
                Ok(gid) => {
                    &&& gid == old(self).next_graph_id
                    &&& !old(self).graphs.dom_spec().contains(gid)
                    &&& final(self).graphs.dom_spec().contains(gid)
                    &&& final(self).graphs.map_view()[gid].state == GraphState::Live
                    &&& forall|k: (BucketId, Generation)|
                        final(self).active.dom_spec().contains(k)
                            ==> final(self).active.map_view()[k] != gid
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if self.next_graph_id == u64::MAX {
            return Err(LifecycleError::Overflow);
        }
        if !self.ranges_available(ranges) {
            return Err(LifecycleError::RangeNotAvailable);
        }
        let gid = self.next_graph_id;
        proof {
            assert forall|k: (BucketId, Generation)|
                self.active.dom_spec().contains(k) implies self.active.map_view()[k] != gid by {
                let (b, g) = k;
                assert(self.active.dom_spec().contains((b, g)));
                let existing = self.active.map_view()[(b, g)];
                assert(self.graphs.dom_spec().contains(existing));
                assert(existing < self.next_graph_id);
            };
        }
        self.next_graph_id = self.next_graph_id + 1;
        let _ = self.graphs.insert(
            gid,
            GraphRecord {
                state: GraphState::Live,
                launched: false,
                observed: false,
            },
        );
        let mut i: usize = 0;
        while i < ranges.len()
            invariant
                self.inv(),
                self.serving == old(self).serving,
                self.phase == old(self).phase,
                self.next_gen == old(self).next_gen,
                self.kept_gen == old(self).kept_gen,
                self.roles == old(self).roles,
                self.active == old(self).active,
                self.ranges == old(self).ranges,
                gid == old(self).next_graph_id,
                !old(self).graphs.dom_spec().contains(gid),
                self.graphs.dom_spec().contains(gid),
                self.graphs.map_view()[gid].state == GraphState::Live,
                0 <= i <= ranges@.len(),
                forall|j: int|
                    0 <= j < ranges@.len() ==> {
                        let r = #[trigger] ranges@[j];
                        self.ranges.dom_spec().contains(r)
                            && self.ranges.map_view()[r].mapped
                            && self.ranges.map_view()[r].owned
                    },
            decreases ranges@.len() - i,
        {
            let r = ranges[i];
            let Some(&rec) = self.ranges.get(&r) else {
                return Err(LifecycleError::RangeNotAvailable);
            };
            let _ = self.graph_names.insert((gid, r), rec.epoch);
            // Guard (`MissingLease`): every range addressed by the captured graph must be leased.
            let _ = self.graph_leases.insert((gid, r), true);
            i = i + 1;
        }
        Ok(gid)
    }

    /// Transitions a `Live` graph handle to `Dropped`, recording a stream observation point if
    /// it was ever launched, or marking it observed immediately if never launched.
    fn drop_graph_inner(&mut self, gid: GraphId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
            forall|k: (BucketId, Generation)|
                old(self).active.dom_spec().contains(k) ==> old(self).active.map_view()[k] != gid,
        ensures
            final(self).inv(),
            final(self).serving == old(self).serving,
            final(self).phase == old(self).phase,
            final(self).next_gen == old(self).next_gen,
            final(self).kept_gen == old(self).kept_gen,
            final(self).roles == old(self).roles,
            final(self).active == old(self).active,
            final(self).ranges == old(self).ranges,
            final(self).graph_names == old(self).graph_names,
            final(self).graph_leases == old(self).graph_leases,
            final(self).outputs == old(self).outputs,
            forall|g2: GraphId|
                g2 != gid ==> (
                    final(self).graphs.dom_spec().contains(g2)
                        <==> old(self).graphs.dom_spec().contains(g2)
                ) && (
                    old(self).graphs.dom_spec().contains(g2)
                        ==> final(self).graphs.map_view()[g2] == old(self).graphs.map_view()[g2]
                ),
    {
        let Some(rec) = self.graphs.get(&gid) else {
            return Err(LifecycleError::GraphNotLive);
        };
        if !matches!(rec.state, GraphState::Live) {
            return Err(LifecycleError::GraphNotLive);
        }
        let launched = rec.launched;
        if launched {
            let _ = self.graphs.insert(
                gid,
                GraphRecord {
                    state: GraphState::Dropped,
                    launched: true,
                    observed: false,
                },
            );
            let ghost prev_q = self.stream_queue@;
            self.stream_queue.push_back(StreamItem {
                kind: StreamItemKind::Point,
                graph: gid,
            });
            proof {
                assert forall|i: int| 0 <= i < prev_q.len() implies
                    !(prev_q[i].kind == StreamItemKind::Point && prev_q[i].graph == gid) by {
                    if prev_q[i].kind == StreamItemKind::Point && prev_q[i].graph == gid {
                        assert(old(self).graphs.map_view()[gid].state == GraphState::Dropped);
                    }
                };
            }
        } else {
            let _ = self.graphs.insert(
                gid,
                GraphRecord {
                    state: GraphState::Dropped,
                    launched: false,
                    observed: true,
                },
            );
            proof {
                assert forall|i: int| 0 <= i < self.stream_queue@.len() implies
                    self.stream_queue@[i].graph != gid by {
                    if self.stream_queue@[i].graph == gid {
                        assert(old(self).graphs.map_view()[gid].launched);
                    }
                };
            }
        }
        Ok(())
    }

    /// Drops a standalone `Live` graph that is not referenced by `active` (or removes it from
    /// `active` first before dropping).
    pub(crate) fn drop_graph(&mut self, gid: GraphId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        let mut rem: Vec<(BucketId, Generation)> = Vec::new();
        let n = self.active.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                n == self.active.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < i && self.active.vals_spec()[j] == gid
                        ==> rem@.contains(#[trigger] self.active.keys_spec()[j]),
            decreases n - i,
        {
            let k = *self.active.key_at(i);
            let v = *self.active.val_at(i);
            let ghost prev_rem = rem@;
            if v == gid {
                rem.push(k);
                proof {
                    assert forall|j: int|
                        0 <= j < i && self.active.vals_spec()[j] == gid
                        implies rem@.contains(#[trigger] self.active.keys_spec()[j]) by {
                        let x = self.active.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev_rem.len() && prev_rem[m] == x;
                        assert(rem@[m] == x);
                    };
                    assert(rem@[prev_rem.len() as int] == k);
                }
            }
            i = i + 1;
        }
        let mut ri: usize = 0;
        while ri < rem.len()
            invariant
                self.inv(),
                0 <= ri <= rem@.len(),
                forall|j: int| 0 <= j < ri ==> !self.active.dom_spec().contains(#[trigger] rem@[j]),
                forall|k: (BucketId, Generation)|
                    self.active.dom_spec().contains(k) ==> (
                        old(self).active.dom_spec().contains(k)
                            && self.active.map_view()[k] == old(self).active.map_view()[k]
                    ),
                forall|j: int|
                    0 <= j < old(self).active.keys_spec().len()
                        && old(self).active.vals_spec()[j] == gid
                        ==> rem@.contains(#[trigger] old(self).active.keys_spec()[j]),
            decreases rem@.len() - ri,
        {
            let k = rem[ri];
            let _ = self.active.remove(&k);
            ri = ri + 1;
        }
        proof {
            assert forall|k: (BucketId, Generation)|
                self.active.dom_spec().contains(k) implies self.active.map_view()[k] != gid by {
                if self.active.map_view()[k] == gid {
                    let idx = choose|j: int|
                        0 <= j < old(self).active.keys_spec().len()
                            && old(self).active.keys_spec()[j] == k;
                    old(self).active.lemma_map_view_at(idx);
                    assert(old(self).active.vals_spec()[idx] == gid);
                    assert(rem@.contains(k));
                    let rj = choose|j: int| 0 <= j < rem@.len() && rem@[j] == k;
                    assert(!self.active.dom_spec().contains(rem@[rj]));
                }
            };
        }
        self.drop_graph_inner(gid)
    }

    /// Enqueues a replay of `gid` onto the execution stream (`Launch` in `GraphLease.tla`).
    pub(crate) fn launch_graph(&mut self, gid: GraphId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        let Some(rec) = self.graphs.get(&gid) else {
            return Err(LifecycleError::GraphNotLive);
        };
        if !matches!(rec.state, GraphState::Live) {
            return Err(LifecycleError::GraphNotLive);
        }
        let _ = self.graphs.insert(
            gid,
            GraphRecord {
                state: GraphState::Live,
                launched: true,
                observed: rec.observed,
            },
        );
        let ghost prev_q = self.stream_queue@;
        self.stream_queue.push_back(StreamItem {
            kind: StreamItemKind::Replay,
            graph: gid,
        });
        proof {
            assert forall|i: int| 0 <= i < prev_q.len() implies
                !(prev_q[i].kind == StreamItemKind::Point && prev_q[i].graph == gid) by {
                if prev_q[i].kind == StreamItemKind::Point && prev_q[i].graph == gid {
                    assert(old(self).graphs.map_view()[gid].state == GraphState::Dropped);
                }
            };
        }
        Ok(())
    }

    /// Advances the execution stream by passing the front item (`Pass` in `GraphLease.tla`).
    pub(crate) fn pass_stream(&mut self) -> (res: Result<StreamItem, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        if self.stream_queue.is_empty() {
            return Err(LifecycleError::StreamEmpty);
        }
        let ghost prev_q = self.stream_queue@;
        let Some(item) = self.stream_queue.pop_front() else {
            return Err(LifecycleError::StreamEmpty);
        };
        if matches!(item.kind, StreamItemKind::Point) {
            let Some(&rec) = self.graphs.get(&item.graph) else {
                return Err(LifecycleError::GraphNotLive);
            };
            let _ = self.graphs.insert(
                item.graph,
                GraphRecord {
                    state: rec.state,
                    launched: rec.launched,
                    observed: true,
                },
            );
            proof {
                assert(prev_q[0] == item);
                assert forall|i: int| 0 <= i < self.stream_queue@.len() implies
                    self.stream_queue@[i].graph != item.graph by {
                    assert(self.stream_queue@[i] == prev_q[i + 1]);
                    assert(prev_q[i + 1].graph != prev_q[0].graph);
                };
            }
        }
        Ok(item)
    }

    /// Returns all range leases held by dropped graph `gid` once its observation point passed
    /// (`Return` in `GraphLease.tla`), reclaiming its `graphs` and `graph_names` entries so
    /// retired handles cannot accumulate unboundedly.
    pub(crate) fn return_leases(&mut self, gid: GraphId) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> {
                &&& !final(self).graphs.dom_spec().contains(gid)
                &&& forall|r: RangeId| !final(self).graph_names.dom_spec().contains((gid, r))
                &&& forall|r: RangeId| !final(self).graph_leases.dom_spec().contains((gid, r))
            },
    {
        let Some(rec) = self.graphs.get(&gid) else {
            return Err(LifecycleError::GraphNotDropped);
        };
        if !matches!(rec.state, GraphState::Dropped) {
            return Err(LifecycleError::GraphNotDropped);
        }
        // Guard (`EarlyDrop`): leases may return only after the drop's stream point is observed.
        if !rec.observed {
            return Err(LifecycleError::GraphPointUnobserved);
        }

        // Remove all `(gid, r)` entries from `graph_names` while `gid` is still in `graphs`.
        let mut rem_names: Vec<(GraphId, RangeId)> = Vec::new();
        let nn = self.graph_names.len();
        let mut ni: usize = 0;
        while ni < nn
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.graphs.dom_spec().contains(gid),
                self.graphs.map_view()[gid].state == GraphState::Dropped,
                self.graphs.map_view()[gid].observed,
                nn == self.graph_names.keys_spec().len(),
                0 <= ni <= nn,
                forall|j: int| 0 <= j < rem_names@.len() ==> rem_names@[j].0 == gid,
                forall|j: int|
                    0 <= j < ni && (#[trigger] self.graph_names.keys_spec()[j]).0 == gid
                        ==> rem_names@.contains(self.graph_names.keys_spec()[j]),
            decreases nn - ni,
        {
            let k = *self.graph_names.key_at(ni);
            if k.0 == gid {
                let ghost prev = rem_names@;
                rem_names.push(k);
                proof {
                    assert forall|j: int|
                        0 <= j < ni && (#[trigger] self.graph_names.keys_spec()[j]).0 == gid
                        implies rem_names@.contains(self.graph_names.keys_spec()[j]) by {
                        let x = self.graph_names.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(rem_names@[m] == x);
                    };
                    assert(rem_names@[prev.len() as int] == k);
                }
            }
            ni = ni + 1;
        }
        proof {
            assert forall|r: RangeId|
                self.graph_names.dom_spec().contains((gid, r))
                implies rem_names@.contains((gid, r)) by {
                let idx = choose|j: int|
                    0 <= j < self.graph_names.keys_spec().len()
                        && self.graph_names.keys_spec()[j] == (gid, r);
                assert(self.graph_names.keys_spec()[idx].0 == gid);
            };
        }
        let mut rni: usize = 0;
        while rni < rem_names.len()
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.graphs.dom_spec().contains(gid),
                self.graphs.map_view()[gid].state == GraphState::Dropped,
                self.graphs.map_view()[gid].observed,
                0 <= rni <= rem_names@.len(),
                forall|j: int| 0 <= j < rem_names@.len() ==> rem_names@[j].0 == gid,
                forall|r: RangeId|
                    self.graph_names.dom_spec().contains((gid, r))
                        ==> rem_names@.contains((gid, r)),
                forall|j: int|
                    0 <= j < rni ==> !self.graph_names.dom_spec().contains(#[trigger] rem_names@[j]),
            decreases rem_names@.len() - rni,
        {
            let k = rem_names[rni];
            let _ = self.graph_names.remove(&k);
            rni = rni + 1;
        }
        proof {
            assert forall|r: RangeId| !self.graph_names.dom_spec().contains((gid, r)) by {
                if self.graph_names.dom_spec().contains((gid, r)) {
                    assert(rem_names@.contains((gid, r)));
                    let j = choose|j: int| 0 <= j < rem_names@.len() && rem_names@[j] == (gid, r);
                    assert(!self.graph_names.dom_spec().contains(rem_names@[j]));
                }
            };
        }

        // Remove all `(gid, r)` range leases held by `gid`.
        let mut rem: Vec<(GraphId, RangeId)> = Vec::new();
        let n = self.graph_leases.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.graphs.dom_spec().contains(gid),
                self.graphs.map_view()[gid].state == GraphState::Dropped,
                self.graphs.map_view()[gid].observed,
                forall|r: RangeId| !self.graph_names.dom_spec().contains((gid, r)),
                n == self.graph_leases.keys_spec().len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < rem@.len() ==> rem@[j].0 == gid,
                forall|j: int|
                    0 <= j < i && (#[trigger] self.graph_leases.keys_spec()[j]).0 == gid
                        ==> rem@.contains(self.graph_leases.keys_spec()[j]),
            decreases n - i,
        {
            let k = *self.graph_leases.key_at(i);
            if k.0 == gid {
                let ghost prev = rem@;
                rem.push(k);
                proof {
                    assert forall|j: int|
                        0 <= j < i && (#[trigger] self.graph_leases.keys_spec()[j]).0 == gid
                        implies rem@.contains(self.graph_leases.keys_spec()[j]) by {
                        let x = self.graph_leases.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(rem@[m] == x);
                    };
                    assert(rem@[prev.len() as int] == k);
                }
            }
            i = i + 1;
        }
        proof {
            assert forall|r: RangeId|
                self.graph_leases.dom_spec().contains((gid, r))
                implies rem@.contains((gid, r)) by {
                let idx = choose|j: int|
                    0 <= j < self.graph_leases.keys_spec().len()
                        && self.graph_leases.keys_spec()[j] == (gid, r);
                assert(self.graph_leases.keys_spec()[idx].0 == gid);
            };
        }
        let mut ri: usize = 0;
        while ri < rem.len()
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.graphs.dom_spec().contains(gid),
                self.graphs.map_view()[gid].state == GraphState::Dropped,
                self.graphs.map_view()[gid].observed,
                forall|r: RangeId| !self.graph_names.dom_spec().contains((gid, r)),
                0 <= ri <= rem@.len(),
                forall|j: int| 0 <= j < rem@.len() ==> rem@[j].0 == gid,
                forall|r: RangeId|
                    self.graph_leases.dom_spec().contains((gid, r)) ==> rem@.contains((gid, r)),
                forall|j: int|
                    0 <= j < ri ==> !self.graph_leases.dom_spec().contains(#[trigger] rem@[j]),
            decreases rem@.len() - ri,
        {
            let k = rem[ri];
            let _ = self.graph_leases.remove(&k);
            ri = ri + 1;
        }
        proof {
            assert forall|r: RangeId| !self.graph_leases.dom_spec().contains((gid, r)) by {
                if self.graph_leases.dom_spec().contains((gid, r)) {
                    assert(rem@.contains((gid, r)));
                    let j = choose|j: int| 0 <= j < rem@.len() && rem@[j] == (gid, r);
                    assert(!self.graph_leases.dom_spec().contains(rem@[j]));
                }
            };
            // Because `gid` is `Dropped` and `observed`, neither `active` nor `stream_queue`
            // can reference `gid`, so removing it from `graphs` preserves all invariants.
            assert forall|b: BucketId, g: Generation|
                self.active.dom_spec().contains((b, g))
                implies self.active.map_view()[(b, g)] != gid by {
                let ag = self.active.map_view()[(b, g)];
                assert(self.graphs.map_view()[ag].state == GraphState::Live);
            };
            assert forall|q: int|
                0 <= q < self.stream_queue@.len()
                implies self.stream_queue@[q].graph != gid by {
                let it = self.stream_queue@[q];
                if it.graph == gid {
                    if it.kind == StreamItemKind::Replay {
                        assert(self.graphs.map_view()[gid].state == GraphState::Live
                            || (self.graphs.map_view()[gid].state == GraphState::Dropped
                                && !self.graphs.map_view()[gid].observed));
                    } else {
                        assert(self.graphs.map_view()[gid].state == GraphState::Dropped
                            && !self.graphs.map_view()[gid].observed);
                    }
                }
            };
        }
        let _ = self.graphs.remove(&gid);
        Ok(())
    }

    // ---- Dual-generation bucket selection & hot-first / lazy-cold transitions ----

    /// Generation a step of `bucket` stamped with optional kernel generation `stamp` computes at.
    pub fn computes_at(&self, bucket: BucketId, stamp: Option<Generation>) -> (res: Generation)
        requires
            self.inv(),
        ensures
            res == self.spec_computes_at(bucket, stamp),
    {
        let mut top = self.serving;
        match self.phase {
            Phase::Preparing => {
                if let Some(next) = self.next_gen {
                    if matches!(self.roles.get(&bucket), Some(BucketRole::Switched)) {
                        top = next;
                    }
                }
            }
            Phase::Trial => {
                if let Some(kept) = self.kept_gen {
                    if matches!(
                        self.roles.get(&bucket),
                        Some(BucketRole::Pending | BucketRole::Held)
                    ) {
                        top = kept;
                    }
                }
            }
            Phase::Steady => {}
        }
        match stamp {
            Some(s) => if s < top { s } else { top },
            None => top,
        }
    }

    /// Spec postcondition for [`Self::served_gen`].
    pub open(in crate::graph_lease) spec fn spec_served_gen_ok(
        &self,
        bucket: BucketId,
        top: Generation,
        res: Option<Generation>,
    ) -> bool {
        match res {
            Some(g) => {
                &&& g <= top
                &&& self.active.dom_spec().contains((bucket, g))
                &&& forall|g2: Generation|
                    self.active.dom_spec().contains((bucket, g2)) && g2 <= top ==> g2 <= g
            }
            None => forall|g2: Generation|
                !(self.active.dom_spec().contains((bucket, g2)) && g2 <= top),
        }
    }

    /// Newest active generation at or below `top` holding a graph for `bucket`.
    pub fn served_gen(&self, bucket: BucketId, top: Generation) -> (res: Option<Generation>)
        requires
            self.inv(),
        ensures
            self.spec_served_gen_ok(bucket, top, res),
    {
        let mut best: Option<Generation> = None;
        let n = self.active.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                n == self.active.keys_spec().len(),
                0 <= i <= n,
                match best {
                    Some(g) => {
                        &&& g <= top
                        &&& self.active.dom_spec().contains((bucket, g))
                        &&& forall|j: int|
                            0 <= j < i
                                && self.active.keys_spec()[j].0 == bucket
                                && self.active.keys_spec()[j].1 <= top
                                ==> self.active.keys_spec()[j].1 <= g
                    }
                    None => forall|j: int|
                        0 <= j < i ==> !(self.active.keys_spec()[j].0 == bucket
                            && self.active.keys_spec()[j].1 <= top),
                },
            decreases n - i,
        {
            let entry = *self.active.key_at(i);
            if entry.0 == bucket && entry.1 <= top {
                let replace = match best {
                    Some(cur) => entry.1 > cur,
                    None => true,
                };
                if replace {
                    proof {
                        assert(self.active.keys_spec().contains((bucket, entry.1)));
                    }
                    best = Some(entry.1);
                }
            }
            i = i + 1;
        }
        proof {
            match best {
                Some(g) => {
                    assert forall|g2: Generation|
                        self.active.dom_spec().contains((bucket, g2)) && g2 <= top implies g2 <= g by {
                        let idx = choose|j: int|
                            0 <= j < self.active.keys_spec().len()
                                && self.active.keys_spec()[j] == (bucket, g2);
                        assert(self.active.keys_spec()[idx].1 <= g);
                    };
                }
                None => {
                    assert forall|g2: Generation|
                        !(self.active.dom_spec().contains((bucket, g2)) && g2 <= top) by {
                        if self.active.dom_spec().contains((bucket, g2)) && g2 <= top {
                            let idx = choose|j: int|
                                0 <= j < self.active.keys_spec().len()
                                    && self.active.keys_spec()[j] == (bucket, g2);
                            assert(!(self.active.keys_spec()[idx].0 == bucket
                                && self.active.keys_spec()[idx].1 <= top));
                        }
                    };
                }
            }
        }
        best
    }

    /// Spec postcondition for [`Self::chosen`] (`UnexaminedNeverServedAsTrial`).
    pub open(in crate::graph_lease) spec fn spec_chosen_ok(
        &self,
        bucket: BucketId,
        stamp: Option<Generation>,
        res: Option<Generation>,
    ) -> bool {
        &&& match res {
            Some(g) => g <= self.spec_computes_at(bucket, stamp)
                && self.active.dom_spec().contains((bucket, g)),
            None => true,
        }
        &&& (self.phase == Phase::Trial
            && self.spec_computes_at(bucket, stamp) == self.serving
            && self.spec_role_is(bucket, BucketRole::Unexamined)) ==> match res {
            Some(g) => g == self.serving,
            None => true,
        }
    }

    /// Generation whose graph a step of `bucket` stamped with `stamp` replays, or `None` if an
    /// on-demand capture is needed first.
    ///
    /// Proves `UnexaminedNeverServedAsTrial`: during `Trial`, when `computes_at == serving` and
    /// `bucket` is in `unexamined`, only a graph freshly captured for `serving` is eligible — the
    /// unexamined `kept` graph is never served as if it belonged to `serving`.
    pub fn chosen(&self, bucket: BucketId, stamp: Option<Generation>) -> (res: Option<Generation>)
        requires
            self.inv(),
        ensures
            self.spec_chosen_ok(bucket, stamp, res),
    {
        let top = self.computes_at(bucket, stamp);
        // Guard (`UnexaminedUsedAsTrial`): an unexamined cold bucket captured under `kept` after
        // Prepare began must not be served as a valid graph of the trial generation.
        if matches!(self.phase, Phase::Trial)
            && top == self.serving
            && matches!(self.roles.get(&bucket), Some(BucketRole::Unexamined))
        {
            return if self.active.contains_key(&(bucket, top)) {
                Some(top)
            } else {
                None
            };
        }
        self.served_gen(bucket, top)
    }

    /// Returns the generation that must be captured on demand before `bucket` can replay under
    /// `stamp`, or `None` when a valid graph is already installed.
    pub fn needs_capture(&self, bucket: BucketId, stamp: Option<Generation>) -> (res: Option<Generation>)
        requires
            self.inv(),
        ensures
            match res {
                Some(g) => g == self.spec_computes_at(bucket, stamp),
                None => true,
            },
    {
        if self.chosen(bucket, stamp).is_some() {
            None
        } else {
            Some(self.computes_at(bucket, stamp))
        }
    }

    /// Enqueues a replay of whichever graph [`Self::chosen`] selects for `(bucket, stamp)`.
    pub(crate) fn launch_bucket(
        &mut self,
        bucket: BucketId,
        stamp: Option<Generation>,
    ) -> (res: Result<GraphId, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        let Some(g) = self.chosen(bucket, stamp) else {
            return Err(LifecycleError::GraphNotLive);
        };
        let Some(&gid) = self.active.get(&(bucket, g)) else {
            return Err(LifecycleError::GraphNotLive);
        };
        self.launch_graph(gid)?;
        Ok(gid)
    }

    /// Begins preparing generation `next` over `buckets`.
    pub(crate) fn prepare(&mut self, next: Generation, buckets: &[BucketId]) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (
                final(self).phase == Phase::Preparing
                    && final(self).next_gen == Some(next)
                    && next != old(self).serving
            ),
    {
        if !matches!(self.phase, Phase::Steady) {
            return Err(LifecycleError::UpdateInFlight);
        }
        if self.serving == next {
            return Err(LifecycleError::SameGeneration);
        }
        self.phase = Phase::Preparing;
        self.next_gen = Some(next);
        self.kept_gen = None;
        let mut i: usize = 0;
        while i < buckets.len()
            invariant
                self.inv(),
                self.phase == Phase::Preparing,
                self.next_gen == Some(next),
                self.serving == old(self).serving,
                next != old(self).serving,
                0 <= i <= buckets@.len(),
            decreases buckets@.len() - i,
        {
            let b = buckets[i];
            let _ = self.roles.insert(b, BucketRole::Pending);
            i = i + 1;
        }
        Ok(())
    }

    /// Begins preparing a shape-replacing generation `next` with zero examined buckets on these
    /// graphs.
    pub(crate) fn prepare_shape(&mut self, next: Generation) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (
                final(self).phase == Phase::Preparing
                    && final(self).next_gen == Some(next)
                    && next != old(self).serving
            ),
    {
        self.prepare(next, &[])
    }

    /// Installs a background capture result for `(bucket, number)` (`has_graph == false` marks
    /// an examined bucket that keeps its existing graph). Idempotent if already installed on
    /// demand (`IdempotentInstall`).
    pub(crate) fn install_background(
        &mut self,
        bucket: BucketId,
        number: Generation,
        has_graph: bool,
        ranges: &[RangeId],
    ) -> (res: Result<InstallOutcome, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        let serving = self.serving;
        let already = self.active.contains_key(&(bucket, number));
        match self.phase {
            Phase::Preparing => {
                if self.next_gen != Some(number) {
                    return Err(LifecycleError::WrongGeneration);
                }
                if !matches!(self.roles.get(&bucket), Some(BucketRole::Pending)) {
                    if already {
                        return Ok(InstallOutcome::AlreadyInstalled);
                    }
                    return Err(LifecycleError::BucketNotPending);
                }
            }
            Phase::Trial => {
                if serving != number {
                    return Err(LifecycleError::WrongGeneration);
                }
                if !matches!(self.roles.get(&bucket), Some(BucketRole::Pending)) {
                    if already {
                        return Ok(InstallOutcome::AlreadyInstalled);
                    }
                    return Err(LifecycleError::BucketNotPending);
                }
            }
            Phase::Steady => {
                if serving != number {
                    return Err(LifecycleError::WrongGeneration);
                }
                if !has_graph {
                    return Err(LifecycleError::WarmupMissingGraph);
                }
                if already {
                    return Ok(InstallOutcome::AlreadyInstalled);
                }
            }
        }

        // Validate and create graph handle before consuming `Pending` so a refused range leaves
        // state completely unchanged.
        let gid = if has_graph && !already {
            Some(self.create_live_graph(ranges)?)
        } else {
            None
        };
        if !matches!(self.phase, Phase::Steady) {
            let _ = self.roles.insert(bucket, BucketRole::Held);
        }
        if let Some(id) = gid {
            let _ = self.active.insert((bucket, number), id);
        }
        Ok(InstallOutcome::Installed(gid))
    }

    /// Installs a cold bucket captured on demand for `number` (`Steady`, `Preparing`, or `Trial`).
    /// Idempotent if `(bucket, number)` is already installed (`IdempotentInstall`).
    pub(crate) fn install_on_demand(
        &mut self,
        bucket: BucketId,
        number: Generation,
        ranges: &[RangeId],
    ) -> (res: Result<InstallOutcome, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        if self.active.contains_key(&(bucket, number)) {
            return Ok(InstallOutcome::AlreadyInstalled);
        }
        let serving = self.serving;
        let allowed = match self.phase {
            Phase::Steady => serving == number,
            Phase::Preparing => serving == number || self.next_gen == Some(number),
            Phase::Trial => serving == number || self.kept_gen == Some(number),
        };
        if !allowed {
            return Err(LifecycleError::WrongGeneration);
        }
        let gid = self.create_live_graph(ranges)?;
        match self.phase {
            Phase::Steady => {}
            Phase::Preparing => {
                if serving == number {
                    // Buckets already in `roles` are either examined (`Pending`/`Held`/`Switched`)
                    // or already `Unexamined`; only absent cold buckets enter `Unexamined`.
                    if !self.roles.contains_key(&bucket) {
                        let _ = self.roles.insert(bucket, BucketRole::Unexamined);
                    }
                } else if matches!(self.roles.get(&bucket), Some(BucketRole::Pending)) {
                    let _ = self.roles.insert(bucket, BucketRole::Held);
                }
            }
            Phase::Trial => {
                if serving == number {
                    let _ = self.roles.remove(&bucket);
                }
            }
        }
        let _ = self.active.insert((bucket, number), gid);
        Ok(InstallOutcome::Installed(Some(gid)))
    }

    /// Creates a fresh `Live` graph retargeted from live graph `src_gid`, inheriting every
    /// addressed range and live range lease (`RetargetLeaseInherited`).
    pub(crate) fn retarget_graph(&mut self, src_gid: GraphId) -> (res: Result<GraphId, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).serving == old(self).serving,
            final(self).phase == old(self).phase,
            final(self).next_gen == old(self).next_gen,
            final(self).kept_gen == old(self).kept_gen,
            final(self).roles == old(self).roles,
            final(self).active == old(self).active,
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            match res {
                Ok(dst_gid) => {
                    &&& dst_gid == old(self).next_graph_id
                    &&& !old(self).graphs.dom_spec().contains(dst_gid)
                    &&& final(self).graphs.dom_spec().contains(dst_gid)
                    &&& final(self).graphs.map_view()[dst_gid].state == GraphState::Live
                    &&& forall|k: (BucketId, Generation)|
                        final(self).active.dom_spec().contains(k)
                            ==> final(self).active.map_view()[k] != dst_gid
                    &&& forall|r: RangeId|
                        old(self).graph_names.dom_spec().contains((src_gid, r)) ==> (
                            final(self).graph_names.dom_spec().contains((dst_gid, r))
                                && final(self).graph_leases.dom_spec().contains((dst_gid, r))
                        )
                    &&& forall|r: RangeId|
                        final(self).graph_names.dom_spec().contains((dst_gid, r))
                            ==> final(self).graph_leases.dom_spec().contains((dst_gid, r))
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        let Some(src_rec) = self.graphs.get(&src_gid) else {
            return Err(LifecycleError::SourceGraphMissing);
        };
        if !matches!(src_rec.state, GraphState::Live) {
            return Err(LifecycleError::GraphNotLive);
        }
        if self.next_graph_id == u64::MAX {
            return Err(LifecycleError::Overflow);
        }

        // Collect all `(range, epoch)` pairs addressed by `src_gid`.
        let mut inherited: Vec<(RangeId, u64)> = Vec::new();
        let n = self.graph_names.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                n == self.graph_names.keys_spec().len(),
                0 <= i <= n,
                self.graphs.dom_spec().contains(src_gid),
                self.graphs.map_view()[src_gid].state == GraphState::Live,
                forall|j: int|
                    0 <= j < inherited@.len() ==> {
                        let pair = #[trigger] inherited@[j];
                        &&& self.graph_names.dom_spec().contains((src_gid, pair.0))
                        &&& self.graph_names.map_view()[(src_gid, pair.0)] == pair.1
                        &&& self.ranges.dom_spec().contains(pair.0)
                        &&& self.ranges.map_view()[pair.0].mapped
                        &&& self.ranges.map_view()[pair.0].epoch == pair.1
                    },
                forall|idx: int|
                    0 <= idx < i && (#[trigger] self.graph_names.keys_spec()[idx]).0 == src_gid ==> {
                        let r = self.graph_names.keys_spec()[idx].1;
                        inherited@.contains((r, self.graph_names.map_view()[(src_gid, r)]))
                    },
            decreases n - i,
        {
            let k = *self.graph_names.key_at(i);
            if k.0 == src_gid {
                let ep = *self.graph_names.val_at(i);
                let ghost prev = inherited@;
                proof {
                    self.graph_names.lemma_map_view_at(i as int);
                    assert(self.graph_leases.dom_spec().contains((src_gid, k.1)));
                }
                inherited.push((k.1, ep));
                proof {
                    assert forall|idx: int|
                        0 <= idx < i && (#[trigger] self.graph_names.keys_spec()[idx]).0 == src_gid
                        implies inherited@.contains((
                            self.graph_names.keys_spec()[idx].1,
                            self.graph_names.map_view()[(src_gid, self.graph_names.keys_spec()[idx].1)],
                        )) by {
                        let r = self.graph_names.keys_spec()[idx].1;
                        let target = (r, self.graph_names.map_view()[(src_gid, r)]);
                        assert(prev.contains(target));
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == target;
                        assert(inherited@[m] == target);
                    };
                    assert(inherited@[prev.len() as int] == (k.1, ep));
                }
            }
            i = i + 1;
        }
        proof {
            assert forall|r: RangeId|
                old(self).graph_names.dom_spec().contains((src_gid, r)) implies
                inherited@.contains((r, old(self).graph_names.map_view()[(src_gid, r)])) by {
                let idx = choose|idx: int|
                    0 <= idx < self.graph_names.keys_spec().len()
                        && self.graph_names.keys_spec()[idx] == (src_gid, r);
                assert(self.graph_names.keys_spec()[idx].0 == src_gid);
                assert(self.graph_names.keys_spec()[idx].1 == r);
            }
        }

        let dst_gid = self.next_graph_id;
        proof {
            assert forall|k: (BucketId, Generation)|
                self.active.dom_spec().contains(k) implies self.active.map_view()[k] != dst_gid by {
                let (b, g) = k;
                assert(self.active.dom_spec().contains((b, g)));
                let existing = self.active.map_view()[(b, g)];
                assert(self.graphs.dom_spec().contains(existing));
                assert(existing < self.next_graph_id);
            };
        }
        self.next_graph_id = self.next_graph_id + 1;
        let _ = self.graphs.insert(
            dst_gid,
            GraphRecord {
                state: GraphState::Live,
                launched: false,
                observed: false,
            },
        );
        let mut j: usize = 0;
        while j < inherited.len()
            invariant
                self.inv(),
                self.serving == old(self).serving,
                self.phase == old(self).phase,
                self.next_gen == old(self).next_gen,
                self.kept_gen == old(self).kept_gen,
                self.roles == old(self).roles,
                self.active == old(self).active,
                self.ranges == old(self).ranges,
                dst_gid == old(self).next_graph_id,
                !old(self).graphs.dom_spec().contains(dst_gid),
                self.graphs.dom_spec().contains(dst_gid),
                self.graphs.map_view()[dst_gid].state == GraphState::Live,
                forall|k: (BucketId, Generation)|
                    self.active.dom_spec().contains(k) ==> self.active.map_view()[k] != dst_gid,
                0 <= j <= inherited@.len(),
                forall|m: int|
                    0 <= m < inherited@.len() ==> {
                        let pair = #[trigger] inherited@[m];
                        &&& self.ranges.dom_spec().contains(pair.0)
                        &&& self.ranges.map_view()[pair.0].mapped
                        &&& self.ranges.map_view()[pair.0].epoch == pair.1
                    },
                forall|m: int|
                    0 <= m < j ==> {
                        let pair = #[trigger] inherited@[m];
                        &&& self.graph_names.dom_spec().contains((dst_gid, pair.0))
                        &&& self.graph_leases.dom_spec().contains((dst_gid, pair.0))
                    },
                forall|r: RangeId|
                    old(self).graph_names.dom_spec().contains((src_gid, r)) ==>
                        inherited@.contains((r, old(self).graph_names.map_view()[(src_gid, r)])),
            decreases inherited@.len() - j,
        {
            let (r, ep) = inherited[j];
            let _ = self.graph_names.insert((dst_gid, r), ep);
            // Guard (`RetargetDropsLease`): retargeted graph MUST inherit every lease from source.
            let _ = self.graph_leases.insert((dst_gid, r), true);
            j = j + 1;
        }
        proof {
            assert forall|r: RangeId|
                old(self).graph_names.dom_spec().contains((src_gid, r)) implies (
                    self.graph_names.dom_spec().contains((dst_gid, r))
                        && self.graph_leases.dom_spec().contains((dst_gid, r))
                ) by {
                let ep = old(self).graph_names.map_view()[(src_gid, r)];
                assert(inherited@.contains((r, ep)));
                let m = choose|m: int| 0 <= m < inherited@.len() && inherited@[m] == (r, ep);
                assert(inherited@[m].0 == r);
            }
        }
        Ok(dst_gid)
    }

    /// Creates an in-place retargeted graph for `(bucket, next)` inheriting every addressed range
    /// and live range lease of `bucket`'s currently served graph (`RetargetLeaseInherited`).
    pub(crate) fn retarget(&mut self, bucket: BucketId, next: Generation) -> (res: Result<GraphId, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            match res {
                Ok(dst_gid) => {
                    &&& final(self).active.dom_spec().contains((bucket, next))
                    &&& final(self).active.map_view()[(bucket, next)] == dst_gid
                    &&& final(self).graphs.dom_spec().contains(dst_gid)
                    &&& final(self).graphs.map_view()[dst_gid].state == GraphState::Live
                    &&& forall|r: RangeId|
                        final(self).graph_names.dom_spec().contains((dst_gid, r))
                            ==> final(self).graph_leases.dom_spec().contains((dst_gid, r))
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if !matches!(self.phase, Phase::Preparing) || self.next_gen != Some(next) {
            return Err(LifecycleError::NotPreparing);
        }
        if self.active.contains_key(&(bucket, next)) {
            return Err(LifecycleError::BucketNotPending);
        }
        if !matches!(self.roles.get(&bucket), Some(BucketRole::Pending)) {
            return Err(LifecycleError::BucketNotPending);
        }
        let Some(src_gen) = self.served_gen(bucket, self.serving) else {
            return Err(LifecycleError::SourceGraphMissing);
        };
        let Some(&src_gid) = self.active.get(&(bucket, src_gen)) else {
            return Err(LifecycleError::SourceGraphMissing);
        };
        let dst_gid = self.retarget_graph(src_gid)?;
        let _ = self.roles.insert(bucket, BucketRole::Held);
        let _ = self.active.insert((bucket, next), dst_gid);
        Ok(dst_gid)
    }

    /// Switches `buckets` to `number` ahead of the remaining buckets (during `Preparing`) or
    /// releases them from `Held` (during `Trial`). Refuses if any target bucket is still `Pending`.
    pub(crate) fn switch_buckets(
        &mut self,
        number: Generation,
        buckets: &[BucketId],
    ) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
    {
        match self.phase {
            Phase::Preparing => {
                if self.next_gen != Some(number) {
                    return Err(LifecycleError::WrongGeneration);
                }
                // Check all buckets before mutating so an error leaves state untouched.
                let mut ci: usize = 0;
                while ci < buckets.len()
                    invariant
                        self.inv(),
                        0 <= ci <= buckets@.len(),
                        forall|j: int|
                            0 <= j < ci ==> !self.spec_role_is(buckets@[j], BucketRole::Pending),
                    decreases buckets@.len() - ci,
                {
                    let b = buckets[ci];
                    if matches!(self.roles.get(&b), Some(BucketRole::Pending)) {
                        return Err(LifecycleError::BucketPending);
                    }
                    ci = ci + 1;
                }
                let mut i: usize = 0;
                while i < buckets.len()
                    invariant
                        self.inv(),
                        self.phase == Phase::Preparing,
                        0 <= i <= buckets@.len(),
                        forall|j: int|
                            0 <= j < buckets@.len()
                                ==> !self.spec_role_is(buckets@[j], BucketRole::Pending),
                    decreases buckets@.len() - i,
                {
                    let b = buckets[i];
                    if matches!(self.roles.get(&b), Some(BucketRole::Held)) {
                        let _ = self.roles.insert(b, BucketRole::Switched);
                    }
                    i = i + 1;
                }
                Ok(())
            }
            Phase::Trial => {
                if self.serving != number {
                    return Err(LifecycleError::WrongGeneration);
                }
                let mut ci: usize = 0;
                while ci < buckets.len()
                    invariant
                        self.inv(),
                        0 <= ci <= buckets@.len(),
                        forall|j: int|
                            0 <= j < ci ==> !self.spec_role_is(buckets@[j], BucketRole::Pending),
                    decreases buckets@.len() - ci,
                {
                    let b = buckets[ci];
                    if matches!(self.roles.get(&b), Some(BucketRole::Pending)) {
                        return Err(LifecycleError::BucketPending);
                    }
                    ci = ci + 1;
                }
                let mut i: usize = 0;
                while i < buckets.len()
                    invariant
                        self.inv(),
                        self.phase == Phase::Trial,
                        0 <= i <= buckets@.len(),
                        forall|j: int|
                            0 <= j < buckets@.len()
                                ==> !self.spec_role_is(buckets@[j], BucketRole::Pending),
                    decreases buckets@.len() - i,
                {
                    let b = buckets[i];
                    if matches!(self.roles.get(&b), Some(BucketRole::Held)) {
                        let _ = self.roles.remove(&b);
                    }
                    i = i + 1;
                }
                Ok(())
            }
            Phase::Steady => Err(LifecycleError::NotInFlight),
        }
    }

    /// Switches to the prepared generation `number` whole, entering `Trial` while retaining
    /// `kept` and all `kept` graphs (`ReleaseAtSwitch` protection: no `kept` graph is dropped).
    pub(crate) fn switch(&mut self, number: Generation) -> (res: Result<(), LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (
                final(self).phase == Phase::Trial
                    && final(self).serving == number
                    && final(self).kept_gen == Some(old(self).serving)
                    && final(self).active == old(self).active
                    && final(self).graphs == old(self).graphs
            ),
    {
        if !matches!(self.phase, Phase::Preparing) || self.next_gen != Some(number) {
            return Err(LifecycleError::NotPreparing);
        }
        // Buckets switched ahead during `Preparing` now serve `number` (`serving` in `Trial`),
        // so only `Switched` entries leave `roles`; `Pending`, `Held`, and `Unexamined` remain.
        let mut clear_switched: Vec<BucketId> = Vec::new();
        let n = self.roles.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                self.phase == Phase::Preparing,
                n == self.roles.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < i && self.roles.vals_spec()[j] == BucketRole::Switched
                        ==> clear_switched@.contains(#[trigger] self.roles.keys_spec()[j]),
            decreases n - i,
        {
            let b = *self.roles.key_at(i);
            let r = *self.roles.val_at(i);
            let ghost prev = clear_switched@;
            if matches!(r, BucketRole::Switched) {
                clear_switched.push(b);
                proof {
                    assert forall|j: int|
                        0 <= j < i && self.roles.vals_spec()[j] == BucketRole::Switched
                        implies clear_switched@.contains(#[trigger] self.roles.keys_spec()[j]) by {
                        let x = self.roles.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(clear_switched@[m] == x);
                    };
                    assert(clear_switched@[prev.len() as int] == b);
                }
            }
            i = i + 1;
        }
        let mut ri: usize = 0;
        while ri < clear_switched.len()
            invariant
                self.inv(),
                self.phase == Phase::Preparing,
                self.serving == old(self).serving,
                self.active == old(self).active,
                self.graphs == old(self).graphs,
                self.outputs == old(self).outputs,
                old(self).roles.wf(),
                0 <= ri <= clear_switched@.len(),
                forall|j: int|
                    0 <= j < ri ==> !self.roles.dom_spec().contains(#[trigger] clear_switched@[j]),
                forall|b: BucketId|
                    #![trigger self.roles.dom_spec().contains(b)]
                    self.roles.dom_spec().contains(b) ==> (
                        old(self).roles.dom_spec().contains(b)
                            && self.roles.map_view()[b] == old(self).roles.map_view()[b]
                    ),
                forall|j: int|
                    0 <= j < old(self).roles.keys_spec().len()
                        && old(self).roles.vals_spec()[j] == BucketRole::Switched
                        ==> clear_switched@.contains(#[trigger] old(self).roles.keys_spec()[j]),
            decreases clear_switched@.len() - ri,
        {
            let b = clear_switched[ri];
            let ghost prev_roles = self.roles;
            let _ = self.roles.remove(&b);
            proof {
                assert forall|b2: BucketId|
                    #![trigger self.roles.dom_spec().contains(b2)]
                    self.roles.dom_spec().contains(b2) implies (
                        old(self).roles.dom_spec().contains(b2)
                            && self.roles.map_view()[b2] == old(self).roles.map_view()[b2]
                    ) by {
                    assert(b2 != b);
                    assert(prev_roles.dom_spec().contains(b2));
                    assert(self.roles.map_view()[b2] == prev_roles.map_view()[b2]);
                };
            }
            ri = ri + 1;
        }
        proof {
            assert forall|b: BucketId|
                self.roles.dom_spec().contains(b)
                implies self.roles.map_view()[b] != BucketRole::Switched by {
                if self.roles.map_view()[b] == BucketRole::Switched {
                    let idx = choose|j: int|
                        0 <= j < old(self).roles.keys_spec().len()
                            && old(self).roles.keys_spec()[j] == b;
                    old(self).roles.lemma_map_view_at(idx);
                    assert(old(self).roles.vals_spec()[idx] == BucketRole::Switched);
                    assert(clear_switched@.contains(b));
                    let rj = choose|j: int|
                        0 <= j < clear_switched@.len() && clear_switched@[j] == b;
                    assert(!self.roles.dom_spec().contains(clear_switched@[rj]));
                }
            };
        }
        let kept = self.serving;
        self.serving = number;
        self.phase = Phase::Trial;
        self.next_gen = None;
        self.kept_gen = Some(kept);
        Ok(())
    }

    /// Whether any bucket currently has role [`BucketRole::Pending`].
    fn has_pending(&self) -> (res: bool)
        requires
            self.roles.wf(),
        ensures
            res <==> self.spec_has_pending(),
    {
        let n = self.roles.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.roles.wf(),
                n == self.roles.keys_spec().len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < i ==> self.roles.vals_spec()[j] != BucketRole::Pending,
            decreases n - i,
        {
            if matches!(*self.roles.val_at(i), BucketRole::Pending) {
                proof {
                    self.roles.lemma_map_view_at(i as int);
                    let b = self.roles.keys_spec()[i as int];
                    assert(self.roles.dom_spec().contains(b));
                    assert(self.roles.map_view()[b] == BucketRole::Pending);
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            assert forall|b: BucketId|
                !(self.roles.dom_spec().contains(b)
                    && self.roles.map_view()[b] == BucketRole::Pending) by {
                if self.roles.dom_spec().contains(b)
                    && self.roles.map_view()[b] == BucketRole::Pending
                {
                    let idx = choose|j: int|
                        0 <= j < self.roles.keys_spec().len() && self.roles.keys_spec()[j] == b;
                    self.roles.lemma_map_view_at(idx);
                    assert(self.roles.vals_spec()[idx] != BucketRole::Pending);
                }
            };
        }
        false
    }

    /// Commits the trial of generation `number`.
    ///
    /// Proves:
    /// - `PendingEmptyBeforeCommit`: refuses if any bucket is still `Pending`;
    /// - `UnexaminedEvictedOnCommit`: evicts every `(bucket, g)` where `bucket` has role
    ///   `Unexamined` and `g != number`, as well as every graph superseded by a newer generation
    ///   for the same bucket.
    pub(crate) fn commit(&mut self, number: Generation) -> (res: Result<CommitPlan, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (
                old(self).phase == Phase::Trial
                    && old(self).serving == number
                    && !old(self).spec_has_pending()
                    && final(self).phase == Phase::Steady
                    && final(self).serving == number
                    && forall|b: BucketId, g: Generation|
                        old(self).spec_role_is(b, BucketRole::Unexamined) && g != number
                            ==> !final(self).active.dom_spec().contains((b, g))
            ),
    {
        if !matches!(self.phase, Phase::Trial) || self.serving != number {
            return Err(LifecycleError::NotTrial);
        }
        // Guard (`PendingEmptyBeforeCommit`): all examined buckets must be installed before commit.
        if self.has_pending() {
            return Err(LifecycleError::PendingNotEmpty);
        }

        // Precompute the highest active generation per bucket in O(|active|) so supersession
        // checks avoid an O(|active|^2) nested scan.
        let mut max_gen: DenseMap<BucketId, Generation> = DenseMap::new();
        let n = self.active.len();
        let mut mi: usize = 0;
        while mi < n
            invariant
                self.inv(),
                max_gen.wf(),
                n == self.active.keys_spec().len(),
                0 <= mi <= n,
            decreases n - mi,
        {
            let k = *self.active.key_at(mi);
            let update = match max_gen.get(&k.0) {
                Some(&cur) => k.1 > cur,
                None => true,
            };
            if update {
                let _ = max_gen.insert(k.0, k.1);
            }
            mi = mi + 1;
        }

        // Collect all keys to evict: superseded older graphs AND unexamined older-gen graphs.
        let mut evict: Vec<(BucketId, Generation)> = Vec::new();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                max_gen.wf(),
                self.phase == Phase::Trial,
                self.serving == number,
                n == self.active.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < i ==> {
                        let k = #[trigger] self.active.keys_spec()[j];
                        (self.spec_role_is(k.0, BucketRole::Unexamined) && k.1 != number)
                            ==> evict@.contains(k)
                    },
            decreases n - i,
        {
            let k = *self.active.key_at(i);
            let superseded = match max_gen.get(&k.0) {
                Some(&newest) => newest > k.1,
                None => false,
            };
            // Guard (`UnexaminedLeakedAtCommit`): evict unexamined cold buckets of older gens.
            let stale_unexamined =
                matches!(self.roles.get(&k.0), Some(BucketRole::Unexamined)) && k.1 != number;
            let ghost prev_ev = evict@;
            if superseded || stale_unexamined {
                evict.push(k);
                proof {
                    assert forall|j: int| 0 <= j < i implies {
                        let key = #[trigger] self.active.keys_spec()[j];
                        (self.spec_role_is(key.0, BucketRole::Unexamined) && key.1 != number)
                            ==> evict@.contains(key)
                    } by {
                        let key = self.active.keys_spec()[j];
                        if self.spec_role_is(key.0, BucketRole::Unexamined) && key.1 != number {
                            let m = choose|m: int| 0 <= m < prev_ev.len() && prev_ev[m] == key;
                            assert(evict@[m] == key);
                        }
                    };
                    assert(evict@[prev_ev.len() as int] == k);
                }
            }
            i = i + 1;
        }

        // Remove each evicted key from `active` and transition its `GraphId` to `Dropped`.
        let mut ei: usize = 0;
        while ei < evict.len()
            invariant
                self.inv(),
                self.ranges == old(self).ranges,
                self.outputs == old(self).outputs,
                self.phase == Phase::Trial,
                self.serving == number,
                self.roles == old(self).roles,
                0 <= ei <= evict@.len(),
                forall|j: int|
                    0 <= j < ei ==> !self.active.dom_spec().contains(evict@[j]),
                forall|k: (BucketId, Generation)|
                    self.active.dom_spec().contains(k) ==> old(self).active.dom_spec().contains(k),
                forall|j: int|
                    0 <= j < old(self).active.keys_spec().len() ==> {
                        let k = #[trigger] old(self).active.keys_spec()[j];
                        (old(self).spec_role_is(k.0, BucketRole::Unexamined) && k.1 != number)
                            ==> evict@.contains(k)
                    },
            decreases evict@.len() - ei,
        {
            let k = evict[ei];
            if let Some(gid) = self.active.remove(&k) {
                proof {
                    assert forall|other: (BucketId, Generation)|
                        self.active.dom_spec().contains(other)
                        implies self.active.map_view()[other] != gid by {
                        assert(other != k);
                    };
                }
                let _ = self.drop_graph_inner(gid);
            }
            ei = ei + 1;
        }

        proof {
            assert forall|b: BucketId, g: Generation|
                old(self).spec_role_is(b, BucketRole::Unexamined) && g != number
                implies !self.active.dom_spec().contains((b, g)) by {
                if self.active.dom_spec().contains((b, g)) {
                    assert(old(self).active.dom_spec().contains((b, g)));
                    let idx = choose|j: int|
                        0 <= j < old(self).active.keys_spec().len()
                            && old(self).active.keys_spec()[j] == (b, g);
                    assert(evict@.contains((b, g)));
                    let ej = choose|j: int| 0 <= j < evict@.len() && evict@[j] == (b, g);
                    assert(!self.active.dom_spec().contains(evict@[ej]));
                }
            };
        }

        self.phase = Phase::Steady;
        self.next_gen = None;
        self.kept_gen = None;
        self.roles.clear();
        Ok(CommitPlan { evict })
    }

    /// Rolls back generation `number` (either `Preparing { next == number }` or
    /// `Trial { serving == number }`).
    ///
    /// Proves `UnexaminedPreservedOnRollback`: every graph of `kept` (including cold buckets
    /// captured on-demand into `unexamined`) remains intact and `Live` in `active`.
    pub(crate) fn rollback(&mut self, number: Generation) -> (res: Result<RollbackPlan, LifecycleError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ranges == old(self).ranges,
            final(self).outputs == old(self).outputs,
            res.is_ok() ==> (
                final(self).phase == Phase::Steady
                    && (forall|b: BucketId| !final(self).active.dom_spec().contains((b, number)))
                    && (forall|b: BucketId, g: Generation|
                        #[trigger] old(self).active.dom_spec().contains((b, g)) && g != number
                            ==> final(self).active.dom_spec().contains((b, g)))
            ),
    {
        let restored_serving = match self.phase {
            Phase::Preparing => {
                if self.next_gen != Some(number) {
                    return Err(LifecycleError::WrongGeneration);
                }
                self.serving
            }
            Phase::Trial => {
                if self.serving != number {
                    return Err(LifecycleError::WrongGeneration);
                }
                match self.kept_gen {
                    Some(k) => k,
                    None => return Err(LifecycleError::NotTrial),
                }
            }
            Phase::Steady => return Err(LifecycleError::NotInFlight),
        };

        let mut evict: Vec<(BucketId, Generation)> = Vec::new();
        let n = self.active.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                n == self.active.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < i && (#[trigger] self.active.keys_spec()[j]).1 == number
                        ==> evict@.contains(self.active.keys_spec()[j]),
                forall|j: int|
                    0 <= j < evict@.len() ==> evict@[j].1 == number,
            decreases n - i,
        {
            let k = *self.active.key_at(i);
            let ghost prev_ev = evict@;
            if k.1 == number {
                evict.push(k);
                proof {
                    assert forall|j: int|
                        0 <= j < i && (#[trigger] self.active.keys_spec()[j]).1 == number
                        implies evict@.contains(self.active.keys_spec()[j]) by {
                        let key = self.active.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev_ev.len() && prev_ev[m] == key;
                        assert(evict@[m] == key);
                    };
                    assert(evict@[prev_ev.len() as int] == k);
                }
            }
            i = i + 1;
        }

        let mut ei: usize = 0;
        while ei < evict.len()
            invariant
                self.inv(),
                self.ranges == old(self).ranges,
                self.outputs == old(self).outputs,
                0 <= ei <= evict@.len(),
                forall|j: int| 0 <= j < evict@.len() ==> evict@[j].1 == number,
                forall|j: int| 0 <= j < ei ==> !self.active.dom_spec().contains(evict@[j]),
                forall|b: BucketId, g: Generation|
                    old(self).active.dom_spec().contains((b, g)) && g != number
                        ==> self.active.dom_spec().contains((b, g)),
                forall|k: (BucketId, Generation)|
                    self.active.dom_spec().contains(k) ==> old(self).active.dom_spec().contains(k),
                forall|j: int|
                    0 <= j < old(self).active.keys_spec().len()
                        && old(self).active.keys_spec()[j].1 == number
                        ==> evict@.contains(old(self).active.keys_spec()[j]),
            decreases evict@.len() - ei,
        {
            let k = evict[ei];
            if let Some(gid) = self.active.remove(&k) {
                proof {
                    assert forall|other: (BucketId, Generation)|
                        self.active.dom_spec().contains(other)
                        implies self.active.map_view()[other] != gid by {
                        assert(other != k);
                    };
                }
                let _ = self.drop_graph_inner(gid);
            }
            ei = ei + 1;
        }

        proof {
            assert forall|b: BucketId| !self.active.dom_spec().contains((b, number)) by {
                if self.active.dom_spec().contains((b, number)) {
                    assert(old(self).active.dom_spec().contains((b, number)));
                    let idx = choose|j: int|
                        0 <= j < old(self).active.keys_spec().len()
                            && old(self).active.keys_spec()[j] == (b, number);
                    assert(evict@.contains((b, number)));
                    let ej = choose|j: int| 0 <= j < evict@.len() && evict@[j] == (b, number);
                    assert(!self.active.dom_spec().contains(evict@[ej]));
                }
            };
        }

        self.serving = restored_serving;
        self.phase = Phase::Steady;
        self.next_gen = None;
        self.kept_gen = None;
        self.roles.clear();
        Ok(RollbackPlan {
            restored_serving,
            evict,
        })
    }

    /// Pending bucket IDs of the in-flight preparation or trial.
    pub fn pending_buckets(&self) -> (res: Vec<BucketId>)
        requires
            self.inv(),
    {
        let mut out: Vec<BucketId> = Vec::new();
        let n = self.roles.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.roles.wf(),
                n == self.roles.keys_spec().len(),
                0 <= i <= n,
            decreases n - i,
        {
            if matches!(*self.roles.val_at(i), BucketRole::Pending) {
                out.push(*self.roles.key_at(i));
            }
            i = i + 1;
        }
        out
    }

    /// Whether any unexamined cold bucket captured during preparation has not yet been replaced
    /// during `Trial`.
    pub fn has_unexamined(&self) -> (res: bool)
        requires
            self.inv(),
    {
        if !matches!(self.phase, Phase::Trial) {
            return false;
        }
        let n = self.roles.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.roles.wf(),
                n == self.roles.keys_spec().len(),
                0 <= i <= n,
            decreases n - i,
        {
            if matches!(*self.roles.val_at(i), BucketRole::Unexamined) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Behavioral step relation for [`Self::step`] covering every [`LifecycleInput`] variant.
    pub open(in crate::graph_lease) spec fn spec_step_out(
        pre: Self,
        post: Self,
        input: LifecycleInput,
        out: LifecycleOutput,
    ) -> bool {
        match input {
            LifecycleInput::MapRange { range } => match out {
                LifecycleOutput::Ok => !pre.ranges.dom_spec().contains(range)
                    && post.ranges.dom_spec() =~= pre.ranges.dom_spec().insert(range)
                    && post.ranges.map_view() =~= pre.ranges.map_view().insert(
                        range,
                        RangeMapping { mapped: true, epoch: 0, owned: true },
                    ),
                LifecycleOutput::Refused(_) => post.ranges == pre.ranges,
                _ => false,
            },
            LifecycleInput::GiveBackRange { range } => match out {
                LifecycleOutput::Ok => pre.ranges.dom_spec().contains(range)
                    && pre.ranges.map_view()[range].mapped
                    && pre.ranges.map_view()[range].owned
                    && post.ranges.dom_spec() =~= pre.ranges.dom_spec()
                    && post.ranges.map_view() =~= pre.ranges.map_view().insert(
                        range,
                        RangeMapping {
                            mapped: true,
                            epoch: pre.ranges.map_view()[range].epoch,
                            owned: false,
                        },
                    ),
                LifecycleOutput::Refused(_) => post.ranges == pre.ranges,
                _ => false,
            },
            LifecycleInput::ReleaseRange { range } => match out {
                LifecycleOutput::Ok => pre.ranges.dom_spec().contains(range)
                    && pre.ranges.map_view()[range].mapped
                    && !pre.ranges.map_view()[range].owned
                    && (forall|gid: GraphId| !pre.graph_leases.dom_spec().contains((gid, range)))
                    && post.ranges.dom_spec() =~= pre.ranges.dom_spec()
                    && post.ranges.map_view() =~= pre.ranges.map_view().insert(
                        range,
                        RangeMapping {
                            mapped: false,
                            epoch: pre.ranges.map_view()[range].epoch,
                            owned: false,
                        },
                    ),
                LifecycleOutput::Refused(_) => post.ranges == pre.ranges,
                _ => false,
            },
            LifecycleInput::RemapRange { range } => match out {
                LifecycleOutput::Ok => pre.ranges.dom_spec().contains(range)
                    && !pre.ranges.map_view()[range].mapped
                    && pre.ranges.map_view()[range].epoch < u64::MAX
                    && post.ranges.dom_spec() =~= pre.ranges.dom_spec()
                    && post.ranges.map_view() =~= pre.ranges.map_view().insert(
                        range,
                        RangeMapping {
                            mapped: true,
                            epoch: (pre.ranges.map_view()[range].epoch + 1) as u64,
                            owned: true,
                        },
                    ),
                LifecycleOutput::Refused(_) => post.ranges == pre.ranges,
                _ => false,
            },
            LifecycleInput::Prepare { next, .. } | LifecycleInput::PrepareShape { next } => {
                post.ranges == pre.ranges && match out {
                    LifecycleOutput::Ok => post.phase == Phase::Preparing
                        && post.next_gen == Some(next)
                        && next != pre.serving,
                    LifecycleOutput::Refused(_) => true,
                    _ => false,
                }
            }
            LifecycleInput::InstallBackground { .. } | LifecycleInput::InstallOnDemand { .. } => {
                post.ranges == pre.ranges
                    && matches!(out, LifecycleOutput::Installed(_) | LifecycleOutput::Refused(_))
            }
            LifecycleInput::RetargetGraph { source: _ } => post.ranges == pre.ranges && match out {
                LifecycleOutput::Retargeted(dst_gid) => {
                    &&& post.graphs.dom_spec().contains(dst_gid)
                    &&& post.graphs.map_view()[dst_gid].state == GraphState::Live
                    &&& forall|r: RangeId|
                        post.graph_names.dom_spec().contains((dst_gid, r))
                            ==> post.graph_leases.dom_spec().contains((dst_gid, r))
                }
                LifecycleOutput::Refused(_) => post.active == pre.active && post.graphs == pre.graphs,
                _ => false,
            },
            LifecycleInput::Retarget { bucket, next } => post.ranges == pre.ranges && match out {
                LifecycleOutput::Retargeted(dst_gid) => {
                    &&& post.active.dom_spec().contains((bucket, next))
                    &&& post.active.map_view()[(bucket, next)] == dst_gid
                    &&& post.graphs.dom_spec().contains(dst_gid)
                    &&& post.graphs.map_view()[dst_gid].state == GraphState::Live
                    &&& forall|r: RangeId|
                        post.graph_names.dom_spec().contains((dst_gid, r))
                            ==> post.graph_leases.dom_spec().contains((dst_gid, r))
                }
                LifecycleOutput::Refused(_) => post.active == pre.active && post.graphs == pre.graphs,
                _ => false,
            },
            LifecycleInput::SwitchBuckets { .. } => {
                post.ranges == pre.ranges
                    && matches!(out, LifecycleOutput::Ok | LifecycleOutput::Refused(_))
            }
            LifecycleInput::Switch { generation } => post.ranges == pre.ranges && match out {
                LifecycleOutput::Ok => post.phase == Phase::Trial
                    && post.serving == generation
                    && post.kept_gen == Some(pre.serving)
                    && post.active == pre.active
                    && post.graphs == pre.graphs,
                LifecycleOutput::Refused(_) => true,
                _ => false,
            },
            LifecycleInput::Commit { generation } => post.ranges == pre.ranges && match out {
                LifecycleOutput::Committed(_) => pre.phase == Phase::Trial
                    && pre.serving == generation
                    && !pre.spec_has_pending()
                    && post.phase == Phase::Steady
                    && post.serving == generation
                    && (forall|b: BucketId, g: Generation|
                        pre.spec_role_is(b, BucketRole::Unexamined) && g != generation
                            ==> !post.active.dom_spec().contains((b, g))),
                LifecycleOutput::Refused(_) => true,
                _ => false,
            },
            LifecycleInput::Rollback { generation } => post.ranges == pre.ranges && match out {
                LifecycleOutput::RolledBack(_) => post.phase == Phase::Steady
                    && (forall|b: BucketId| !post.active.dom_spec().contains((b, generation)))
                    && (forall|b: BucketId, g: Generation|
                        #[trigger] pre.active.dom_spec().contains((b, g)) && g != generation
                            ==> post.active.dom_spec().contains((b, g))),
                LifecycleOutput::Refused(_) => true,
                _ => false,
            },
            LifecycleInput::Launch { .. } | LifecycleInput::LaunchGraph { .. } => {
                post.ranges == pre.ranges
                    && matches!(out, LifecycleOutput::Launched(_) | LifecycleOutput::Refused(_))
            }
            LifecycleInput::DropGraph { .. } => {
                post.ranges == pre.ranges
                    && matches!(out, LifecycleOutput::Ok | LifecycleOutput::Refused(_))
            }
            LifecycleInput::PassStream => {
                post.ranges == pre.ranges
                    && matches!(out, LifecycleOutput::Passed(_) | LifecycleOutput::Refused(_))
            }
            LifecycleInput::ReturnLeases { graph } => post.ranges == pre.ranges && match out {
                LifecycleOutput::Ok => !post.graphs.dom_spec().contains(graph)
                    && (forall|r: RangeId| !post.graph_names.dom_spec().contains((graph, r)))
                    && (forall|r: RangeId| !post.graph_leases.dom_spec().contains((graph, r))),
                LifecycleOutput::Refused(_) => true,
                _ => false,
            },
        }
    }

    /// Steps one [`LifecycleInput`] synchronously and returns its [`LifecycleOutput`].
    pub(crate) fn step(&mut self, input: LifecycleInput) -> (out: LifecycleOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            Self::spec_step_out(*old(self), *final(self), input, out),
    {
        match input {
            LifecycleInput::MapRange { range } => match self.map_range(range) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::GiveBackRange { range } => match self.give_back_range(range) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::ReleaseRange { range } => match self.release_range(range) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::RemapRange { range } => match self.remap_range(range) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::Prepare { next, buckets } => match self.prepare(next, buckets.as_slice()) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::PrepareShape { next } => match self.prepare_shape(next) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::InstallBackground {
                bucket,
                generation,
                has_graph,
                ranges,
            } => match self.install_background(bucket, generation, has_graph, ranges.as_slice()) {
                Ok(outcome) => LifecycleOutput::Installed(outcome),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::InstallOnDemand {
                bucket,
                generation,
                ranges,
            } => match self.install_on_demand(bucket, generation, ranges.as_slice()) {
                Ok(outcome) => LifecycleOutput::Installed(outcome),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::RetargetGraph { source } => match self.retarget_graph(source) {
                Ok(gid) => LifecycleOutput::Retargeted(gid),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::Retarget { bucket, next } => match self.retarget(bucket, next) {
                Ok(gid) => LifecycleOutput::Retargeted(gid),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::SwitchBuckets { generation, buckets } => {
                match self.switch_buckets(generation, buckets.as_slice()) {
                    Ok(()) => LifecycleOutput::Ok,
                    Err(e) => LifecycleOutput::Refused(e),
                }
            }
            LifecycleInput::Switch { generation } => match self.switch(generation) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::Commit { generation } => match self.commit(generation) {
                Ok(plan) => LifecycleOutput::Committed(plan),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::Rollback { generation } => match self.rollback(generation) {
                Ok(plan) => LifecycleOutput::RolledBack(plan),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::Launch { bucket, stamp } => match self.launch_bucket(bucket, stamp) {
                Ok(gid) => LifecycleOutput::Launched(gid),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::LaunchGraph { graph } => match self.launch_graph(graph) {
                Ok(()) => LifecycleOutput::Launched(graph),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::DropGraph { graph } => match self.drop_graph(graph) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::PassStream => match self.pass_stream() {
                Ok(item) => LifecycleOutput::Passed(item),
                Err(e) => LifecycleOutput::Refused(e),
            },
            LifecycleInput::ReturnLeases { graph } => match self.return_leases(graph) {
                Ok(()) => LifecycleOutput::Ok,
                Err(e) => LifecycleOutput::Refused(e),
            },
        }
    }
}

impl Machine for GraphLifecycle {
    type Input = LifecycleInput;
    type Output = LifecycleOutput;

    closed spec fn inv(&self) -> bool {
        &&& self.roles.wf()
        &&& self.active.wf()
        &&& self.ranges.wf()
        &&& self.graphs.wf()
        &&& self.graph_names.wf()
        &&& self.graph_leases.wf()
        &&& self.stream_queue.wf()
        &&& self.outputs.wf()
        &&& self.spec_lease_inv()
        &&& self.spec_update_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& pre.inv()
        &&& post.inv()
        &&& post.outputs.view().len() == pre.outputs.view().len() + 1
        &&& post.outputs.view().drop_last() =~= pre.outputs.view()
        &&& Self::spec_step_out(pre, post, input, post.outputs.view().last())
    }

    fn take(&mut self, input: Self::Input) {
        let out = self.step(input);
        self.outputs.push_back(out);
        proof {
            assert(self.outputs.view().drop_last() =~= old(self).outputs.view());
            assert(self.outputs.view().last() == out);
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!
