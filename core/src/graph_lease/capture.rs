//! Capture-thread coordination, cancellation, stash, readiness, and lease-drain state machine
//! (`CaptureCoordinator`).
//!
//! Formally models and verifies:
//! - Background `Work` execution (`active_work`, `queued_work`) and default capture `Instances`
//!   (`default_instances`), tracking every generation that currently holds CUDA region leases on
//!   the capture thread.
//! - Stashed completed background captures (`stash`) and worker-side installation handoff
//!   (`take_for_install`, `on_demand_take_or_capture`), guaranteeing idempotent coordination
//!   between background capture and synchronous on-demand `CaptureNow`.
//! - Background cancellation (`bg_cancelled`) and generation retirement/drain (`retired`,
//!   `pending_drains`, `drained`), proving:
//!   - `NoStaleInstallAfterCancel`: cancelled generations never enter `stash` and are never
//!     approved for background installation;
//!   - `NoUnmapWhileCaptureHoldsLease`: a generation is never marked drained while any active
//!     `Work`, queued `Work`, `stash` entry, or default `Instances` entry holds a lease of it;
//!   - `RenewPreemptsColdCapture`: pending high-priority `Renew` requests always preempt queued
//!     background cold captures.
//! - Per-generation bucket readiness tracking (`order`, `fresh`, `foreground`, `ready`, `failed`)
//!   gating hot-first `Prepared` and `Switch` without blocking on cold buckets.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// Logical bucket identifier (opaque dense ID assigned by the runner).
pub type BucketId = u64;

/// Monotonic kernel/graph generation identifier.
pub type GenId = u64;

/// Runner index within a worker.
pub type RunnerId = usize;

/// Worker-scoped bucket key `(runner, bucket)`.
pub type WorkerKey = (RunnerId, BucketId);

/// Result of attempting to stash a completed background capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StashOutcome {
    /// Result was recorded in `stash` and `completed`.
    Stashed,
    /// Generation's background work was cancelled; caller must drop the graph without installing.
    DroppedCancelled,
}

/// Decision returned to the worker thread when processing a `Job::Captured` notification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallDecision {
    /// Pop and install the stashed graph (`has_graph == true`) or unchanged marker (`false`).
    Install { has_graph: bool },
    /// Already consumed and installed on demand by `ensure_captured`; no-op.
    AlreadyConsumed,
    /// Generation was cancelled; drop any stashed graph without installing.
    DropCancelled,
}

/// Decision returned to the worker thread when a batch hits an uncaptured cold bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnDemandDecision {
    /// Background capture already completed and placed the result in `stash`; pop and install it.
    FromStash { has_graph: bool },
    /// No stashed graph yet; issue synchronous high-priority `CaptureNow` to the capture thread.
    CaptureNow,
    /// Generation was retired/rolled back; refuse on-demand capture.
    Retired,
}

/// Next action emitted by [`CaptureCoordinator::dispatch_next`] for the capture thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureAction {
    /// Swap default capture/planning instances for `runner` to `generation` and drop old pair.
    RunRenew { runner: RunnerId, generation: GenId },
    /// All active/queued `Work`, `stash`, and `default_instances` leases of `generation` are gone.
    CompleteDrain { generation: GenId },
    /// Start executing the next queued background `Work` for `generation`.
    StartBgWork { generation: GenId },
    /// Advance one bucket of the currently active background `Work` for `generation`.
    RunBgBucket { generation: GenId },
    /// No pending work or priority control actions.
    Idle,
}

/// Inputs to [`CaptureCoordinator`] as a [`Machine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureInput {
    /// Register initial default capture/planning instance generation for `runner`.
    RegisterInstance { runner: RunnerId, generation: GenId },
    /// Begin readiness tracking for `generation` with ordered keys and foreground hot prefix.
    BeginReadiness {
        generation: GenId,
        order: Vec<WorkerKey>,
        fresh: usize,
        foreground: usize,
    },
    /// Submit background `Work` for `generation`.
    SubmitWork { generation: GenId },
    /// Cancel background work/stash for all generations strictly older than `next`.
    CancelBackgroundOlderThan { next: GenId },
    /// Cancel and retire `generation` (on rollback or superseded-generation retirement) and
    /// enqueue a lease-drain waiter.
    CancelAndDrain { generation: GenId },
    /// Enqueue a high-priority `Renew` replacing `runner`'s default instances with `generation`.
    EnqueueRenew { runner: RunnerId, generation: GenId },
    /// Dispatch the next action on the capture thread (priority `Renew` preempts cold capture).
    DispatchNext,
    /// Capture thread completed one background bucket and attempts to stash it.
    FinishBgCapture {
        generation: GenId,
        runner: RunnerId,
        bucket: BucketId,
        has_graph: bool,
    },
    /// Capture thread finished or aborted `active_work` and dropped its `Work`/`Instances` leases.
    FinishActiveWork,
    /// Worker thread processes `Job::Captured` for `(generation, runner, bucket)`.
    TakeForInstall {
        generation: GenId,
        runner: RunnerId,
        bucket: BucketId,
    },
    /// Worker thread requests on-demand capture for `(generation, runner, bucket)`.
    OnDemandCapture {
        generation: GenId,
        runner: RunnerId,
        bucket: BucketId,
    },
    /// Mark `generation` failed in readiness tracking.
    FailReadiness { generation: GenId },
    /// Forget readiness tracking after `generation` commits.
    ForgetReadiness { generation: GenId },
    /// Reversibly pause asynchronous cold captures for generations strictly older than `below`
    /// while `below` prepares or runs on trial.
    PauseCold { below: GenId },
    /// Resume asynchronous cold captures after rollback (`commit == false`, lifting a matching
    /// `paused_below == Some(generation)`) or commit (`commit == true`, advancing `committed_gen`
    /// to at least `generation` and lifting any pause `<= generation`).
    ResumeCold { generation: GenId, commit: bool },
}

/// Outputs emitted by [`CaptureCoordinator`] as a [`Machine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureOutput {
    Ack,
    Refused,
    Stashed(StashOutcome),
    Install(InstallDecision),
    OnDemand(OnDemandDecision),
    Action(CaptureAction),
}

/// Authoritative capture-thread coordination and lease-drain state machine.
#[derive(Debug, PartialEq, Eq)]
pub struct CaptureCoordinator {
    /// Generation of the background `Work` currently running on the capture thread.
    pub active_work: Option<GenId>,
    /// Queued background `Work` generations waiting behind `active_work`.
    pub queued_work: FifoQueue<GenId>,
    /// Default capture/planning pair generation held per runner.
    pub default_instances: DenseMap<RunnerId, GenId>,
    /// Completed background captures waiting in the stash: `(gen, key) -> has_graph`.
    pub stash: DenseMap<(GenId, WorkerKey), bool>,
    /// Keys already captured (background or on-demand) for a generation.
    pub completed: DenseMap<(GenId, WorkerKey), bool>,
    /// Generations whose background work and stash have been cancelled.
    pub bg_cancelled: DenseMap<GenId, bool>,
    /// Lower bound on generations permitted to run background captures (raised by
    /// `cancel_background_older_than(next)`).
    pub min_bg_gen: GenId,
    /// Reversible cold-capture pause watermark set by `pause_cold(below)` for `g < below` and
    /// cleared by `resume_cold(generation, false)` on rollback/prepare-failure or
    /// `resume_cold(generation, true)` on commit.
    pub paused_below: Option<GenId>,
    /// Permanent minimum generation eligible for asynchronous cold capture, advanced monotonically
    /// by `resume_cold(generation, true)` on commit.
    pub committed_gen: GenId,
    /// Lower bound below which every non-zero generation (`1 <= g < drained_below`) is retired,
    /// background-cancelled, and confirmed completely drained of capture-thread leases.
    pub drained_below: GenId,
    /// Generations `>= drained_below` (or `0`) completely retired/rolled back (no `CaptureNow`,
    /// `Renew`, or `Work` permitted).
    pub retired: DenseMap<GenId, bool>,
    /// Pending `DrainGeneration(g)` waiters.
    pub pending_drains: Vec<GenId>,
    /// Generations `>= drained_below` (or `0`) confirmed completely drained (zero capture-thread
    /// leases held). Compacted monotonically into `drained_below`.
    pub drained: DenseMap<GenId, bool>,
    /// High-priority `Renew` requests that preempt background cold captures.
    pub renew_pending: FifoQueue<(RunnerId, GenId)>,
    /// Readiness bucket order per generation.
    pub readiness_order: DenseMap<GenId, Vec<WorkerKey>>,
    /// Count of leading buckets with no serving graph per generation.
    pub readiness_fresh: DenseMap<GenId, usize>,
    /// Count of leading hot foreground buckets gating `Prepared` and initial `Switch`.
    pub readiness_foreground: DenseMap<GenId, usize>,
    /// Installed/ready `(gen, key)` entries.
    pub readiness_ready: DenseMap<(GenId, WorkerKey), bool>,
    /// Failed generations in readiness tracking.
    pub readiness_failed: DenseMap<GenId, bool>,
    /// FIFO output queue for [`Machine::next`].
    pub outputs: FifoQueue<CaptureOutput>,
}

impl CaptureCoordinator {
    /// Spec predicate: whether the capture thread still holds any lease of generation `g`
    /// (in `active_work`, `queued_work`, `stash`, or `default_instances`).
    pub open(in crate::graph_lease) spec fn spec_gen_lease_held(&self, g: GenId) -> bool {
        self.active_work == Some(g)
            || self.queued_work@.contains(g)
            || (exists|k: WorkerKey| self.stash.dom_spec().contains((g, k)))
            || (exists|r: RunnerId|
                self.default_instances.dom_spec().contains(r)
                    && self.default_instances.map_view()[r] == g)
    }

    /// Spec predicate: whether `g` is covered by the contiguous compacted drained watermark.
    pub open(in crate::graph_lease) spec fn spec_below_drained(&self, g: GenId) -> bool {
        g > 0 && g < self.drained_below
    }

    /// Spec predicate: whether background work for generation `g` is cancelled.
    pub open(in crate::graph_lease) spec fn spec_is_bg_cancelled(&self, g: GenId) -> bool {
        g < self.min_bg_gen
            || self.spec_below_drained(g)
            || self.bg_cancelled.dom_spec().contains(g)
    }

    /// Spec predicate: whether generation `g` is retired.
    pub open(in crate::graph_lease) spec fn spec_is_retired(&self, g: GenId) -> bool {
        self.spec_below_drained(g) || self.retired.dom_spec().contains(g)
    }

    /// Spec predicate: whether generation `g` is completely drained of capture-thread leases.
    pub open(in crate::graph_lease) spec fn spec_is_drained(&self, g: GenId) -> bool {
        self.spec_below_drained(g) || self.drained.dom_spec().contains(g)
    }

    /// Spec predicate: whether asynchronous cold capture for generation `g` is currently blocked
    /// (below the committed floor, retired, or reversibly paused below a preparing generation).
    pub closed spec fn spec_is_cold_blocked(&self, g: GenId) -> bool {
        g < self.committed_gen
            || self.spec_is_retired(g)
            || match self.paused_below {
                Some(next) => g < next,
                None => false,
            }
    }

    /// Spec invariant: no background-cancelled generation has any entry in `stash`.
    pub closed spec fn spec_no_stale_stash(&self) -> bool {
        forall|g: GenId, k: WorkerKey|
            #![trigger self.stash.dom_spec().contains((g, k))]
            self.stash.dom_spec().contains((g, k)) ==> !self.spec_is_bg_cancelled(g)
    }

    /// Spec invariant: no background-cancelled generation remains in `queued_work`.
    pub closed spec fn spec_no_cancelled_queued(&self) -> bool {
        forall|i: int|
            0 <= i < self.queued_work@.len() ==> !self.spec_is_bg_cancelled(
                #[trigger] self.queued_work@[i],
            )
    }

    /// Spec invariant: every drained generation (explicit or below `drained_below`) holds zero
    /// leases on the capture thread.
    pub open(in crate::graph_lease) spec fn spec_drained_holds_no_lease(&self) -> bool {
        &&& self.drained_below >= 1
        &&& match self.active_work {
            Some(a) => !self.spec_below_drained(a),
            None => true,
        }
        &&& forall|r: RunnerId|
            #![trigger self.default_instances.dom_spec().contains(r)]
            self.default_instances.dom_spec().contains(r)
                ==> !self.spec_below_drained(self.default_instances.map_view()[r])
        &&& forall|g: GenId|
            #![trigger self.drained.dom_spec().contains(g)]
            self.drained.dom_spec().contains(g) ==> !self.spec_gen_lease_held(g)
    }

    /// Spec invariant: every retired generation is also background-cancelled.
    pub open(in crate::graph_lease) spec fn spec_retired_subset_bg_cancelled(&self) -> bool {
        forall|g: GenId|
            #![trigger self.retired.dom_spec().contains(g)]
            self.retired.dom_spec().contains(g) ==> self.spec_is_bg_cancelled(g)
    }

    /// Spec invariant: every drained generation was retired.
    pub open(in crate::graph_lease) spec fn spec_drained_subset_retired(&self) -> bool {
        forall|g: GenId|
            #![trigger self.drained.dom_spec().contains(g)]
            self.drained.dom_spec().contains(g) ==> self.spec_is_retired(g)
    }

    /// Spec invariant: no pending `Renew` installs a retired or drained generation.
    pub closed spec fn spec_renew_valid(&self) -> bool {
        forall|i: int|
            0 <= i < self.renew_pending@.len() ==> {
                let g = (#[trigger] self.renew_pending@[i]).1;
                !self.spec_is_retired(g) && !self.spec_is_drained(g)
            }
    }

    /// Spec invariant: history maps hold no redundant entries already covered by watermarks.
    pub closed spec fn spec_history_compacted(&self) -> bool {
        &&& forall|g: GenId|
            #![trigger self.drained.dom_spec().contains(g)]
            self.drained.dom_spec().contains(g) ==> !self.spec_below_drained(g)
        &&& forall|g: GenId|
            #![trigger self.retired.dom_spec().contains(g)]
            self.retired.dom_spec().contains(g) ==> !self.spec_below_drained(g)
        &&& forall|g: GenId|
            #![trigger self.bg_cancelled.dom_spec().contains(g)]
            self.bg_cancelled.dom_spec().contains(g)
                ==> !(g < self.min_bg_gen || self.spec_below_drained(g))
    }

    /// Unfolds `<CaptureCoordinator as Machine>::inv` for sibling proofs in
    /// `graph_lease::refinement`.
    pub(in crate::graph_lease) proof fn lemma_inv_facts(&self)
        requires
            self.inv(),
        ensures
            self.queued_work.wf(),
            self.default_instances.wf(),
            self.stash.wf(),
            self.retired.wf(),
            self.drained.wf(),
            self.spec_drained_subset_retired(),
            self.spec_drained_holds_no_lease(),
            forall|g: GenId| self.spec_is_drained(g) ==> !self.spec_gen_lease_held(g),
            forall|g: GenId| self.spec_is_drained(g) ==> self.spec_is_retired(g),
    {
        assert forall|g: GenId| self.spec_is_drained(g) implies !self.spec_gen_lease_held(g) by {
            if self.spec_below_drained(g) {
                assert(self.spec_is_bg_cancelled(g));
            }
        }
    }

    /// Unfolds `<CaptureCoordinator as Machine>::spec_step` for sibling proofs in
    /// `graph_lease::refinement`.
    pub(in crate::graph_lease) proof fn lemma_spec_step_facts(
        pre: Self,
        post: Self,
        input: CaptureInput,
    )
        requires
            <Self as Machine>::spec_step(pre, post, input),
        ensures
            pre.inv(),
            post.inv(),
            post.outputs.view().len() == pre.outputs.view().len() + 1,
            Self::spec_step_out(pre, post, input, post.outputs.view().last()),
    {}

    /// Creates an empty capture coordinator.
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            forall|g: GenId| !res.spec_is_retired(g) && !res.spec_is_drained(g),
    {
        Self {
            active_work: None,
            queued_work: FifoQueue::new(),
            default_instances: DenseMap::new(),
            stash: DenseMap::new(),
            completed: DenseMap::new(),
            bg_cancelled: DenseMap::new(),
            min_bg_gen: 0,
            paused_below: None,
            committed_gen: 0,
            drained_below: 1,
            retired: DenseMap::new(),
            pending_drains: Vec::new(),
            drained: DenseMap::new(),
            renew_pending: FifoQueue::new(),
            readiness_order: DenseMap::new(),
            readiness_fresh: DenseMap::new(),
            readiness_foreground: DenseMap::new(),
            readiness_ready: DenseMap::new(),
            readiness_failed: DenseMap::new(),
            outputs: FifoQueue::new(),
        }
    }

    /// Registers an initial default capture/planning instance for `runner` under `generation`.
    pub fn register_instance(&mut self, runner: RunnerId, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            ok <==> (!old(self).spec_is_retired(generation)
                && !old(self).spec_is_drained(generation)),
            ok ==> (final(self).default_instances.dom_spec().contains(runner)
                && final(self).default_instances.map_view()[runner] == generation),
    {
        if self.is_retired(generation) || self.is_drained(generation) {
            return false;
        }
        let _ = self.default_instances.insert(runner, generation);
        true
    }

    /// Begins readiness tracking for `generation`.
    pub fn begin_readiness(
        &mut self,
        generation: GenId,
        order: Vec<WorkerKey>,
        fresh: usize,
        foreground: usize,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).readiness_order.dom_spec().contains(generation),
            !final(self).readiness_failed.dom_spec().contains(generation),
    {
        let clamped_fg = if foreground <= order.len() {
            foreground
        } else {
            order.len()
        };
        let clamped_fresh = if fresh <= order.len() {
            fresh
        } else {
            order.len()
        };
        let _ = self.readiness_order.insert(generation, order);
        let _ = self.readiness_fresh.insert(generation, clamped_fresh);
        let _ = self.readiness_foreground.insert(generation, clamped_fg);
        let _ = self.readiness_failed.remove(&generation);
    }

    /// Marks `generation` failed in readiness tracking.
    pub fn fail_readiness(&mut self, generation: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).readiness_failed.dom_spec().contains(generation),
    {
        let _ = self.readiness_failed.insert(generation, true);
    }

    /// Forgets readiness tracking metadata for `generation` (after commit).
    pub fn forget_readiness(&mut self, generation: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            !final(self).readiness_order.dom_spec().contains(generation),
            !final(self).readiness_failed.dom_spec().contains(generation),
    {
        let _ = self.readiness_order.remove(&generation);
        let _ = self.readiness_fresh.remove(&generation);
        let _ = self.readiness_foreground.remove(&generation);
        let _ = self.readiness_failed.remove(&generation);
        self.purge_ready_for(generation);
    }

    /// Marks `key` ready for `generation`.
    pub fn mark_ready(&mut self, generation: GenId, key: WorkerKey)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).readiness_ready.dom_spec().contains((generation, key)),
    {
        let _ = self.readiness_ready.insert((generation, key), true);
    }

    /// Whether `generation` has failed readiness.
    pub fn is_failed(&self, generation: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.readiness_failed.dom_spec().contains(generation),
    {
        self.readiness_failed.contains_key(&generation)
    }

    /// Whether background work for `generation` has been cancelled.
    pub fn is_bg_cancelled(&self, generation: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_is_bg_cancelled(generation),
    {
        generation < self.min_bg_gen
            || (generation > 0 && generation < self.drained_below)
            || self.bg_cancelled.contains_key(&generation)
    }

    /// Whether `generation` has been retired/rolled back.
    pub fn is_retired(&self, generation: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_is_retired(generation),
    {
        (generation > 0 && generation < self.drained_below)
            || self.retired.contains_key(&generation)
    }

    /// Whether asynchronous cold capture for `generation` is currently blocked (permanently
    /// superseded below `committed_gen`, retired, or reversibly paused below `paused_below`).
    pub fn is_cold_blocked(&self, generation: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_is_cold_blocked(generation),
    {
        if generation < self.committed_gen || self.is_retired(generation) {
            return true;
        }
        match self.paused_below {
            Some(next) => generation < next,
            None => false,
        }
    }

    /// Reversibly pauses asynchronous cold captures for all generations strictly older than
    /// `below` (preserving any higher active pause watermark).
    pub fn pause_cold(&mut self, below: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).committed_gen == old(self).committed_gen,
            match final(self).paused_below {
                Some(p) => p >= below && match old(self).paused_below {
                    Some(prev) => p == (if prev >= below { prev } else { below }),
                    None => p == below,
                },
                None => false,
            },
            forall|g: GenId| g < below ==> final(self).spec_is_cold_blocked(g),
            forall|g: GenId|
                old(self).spec_is_cold_blocked(g) ==> final(self).spec_is_cold_blocked(g),
    {
        let next = match self.paused_below {
            Some(cur) if cur >= below => cur,
            _ => below,
        };
        self.paused_below = Some(next);
    }

    /// Resumes asynchronous cold captures after rollback (`commit == false`) or commit
    /// (`commit == true`).
    ///
    /// - When `commit == true`: monotonically advances `committed_gen` to at least `generation`
    ///   (permanently blocking cold capture for all `g < generation`) and lifts any pause
    ///   watermark `<= generation`.
    /// - When `commit == false`: clears `paused_below` if and only if it matches
    ///   `Some(generation)`, restoring cold-capture eligibility for every non-retired generation
    ///   `>= committed_gen`.
    ///
    /// Returns `true` when an active `paused_below` watermark was lifted.
    pub fn resume_cold(&mut self, generation: GenId, commit: bool) -> (resumed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            commit ==> (
                final(self).committed_gen >= generation
                    && final(self).committed_gen >= old(self).committed_gen
                    && (forall|g: GenId| g < generation ==> final(self).spec_is_cold_blocked(g))
                    && match final(self).paused_below {
                        Some(p) => p > generation,
                        None => true,
                    }
            ),
            !commit ==> (
                final(self).committed_gen == old(self).committed_gen
                    && (old(self).paused_below == Some(generation) ==> (
                        resumed
                            && final(self).paused_below.is_none()
                            && (forall|g: GenId|
                                g >= old(self).committed_gen && !old(self).spec_is_retired(g)
                                    ==> !final(self).spec_is_cold_blocked(g))
                    ))
                    && (old(self).paused_below != Some(generation) ==> (
                        !resumed && final(self).paused_below == old(self).paused_below
                    ))
            ),
    {
        if commit {
            if generation > self.committed_gen {
                self.committed_gen = generation;
            }
            match self.paused_below {
                Some(p) if p <= generation => {
                    self.paused_below = None;
                    true
                }
                _ => false,
            }
        } else if self.paused_below == Some(generation) {
            self.paused_below = None;
            true
        } else {
            false
        }
    }

    /// Whether `generation` has been completely drained of all capture-thread leases.
    pub fn is_drained(&self, generation: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_is_drained(generation),
            res ==> !self.spec_gen_lease_held(generation),
    {
        let res = (generation > 0 && generation < self.drained_below)
            || self.drained.contains_key(&generation);
        proof {
            if res && generation > 0 && generation < self.drained_below {
                assert(!self.spec_gen_lease_held(generation)) by {
                    assert(self.active_work != Some(generation));
                    assert(!self.queued_work@.contains(generation)) by {
                        if self.queued_work@.contains(generation) {
                            let i = choose|i: int|
                                0 <= i < self.queued_work@.len()
                                    && self.queued_work@[i] == generation;
                            assert(!self.spec_is_bg_cancelled(self.queued_work@[i]));
                        }
                    };
                    assert(forall|k: WorkerKey| !self.stash.dom_spec().contains((generation, k)));
                    assert(forall|r: RunnerId|
                        !(self.default_instances.dom_spec().contains(r)
                            && self.default_instances.map_view()[r] == generation));
                };
            }
        }
        res
    }

    /// Whether `key` is already completed for `generation`.
    pub fn is_completed(&self, generation: GenId, key: WorkerKey) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.completed.dom_spec().contains((generation, key)),
    {
        self.completed.contains_key(&(generation, key))
    }

    /// Checks whether all `keys` (or all ordered buckets when `keys` is `None`) of `generation`
    /// are ready. Returns `None` when still waiting, `Some(Ok(()))` when ready, `Some(Err(()))`
    /// when failed.
    pub fn readiness_settled(
        &self,
        generation: GenId,
        keys: Option<&[WorkerKey]>,
    ) -> (res: Option<Result<(), ()>>)
        requires
            self.inv(),
    {
        if self.readiness_failed.contains_key(&generation) {
            return Some(Err(()));
        }
        let Some(order) = self.readiness_order.get(&generation) else {
            return None;
        };
        match keys {
            Some(subset) => {
                let mut i: usize = 0;
                while i < subset.len()
                    invariant
                        self.inv(),
                        0 <= i <= subset@.len(),
                    decreases subset@.len() - i,
                {
                    let k = subset[i];
                    if !self.readiness_ready.contains_key(&(generation, k))
                        && Self::vec_contains_key(order, k)
                    {
                        return None;
                    }
                    i = i + 1;
                }
                Some(Ok(()))
            }
            None => {
                let mut i: usize = 0;
                while i < order.len()
                    invariant
                        self.inv(),
                        0 <= i <= order@.len(),
                    decreases order@.len() - i,
                {
                    let k = order[i];
                    if !self.readiness_ready.contains_key(&(generation, k)) {
                        return None;
                    }
                    i = i + 1;
                }
                Some(Ok(()))
            }
        }
    }

    fn vec_contains_key(v: &Vec<WorkerKey>, key: WorkerKey) -> (res: bool) {
        let mut i: usize = 0;
        while i < v.len()
            invariant
                0 <= i <= v@.len(),
            decreases v@.len() - i,
        {
            if v[i].0 == key.0 && v[i].1 == key.1 {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Helper: whether `queued_work` contains `g`.
    fn has_queued_work(&self, g: GenId) -> (res: bool)
        requires
            self.queued_work.wf(),
        ensures
            res <==> self.queued_work@.contains(g),
    {
        let mut i: usize = 0;
        while i < self.queued_work.len()
            invariant
                self.queued_work.wf(),
                0 <= i <= self.queued_work@.len(),
                forall|j: int| 0 <= j < i ==> self.queued_work@[j] != g,
            decreases self.queued_work@.len() - i,
        {
            if let Some(&item) = self.queued_work.get(i) {
                if item == g {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    /// Helper: whether `stash` holds any entry for `g`.
    fn has_stash_for(&self, g: GenId) -> (res: bool)
        requires
            self.stash.wf(),
        ensures
            res <==> exists|k: WorkerKey| self.stash.dom_spec().contains((g, k)),
    {
        let n = self.stash.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.stash.wf(),
                n == self.stash.keys_spec().len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < i ==> self.stash.keys_spec()[j].0 != g,
            decreases n - i,
        {
            let entry = *self.stash.key_at(i);
            if entry.0 == g {
                proof {
                    assert(self.stash.keys_spec()[i as int] == (g, entry.1));
                    assert(self.stash.dom_spec().contains((g, entry.1)));
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            assert forall|k: WorkerKey| !self.stash.dom_spec().contains((g, k)) by {
                if self.stash.dom_spec().contains((g, k)) {
                    let idx = choose|j: int|
                        0 <= j < self.stash.keys_spec().len()
                            && self.stash.keys_spec()[j] == (g, k);
                    assert(self.stash.keys_spec()[idx].0 != g);
                }
            };
        }
        false
    }

    /// Helper: whether `default_instances` holds `g` for any runner.
    fn has_instance_for(&self, g: GenId) -> (res: bool)
        requires
            self.default_instances.wf(),
        ensures
            res <==> exists|r: RunnerId|
                self.default_instances.dom_spec().contains(r)
                    && self.default_instances.map_view()[r] == g,
    {
        let n = self.default_instances.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.default_instances.wf(),
                n == self.default_instances.keys_spec().len(),
                0 <= i <= n,
                forall|j: int| 0 <= j < i ==> self.default_instances.vals_spec()[j] != g,
            decreases n - i,
        {
            if *self.default_instances.val_at(i) == g {
                proof {
                    let r = self.default_instances.keys_spec()[i as int];
                    self.default_instances.lemma_map_view_at(i as int);
                    assert(self.default_instances.dom_spec().contains(r));
                    assert(self.default_instances.map_view()[r] == g);
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            assert forall|r: RunnerId|
                !(self.default_instances.dom_spec().contains(r)
                    && self.default_instances.map_view()[r] == g) by {
                if self.default_instances.dom_spec().contains(r) {
                    let idx = choose|j: int|
                        0 <= j < self.default_instances.keys_spec().len()
                            && self.default_instances.keys_spec()[j] == r;
                    self.default_instances.lemma_map_view_at(idx);
                    assert(self.default_instances.vals_spec()[idx] != g);
                }
            };
        }
        false
    }

    /// Runtime predicate matching [`Self::spec_gen_lease_held`].
    pub fn gen_lease_held(&self, g: GenId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_gen_lease_held(g),
    {
        if let Some(active) = self.active_work {
            if active == g {
                return true;
            }
        }
        if self.has_queued_work(g) {
            return true;
        }
        if self.has_stash_for(g) {
            return true;
        }
        self.has_instance_for(g)
    }

    /// Removes all `stash` entries of generation `g`.
    fn purge_stash_for(&mut self, g: GenId)
        requires
            old(self).stash.wf(),
        ensures
            final(self).stash.wf(),
            forall|k: WorkerKey| !final(self).stash.dom_spec().contains((g, k)),
            forall|g2: GenId, k: WorkerKey|
                final(self).stash.dom_spec().contains((g2, k)) ==> (
                    old(self).stash.dom_spec().contains((g2, k)) && g2 != g
                ),
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).completed == old(self).completed,
            final(self).bg_cancelled == old(self).bg_cancelled,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).renew_pending == old(self).renew_pending,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
    {
        let mut rem: Vec<(GenId, WorkerKey)> = Vec::new();
        let n = self.stash.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.stash.wf(),
                n == self.stash.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < i && (#[trigger] self.stash.keys_spec()[j]).0 == g ==> rem@.contains(
                        self.stash.keys_spec()[j],
                    ),
            decreases n - i,
        {
            let entry = *self.stash.key_at(i);
            let ghost prev_rem = rem@;
            if entry.0 == g {
                rem.push(entry);
                proof {
                    assert forall|j: int|
                        0 <= j < i && (#[trigger] self.stash.keys_spec()[j]).0 == g implies rem@
                        .contains(self.stash.keys_spec()[j]) by {
                        let k = self.stash.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev_rem.len() && prev_rem[m] == k;
                        assert(rem@[m] == k);
                    };
                    assert(rem@[prev_rem.len() as int] == entry);
                }
            }
            i = i + 1;
        }
        let mut ri: usize = 0;
        while ri < rem.len()
            invariant
                self.stash.wf(),
                0 <= ri <= rem@.len(),
                forall|j: int| 0 <= j < ri ==> !self.stash.dom_spec().contains(#[trigger] rem@[j]),
                forall|g2: GenId, k: WorkerKey|
                    self.stash.dom_spec().contains((g2, k)) ==> old(self).stash.dom_spec().contains(
                        (g2, k),
                    ),
                forall|j: int|
                    0 <= j < old(self).stash.keys_spec().len()
                        && (#[trigger] old(self).stash.keys_spec()[j]).0 == g
                        ==> rem@.contains(old(self).stash.keys_spec()[j]),
            decreases rem@.len() - ri,
        {
            let k = rem[ri];
            let _ = self.stash.remove(&k);
            ri = ri + 1;
        }
        proof {
            assert forall|k: WorkerKey| !self.stash.dom_spec().contains((g, k)) by {
                if self.stash.dom_spec().contains((g, k)) {
                    assert(old(self).stash.dom_spec().contains((g, k)));
                    let idx = choose|j: int|
                        0 <= j < old(self).stash.keys_spec().len()
                            && old(self).stash.keys_spec()[j] == (g, k);
                    assert(rem@.contains((g, k)));
                    let rj = choose|j: int| 0 <= j < rem@.len() && rem@[j] == (g, k);
                    assert(!self.stash.dom_spec().contains(rem@[rj]));
                }
            };
        }
    }

    /// Removes all `completed` entries of generation `g`.
    fn purge_completed_for(&mut self, g: GenId)
        requires
            old(self).completed.wf(),
        ensures
            final(self).completed.wf(),
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).bg_cancelled == old(self).bg_cancelled,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).renew_pending == old(self).renew_pending,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
    {
        let mut i: usize = 0;
        while i < self.completed.len()
            invariant
                self.completed.wf(),
                0 <= i <= self.completed.keys_spec().len(),
            decreases self.completed.keys_spec().len() - i,
        {
            let entry = *self.completed.key_at(i);
            if entry.0 == g {
                let _ = self.completed.remove_at(i);
            } else {
                i = i + 1;
            }
        }
    }

    /// Removes all `readiness_ready` entries of generation `g`.
    fn purge_ready_for(&mut self, g: GenId)
        requires
            old(self).readiness_ready.wf(),
        ensures
            final(self).readiness_ready.wf(),
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).completed == old(self).completed,
            final(self).bg_cancelled == old(self).bg_cancelled,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).renew_pending == old(self).renew_pending,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
    {
        let mut i: usize = 0;
        while i < self.readiness_ready.len()
            invariant
                self.readiness_ready.wf(),
                0 <= i <= self.readiness_ready.keys_spec().len(),
            decreases self.readiness_ready.keys_spec().len() - i,
        {
            let entry = *self.readiness_ready.key_at(i);
            if entry.0 == g {
                let _ = self.readiness_ready.remove_at(i);
            } else {
                i = i + 1;
            }
        }
    }

    /// Removes all entries equal to `g` from `queued_work`.
    fn purge_queued_for(&mut self, g: GenId)
        requires
            old(self).queued_work.wf(),
        ensures
            final(self).queued_work.wf(),
            !final(self).queued_work@.contains(g),
            forall|i: int|
                0 <= i < final(self).queued_work@.len() ==> (
                    old(self).queued_work@.contains(#[trigger] final(self).queued_work@[i])
                        && final(self).queued_work@[i] != g
                ),
            final(self).active_work == old(self).active_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).completed == old(self).completed,
            final(self).bg_cancelled == old(self).bg_cancelled,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).renew_pending == old(self).renew_pending,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
    {
        let mut kept: FifoQueue<GenId> = FifoQueue::new();
        let mut i: usize = 0;
        while i < self.queued_work.len()
            invariant
                self.queued_work.wf(),
                kept.wf(),
                0 <= i <= self.queued_work@.len(),
                forall|j: int|
                    0 <= j < kept@.len() ==> (
                        self.queued_work@.contains(#[trigger] kept@[j]) && kept@[j] != g
                    ),
            decreases self.queued_work@.len() - i,
        {
            if let Some(&item) = self.queued_work.get(i) {
                if item != g {
                    kept.push_back(item);
                }
            }
            i = i + 1;
        }
        self.queued_work = kept;
    }

    /// Removes all pending `Renew` entries targeting `g`.
    fn purge_renew_for(&mut self, g: GenId)
        requires
            old(self).renew_pending.wf(),
        ensures
            final(self).renew_pending.wf(),
            forall|i: int|
                0 <= i < final(self).renew_pending@.len() ==> (
                    old(self).renew_pending@.contains(#[trigger] final(self).renew_pending@[i])
                        && final(self).renew_pending@[i].1 != g
                ),
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).completed == old(self).completed,
            final(self).bg_cancelled == old(self).bg_cancelled,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
    {
        let mut kept: FifoQueue<(RunnerId, GenId)> = FifoQueue::new();
        let mut i: usize = 0;
        while i < self.renew_pending.len()
            invariant
                self.renew_pending.wf(),
                kept.wf(),
                0 <= i <= self.renew_pending@.len(),
                forall|j: int|
                    0 <= j < kept@.len() ==> (
                        self.renew_pending@.contains(#[trigger] kept@[j]) && kept@[j].1 != g
                    ),
            decreases self.renew_pending@.len() - i,
        {
            if let Some(&item) = self.renew_pending.get(i) {
                if item.1 != g {
                    kept.push_back(item);
                }
            }
            i = i + 1;
        }
        self.renew_pending = kept;
    }

    /// Advances `drained_below` across any contiguous drained prefix (`drained_below, drained_below + 1, ...`)
    /// and reclaims the subsumed entries from `drained`, `retired`, and `bg_cancelled`.
    fn compact_drained(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).completed == old(self).completed,
            final(self).pending_drains == old(self).pending_drains,
            final(self).renew_pending == old(self).renew_pending,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            forall|g: GenId| final(self).spec_is_drained(g) <==> old(self).spec_is_drained(g),
            forall|g: GenId| final(self).spec_is_retired(g) <==> old(self).spec_is_retired(g),
            forall|g: GenId|
                final(self).spec_is_bg_cancelled(g) <==> old(self).spec_is_bg_cancelled(g),
    {
        while self.drained_below < u64::MAX && self.drained.contains_key(&self.drained_below)
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.active_work == old(self).active_work,
                self.queued_work == old(self).queued_work,
                self.default_instances == old(self).default_instances,
                self.stash == old(self).stash,
                self.completed == old(self).completed,
                self.pending_drains == old(self).pending_drains,
                self.renew_pending == old(self).renew_pending,
                self.min_bg_gen == old(self).min_bg_gen,
                self.readiness_order == old(self).readiness_order,
                self.readiness_fresh == old(self).readiness_fresh,
                self.readiness_foreground == old(self).readiness_foreground,
                self.readiness_ready == old(self).readiness_ready,
                self.readiness_failed == old(self).readiness_failed,
                forall|g: GenId| self.spec_is_drained(g) <==> old(self).spec_is_drained(g),
                forall|g: GenId| self.spec_is_retired(g) <==> old(self).spec_is_retired(g),
                forall|g: GenId|
                    self.spec_is_bg_cancelled(g) <==> old(self).spec_is_bg_cancelled(g),
            decreases u64::MAX - self.drained_below,
        {
            let g = self.drained_below;
            let ghost prev_self = *self;
            proof {
                assert(prev_self.drained.dom_spec().contains(g));
                assert(!prev_self.spec_gen_lease_held(g));
                assert(prev_self.spec_is_retired(g));
                assert(prev_self.spec_is_bg_cancelled(g));
            }
            let _ = self.drained.remove(&g);
            let _ = self.retired.remove(&g);
            let _ = self.bg_cancelled.remove(&g);
            self.drained_below = g + 1;
            proof {
                assert forall|x: GenId|
                    self.spec_is_drained(x) <==> prev_self.spec_is_drained(x) by {
                    if x == g {
                        assert(self.spec_below_drained(x));
                    }
                };
                assert forall|x: GenId|
                    self.spec_is_retired(x) <==> prev_self.spec_is_retired(x) by {
                    if x == g {
                        assert(self.spec_below_drained(x));
                    }
                };
                assert forall|x: GenId|
                    self.spec_is_bg_cancelled(x) <==> prev_self.spec_is_bg_cancelled(x) by {
                    if x == g {
                        assert(self.spec_below_drained(x));
                    }
                };
                assert(self.spec_drained_holds_no_lease()) by {
                    match self.active_work {
                        Some(a) => {
                            if a == g {
                                assert(prev_self.spec_gen_lease_held(g));
                            }
                        }
                        None => {}
                    }
                    assert forall|r: RunnerId|
                        #![trigger self.default_instances.dom_spec().contains(r)]
                        self.default_instances.dom_spec().contains(r)
                        implies !self.spec_below_drained(self.default_instances.map_view()[r]) by {
                        if self.default_instances.map_view()[r] == g {
                            assert(prev_self.spec_gen_lease_held(g));
                        }
                    };
                };
            }
        }
    }

    /// Removes entries from `bg_cancelled` already subsumed by `min_bg_gen` or `drained_below`.
    fn prune_bg_cancelled_below_watermarks(&mut self)
        requires
            old(self).bg_cancelled.wf(),
        ensures
            final(self).bg_cancelled.wf(),
            final(self).active_work == old(self).active_work,
            final(self).queued_work == old(self).queued_work,
            final(self).default_instances == old(self).default_instances,
            final(self).stash == old(self).stash,
            final(self).completed == old(self).completed,
            final(self).min_bg_gen == old(self).min_bg_gen,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).pending_drains == old(self).pending_drains,
            final(self).drained == old(self).drained,
            final(self).renew_pending == old(self).renew_pending,
            final(self).readiness_order == old(self).readiness_order,
            final(self).readiness_fresh == old(self).readiness_fresh,
            final(self).readiness_foreground == old(self).readiness_foreground,
            final(self).readiness_ready == old(self).readiness_ready,
            final(self).readiness_failed == old(self).readiness_failed,
            final(self).outputs == old(self).outputs,
            forall|g: GenId|
                final(self).spec_is_bg_cancelled(g) <==> old(self).spec_is_bg_cancelled(g),
            forall|g: GenId|
                #![trigger final(self).bg_cancelled.dom_spec().contains(g)]
                final(self).bg_cancelled.dom_spec().contains(g)
                    ==> !(g < final(self).min_bg_gen || final(self).spec_below_drained(g)),
    {
        let mut rem: Vec<GenId> = Vec::new();
        let n = self.bg_cancelled.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.bg_cancelled.wf(),
                n == self.bg_cancelled.keys_spec().len(),
                0 <= i <= n,
                forall|j: int|
                    0 <= j < rem@.len() ==> (rem@[j] < self.min_bg_gen
                        || self.spec_below_drained(rem@[j])),
                forall|j: int|
                    0 <= j < i && (self.bg_cancelled.keys_spec()[j] < self.min_bg_gen
                        || self.spec_below_drained(self.bg_cancelled.keys_spec()[j]))
                        ==> rem@.contains(self.bg_cancelled.keys_spec()[j]),
            decreases n - i,
        {
            let g = *self.bg_cancelled.key_at(i);
            if g < self.min_bg_gen || (g > 0 && g < self.drained_below) {
                let ghost prev = rem@;
                rem.push(g);
                proof {
                    assert forall|j: int|
                        0 <= j < i && (self.bg_cancelled.keys_spec()[j] < self.min_bg_gen
                            || self.spec_below_drained(self.bg_cancelled.keys_spec()[j]))
                        implies rem@.contains(self.bg_cancelled.keys_spec()[j]) by {
                        let x = self.bg_cancelled.keys_spec()[j];
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(rem@[m] == x);
                    };
                    assert(rem@[prev.len() as int] == g);
                }
            }
            i = i + 1;
        }
        proof {
            assert forall|g: GenId|
                self.bg_cancelled.dom_spec().contains(g)
                    && (g < self.min_bg_gen || self.spec_below_drained(g))
                implies rem@.contains(g) by {
                let idx = choose|j: int|
                    0 <= j < self.bg_cancelled.keys_spec().len()
                        && self.bg_cancelled.keys_spec()[j] == g;
                assert(self.bg_cancelled.keys_spec()[idx] == g);
            };
        }
        let mut ri: usize = 0;
        while ri < rem.len()
            invariant
                self.bg_cancelled.wf(),
                0 <= ri <= rem@.len(),
                forall|j: int|
                    0 <= j < rem@.len() ==> (rem@[j] < self.min_bg_gen
                        || self.spec_below_drained(rem@[j])),
                forall|g: GenId|
                    self.bg_cancelled.dom_spec().contains(g)
                        && (g < self.min_bg_gen || self.spec_below_drained(g))
                        ==> rem@.contains(g),
                forall|j: int|
                    0 <= j < ri ==> !self.bg_cancelled.dom_spec().contains(#[trigger] rem@[j]),
                forall|g: GenId|
                    self.spec_is_bg_cancelled(g) <==> old(self).spec_is_bg_cancelled(g),
            decreases rem@.len() - ri,
        {
            let g = rem[ri];
            let _ = self.bg_cancelled.remove(&g);
            ri = ri + 1;
        }
        proof {
            assert forall|g: GenId|
                #![trigger self.bg_cancelled.dom_spec().contains(g)]
                self.bg_cancelled.dom_spec().contains(g)
                implies !(g < self.min_bg_gen || self.spec_below_drained(g)) by {
                if g < self.min_bg_gen || self.spec_below_drained(g) {
                    assert(rem@.contains(g));
                    let j = choose|j: int| 0 <= j < rem@.len() && rem@[j] == g;
                    assert(!self.bg_cancelled.dom_spec().contains(rem@[j]));
                }
            };
        }
    }

    /// Submits background `Work` for `generation`. Refused if `generation` is background-cancelled,
    /// retired, or already drained.
    pub fn submit_work(&mut self, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            ok <==> (!old(self).spec_is_bg_cancelled(generation)
                && !old(self).spec_is_retired(generation)
                && !old(self).spec_is_drained(generation)),
    {
        if self.is_bg_cancelled(generation)
            || self.is_retired(generation)
            || self.is_drained(generation)
        {
            return false;
        }
        self.queued_work.push_back(generation);
        true
    }

    /// Cancels background work and stashed results for a single generation `g` without retiring it
    /// (so an older serving generation can still serve on-demand captures during `Prepare(next)`).
    pub fn cancel_background(&mut self, g: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).spec_is_bg_cancelled(g),
            forall|g2: GenId|
                old(self).spec_is_bg_cancelled(g2) ==> final(self).spec_is_bg_cancelled(g2),
            !final(self).queued_work@.contains(g),
            forall|i: int|
                0 <= i < final(self).queued_work@.len() ==> old(self).queued_work@.contains(
                    #[trigger] final(self).queued_work@[i],
                ),
            forall|k: WorkerKey| !final(self).stash.dom_spec().contains((g, k)),
            forall|g2: GenId, k: WorkerKey|
                final(self).stash.dom_spec().contains((g2, k))
                    ==> old(self).stash.dom_spec().contains((g2, k)),
    {
        if !self.is_bg_cancelled(g) {
            let _ = self.bg_cancelled.insert(g, true);
        }
        self.purge_queued_for(g);
        self.purge_stash_for(g);
        self.purge_completed_for(g);
    }

    /// Cancels background work and stashed results for every generation strictly older than `next`.
    pub fn cancel_background_older_than(&mut self, next: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).min_bg_gen >= next,
            forall|g: GenId| g < next ==> final(self).spec_is_bg_cancelled(g),
            forall|i: int|
                0 <= i < final(self).queued_work@.len() ==> final(self).queued_work@[i] >= next,
            forall|g: GenId, k: WorkerKey|
                final(self).stash.dom_spec().contains((g, k)) ==> g >= next,
    {
        // Collect distinct generations `< next` in O(|queued| + |stash|) so each generation is
        // cancelled once instead of rescanning once per stashed bucket.
        let mut seen: DenseMap<GenId, bool> = DenseMap::new();
        let mut to_cancel: Vec<GenId> = Vec::new();
        if let Some(active) = self.active_work {
            if active < next {
                let _ = seen.insert(active, true);
                to_cancel.push(active);
                proof {
                    assert(to_cancel@[0] == active);
                }
            }
        }
        let mut qi: usize = 0;
        while qi < self.queued_work.len()
            invariant
                self.inv(),
                seen.wf(),
                0 <= qi <= self.queued_work@.len(),
                forall|g: GenId| #[trigger] seen.dom_spec().contains(g) ==> to_cancel@.contains(g),
                forall|j: int|
                    0 <= j < qi && (#[trigger] self.queued_work@[j]) < next ==> to_cancel@.contains(
                        self.queued_work@[j],
                    ),
            decreases self.queued_work@.len() - qi,
        {
            if let Some(&g) = self.queued_work.get(qi) {
                let ghost prev = to_cancel@;
                let ghost prev_seen = seen.dom_spec();
                proof {
                    assert(forall|x: GenId| #[trigger] prev_seen.contains(x) ==> prev.contains(x));
                }
                if g < next && !seen.contains_key(&g) {
                    let _ = seen.insert(g, true);
                    to_cancel.push(g);
                    proof {
                        assert forall|x: GenId| #[trigger] seen.dom_spec().contains(x) implies to_cancel@.contains(x) by {
                            if x == g {
                                assert(to_cancel@[prev.len() as int] == g);
                            } else {
                                assert(prev_seen.contains(x));
                                assert(prev.contains(x));
                                let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                                assert(to_cancel@[m] == x);
                            }
                        };
                        assert forall|j: int|
                            0 <= j < qi && (#[trigger] self.queued_work@[j]) < next implies to_cancel@
                            .contains(self.queued_work@[j]) by {
                            let x = self.queued_work@[j];
                            let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                            assert(to_cancel@[m] == x);
                        };
                        assert(to_cancel@[prev.len() as int] == g);
                    }
                }
            }
            qi = qi + 1;
        }
        let mut si: usize = 0;
        while si < self.stash.len()
            invariant
                self.inv(),
                seen.wf(),
                0 <= si <= self.stash.keys_spec().len(),
                forall|g: GenId| #[trigger] seen.dom_spec().contains(g) ==> to_cancel@.contains(g),
                forall|j: int|
                    0 <= j < self.queued_work@.len() && (#[trigger] self.queued_work@[j]) < next
                        ==> to_cancel@.contains(self.queued_work@[j]),
                forall|j: int|
                    0 <= j < si && (#[trigger] self.stash.keys_spec()[j]).0 < next ==> to_cancel@
                        .contains(self.stash.keys_spec()[j].0),
            decreases self.stash.keys_spec().len() - si,
        {
            let g = self.stash.key_at(si).0;
            let ghost prev = to_cancel@;
            let ghost prev_seen = seen.dom_spec();
            proof {
                assert(forall|x: GenId| #[trigger] prev_seen.contains(x) ==> prev.contains(x));
            }
            if g < next && !seen.contains_key(&g) {
                let _ = seen.insert(g, true);
                to_cancel.push(g);
                proof {
                    assert forall|x: GenId| #[trigger] seen.dom_spec().contains(x) implies to_cancel@.contains(x) by {
                        if x == g {
                            assert(to_cancel@[prev.len() as int] == g);
                        } else {
                            assert(prev_seen.contains(x));
                            assert(prev.contains(x));
                            let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                            assert(to_cancel@[m] == x);
                        }
                    };
                    assert forall|j: int|
                        0 <= j < self.queued_work@.len() && (#[trigger] self.queued_work@[j]) < next
                        implies to_cancel@.contains(self.queued_work@[j]) by {
                        let x = self.queued_work@[j];
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(to_cancel@[m] == x);
                    };
                    assert forall|j: int|
                        0 <= j < si && (#[trigger] self.stash.keys_spec()[j]).0 < next
                        implies to_cancel@.contains(self.stash.keys_spec()[j].0) by {
                        let x = self.stash.keys_spec()[j].0;
                        let m = choose|m: int| 0 <= m < prev.len() && prev[m] == x;
                        assert(to_cancel@[m] == x);
                    };
                    assert(to_cancel@[prev.len() as int] == g);
                }
            }
            si = si + 1;
        }
        proof {
            assert forall|g: GenId, k: WorkerKey|
                self.stash.dom_spec().contains((g, k)) && g < next implies to_cancel@.contains(g) by {
                let idx = choose|j: int|
                    0 <= j < self.stash.keys_spec().len() && self.stash.keys_spec()[j] == (g, k);
                assert(self.stash.keys_spec()[idx].0 < next);
            };
        }
        let mut ci: usize = 0;
        while ci < to_cancel.len()
            invariant
                self.inv(),
                self.outputs == old(self).outputs,
                self.drained_below == old(self).drained_below,
                self.retired == old(self).retired,
                self.drained == old(self).drained,
                0 <= ci <= to_cancel@.len(),
                forall|j: int|
                    0 <= j < self.queued_work@.len() && (#[trigger] self.queued_work@[j]) < next
                        ==> to_cancel@.contains(self.queued_work@[j]),
                forall|g: GenId, k: WorkerKey|
                    self.stash.dom_spec().contains((g, k)) && g < next ==> to_cancel@.contains(g),
                forall|j: int|
                    0 <= j < ci ==> {
                        let g = #[trigger] to_cancel@[j];
                        &&& self.spec_is_bg_cancelled(g)
                        &&& !self.queued_work@.contains(g)
                        &&& forall|k: WorkerKey| !self.stash.dom_spec().contains((g, k))
                    },
            decreases to_cancel@.len() - ci,
        {
            let g = to_cancel[ci];
            self.cancel_background(g);
            ci = ci + 1;
        }
        proof {
            assert forall|i: int|
                0 <= i < self.queued_work@.len() implies self.queued_work@[i] >= next by {
                if self.queued_work@[i] < next {
                    let g = self.queued_work@[i];
                    assert(to_cancel@.contains(g));
                    let j = choose|j: int| 0 <= j < to_cancel@.len() && to_cancel@[j] == g;
                    assert(!self.queued_work@.contains(to_cancel@[j]));
                }
            };
            assert forall|g: GenId, k: WorkerKey|
                self.stash.dom_spec().contains((g, k)) implies g >= next by {
                if g < next {
                    assert(to_cancel@.contains(g));
                    let j = choose|j: int| 0 <= j < to_cancel@.len() && to_cancel@[j] == g;
                    assert(!self.stash.dom_spec().contains((to_cancel@[j], k)));
                }
            };
        }
        if next > self.min_bg_gen {
            self.min_bg_gen = next;
        }
        self.prune_bg_cancelled_below_watermarks();
    }

    /// Cancels and retires `generation` and registers a drain waiter so the caller can wait until
    /// every active `Work`, queued `Work`, `stash` entry, and `default_instances` entry of
    /// `generation` has dropped.
    pub fn cancel_and_drain(&mut self, generation: GenId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).spec_is_bg_cancelled(generation),
            final(self).spec_is_retired(generation),
            forall|g2: GenId| g2 != generation ==> (
                final(self).spec_is_retired(g2) <==> old(self).spec_is_retired(g2)
            ),
            forall|g2: GenId| final(self).spec_is_drained(g2) <==> old(self).spec_is_drained(g2),
            !final(self).queued_work@.contains(generation),
            forall|k: WorkerKey| !final(self).stash.dom_spec().contains((generation, k)),
    {
        let already_bg = self.is_bg_cancelled(generation);
        let already_retired = self.is_retired(generation);
        let already_drained = self.is_drained(generation);
        if !already_bg {
            let _ = self.bg_cancelled.insert(generation, true);
        }
        if !already_retired {
            let _ = self.retired.insert(generation, true);
        }
        self.purge_queued_for(generation);
        self.purge_stash_for(generation);
        self.purge_completed_for(generation);
        self.purge_renew_for(generation);
        if !already_drained {
            self.pending_drains.push(generation);
        }
    }

    /// Enqueues a high-priority `Renew` replacing `runner`'s default capture pair with
    /// `generation`. Refused if `generation` is retired or drained.
    pub fn enqueue_renew(&mut self, runner: RunnerId, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            ok <==> (!old(self).spec_is_retired(generation)
                && !old(self).spec_is_drained(generation)),
            ok ==> final(self).renew_pending@.len() == old(self).renew_pending@.len() + 1,
    {
        if self.is_retired(generation) || self.is_drained(generation) {
            return false;
        }
        self.renew_pending.push_back((runner, generation));
        true
    }

    /// Executes a specific pending `Renew(runner, generation)` immediately, updating
    /// `default_instances[runner]`.
    pub fn run_renew_for(&mut self, runner: RunnerId, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        let mut kept: FifoQueue<(RunnerId, GenId)> = FifoQueue::new();
        let mut matched = false;
        let mut i: usize = 0;
        while i < self.renew_pending.len()
            invariant
                self.inv(),
                kept.wf(),
                0 <= i <= self.renew_pending@.len(),
                forall|j: int|
                    0 <= j < kept@.len() ==> {
                        let g = (#[trigger] kept@[j]).1;
                        !self.spec_is_retired(g) && !self.spec_is_drained(g)
                    },
                matched ==> !self.spec_is_retired(generation)
                    && !self.spec_is_drained(generation),
            decreases self.renew_pending@.len() - i,
        {
            if let Some(&item) = self.renew_pending.get(i) {
                if !matched && item.0 == runner && item.1 == generation {
                    matched = true;
                } else {
                    kept.push_back(item);
                }
            }
            i = i + 1;
        }
        if matched {
            self.renew_pending = kept;
            let _ = self.default_instances.insert(runner, generation);
            return true;
        }
        false
    }

    /// Completes a specific pending `DrainGeneration(generation)` once zero capture-thread leases
    /// of `generation` remain held.
    pub fn complete_drain_for(&mut self, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|g2: GenId| final(self).spec_is_retired(g2) <==> old(self).spec_is_retired(g2),
            ok ==> (
                old(self).spec_is_retired(generation)
                    && !old(self).spec_gen_lease_held(generation)
                    && final(self).spec_is_drained(generation)
                    && !final(self).spec_gen_lease_held(generation)
                    && (forall|g2: GenId| g2 != generation ==> (
                        final(self).spec_is_drained(g2) <==> old(self).spec_is_drained(g2)
                    ))
            ),
            !ok ==> (forall|g2: GenId| final(self).spec_is_drained(g2) <==> old(self).spec_is_drained(g2)),
    {
        if !self.is_retired(generation) || self.gen_lease_held(generation) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.pending_drains.len()
            invariant
                *self == *old(self),
                self.inv(),
                self.spec_is_retired(generation),
                !self.spec_gen_lease_held(generation),
                0 <= i <= self.pending_drains@.len(),
            decreases self.pending_drains@.len() - i,
        {
            if self.pending_drains[i] == generation {
                let _ = self.pending_drains.remove(i);
                if !self.is_drained(generation) {
                    let _ = self.drained.insert(generation, true);
                    let ghost after_insert = *self;
                    self.compact_drained();
                    proof {
                        assert forall|g2: GenId|
                            self.spec_is_retired(g2) <==> old(self).spec_is_retired(g2) by {
                            assert(self.spec_is_retired(g2) <==> after_insert.spec_is_retired(g2));
                        };
                        assert forall|g2: GenId|
                            g2 != generation implies (
                                self.spec_is_drained(g2) <==> old(self).spec_is_drained(g2)
                            ) by {
                            assert(self.spec_is_drained(g2) <==> after_insert.spec_is_drained(g2));
                        };
                    }
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Starts a specific queued background `Work` for `generation` when no `active_work` is
    /// running and no high-priority `Renew` is pending.
    pub fn start_bg_work_for(&mut self, generation: GenId) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            ok ==> old(self).renew_pending@.len() == 0,
    {
        if self.active_work.is_some() || !self.renew_pending.is_empty() {
            return false;
        }
        let mut kept: FifoQueue<GenId> = FifoQueue::new();
        let mut matched = false;
        let mut i: usize = 0;
        while i < self.queued_work.len()
            invariant
                self.inv(),
                kept.wf(),
                self.active_work.is_none(),
                self.renew_pending@.len() == 0,
                0 <= i <= self.queued_work@.len(),
                forall|j: int|
                    0 <= j < kept@.len() ==> (
                        self.queued_work@.contains(#[trigger] kept@[j])
                            && !self.spec_is_bg_cancelled(kept@[j])
                    ),
                matched ==> !self.spec_is_bg_cancelled(generation)
                    && !self.spec_is_drained(generation),
            decreases self.queued_work@.len() - i,
        {
            if let Some(&item) = self.queued_work.get(i) {
                if !matched && item == generation {
                    matched = true;
                } else {
                    kept.push_back(item);
                }
            }
            i = i + 1;
        }
        if matched {
            self.queued_work = kept;
            self.active_work = Some(generation);
            return true;
        }
        false
    }

    /// Dispatches the next action for the capture thread.
    ///
    /// Priority contract (`RenewPreemptsColdCapture`): any pending `Renew` ALWAYS executes before
    /// starting or advancing background cold captures; any ready `DrainGeneration` whose leases
    /// are completely gone completes before starting new background work.
    pub fn dispatch_next(&mut self) -> (action: CaptureAction)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            forall|g2: GenId| final(self).spec_is_retired(g2) <==> old(self).spec_is_retired(g2),
            old(self).renew_pending@.len() > 0 ==> matches!(action, CaptureAction::RunRenew { .. }),
            match action {
                CaptureAction::CompleteDrain { generation } => {
                    &&& old(self).spec_is_retired(generation)
                    &&& !old(self).spec_gen_lease_held(generation)
                    &&& final(self).spec_is_drained(generation)
                    &&& !final(self).spec_gen_lease_held(generation)
                    &&& forall|g2: GenId| g2 != generation ==> (
                        final(self).spec_is_drained(g2) <==> old(self).spec_is_drained(g2)
                    )
                }
                _ => forall|g2: GenId|
                    final(self).spec_is_drained(g2) <==> old(self).spec_is_drained(g2),
            },
    {
        // Priority 1: high-priority `Renew` always preempts background cold captures.
        if !self.renew_pending.is_empty() {
            let Some((runner, generation)) = self.renew_pending.pop_front() else {
                return CaptureAction::Idle;
            };
            let _ = self.default_instances.insert(runner, generation);
            return CaptureAction::RunRenew { runner, generation };
        }

        // Priority 2: complete any pending `DrainGeneration` whose capture-thread leases are zero.
        let mut idx: usize = 0;
        while idx < self.pending_drains.len()
            invariant
                *self == *old(self),
                self.inv(),
                self.outputs == old(self).outputs,
                old(self).renew_pending@.len() == 0,
                0 <= idx <= self.pending_drains@.len(),
            decreases self.pending_drains@.len() - idx,
        {
            let g = self.pending_drains[idx];
            // Guard (`DrainBeforeWorkDropped`): never complete a drain while any lease of `g`
            // remains held in active work, queued work, stash, or default instances.
            if self.is_retired(g) && !self.gen_lease_held(g) {
                let _ = self.pending_drains.remove(idx);
                if !self.is_drained(g) {
                    let _ = self.drained.insert(g, true);
                    let ghost after_insert = *self;
                    self.compact_drained();
                    proof {
                        assert forall|g2: GenId|
                            self.spec_is_retired(g2) <==> old(self).spec_is_retired(g2) by {
                            assert(self.spec_is_retired(g2) <==> after_insert.spec_is_retired(g2));
                        };
                        assert forall|g2: GenId|
                            g2 != g implies (
                                self.spec_is_drained(g2) <==> old(self).spec_is_drained(g2)
                            ) by {
                            assert(self.spec_is_drained(g2) <==> after_insert.spec_is_drained(g2));
                        };
                    }
                }
                return CaptureAction::CompleteDrain { generation: g };
            }
            idx = idx + 1;
        }

        // Priority 3: continue active background work or start the next queued work.
        if let Some(active) = self.active_work {
            return CaptureAction::RunBgBucket { generation: active };
        }
        if !self.queued_work.is_empty() {
            let Some(next_gen) = self.queued_work.pop_front() else {
                return CaptureAction::Idle;
            };
            self.active_work = Some(next_gen);
            return CaptureAction::StartBgWork { generation: next_gen };
        }
        CaptureAction::Idle
    }

    /// Records completion of one background bucket capture on the capture thread.
    ///
    /// Guard (`StaleBackgroundInstall`): refuses to stash any result for a generation whose
    /// background work was cancelled.
    pub fn finish_bg_capture(
        &mut self,
        generation: GenId,
        key: WorkerKey,
        has_graph: bool,
    ) -> (outcome: StashOutcome)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            old(self).spec_is_bg_cancelled(generation) ==> (
                outcome == StashOutcome::DroppedCancelled
                    && !final(self).stash.dom_spec().contains((generation, key))
            ),
            outcome == StashOutcome::Stashed ==> (
                !old(self).spec_is_bg_cancelled(generation)
                    && final(self).stash.dom_spec().contains((generation, key))
            ),
    {
        if self.is_bg_cancelled(generation) {
            return StashOutcome::DroppedCancelled;
        }
        let _ = self.stash.insert((generation, key), has_graph);
        let _ = self.completed.insert((generation, key), true);
        StashOutcome::Stashed
    }

    /// Marks `active_work` finished and dropped on the capture thread, releasing its `Work` and
    /// `Work::instances` region leases.
    pub fn finish_active_work(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            final(self).active_work.is_none(),
    {
        self.active_work = None;
    }

    /// Worker thread handles `Job::Captured` for `(generation, key)`.
    ///
    /// Guard (`StaleBackgroundInstall`): if `generation` is background-cancelled, drops any
    /// stashed result without approving installation.
    pub fn take_for_install(
        &mut self,
        generation: GenId,
        key: WorkerKey,
    ) -> (decision: InstallDecision)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            old(self).spec_is_bg_cancelled(generation) ==> (
                decision == InstallDecision::DropCancelled
            ),
            matches!(decision, InstallDecision::Install { .. }) ==> (
                !old(self).spec_is_bg_cancelled(generation)
                    && final(self).readiness_ready.dom_spec().contains((generation, key))
            ),
    {
        if self.is_bg_cancelled(generation) {
            let _ = self.stash.remove(&(generation, key));
            return InstallDecision::DropCancelled;
        }
        match self.stash.remove(&(generation, key)) {
            Some(has_graph) => {
                let _ = self.readiness_ready.insert((generation, key), true);
                InstallDecision::Install { has_graph }
            }
            None => InstallDecision::AlreadyConsumed,
        }
    }

    /// Worker thread requests an uncaptured cold bucket on demand (`ensure_captured`).
    /// Pops from `stash` if background capture already finished it (marking it ready); otherwise
    /// instructs the worker to issue high-priority `CaptureNow` without prematurely marking the
    /// bucket ready before synchronous capture succeeds (`mark_ready` records readiness after
    /// installation).
    pub fn on_demand_capture(
        &mut self,
        generation: GenId,
        key: WorkerKey,
    ) -> (decision: OnDemandDecision)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            final(self).drained_below == old(self).drained_below,
            final(self).retired == old(self).retired,
            final(self).drained == old(self).drained,
            old(self).spec_is_retired(generation) ==> (
                decision == OnDemandDecision::Retired
            ),
            matches!(decision, OnDemandDecision::CaptureNow) ==> (
                !old(self).spec_is_retired(generation)
                    && final(self).readiness_ready == old(self).readiness_ready
            ),
    {
        if self.is_retired(generation) {
            return OnDemandDecision::Retired;
        }
        if let Some(has_graph) = self.stash.remove(&(generation, key)) {
            let _ = self.completed.insert((generation, key), true);
            let _ = self.readiness_ready.insert((generation, key), true);
            return OnDemandDecision::FromStash { has_graph };
        }
        // Mark `completed` so concurrent background capture does not duplicate work, while leaving
        // `readiness_ready` untouched until synchronous `CaptureNow` actually installs the graph.
        let _ = self.completed.insert((generation, key), true);
        OnDemandDecision::CaptureNow
    }

    /// Attempts to complete any pending `DrainGeneration` whose capture-thread leases are zero,
    /// returning the list of generations drained in this step.
    pub fn flush_drains(&mut self) -> (completed_drains: Vec<GenId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|i: int|
                0 <= i < completed_drains@.len() ==> {
                    let g = #[trigger] completed_drains@[i];
                    final(self).spec_is_drained(g) && !final(self).spec_gen_lease_held(g)
                },
    {
        let mut done: Vec<GenId> = Vec::new();
        let mut kept: Vec<GenId> = Vec::new();
        let mut i: usize = 0;
        while i < self.pending_drains.len()
            invariant
                self.inv(),
                0 <= i <= self.pending_drains@.len(),
                forall|j: int|
                    0 <= j < done@.len() ==> {
                        let g = #[trigger] done@[j];
                        self.spec_is_drained(g) && !self.spec_gen_lease_held(g)
                    },
            decreases self.pending_drains@.len() - i,
        {
            let g = self.pending_drains[i];
            if self.is_retired(g) && !self.gen_lease_held(g) {
                if !self.is_drained(g) {
                    let _ = self.drained.insert(g, true);
                    self.compact_drained();
                }
                done.push(g);
            } else {
                kept.push(g);
            }
            i = i + 1;
        }
        self.pending_drains = kept;
        done
    }

    /// Behavioral step relation for [`Self::step`] covering every [`CaptureInput`] variant.
    pub open(in crate::graph_lease) spec fn spec_step_out(
        pre: Self,
        post: Self,
        input: CaptureInput,
        out: CaptureOutput,
    ) -> bool {
        match input {
            CaptureInput::RegisterInstance { runner, generation } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::Ack => !pre.spec_is_retired(generation)
                        && !pre.spec_is_drained(generation)
                        && post.default_instances.dom_spec().contains(runner)
                        && post.default_instances.map_view()[runner] == generation,
                    CaptureOutput::Refused => pre.spec_is_retired(generation)
                        || pre.spec_is_drained(generation),
                    _ => false,
                }
            }
            CaptureInput::BeginReadiness { generation, .. } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& post.readiness_order.dom_spec().contains(generation)
                &&& !post.readiness_failed.dom_spec().contains(generation)
            }
            CaptureInput::SubmitWork { generation } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::Ack => !pre.spec_is_bg_cancelled(generation)
                        && !pre.spec_is_retired(generation)
                        && !pre.spec_is_drained(generation),
                    CaptureOutput::Refused => pre.spec_is_bg_cancelled(generation)
                        || pre.spec_is_retired(generation)
                        || pre.spec_is_drained(generation),
                    _ => false,
                }
            }
            CaptureInput::CancelBackgroundOlderThan { next } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& post.min_bg_gen >= next
                &&& (forall|g: GenId| g < next ==> post.spec_is_bg_cancelled(g))
                &&& (forall|i: int| 0 <= i < post.queued_work@.len() ==> post.queued_work@[i] >= next)
                &&& (forall|g: GenId, k: WorkerKey| post.stash.dom_spec().contains((g, k)) ==> g >= next)
            }
            CaptureInput::CancelAndDrain { generation } => {
                &&& out == CaptureOutput::Ack
                &&& post.spec_is_bg_cancelled(generation)
                &&& post.spec_is_retired(generation)
                &&& (forall|g: GenId| g != generation ==> (post.spec_is_retired(g) <==> pre.spec_is_retired(g)))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& !post.queued_work@.contains(generation)
                &&& (forall|k: WorkerKey| !post.stash.dom_spec().contains((generation, k)))
            }
            CaptureInput::EnqueueRenew { generation, .. } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::Ack => post.renew_pending@.len() == pre.renew_pending@.len() + 1
                        && !pre.spec_is_retired(generation)
                        && !pre.spec_is_drained(generation),
                    CaptureOutput::Refused => pre.spec_is_retired(generation)
                        || pre.spec_is_drained(generation),
                    _ => false,
                }
            }
            CaptureInput::DispatchNext => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& match out {
                    CaptureOutput::Action(action) => {
                        &&& (pre.renew_pending@.len() > 0 ==> matches!(action, CaptureAction::RunRenew { .. }))
                        &&& match action {
                            CaptureAction::CompleteDrain { generation } => {
                                &&& pre.spec_is_retired(generation)
                                &&& !pre.spec_gen_lease_held(generation)
                                &&& post.spec_is_drained(generation)
                                &&& !post.spec_gen_lease_held(generation)
                                &&& (forall|g: GenId| g != generation ==> (
                                    post.spec_is_drained(g) <==> pre.spec_is_drained(g)
                                ))
                            }
                            _ => forall|g: GenId|
                                post.spec_is_drained(g) <==> pre.spec_is_drained(g),
                        }
                    }
                    _ => false,
                }
            }
            CaptureInput::FinishBgCapture { generation, runner, bucket, .. } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::Stashed(outcome) => {
                        &&& (pre.spec_is_bg_cancelled(generation) ==> (
                            outcome == StashOutcome::DroppedCancelled
                                && !post.stash.dom_spec().contains((generation, (runner, bucket)))
                        ))
                        &&& (outcome == StashOutcome::Stashed ==> (
                            !pre.spec_is_bg_cancelled(generation)
                                && post.stash.dom_spec().contains((generation, (runner, bucket)))
                        ))
                    }
                    _ => false,
                }
            }
            CaptureInput::FinishActiveWork => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& post.active_work.is_none()
            }
            CaptureInput::TakeForInstall { generation, runner, bucket } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::Install(decision) => {
                        &&& (pre.spec_is_bg_cancelled(generation)
                            ==> decision == InstallDecision::DropCancelled)
                        &&& (matches!(decision, InstallDecision::Install { .. }) ==> (
                            !pre.spec_is_bg_cancelled(generation)
                                && post.readiness_ready.dom_spec().contains((generation, (runner, bucket)))
                        ))
                    }
                    _ => false,
                }
            }
            CaptureInput::OnDemandCapture { generation, .. } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& match out {
                    CaptureOutput::OnDemand(decision) => {
                        &&& (pre.spec_is_retired(generation)
                            ==> decision == OnDemandDecision::Retired)
                        &&& (matches!(decision, OnDemandDecision::CaptureNow) ==> (
                            !pre.spec_is_retired(generation)
                                && post.readiness_ready == pre.readiness_ready
                        ))
                    }
                    _ => false,
                }
            }
            CaptureInput::FailReadiness { generation } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& post.readiness_failed.dom_spec().contains(generation)
            }
            CaptureInput::ForgetReadiness { generation } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& !post.readiness_order.dom_spec().contains(generation)
                &&& !post.readiness_failed.dom_spec().contains(generation)
            }
            CaptureInput::PauseCold { below } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& post.committed_gen == pre.committed_gen
                &&& (forall|g: GenId| g < below ==> post.spec_is_cold_blocked(g))
                &&& (forall|g: GenId|
                    pre.spec_is_cold_blocked(g) ==> post.spec_is_cold_blocked(g))
            }
            CaptureInput::ResumeCold { generation, commit } => {
                &&& (forall|g: GenId| post.spec_is_retired(g) <==> pre.spec_is_retired(g))
                &&& (forall|g: GenId| post.spec_is_drained(g) <==> pre.spec_is_drained(g))
                &&& out == CaptureOutput::Ack
                &&& (commit ==> (
                    post.committed_gen >= generation
                        && post.committed_gen >= pre.committed_gen
                        && (forall|g: GenId| g < generation ==> post.spec_is_cold_blocked(g))
                        && match post.paused_below {
                            Some(p) => p > generation,
                            None => true,
                        }
                ))
                &&& (!commit ==> (
                    post.committed_gen == pre.committed_gen
                        && (pre.paused_below == Some(generation) ==> (
                            post.paused_below.is_none()
                                && (forall|g: GenId|
                                    g >= pre.committed_gen && !pre.spec_is_retired(g)
                                        ==> !post.spec_is_cold_blocked(g))
                        ))
                        && (pre.paused_below != Some(generation)
                            ==> post.paused_below == pre.paused_below)
                ))
            }
        }
    }

    /// Steps one [`CaptureInput`] synchronously and returns its [`CaptureOutput`].
    pub fn step(&mut self, input: CaptureInput) -> (out: CaptureOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            Self::spec_step_out(*old(self), *final(self), input, out),
    {
        match input {
            CaptureInput::RegisterInstance { runner, generation } => {
                if self.register_instance(runner, generation) {
                    CaptureOutput::Ack
                } else {
                    CaptureOutput::Refused
                }
            }
            CaptureInput::BeginReadiness {
                generation,
                order,
                fresh,
                foreground,
            } => {
                self.begin_readiness(generation, order, fresh, foreground);
                CaptureOutput::Ack
            }
            CaptureInput::SubmitWork { generation } => {
                if self.submit_work(generation) {
                    CaptureOutput::Ack
                } else {
                    CaptureOutput::Refused
                }
            }
            CaptureInput::CancelBackgroundOlderThan { next } => {
                self.cancel_background_older_than(next);
                CaptureOutput::Ack
            }
            CaptureInput::CancelAndDrain { generation } => {
                self.cancel_and_drain(generation);
                CaptureOutput::Ack
            }
            CaptureInput::EnqueueRenew { runner, generation } => {
                if self.enqueue_renew(runner, generation) {
                    CaptureOutput::Ack
                } else {
                    CaptureOutput::Refused
                }
            }
            CaptureInput::DispatchNext => CaptureOutput::Action(self.dispatch_next()),
            CaptureInput::FinishBgCapture {
                generation,
                runner,
                bucket,
                has_graph,
            } => CaptureOutput::Stashed(self.finish_bg_capture(
                generation,
                (runner, bucket),
                has_graph,
            )),
            CaptureInput::FinishActiveWork => {
                self.finish_active_work();
                CaptureOutput::Ack
            }
            CaptureInput::TakeForInstall {
                generation,
                runner,
                bucket,
            } => CaptureOutput::Install(self.take_for_install(generation, (runner, bucket))),
            CaptureInput::OnDemandCapture {
                generation,
                runner,
                bucket,
            } => CaptureOutput::OnDemand(self.on_demand_capture(generation, (runner, bucket))),
            CaptureInput::FailReadiness { generation } => {
                self.fail_readiness(generation);
                CaptureOutput::Ack
            }
            CaptureInput::ForgetReadiness { generation } => {
                self.forget_readiness(generation);
                CaptureOutput::Ack
            }
            CaptureInput::PauseCold { below } => {
                self.pause_cold(below);
                CaptureOutput::Ack
            }
            CaptureInput::ResumeCold { generation, commit } => {
                let _ = self.resume_cold(generation, commit);
                CaptureOutput::Ack
            }
        }
    }
}

impl Default for CaptureCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for CaptureCoordinator {
    type Input = CaptureInput;
    type Output = CaptureOutput;

    closed spec fn inv(&self) -> bool {
        &&& self.queued_work.wf()
        &&& self.renew_pending.wf()
        &&& self.default_instances.wf()
        &&& self.stash.wf()
        &&& self.completed.wf()
        &&& self.bg_cancelled.wf()
        &&& self.retired.wf()
        &&& self.drained.wf()
        &&& self.readiness_order.wf()
        &&& self.readiness_fresh.wf()
        &&& self.readiness_foreground.wf()
        &&& self.readiness_ready.wf()
        &&& self.readiness_failed.wf()
        &&& self.outputs.wf()
        &&& self.spec_no_stale_stash()
        &&& self.spec_no_cancelled_queued()
        &&& self.spec_retired_subset_bg_cancelled()
        &&& self.spec_drained_subset_retired()
        &&& self.spec_drained_holds_no_lease()
        &&& self.spec_renew_valid()
        &&& self.spec_history_compacted()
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
        let ghost post_step = *self;
        self.outputs.push_back(out);
        proof {
            assert(self.outputs.view().drop_last() =~= old(self).outputs.view());
            assert(self.outputs.view().last() == out);
            assert forall|g: GenId|
                #[trigger] self.spec_is_cold_blocked(g)
                implies post_step.spec_is_cold_blocked(g) by {};
            assert forall|g: GenId|
                post_step.spec_is_cold_blocked(g)
                implies #[trigger] self.spec_is_cold_blocked(g) by {};
            assert(Self::spec_step_out(*old(self), *self, input, out));
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!
