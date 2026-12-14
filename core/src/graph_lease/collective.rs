//! Verus-verified cluster-wide GPU collective execution lease arbiter (`CollectiveLease`).
//!
//! Prevents GPU-side AB-BA hardware deadlocks across overlapping multi-GPU (`world_size >= 2`)
//! collective execution groups (co-resident `Serving` + `Draining` epochs, rollbacks, canary
//! trials, `Drain(complete=true)`, cross-binary separate-process epochs, `ExpertUnion` coupled
//! groups, and cross-process multi-GPU sanitizers).
//!
//! # Verified Safety Invariants
//!
//! 1. **Exclusive Disjointness (`inv_exclusive_disjoint`)**: No two `Exclusive`/`Revoking` holders
//!    overlap on any GPU, and no `ActiveStep` overlaps any `Exclusive`/`Revoking` holder.
//! 2. **Active Step Pairwise Disjointness (`inv_active_disjoint`)**: Every pair of concurrently
//!    granted `ActiveStep` leases owns pairwise disjoint physical GPU sets (`D(s1) ∩ D(s2) == ∅`),
//!    mathematically eliminating every multi-GPU collective cycle of length `k >= 2` in `G_GPU`.
//! 3. **Single-Step Contended Ownership (`inv_steps_valid`)**: Every active or waiting step lease
//!    belongs to a live `Contended` holder with matching owner and GPU set, and each contended
//!    holder has at most one active or waiting step at any instant.
//! 4. **Fair FIFO Head-of-Line Reservation**: `drain_waiters` scans waiting steps in FIFO order
//!    and reserves GPUs of blocked head-of-line requests so wide groups (e.g. `TP8`) never starve
//!    behind narrow groups (e.g. `DP0`/`DP1`), while disjoint narrow groups still run in parallel.
//! 5. **Zero Steady-State Overhead**: Whenever a `Contended` holder has no active/waiting steps
//!    and no other registered holder overlaps its GPUs, it is automatically promoted back to
//!    `Exclusive` (`GrantExclusive`).

use vstd::prelude::*;

use crate::machine::Machine;

verus! {

/// Connection/process identity owning one or more collective holders.
pub type OwnerId = u64;

/// Globally unique identifier for one registered multi-GPU collective holder.
pub type HolderId = u64;

/// Canonical physical GPU identifier across the cluster.
pub type GpuId = u64;

/// Current GPU collective ownership mode of a registered holder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolderMode {
    /// Sole owner of its GPU set: may issue overlapped GPU batches on the local fast path with
    /// zero per-step arbitration RPCs.
    Exclusive,
    /// An overlapping holder registered; this holder must stop starting new fast-path batches and
    /// report [`CollectiveLeaseInput::Yielded`] once its already-in-flight GPU batches complete.
    Revoking,
    /// Co-resident with at least one overlapping holder: must acquire a per-step exclusive lease
    /// (`AcquireStep` -> `StepGranted`) before launching GPU work and release it (`ReleaseStep`)
    /// only after every participating rank completes GPU execution.
    Contended,
}

/// One registered multi-GPU collective execution group tracked by [`CollectiveLease`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Holder {
    pub id: HolderId,
    pub owner: OwnerId,
    pub gpus: Vec<GpuId>,
    pub mode: HolderMode,
}

/// One active or queued per-step GPU collective lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepLease {
    pub holder: HolderId,
    pub owner: OwnerId,
    pub seq: u64,
    pub gpus: Vec<GpuId>,
}

/// Input events fed into [`CollectiveLease::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollectiveLeaseInput {
    /// Registers a multi-GPU collective holder over `gpus`.
    Register {
        owner: OwnerId,
        holder: HolderId,
        gpus: Vec<GpuId>,
    },
    /// Unregisters a holder once it has drained/parked or closed.
    Unregister {
        owner: OwnerId,
        holder: HolderId,
    },
    /// Confirms that a `Revoking` holder has drained all fast-path in-flight GPU batches.
    Yielded {
        owner: OwnerId,
        holder: HolderId,
    },
    /// Requests a per-step GPU collective lease for a `Contended` holder.
    AcquireStep {
        owner: OwnerId,
        holder: HolderId,
        seq: u64,
    },
    /// Releases an active step lease (after GPU completion on all ranks) or cancels a queued wait.
    ReleaseStep {
        owner: OwnerId,
        holder: HolderId,
        seq: u64,
    },
    /// Atomically removes all holders and step leases owned by a disconnected or killed owner.
    Disconnect {
        owner: OwnerId,
    },
}

/// Output commands emitted by [`CollectiveLease::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollectiveLeaseOutput {
    /// Acknowledgement of [`CollectiveLeaseInput::Register`] stating initial fast-path status.
    Registered {
        owner: OwnerId,
        holder: HolderId,
        exclusive: bool,
    },
    /// Instructs an `Exclusive` holder to drain in-flight fast-path batches and reply `Yielded`.
    RevokeExclusive {
        owner: OwnerId,
        holder: HolderId,
    },
    /// Promotes an uncontended `Contended` holder back to `Exclusive` fast-path ownership.
    GrantExclusive {
        owner: OwnerId,
        holder: HolderId,
    },
    /// Grants exclusive GPU collective execution for `(holder, seq)`.
    StepGranted {
        owner: OwnerId,
        holder: HolderId,
        seq: u64,
    },
}

/// Pure spec predicate: whether `gpu` appears in sequence `gpus`.
pub open spec fn spec_contains_gpu(gpus: Seq<GpuId>, gpu: GpuId) -> bool {
    exists|i: int| 0 <= i < gpus.len() && gpus[i] == gpu
}

/// Pure spec predicate: whether two GPU sets share at least one GPU.
pub open spec fn spec_gpus_overlap(a: Seq<GpuId>, b: Seq<GpuId>) -> bool {
    exists|i: int, j: int| 0 <= i < a.len() && 0 <= j < b.len() && a[i] == b[j]
}

/// Pure spec predicate: whether two GPU sets are pairwise disjoint.
pub open spec fn spec_gpus_disjoint(a: Seq<GpuId>, b: Seq<GpuId>) -> bool {
    !spec_gpus_overlap(a, b)
}

/// Pure spec predicate: whether `gpus` is strictly ascending (hence sorted and deduplicated).
pub open spec fn spec_strictly_sorted(gpus: Seq<GpuId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < gpus.len() ==> gpus[i] < gpus[j]
}

spec fn step_eq(a: StepLease, b: StepLease) -> bool {
    a.holder == b.holder && a.owner == b.owner && a.seq == b.seq && a.gpus@ == b.gpus@
}

spec fn holder_eq(a: Holder, b: Holder) -> bool {
    a.id == b.id && a.owner == b.owner && a.mode == b.mode && a.gpus@ == b.gpus@
}

proof fn lemma_disjoint_sym(a: Seq<GpuId>, b: Seq<GpuId>)
    requires
        spec_gpus_disjoint(a, b),
    ensures
        spec_gpus_disjoint(b, a),
{
    if spec_gpus_overlap(b, a) {
        let (bi, aj) = choose|bi: int, aj: int|
            0 <= bi < b.len() && 0 <= aj < a.len() && b[bi] == a[aj];
        assert(a[aj] == b[bi]);
        assert(spec_gpus_overlap(a, b));
    }
}

fn clone_gpus(gpus: &Vec<GpuId>) -> (res: Vec<GpuId>)
    ensures
        res@ == gpus@,
{
    let mut out: Vec<GpuId> = Vec::new();
    let mut i: usize = 0;
    while i < gpus.len()
        invariant
            0 <= i <= gpus.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == gpus@[k],
        decreases gpus.len() - i,
    {
        out.push(gpus[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= gpus@);
    }
    out
}

fn canonicalize_gpus(gpus: &Vec<GpuId>) -> (res: Vec<GpuId>)
    ensures
        spec_strictly_sorted(res@),
        forall|g: GpuId| spec_contains_gpu(res@, g) <==> spec_contains_gpu(gpus@, g),
        gpus@.len() > 0 ==> res@.len() > 0,
        gpus@.len() == 0 ==> res@.len() == 0,
{
    let mut out: Vec<GpuId> = Vec::new();
    let mut i: usize = 0;
    while i < gpus.len()
        invariant
            0 <= i <= gpus.len(),
            spec_strictly_sorted(out@),
            forall|g: GpuId|
                spec_contains_gpu(out@, g) <==> exists|k: int| 0 <= k < i && gpus@[k] == g,
            i > 0 ==> out@.len() > 0,
            i == 0 ==> out@.len() == 0,
        decreases gpus.len() - i,
    {
        let val = gpus[i];
        let mut pos: usize = 0;
        while pos < out.len() && out[pos] < val
            invariant
                0 <= pos <= out.len(),
                spec_strictly_sorted(out@),
                forall|k: int| 0 <= k < pos ==> out@[k] < val,
            decreases out.len() - pos,
        {
            pos = pos + 1;
        }
        let is_dup = pos < out.len() && out[pos] == val;
        if !is_dup {
            let ghost old_out = out@;
            let mut next: Vec<GpuId> = Vec::new();
            let mut j: usize = 0;
            while j < pos
                invariant
                    0 <= j <= pos <= out.len(),
                    next@.len() == j,
                    forall|k: int| 0 <= k < j ==> next@[k] == out@[k],
                decreases pos - j,
            {
                next.push(out[j]);
                j = j + 1;
            }
            next.push(val);
            while j < out.len()
                invariant
                    pos <= j <= out.len(),
                    next@.len() == j + 1,
                    forall|k: int| 0 <= k < pos ==> next@[k] == out@[k],
                    next@[pos as int] == val,
                    forall|k: int| pos <= k < j ==> next@[k + 1] == out@[k],
                decreases out.len() - j,
            {
                next.push(out[j]);
                j = j + 1;
            }
            out = next;
            proof {
                assert(spec_strictly_sorted(out@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < out@.len() implies out@[a] < out@[b] by {
                        if b < pos as int {
                            assert(out@[a] == old_out[a]);
                            assert(out@[b] == old_out[b]);
                        } else if b == pos as int {
                            assert(out@[a] == old_out[a]);
                            assert(out@[b] == val);
                        } else {
                            assert((pos as int) < old_out.len());
                            assert(old_out[pos as int] > val);
                            if a < pos as int {
                                assert(out@[a] == old_out[a]);
                                assert(out@[b] == old_out[b - 1]);
                                assert(old_out[a] < val);
                                if pos as int != b - 1 {
                                    assert(old_out[pos as int] < old_out[b - 1]);
                                }
                            } else if a == pos as int {
                                assert(out@[a] == val);
                                assert(out@[b] == old_out[b - 1]);
                                if pos as int != b - 1 {
                                    assert(old_out[pos as int] < old_out[b - 1]);
                                }
                            } else {
                                assert(out@[a] == old_out[a - 1]);
                                assert(out@[b] == old_out[b - 1]);
                            }
                        }
                    }
                };
                assert forall|g: GpuId|
                    spec_contains_gpu(out@, g) <==> exists|k: int| 0 <= k < i + 1 && gpus@[k] == g by {
                    if spec_contains_gpu(out@, g) {
                        let idx = choose|idx: int| 0 <= idx < out@.len() && out@[idx] == g;
                        if idx < pos as int {
                            assert(old_out[idx] == g);
                            assert(spec_contains_gpu(old_out, g));
                            let k = choose|k: int| 0 <= k < i && gpus@[k] == g;
                            assert(0 <= k < i + 1 && gpus@[k] == g);
                        } else if idx == pos as int {
                            assert(gpus@[i as int] == g);
                        } else {
                            assert(old_out[idx - 1] == g);
                            assert(spec_contains_gpu(old_out, g));
                            let k = choose|k: int| 0 <= k < i && gpus@[k] == g;
                            assert(0 <= k < i + 1 && gpus@[k] == g);
                        }
                    }
                    if exists|k: int| 0 <= k < i + 1 && gpus@[k] == g {
                        let k = choose|k: int| 0 <= k < i + 1 && gpus@[k] == g;
                        if k == i as int {
                            assert(out@[pos as int] == g);
                        } else {
                            assert(spec_contains_gpu(old_out, g));
                            let idx = choose|idx: int| 0 <= idx < old_out.len() && old_out[idx] == g;
                            if idx < pos as int {
                                assert(out@[idx] == g);
                            } else {
                                assert(out@[idx + 1] == g);
                            }
                        }
                    }
                };
            }
        } else {
            proof {
                assert forall|g: GpuId|
                    spec_contains_gpu(out@, g) <==> exists|k: int| 0 <= k < i + 1 && gpus@[k] == g by {
                    if spec_contains_gpu(out@, g) {
                        let k = choose|k: int| 0 <= k < i && gpus@[k] == g;
                        assert(0 <= k < i + 1 && gpus@[k] == g);
                    }
                    if exists|k: int| 0 <= k < i + 1 && gpus@[k] == g {
                        let k = choose|k: int| 0 <= k < i + 1 && gpus@[k] == g;
                        if k == i as int {
                            assert(out@[pos as int] == val);
                            assert(spec_contains_gpu(out@, g));
                        } else {
                            assert(spec_contains_gpu(out@, g));
                        }
                    }
                };
            }
        }
        i = i + 1;
    }
    out
}

fn gpus_overlap(a: &Vec<GpuId>, b: &Vec<GpuId>) -> (res: bool)
    ensures
        res <==> spec_gpus_overlap(a@, b@),
{
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a.len(),
            forall|ai: int, bj: int| 0 <= ai < i && 0 <= bj < b.len() ==> a@[ai] != b@[bj],
        decreases a.len() - i,
    {
        let mut j: usize = 0;
        while j < b.len()
            invariant
                0 <= j <= b.len(),
                0 <= i < a.len(),
                forall|bj: int| 0 <= bj < j ==> a@[i as int] != b@[bj],
            decreases b.len() - j,
        {
            if a[i] == b[j] {
                return true;
            }
            j = j + 1;
        }
        i = i + 1;
    }
    false
}

/// Verified cluster-wide GPU collective execution lease arbiter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectiveLease {
    holders: Vec<Holder>,
    active: Vec<StepLease>,
    waiting: Vec<StepLease>,
    outbox: Vec<CollectiveLeaseOutput>,
    outbox_head: usize,
}

impl Default for CollectiveLease {
    fn default() -> Self {
        Self::new()
    }
}

spec fn inv_holders_valid(holders: Seq<Holder>) -> bool {
    &&& forall|i: int| 0 <= i < holders.len() ==> {
        &&& (#[trigger] holders[i]).gpus@.len() > 0
        &&& spec_strictly_sorted(holders[i].gpus@)
    }
    &&& forall|i: int, j: int|
        0 <= i < holders.len() && 0 <= j < holders.len() && i != j ==>
            holders[i].id != holders[j].id
}

spec fn inv_exclusive_disjoint(holders: Seq<Holder>, active: Seq<StepLease>) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < holders.len() && 0 <= j < holders.len() && i != j
            && holders[i].mode != HolderMode::Contended
            && holders[j].mode != HolderMode::Contended
        ==> spec_gpus_disjoint(holders[i].gpus@, holders[j].gpus@)
    &&& forall|i: int, k: int|
        0 <= i < holders.len() && 0 <= k < active.len()
            && holders[i].mode != HolderMode::Contended
        ==> spec_gpus_disjoint(holders[i].gpus@, active[k].gpus@)
}

spec fn inv_active_disjoint(active: Seq<StepLease>) -> bool {
    forall|k1: int, k2: int|
        0 <= k1 < active.len() && 0 <= k2 < active.len() && k1 != k2 ==>
            spec_gpus_disjoint(active[k1].gpus@, active[k2].gpus@)
}

spec fn step_has_holder(holders: Seq<Holder>, s: StepLease) -> bool {
    exists|i: int|
        0 <= i < holders.len()
            && (#[trigger] holders[i]).id == s.holder
            && holders[i].owner == s.owner
            && holders[i].mode == HolderMode::Contended
            && holders[i].gpus@ == s.gpus@
}

spec fn inv_steps_in_holders(holders: Seq<Holder>, steps: Seq<StepLease>) -> bool {
    forall|k: int| 0 <= k < steps.len() ==> step_has_holder(holders, #[trigger] steps[k])
}

spec fn step_in_seq(seq: Seq<StepLease>, s: StepLease) -> bool {
    exists|k: int| 0 <= k < seq.len() && step_eq(#[trigger] seq[k], s)
}

spec fn holder_in_seq(seq: Seq<Holder>, h: Holder) -> bool {
    exists|k: int| 0 <= k < seq.len() && holder_eq(#[trigger] seq[k], h)
}

spec fn inv_steps_unique(steps: Seq<StepLease>) -> bool {
    forall|k1: int, k2: int|
        0 <= k1 < steps.len() && 0 <= k2 < steps.len() && k1 != k2 ==>
            steps[k1].holder != steps[k2].holder
}

spec fn inv_active_waiting_disjoint(active: Seq<StepLease>, waiting: Seq<StepLease>) -> bool {
    forall|a: int, w: int|
        0 <= a < active.len() && 0 <= w < waiting.len() ==>
            active[a].holder != waiting[w].holder
}

proof fn lemma_steps_in_holders_set_other(
    old_holders: Seq<Holder>,
    new_holders: Seq<Holder>,
    steps: Seq<StepLease>,
    changed_idx: int,
)
    requires
        inv_steps_in_holders(old_holders, steps),
        new_holders.len() == old_holders.len(),
        0 <= changed_idx < old_holders.len(),
        forall|i: int| 0 <= i < old_holders.len() && i != changed_idx ==> new_holders[i] == old_holders[i],
        forall|k: int| 0 <= k < steps.len() ==> steps[k].holder != old_holders[changed_idx].id,
    ensures
        inv_steps_in_holders(new_holders, steps),
{
    assert forall|k: int| 0 <= k < steps.len() implies step_has_holder(new_holders, #[trigger] steps[k]) by {
        let s = steps[k];
        assert(step_has_holder(old_holders, s));
        let i = choose|i: int|
            0 <= i < old_holders.len()
                && (#[trigger] old_holders[i]).id == s.holder
                && old_holders[i].owner == s.owner
                && old_holders[i].mode == HolderMode::Contended
                && old_holders[i].gpus@ == s.gpus@;
        assert(i != changed_idx);
        assert(new_holders[i] == old_holders[i]);
        assert(new_holders[i].id == s.holder);
    };
}

proof fn lemma_steps_in_holders_push_holder(
    old_holders: Seq<Holder>,
    new_holders: Seq<Holder>,
    steps: Seq<StepLease>,
)
    requires
        inv_steps_in_holders(old_holders, steps),
        new_holders.len() >= old_holders.len(),
        forall|i: int| 0 <= i < old_holders.len() ==> new_holders[i] == old_holders[i],
    ensures
        inv_steps_in_holders(new_holders, steps),
{
    assert forall|k: int| 0 <= k < steps.len() implies step_has_holder(new_holders, #[trigger] steps[k]) by {
        let s = steps[k];
        assert(step_has_holder(old_holders, s));
        let i = choose|i: int|
            0 <= i < old_holders.len()
                && (#[trigger] old_holders[i]).id == s.holder
                && old_holders[i].owner == s.owner
                && old_holders[i].mode == HolderMode::Contended
                && old_holders[i].gpus@ == s.gpus@;
        assert(new_holders[i] == old_holders[i]);
        assert(new_holders[i].id == s.holder);
    };
}

proof fn lemma_steps_in_holders_subset(
    holders: Seq<Holder>,
    old_steps: Seq<StepLease>,
    new_steps: Seq<StepLease>,
)
    requires
        inv_steps_in_holders(holders, old_steps),
        forall|k: int| 0 <= k < new_steps.len() ==> step_in_seq(old_steps, #[trigger] new_steps[k]),
    ensures
        inv_steps_in_holders(holders, new_steps),
{
    assert forall|k: int| 0 <= k < new_steps.len() implies step_has_holder(holders, #[trigger] new_steps[k]) by {
        let s = new_steps[k];
        assert(step_in_seq(old_steps, s));
        let old_k = choose|old_k: int|
            0 <= old_k < old_steps.len() && step_eq(#[trigger] old_steps[old_k], s);
        let os = old_steps[old_k];
        assert(step_has_holder(holders, os));
        let hi = choose|hi: int|
            0 <= hi < holders.len()
                && (#[trigger] holders[hi]).id == os.holder
                && holders[hi].owner == os.owner
                && holders[hi].mode == HolderMode::Contended
                && holders[hi].gpus@ == os.gpus@;
        assert(holders[hi].id == s.holder);
        assert(holders[hi].owner == s.owner);
        assert(holders[hi].mode == HolderMode::Contended);
        assert(holders[hi].gpus@ == s.gpus@);
    };
}

proof fn lemma_steps_in_holders_remap_filtered(
    old_holders: Seq<Holder>,
    new_holders: Seq<Holder>,
    steps: Seq<StepLease>,
    owner: OwnerId,
    only_holder: Option<HolderId>,
)
    requires
        inv_steps_in_holders(old_holders, steps),
        forall|k: int| 0 <= k < steps.len() ==> match only_holder {
            Some(hid) => !(steps[k].owner == owner && steps[k].holder == hid),
            None => steps[k].owner != owner,
        },
        forall|oi: int| 0 <= oi < old_holders.len() && (match only_holder {
            Some(hid) => !(old_holders[oi].owner == owner && old_holders[oi].id == hid),
            None => old_holders[oi].owner != owner,
        }) ==> holder_in_seq(new_holders, #[trigger] old_holders[oi]),
    ensures
        inv_steps_in_holders(new_holders, steps),
{
    assert forall|k: int| 0 <= k < steps.len() implies step_has_holder(new_holders, #[trigger] steps[k]) by {
        let s = steps[k];
        assert(step_has_holder(old_holders, s));
        let oi = choose|oi: int|
            0 <= oi < old_holders.len()
                && (#[trigger] old_holders[oi]).id == s.holder
                && old_holders[oi].owner == s.owner
                && old_holders[oi].mode == HolderMode::Contended
                && old_holders[oi].gpus@ == s.gpus@;
        assert(match only_holder {
            Some(hid) => !(old_holders[oi].owner == owner && old_holders[oi].id == hid),
            None => old_holders[oi].owner != owner,
        });
        assert(holder_in_seq(new_holders, old_holders[oi]));
        let ni = choose|ni: int|
            0 <= ni < new_holders.len() && holder_eq(#[trigger] new_holders[ni], old_holders[oi]);
        assert(new_holders[ni].id == s.holder);
        assert(new_holders[ni].owner == s.owner);
        assert(new_holders[ni].mode == HolderMode::Contended);
        assert(new_holders[ni].gpus@ == s.gpus@);
    };
}

impl CollectiveLease {
    /// Creates an empty arbiter with no registered holders and no active leases.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
    {
        Self {
            holders: Vec::new(),
            active: Vec::new(),
            waiting: Vec::new(),
            outbox: Vec::new(),
            outbox_head: 0,
        }
    }

    /// Registered multi-GPU collective holders.
    pub fn holders(&self) -> &[Holder] {
        self.holders.as_slice()
    }

    /// Currently active GPU collective step leases (pairwise GPU-disjoint).
    pub fn active_steps(&self) -> &[StepLease] {
        self.active.as_slice()
    }

    /// Queued step leases awaiting overlapping exclusive/active GPU leases to complete.
    pub fn waiting_steps(&self) -> &[StepLease] {
        self.waiting.as_slice()
    }

    /// Current mode of `holder`, if registered.
    pub fn holder_mode(&self, holder: HolderId) -> Option<HolderMode> {
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
            decreases self.holders.len() - i,
        {
            if self.holders[i].id == holder {
                return Some(self.holders[i].mode);
            }
            i = i + 1;
        }
        None
    }

    spec fn wf_inner(&self) -> bool {
        &&& self.outbox_head <= self.outbox@.len()
        &&& inv_holders_valid(self.holders@)
        &&& inv_exclusive_disjoint(self.holders@, self.active@)
        &&& inv_active_disjoint(self.active@)
        &&& inv_steps_in_holders(self.holders@, self.active@)
        &&& inv_steps_in_holders(self.holders@, self.waiting@)
        &&& inv_steps_unique(self.active@)
        &&& inv_steps_unique(self.waiting@)
        &&& inv_active_waiting_disjoint(self.active@, self.waiting@)
    }

    /// Full structural and safety invariant preserved by every transition.
    pub closed spec fn wf(&self) -> bool {
        self.wf_inner()
    }

    fn emit(&mut self, output: CollectiveLeaseOutput)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).holders@ == old(self).holders@,
            final(self).active@ == old(self).active@,
            final(self).waiting@ == old(self).waiting@,
    {
        self.outbox.push(output);
    }

    fn find_holder(&self, holder: HolderId) -> (res: Option<usize>)
        requires
            self.wf_inner(),
        ensures
            match res {
                Some(idx) => idx < self.holders@.len() && self.holders@[idx as int].id == holder,
                None => forall|i: int| 0 <= i < self.holders@.len() ==> self.holders@[i].id != holder,
            },
    {
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
                forall|k: int| 0 <= k < i ==> self.holders@[k].id != holder,
            decreases self.holders.len() - i,
        {
            if self.holders[i].id == holder {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn has_active_or_waiting(&self, holder: HolderId) -> (res: bool)
        requires
            self.wf_inner(),
        ensures
            res <==> (
                (exists|k: int| 0 <= k < self.active@.len() && self.active@[k].holder == holder)
                || (exists|k: int| 0 <= k < self.waiting@.len() && self.waiting@[k].holder == holder)
            ),
    {
        let mut i: usize = 0;
        while i < self.active.len()
            invariant
                0 <= i <= self.active.len(),
                forall|k: int| 0 <= k < i ==> self.active@[k].holder != holder,
            decreases self.active.len() - i,
        {
            if self.active[i].holder == holder {
                return true;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.waiting.len()
            invariant
                0 <= j <= self.waiting.len(),
                forall|k: int| 0 <= k < self.active.len() ==> self.active@[k].holder != holder,
                forall|k: int| 0 <= k < j ==> self.waiting@[k].holder != holder,
            decreases self.waiting.len() - j,
        {
            if self.waiting[j].holder == holder {
                return true;
            }
            j = j + 1;
        }
        false
    }

    fn overlaps_non_contended_holder(&self, gpus: &Vec<GpuId>) -> (res: bool)
        requires
            self.wf_inner(),
        ensures
            res <==> exists|i: int|
                0 <= i < self.holders@.len()
                    && self.holders@[i].mode != HolderMode::Contended
                    && spec_gpus_overlap(self.holders@[i].gpus@, gpus@),
    {
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
                forall|k: int| 0 <= k < i && self.holders@[k].mode != HolderMode::Contended ==>
                    spec_gpus_disjoint(self.holders@[k].gpus@, gpus@),
            decreases self.holders.len() - i,
        {
            if !matches!(self.holders[i].mode, HolderMode::Contended) {
                if gpus_overlap(&self.holders[i].gpus, gpus) {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    fn overlaps_active_step(&self, gpus: &Vec<GpuId>) -> (res: bool)
        requires
            self.wf_inner(),
        ensures
            res <==> exists|k: int|
                0 <= k < self.active@.len() && spec_gpus_overlap(self.active@[k].gpus@, gpus@),
    {
        let mut k: usize = 0;
        while k < self.active.len()
            invariant
                0 <= k <= self.active.len(),
                forall|idx: int| 0 <= idx < k ==> spec_gpus_disjoint(self.active@[idx].gpus@, gpus@),
            decreases self.active.len() - k,
        {
            if gpus_overlap(&self.active[k].gpus, gpus) {
                return true;
            }
            k = k + 1;
        }
        false
    }

    fn overlaps_other_holder(&self, skip: usize, gpus: &Vec<GpuId>) -> (res: bool)
        requires
            self.wf_inner(),
            skip < self.holders@.len(),
        ensures
            res <==> exists|i: int|
                0 <= i < self.holders@.len() && i != skip
                    && spec_gpus_overlap(self.holders@[i].gpus@, gpus@),
    {
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
                forall|k: int| 0 <= k < i && k != skip ==>
                    spec_gpus_disjoint(self.holders@[k].gpus@, gpus@),
            decreases self.holders.len() - i,
        {
            if i != skip && gpus_overlap(&self.holders[i].gpus, gpus) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Grants queued steps in fair FIFO order with head-of-line GPU reservation.
    fn drain_waiters(&mut self)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).holders@ == old(self).holders@,
            forall|k: int| 0 <= k < final(self).active@.len() ==>
                step_in_seq(old(self).active@, #[trigger] final(self).active@[k])
                || step_in_seq(old(self).waiting@, final(self).active@[k]),
            forall|k: int| 0 <= k < final(self).waiting@.len() ==>
                step_in_seq(old(self).waiting@, #[trigger] final(self).waiting@[k]),
    {
        let mut old_waiting: Vec<StepLease> = Vec::new();
        let mut copy_i: usize = 0;
        while copy_i < self.waiting.len()
            invariant
                0 <= copy_i <= self.waiting.len(),
                old_waiting@.len() == copy_i,
                forall|k: int| 0 <= k < copy_i ==> step_eq(self.waiting@[k], old_waiting@[k]),
            decreases self.waiting.len() - copy_i,
        {
            old_waiting.push(StepLease {
                holder: self.waiting[copy_i].holder,
                owner: self.waiting[copy_i].owner,
                seq: self.waiting[copy_i].seq,
                gpus: clone_gpus(&self.waiting[copy_i].gpus),
            });
            copy_i = copy_i + 1;
        }
        self.waiting.clear();
        proof {
            assert(self.waiting@.len() == 0);
            assert(self.wf_inner());
            assert forall|k: int| 0 <= k < self.active@.len() implies
                step_in_seq(old(self).active@, #[trigger] self.active@[k]) by {
                assert(step_eq(old(self).active@[k], self.active@[k]));
            };
            assert forall|k: int| 0 <= k < old_waiting@.len() implies
                step_has_holder(self.holders@, #[trigger] old_waiting@[k]) by {
                let os = old(self).waiting@[k];
                assert(step_has_holder(self.holders@, os));
                let h = choose|h: int|
                    0 <= h < self.holders@.len()
                        && (#[trigger] self.holders@[h]).id == os.holder
                        && self.holders@[h].owner == os.owner
                        && self.holders@[h].mode == HolderMode::Contended
                        && self.holders@[h].gpus@ == os.gpus@;
                assert(self.holders@[h].id == old_waiting@[k].holder);
                assert(self.holders@[h].owner == old_waiting@[k].owner);
                assert(self.holders@[h].mode == HolderMode::Contended);
                assert(self.holders@[h].gpus@ == old_waiting@[k].gpus@);
            };
        }
        let mut reserved: Vec<GpuId> = Vec::new();
        let mut i: usize = 0;
        while i < old_waiting.len()
            invariant
                0 <= i <= old_waiting.len(),
                self.wf_inner(),
                self.holders@ == old(self).holders@,
                old_waiting@.len() == old(self).waiting@.len(),
                forall|k: int| 0 <= k < old_waiting@.len() ==> step_eq(old(self).waiting@[k], old_waiting@[k]),
                forall|k: int| 0 <= k < self.active@.len() ==>
                    step_in_seq(old(self).active@, #[trigger] self.active@[k])
                    || step_in_seq(old(self).waiting@, self.active@[k]),
                forall|k: int| 0 <= k < self.waiting@.len() ==>
                    step_in_seq(old(self).waiting@, #[trigger] self.waiting@[k]),
                forall|k: int| i <= k < old_waiting@.len() ==>
                    step_has_holder(self.holders@, #[trigger] old_waiting@[k]),
                forall|k1: int, k2: int|
                    i <= k1 < old_waiting@.len() && i <= k2 < old_waiting@.len() && k1 != k2 ==>
                        old_waiting@[k1].holder != old_waiting@[k2].holder,
                forall|a: int, k: int|
                    0 <= a < self.active@.len() && i <= k < old_waiting@.len() ==>
                        self.active@[a].holder != old_waiting@[k].holder,
                forall|w: int, k: int|
                    0 <= w < self.waiting@.len() && i <= k < old_waiting@.len() ==>
                        self.waiting@[w].holder != old_waiting@[k].holder,
            decreases old_waiting.len() - i,
        {
            let step = StepLease {
                holder: old_waiting[i].holder,
                owner: old_waiting[i].owner,
                seq: old_waiting[i].seq,
                gpus: clone_gpus(&old_waiting[i].gpus),
            };
            let blocked = self.overlaps_non_contended_holder(&step.gpus)
                || self.overlaps_active_step(&step.gpus)
                || gpus_overlap(&reserved, &step.gpus);
            if !blocked {
                let owner = step.owner;
                let holder = step.holder;
                let seq = step.seq;
                let ghost pushed = step;
                proof {
                    assert(step_eq(old(self).waiting@[i as int], pushed));
                    assert(step_in_seq(old(self).waiting@, pushed));
                    assert(step_has_holder(self.holders@, old_waiting@[i as int]));
                    let h = choose|h: int|
                        0 <= h < self.holders@.len()
                            && (#[trigger] self.holders@[h]).id == old_waiting@[i as int].holder
                            && self.holders@[h].owner == old_waiting@[i as int].owner
                            && self.holders@[h].mode == HolderMode::Contended
                            && self.holders@[h].gpus@ == old_waiting@[i as int].gpus@;
                    assert(self.holders@[h].id == pushed.holder);
                    assert(step_has_holder(self.holders@, pushed));
                    assert forall|k: int| 0 <= k < self.active@.len() implies
                        spec_gpus_disjoint(pushed.gpus@, self.active@[k].gpus@) by {
                        assert(spec_gpus_disjoint(self.active@[k].gpus@, pushed.gpus@));
                        lemma_disjoint_sym(self.active@[k].gpus@, pushed.gpus@);
                    };
                }
                self.active.push(step);
                self.emit(CollectiveLeaseOutput::StepGranted { owner, holder, seq });
            } else {
                let mut g: usize = 0;
                while g < step.gpus.len()
                    invariant
                        0 <= g <= step.gpus.len(),
                    decreases step.gpus.len() - g,
                {
                    reserved.push(step.gpus[g]);
                    g = g + 1;
                }
                let ghost pushed = step;
                proof {
                    assert(step_eq(old(self).waiting@[i as int], pushed));
                    assert(step_in_seq(old(self).waiting@, pushed));
                    assert(step_has_holder(self.holders@, old_waiting@[i as int]));
                    let h = choose|h: int|
                        0 <= h < self.holders@.len()
                            && (#[trigger] self.holders@[h]).id == old_waiting@[i as int].holder
                            && self.holders@[h].owner == old_waiting@[i as int].owner
                            && self.holders@[h].mode == HolderMode::Contended
                            && self.holders@[h].gpus@ == old_waiting@[i as int].gpus@;
                    assert(self.holders@[h].id == pushed.holder);
                    assert(step_has_holder(self.holders@, pushed));
                }
                self.waiting.push(step);
            }
            i = i + 1;
        }
    }

    /// Promotes any idle Contended holder with no overlapping sibling holder back to Exclusive.
    fn promote_uncontended(&mut self)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).active@ == old(self).active@,
            final(self).waiting@ == old(self).waiting@,
            final(self).holders@.len() == old(self).holders@.len(),
            forall|k: int| 0 <= k < final(self).holders@.len() ==>
                final(self).holders@[k].id == old(self).holders@[k].id
                && final(self).holders@[k].owner == old(self).holders@[k].owner
                && final(self).holders@[k].gpus@ == old(self).holders@[k].gpus@
                && (final(self).holders@[k].mode == old(self).holders@[k].mode
                    || (old(self).holders@[k].mode == HolderMode::Contended
                        && final(self).holders@[k].mode == HolderMode::Exclusive)),
    {
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
                self.wf_inner(),
                self.active@ == old(self).active@,
                self.waiting@ == old(self).waiting@,
                self.holders@.len() == old(self).holders@.len(),
                forall|k: int| 0 <= k < self.holders@.len() ==>
                    self.holders@[k].id == old(self).holders@[k].id
                    && self.holders@[k].owner == old(self).holders@[k].owner
                    && self.holders@[k].gpus@ == old(self).holders@[k].gpus@
                    && (self.holders@[k].mode == old(self).holders@[k].mode
                        || (old(self).holders@[k].mode == HolderMode::Contended
                            && self.holders@[k].mode == HolderMode::Exclusive)),
            decreases self.holders.len() - i,
        {
            if matches!(self.holders[i].mode, HolderMode::Contended) {
                let holder_id = self.holders[i].id;
                let owner = self.holders[i].owner;
                let gpus = clone_gpus(&self.holders[i].gpus);
                if !self.has_active_or_waiting(holder_id) && !self.overlaps_other_holder(i, &gpus) {
                    proof {
                        assert forall|k: int| 0 <= k < self.active@.len() implies
                            spec_gpus_disjoint(gpus@, self.active@[k].gpus@) by {
                            let s = self.active@[k];
                            let h = choose|h: int|
                                0 <= h < self.holders@.len()
                                    && (#[trigger] self.holders@[h]).id == s.holder
                                    && self.holders@[h].owner == s.owner
                                    && self.holders@[h].mode == HolderMode::Contended
                                    && self.holders@[h].gpus@ == s.gpus@;
                            assert(h != i as int);
                            assert(spec_gpus_disjoint(self.holders@[h].gpus@, gpus@));
                            lemma_disjoint_sym(self.holders@[h].gpus@, gpus@);
                        };
                        assert forall|j: int|
                            0 <= j < self.holders@.len() && j != i as int
                                && self.holders@[j].mode != HolderMode::Contended
                            implies spec_gpus_disjoint(gpus@, self.holders@[j].gpus@) by {
                            assert(spec_gpus_disjoint(self.holders@[j].gpus@, gpus@));
                            lemma_disjoint_sym(self.holders@[j].gpus@, gpus@);
                        };
                    }
                    let promoted = Holder {
                        id: holder_id,
                        owner,
                        gpus,
                        mode: HolderMode::Exclusive,
                    };
                    let ghost prev_holders = self.holders@;
                    self.holders.set(i, promoted);
                    proof {
                        assert(inv_holders_valid(self.holders@));
                        assert(inv_exclusive_disjoint(self.holders@, self.active@));
                        lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.active@, i as int);
                        lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.waiting@, i as int);
                    }
                    self.emit(CollectiveLeaseOutput::GrantExclusive {
                        owner,
                        holder: holder_id,
                    });
                }
            }
            i = i + 1;
        }
    }

    fn register(&mut self, owner: OwnerId, holder: HolderId, raw_gpus: Vec<GpuId>)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            (raw_gpus@.len() > 0 && forall|i: int| 0 <= i < old(self).holders@.len() ==> old(self).holders@[i].id != holder) ==> (
                final(self).holders@.len() == old(self).holders@.len() + 1
                && final(self).holders@[old(self).holders@.len() as int].id == holder
                && final(self).holders@[old(self).holders@.len() as int].owner == owner
            ),
            (raw_gpus@.len() == 0 || exists|i: int| 0 <= i < old(self).holders@.len() && old(self).holders@[i].id == holder) ==>
                final(self).holders@ == old(self).holders@,
    {
        let gpus = canonicalize_gpus(&raw_gpus);
        if gpus.len() == 0 {
            return;
        }
        if let Some(existing) = self.find_holder(holder) {
            // Idempotent re-registration by the same owner replays its current mode through the
            // verified state machine rather than requiring runtime wrappers to synthesize replies.
            if self.holders[existing].owner == owner {
                let exclusive = matches!(self.holders[existing].mode, HolderMode::Exclusive);
                self.outbox.push(CollectiveLeaseOutput::Registered {
                    owner,
                    holder,
                    exclusive,
                });
            }
            return;
        }
        let mut overlapped = false;
        let mut i: usize = 0;
        while i < self.holders.len()
            invariant
                0 <= i <= self.holders.len(),
                self.wf_inner(),
                self.holders@.len() == old(self).holders@.len(),
                forall|k: int| 0 <= k < self.holders@.len() ==> self.holders@[k].id != holder,
                !overlapped ==> forall|k: int| 0 <= k < i ==>
                    spec_gpus_disjoint(self.holders@[k].gpus@, gpus@),
            decreases self.holders.len() - i,
        {
            if gpus_overlap(&self.holders[i].gpus, &gpus) {
                overlapped = true;
                if matches!(self.holders[i].mode, HolderMode::Exclusive) {
                    let rev_owner = self.holders[i].owner;
                    let rev_holder = self.holders[i].id;
                    let rev_gpus = clone_gpus(&self.holders[i].gpus);
                    let ghost prev_holders = self.holders@;
                    self.holders.set(
                        i,
                        Holder {
                            id: rev_holder,
                            owner: rev_owner,
                            gpus: rev_gpus,
                            mode: HolderMode::Revoking,
                        },
                    );
                    proof {
                        assert(inv_holders_valid(self.holders@));
                        assert(inv_exclusive_disjoint(self.holders@, self.active@));
                        assert forall|k: int| 0 <= k < self.active@.len() implies
                            self.active@[k].holder != prev_holders[i as int].id by {
                            let s = self.active@[k];
                            let hi = choose|hi: int|
                                0 <= hi < prev_holders.len()
                                    && (#[trigger] prev_holders[hi]).id == s.holder
                                    && prev_holders[hi].owner == s.owner
                                    && prev_holders[hi].mode == HolderMode::Contended
                                    && prev_holders[hi].gpus@ == s.gpus@;
                            assert(hi != i as int);
                        };
                        assert forall|k: int| 0 <= k < self.waiting@.len() implies
                            self.waiting@[k].holder != prev_holders[i as int].id by {
                            let s = self.waiting@[k];
                            let hi = choose|hi: int|
                                0 <= hi < prev_holders.len()
                                    && (#[trigger] prev_holders[hi]).id == s.holder
                                    && prev_holders[hi].owner == s.owner
                                    && prev_holders[hi].mode == HolderMode::Contended
                                    && prev_holders[hi].gpus@ == s.gpus@;
                            assert(hi != i as int);
                        };
                        lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.active@, i as int);
                        lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.waiting@, i as int);
                    }
                    self.emit(CollectiveLeaseOutput::RevokeExclusive {
                        owner: rev_owner,
                        holder: rev_holder,
                    });
                }
            }
            i = i + 1;
        }

        let exclusive = !overlapped;
        if exclusive {
            proof {
                assert forall|k: int| 0 <= k < self.active@.len() implies
                    spec_gpus_disjoint(gpus@, self.active@[k].gpus@) by {
                    let s = self.active@[k];
                    let h = choose|h: int|
                        0 <= h < self.holders@.len()
                            && (#[trigger] self.holders@[h]).id == s.holder
                            && self.holders@[h].owner == s.owner
                            && self.holders@[h].mode == HolderMode::Contended
                            && self.holders@[h].gpus@ == s.gpus@;
                    assert(spec_gpus_disjoint(self.holders@[h].gpus@, gpus@));
                    lemma_disjoint_sym(self.holders@[h].gpus@, gpus@);
                };
                assert forall|j: int|
                    0 <= j < self.holders@.len() && self.holders@[j].mode != HolderMode::Contended
                    implies spec_gpus_disjoint(gpus@, self.holders@[j].gpus@) by {
                    assert(spec_gpus_disjoint(self.holders@[j].gpus@, gpus@));
                    lemma_disjoint_sym(self.holders@[j].gpus@, gpus@);
                };
            }
        }
        let mode = if exclusive {
            HolderMode::Exclusive
        } else {
            HolderMode::Contended
        };
        let ghost prev_holders = self.holders@;
        self.holders.push(Holder {
            id: holder,
            owner,
            gpus,
            mode,
        });
        proof {
            assert(inv_holders_valid(self.holders@));
            assert(inv_exclusive_disjoint(self.holders@, self.active@));
            lemma_steps_in_holders_push_holder(prev_holders, self.holders@, self.active@);
            lemma_steps_in_holders_push_holder(prev_holders, self.holders@, self.waiting@);
        }
        self.emit(CollectiveLeaseOutput::Registered {
            owner,
            holder,
            exclusive,
        });
    }

    fn yielded(&mut self, owner: OwnerId, holder: HolderId)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            forall|i: int| 0 <= i < final(self).holders@.len()
                && final(self).holders@[i].owner == owner
                && final(self).holders@[i].id == holder
                ==> final(self).holders@[i].mode != HolderMode::Revoking,
    {
        let Some(idx) = self.find_holder(holder) else {
            return;
        };
        if self.holders[idx].owner != owner || !matches!(self.holders[idx].mode, HolderMode::Revoking) {
            return;
        }
        let gpus = clone_gpus(&self.holders[idx].gpus);
        let ghost prev_holders = self.holders@;
        self.holders.set(
            idx,
            Holder {
                id: holder,
                owner,
                gpus,
                mode: HolderMode::Contended,
            },
        );
        proof {
            assert(inv_holders_valid(self.holders@));
            assert(inv_exclusive_disjoint(self.holders@, self.active@));
            assert forall|k: int| 0 <= k < self.active@.len() implies
                self.active@[k].holder != prev_holders[idx as int].id by {
                let s = self.active@[k];
                let hi = choose|hi: int|
                    0 <= hi < prev_holders.len()
                        && (#[trigger] prev_holders[hi]).id == s.holder
                        && prev_holders[hi].owner == s.owner
                        && prev_holders[hi].mode == HolderMode::Contended
                        && prev_holders[hi].gpus@ == s.gpus@;
                assert(hi != idx as int);
            };
            assert forall|k: int| 0 <= k < self.waiting@.len() implies
                self.waiting@[k].holder != prev_holders[idx as int].id by {
                let s = self.waiting@[k];
                let hi = choose|hi: int|
                    0 <= hi < prev_holders.len()
                        && (#[trigger] prev_holders[hi]).id == s.holder
                        && prev_holders[hi].owner == s.owner
                        && prev_holders[hi].mode == HolderMode::Contended
                        && prev_holders[hi].gpus@ == s.gpus@;
                assert(hi != idx as int);
            };
            lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.active@, idx as int);
            lemma_steps_in_holders_set_other(prev_holders, self.holders@, self.waiting@, idx as int);
        }
        self.drain_waiters();
        self.promote_uncontended();
    }

    fn acquire_step(&mut self, owner: OwnerId, holder: HolderId, seq: u64)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).holders@ == old(self).holders@,
    {
        let Some(idx) = self.find_holder(holder) else {
            return;
        };
        if self.holders[idx].owner != owner || !matches!(self.holders[idx].mode, HolderMode::Contended) {
            return;
        }
        if self.has_active_or_waiting(holder) {
            return;
        }
        let gpus = clone_gpus(&self.holders[idx].gpus);
        self.waiting.push(StepLease {
            holder,
            owner,
            seq,
            gpus,
        });
        proof {
            assert(self.holders@[idx as int].id == holder);
            assert(inv_steps_in_holders(self.holders@, self.waiting@));
            assert(inv_steps_unique(self.waiting@));
            assert(inv_active_waiting_disjoint(self.active@, self.waiting@));
        }
        self.drain_waiters();
    }

    fn release_step(&mut self, owner: OwnerId, holder: HolderId, seq: u64)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            forall|k: int| 0 <= k < final(self).active@.len() ==>
                !(final(self).active@[k].owner == owner
                    && final(self).active@[k].holder == holder
                    && final(self).active@[k].seq == seq),
            forall|k: int| 0 <= k < final(self).waiting@.len() ==>
                !(final(self).waiting@[k].owner == owner
                    && final(self).waiting@[k].holder == holder
                    && final(self).waiting@[k].seq == seq),
    {
        let mut new_active: Vec<StepLease> = Vec::new();
        let mut i: usize = 0;
        while i < self.active.len()
            invariant
                0 <= i <= self.active.len(),
                self.wf_inner(),
                forall|k: int| 0 <= k < new_active@.len() ==>
                    exists|old_k: int| 0 <= old_k < i && step_eq(self.active@[old_k], #[trigger] new_active@[k]),
                forall|k: int| 0 <= k < new_active@.len() ==>
                    !(new_active@[k].owner == owner
                        && new_active@[k].holder == holder
                        && new_active@[k].seq == seq),
                inv_steps_unique(new_active@),
                inv_active_disjoint(new_active@),
            decreases self.active.len() - i,
        {
            let keep = !(self.active[i].owner == owner
                && self.active[i].holder == holder
                && self.active[i].seq == seq);
            if keep {
                let s = StepLease {
                    holder: self.active[i].holder,
                    owner: self.active[i].owner,
                    seq: self.active[i].seq,
                    gpus: clone_gpus(&self.active[i].gpus),
                };
                let ghost prev_new = new_active@;
                let ghost pushed_s = s;
                proof {
                    assert(step_eq(self.active@[i as int], pushed_s));
                    assert forall|k: int| 0 <= k < prev_new.len() implies
                        prev_new[k].holder != pushed_s.holder
                        && pushed_s.holder != prev_new[k].holder
                        && spec_gpus_disjoint(prev_new[k].gpus@, pushed_s.gpus@)
                        && spec_gpus_disjoint(pushed_s.gpus@, prev_new[k].gpus@) by {
                        let old_k = choose|old_k: int|
                            0 <= old_k < i && step_eq(self.active@[old_k], prev_new[k]);
                        assert(old_k != i as int);
                        assert(self.active@[old_k].gpus@ == prev_new[k].gpus@);
                        assert(self.active@[i as int].gpus@ == pushed_s.gpus@);
                        assert(spec_gpus_disjoint(self.active@[old_k].gpus@, self.active@[i as int].gpus@));
                        assert(spec_gpus_disjoint(prev_new[k].gpus@, pushed_s.gpus@));
                        lemma_disjoint_sym(prev_new[k].gpus@, pushed_s.gpus@);
                    };
                }
                new_active.push(s);
                proof {
                    assert(new_active@[prev_new.len() as int] == pushed_s);
                    assert(inv_steps_unique(new_active@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_active@.len() && 0 <= k2 < new_active@.len() && k1 != k2
                            implies new_active@[k1].holder != new_active@[k2].holder by {
                            if k1 == prev_new.len() as int {
                                assert(new_active@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_active@[k1] == prev_new[k1]);
                            } else {
                                assert(new_active@[k1] == prev_new[k1]);
                                assert(new_active@[k2] == prev_new[k2]);
                            }
                        };
                    };
                    assert(inv_active_disjoint(new_active@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_active@.len() && 0 <= k2 < new_active@.len() && k1 != k2
                            implies spec_gpus_disjoint(new_active@[k1].gpus@, new_active@[k2].gpus@) by {
                            if k1 == prev_new.len() as int {
                                assert(new_active@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_active@[k1] == prev_new[k1]);
                            } else {
                                assert(new_active@[k1] == prev_new[k1]);
                                assert(new_active@[k2] == prev_new[k2]);
                            }
                        };
                    };
                }
            }
            i = i + 1;
        }
        let ghost old_active = self.active@;
        self.active = new_active;
        proof {
            assert(inv_exclusive_disjoint(self.holders@, self.active@)) by {
                assert forall|hi: int, k: int|
                    0 <= hi < self.holders@.len() && 0 <= k < self.active@.len()
                        && self.holders@[hi].mode != HolderMode::Contended
                    implies spec_gpus_disjoint(self.holders@[hi].gpus@, self.active@[k].gpus@) by {
                    let s = self.active@[k];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                    assert(spec_gpus_disjoint(self.holders@[hi].gpus@, old_active[old_k].gpus@));
                };
            };
            assert forall|k: int| 0 <= k < self.active@.len() implies
                step_in_seq(old_active, #[trigger] self.active@[k]) by {
                let s = self.active@[k];
                let old_k = choose|old_k: int|
                    0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                assert(step_eq(old_active[old_k], s));
            };
            lemma_steps_in_holders_subset(self.holders@, old_active, self.active@);
            assert(inv_active_waiting_disjoint(self.active@, self.waiting@)) by {
                assert forall|a: int, w: int|
                    0 <= a < self.active@.len() && 0 <= w < self.waiting@.len()
                    implies self.active@[a].holder != self.waiting@[w].holder by {
                    let s = self.active@[a];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                    assert(old_active[old_k].holder != self.waiting@[w].holder);
                };
            };
        }

        let mut new_waiting: Vec<StepLease> = Vec::new();
        let mut j: usize = 0;
        while j < self.waiting.len()
            invariant
                0 <= j <= self.waiting.len(),
                self.wf_inner(),
                forall|k: int| 0 <= k < self.active@.len() ==>
                    !(self.active@[k].owner == owner
                        && self.active@[k].holder == holder
                        && self.active@[k].seq == seq),
                forall|k: int| 0 <= k < new_waiting@.len() ==>
                    exists|old_k: int| 0 <= old_k < j && step_eq(self.waiting@[old_k], #[trigger] new_waiting@[k]),
                forall|k: int| 0 <= k < new_waiting@.len() ==>
                    !(new_waiting@[k].owner == owner
                        && new_waiting@[k].holder == holder
                        && new_waiting@[k].seq == seq),
                inv_steps_unique(new_waiting@),
            decreases self.waiting.len() - j,
        {
            let keep = !(self.waiting[j].owner == owner
                && self.waiting[j].holder == holder
                && self.waiting[j].seq == seq);
            if keep {
                let s = StepLease {
                    holder: self.waiting[j].holder,
                    owner: self.waiting[j].owner,
                    seq: self.waiting[j].seq,
                    gpus: clone_gpus(&self.waiting[j].gpus),
                };
                let ghost prev_new = new_waiting@;
                let ghost pushed_s = s;
                proof {
                    assert(step_eq(self.waiting@[j as int], pushed_s));
                    assert forall|k: int| 0 <= k < prev_new.len() implies
                        prev_new[k].holder != pushed_s.holder && pushed_s.holder != prev_new[k].holder by {
                        let old_k = choose|old_k: int|
                            0 <= old_k < j && step_eq(self.waiting@[old_k], prev_new[k]);
                        assert(old_k != j as int);
                    };
                }
                new_waiting.push(s);
                proof {
                    assert(new_waiting@[prev_new.len() as int] == pushed_s);
                    assert(inv_steps_unique(new_waiting@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_waiting@.len() && 0 <= k2 < new_waiting@.len() && k1 != k2
                            implies new_waiting@[k1].holder != new_waiting@[k2].holder by {
                            if k1 == prev_new.len() as int {
                                assert(new_waiting@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_waiting@[k1] == prev_new[k1]);
                            } else {
                                assert(new_waiting@[k1] == prev_new[k1]);
                                assert(new_waiting@[k2] == prev_new[k2]);
                            }
                        };
                    };
                }
            }
            j = j + 1;
        }
        let ghost old_waiting = self.waiting@;
        self.waiting = new_waiting;
        proof {
            assert forall|k: int| 0 <= k < self.waiting@.len() implies
                step_in_seq(old_waiting, #[trigger] self.waiting@[k]) by {
                let s = self.waiting@[k];
                let old_k = choose|old_k: int|
                    0 <= old_k < old_waiting.len() && step_eq(old_waiting[old_k], s);
                assert(step_eq(old_waiting[old_k], s));
            };
            lemma_steps_in_holders_subset(self.holders@, old_waiting, self.waiting@);
            assert(inv_active_waiting_disjoint(self.active@, self.waiting@)) by {
                assert forall|a: int, w: int|
                    0 <= a < self.active@.len() && 0 <= w < self.waiting@.len()
                    implies self.active@[a].holder != self.waiting@[w].holder by {
                    let sw = self.waiting@[w];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_waiting.len() && step_eq(old_waiting[old_k], sw);
                    assert(self.active@[a].holder != old_waiting[old_k].holder);
                };
            };
        }

        self.drain_waiters();
        self.promote_uncontended();
    }

    fn remove_matching_active(&mut self, owner: OwnerId, only_holder: Option<HolderId>)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).holders@ == old(self).holders@,
            final(self).waiting@ == old(self).waiting@,
            forall|k: int| 0 <= k < final(self).active@.len() ==> match only_holder {
                Some(hid) => !(final(self).active@[k].owner == owner && final(self).active@[k].holder == hid),
                None => final(self).active@[k].owner != owner,
            },
    {
        let mut new_active: Vec<StepLease> = Vec::new();
        let mut i: usize = 0;
        while i < self.active.len()
            invariant
                0 <= i <= self.active.len(),
                self.wf_inner(),
                forall|k: int| 0 <= k < new_active@.len() ==>
                    exists|old_k: int| 0 <= old_k < i && step_eq(self.active@[old_k], #[trigger] new_active@[k]),
                forall|k: int| 0 <= k < new_active@.len() ==> match only_holder {
                    Some(hid) => !(new_active@[k].owner == owner && new_active@[k].holder == hid),
                    None => new_active@[k].owner != owner,
                },
                inv_steps_unique(new_active@),
                inv_active_disjoint(new_active@),
            decreases self.active.len() - i,
        {
            let drop_it = match only_holder {
                Some(hid) => self.active[i].owner == owner && self.active[i].holder == hid,
                None => self.active[i].owner == owner,
            };
            if !drop_it {
                let s = StepLease {
                    holder: self.active[i].holder,
                    owner: self.active[i].owner,
                    seq: self.active[i].seq,
                    gpus: clone_gpus(&self.active[i].gpus),
                };
                let ghost prev_new = new_active@;
                let ghost pushed_s = s;
                proof {
                    assert(step_eq(self.active@[i as int], pushed_s));
                    assert forall|k: int| 0 <= k < prev_new.len() implies
                        prev_new[k].holder != pushed_s.holder
                        && pushed_s.holder != prev_new[k].holder
                        && spec_gpus_disjoint(prev_new[k].gpus@, pushed_s.gpus@)
                        && spec_gpus_disjoint(pushed_s.gpus@, prev_new[k].gpus@) by {
                        let old_k = choose|old_k: int|
                            0 <= old_k < i && step_eq(self.active@[old_k], prev_new[k]);
                        assert(old_k != i as int);
                        assert(self.active@[old_k].gpus@ == prev_new[k].gpus@);
                        assert(self.active@[i as int].gpus@ == pushed_s.gpus@);
                        assert(spec_gpus_disjoint(self.active@[old_k].gpus@, self.active@[i as int].gpus@));
                        assert(spec_gpus_disjoint(prev_new[k].gpus@, pushed_s.gpus@));
                        lemma_disjoint_sym(prev_new[k].gpus@, pushed_s.gpus@);
                    };
                }
                new_active.push(s);
                proof {
                    assert(new_active@[prev_new.len() as int] == pushed_s);
                    assert(inv_steps_unique(new_active@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_active@.len() && 0 <= k2 < new_active@.len() && k1 != k2
                            implies new_active@[k1].holder != new_active@[k2].holder by {
                            if k1 == prev_new.len() as int {
                                assert(new_active@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_active@[k1] == prev_new[k1]);
                            } else {
                                assert(new_active@[k1] == prev_new[k1]);
                                assert(new_active@[k2] == prev_new[k2]);
                            }
                        };
                    };
                    assert(inv_active_disjoint(new_active@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_active@.len() && 0 <= k2 < new_active@.len() && k1 != k2
                            implies spec_gpus_disjoint(new_active@[k1].gpus@, new_active@[k2].gpus@) by {
                            if k1 == prev_new.len() as int {
                                assert(new_active@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_active@[k1] == prev_new[k1]);
                            } else {
                                assert(new_active@[k1] == prev_new[k1]);
                                assert(new_active@[k2] == prev_new[k2]);
                            }
                        };
                    };
                }
            }
            i = i + 1;
        }
        let ghost old_active = self.active@;
        self.active = new_active;
        proof {
            assert(inv_exclusive_disjoint(self.holders@, self.active@)) by {
                assert forall|hi: int, k: int|
                    0 <= hi < self.holders@.len() && 0 <= k < self.active@.len()
                        && self.holders@[hi].mode != HolderMode::Contended
                    implies spec_gpus_disjoint(self.holders@[hi].gpus@, self.active@[k].gpus@) by {
                    let s = self.active@[k];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                    assert(spec_gpus_disjoint(self.holders@[hi].gpus@, old_active[old_k].gpus@));
                };
            };
            assert forall|k: int| 0 <= k < self.active@.len() implies
                step_in_seq(old_active, #[trigger] self.active@[k]) by {
                let s = self.active@[k];
                let old_k = choose|old_k: int|
                    0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                assert(step_eq(old_active[old_k], s));
            };
            lemma_steps_in_holders_subset(self.holders@, old_active, self.active@);
            assert(inv_active_waiting_disjoint(self.active@, self.waiting@)) by {
                assert forall|a: int, w: int|
                    0 <= a < self.active@.len() && 0 <= w < self.waiting@.len()
                    implies self.active@[a].holder != self.waiting@[w].holder by {
                    let s = self.active@[a];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_active.len() && step_eq(old_active[old_k], s);
                    assert(old_active[old_k].holder != self.waiting@[w].holder);
                };
            };
        }
    }

    fn remove_matching_waiting(&mut self, owner: OwnerId, only_holder: Option<HolderId>)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            final(self).holders@ == old(self).holders@,
            final(self).active@ == old(self).active@,
            forall|k: int| 0 <= k < final(self).waiting@.len() ==> match only_holder {
                Some(hid) => !(final(self).waiting@[k].owner == owner && final(self).waiting@[k].holder == hid),
                None => final(self).waiting@[k].owner != owner,
            },
    {
        let mut new_waiting: Vec<StepLease> = Vec::new();
        let mut j: usize = 0;
        while j < self.waiting.len()
            invariant
                0 <= j <= self.waiting.len(),
                self.wf_inner(),
                forall|k: int| 0 <= k < new_waiting@.len() ==>
                    exists|old_k: int| 0 <= old_k < j && step_eq(self.waiting@[old_k], #[trigger] new_waiting@[k]),
                forall|k: int| 0 <= k < new_waiting@.len() ==> match only_holder {
                    Some(hid) => !(new_waiting@[k].owner == owner && new_waiting@[k].holder == hid),
                    None => new_waiting@[k].owner != owner,
                },
                inv_steps_unique(new_waiting@),
            decreases self.waiting.len() - j,
        {
            let drop_it = match only_holder {
                Some(hid) => self.waiting[j].owner == owner && self.waiting[j].holder == hid,
                None => self.waiting[j].owner == owner,
            };
            if !drop_it {
                let s = StepLease {
                    holder: self.waiting[j].holder,
                    owner: self.waiting[j].owner,
                    seq: self.waiting[j].seq,
                    gpus: clone_gpus(&self.waiting[j].gpus),
                };
                let ghost prev_new = new_waiting@;
                let ghost pushed_s = s;
                proof {
                    assert(step_eq(self.waiting@[j as int], pushed_s));
                    assert forall|k: int| 0 <= k < prev_new.len() implies
                        prev_new[k].holder != pushed_s.holder && pushed_s.holder != prev_new[k].holder by {
                        let old_k = choose|old_k: int|
                            0 <= old_k < j && step_eq(self.waiting@[old_k], prev_new[k]);
                        assert(old_k != j as int);
                    };
                }
                new_waiting.push(s);
                proof {
                    assert(new_waiting@[prev_new.len() as int] == pushed_s);
                    assert(inv_steps_unique(new_waiting@)) by {
                        assert forall|k1: int, k2: int|
                            0 <= k1 < new_waiting@.len() && 0 <= k2 < new_waiting@.len() && k1 != k2
                            implies new_waiting@[k1].holder != new_waiting@[k2].holder by {
                            if k1 == prev_new.len() as int {
                                assert(new_waiting@[k2] == prev_new[k2]);
                            } else if k2 == prev_new.len() as int {
                                assert(new_waiting@[k1] == prev_new[k1]);
                            } else {
                                assert(new_waiting@[k1] == prev_new[k1]);
                                assert(new_waiting@[k2] == prev_new[k2]);
                            }
                        };
                    };
                }
            }
            j = j + 1;
        }
        let ghost old_waiting = self.waiting@;
        self.waiting = new_waiting;
        proof {
            assert forall|k: int| 0 <= k < self.waiting@.len() implies
                step_in_seq(old_waiting, #[trigger] self.waiting@[k]) by {
                let s = self.waiting@[k];
                let old_k = choose|old_k: int|
                    0 <= old_k < old_waiting.len() && step_eq(old_waiting[old_k], s);
                assert(step_eq(old_waiting[old_k], s));
            };
            lemma_steps_in_holders_subset(self.holders@, old_waiting, self.waiting@);
            assert(inv_active_waiting_disjoint(self.active@, self.waiting@)) by {
                assert forall|a: int, w: int|
                    0 <= a < self.active@.len() && 0 <= w < self.waiting@.len()
                    implies self.active@[a].holder != self.waiting@[w].holder by {
                    let sw = self.waiting@[w];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_waiting.len() && step_eq(old_waiting[old_k], sw);
                    assert(self.active@[a].holder != old_waiting[old_k].holder);
                };
            };
        }
    }

    fn remove_matching_holders(&mut self, owner: OwnerId, only_holder: Option<HolderId>)
        requires
            old(self).wf_inner(),
            forall|k: int| 0 <= k < old(self).active@.len() ==> match only_holder {
                Some(hid) => !(old(self).active@[k].owner == owner && old(self).active@[k].holder == hid),
                None => old(self).active@[k].owner != owner,
            },
            forall|k: int| 0 <= k < old(self).waiting@.len() ==> match only_holder {
                Some(hid) => !(old(self).waiting@[k].owner == owner && old(self).waiting@[k].holder == hid),
                None => old(self).waiting@[k].owner != owner,
            },
        ensures
            final(self).wf_inner(),
            final(self).active@ == old(self).active@,
            final(self).waiting@ == old(self).waiting@,
            forall|i: int| 0 <= i < final(self).holders@.len() ==> match only_holder {
                Some(hid) => !(final(self).holders@[i].owner == owner && final(self).holders@[i].id == hid),
                None => final(self).holders@[i].owner != owner,
            },
    {
        let mut new_holders: Vec<Holder> = Vec::new();
        let mut h: usize = 0;
        while h < self.holders.len()
            invariant
                0 <= h <= self.holders.len(),
                self.wf_inner(),
                forall|k: int| 0 <= k < new_holders@.len() ==>
                    exists|old_k: int| 0 <= old_k < h && holder_eq(self.holders@[old_k], #[trigger] new_holders@[k]),
                forall|k: int| 0 <= k < new_holders@.len() ==> match only_holder {
                    Some(hid) => !(new_holders@[k].owner == owner && new_holders@[k].id == hid),
                    None => new_holders@[k].owner != owner,
                },
                forall|k: int| 0 <= k < h && (match only_holder {
                    Some(hid) => !(self.holders@[k].owner == owner && self.holders@[k].id == hid),
                    None => self.holders@[k].owner != owner,
                }) ==> holder_in_seq(new_holders@, #[trigger] self.holders@[k]),
                forall|k1: int, k2: int|
                    0 <= k1 < new_holders@.len() && 0 <= k2 < new_holders@.len() && k1 != k2 ==>
                        new_holders@[k1].id != new_holders@[k2].id,
            decreases self.holders.len() - h,
        {
            let drop_it = match only_holder {
                Some(hid) => self.holders[h].owner == owner && self.holders[h].id == hid,
                None => self.holders[h].owner == owner,
            };
            if !drop_it {
                let copied = Holder {
                    id: self.holders[h].id,
                    owner: self.holders[h].owner,
                    gpus: clone_gpus(&self.holders[h].gpus),
                    mode: self.holders[h].mode,
                };
                let ghost prev_new = new_holders@;
                let ghost pushed = copied;
                proof {
                    assert(holder_eq(self.holders@[h as int], pushed));
                    assert(holder_eq(pushed, self.holders@[h as int]));
                    assert forall|k: int| 0 <= k < prev_new.len() implies
                        prev_new[k].id != pushed.id && pushed.id != prev_new[k].id by {
                        let old_k = choose|old_k: int|
                            0 <= old_k < h && holder_eq(self.holders@[old_k], prev_new[k]);
                        assert(old_k != h as int);
                    };
                }
                new_holders.push(copied);
                proof {
                    assert(new_holders@[prev_new.len() as int] == pushed);
                    assert(holder_eq(new_holders@[prev_new.len() as int], self.holders@[h as int]));
                    assert forall|k: int| 0 <= k < h + 1 && (match only_holder {
                        Some(hid) => !(self.holders@[k].owner == owner && self.holders@[k].id == hid),
                        None => self.holders@[k].owner != owner,
                    }) implies holder_in_seq(new_holders@, #[trigger] self.holders@[k]) by {
                        if k == h as int {
                            assert(holder_eq(new_holders@[prev_new.len() as int], self.holders@[k]));
                        } else {
                            assert(holder_in_seq(prev_new, self.holders@[k]));
                            let nk = choose|nk: int|
                                0 <= nk < prev_new.len() && holder_eq(#[trigger] prev_new[nk], self.holders@[k]);
                            assert(new_holders@[nk] == prev_new[nk]);
                            assert(holder_eq(new_holders@[nk], self.holders@[k]));
                        }
                    };
                }
            }
            h = h + 1;
        }
        let ghost old_holders = self.holders@;
        self.holders = new_holders;
        proof {
            assert(inv_holders_valid(self.holders@)) by {
                assert forall|k: int| 0 <= k < self.holders@.len() implies
                    self.holders@[k].gpus@.len() > 0
                    && spec_strictly_sorted(self.holders@[k].gpus@) by {
                    let nh = self.holders@[k];
                    let old_k = choose|old_k: int|
                        0 <= old_k < old_holders.len() && holder_eq(old_holders[old_k], nh);
                    assert(old_holders[old_k].gpus@.len() > 0);
                };
            };
            assert(inv_exclusive_disjoint(self.holders@, self.active@)) by {
                assert forall|a: int, b: int|
                    0 <= a < self.holders@.len() && 0 <= b < self.holders@.len() && a != b
                        && self.holders@[a].mode != HolderMode::Contended
                        && self.holders@[b].mode != HolderMode::Contended
                    implies spec_gpus_disjoint(self.holders@[a].gpus@, self.holders@[b].gpus@) by {
                    let ha = self.holders@[a];
                    let hb = self.holders@[b];
                    let oa = choose|oa: int|
                        0 <= oa < old_holders.len() && holder_eq(old_holders[oa], ha);
                    let ob = choose|ob: int|
                        0 <= ob < old_holders.len() && holder_eq(old_holders[ob], hb);
                    assert(ha.id != hb.id);
                    assert(oa != ob);
                };
                assert forall|a: int, k: int|
                    0 <= a < self.holders@.len() && 0 <= k < self.active@.len()
                        && self.holders@[a].mode != HolderMode::Contended
                    implies spec_gpus_disjoint(self.holders@[a].gpus@, self.active@[k].gpus@) by {
                    let ha = self.holders@[a];
                    let oa = choose|oa: int|
                        0 <= oa < old_holders.len() && holder_eq(old_holders[oa], ha);
                    assert(old_holders[oa].mode != HolderMode::Contended);
                };
            };
            lemma_steps_in_holders_remap_filtered(old_holders, self.holders@, self.active@, owner, only_holder);
            lemma_steps_in_holders_remap_filtered(old_holders, self.holders@, self.waiting@, owner, only_holder);
        }
    }

    fn remove_matching(&mut self, owner: OwnerId, only_holder: Option<HolderId>)
        requires
            old(self).wf_inner(),
        ensures
            final(self).wf_inner(),
            forall|i: int| 0 <= i < final(self).holders@.len() ==> match only_holder {
                Some(hid) => !(final(self).holders@[i].owner == owner && final(self).holders@[i].id == hid),
                None => final(self).holders@[i].owner != owner,
            },
            forall|k: int| 0 <= k < final(self).active@.len() ==> match only_holder {
                Some(hid) => !(final(self).active@[k].owner == owner && final(self).active@[k].holder == hid),
                None => final(self).active@[k].owner != owner,
            },
            forall|k: int| 0 <= k < final(self).waiting@.len() ==> match only_holder {
                Some(hid) => !(final(self).waiting@[k].owner == owner && final(self).waiting@[k].holder == hid),
                None => final(self).waiting@[k].owner != owner,
            },
    {
        self.remove_matching_active(owner, only_holder);
        self.remove_matching_waiting(owner, only_holder);
        self.remove_matching_holders(owner, only_holder);
        self.drain_waiters();
        self.promote_uncontended();
    }
}

impl Machine for CollectiveLease {
    type Input = CollectiveLeaseInput;
    type Output = CollectiveLeaseOutput;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        post.wf_inner()
            && match input {
                CollectiveLeaseInput::Register { owner, holder, gpus } => {
                    ((gpus@.len() > 0 && forall|i: int| 0 <= i < pre.holders@.len() ==> pre.holders@[i].id != holder) ==> (
                        post.holders@.len() == pre.holders@.len() + 1
                        && post.holders@[pre.holders@.len() as int].id == holder
                        && post.holders@[pre.holders@.len() as int].owner == owner
                    ))
                    && ((gpus@.len() == 0 || exists|i: int| 0 <= i < pre.holders@.len() && pre.holders@[i].id == holder) ==>
                        post.holders@ == pre.holders@)
                }
                CollectiveLeaseInput::Unregister { owner, holder } => {
                    (forall|i: int| 0 <= i < post.holders@.len() ==>
                        !(post.holders@[i].owner == owner && post.holders@[i].id == holder))
                    && (forall|k: int| 0 <= k < post.active@.len() ==>
                        !(post.active@[k].owner == owner && post.active@[k].holder == holder))
                    && (forall|k: int| 0 <= k < post.waiting@.len() ==>
                        !(post.waiting@[k].owner == owner && post.waiting@[k].holder == holder))
                }
                CollectiveLeaseInput::Yielded { owner, holder } => {
                    forall|i: int| 0 <= i < post.holders@.len()
                        && post.holders@[i].owner == owner
                        && post.holders@[i].id == holder
                        ==> post.holders@[i].mode != HolderMode::Revoking
                }
                CollectiveLeaseInput::AcquireStep { .. } => {
                    post.holders@ == pre.holders@
                }
                CollectiveLeaseInput::ReleaseStep { owner, holder, seq } => {
                    (forall|k: int| 0 <= k < post.active@.len() ==>
                        !(post.active@[k].owner == owner
                            && post.active@[k].holder == holder
                            && post.active@[k].seq == seq))
                    && (forall|k: int| 0 <= k < post.waiting@.len() ==>
                        !(post.waiting@[k].owner == owner
                            && post.waiting@[k].holder == holder
                            && post.waiting@[k].seq == seq))
                }
                CollectiveLeaseInput::Disconnect { owner } => {
                    (forall|i: int| 0 <= i < post.holders@.len() ==> post.holders@[i].owner != owner)
                    && (forall|k: int| 0 <= k < post.active@.len() ==> post.active@[k].owner != owner)
                    && (forall|k: int| 0 <= k < post.waiting@.len() ==> post.waiting@[k].owner != owner)
                }
            }
    }

    fn take(&mut self, input: Self::Input) {
        if self.outbox_head >= self.outbox.len() {
            self.outbox.clear();
            self.outbox_head = 0;
        }
        match input {
            CollectiveLeaseInput::Register {
                owner,
                holder,
                gpus,
            } => self.register(owner, holder, gpus),
            CollectiveLeaseInput::Unregister { owner, holder } => {
                self.remove_matching(owner, Some(holder));
            }
            CollectiveLeaseInput::Yielded { owner, holder } => self.yielded(owner, holder),
            CollectiveLeaseInput::AcquireStep { owner, holder, seq } => {
                self.acquire_step(owner, holder, seq);
            }
            CollectiveLeaseInput::ReleaseStep { owner, holder, seq } => {
                self.release_step(owner, holder, seq);
            }
            CollectiveLeaseInput::Disconnect { owner } => {
                self.remove_matching(owner, None);
            }
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        if self.outbox_head < self.outbox.len() {
            let out = self.outbox[self.outbox_head].clone();
            self.outbox_head = self.outbox_head + 1;
            if self.outbox_head >= self.outbox.len() {
                self.outbox.clear();
                self.outbox_head = 0;
            }
            Some(out)
        } else {
            None
        }
    }
}

} // verus!
