//! Reclaim coordinator machine composing [`super::ReclaimQueue`] with verified control state.
//!
//! [`ReclaimCoordinator`] is the single Verus-verified [`Machine`] owning:
//! - [`ReclaimQueue`] (per-GPU serial windows, FIFO pending queue, physical driver overruns,
//!   reclaimable engine epochs, and standing reclaim demands);
//! - [`ReclaimControl`] (in-flight `Event::Reclaim` notification deduplication, deferred
//!   `exhausted: true` reports, reclaim failure causes, Transfer Server `TransferContext`
//!   reclaim/transient-pin state, and freed-GPU markers).
//!
//! Composing [`ReclaimControl`] beside [`ReclaimQueue`] inside one verified [`Machine`] keeps
//! every protocol-advancing transition atomic under a single `Machine::take` entry point while
//! leaving the existing 9,200-line `ReclaimQueue` proofs untouched at default Verus rlimit.

use vstd::prelude::*;

use super::reclaim::{
    OverrunEntry, PendingEntry, PendingId, ReclaimDemand, ReclaimImage, ReclaimInput,
    ReclaimOutput, ReclaimQueue, WindowOwner,
};
use super::types::{DeploymentId, EpochId, LocationId, ProcId};
use crate::collections::{FifoQueue, copy_vec};
use crate::machine::Machine;

verus! {

/// Plain snapshot of [`ReclaimControl`]'s persistent fields.
pub(crate) struct ReclaimControlSnapshot {
    pub(crate) in_flight_reclaim: Vec<(LocationId, DeploymentId, EpochId, u64)>,
    pub(crate) transfer_reclaim_in_flight: Vec<LocationId>,
    pub(crate) reclaim_failures: Vec<(LocationId, ProcId, String)>,
}

/// Verified control state embedded privately inside [`super::ReclaimQueue`].
pub(crate) struct ReclaimControl {
    /// Maximum `Event::Reclaim` byte demand in flight per `(gpu, deployment, epoch)`.
    /// Unique by `(gpu, deployment, epoch)`; every `bytes > 0`.
    in_flight_reclaim: Vec<(LocationId, DeploymentId, EpochId, u64)>,
    /// Deferred `Request::Reclaimed { exhausted: true }` reports per `(gpu, proc_id)`.
    /// Unique by `(gpu, proc_id)`.
    deferred_exhausted: Vec<(LocationId, ProcId)>,
    /// Last failed reclaim pass cause per `(gpu, proc_id)`.
    /// Unique by `(gpu, proc_id)`.
    reclaim_failures: Vec<(LocationId, ProcId, String)>,
    /// GPUs where an explicit `Event::Reclaim` is in flight to the Transfer Server.
    /// Unique by `gpu`.
    transfer_reclaim_in_flight: Vec<LocationId>,
    /// GPU transiently pinned while flushing `TransferContext`-only waiters ahead of an
    /// incoming Transfer Server `Request::Quota(Staging > 0)` or `Request::RequestReclaim`.
    transfer_pinned_transient: Option<LocationId>,
    /// GPUs where device storage or reservations were freed since the last drain.
    /// Unique by `gpu`.
    freed_gpus: Vec<LocationId>,
}

// ---------------------------------------------------------------------------
// Specification helpers
// ---------------------------------------------------------------------------

spec fn in_flight_wf(xs: Seq<(LocationId, DeploymentId, EpochId, u64)>) -> bool {
    &&& (forall|i: int| 0 <= i < xs.len() ==> (#[trigger] xs[i]).3 > 0)
    &&& (forall|i: int, j: int|
        0 <= i < j < xs.len() ==> {
            let a = #[trigger] xs[i];
            let b = #[trigger] xs[j];
            !(a.0 == b.0 && a.1 == b.1 && a.2 == b.2)
        })
}

spec fn pairs_unique(xs: Seq<(LocationId, ProcId)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < xs.len() ==> {
            let a = #[trigger] xs[i];
            let b = #[trigger] xs[j];
            !(a.0 == b.0 && a.1 == b.1)
        }
}

spec fn failures_unique(xs: Seq<(LocationId, ProcId, String)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < xs.len() ==> {
            let a = #[trigger] xs[i];
            let b = #[trigger] xs[j];
            !(a.0 == b.0 && a.1 == b.1)
        }
}

spec fn gpus_unique(xs: Seq<LocationId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < xs.len() ==> xs[i] != xs[j]
}

fn clone_string(src: &String) -> (res: String)
    ensures
        res@ == src@,
{
    let mut out = String::new();
    out.push_str(src.as_str());
    out
}

fn copy_failures(src: &Vec<(LocationId, ProcId, String)>) -> (res: Vec<(LocationId, ProcId, String)>)
    ensures
        res@.len() == src@.len(),
        forall|i: int|
            0 <= i < src@.len() ==> {
                let a = #[trigger] res@[i];
                let b = src@[i];
                a.0 == b.0 && a.1 == b.1 && a.2@ == b.2@
            },
{
    let mut out: Vec<(LocationId, ProcId, String)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int|
                0 <= k < i ==> {
                    let a = #[trigger] out@[k];
                    let b = src@[k];
                    a.0 == b.0 && a.1 == b.1 && a.2@ == b.2@
                },
        decreases src@.len() - i,
    {
        let entry = &src[i];
        out.push((entry.0, entry.1, clone_string(&entry.2)));
        i += 1;
    }
    out
}

fn check_in_flight_wf(xs: &Vec<(LocationId, DeploymentId, EpochId, u64)>) -> (res: bool)
    ensures
        res == in_flight_wf(xs@),
{
    let len = xs.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == xs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] xs@[k]).3 > 0,
            forall|a: int, b: int|
                0 <= a < i && a < b < len ==> {
                    let x = #[trigger] xs@[a];
                    let y = #[trigger] xs@[b];
                    !(x.0 == y.0 && x.1 == y.1 && x.2 == y.2)
                },
        decreases len - i,
    {
        let cur = xs[i];
        if cur.3 == 0 {
            return false;
        }
        let mut j: usize = i + 1;
        while j < len
            invariant
                i + 1 <= j <= len,
                len == xs@.len(),
                cur == xs@[i as int],
                forall|b: int|
                    i < b < j ==> {
                        let y = #[trigger] xs@[b];
                        !(cur.0 == y.0 && cur.1 == y.1 && cur.2 == y.2)
                    },
            decreases len - j,
        {
            let other = xs[j];
            if cur.0 == other.0 && cur.1 == other.1 && cur.2 == other.2 {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn check_gpus_unique(xs: &Vec<LocationId>) -> (res: bool)
    ensures
        res == gpus_unique(xs@),
{
    let len = xs.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == xs@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < len ==> xs@[a] != xs@[b],
        decreases len - i,
    {
        let cur = xs[i];
        let mut j: usize = i + 1;
        while j < len
            invariant
                i + 1 <= j <= len,
                len == xs@.len(),
                cur == xs@[i as int],
                forall|b: int| i < b < j ==> cur != xs@[b],
            decreases len - j,
        {
            if cur == xs[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn check_failures_unique(xs: &Vec<(LocationId, ProcId, String)>) -> (res: bool)
    ensures
        res == failures_unique(xs@),
{
    let len = xs.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == xs@.len(),
            forall|a: int, b: int|
                0 <= a < i && a < b < len ==> {
                    let x = #[trigger] xs@[a];
                    let y = #[trigger] xs@[b];
                    !(x.0 == y.0 && x.1 == y.1)
                },
        decreases len - i,
    {
        let cur_gpu = xs[i].0;
        let cur_proc = xs[i].1;
        let mut j: usize = i + 1;
        while j < len
            invariant
                i + 1 <= j <= len,
                len == xs@.len(),
                cur_gpu == xs@[i as int].0,
                cur_proc == xs@[i as int].1,
                forall|b: int|
                    i < b < j ==> {
                        let y = #[trigger] xs@[b];
                        !(cur_gpu == y.0 && cur_proc == y.1)
                    },
            decreases len - j,
        {
            let other = &xs[j];
            if cur_gpu == other.0 && cur_proc == other.1 {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn contains_gpu(xs: &Vec<LocationId>, gpu: LocationId) -> (res: bool)
    ensures
        res == exists|i: int| 0 <= i < xs@.len() && xs@[i] == gpu,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            0 <= i <= xs@.len(),
            forall|k: int| 0 <= k < i ==> xs@[k] != gpu,
        decreases xs@.len() - i,
    {
        if xs[i] == gpu {
            return true;
        }
        i += 1;
    }
    false
}

fn insert_gpu_unique(xs: &mut Vec<LocationId>, gpu: LocationId) -> (inserted: bool)
    requires
        gpus_unique(old(xs)@),
    ensures
        gpus_unique(final(xs)@),
{
    if contains_gpu(xs, gpu) {
        return false;
    }
    xs.push(gpu);
    true
}

fn remove_gpu(xs: &mut Vec<LocationId>, gpu: LocationId)
    requires
        gpus_unique(old(xs)@),
    ensures
        gpus_unique(final(xs)@),
{
    let mut kept: Vec<LocationId> = Vec::new();
    let len = xs.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == xs@.len(),
            gpus_unique(xs@),
            gpus_unique(kept@),
            forall|k: int| 0 <= k < kept@.len() ==> exists|m: int| 0 <= m < i && (#[trigger] kept@[k]) == xs@[m],
        decreases len - i,
    {
        let cur = xs[i];
        if cur != gpu {
            let ghost old_kept = kept@;
            kept.push(cur);
            proof {
                assert(gpus_unique(kept@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < kept@.len()
                        implies kept@[a] != kept@[b] by {
                        if b < old_kept.len() {
                            assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                        } else {
                            let m = choose|m: int| 0 <= m < i && old_kept[a] == xs@[m];
                            assert(xs@[m] != xs@[i as int]);
                        }
                    };
                };
                assert forall|k: int| 0 <= k < kept@.len()
                    implies exists|m: int| 0 <= m < i + 1 && (#[trigger] kept@[k]) == xs@[m] by {
                    if k < old_kept.len() {
                        let m = choose|m: int| 0 <= m < i && old_kept[k] == xs@[m];
                        assert(0 <= m < i + 1 && kept@[k] == xs@[m]);
                    } else {
                        assert(0 <= i < i + 1 && kept@[k] == xs@[i as int]);
                    }
                };
            }
        }
        i += 1;
    }
    *xs = kept;
}

impl ReclaimControl {
    /// Structural invariant preserved by every control-state operation.
    pub(crate) closed spec fn wf(&self) -> bool {
        &&& in_flight_wf(self.in_flight_reclaim@)
        &&& pairs_unique(self.deferred_exhausted@)
        &&& failures_unique(self.reclaim_failures@)
        &&& gpus_unique(self.transfer_reclaim_in_flight@)
        &&& gpus_unique(self.freed_gpus@)
    }

    /// Whether all transient (non-boundary) control fields are empty.
    pub(crate) closed spec fn spec_transient_empty(&self) -> bool {
        self.deferred_exhausted@.len() == 0
            && self.transfer_pinned_transient.is_none()
            && self.freed_gpus@.len() == 0
    }

    /// Well-formedness of the persistent control fields carried in [`super::ReclaimImage`].
    pub(crate) closed spec fn spec_image_wf(
        in_flight: Seq<(LocationId, DeploymentId, EpochId, u64)>,
        transfer_reclaim: Seq<LocationId>,
        failures: Seq<(LocationId, ProcId, String)>,
    ) -> bool {
        in_flight_wf(in_flight)
            && gpus_unique(transfer_reclaim)
            && failures_unique(failures)
    }

    /// Whether `self`'s persistent control tables match the given image tables.
    pub(crate) closed spec fn spec_matches_image(
        &self,
        in_flight: Seq<(LocationId, DeploymentId, EpochId, u64)>,
        transfer_reclaim: Seq<LocationId>,
        failures: Seq<(LocationId, ProcId, String)>,
    ) -> bool {
        &&& in_flight == self.in_flight_reclaim@
        &&& transfer_reclaim == self.transfer_reclaim_in_flight@
        &&& failures.len() == self.reclaim_failures@.len()
        &&& (forall|i: int|
            0 <= i < failures.len() ==> {
                let a = #[trigger] failures[i];
                let b = self.reclaim_failures@[i];
                a.0 == b.0 && a.1 == b.1 && a.2@ == b.2@
            })
    }

    /// Creates an empty [`ReclaimControl`].
    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_transient_empty(),
    {
        Self {
            in_flight_reclaim: Vec::new(),
            deferred_exhausted: Vec::new(),
            reclaim_failures: Vec::new(),
            transfer_reclaim_in_flight: Vec::new(),
            transfer_pinned_transient: None,
            freed_gpus: Vec::new(),
        }
    }

    /// Whether all transient (non-boundary) control fields are empty.
    pub(crate) fn is_transient_empty(&self) -> (res: bool)
        ensures
            res == self.spec_transient_empty(),
    {
        self.deferred_exhausted.is_empty()
            && self.transfer_pinned_transient.is_none()
            && self.freed_gpus.is_empty()
    }

    /// Validates the persistent control fields of a [`super::ReclaimImage`].
    pub(crate) fn check_image_wf(
        in_flight: &Vec<(LocationId, DeploymentId, EpochId, u64)>,
        transfer_reclaim: &Vec<LocationId>,
        failures: &Vec<(LocationId, ProcId, String)>,
    ) -> (res: bool)
        ensures
            res == Self::spec_image_wf(in_flight@, transfer_reclaim@, failures@),
    {
        check_in_flight_wf(in_flight)
            && check_gpus_unique(transfer_reclaim)
            && check_failures_unique(failures)
    }

    /// Snapshots persistent control fields into plain data for [`ReclaimCoordinatorImage`].
    pub(crate) fn snapshot(&self) -> (res: ReclaimControlSnapshot)
        requires
            self.wf(),
        ensures
            Self::spec_image_wf(
                res.in_flight_reclaim@,
                res.transfer_reclaim_in_flight@,
                res.reclaim_failures@,
            ),
            self.spec_matches_image(
                res.in_flight_reclaim@,
                res.transfer_reclaim_in_flight@,
                res.reclaim_failures@,
            ),
    {
        let in_flight_reclaim = copy_vec(&self.in_flight_reclaim);
        let transfer_reclaim_in_flight = copy_vec(&self.transfer_reclaim_in_flight);
        let reclaim_failures = copy_failures(&self.reclaim_failures);
        proof {
            assert(failures_unique(reclaim_failures@)) by {
                assert forall|i: int, j: int| 0 <= i < j < reclaim_failures@.len() implies {
                    let a = #[trigger] reclaim_failures@[i];
                    let b = #[trigger] reclaim_failures@[j];
                    !(a.0 == b.0 && a.1 == b.1)
                } by {
                    let a = reclaim_failures@[i];
                    let b = reclaim_failures@[j];
                    let orig_a = self.reclaim_failures@[i];
                    let orig_b = self.reclaim_failures@[j];
                    assert(a.0 == orig_a.0 && a.1 == orig_a.1);
                    assert(b.0 == orig_b.0 && b.1 == orig_b.1);
                };
            };
        }
        ReclaimControlSnapshot {
            in_flight_reclaim,
            transfer_reclaim_in_flight,
            reclaim_failures,
        }
    }

    /// Restores [`ReclaimControl`] from validated persistent image fields, failing closed (`None`)
    /// if any invariant fails.
    pub(crate) fn restore(
        in_flight: Vec<(LocationId, DeploymentId, EpochId, u64)>,
        transfer_reclaim: Vec<LocationId>,
        failures: Vec<(LocationId, ProcId, String)>,
    ) -> (res: Option<Self>)
        ensures
            res.is_some() <==> Self::spec_image_wf(in_flight@, transfer_reclaim@, failures@),
            match res {
                Some(c) => c.wf()
                    && c.spec_matches_image(in_flight@, transfer_reclaim@, failures@)
                    && c.spec_transient_empty(),
                None => true,
            },
    {
        if !Self::check_image_wf(&in_flight, &transfer_reclaim, &failures) {
            return None;
        }
        Some(Self {
            in_flight_reclaim: in_flight,
            deferred_exhausted: Vec::new(),
            reclaim_failures: failures,
            transfer_reclaim_in_flight: transfer_reclaim,
            transfer_pinned_transient: None,
            freed_gpus: Vec::new(),
        })
    }

    // -----------------------------------------------------------------------
    // In-flight reclaim notification deduplication
    // -----------------------------------------------------------------------

    /// Returns `true` iff `bytes > 0` and either no pass is in flight for `(gpu, dep, epoch)` or
    /// `bytes` strictly exceeds the in-flight byte demand.
    pub(crate) fn should_notify(
        &self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
        bytes: u64,
    ) -> bool {
        if bytes == 0 {
            return false;
        }
        let mut i: usize = 0;
        while i < self.in_flight_reclaim.len()
            invariant
                0 <= i <= self.in_flight_reclaim@.len(),
            decreases self.in_flight_reclaim@.len() - i,
        {
            let entry = self.in_flight_reclaim[i];
            if entry.0 == gpu && entry.1 == deployment && entry.2 == epoch {
                return bytes > entry.3;
            }
            i += 1;
        }
        true
    }

    /// Records or raises the in-flight byte demand for `(gpu, deployment, epoch)`.
    pub(crate) fn note_in_flight(
        &mut self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
        bytes: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if bytes == 0 {
            return;
        }
        let len = self.in_flight_reclaim.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.in_flight_reclaim@.len(),
                bytes > 0,
                self.wf(),
                forall|k: int|
                    0 <= k < i ==> {
                        let e = #[trigger] self.in_flight_reclaim@[k];
                        !(e.0 == gpu && e.1 == deployment && e.2 == epoch)
                    },
            decreases len - i,
        {
            let cur = self.in_flight_reclaim[i];
            if cur.0 == gpu && cur.1 == deployment && cur.2 == epoch {
                let raised = if bytes > cur.3 { bytes } else { cur.3 };
                self.in_flight_reclaim.set(i, (gpu, deployment, epoch, raised));
                return;
            }
            i += 1;
        }
        self.in_flight_reclaim.push((gpu, deployment, epoch, bytes));
    }

    /// Clears the in-flight marker for `(gpu, deployment, epoch)`.
    pub(crate) fn clear_in_flight(
        &mut self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept: Vec<(LocationId, DeploymentId, EpochId, u64)> = Vec::new();
        let len = self.in_flight_reclaim.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.in_flight_reclaim@.len(),
                in_flight_wf(self.in_flight_reclaim@),
                in_flight_wf(kept@),
                forall|k: int|
                    0 <= k < kept@.len() ==> exists|m: int|
                        0 <= m < i && (#[trigger] kept@[k]) == self.in_flight_reclaim@[m],
            decreases len - i,
        {
            let cur = self.in_flight_reclaim[i];
            if !(cur.0 == gpu && cur.1 == deployment && cur.2 == epoch) {
                let ghost old_kept = kept@;
                kept.push(cur);
                proof {
                    assert(in_flight_wf(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len() implies {
                            let x = #[trigger] kept@[a];
                            let y = #[trigger] kept@[b];
                            !(x.0 == y.0 && x.1 == y.1 && x.2 == y.2)
                        } by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < i && old_kept[a] == self.in_flight_reclaim@[m];
                                let xm = self.in_flight_reclaim@[m];
                                let xi = self.in_flight_reclaim@[i as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1 && xm.2 == xi.2));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies exists|m: int|
                            0 <= m < i + 1 && (#[trigger] kept@[k]) == self.in_flight_reclaim@[m] by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < i && old_kept[k] == self.in_flight_reclaim@[m];
                            assert(0 <= m < i + 1 && kept@[k] == self.in_flight_reclaim@[m]);
                        } else {
                            assert(0 <= i < i + 1 && kept@[k] == self.in_flight_reclaim@[i as int]);
                        }
                    };
                }
            }
            i += 1;
        }
        self.in_flight_reclaim = kept;
    }

    /// Clears all in-flight markers for `(deployment, epoch)` across all GPUs.
    pub(crate) fn clear_epoch_in_flight(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept: Vec<(LocationId, DeploymentId, EpochId, u64)> = Vec::new();
        let len = self.in_flight_reclaim.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.in_flight_reclaim@.len(),
                in_flight_wf(self.in_flight_reclaim@),
                in_flight_wf(kept@),
                forall|k: int|
                    0 <= k < kept@.len() ==> exists|m: int|
                        0 <= m < i && (#[trigger] kept@[k]) == self.in_flight_reclaim@[m],
            decreases len - i,
        {
            let cur = self.in_flight_reclaim[i];
            if cur.1 != deployment || cur.2 != epoch {
                let ghost old_kept = kept@;
                kept.push(cur);
                proof {
                    assert(in_flight_wf(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len() implies {
                            let x = #[trigger] kept@[a];
                            let y = #[trigger] kept@[b];
                            !(x.0 == y.0 && x.1 == y.1 && x.2 == y.2)
                        } by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < i && old_kept[a] == self.in_flight_reclaim@[m];
                                let xm = self.in_flight_reclaim@[m];
                                let xi = self.in_flight_reclaim@[i as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1 && xm.2 == xi.2));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies exists|m: int|
                            0 <= m < i + 1 && (#[trigger] kept@[k]) == self.in_flight_reclaim@[m] by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < i && old_kept[k] == self.in_flight_reclaim@[m];
                            assert(0 <= m < i + 1 && kept@[k] == self.in_flight_reclaim@[m]);
                        } else {
                            assert(0 <= i < i + 1 && kept@[k] == self.in_flight_reclaim@[i as int]);
                        }
                    };
                }
            }
            i += 1;
        }
        self.in_flight_reclaim = kept;
    }

    pub(crate) fn in_flight_reclaim(&self) -> &[(LocationId, DeploymentId, EpochId, u64)] {
        self.in_flight_reclaim.as_slice()
    }

    // -----------------------------------------------------------------------
    // Deferred exhausted reports
    // -----------------------------------------------------------------------

    /// Defers an `exhausted: true` report from `proc_id` on `gpu` (deduplicated).
    pub(crate) fn defer_exhausted(&mut self, gpu: LocationId, proc_id: ProcId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut i: usize = 0;
        while i < self.deferred_exhausted.len()
            invariant
                0 <= i <= self.deferred_exhausted@.len(),
                self.wf(),
                forall|k: int|
                    0 <= k < i ==> {
                        let e = #[trigger] self.deferred_exhausted@[k];
                        !(e.0 == gpu && e.1 == proc_id)
                    },
            decreases self.deferred_exhausted@.len() - i,
        {
            let cur = self.deferred_exhausted[i];
            if cur.0 == gpu && cur.1 == proc_id {
                return;
            }
            i += 1;
        }
        self.deferred_exhausted.push((gpu, proc_id));
    }

    /// Removes a deferred exhausted report for `(gpu, proc_id)`.
    pub(crate) fn clear_deferred_head(&mut self, gpu: LocationId, proc_id: ProcId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept: Vec<(LocationId, ProcId)> = Vec::new();
        let len = self.deferred_exhausted.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.deferred_exhausted@.len(),
                pairs_unique(self.deferred_exhausted@),
                pairs_unique(kept@),
                forall|k: int|
                    0 <= k < kept@.len() ==> exists|m: int|
                        0 <= m < i && (#[trigger] kept@[k]) == self.deferred_exhausted@[m],
            decreases len - i,
        {
            let cur = self.deferred_exhausted[i];
            if !(cur.0 == gpu && cur.1 == proc_id) {
                let ghost old_kept = kept@;
                kept.push(cur);
                proof {
                    assert(pairs_unique(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len() implies {
                            let x = #[trigger] kept@[a];
                            let y = #[trigger] kept@[b];
                            !(x.0 == y.0 && x.1 == y.1)
                        } by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < i && old_kept[a] == self.deferred_exhausted@[m];
                                let xm = self.deferred_exhausted@[m];
                                let xi = self.deferred_exhausted@[i as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies exists|m: int|
                            0 <= m < i + 1 && (#[trigger] kept@[k]) == self.deferred_exhausted@[m] by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < i && old_kept[k] == self.deferred_exhausted@[m];
                            assert(0 <= m < i + 1 && kept@[k] == self.deferred_exhausted@[m]);
                        } else {
                            assert(0 <= i < i + 1 && kept@[k] == self.deferred_exhausted@[i as int]);
                        }
                    };
                }
            }
            i += 1;
        }
        self.deferred_exhausted = kept;
    }

    /// Removes and returns all deferred exhausted `proc_id`s on `gpu` in FIFO order.
    pub(crate) fn take_deferred_on(&mut self, gpu: LocationId) -> (res: Vec<ProcId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut taken: Vec<ProcId> = Vec::new();
        let mut kept: Vec<(LocationId, ProcId)> = Vec::new();
        let len = self.deferred_exhausted.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.deferred_exhausted@.len(),
                pairs_unique(self.deferred_exhausted@),
                pairs_unique(kept@),
                forall|k: int|
                    0 <= k < kept@.len() ==> exists|m: int|
                        0 <= m < i && (#[trigger] kept@[k]) == self.deferred_exhausted@[m],
            decreases len - i,
        {
            let cur = self.deferred_exhausted[i];
            if cur.0 == gpu {
                taken.push(cur.1);
            } else {
                let ghost old_kept = kept@;
                kept.push(cur);
                proof {
                    assert(pairs_unique(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len() implies {
                            let x = #[trigger] kept@[a];
                            let y = #[trigger] kept@[b];
                            !(x.0 == y.0 && x.1 == y.1)
                        } by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < i && old_kept[a] == self.deferred_exhausted@[m];
                                let xm = self.deferred_exhausted@[m];
                                let xi = self.deferred_exhausted@[i as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies exists|m: int|
                            0 <= m < i + 1 && (#[trigger] kept@[k]) == self.deferred_exhausted@[m] by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < i && old_kept[k] == self.deferred_exhausted@[m];
                            assert(0 <= m < i + 1 && kept@[k] == self.deferred_exhausted@[m]);
                        } else {
                            assert(0 <= i < i + 1 && kept@[k] == self.deferred_exhausted@[i as int]);
                        }
                    };
                }
            }
            i += 1;
        }
        self.deferred_exhausted = kept;
        taken
    }

    pub(crate) fn has_deferred_on(&self, gpu: LocationId) -> bool {
        let mut i: usize = 0;
        while i < self.deferred_exhausted.len()
            invariant
                0 <= i <= self.deferred_exhausted@.len(),
            decreases self.deferred_exhausted@.len() - i,
        {
            if self.deferred_exhausted[i].0 == gpu {
                return true;
            }
            i += 1;
        }
        false
    }

    pub(crate) fn deferred_gpus(&self) -> Vec<LocationId> {
        let mut gpus: Vec<LocationId> = Vec::new();
        let mut i: usize = 0;
        while i < self.deferred_exhausted.len()
            invariant
                0 <= i <= self.deferred_exhausted@.len(),
            decreases self.deferred_exhausted@.len() - i,
        {
            let gpu = self.deferred_exhausted[i].0;
            if !contains_gpu(&gpus, gpu) {
                gpus.push(gpu);
            }
            i += 1;
        }
        gpus
    }

    pub(crate) fn deferred_heads_on(&self, gpu: LocationId) -> Vec<ProcId> {
        let mut heads: Vec<ProcId> = Vec::new();
        let mut i: usize = 0;
        while i < self.deferred_exhausted.len()
            invariant
                0 <= i <= self.deferred_exhausted@.len(),
            decreases self.deferred_exhausted@.len() - i,
        {
            let cur = self.deferred_exhausted[i];
            if cur.0 == gpu {
                heads.push(cur.1);
            }
            i += 1;
        }
        heads
    }

    // -----------------------------------------------------------------------
    // Reclaim failure causes
    // -----------------------------------------------------------------------

    /// Records or replaces the last failed reclaim cause for `(gpu, proc_id)`.
    pub(crate) fn record_failure(&mut self, gpu: LocationId, proc_id: ProcId, reason: String)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let len = self.reclaim_failures.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.reclaim_failures@.len(),
                self.wf(),
                forall|k: int|
                    0 <= k < i ==> {
                        let e = #[trigger] self.reclaim_failures@[k];
                        !(e.0 == gpu && e.1 == proc_id)
                    },
            decreases len - i,
        {
            if self.reclaim_failures[i].0 == gpu && self.reclaim_failures[i].1 == proc_id {
                self.reclaim_failures.set(i, (gpu, proc_id, reason));
                return;
            }
            i += 1;
        }
        self.reclaim_failures.push((gpu, proc_id, reason));
    }

    /// Clears the last failed reclaim cause for `(gpu, proc_id)`.
    pub(crate) fn clear_failure(&mut self, gpu: LocationId, proc_id: ProcId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept: Vec<(LocationId, ProcId, String)> = Vec::new();
        let len = self.reclaim_failures.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == self.reclaim_failures@.len(),
                failures_unique(self.reclaim_failures@),
                failures_unique(kept@),
                forall|k: int|
                    0 <= k < kept@.len() ==> exists|m: int|
                        0 <= m < i
                            && (#[trigger] kept@[k]).0 == self.reclaim_failures@[m].0
                            && kept@[k].1 == self.reclaim_failures@[m].1,
            decreases len - i,
        {
            let cur_gpu = self.reclaim_failures[i].0;
            let cur_proc = self.reclaim_failures[i].1;
            if !(cur_gpu == gpu && cur_proc == proc_id) {
                let reason = clone_string(&self.reclaim_failures[i].2);
                let ghost old_kept = kept@;
                kept.push((cur_gpu, cur_proc, reason));
                proof {
                    assert(failures_unique(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len() implies {
                            let x = #[trigger] kept@[a];
                            let y = #[trigger] kept@[b];
                            !(x.0 == y.0 && x.1 == y.1)
                        } by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < i
                                        && old_kept[a].0 == self.reclaim_failures@[m].0
                                        && old_kept[a].1 == self.reclaim_failures@[m].1;
                                let xm = self.reclaim_failures@[m];
                                let xi = self.reclaim_failures@[i as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies exists|m: int|
                            0 <= m < i + 1
                                && (#[trigger] kept@[k]).0 == self.reclaim_failures@[m].0
                                && kept@[k].1 == self.reclaim_failures@[m].1 by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < i
                                    && old_kept[k].0 == self.reclaim_failures@[m].0
                                    && old_kept[k].1 == self.reclaim_failures@[m].1;
                            assert(0 <= m < i + 1
                                && kept@[k].0 == self.reclaim_failures@[m].0
                                && kept@[k].1 == self.reclaim_failures@[m].1);
                        } else {
                            assert(0 <= i < i + 1
                                && kept@[k].0 == self.reclaim_failures@[i as int].0
                                && kept@[k].1 == self.reclaim_failures@[i as int].1);
                        }
                    };
                }
            }
            i += 1;
        }
        self.reclaim_failures = kept;
    }

    pub(crate) fn reclaim_failures(&self) -> &[(LocationId, ProcId, String)] {
        self.reclaim_failures.as_slice()
    }

    // -----------------------------------------------------------------------
    // Process disconnect cleanup
    // -----------------------------------------------------------------------

    /// Removes all deferred-exhausted and failure-cause records owned by disconnected `proc_id`.
    pub(crate) fn remove_proc(&mut self, proc_id: ProcId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept_def: Vec<(LocationId, ProcId)> = Vec::new();
        let dlen = self.deferred_exhausted.len();
        let mut di: usize = 0;
        while di < dlen
            invariant
                0 <= di <= dlen,
                dlen == self.deferred_exhausted@.len(),
                pairs_unique(self.deferred_exhausted@),
                pairs_unique(kept_def@),
                forall|k: int|
                    0 <= k < kept_def@.len() ==> exists|m: int|
                        0 <= m < di && (#[trigger] kept_def@[k]) == self.deferred_exhausted@[m],
            decreases dlen - di,
        {
            let cur = self.deferred_exhausted[di];
            if cur.1 != proc_id {
                let ghost old_kept = kept_def@;
                kept_def.push(cur);
                proof {
                    assert(pairs_unique(kept_def@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept_def@.len() implies {
                            let x = #[trigger] kept_def@[a];
                            let y = #[trigger] kept_def@[b];
                            !(x.0 == y.0 && x.1 == y.1)
                        } by {
                            if b < old_kept.len() {
                                assert(kept_def@[a] == old_kept[a] && kept_def@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < di && old_kept[a] == self.deferred_exhausted@[m];
                                let xm = self.deferred_exhausted@[m];
                                let xi = self.deferred_exhausted@[di as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept_def@.len()
                        implies exists|m: int|
                            0 <= m < di + 1
                                && (#[trigger] kept_def@[k]) == self.deferred_exhausted@[m] by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < di && old_kept[k] == self.deferred_exhausted@[m];
                            assert(0 <= m < di + 1 && kept_def@[k] == self.deferred_exhausted@[m]);
                        } else {
                            assert(0 <= di < di + 1
                                && kept_def@[k] == self.deferred_exhausted@[di as int]);
                        }
                    };
                }
            }
            di += 1;
        }
        self.deferred_exhausted = kept_def;

        let mut kept_fail: Vec<(LocationId, ProcId, String)> = Vec::new();
        let flen = self.reclaim_failures.len();
        let mut fi: usize = 0;
        while fi < flen
            invariant
                0 <= fi <= flen,
                flen == self.reclaim_failures@.len(),
                failures_unique(self.reclaim_failures@),
                failures_unique(kept_fail@),
                forall|k: int|
                    0 <= k < kept_fail@.len() ==> exists|m: int|
                        0 <= m < fi
                            && (#[trigger] kept_fail@[k]).0 == self.reclaim_failures@[m].0
                            && kept_fail@[k].1 == self.reclaim_failures@[m].1,
            decreases flen - fi,
        {
            let cur_gpu = self.reclaim_failures[fi].0;
            let cur_proc = self.reclaim_failures[fi].1;
            if cur_proc != proc_id {
                let reason = clone_string(&self.reclaim_failures[fi].2);
                let ghost old_kept = kept_fail@;
                kept_fail.push((cur_gpu, cur_proc, reason));
                proof {
                    assert(failures_unique(kept_fail@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept_fail@.len() implies {
                            let x = #[trigger] kept_fail@[a];
                            let y = #[trigger] kept_fail@[b];
                            !(x.0 == y.0 && x.1 == y.1)
                        } by {
                            if b < old_kept.len() {
                                assert(kept_fail@[a] == old_kept[a] && kept_fail@[b] == old_kept[b]);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < fi
                                        && old_kept[a].0 == self.reclaim_failures@[m].0
                                        && old_kept[a].1 == self.reclaim_failures@[m].1;
                                let xm = self.reclaim_failures@[m];
                                let xi = self.reclaim_failures@[fi as int];
                                assert(!(xm.0 == xi.0 && xm.1 == xi.1));
                            }
                        };
                    };
                    assert forall|k: int| 0 <= k < kept_fail@.len()
                        implies exists|m: int|
                            0 <= m < fi + 1
                                && (#[trigger] kept_fail@[k]).0 == self.reclaim_failures@[m].0
                                && kept_fail@[k].1 == self.reclaim_failures@[m].1 by {
                        if k < old_kept.len() {
                            let m = choose|m: int|
                                0 <= m < fi
                                    && old_kept[k].0 == self.reclaim_failures@[m].0
                                    && old_kept[k].1 == self.reclaim_failures@[m].1;
                            assert(0 <= m < fi + 1
                                && kept_fail@[k].0 == self.reclaim_failures@[m].0
                                && kept_fail@[k].1 == self.reclaim_failures@[m].1);
                        } else {
                            assert(0 <= fi < fi + 1
                                && kept_fail@[k].0 == self.reclaim_failures@[fi as int].0
                                && kept_fail@[k].1 == self.reclaim_failures@[fi as int].1);
                        }
                    };
                }
            }
            fi += 1;
        }
        self.reclaim_failures = kept_fail;
    }

    // -----------------------------------------------------------------------
    // Transfer Server context reclaim & transient pin
    // -----------------------------------------------------------------------

    /// Arms a Transfer Server context release on `gpu`. Returns `true` iff a fresh
    /// `SendTransferReclaim` output should be emitted.
    pub(crate) fn arm_transfer_reclaim(
        &mut self,
        gpu: LocationId,
        bytes: u64,
        context_bytes_nonzero: bool,
    ) -> (emit: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if bytes == 0 {
            return false;
        }
        if !context_bytes_nonzero {
            remove_gpu(&mut self.transfer_reclaim_in_flight, gpu);
            return false;
        }
        insert_gpu_unique(&mut self.transfer_reclaim_in_flight, gpu)
    }

    /// Requests a Transfer Server context release on `gpu` when `releasable`. Returns `true` iff
    /// a fresh `SendTransferReclaim` output should be emitted.
    pub(crate) fn request_transfer_reclaim(
        &mut self,
        gpu: LocationId,
        bytes: u64,
        releasable: bool,
        context_bytes_nonzero: bool,
    ) -> (emit: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if bytes == 0 {
            return false;
        }
        if !releasable {
            if !context_bytes_nonzero {
                remove_gpu(&mut self.transfer_reclaim_in_flight, gpu);
            }
            return false;
        }
        insert_gpu_unique(&mut self.transfer_reclaim_in_flight, gpu)
    }

    pub(crate) fn clear_transfer_reclaim(&mut self, gpu: LocationId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        remove_gpu(&mut self.transfer_reclaim_in_flight, gpu);
    }

    pub(crate) fn set_transfer_pinned_transient(&mut self, gpu: Option<LocationId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        self.transfer_pinned_transient = gpu;
    }

    pub(crate) fn on_transfer_server_gone(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        self.transfer_reclaim_in_flight = Vec::new();
        self.transfer_pinned_transient = None;
    }

    pub(crate) fn is_transfer_reclaim_in_flight(&self, gpu: LocationId) -> bool {
        contains_gpu(&self.transfer_reclaim_in_flight, gpu)
    }

    pub(crate) fn transfer_reclaim_in_flight(&self) -> &[LocationId] {
        self.transfer_reclaim_in_flight.as_slice()
    }

    pub(crate) fn transfer_pinned_transient(&self) -> Option<LocationId> {
        self.transfer_pinned_transient
    }

    // -----------------------------------------------------------------------
    // Freed GPU tracking
    // -----------------------------------------------------------------------

    pub(crate) fn note_freed_gpu(&mut self, gpu: LocationId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let _ = insert_gpu_unique(&mut self.freed_gpus, gpu);
    }

    pub(crate) fn clear_freed_gpu(&mut self, gpu: LocationId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        remove_gpu(&mut self.freed_gpus, gpu);
    }

    pub(crate) fn drain_freed_gpus(&mut self) -> (res: Vec<LocationId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let drained = copy_vec(&self.freed_gpus);
        self.freed_gpus = Vec::new();
        drained
    }

    pub(crate) fn has_freed_gpus(&self) -> bool {
        !self.freed_gpus.is_empty()
    }

    pub(crate) fn freed_gpus(&self) -> &[LocationId] {
        self.freed_gpus.as_slice()
    }
}

// ===========================================================================
// Unified Verus-verified ReclaimCoordinator Machine
// ===========================================================================

/// Inputs to [`ReclaimCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimStep {
    /// Core window, pending queue, overrun, and standing reclaim demand transition.
    Queue(ReclaimInput),
    /// Re-notifies live, non-exhausted targeted epochs on `gpu` whose in-flight reclaim pass does
    /// not yet cover `bytes`, emitting [`ReclaimEvent::Queue`] (`SendReclaim`) to `eligible_heads`.
    NotifyShortfall {
        gpu: LocationId,
        bytes: u64,
        eligible_heads: Vec<ProcId>,
    },
    /// Clears an orphaned in-flight reclaim notification marker for `(gpu, deployment, epoch)`.
    ClearInFlightReclaim {
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    },
    /// Records an engine head's failed reclaim pass on `gpu` (`reason`, if resident) and either
    /// defers exhaustion while physical releases settle or completes the exhausted pass.
    ReclaimFailed {
        proc_id: ProcId,
        gpu: LocationId,
        reason: Option<String>,
        defer_exhausted: bool,
    },
    /// Defers a normal `Request::Reclaimed { exhausted: true }` from `proc_id` on `gpu` while
    /// physical releases settle, clearing any prior failure cause for `(gpu, proc_id)`.
    DeferExhausted {
        proc_id: ProcId,
        gpu: LocationId,
    },
    /// Replays all deferred `exhausted: true` reports on `gpu` for heads still in `eligible_heads`.
    FlushDeferredExhausted {
        gpu: LocationId,
        eligible_heads: Vec<ProcId>,
    },
    /// Arms an asynchronous Transfer Server context release on `gpu` for an active overrun.
    ArmTransferReclaim {
        gpu: LocationId,
        bytes: u64,
        context_bytes_nonzero: bool,
    },
    /// Requests a Transfer Server context release on `gpu` when `releasable`.
    RequestTransferReclaim {
        gpu: LocationId,
        bytes: u64,
        releasable: bool,
        context_bytes_nonzero: bool,
    },
    /// Clears any in-flight Transfer Server context release expectation on `gpu`.
    ClearTransferReclaim {
        gpu: LocationId,
    },
    /// Sets or clears the GPU transiently pinned while flushing `TransferContext`-only waiters.
    SetTransferPinnedTransient {
        gpu: Option<LocationId>,
    },
    /// Marks `gpu` as having freed device storage or reservations awaiting drain.
    NoteFreedGpu {
        gpu: LocationId,
    },
    /// Clears the freed-GPU marker for `gpu`.
    ClearFreedGpu {
        gpu: LocationId,
    },
    /// Drains all marked freed GPUs, emitting [`ReclaimEvent::FreedGpu`] for each.
    DrainFreedGpus,
}

/// Outputs emitted by [`ReclaimCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimEvent {
    /// Core reclaim queue output (`WindowGranted`, `SendReclaim`, `LiftReclaim`, etc.).
    Queue(ReclaimOutput),
    /// Send a memory-pressure `Event::Reclaim` of `bytes` on `gpu` to the Transfer Server.
    SendTransferReclaim {
        gpu: LocationId,
        bytes: u64,
    },
    /// A GPU marked by [`ReclaimStep::NoteFreedGpu`] was drained by [`ReclaimStep::DrainFreedGpus`].
    FreedGpu {
        gpu: LocationId,
    },
}

/// Plain snapshot of [`ReclaimCoordinator`] crossing an `exec` handover boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ReclaimCoordinatorImage {
    pub queue: ReclaimImage,
    pub in_flight_reclaim: Vec<(LocationId, DeploymentId, EpochId, u64)>,
    pub transfer_reclaim_in_flight: Vec<LocationId>,
    pub reclaim_failures: Vec<(LocationId, ProcId, String)>,
}

impl ReclaimCoordinatorImage {
    /// Structural well-formedness matching [`ReclaimCoordinator::wf`].
    pub closed spec fn spec_wf(&self) -> bool {
        self.queue.spec_wf()
            && ReclaimControl::spec_image_wf(
                self.in_flight_reclaim@,
                self.transfer_reclaim_in_flight@,
                self.reclaim_failures@,
            )
    }
}

/// Pure, Verus-verified machine unifying [`ReclaimQueue`] and all reclaim control state
/// (in-flight notifications, deferred exhausted reports, failure causes, TransferContext release
/// tracking, and freed-GPU markers) behind one [`Machine::take`] entry point.
pub struct ReclaimCoordinator {
    queue: ReclaimQueue,
    control: ReclaimControl,
    outputs: FifoQueue<ReclaimEvent>,
}

impl ReclaimCoordinator {
    /// Structural invariant preserved across every [`Machine::take`] step.
    pub closed spec fn wf(&self) -> bool {
        self.queue.wf() && self.control.wf() && self.outputs.wf()
    }

    /// Creates an empty [`ReclaimCoordinator`].
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
    {
        Self {
            queue: ReclaimQueue::new(),
            control: ReclaimControl::new(),
            outputs: FifoQueue::new(),
        }
    }

    /// Whether no GPU window, pending request, overrun, standing demand, or transient control
    /// marker remains active.
    pub closed spec fn spec_quiescent(&self) -> bool {
        self.queue.spec_quiescent() && self.control.spec_transient_empty()
    }

    /// Whether no GPU window, pending request, or transient control marker remains active
    /// (overruns and standing demands may cross a live handover boundary).
    pub closed spec fn spec_boundary_quiescent(&self) -> bool {
        self.queue.spec_boundary_quiescent() && self.control.spec_transient_empty()
    }

    /// Full quiescence check (`windows`, `pending`, `overruns`, `demands`, and transient control).
    pub fn is_quiescent(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_quiescent(),
    {
        self.queue.is_quiescent() && self.control.is_transient_empty()
    }

    /// Boundary quiescence check for live switchover (`windows`, `pending`, and transient control).
    pub fn is_boundary_quiescent(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_boundary_quiescent(),
    {
        self.queue.is_boundary_quiescent() && self.control.is_transient_empty()
    }

    /// Whether `self`'s live state matches `image`.
    pub closed spec fn spec_matches_image(&self, image: ReclaimCoordinatorImage) -> bool {
        self.queue.spec_matches_image(image.queue)
            && self.control.spec_matches_image(
                image.in_flight_reclaim@,
                image.transfer_reclaim_in_flight@,
                image.reclaim_failures@,
            )
    }

    /// Snapshots all persistent state into a [`ReclaimCoordinatorImage`].
    pub fn image(&self) -> (res: ReclaimCoordinatorImage)
        requires
            self.wf(),
        ensures
            self.spec_matches_image(res),
            res.spec_wf(),
    {
        let queue = self.queue.image();
        let snap = self.control.snapshot();
        ReclaimCoordinatorImage {
            queue,
            in_flight_reclaim: snap.in_flight_reclaim,
            transfer_reclaim_in_flight: snap.transfer_reclaim_in_flight,
            reclaim_failures: snap.reclaim_failures,
        }
    }

    /// Restores a [`ReclaimCoordinator`] from `image`, failing closed (`None`) on any invariant
    /// violation.
    pub fn restore(image: ReclaimCoordinatorImage) -> (res: Option<Self>)
        ensures
            res.is_some() <==> image.spec_wf(),
            match res {
                Some(c) => c.wf() && c.spec_matches_image(image),
                None => true,
            },
    {
        let Some(queue) = ReclaimQueue::restore(image.queue) else {
            return None;
        };
        let Some(control) = ReclaimControl::restore(
            image.in_flight_reclaim,
            image.transfer_reclaim_in_flight,
            image.reclaim_failures,
        ) else {
            return None;
        };
        Some(Self {
            queue,
            control,
            outputs: FifoQueue::new(),
        })
    }

    // -----------------------------------------------------------------------
    // Read-only queries
    // -----------------------------------------------------------------------

    pub fn window_holder(&self, gpu: LocationId) -> Option<WindowOwner> {
        self.queue.window_holder(gpu)
    }

    pub fn pending_on(&self, gpu: LocationId) -> Vec<PendingId> {
        self.queue.pending_on(gpu)
    }

    pub fn pending(&self) -> &[PendingEntry] {
        self.queue.pending()
    }

    pub fn pending_len(&self) -> usize {
        self.queue.pending_len()
    }

    pub fn pending_bytes(&self, id: PendingId) -> Option<u64> {
        self.queue.pending_bytes(id)
    }

    pub fn demands(&self) -> &[ReclaimDemand] {
        self.queue.demands()
    }

    pub fn has_demand_targeting(
        &self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    ) -> bool {
        self.queue.has_demand_targeting(gpu, deployment, epoch)
    }

    pub fn overruns(&self) -> &[OverrunEntry] {
        self.queue.overruns()
    }

    pub fn overrun_on(&self, gpu: LocationId) -> u64 {
        self.queue.overrun_on(gpu)
    }

    pub fn is_reclaimable_epoch(&self, deployment: DeploymentId, epoch: EpochId) -> bool {
        self.queue.is_reclaimable_epoch(deployment, epoch)
    }

    pub fn in_flight_reclaim(&self) -> &[(LocationId, DeploymentId, EpochId, u64)] {
        self.control.in_flight_reclaim()
    }

    pub fn has_deferred_exhausted_on(&self, gpu: LocationId) -> bool {
        self.control.has_deferred_on(gpu)
    }

    pub fn deferred_exhausted_gpus(&self) -> Vec<LocationId> {
        self.control.deferred_gpus()
    }

    pub fn deferred_exhausted_heads_on(&self, gpu: LocationId) -> Vec<ProcId> {
        self.control.deferred_heads_on(gpu)
    }

    pub fn reclaim_failures(&self) -> &[(LocationId, ProcId, String)] {
        self.control.reclaim_failures()
    }

    pub fn is_transfer_reclaim_in_flight(&self, gpu: LocationId) -> bool {
        self.control.is_transfer_reclaim_in_flight(gpu)
    }

    pub fn transfer_reclaim_in_flight(&self) -> &[LocationId] {
        self.control.transfer_reclaim_in_flight()
    }

    pub fn transfer_pinned_transient(&self) -> Option<LocationId> {
        self.control.transfer_pinned_transient()
    }

    pub fn has_freed_gpus(&self) -> bool {
        self.control.has_freed_gpus()
    }

    pub fn freed_gpus(&self) -> &[LocationId] {
        self.control.freed_gpus()
    }

    // -----------------------------------------------------------------------
    // Internal step helpers
    // -----------------------------------------------------------------------

    fn drain_queue_outputs(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        while let Some(out) = self.queue.pop_output()
            invariant
                self.wf(),
            decreases self.queue.spec_output_len(),
        {
            match out {
                ReclaimOutput::SendReclaim {
                    proc_id,
                    gpu,
                    deployment,
                    epoch,
                    bytes,
                } => {
                    self.control.clear_deferred_head(gpu, proc_id);
                    self.control.note_in_flight(gpu, deployment, epoch, bytes);
                }
                ReclaimOutput::LiftReclaim {
                    gpu,
                    deployment,
                    epoch,
                } => {
                    self.control.clear_in_flight(gpu, deployment, epoch);
                }
                _ => {}
            }
            self.outputs.push_back(ReclaimEvent::Queue(out));
        }
    }

    fn control_on_reclaimed(&mut self, proc_id: ProcId, gpu: LocationId, clear_failure: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if clear_failure {
            self.control.clear_failure(gpu, proc_id);
        }
        self.control.clear_deferred_head(gpu, proc_id);
        if let Some((dep, epoch)) = self.queue.live_proc_epoch(proc_id) {
            self.control.clear_in_flight(gpu, dep, epoch);
        }
    }

    fn do_queue_input(&mut self, input: ReclaimInput)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        match &input {
            ReclaimInput::EpochRetired { deployment, epoch } => {
                self.control.clear_epoch_in_flight(*deployment, *epoch);
            }
            ReclaimInput::ProcGone { proc_id } => {
                self.control.remove_proc(*proc_id);
            }
            ReclaimInput::TransferServerGone => {
                self.control.on_transfer_server_gone();
            }
            ReclaimInput::Reclaimed { proc_id, gpu, .. } => {
                self.control_on_reclaimed(*proc_id, *gpu, true);
            }
            ReclaimInput::TargetReleased {
                gpu,
                deployment,
                epoch,
            } => {
                self.control.clear_in_flight(*gpu, *deployment, *epoch);
            }
            _ => {}
        }
        self.queue.take(input);
        self.drain_queue_outputs();
    }

    fn do_notify_shortfall(
        &mut self,
        gpu: LocationId,
        bytes: u64,
        eligible_heads: Vec<ProcId>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if bytes == 0 {
            return;
        }
        let demands = self.queue.demands();
        let dlen = demands.len();
        let mut to_emit: Vec<(ProcId, DeploymentId, EpochId)> = Vec::new();
        let mut to_note: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut di: usize = 0;
        while di < dlen
            invariant
                0 <= di <= dlen,
                dlen == demands@.len(),
            decreases dlen - di,
        {
            let dem = demands[di];
            if dem.gpu == gpu
                && !dem.exhausted
                && self.control.should_notify(gpu, dem.deployment, dem.epoch, bytes)
            {
                let live = self.queue.live_procs();
                let mut any = false;
                let mut li: usize = 0;
                while li < live.len()
                    invariant
                        0 <= li <= live@.len(),
                    decreases live@.len() - li,
                {
                    let (pid, dep, ep) = live[li];
                    if dep == dem.deployment && ep == dem.epoch {
                        let mut ei: usize = 0;
                        let mut found = false;
                        while ei < eligible_heads.len()
                            invariant
                                0 <= ei <= eligible_heads@.len(),
                            decreases eligible_heads@.len() - ei,
                        {
                            if eligible_heads[ei] == pid {
                                found = true;
                                break;
                            }
                            ei += 1;
                        }
                        if found {
                            any = true;
                            to_emit.push((pid, dep, ep));
                        }
                    }
                    li += 1;
                }
                if any {
                    to_note.push((dem.deployment, dem.epoch));
                }
            }
            di += 1;
        }
        let mut ni: usize = 0;
        while ni < to_note.len()
            invariant
                0 <= ni <= to_note@.len(),
                self.wf(),
            decreases to_note@.len() - ni,
        {
            let (dep, ep) = to_note[ni];
            self.control.note_in_flight(gpu, dep, ep, bytes);
            ni += 1;
        }
        let mut mi: usize = 0;
        while mi < to_emit.len()
            invariant
                0 <= mi <= to_emit@.len(),
                self.wf(),
            decreases to_emit@.len() - mi,
        {
            let (pid, dep, ep) = to_emit[mi];
            self.control.clear_deferred_head(gpu, pid);
            self.outputs
                .push_back(ReclaimEvent::Queue(ReclaimOutput::SendReclaim {
                    proc_id: pid,
                    gpu,
                    deployment: dep,
                    epoch: ep,
                    bytes,
                }));
            mi += 1;
        }
    }

    fn do_reclaim_failed(
        &mut self,
        proc_id: ProcId,
        gpu: LocationId,
        reason: Option<String>,
        defer_exhausted: bool,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if let Some(cause) = reason {
            self.control.record_failure(gpu, proc_id, cause);
        }
        if defer_exhausted {
            self.control.defer_exhausted(gpu, proc_id);
        } else {
            self.control_on_reclaimed(proc_id, gpu, false);
            self.queue.take(ReclaimInput::Reclaimed {
                proc_id,
                gpu,
                exhausted: true,
            });
            self.drain_queue_outputs();
        }
    }

    fn do_flush_deferred_exhausted(&mut self, gpu: LocationId, eligible_heads: Vec<ProcId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let heads = self.control.take_deferred_on(gpu);
        let mut hi: usize = 0;
        while hi < heads.len()
            invariant
                0 <= hi <= heads@.len(),
                self.wf(),
            decreases heads@.len() - hi,
        {
            let pid = heads[hi];
            let mut ei: usize = 0;
            let mut eligible = false;
            while ei < eligible_heads.len()
                invariant
                    0 <= ei <= eligible_heads@.len(),
                decreases eligible_heads@.len() - ei,
            {
                if eligible_heads[ei] == pid {
                    eligible = true;
                    break;
                }
                ei += 1;
            }
            if eligible {
                self.control_on_reclaimed(pid, gpu, false);
                self.queue.take(ReclaimInput::Reclaimed {
                    proc_id: pid,
                    gpu,
                    exhausted: true,
                });
                self.drain_queue_outputs();
            }
            hi += 1;
        }
    }

    fn do_drain_freed_gpus(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let gpus = self.control.drain_freed_gpus();
        let mut i: usize = 0;
        while i < gpus.len()
            invariant
                0 <= i <= gpus@.len(),
                self.wf(),
            decreases gpus@.len() - i,
        {
            self.outputs.push_back(ReclaimEvent::FreedGpu { gpu: gpus[i] });
            i += 1;
        }
    }
}

impl Default for ReclaimCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for ReclaimCoordinator {
    type Input = ReclaimStep;
    type Output = ReclaimEvent;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(_pre: Self, post: Self, _input: Self::Input) -> bool {
        post.wf()
    }

    fn take(&mut self, input: ReclaimStep) {
        match input {
            ReclaimStep::Queue(q_in) => {
                self.do_queue_input(q_in);
            }
            ReclaimStep::NotifyShortfall {
                gpu,
                bytes,
                eligible_heads,
            } => {
                self.do_notify_shortfall(gpu, bytes, eligible_heads);
            }
            ReclaimStep::ClearInFlightReclaim {
                gpu,
                deployment,
                epoch,
            } => {
                self.control.clear_in_flight(gpu, deployment, epoch);
            }
            ReclaimStep::ReclaimFailed {
                proc_id,
                gpu,
                reason,
                defer_exhausted,
            } => {
                self.do_reclaim_failed(proc_id, gpu, reason, defer_exhausted);
            }
            ReclaimStep::DeferExhausted { proc_id, gpu } => {
                self.control.clear_failure(gpu, proc_id);
                self.control.defer_exhausted(gpu, proc_id);
            }
            ReclaimStep::FlushDeferredExhausted {
                gpu,
                eligible_heads,
            } => {
                self.do_flush_deferred_exhausted(gpu, eligible_heads);
            }
            ReclaimStep::ArmTransferReclaim {
                gpu,
                bytes,
                context_bytes_nonzero,
            } => {
                if self
                    .control
                    .arm_transfer_reclaim(gpu, bytes, context_bytes_nonzero)
                {
                    self.outputs
                        .push_back(ReclaimEvent::SendTransferReclaim { gpu, bytes });
                }
            }
            ReclaimStep::RequestTransferReclaim {
                gpu,
                bytes,
                releasable,
                context_bytes_nonzero,
            } => {
                if self.control.request_transfer_reclaim(
                    gpu,
                    bytes,
                    releasable,
                    context_bytes_nonzero,
                ) {
                    self.outputs
                        .push_back(ReclaimEvent::SendTransferReclaim { gpu, bytes });
                }
            }
            ReclaimStep::ClearTransferReclaim { gpu } => {
                self.control.clear_transfer_reclaim(gpu);
            }
            ReclaimStep::SetTransferPinnedTransient { gpu } => {
                self.control.set_transfer_pinned_transient(gpu);
            }
            ReclaimStep::NoteFreedGpu { gpu } => {
                self.control.note_freed_gpu(gpu);
            }
            ReclaimStep::ClearFreedGpu { gpu } => {
                self.control.clear_freed_gpu(gpu);
            }
            ReclaimStep::DrainFreedGpus => {
                self.do_drain_freed_gpus();
            }
        }
    }

    fn next(&mut self) -> Option<ReclaimEvent> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_storage::ReclaimRefusal;
    use crate::machine;

    fn connect(
        c: &mut ReclaimCoordinator,
        proc_id: ProcId,
        deployment: DeploymentId,
        epoch: EpochId,
    ) {
        c.take(ReclaimStep::Queue(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
            reclaimable: true,
        }));
    }

    #[test]
    fn coordinator_deduplicates_shortfalls_defers_failures_and_tracks_transfer_and_freed_gpus() {
        let mut c = ReclaimCoordinator::new();
        connect(&mut c, 10, 1, 1);
        connect(&mut c, 20, 1, 2);
        let _ = machine::drain(&mut c);

        // Enqueue creates demand(200) and records in_flight_reclaim = 200.
        c.take(ReclaimStep::Queue(ReclaimInput::Enqueue {
            id: 1,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 200,
            targets: vec![(1, 1)],
        }));
        let out = machine::drain(&mut c);
        assert!(
            out.contains(&ReclaimEvent::Queue(ReclaimOutput::SendReclaim {
                proc_id: 10,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 200,
            }))
        );
        assert_eq!(c.in_flight_reclaim(), &[(0, 1, 1, 200)]);

        // NotifyShortfall <= 200 is deduplicated; > 200 emits SendReclaim and raises in_flight.
        c.take(ReclaimStep::NotifyShortfall {
            gpu: 0,
            bytes: 150,
            eligible_heads: vec![10],
        });
        assert!(machine::drain(&mut c).is_empty());

        c.take(ReclaimStep::NotifyShortfall {
            gpu: 0,
            bytes: 350,
            eligible_heads: vec![10],
        });
        assert_eq!(
            machine::drain(&mut c),
            vec![ReclaimEvent::Queue(ReclaimOutput::SendReclaim {
                proc_id: 10,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 350,
            })]
        );
        assert_eq!(c.in_flight_reclaim(), &[(0, 1, 1, 350)]);

        // ReclaimFailed with defer_exhausted records cause, blocks quiescence, then replays on flush
        // while keeping the failure cause intact for refusal formatting.
        c.take(ReclaimStep::ReclaimFailed {
            proc_id: 10,
            gpu: 0,
            reason: Some("cuda busy".to_owned()),
            defer_exhausted: true,
        });
        assert!(machine::drain(&mut c).is_empty());
        assert!(c.has_deferred_exhausted_on(0));
        assert!(!c.is_boundary_quiescent());
        assert_eq!(c.reclaim_failures(), &[(0, 10, "cuda busy".to_owned())]);

        c.take(ReclaimStep::FlushDeferredExhausted {
            gpu: 0,
            eligible_heads: vec![10],
        });
        let out = machine::drain(&mut c);
        assert!(
            out.contains(&ReclaimEvent::Queue(ReclaimOutput::PendingRefused {
                id: 1,
                requester: WindowOwner::Proc(20),
                gpu: 0,
                reason: ReclaimRefusal::Exhausted,
            }))
        );
        assert!(!c.has_deferred_exhausted_on(0));
        assert_eq!(c.reclaim_failures(), &[(0, 10, "cuda busy".to_owned())]);
        assert!(c.in_flight_reclaim().is_empty());

        // A subsequent normal Reclaimed pass clears the recorded failure cause.
        c.take(ReclaimStep::Queue(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: false,
        }));
        let _ = machine::drain(&mut c);
        assert!(c.reclaim_failures().is_empty());

        // TransferContext reclaim deduplicates per GPU and clears on TransferServerGone.
        c.take(ReclaimStep::RequestTransferReclaim {
            gpu: 0,
            bytes: 512,
            releasable: true,
            context_bytes_nonzero: true,
        });
        assert_eq!(
            machine::drain(&mut c),
            vec![ReclaimEvent::SendTransferReclaim { gpu: 0, bytes: 512 }]
        );
        c.take(ReclaimStep::RequestTransferReclaim {
            gpu: 0,
            bytes: 512,
            releasable: true,
            context_bytes_nonzero: true,
        });
        assert!(machine::drain(&mut c).is_empty());
        assert!(c.is_transfer_reclaim_in_flight(0));

        // Image snapshot & restore roundtrips control fields and rejects corrupted images.
        let img = c.image();
        let restored = ReclaimCoordinator::restore(img.clone()).expect("valid image restores");
        assert_eq!(restored.image(), img);

        let mut zero_in_flight = img.clone();
        zero_in_flight.in_flight_reclaim.push((0, 1, 1, 0));
        assert!(ReclaimCoordinator::restore(zero_in_flight).is_none());

        let mut dup_transfer = img.clone();
        dup_transfer.transfer_reclaim_in_flight = vec![0, 0];
        assert!(ReclaimCoordinator::restore(dup_transfer).is_none());

        let mut dup_fail = img.clone();
        dup_fail.reclaim_failures = vec![(0, 10, "a".to_owned()), (0, 10, "b".to_owned())];
        assert!(ReclaimCoordinator::restore(dup_fail).is_none());

        // Transient pin and freed GPUs block boundary quiescence until cleared/drained.
        c.take(ReclaimStep::SetTransferPinnedTransient { gpu: Some(0) });
        assert!(!c.is_boundary_quiescent());
        c.take(ReclaimStep::Queue(ReclaimInput::TransferServerGone));
        let _ = machine::drain(&mut c);
        assert!(!c.is_transfer_reclaim_in_flight(0));
        assert_eq!(c.transfer_pinned_transient(), None);

        c.take(ReclaimStep::NoteFreedGpu { gpu: 2 });
        c.take(ReclaimStep::NoteFreedGpu { gpu: 2 });
        assert!(c.has_freed_gpus());
        assert!(!c.is_boundary_quiescent());
        c.take(ReclaimStep::DrainFreedGpus);
        assert_eq!(
            machine::drain(&mut c),
            vec![ReclaimEvent::FreedGpu { gpu: 2 }]
        );
        assert!(!c.has_freed_gpus());
        assert!(c.is_boundary_quiescent());
        assert!(c.is_quiescent());
    }
}
