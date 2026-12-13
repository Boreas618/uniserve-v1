//! Quota handovers and credits: the bytes a leaving epoch released at the Storage Server's
//! command that stay booked to the epoch that succeeds it.
//!
//! A credit changes allocation rights only. Neither the device's usage nor the room the device
//! ledger reports includes it: the bytes are free in the deployment's quota, and the credit says
//! how many of them the leaving epoch may not take back.
//!
//! Conservation: every byte the leaving epoch released is either still booked
//! ([`Credit::reserved`]) or drawn by the staying epoch ([`Credit::drawn`]),
//! `reserved + drawn == total` at all times. A release adds to `total` and `reserved` alike and
//! leaves `drawn` as it was; the staying epoch's occupancy moves bytes between `reserved` and
//! `drawn` and leaves `total` as it was.
//!
//! [`CreditBook`] is the single Verus-verified [`Machine`] owning all open [`Handover`] bookings
//! and [`GivenUp`] epoch records: every mutation of a [`Credit`] or of the handover table passes
//! exclusively through [`CreditBook::take`].

use vstd::prelude::*;

use super::types::{DeploymentId, EpochId, LocationId};
use crate::collections::{FifoQueue, copy_vec};
use crate::machine::Machine;

verus! {

/// The credit of one deployment, GPU and pair of epochs for the duration of an update's
/// preparation or rollback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Credit {
    /// Released bytes the staying epoch has not drawn.
    available: u64,
    /// Every byte the leaving epoch released into this credit.
    recovered: u64,
}

impl Credit {
    /// Creates an empty credit with zero released and zero booked bytes.
    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.reserved() == 0,
            res.total() == 0,
    {
        Self {
            available: 0,
            recovered: 0,
        }
    }

    /// The well-formedness every operation keeps: no more is booked than was released.
    pub closed spec fn wf(self) -> bool {
        self.available <= self.recovered
    }

    /// Runtime check equivalent to [`Self::wf`], used when validating a restored image.
    pub(crate) fn is_valid(&self) -> (res: bool)
        ensures
            res == self.wf(),
    {
        self.available <= self.recovered
    }

    /// The bytes still booked to the staying epoch.
    pub closed spec fn reserved(self) -> nat {
        self.available as nat
    }

    /// Every byte the leaving epoch released into the credit.
    pub closed spec fn total(self) -> nat {
        self.recovered as nat
    }

    /// The released bytes the staying epoch occupies.
    pub open spec fn drawn(self) -> int {
        self.total() - self.reserved()
    }

    /// The bytes other allocations of the leaving epoch must leave free for the staying epoch.
    pub fn remaining(&self) -> (bytes: u64)
        ensures
            bytes as nat == self.reserved(),
    {
        self.available
    }

    /// Every byte the leaving epoch released into the credit.
    pub fn recovered(&self) -> (bytes: u64)
        ensures
            bytes as nat == self.total(),
    {
        self.recovered
    }

    /// Books `bytes` the leaving epoch's charged bytes decreased by to the staying epoch. What the
    /// staying epoch drew stays as it was.
    pub(crate) fn released(&mut self, bytes: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).total() == if old(self).total() + bytes <= u64::MAX {
                old(self).total() + bytes
            } else {
                u64::MAX as int
            },
            final(self).drawn() == old(self).drawn(),
    {
        let room = u64::MAX - self.recovered;
        let added = if bytes > room { room } else { bytes };
        self.available += added;
        self.recovered += added;
    }

    /// Settles a change of the staying epoch's occupancy from `before` to `after` bytes: an
    /// increase draws on the credit, and a decrease (a failed or withdrawn allocation) returns to
    /// it no more than was drawn. The bytes released stay as they were, and what the staying epoch
    /// drew moves by exactly its change of occupancy within `0..=total`.
    pub(crate) fn settle(&mut self, before: u64, after: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).total() == old(self).total(),
            final(self).drawn() == {
                let drawn = old(self).drawn() + after as int - before as int;
                if drawn < 0 {
                    0
                } else if drawn > old(self).total() {
                    old(self).total() as int
                } else {
                    drawn
                }
            },
    {
        if after >= before {
            self.available = self.available.saturating_sub(after - before);
        } else {
            let returned = self.available.saturating_add(before - after);
            self.available = if returned > self.recovered { self.recovered } else { returned };
        }
    }
}

/// The handover of quota on one GPU from the epoch of a deployment that is leaving to one that
/// stays: from a serving epoch to the epoch that succeeds it while an update prepares the
/// successor, and back from a given-up target to the serving epoch once the update rolls back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Handover {
    pub gpu: LocationId,
    pub deployment: DeploymentId,
    pub source: EpochId,
    pub target: EpochId,
    /// The claim of the deployment the handover was opened under: a later claim's epochs are
    /// other epochs, whatever their numbers.
    pub claim: u64,
}

/// An epoch of a deployment its head gave up under one of its claims: `(deployment, claim, epoch)`.
pub type GivenUp = (DeploymentId, u64, EpochId);

/// The ledger facts of one deployment that determine which epochs are leaving and which handovers
/// remain active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeploymentEpochs {
    pub claim: u64,
    pub epochs: Vec<EpochId>,
    pub published: Vec<EpochId>,
    pub discarded: Vec<EpochId>,
}

/// Raw per-epoch occupancy figures read before and after one ledger step on `(gpu, deployment)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochDelta {
    pub epoch: EpochId,
    /// Exclusive storage bytes retained by `epoch` before the ledger step.
    pub exclusive_before: u64,
    /// Exclusive storage bytes retained by `epoch` after the ledger step.
    pub exclusive_after: u64,
    /// Deployment quota reservations before the step when this step stated `epoch`'s reservations
    /// (`0` otherwise).
    pub reservations_before: u64,
    /// Deployment quota reservations after the step when this step stated `epoch`'s reservations
    /// (`0` otherwise).
    pub reservations_after: u64,
}

/// Why an open [`Handover`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoverEndReason {
    /// The handover ceased to be active (successor published, claim replaced, or epoch retired).
    Inactive,
    /// The handover's target epoch was explicitly given up by the deployment's claiming head.
    GivenUp,
}

/// Inputs to [`CreditBook`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreditInput {
    /// Opens active handovers on `gpu` from `source` to each epoch in `targets` under `state`.
    Open {
        gpu: LocationId,
        deployment: DeploymentId,
        source: EpochId,
        targets: Vec<EpochId>,
        state: DeploymentEpochs,
    },
    /// Records `epochs` of `deployment` as given up under `state`, closes every booking targeting
    /// a given-up epoch, and opens reverse handovers from `epochs` to `state.published` on `gpus`
    /// plus every GPU where a booking ended.
    GiveUp {
        deployment: DeploymentId,
        epochs: Vec<EpochId>,
        gpus: Vec<LocationId>,
        state: DeploymentEpochs,
    },
    /// Settles all open handovers on `(gpu, deployment)` after a ledger step.
    Settle {
        gpu: LocationId,
        deployment: DeploymentId,
        state: Option<DeploymentEpochs>,
        storage_before: u64,
        storage_after: u64,
        deltas: Vec<EpochDelta>,
        demand_targets: Vec<EpochId>,
    },
    /// Records `epochs` of `deployment` as succeeded under `claim`: an epoch that left while its
    /// successor was prepared keeps leaving once the successor is published, until it retires.
    NoteSucceeded {
        deployment: DeploymentId,
        claim: u64,
        epochs: Vec<EpochId>,
    },
    /// Forgets `given_up` and `succeeded` entries for retired `(deployment, epoch)`.
    EpochRetired {
        deployment: DeploymentId,
        epoch: EpochId,
    },
}

/// Outputs emitted by [`CreditBook`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditOutput {
    /// A `GiveUp` input named an epoch that is not held or is already published.
    GiveUpRefused {
        epoch: EpochId,
    },
    /// `GiveUp` succeeded and updated `gpu_count` affected GPUs.
    GivenUp {
        deployment: DeploymentId,
        gpu_count: usize,
    },
    /// An open handover ended and its unused booking returned to the deployment's quota.
    HandoverEnded {
        pair: Handover,
        credit: Credit,
        reason: HandoverEndReason,
    },
    /// Bytes released by a leaving source were booked to its staying target.
    Booked {
        pair: Handover,
        bytes: u64,
        booked: u64,
        released: u64,
    },
    /// A staying target's occupancy changed the bytes booked to it.
    Settled {
        pair: Handover,
        before: u64,
        booked: u64,
        released: u64,
    },
    /// Quota availability on `gpu` changed; waiting admissions on `gpu` should be re-evaluated.
    GpuAffected {
        gpu: LocationId,
    },
}

/// Everything a [`CreditBook`] holds, as plain data crossing an `exec` handover boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct CreditImage {
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub credits: Vec<(Handover, Credit)>,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub given_up: Vec<GivenUp>,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub succeeded: Vec<GivenUp>,
}

/// Pure, Verus-verified machine owning all open quota handovers ([`Handover`] -> [`Credit`]),
/// given-up epochs ([`GivenUp`]), and succeeded predecessor epochs.
pub struct CreditBook {
    /// Open handovers kept in strict ascending [`handover_lt`] order so multi-source and
    /// multi-target booking/settlement order is deterministic and every key is unique.
    credits: Vec<(Handover, Credit)>,
    /// Unique `(deployment, claim, epoch)` tuples given up under their claim.
    given_up: Vec<GivenUp>,
    /// Unique `(deployment, claim, epoch)` tuples whose successors were published and that keep
    /// leaving until they retire.
    succeeded: Vec<GivenUp>,
    outputs: FifoQueue<CreditOutput>,
}

// ---------------------------------------------------------------------------
// Specification helpers
// ---------------------------------------------------------------------------

/// Strict lexicographic order on [`Handover`]: `(gpu, deployment, source, target, claim)`.
pub open spec fn handover_lt(a: Handover, b: Handover) -> bool {
    if a.gpu != b.gpu {
        a.gpu < b.gpu
    } else if a.deployment != b.deployment {
        a.deployment < b.deployment
    } else if a.source != b.source {
        a.source < b.source
    } else if a.target != b.target {
        a.target < b.target
    } else {
        a.claim < b.claim
    }
}

proof fn lemma_handover_lt_transitive(a: Handover, b: Handover, c: Handover)
    requires
        handover_lt(a, b),
        handover_lt(b, c),
    ensures
        handover_lt(a, c),
{
}

proof fn lemma_handover_lt_trichotomy(a: Handover, b: Handover)
    ensures
        handover_lt(a, b) || a == b || handover_lt(b, a),
        !(handover_lt(a, b) && handover_lt(b, a)),
        !(handover_lt(a, b) && a == b),
{
}

fn handover_lt_exec(a: Handover, b: Handover) -> (res: bool)
    ensures
        res == handover_lt(a, b),
{
    if a.gpu != b.gpu {
        a.gpu < b.gpu
    } else if a.deployment != b.deployment {
        a.deployment < b.deployment
    } else if a.source != b.source {
        a.source < b.source
    } else if a.target != b.target {
        a.target < b.target
    } else {
        a.claim < b.claim
    }
}

fn handover_eq_exec(a: Handover, b: Handover) -> (res: bool)
    ensures
        res == (a == b),
{
    a.gpu == b.gpu
        && a.deployment == b.deployment
        && a.source == b.source
        && a.target == b.target
        && a.claim == b.claim
}

spec fn credits_sorted(credits: Seq<(Handover, Credit)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < credits.len() ==> handover_lt((#[trigger] credits[i]).0, (#[trigger] credits[j]).0)
}

spec fn credits_valid(credits: Seq<(Handover, Credit)>) -> bool {
    forall|i: int|
        0 <= i < credits.len() ==> {
            let entry = #[trigger] credits[i];
            entry.0.source != entry.0.target && entry.1.wf()
        }
}

spec fn given_up_unique(given_up: Seq<GivenUp>) -> bool {
    forall|i: int, j: int| 0 <= i < j < given_up.len() ==> given_up[i] != given_up[j]
}

spec fn u64_contains(xs: Seq<u64>, target: u64) -> bool {
    exists|i: int| 0 <= i < xs.len() && xs[i] == target
}

spec fn given_up_contains(xs: Seq<GivenUp>, dep: DeploymentId, claim: u64, epoch: EpochId) -> bool {
    exists|i: int| 0 <= i < xs.len() && xs[i] == (dep, claim, epoch)
}

/// Whether `epoch` of `deployment` is leaving under `state`, `given_up`, and `succeeded`:
/// an epoch the head holds, not discarded, that it gave up under the current claim, whose
/// successor was published under the current claim, or a published epoch while an epoch the head
/// holds and did not give up is not yet published.
pub closed spec fn spec_leaving(
    given_up: Seq<GivenUp>,
    succeeded: Seq<GivenUp>,
    deployment: DeploymentId,
    state: DeploymentEpochs,
    epoch: EpochId,
) -> bool {
    u64_contains(state.epochs@, epoch)
        && !u64_contains(state.discarded@, epoch)
        && (given_up_contains(given_up, deployment, state.claim, epoch)
            || given_up_contains(succeeded, deployment, state.claim, epoch)
            || (u64_contains(state.published@, epoch)
                && exists|i: int|
                    0 <= i < state.epochs@.len()
                        && !u64_contains(state.published@, state.epochs@[i])
                        && !u64_contains(state.discarded@, state.epochs@[i])
                        && !given_up_contains(given_up, deployment, state.claim, state.epochs@[i])))
}

/// Whether `pair` still moves quota the way it was opened under `state`, `given_up`, and
/// `succeeded`.
pub closed spec fn spec_pair_active(
    given_up: Seq<GivenUp>,
    succeeded: Seq<GivenUp>,
    pair: Handover,
    state: DeploymentEpochs,
) -> bool {
    state.claim == pair.claim
        && u64_contains(state.epochs@, pair.source)
        && u64_contains(state.epochs@, pair.target)
        && spec_leaving(given_up, succeeded, pair.deployment, state, pair.source)
        && !spec_leaving(given_up, succeeded, pair.deployment, state, pair.target)
}

fn contains_u64(xs: &Vec<u64>, target: u64) -> (res: bool)
    ensures
        res == u64_contains(xs@, target),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            0 <= i <= xs@.len(),
            forall|k: int| 0 <= k < i ==> xs@[k] != target,
        decreases xs@.len() - i,
    {
        if xs[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

fn contains_u32(xs: &Vec<LocationId>, target: LocationId) -> (res: bool)
    ensures
        res == exists|i: int| 0 <= i < xs@.len() && xs@[i] == target,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            0 <= i <= xs@.len(),
            forall|k: int| 0 <= k < i ==> xs@[k] != target,
        decreases xs@.len() - i,
    {
        if xs[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

fn contains_given_up(
    xs: &Vec<GivenUp>,
    deployment: DeploymentId,
    claim: u64,
    epoch: EpochId,
) -> (res: bool)
    ensures
        res == given_up_contains(xs@, deployment, claim, epoch),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            0 <= i <= xs@.len(),
            forall|k: int| 0 <= k < i ==> xs@[k] != (deployment, claim, epoch),
        decreases xs@.len() - i,
    {
        let entry = xs[i];
        if entry.0 == deployment && entry.1 == claim && entry.2 == epoch {
            return true;
        }
        i += 1;
    }
    false
}

fn check_leaving(
    given_up: &Vec<GivenUp>,
    succeeded: &Vec<GivenUp>,
    deployment: DeploymentId,
    state: &DeploymentEpochs,
    epoch: EpochId,
) -> (res: bool)
    ensures
        res == spec_leaving(given_up@, succeeded@, deployment, *state, epoch),
{
    if !contains_u64(&state.epochs, epoch) || contains_u64(&state.discarded, epoch) {
        return false;
    }
    if contains_given_up(given_up, deployment, state.claim, epoch)
        || contains_given_up(succeeded, deployment, state.claim, epoch)
    {
        return true;
    }
    if !contains_u64(&state.published, epoch) {
        return false;
    }
    let mut i: usize = 0;
    while i < state.epochs.len()
        invariant
            0 <= i <= state.epochs@.len(),
            u64_contains(state.epochs@, epoch),
            !u64_contains(state.discarded@, epoch),
            u64_contains(state.published@, epoch),
            forall|k: int|
                0 <= k < i ==> (u64_contains(state.published@, state.epochs@[k])
                    || u64_contains(state.discarded@, state.epochs@[k])
                    || given_up_contains(given_up@, deployment, state.claim, state.epochs@[k])),
        decreases state.epochs@.len() - i,
    {
        let other = state.epochs[i];
        if !contains_u64(&state.published, other)
            && !contains_u64(&state.discarded, other)
            && !contains_given_up(given_up, deployment, state.claim, other)
        {
            proof {
                let idx = i as int;
                assert(0 <= idx < state.epochs@.len()
                    && !u64_contains(state.published@, state.epochs@[idx])
                    && !u64_contains(state.discarded@, state.epochs@[idx])
                    && !given_up_contains(given_up@, deployment, state.claim, state.epochs@[idx]));
            }
            return true;
        }
        i += 1;
    }
    false
}

fn check_pair_active(
    given_up: &Vec<GivenUp>,
    succeeded: &Vec<GivenUp>,
    pair: Handover,
    state: &DeploymentEpochs,
) -> (res: bool)
    ensures
        res == spec_pair_active(given_up@, succeeded@, pair, *state),
{
    state.claim == pair.claim
        && contains_u64(&state.epochs, pair.source)
        && contains_u64(&state.epochs, pair.target)
        && check_leaving(given_up, succeeded, pair.deployment, state, pair.source)
        && !check_leaving(given_up, succeeded, pair.deployment, state, pair.target)
}

fn lookup_delta(deltas: &Vec<EpochDelta>, epoch: EpochId) -> Option<EpochDelta> {
    let mut i: usize = 0;
    while i < deltas.len()
        invariant
            0 <= i <= deltas@.len(),
        decreases deltas@.len() - i,
    {
        if deltas[i].epoch == epoch {
            return Some(deltas[i]);
        }
        i += 1;
    }
    None
}

/// Computes `(lowered, raised)` for `epoch` given the deployment's storage change and `deltas`.
fn compute_moved(
    deltas: &Vec<EpochDelta>,
    epoch: EpochId,
    storage_freed: u64,
    storage_taken: u64,
) -> (u64, u64) {
    match lookup_delta(deltas, epoch) {
        Some(d) => {
            let excl_down = d.exclusive_before.saturating_sub(d.exclusive_after);
            let excl_up = d.exclusive_after.saturating_sub(d.exclusive_before);
            let capped_down = if excl_down < storage_freed { excl_down } else { storage_freed };
            let capped_up = if excl_up < storage_taken { excl_up } else { storage_taken };
            let resv_down = d.reservations_before.saturating_sub(d.reservations_after);
            let resv_up = d.reservations_after.saturating_sub(d.reservations_before);
            (capped_down.saturating_add(resv_down), capped_up.saturating_add(resv_up))
        }
        None => (0, 0),
    }
}

fn find_released_idx(released: &Vec<(EpochId, u64)>, epoch: EpochId) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => idx < released@.len(),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < released.len()
        invariant
            0 <= i <= released@.len(),
        decreases released@.len() - i,
    {
        if released[i].0 == epoch {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_drawn_idx(drawn: &Vec<(EpochId, u64, u64)>, epoch: EpochId) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => idx < drawn@.len(),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < drawn.len()
        invariant
            0 <= i <= drawn@.len(),
        decreases drawn@.len() - i,
    {
        if drawn[i].0 == epoch {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Inserts `(pair, Credit::new())` into `credits` keeping strict [`handover_lt`] order and
/// uniqueness; no-op if `pair` is already present.
fn insert_credit_sorted(credits: &mut Vec<(Handover, Credit)>, pair: Handover)
    requires
        credits_sorted(old(credits)@),
        credits_valid(old(credits)@),
        pair.source != pair.target,
    ensures
        credits_sorted(final(credits)@),
        credits_valid(final(credits)@),
{
    let len = credits.len();
    let mut pos: usize = 0;
    while pos < len
        invariant
            0 <= pos <= len,
            len == credits@.len(),
            credits_sorted(credits@),
            credits_valid(credits@),
            forall|k: int| 0 <= k < pos ==> handover_lt(credits@[k].0, pair),
        ensures
            pos < len ==> handover_lt(pair, credits@[pos as int].0),
        decreases len - pos,
    {
        let cur = credits[pos].0;
        if handover_eq_exec(cur, pair) {
            return;
        }
        if handover_lt_exec(pair, cur) {
            break;
        }
        proof {
            lemma_handover_lt_trichotomy(cur, pair);
        }
        pos += 1;
    }

    let mut next: Vec<(Handover, Credit)> = Vec::new();
    let mut i: usize = 0;
    while i < pos
        invariant
            0 <= i <= pos <= len,
            len == credits@.len(),
            next@.len() == i,
            forall|k: int| 0 <= k < i ==> next@[k] == credits@[k],
            credits_sorted(credits@),
            credits_valid(credits@),
            forall|k: int| 0 <= k < pos ==> handover_lt(credits@[k].0, pair),
            pos < len ==> handover_lt(pair, credits@[pos as int].0),
        decreases pos - i,
    {
        next.push(credits[i]);
        i += 1;
    }
    next.push((pair, Credit::new()));
    while i < len
        invariant
            pos <= i <= len,
            len == credits@.len(),
            next@.len() == i + 1,
            forall|k: int| 0 <= k < pos ==> next@[k] == credits@[k],
            next@[pos as int] == (pair, Credit { available: 0, recovered: 0 }),
            forall|k: int| pos <= k < i ==> next@[k + 1] == credits@[k],
            credits_sorted(credits@),
            credits_valid(credits@),
            forall|k: int| 0 <= k < pos ==> handover_lt(credits@[k].0, pair),
            pos < len ==> handover_lt(pair, credits@[pos as int].0),
        decreases len - i,
    {
        next.push(credits[i]);
        i += 1;
    }
    proof {
        assert(credits_sorted(next@)) by {
            assert forall|a: int, b: int| 0 <= a < b < next@.len() implies handover_lt(next@[a].0, next@[b].0) by {
                if b < pos as int {
                    assert(next@[a] == credits@[a] && next@[b] == credits@[b]);
                } else if b == pos as int {
                    assert(next@[a] == credits@[a]);
                    assert(next@[b].0 == pair);
                } else if a == pos as int {
                    assert(next@[a].0 == pair);
                    assert(next@[b] == credits@[b - 1]);
                    if b - 1 == pos as int {
                        assert(handover_lt(pair, credits@[pos as int].0));
                    } else {
                        lemma_handover_lt_transitive(pair, credits@[pos as int].0, credits@[b - 1].0);
                    }
                } else if a < pos as int {
                    assert(next@[a] == credits@[a]);
                    assert(next@[b] == credits@[b - 1]);
                } else {
                    assert(next@[a] == credits@[a - 1]);
                    assert(next@[b] == credits@[b - 1]);
                }
            };
        };
        assert(credits_valid(next@)) by {
            assert forall|k: int| 0 <= k < next@.len() implies {
                let entry = #[trigger] next@[k];
                entry.0.source != entry.0.target && entry.1.wf()
            } by {
                if k < pos as int {
                    assert(next@[k] == credits@[k]);
                } else if k == pos as int {
                    assert(next@[k].0 == pair);
                    assert(next@[k].1.wf());
                } else {
                    assert(next@[k] == credits@[k - 1]);
                }
            };
        };
    }
    *credits = next;
}

fn check_credits_wf(credits: &Vec<(Handover, Credit)>) -> (res: bool)
    ensures
        res == (credits_sorted(credits@) && credits_valid(credits@)),
{
    let len = credits.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == credits@.len(),
            forall|a: int, b: int| 0 <= a < b < i ==> handover_lt(credits@[a].0, credits@[b].0),
            forall|k: int| 0 <= k < i ==> {
                let entry = #[trigger] credits@[k];
                entry.0.source != entry.0.target && entry.1.wf()
            },
        decreases len - i,
    {
        let (pair, credit) = credits[i];
        if pair.source == pair.target || !credit.is_valid() {
            return false;
        }
        if i > 0 {
            let prev = credits[i - 1].0;
            if !handover_lt_exec(prev, pair) {
                return false;
            }
            proof {
                assert forall|a: int| 0 <= a < i implies handover_lt(credits@[a].0, pair) by {
                    if a == i - 1 {
                        assert(handover_lt(credits@[a].0, pair));
                    } else {
                        lemma_handover_lt_transitive(credits@[a].0, prev, pair);
                    }
                };
            }
        }
        i += 1;
    }
    true
}

fn check_given_up_unique(given_up: &Vec<GivenUp>) -> (res: bool)
    ensures
        res == given_up_unique(given_up@),
{
    let len = given_up.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == given_up@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < len ==> given_up@[a] != given_up@[b],
        decreases len - i,
    {
        let cur = given_up[i];
        let mut j: usize = i + 1;
        while j < len
            invariant
                i + 1 <= j <= len,
                len == given_up@.len(),
                cur == given_up@[i as int],
                forall|b: int| i < b < j ==> cur != given_up@[b],
            decreases len - j,
        {
            let other = given_up[j];
            if cur.0 == other.0 && cur.1 == other.1 && cur.2 == other.2 {
                proof {
                    assert(cur == (cur.0, cur.1, cur.2));
                    assert(other == (other.0, other.1, other.2));
                    assert(given_up@[i as int] == given_up@[j as int]);
                }
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

impl CreditImage {
    /// Well-formedness of a restored [`CreditImage`].
    pub closed spec fn spec_wf(&self) -> bool {
        credits_sorted(self.credits@)
            && credits_valid(self.credits@)
            && given_up_unique(self.given_up@)
            && given_up_unique(self.succeeded@)
    }
}

impl CreditBook {
    /// Structural and safety invariant preserved across every transition of [`CreditBook`].
    pub closed spec fn wf(&self) -> bool {
        credits_sorted(self.credits@)
            && credits_valid(self.credits@)
            && given_up_unique(self.given_up@)
            && given_up_unique(self.succeeded@)
            && self.outputs.wf()
    }

    /// Whether no handover, given-up, or succeeded record is held.
    pub closed spec fn spec_empty(&self) -> bool {
        self.credits@.len() == 0 && self.given_up@.len() == 0 && self.succeeded@.len() == 0
    }

    /// Whether `(deployment, claim, epoch)` is recorded as given up.
    pub closed spec fn spec_is_given_up(
        &self,
        deployment: DeploymentId,
        claim: u64,
        epoch: EpochId,
    ) -> bool {
        given_up_contains(self.given_up@, deployment, claim, epoch)
    }

    /// Whether `epoch` of `deployment` is leaving under `state`, `given_up`, and `succeeded`.
    pub closed spec fn spec_is_leaving(
        &self,
        deployment: DeploymentId,
        state: DeploymentEpochs,
        epoch: EpochId,
    ) -> bool {
        spec_leaving(self.given_up@, self.succeeded@, deployment, state, epoch)
    }

    /// Creates an empty [`CreditBook`].
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_empty(),
    {
        Self {
            credits: Vec::new(),
            given_up: Vec::new(),
            succeeded: Vec::new(),
            outputs: FifoQueue::new(),
        }
    }

    /// Whether no quota handover is currently open.
    pub fn is_empty(&self) -> bool {
        self.credits.is_empty()
    }

    /// All open handovers in deterministic `(gpu, deployment, source, target, claim)` order.
    pub fn handovers(&self) -> &[(Handover, Credit)] {
        self.credits.as_slice()
    }

    /// All given-up `(deployment, claim, epoch)` entries.
    pub fn given_up(&self) -> &[GivenUp] {
        self.given_up.as_slice()
    }

    /// Whether `epoch` of `deployment` was given up under `claim`.
    pub fn is_given_up(&self, deployment: DeploymentId, claim: u64, epoch: EpochId) -> (res: bool)
        ensures
            res == self.spec_is_given_up(deployment, claim, epoch),
    {
        contains_given_up(&self.given_up, deployment, claim, epoch)
    }

    /// Whether `epoch` of `deployment` is leaving under `state`, `given_up`, and `succeeded`.
    pub fn is_leaving(
        &self,
        deployment: DeploymentId,
        state: &DeploymentEpochs,
        epoch: EpochId,
    ) -> (res: bool)
        ensures
            res == self.spec_is_leaving(deployment, *state, epoch),
    {
        check_leaving(&self.given_up, &self.succeeded, deployment, state, epoch)
    }

    /// Total bytes on `gpu` currently booked away from leaving `source` of `deployment`.
    pub fn booked_against(
        &self,
        gpu: LocationId,
        deployment: DeploymentId,
        source: EpochId,
    ) -> u64 {
        let mut sum: u64 = 0;
        let mut i: usize = 0;
        while i < self.credits.len()
            invariant
                0 <= i <= self.credits@.len(),
            decreases self.credits@.len() - i,
        {
            let (pair, credit) = self.credits[i];
            if pair.gpu == gpu && pair.deployment == deployment && pair.source == source {
                sum = sum.saturating_add(credit.remaining());
            }
            i += 1;
        }
        sum
    }

    /// Whether `self` holds the exact tables of `image`.
    pub closed spec fn spec_matches_image(&self, image: CreditImage) -> bool {
        image.credits@ == self.credits@
            && image.given_up@ == self.given_up@
            && image.succeeded@ == self.succeeded@
    }

    /// Snapshots all live state of `self` into a plain [`CreditImage`] (excluding queued outputs).
    pub fn image(&self) -> (res: CreditImage)
        requires
            self.wf(),
        ensures
            self.spec_matches_image(res),
            res.spec_wf(),
    {
        CreditImage {
            credits: copy_vec(&self.credits),
            given_up: copy_vec(&self.given_up),
            succeeded: copy_vec(&self.succeeded),
        }
    }

    /// Restores a [`CreditBook`] from `image` after verifying every invariant of [`Self::wf`],
    /// failing closed (`None`) on any malformed or unsorted image.
    pub fn restore(image: CreditImage) -> (res: Option<Self>)
        ensures
            res.is_some() <==> image.spec_wf(),
            match res {
                Some(book) => book.wf() && book.spec_matches_image(image),
                None => true,
            },
    {
        if !check_credits_wf(&image.credits) {
            return None;
        }
        if !check_given_up_unique(&image.given_up) {
            return None;
        }
        if !check_given_up_unique(&image.succeeded) {
            return None;
        }
        Some(Self {
            credits: image.credits,
            given_up: image.given_up,
            succeeded: image.succeeded,
            outputs: FifoQueue::new(),
        })
    }

    fn do_open(
        &mut self,
        gpu: LocationId,
        deployment: DeploymentId,
        source: EpochId,
        targets: Vec<EpochId>,
        state: DeploymentEpochs,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut i: usize = 0;
        while i < targets.len()
            invariant
                0 <= i <= targets@.len(),
                self.wf(),
            decreases targets@.len() - i,
        {
            let target = targets[i];
            if target != source {
                let pair = Handover {
                    gpu,
                    deployment,
                    source,
                    target,
                    claim: state.claim,
                };
                if check_pair_active(&self.given_up, &self.succeeded, pair, &state) {
                    insert_credit_sorted(&mut self.credits, pair);
                }
            }
            i += 1;
        }
    }

    fn do_give_up(
        &mut self,
        deployment: DeploymentId,
        epochs: Vec<EpochId>,
        gpus: Vec<LocationId>,
        state: DeploymentEpochs,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        // Validate that every epoch is held and unpublished before mutating any state.
        let mut vi: usize = 0;
        while vi < epochs.len()
            invariant
                0 <= vi <= epochs@.len(),
                self.wf(),
            decreases epochs@.len() - vi,
        {
            let epoch = epochs[vi];
            if !contains_u64(&state.epochs, epoch) || contains_u64(&state.published, epoch) {
                self.outputs.push_back(CreditOutput::GiveUpRefused { epoch });
                return;
            }
            vi += 1;
        }

        // Record each epoch as given up under the current claim (deduplicated).
        let mut gi: usize = 0;
        while gi < epochs.len()
            invariant
                0 <= gi <= epochs@.len(),
                self.wf(),
            decreases epochs@.len() - gi,
        {
            let epoch = epochs[gi];
            if !contains_given_up(&self.given_up, deployment, state.claim, epoch) {
                self.given_up.push((deployment, state.claim, epoch));
            }
            gi += 1;
        }

        // Close every open booking whose target was given up, keeping remaining pairs sorted.
        let mut affected_gpus: Vec<LocationId> = Vec::new();
        let mut kept: Vec<(Handover, Credit)> = Vec::new();
        let len = self.credits.len();
        let mut ci: usize = 0;
        while ci < len
            invariant
                0 <= ci <= len,
                len == self.credits@.len(),
                credits_sorted(self.credits@),
                credits_valid(self.credits@),
                credits_sorted(kept@),
                credits_valid(kept@),
                forall|k: int| 0 <= k < kept@.len() ==> ci < len ==> handover_lt(kept@[k].0, self.credits@[ci as int].0),
                self.outputs.wf(),
            decreases len - ci,
        {
            let (pair, credit) = self.credits[ci];
            if pair.deployment == deployment && contains_u64(&epochs, pair.target) {
                self.outputs.push_back(CreditOutput::HandoverEnded {
                    pair,
                    credit,
                    reason: HandoverEndReason::GivenUp,
                });
                if !contains_u32(&affected_gpus, pair.gpu) {
                    affected_gpus.push(pair.gpu);
                }
                proof {
                    if ci + 1 < len {
                        assert forall|k: int| 0 <= k < kept@.len()
                            implies handover_lt(kept@[k].0, self.credits@[ci + 1].0) by {
                            lemma_handover_lt_transitive(kept@[k].0, pair, self.credits@[ci + 1].0);
                        };
                    }
                }
            } else {
                let ghost old_kept = kept@;
                kept.push((pair, credit));
                proof {
                    assert(credits_sorted(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len()
                            implies handover_lt(kept@[a].0, kept@[b].0) by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                assert(kept@[a] == old_kept[a]);
                                assert(kept@[b].0 == pair);
                            }
                        };
                    };
                    if ci + 1 < len {
                        assert forall|k: int| 0 <= k < kept@.len()
                            implies handover_lt(kept@[k].0, self.credits@[ci + 1].0) by {
                            if k < old_kept.len() {
                                lemma_handover_lt_transitive(old_kept[k].0, pair, self.credits@[ci + 1].0);
                            } else {
                                assert(kept@[k].0 == pair);
                            }
                        };
                    }
                }
            }
            ci += 1;
        }
        self.credits = kept;

        // Union caller-observed GPUs holding storage or reservations of the given-up epochs.
        let mut ui: usize = 0;
        while ui < gpus.len()
            invariant
                0 <= ui <= gpus@.len(),
                self.wf(),
            decreases gpus@.len() - ui,
        {
            let gpu = gpus[ui];
            if !contains_u32(&affected_gpus, gpu) {
                affected_gpus.push(gpu);
            }
            ui += 1;
        }

        // Open reverse handovers from each given-up epoch to each published epoch on affected GPUs.
        let mut ai: usize = 0;
        while ai < affected_gpus.len()
            invariant
                0 <= ai <= affected_gpus@.len(),
                self.wf(),
            decreases affected_gpus@.len() - ai,
        {
            let gpu = affected_gpus[ai];
            let mut si: usize = 0;
            while si < epochs.len()
                invariant
                    0 <= si <= epochs@.len(),
                    self.wf(),
                decreases epochs@.len() - si,
            {
                let source = epochs[si];
                let mut ti: usize = 0;
                while ti < state.published.len()
                    invariant
                        0 <= ti <= state.published@.len(),
                        self.wf(),
                    decreases state.published@.len() - ti,
                {
                    let target = state.published[ti];
                    if source != target {
                        let pair = Handover {
                            gpu,
                            deployment,
                            source,
                            target,
                            claim: state.claim,
                        };
                        if check_pair_active(&self.given_up, &self.succeeded, pair, &state) {
                            insert_credit_sorted(&mut self.credits, pair);
                        }
                    }
                    ti += 1;
                }
                si += 1;
            }
            self.outputs.push_back(CreditOutput::GpuAffected { gpu });
            ai += 1;
        }

        self.outputs.push_back(CreditOutput::GivenUp {
            deployment,
            gpu_count: affected_gpus.len(),
        });
    }

    fn do_settle(
        &mut self,
        gpu: LocationId,
        deployment: DeploymentId,
        state: Option<DeploymentEpochs>,
        storage: (u64, u64),
        deltas: Vec<EpochDelta>,
        demand_targets: Vec<EpochId>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let (storage_before, storage_after) = storage;
        let storage_freed = storage_before.saturating_sub(storage_after);
        let storage_taken = storage_after.saturating_sub(storage_before);

        let mut released: Vec<(EpochId, u64)> = Vec::new();
        let mut drawn: Vec<(EpochId, u64, u64)> = Vec::new();
        let mut kept: Vec<(Handover, Credit)> = Vec::new();

        let len = self.credits.len();
        let mut ci: usize = 0;
        while ci < len
            invariant
                0 <= ci <= len,
                len == self.credits@.len(),
                credits_sorted(self.credits@),
                credits_valid(self.credits@),
                credits_sorted(kept@),
                credits_valid(kept@),
                forall|k: int| 0 <= k < kept@.len() ==> ci < len ==> handover_lt(kept@[k].0, self.credits@[ci as int].0),
                given_up_unique(self.given_up@),
                given_up_unique(self.succeeded@),
                self.outputs.wf(),
            decreases len - ci,
        {
            let (pair, mut credit) = self.credits[ci];
            if pair.gpu != gpu || pair.deployment != deployment {
                let ghost old_kept = kept@;
                kept.push((pair, credit));
                proof {
                    assert(credits_sorted(kept@)) by {
                        assert forall|a: int, b: int| 0 <= a < b < kept@.len()
                            implies handover_lt(kept@[a].0, kept@[b].0) by {
                            if b < old_kept.len() {
                                assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                            } else {
                                assert(kept@[a] == old_kept[a]);
                                assert(kept@[b].0 == pair);
                            }
                        };
                    };
                    if ci + 1 < len {
                        assert forall|k: int| 0 <= k < kept@.len()
                            implies handover_lt(kept@[k].0, self.credits@[ci + 1].0) by {
                            if k < old_kept.len() {
                                lemma_handover_lt_transitive(old_kept[k].0, pair, self.credits@[ci + 1].0);
                            } else {
                                assert(kept@[k].0 == pair);
                            }
                        };
                    }
                }
                ci += 1;
                continue;
            }

            let active = match &state {
                Some(dep_state) => check_pair_active(&self.given_up, &self.succeeded, pair, dep_state),
                None => false,
            };
            if !active {
                self.outputs.push_back(CreditOutput::HandoverEnded {
                    pair,
                    credit,
                    reason: HandoverEndReason::Inactive,
                });
                self.outputs.push_back(CreditOutput::GpuAffected { gpu });
                proof {
                    if ci + 1 < len {
                        assert forall|k: int| 0 <= k < kept@.len()
                            implies handover_lt(kept@[k].0, self.credits@[ci + 1].0) by {
                            lemma_handover_lt_transitive(kept@[k].0, pair, self.credits@[ci + 1].0);
                        };
                    }
                }
                ci += 1;
                continue;
            }

            // Book source's remaining release if a reclaim demand stands or source was given up.
            let rel_idx = match find_released_idx(&released, pair.source) {
                Some(idx) => idx,
                None => {
                    let (lowered, _) =
                        compute_moved(&deltas, pair.source, storage_freed, storage_taken);
                    let idx = released.len();
                    released.push((pair.source, lowered));
                    idx
                }
            };
            let left = released[rel_idx].1;
            if left > 0
                && (contains_given_up(&self.given_up, deployment, pair.claim, pair.source)
                    || contains_given_up(&self.succeeded, deployment, pair.claim, pair.source)
                    || contains_u64(&demand_targets, pair.source))
            {
                credit.released(left);
                self.outputs.push_back(CreditOutput::Booked {
                    pair,
                    bytes: left,
                    booked: credit.remaining(),
                    released: credit.recovered(),
                });
                released.set(rel_idx, (pair.source, 0));
            }

            // Settle target's remaining occupancy delta against this handover's credit.
            let drawn_idx = match find_drawn_idx(&drawn, pair.target) {
                Some(idx) => idx,
                None => {
                    let (lowered, raised) =
                        compute_moved(&deltas, pair.target, storage_freed, storage_taken);
                    let idx = drawn.len();
                    drawn.push((pair.target, lowered, raised));
                    idx
                }
            };
            let (mut lowered, mut raised) = (drawn[drawn_idx].1, drawn[drawn_idx].2);
            let before = credit.remaining();
            if raised > 0 {
                let draws = if raised < before { raised } else { before };
                credit.settle(0, draws);
                raised -= draws;
            } else if lowered > 0 {
                credit.settle(lowered, 0);
                let after = credit.remaining();
                let returned = after.saturating_sub(before);
                lowered = lowered.saturating_sub(returned);
            }
            drawn.set(drawn_idx, (pair.target, lowered, raised));
            if credit.remaining() != before {
                self.outputs.push_back(CreditOutput::Settled {
                    pair,
                    before,
                    booked: credit.remaining(),
                    released: credit.recovered(),
                });
            }

            let ghost old_kept = kept@;
            kept.push((pair, credit));
            proof {
                assert(credits_sorted(kept@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < kept@.len()
                        implies handover_lt(kept@[a].0, kept@[b].0) by {
                        if b < old_kept.len() {
                            assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                        } else {
                            assert(kept@[a] == old_kept[a]);
                            assert(kept@[b].0 == pair);
                        }
                    };
                };
                if ci + 1 < len {
                    assert forall|k: int| 0 <= k < kept@.len()
                        implies handover_lt(kept@[k].0, self.credits@[ci + 1].0) by {
                        if k < old_kept.len() {
                            lemma_handover_lt_transitive(old_kept[k].0, pair, self.credits@[ci + 1].0);
                        } else {
                            assert(kept@[k].0 == pair);
                        }
                    };
                }
            }
            ci += 1;
        }
        self.credits = kept;
    }

    fn do_note_succeeded(&mut self, deployment: DeploymentId, claim: u64, epochs: Vec<EpochId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                self.wf(),
            decreases epochs@.len() - i,
        {
            let epoch = epochs[i];
            if !contains_given_up(&self.succeeded, deployment, claim, epoch) {
                self.succeeded.push((deployment, claim, epoch));
            }
            i += 1;
        }
    }

    fn do_epoch_retired(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        self.given_up = retain_not_epoch(&self.given_up, deployment, epoch);
        self.succeeded = retain_not_epoch(&self.succeeded, deployment, epoch);
    }
}

fn retain_not_epoch(
    entries: &Vec<GivenUp>,
    deployment: DeploymentId,
    epoch: EpochId,
) -> (kept: Vec<GivenUp>)
    requires
        given_up_unique(entries@),
    ensures
        given_up_unique(kept@),
{
    let mut kept: Vec<GivenUp> = Vec::new();
    let len = entries.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == entries@.len(),
            given_up_unique(entries@),
            given_up_unique(kept@),
            forall|k: int| 0 <= k < kept@.len() ==> exists|m: int| 0 <= m < i && (#[trigger] kept@[k]) == entries@[m],
        decreases len - i,
    {
        let entry = entries[i];
        if entry.0 != deployment || entry.2 != epoch {
            let ghost old_kept = kept@;
            kept.push(entry);
            proof {
                assert(given_up_unique(kept@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < kept@.len()
                        implies kept@[a] != kept@[b] by {
                        if b < old_kept.len() {
                            assert(kept@[a] == old_kept[a] && kept@[b] == old_kept[b]);
                        } else {
                            assert(kept@[a] == old_kept[a]);
                            assert(kept@[b] == entries@[i as int]);
                            let m = choose|m: int| 0 <= m < i && old_kept[a] == entries@[m];
                            assert(entries@[m] != entries@[i as int]);
                        }
                    };
                };
                assert forall|k: int| 0 <= k < kept@.len()
                    implies exists|m: int| 0 <= m < i + 1 && (#[trigger] kept@[k]) == entries@[m] by {
                    if k < old_kept.len() {
                        let m = choose|m: int| 0 <= m < i && old_kept[k] == entries@[m];
                        assert(0 <= m < i + 1 && kept@[k] == entries@[m]);
                    } else {
                        assert(0 <= i < i + 1 && kept@[k] == entries@[i as int]);
                    }
                };
            }
        }
        i += 1;
    }
    kept
}

impl Default for CreditBook {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for CreditBook {
    type Input = CreditInput;
    type Output = CreditOutput;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(_pre: Self, post: Self, _input: Self::Input) -> bool {
        post.wf()
    }

    fn take(&mut self, input: CreditInput) {
        match input {
            CreditInput::Open {
                gpu,
                deployment,
                source,
                targets,
                state,
            } => {
                self.do_open(gpu, deployment, source, targets, state);
            }
            CreditInput::GiveUp {
                deployment,
                epochs,
                gpus,
                state,
            } => {
                self.do_give_up(deployment, epochs, gpus, state);
            }
            CreditInput::Settle {
                gpu,
                deployment,
                state,
                storage_before,
                storage_after,
                deltas,
                demand_targets,
            } => {
                self.do_settle(
                    gpu,
                    deployment,
                    state,
                    (storage_before, storage_after),
                    deltas,
                    demand_targets,
                );
            }
            CreditInput::NoteSucceeded {
                deployment,
                claim,
                epochs,
            } => {
                self.do_note_succeeded(deployment, claim, epochs);
            }
            CreditInput::EpochRetired { deployment, epoch } => {
                self.do_epoch_retired(deployment, epoch);
            }
        }
    }

    fn next(&mut self) -> Option<CreditOutput> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine;

    fn dep_state(
        claim: u64,
        epochs: &[EpochId],
        published: &[EpochId],
        discarded: &[EpochId],
    ) -> DeploymentEpochs {
        DeploymentEpochs {
            claim,
            epochs: epochs.to_vec(),
            published: published.to_vec(),
            discarded: discarded.to_vec(),
        }
    }

    #[test]
    fn open_settle_conserves_and_closes_on_publish() {
        let mut book = CreditBook::new();
        let preparing = dep_state(1, &[1, 2], &[1], &[]);
        assert!(book.is_leaving(1, &preparing, 1));
        assert!(!book.is_leaving(1, &preparing, 2));

        book.take(CreditInput::Open {
            gpu: 0,
            deployment: 1,
            source: 1,
            targets: vec![1, 2],
            state: preparing.clone(),
        });
        assert!(machine::drain(&mut book).is_empty());
        assert_eq!(book.handovers().len(), 1);
        assert_eq!(book.booked_against(0, 1, 1), 0);

        // Source epoch 1 releases 400 bytes while targeted by a demand.
        book.take(CreditInput::Settle {
            gpu: 0,
            deployment: 1,
            state: Some(preparing.clone()),
            storage_before: 1000,
            storage_after: 600,
            deltas: vec![
                EpochDelta {
                    epoch: 1,
                    exclusive_before: 1000,
                    exclusive_after: 600,
                    reservations_before: 0,
                    reservations_after: 0,
                },
                EpochDelta {
                    epoch: 2,
                    exclusive_before: 0,
                    exclusive_after: 0,
                    reservations_before: 0,
                    reservations_after: 0,
                },
            ],
            demand_targets: vec![1],
        });
        let out = machine::drain(&mut book);
        assert!(matches!(
            out.as_slice(),
            [CreditOutput::Booked {
                bytes: 400,
                booked: 400,
                released: 400,
                ..
            }]
        ));
        assert_eq!(book.booked_against(0, 1, 1), 400);

        // Target epoch 2 allocates 250 bytes -> draws 250, leaving 150 booked.
        book.take(CreditInput::Settle {
            gpu: 0,
            deployment: 1,
            state: Some(preparing.clone()),
            storage_before: 600,
            storage_after: 850,
            deltas: vec![
                EpochDelta {
                    epoch: 1,
                    exclusive_before: 600,
                    exclusive_after: 600,
                    reservations_before: 0,
                    reservations_after: 0,
                },
                EpochDelta {
                    epoch: 2,
                    exclusive_before: 0,
                    exclusive_after: 250,
                    reservations_before: 0,
                    reservations_after: 0,
                },
            ],
            demand_targets: vec![1],
        });
        let out = machine::drain(&mut book);
        assert!(matches!(
            out.as_slice(),
            [CreditOutput::Settled {
                before: 400,
                booked: 150,
                released: 400,
                ..
            }]
        ));
        assert_eq!(book.booked_against(0, 1, 1), 150);

        // Target epoch 2 rolls back 100 bytes -> returns 100 to booked (250).
        book.take(CreditInput::Settle {
            gpu: 0,
            deployment: 1,
            state: Some(preparing),
            storage_before: 850,
            storage_after: 750,
            deltas: vec![EpochDelta {
                epoch: 2,
                exclusive_before: 250,
                exclusive_after: 150,
                reservations_before: 0,
                reservations_after: 0,
            }],
            demand_targets: vec![],
        });
        assert_eq!(book.booked_against(0, 1, 1), 250);
        let _ = machine::drain(&mut book);

        // Publishing epoch 2 ends the handover and notifies GPU 0.
        let published = dep_state(1, &[1, 2], &[2], &[]);
        book.take(CreditInput::Settle {
            gpu: 0,
            deployment: 1,
            state: Some(published),
            storage_before: 750,
            storage_after: 750,
            deltas: vec![],
            demand_targets: vec![],
        });
        let out = machine::drain(&mut book);
        assert!(matches!(
            out.as_slice(),
            [
                CreditOutput::HandoverEnded {
                    reason: HandoverEndReason::Inactive,
                    ..
                },
                CreditOutput::GpuAffected { gpu: 0 }
            ]
        ));
        assert!(book.is_empty());
    }

    #[test]
    fn give_up_reverses_handover_and_refuses_published_epoch() {
        let mut book = CreditBook::new();
        let preparing = dep_state(3, &[1, 2], &[1], &[]);

        // Refuses giving up published epoch 1.
        book.take(CreditInput::GiveUp {
            deployment: 1,
            epochs: vec![1],
            gpus: vec![0],
            state: preparing.clone(),
        });
        assert_eq!(
            machine::drain(&mut book),
            vec![CreditOutput::GiveUpRefused { epoch: 1 }]
        );

        // Open 1 -> 2, book 300 bytes, then give up epoch 2.
        book.take(CreditInput::Open {
            gpu: 0,
            deployment: 1,
            source: 1,
            targets: vec![2],
            state: preparing.clone(),
        });
        let _ = machine::drain(&mut book);

        book.take(CreditInput::GiveUp {
            deployment: 1,
            epochs: vec![2],
            gpus: vec![1],
            state: preparing.clone(),
        });
        let out = machine::drain(&mut book);
        assert!(out.iter().any(|o| matches!(
            o,
            CreditOutput::HandoverEnded {
                pair,
                reason: HandoverEndReason::GivenUp,
                ..
            } if pair.source == 1 && pair.target == 2
        )));
        assert!(out.contains(&CreditOutput::GpuAffected { gpu: 0 }));
        assert!(out.contains(&CreditOutput::GpuAffected { gpu: 1 }));
        assert!(out.contains(&CreditOutput::GivenUp {
            deployment: 1,
            gpu_count: 2
        }));

        // Reverse handovers 2 -> 1 are open on GPUs 0 and 1, and epoch 2 now leaves without a demand.
        assert!(book.is_given_up(1, 3, 2));
        assert!(book.is_leaving(1, &preparing, 2));
        assert!(!book.is_leaving(1, &preparing, 1));
        assert_eq!(book.handovers().len(), 2);

        // Giving up epoch 2 means its releases book to epoch 1 even with empty `demand_targets`.
        book.take(CreditInput::Settle {
            gpu: 0,
            deployment: 1,
            state: Some(preparing),
            storage_before: 500,
            storage_after: 200,
            deltas: vec![EpochDelta {
                epoch: 2,
                exclusive_before: 500,
                exclusive_after: 200,
                reservations_before: 0,
                reservations_after: 0,
            }],
            demand_targets: vec![],
        });
        let _ = machine::drain(&mut book);
        assert_eq!(book.booked_against(0, 1, 2), 300);

        // Retiring epoch 2 removes its given-up marker.
        book.take(CreditInput::EpochRetired {
            deployment: 1,
            epoch: 2,
        });
        assert!(!book.is_given_up(1, 3, 2));
    }

    #[test]
    fn image_restore_roundtrips_and_rejects_corrupted_images() {
        let mut book = CreditBook::new();
        let state = dep_state(1, &[1, 2], &[1], &[]);
        book.take(CreditInput::Open {
            gpu: 0,
            deployment: 1,
            source: 1,
            targets: vec![2],
            state: state.clone(),
        });
        book.take(CreditInput::GiveUp {
            deployment: 1,
            epochs: vec![2],
            gpus: vec![],
            state,
        });
        let _ = machine::drain(&mut book);

        let image = book.image();
        let restored = CreditBook::restore(image.clone()).expect("valid image restores");
        assert_eq!(restored.handovers(), book.handovers());
        assert_eq!(restored.given_up(), book.given_up());

        // Self-handover rejected.
        let mut bad = image.clone();
        bad.credits.push((
            Handover {
                gpu: 9,
                deployment: 1,
                source: 5,
                target: 5,
                claim: 1,
            },
            Credit::new(),
        ));
        assert!(CreditBook::restore(bad).is_none());

        // Duplicate given_up rejected.
        let mut dup = image.clone();
        dup.given_up.push((1, 1, 2));
        assert!(CreditBook::restore(dup).is_none());

        // Unsorted credits rejected.
        let mut unsorted = CreditImage::default();
        unsorted.credits.push((
            Handover {
                gpu: 2,
                deployment: 1,
                source: 1,
                target: 2,
                claim: 1,
            },
            Credit::new(),
        ));
        unsorted.credits.push((
            Handover {
                gpu: 1,
                deployment: 1,
                source: 1,
                target: 2,
                claim: 1,
            },
            Credit::new(),
        ));
        assert!(CreditBook::restore(unsorted).is_none());
    }
}
