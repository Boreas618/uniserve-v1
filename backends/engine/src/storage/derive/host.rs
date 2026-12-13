//! The host's derivation of its ranks' weights: the ranks of this process that derive their
//! weights at one point (every rank's load, or every rank's reload of a target's weights) each
//! state the weights they need on their GPU, and one of them computes a single manifest whose
//! target holds every rank, each fixed on its GPU (`docs/architecture.md`, Copy manifests), and
//! derives every rank's weights in one request: one task whose rounds the Storage Server's
//! Transfer Server keeps.
//!
//! One manifest and one task for the host are what let the copies of all its ranks run in
//! permutation rounds in which every GPU sends to one GPU and receives from one: a manifest per
//! rank sees only the copies into its own GPU, so the ranks' copies would crowd each source's
//! egress and each host-interconnect pool without the plan seeing it, and a task per rank would keep its
//! own rounds, which nothing aligns with another task's. The GPUs themselves were chosen before
//! the ranks started (the leader's placement of the target, `storage::manifest::place`).
//!
//! The ranks meet in memory: each states once ([`HostShare::state`]); the last to state (the
//! lender) computes the manifest and derives with the closure it gives, and every rank waits for
//! that outcome. A rank that leaves before it stated (its load failed earlier) drops its share,
//! which ends the meeting with an error for the others rather than leaving them waiting.
//!
//! The derivation publishes every rank's weights retained by the lender's scope, the caller of the
//! request; each rank's scope retains its own. The records move from the lender's scope to each
//! rank's through the Storage Server's public retention alone, in this order:
//!
//! 1. before it derives, the lender lends the records it derives for the other ranks to the
//!    meeting ([`Lend::lend`]);
//! 2. each rank retains its records under its own scope (a get), then ends its part of the
//!    handoff ([`Handoff`]); a rank that fails first ends its part without taking them;
//! 3. the end of a rank's part ends the lender's retention of that rank's lent records at once,
//!    through the lender's client, on the rank's own thread, before the rank goes on.
//!
//! The get comes before the end of the lender's retention, so no record is ever unretained while
//! a rank still needs it: between the two, a record has two retainers of the same epoch, which is
//! a read-only storage's ordinary sharing, counted once on its GPU's quota. Only the rank whose
//! GPU holds a record maps it; the lender never maps another rank's record.
//!
//! Once a rank's part ended, its scope alone retains its records, whatever the other ranks and
//! the lender still do: the rank's own end of a record's retention (a conversion's staging once
//! its weight is written) releases the record, and its storage leaves its GPU's quota then so
//! the next conversion's allocation finds it free. A record its rank did not take (the
//! rank failed, or the lender failed after it derived and before the handoff) has the lender as
//! its only retainer, so the end of that rank's part releases it. The release does not depend on
//! the lender's thread: the meeting holds the lender's client.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};

use service::lock;
use storage::Key;
use storage::manifest::{Gpu, Request, Storage};

use crate::error::{Error, Result};
use crate::storage::client::StorageClient;

/// What one rank states for the host's derivation: its place among the process's ranks, its
/// GPU, the weights it needs there as the manifest's storages with the record each is retained
/// under, and the digests of their tensors.
pub(crate) struct Stated {
    pub(crate) member: usize,
    pub(crate) gpu: Gpu,
    pub(crate) storages: Vec<Storage>,
    pub(crate) records: Vec<Key>,
    pub(crate) fingerprints: BTreeMap<String, String>,
}

/// RAII hold on a Transfer Server session opened for the duration of host-wide weight migration,
/// keeping GPU CUDA contexts warm across manifest planning, direct derivation, and conversion waves.
pub(crate) struct TransferSessionGuard {
    client: Arc<StorageClient>,
    session: u64,
}

impl TransferSessionGuard {
    pub(crate) fn new(client: Arc<StorageClient>, session: u64) -> Self {
        Self { client, session }
    }
}

impl Drop for TransferSessionGuard {
    fn drop(&mut self) {
        let client = Arc::clone(&self.client);
        let session = self.session;
        crate::reaper::run(move |_| {
            if let Err(error) = client
                .close_transfer_session("closing the weight migration transfer session", session)
            {
                tracing::debug!(
                    session,
                    error = %crate::error::report(&error),
                    "closing weight migration transfer session"
                );
            }
        });
    }
}

/// One rank's share of a host-coordinated conversion wave: the slice of `part.conversions`
/// covered by this wave and the staging tensor key(s) holding their packed source bytes.
#[derive(Clone)]
pub(crate) struct WaveRankSlice {
    /// Range of indices into this rank's `part.conversions` converted in this wave.
    pub(crate) range: std::ops::Range<usize>,
    /// Each derived staging tensor key on this rank's GPU, with the `(conversion_index, offset)`
    /// entries packed inside it.
    pub(crate) stagings: Vec<(Key, Vec<(usize, u64)>)>,
}

/// Lender retention state for host-coordinated shared derivations (conversion staging waves and
/// host-planned derived weight handoffs).
struct WaveLender {
    driver_client: Arc<StorageClient>,
    lent: Mutex<BTreeMap<usize, BTreeSet<Key>>>,
    release_context: &'static str,
    warn_message: &'static str,
    drop_context: &'static str,
}

impl WaveLender {
    fn new(
        driver_client: Arc<StorageClient>,
        lent: BTreeMap<usize, BTreeSet<Key>>,
        release_context: &'static str,
        warn_message: &'static str,
        drop_context: &'static str,
    ) -> Self {
        Self {
            driver_client,
            lent: Mutex::new(lent),
            release_context,
            warn_message,
            drop_context,
        }
    }

    fn extend(&self, rank: usize, keys: impl IntoIterator<Item = Key>) {
        lock(&self.lent).entry(rank).or_default().extend(keys);
    }

    fn end_for(&self, rank: usize) {
        let keys = lock(&self.lent).remove(&rank);
        if let Some(keys) = keys
            && !keys.is_empty()
            && let Err(error) = self
                .driver_client
                .end_retention(&keys, self.release_context)
        {
            tracing::warn!(
                rank,
                records = keys.len(),
                error = %crate::error::report(&error),
                "{}",
                self.warn_message
            );
        }
    }
}

impl Drop for WaveLender {
    fn drop(&mut self) {
        let remaining: BTreeSet<Key> = lock(&self.lent)
            .values()
            .flat_map(|keys| keys.iter().copied())
            .collect();
        if !remaining.is_empty() {
            let client = Arc::clone(&self.driver_client);
            let drop_context = self.drop_context;
            crate::reaper::run(move |_| {
                let _ = client.end_retention(&remaining, drop_context);
            });
        }
    }
}

/// Result of one host-wide wave derivation shared across all converting ranks.
pub(crate) struct WaveDecision {
    slices: BTreeMap<usize, WaveRankSlice>,
    /// `Some` when the wave derived fresh shared staging tensors requiring lender handoff; `None`
    /// when ranks read their own pre-allocated `Sharing::Private` reusable staging directly.
    lender: Option<WaveLender>,
}

impl WaveDecision {
    pub(crate) fn derived(
        driver_client: Arc<StorageClient>,
        driver_rank: usize,
        slices: BTreeMap<usize, WaveRankSlice>,
    ) -> Self {
        let mut lent: BTreeMap<usize, BTreeSet<Key>> = BTreeMap::new();
        for (&rank, slice) in &slices {
            if rank != driver_rank {
                let keys: BTreeSet<Key> = slice.stagings.iter().map(|(key, _)| *key).collect();
                if !keys.is_empty() {
                    lent.insert(rank, keys);
                }
            }
        }
        Self {
            slices,
            lender: Some(WaveLender::new(
                driver_client,
                lent,
                "ending the wave driver's retention of a rank's conversion staging",
                "conversion staging keys remain retained by the wave driver",
                "releasing uncollected conversion staging keys",
            )),
        }
    }

    pub(crate) fn reusable(slices: BTreeMap<usize, WaveRankSlice>) -> Self {
        Self {
            slices,
            lender: None,
        }
    }

    pub(crate) fn is_reusable(&self) -> bool {
        self.lender.is_none()
    }

    /// Ends the wave driver's retention of `rank`'s lent staging keys once `rank` has retained
    /// them under its own scope (or failed). No-op for reusable waves.
    pub(crate) fn end_lender_retention(&self, rank: usize) {
        if let Some(lender) = &self.lender {
            lender.end_for(rank);
        }
    }

    pub(crate) fn slice_for(&self, rank: usize) -> Option<WaveRankSlice> {
        self.slices.get(&rank).cloned()
    }
}

/// Outcome of arriving at one wave barrier in [`WaveMeeting`].
pub(crate) enum WaveStep {
    /// Every converting rank has finished all of its conversions.
    AllDone,
    /// Execute this wave: optional slice for this rank (`None` if this rank already finished while
    /// peer ranks still have remaining waves) plus the shared decision handle for lender handoff.
    Run {
        slice: Option<WaveRankSlice>,
        decision: Arc<WaveDecision>,
    },
}

/// Coordinates multi-rank conversion waves so all converting ranks share one host-wide
/// `Request::Derive` per wave and release wave `w`'s staging before wave `w + 1` allocates.
pub(crate) struct WaveMeeting {
    expected: usize,
    driver_rank: usize,
    state: Mutex<WaveState>,
    ready: Condvar,
}

struct WaveState {
    arrived_wave: usize,
    arrived: BTreeMap<usize, usize>,
    reusable_stagings: BTreeMap<usize, Option<(Key, u64)>>,
    decisions: BTreeMap<usize, Arc<WaveDecision>>,
    done_at: Option<usize>,
    failed: Option<String>,
}

/// RAII guard for a converting rank participating in [`WaveMeeting`]: dropping before
/// [`WaveParticipant::finish`] signals failure to all peers so no barrier can deadlock.
pub(crate) struct WaveParticipant {
    meeting: Option<Arc<WaveMeeting>>,
}

impl WaveParticipant {
    /// Marks this rank's wave participation complete so dropping the guard does not fail peers.
    pub(crate) fn finish(mut self) {
        self.meeting = None;
    }
}

impl Drop for WaveParticipant {
    fn drop(&mut self) {
        if let Some(meeting) = self.meeting.take() {
            meeting.fail("a converting rank exited before completing its conversion waves");
        }
    }
}

impl WaveMeeting {
    pub(crate) fn new(expected: usize, driver_rank: usize) -> Arc<Self> {
        Arc::new(Self {
            expected,
            driver_rank,
            state: Mutex::new(WaveState {
                arrived_wave: 0,
                arrived: BTreeMap::new(),
                reusable_stagings: BTreeMap::new(),
                decisions: BTreeMap::new(),
                done_at: None,
                failed: None,
            }),
            ready: Condvar::new(),
        })
    }

    pub(crate) fn driver_rank(&self) -> usize {
        self.driver_rank
    }

    /// Synchronizes all `expected` converting ranks before Wave 0 to agree on whether every rank
    /// holds a pre-allocated reusable `Sharing::Private` staging tensor (`Some(map)`), or any rank
    /// fell back to per-wave `Request::Derive` (`None`). Ranks that received `None` immediately
    /// release any unused reusable staging before entering Wave 0.
    pub(crate) fn negotiate_staging(
        &self,
        rank: usize,
        staging: Option<(Key, u64)>,
    ) -> Result<Option<BTreeMap<usize, (Key, u64)>>> {
        let mut state = lock(&self.state);
        state.reusable_stagings.insert(rank, staging);
        if state.reusable_stagings.len() == self.expected {
            self.ready.notify_all();
        }
        loop {
            if let Some(reason) = &state.failed {
                return Err(Error::Invalid(format!(
                    "host conversion staging negotiation aborted: {reason}"
                )));
            }
            if state.reusable_stagings.len() == self.expected {
                let mut out = BTreeMap::new();
                for (&r, entry) in &state.reusable_stagings {
                    let Some(&(key, cap)) = entry.as_ref() else {
                        return Ok(None);
                    };
                    out.insert(r, (key, cap));
                }
                return Ok(Some(out));
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    pub(crate) fn participant(self: &Arc<Self>) -> WaveParticipant {
        WaveParticipant {
            meeting: Some(Arc::clone(self)),
        }
    }

    pub(crate) fn fail(&self, message: impl Into<String>) {
        let mut state = lock(&self.state);
        if state.failed.is_none() {
            state.failed = Some(message.into());
            self.ready.notify_all();
        }
    }

    /// Synchronizes all converting ranks at `wave_seq` with each rank's current conversion
    /// `cursor`. Once all `expected` ranks arrive (having released previous wave staging), the
    /// `driver_rank` runs `derive_wave(&cursors)` outside the lock and broadcasts the decision.
    pub(crate) fn step(
        &self,
        rank: usize,
        wave_seq: usize,
        cursor: usize,
        derive_wave: impl FnOnce(&BTreeMap<usize, usize>) -> Result<Option<WaveDecision>>,
    ) -> Result<WaveStep> {
        let mut derive_wave = Some(derive_wave);
        let mut state = lock(&self.state);
        loop {
            if let Some(reason) = &state.failed {
                return Err(Error::Invalid(format!(
                    "host conversion wave {wave_seq} aborted: {reason}"
                )));
            }
            if state.done_at == Some(wave_seq) {
                return Ok(WaveStep::AllDone);
            }
            if let Some(decision) = state.decisions.get(&wave_seq) {
                return Ok(WaveStep::Run {
                    slice: decision.slice_for(rank),
                    decision: Arc::clone(decision),
                });
            }
            if state.arrived_wave == wave_seq {
                state.arrived.entry(rank).or_insert(cursor);
                if state.arrived.len() == self.expected {
                    if rank == self.driver_rank {
                        let cursors = std::mem::take(&mut state.arrived);
                        state.arrived_wave = wave_seq + 1;
                        // All ranks have arrived at `wave_seq`, so every rank has already read
                        // `wave_seq - 1`'s decision; drop older decisions to keep memory bounded.
                        if let Some(prev) = wave_seq.checked_sub(1) {
                            state.decisions.remove(&prev);
                        }
                        drop(state);

                        struct PanicGuard<'a>(&'a WaveMeeting, bool);
                        impl Drop for PanicGuard<'_> {
                            fn drop(&mut self) {
                                if self.1 {
                                    self.0.fail("wave driver panicked while deriving staging");
                                }
                            }
                        }
                        let mut guard = PanicGuard(self, true);
                        let outcome = derive_wave
                            .take()
                            .ok_or_else(|| Error::Invariant("wave driver ran twice".into()))?(
                            &cursors,
                        );
                        guard.1 = false;

                        match outcome {
                            Ok(None) => {
                                let mut state = lock(&self.state);
                                state.done_at = Some(wave_seq);
                                self.ready.notify_all();
                                return Ok(WaveStep::AllDone);
                            }
                            Ok(Some(decision)) => {
                                let decision = Arc::new(decision);
                                let slice = decision.slice_for(rank);
                                let mut state = lock(&self.state);
                                state.decisions.insert(wave_seq, Arc::clone(&decision));
                                self.ready.notify_all();
                                return Ok(WaveStep::Run { slice, decision });
                            }
                            Err(error) => {
                                self.fail(crate::error::report(&error));
                                return Err(error);
                            }
                        }
                    }
                    // Wake the driver rank so it observes `arrived.len() == expected`.
                    self.ready.notify_all();
                }
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// The request of the host's manifest and what the manifest gave each rank: target rank `i` is
/// the member `members[i]` states, on its GPU, and `parts[i]` is its part. The member `lender`
/// derived every rank's weights.
pub(crate) struct Plan {
    pub(crate) request: Request,
    pub(crate) members: Vec<usize>,
    pub(crate) parts: Vec<super::Part>,
    pub(crate) lender: usize,
    pub(crate) waves: Arc<WaveMeeting>,
    /// Keeps Transfer Server GPU contexts warm across direct derivation and conversion waves
    /// until the last rank finishes and drops `Arc<Plan>`.
    pub(crate) _transfer_session: Option<TransferSessionGuard>,
}

impl Plan {
    /// The target rank of `member` in the manifest; `None` for a member that needed nothing.
    pub(crate) fn rank(&self, member: usize) -> Option<u32> {
        self.members
            .iter()
            .position(|stated| *stated == member)
            .map(|rank| rank as u32)
    }
}

/// The outcome every member reads: the plan, `None` when no member needs a weight a source of
/// the host may give, or the first error.
type Outcome = std::result::Result<Option<Arc<Plan>>, String>;

/// The meeting of `expected` ranks of this process ([`HostShare`]).
pub(crate) struct HostPlan {
    expected: usize,
    state: Mutex<Meeting>,
    ready: Condvar,
}

struct Meeting {
    stated: Vec<Stated>,
    arrived: usize,
    outcome: Option<Outcome>,
    /// The records the lender's scope retains for the other ranks, each until its rank's part of
    /// the handoff ends.
    lent: Option<Arc<WaveLender>>,
}

impl HostPlan {
    /// A meeting of `expected` ranks, and each rank's share of it.
    pub(crate) fn shares(expected: usize) -> Vec<HostShare> {
        let plan = Arc::new(Self {
            expected,
            state: Mutex::new(Meeting {
                stated: Vec::new(),
                arrived: 0,
                outcome: None,
                lent: None,
            }),
            ready: Condvar::new(),
        });
        (0..expected)
            .map(|_| HostShare(Some(Arc::clone(&plan))))
            .collect()
    }

    fn end(&self, outcome: Outcome) {
        let mut meeting = lock(&self.state);
        if meeting.outcome.is_none() {
            meeting.outcome = Some(outcome);
            self.ready.notify_all();
        }
    }

    /// The part of the handoff of `member` (`None`: a member that stated nothing, to which
    /// nothing was lent) ended: the lender's retention of the records lent to it ends now, on
    /// the caller's thread, before the member goes on. The member retains the records it took
    /// under its own scope by then; a record it did not take is released.
    fn leave(&self, member: Option<usize>) {
        let Some(member) = member else {
            return;
        };
        let lender = lock(&self.state).lent.clone();
        if let Some(lender) = lender {
            lender.end_for(member);
        }
    }

    /// The outcome `outcome` as the result of `member`: the plan and its part of the handoff,
    /// or the error, which ends its part.
    fn read(self: &Arc<Self>, member: Option<usize>, outcome: &Outcome) -> Result<Handed> {
        match outcome {
            Ok(plan) => Ok(Handed {
                plan: plan.clone(),
                handoff: Handoff(Some((Arc::clone(self), member))),
            }),
            Err(reason) => {
                self.leave(member);
                Err(Error::Invalid(format!(
                    "deriving the host's weights: {reason}"
                )))
            }
        }
    }
}

/// What the lender's computation lends to the other ranks ([`HostShare::state`]).
pub(crate) struct Lend<'a>(&'a HostPlan);

impl Lend<'_> {
    /// Lends `keys`, records the lender's scope will retain for `member` once its derivation
    /// published them, to the meeting, before the lender derives them: whatever happens to the
    /// lender afterwards, the end of that member's part ends `lender`'s retention of them.
    pub(crate) fn lend(
        &self,
        lender: &Arc<StorageClient>,
        member: usize,
        keys: impl IntoIterator<Item = Key>,
    ) {
        let mut meeting = lock(&self.0.state);
        meeting
            .lent
            .get_or_insert_with(|| {
                Arc::new(WaveLender::new(
                    Arc::clone(lender),
                    BTreeMap::new(),
                    "ending the lender's retention of the weights it derived for a rank of the host",
                    "the records derived for a rank of the host stay retained by the lender's scope",
                    "releasing uncollected derived host weight keys",
                ))
            })
            .extend(member, keys);
    }
}

/// A member's result of the meeting: the host's plan, and its part of the handoff of the records
/// the lender derived for it.
pub(crate) struct Handed {
    pub(crate) plan: Option<Arc<Plan>>,
    pub(crate) handoff: Handoff,
}

/// One member's part of the handoff, which ends when it is dropped ([`Handoff::end`]): after the
/// member retained the records lent to it, or when it fails before. It names the meeting and the
/// member (`None` for one that stated nothing).
pub(crate) struct Handoff(Option<(Arc<HostPlan>, Option<usize>)>);

impl Handoff {
    /// Ends the member's part: it retains its records under its own scope by now, or needs none,
    /// and the lender's retention of them has ended when this returns.
    pub(crate) fn end(self) {}
}

impl Drop for Handoff {
    fn drop(&mut self) {
        if let Some((plan, member)) = self.0.take() {
            plan.leave(member);
        }
    }
}

/// One rank's share of the host's meeting: stated once, or dropped, which ends the meeting for
/// the ranks still waiting.
pub(crate) struct HostShare(Option<Arc<HostPlan>>);

impl HostShare {
    /// States what this rank needs (`None`: nothing a source may give) and returns the host's
    /// plan once every rank stated, with this rank's part of the handoff. The last rank to state
    /// computes the plan and derives every rank's weights with `compute`, over every rank's
    /// statement in the order of their members, lending what it derives for other ranks through
    /// the [`Lend`] it is given; the others wait.
    ///
    /// # Errors
    ///
    /// When the computation fails, or a rank of the meeting left before it stated; this rank's
    /// part of the handoff has ended then.
    pub(crate) fn state(
        mut self,
        stated: Option<Stated>,
        compute: impl FnOnce(&[Stated], &Lend<'_>) -> Result<Option<Plan>>,
    ) -> Result<Handed> {
        let Some(plan) = self.0.take() else {
            return Err(Error::Invariant(
                "a rank stated its weights to the host twice".into(),
            ));
        };
        // Records are lent to stated members alone, by their place among the process's ranks.
        let member = stated.as_ref().map(|stated| stated.member);
        let all = {
            let mut meeting = lock(&plan.state);
            if let Some(outcome) = meeting.outcome.clone() {
                drop(meeting);
                return plan.read(member, &outcome);
            }
            meeting.stated.extend(stated);
            meeting.arrived += 1;
            (meeting.arrived == plan.expected).then(|| std::mem::take(&mut meeting.stated))
        };

        if let Some(mut all) = all {
            all.sort_by_key(|stated| stated.member);
            // RAII panic guard: if `compute()` unwinds, wake every sibling rank
            // waiting on `plan.ready` with an error instead of deadlocking the process.
            struct PanicGuard<'a> {
                plan: &'a HostPlan,
                armed: bool,
            }
            impl Drop for PanicGuard<'_> {
                fn drop(&mut self) {
                    if self.armed {
                        self.plan.end(Err(
                            "the host weight derivation planner panicked while computing the plan"
                                .into(),
                        ));
                    }
                }
            }
            let mut panic_guard = PanicGuard {
                plan: &plan,
                armed: true,
            };
            let outcome = match compute(&all, &Lend(&plan)) {
                Ok(computed) => Ok(computed.map(Arc::new)),
                Err(error) => Err(crate::error::report(&error)),
            };
            panic_guard.armed = false;
            plan.end(outcome.clone());
            return plan.read(member, &outcome);
        }

        let outcome = {
            let mut meeting = lock(&plan.state);
            loop {
                if let Some(outcome) = &meeting.outcome {
                    break outcome.clone();
                }
                meeting = plan
                    .ready
                    .wait(meeting)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        plan.read(member, &outcome)
    }
}

impl Drop for HostShare {
    fn drop(&mut self) {
        if let Some(plan) = self.0.take() {
            // A meeting a member left before stating computes nothing, so nothing was lent.
            plan.end(Err(
                "a rank of this process left before it stated its weights to the host".into(),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use storage::protocol::Sharing;
    use storage::{Claimant, Client, Location, Mode, Role, Scope};
    use testkit::StorageServer;

    use super::*;
    use crate::storage::client::{StorageLaunch, byte_tensor};

    const DEPLOYMENT: &str = "model";
    const GROUP: &str = "text";
    const EPOCH: u64 = 1;
    const HOST: Location = Location::Host { numa_node: None };

    fn stated(member: usize) -> Stated {
        Stated {
            member,
            gpu: [member as u8; 16],
            storages: Vec::new(),
            records: Vec::new(),
            fingerprints: BTreeMap::new(),
        }
    }

    /// A plan of no weights, derived by `lender` for members 0 and 1.
    fn plan(lender: usize) -> Plan {
        let request = Request {
            source: storage::manifest::Epoch { ranks: Vec::new() },
            target: storage::manifest::Epoch { ranks: Vec::new() },
            gpus: Vec::new(),
            bandwidths: storage::protocol::Bandwidths::default(),
            task_ns: 0,
        };
        Plan {
            request,
            members: vec![0, 1],
            parts: Vec::new(),
            lender,
            waves: WaveMeeting::new(0, 0),
            _transfer_session: None,
        }
    }

    /// Three ranks stating from their own threads: one computes, over every statement in the
    /// order of the members, and all read the same plan.
    #[test]
    fn the_last_rank_to_state_computes_for_every_rank() {
        let shares = HostPlan::shares(3);
        let computed = std::sync::atomic::AtomicUsize::new(0);
        let plans: Vec<Result<Handed>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shares
                .into_iter()
                .enumerate()
                .map(|(member, share)| {
                    let computed = &computed;
                    scope.spawn(move || {
                        share.state(Some(stated(2 - member)), |all, _| {
                            computed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let members: Vec<usize> =
                                all.iter().map(|stated| stated.member).collect();
                            assert_eq!(members, [0, 1, 2]);
                            Ok(Some(Plan { members, ..plan(0) }))
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(computed.into_inner(), 1);
        for handed in plans {
            let plan = handed.unwrap().plan.unwrap();
            assert_eq!(plan.rank(2), Some(2));
        }
    }

    /// A rank that leaves before it stated ends the meeting with an error for the rank waiting.
    #[test]
    fn a_rank_leaving_before_it_stated_fails_the_others() {
        let mut shares = HostPlan::shares(2);
        let waiting = shares.pop().unwrap();
        let leaving = shares.pop().unwrap();
        let outcome = std::thread::scope(|scope| {
            let handle = scope.spawn(move || waiting.state(Some(stated(1)), |_, _| Ok(None)));
            drop(leaving);
            handle.join().unwrap()
        });
        assert!(outcome.is_err());
    }

    /// A panic inside the lender's `compute` closure wakes waiting sibling ranks with an error
    /// instead of leaving them blocked forever on the host meeting condvar.
    #[test]
    fn host_share_panic_in_compute_wakes_sibling_ranks_with_error() {
        let mut shares = HostPlan::shares(2);
        let first = shares.pop().unwrap();
        let second = shares.pop().unwrap();
        let (first_res, second_res) = std::thread::scope(|scope| {
            let h1 = scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    first.state(Some(stated(0)), |_, _| panic!("synthetic compute panic"))
                }))
            });
            let h2 = scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    second.state(Some(stated(1)), |_, _| panic!("synthetic compute panic"))
                }))
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        let panicked = usize::from(first_res.is_err()) + usize::from(second_res.is_err());
        let errored = usize::from(matches!(first_res, Ok(Err(_))))
            + usize::from(matches!(second_res, Ok(Err(_))));
        assert_eq!(panicked, 1, "exactly the lender thread should unwind");
        assert_eq!(
            errored, 1,
            "the waiting sibling rank should wake with an error instead of deadlocking"
        );
    }

    /// Every converting rank agrees before Wave 0: all-`Some` returns the full map, whereas any
    /// single rank registering `None` returns `None` to every rank so unused reusable stagings are
    /// released before Wave 0 allocates.
    #[test]
    fn wave_meeting_negotiates_reusable_staging_before_wave_zero() {
        let agreed = WaveMeeting::new(2, 0);
        let k0 = Key([1; 32]);
        let k1 = Key([2; 32]);
        let results: Vec<_> = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| agreed.negotiate_staging(0, Some((k0, 1024))));
            let h1 = scope.spawn(|| agreed.negotiate_staging(1, Some((k1, 2048))));
            vec![h0.join().unwrap().unwrap(), h1.join().unwrap().unwrap()]
        });
        for map in results {
            let map = map.expect("both ranks provided reusable staging");
            assert_eq!(map.get(&0), Some(&(k0, 1024)));
            assert_eq!(map.get(&1), Some(&(k1, 2048)));
        }

        let fallback = WaveMeeting::new(2, 0);
        let results: Vec<_> = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| fallback.negotiate_staging(0, Some((k0, 1024))));
            let h1 = scope.spawn(|| fallback.negotiate_staging(1, None));
            vec![h0.join().unwrap().unwrap(), h1.join().unwrap().unwrap()]
        });
        assert_eq!(results, vec![None, None]);
    }

    /// The head claiming ranks 0 and 1 of the deployment at `server` (the claim lasts while it
    /// is connected), and each rank's client, as the ranks of one engine process connect.
    fn ranks(server: &StorageServer) -> (Client, [Arc<StorageClient>; 2]) {
        let scope = |rank| Scope {
            deployment: DEPLOYMENT.into(),
            group: GROUP.into(),
            rank,
        };
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: EPOCH,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope(0), scope(1)], Vec::new())
            .unwrap();
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: EPOCH,
            standby: false,
            standby_storage: proto::request::StandbyStorage::default(),
        };
        let client = |rank| {
            StorageClient::connect_rank(
                &launch,
                GROUP,
                rank,
                1,
                crate::storage::client::StorageContext::default(),
            )
            .unwrap()
        };
        (head, [client(0), client(1)])
    }

    /// The ranks whose scopes retain `key`, or `None` when the server holds no such tensor.
    fn retainers(head: &mut Client, key: Key) -> Option<Vec<u32>> {
        let listing = head.list().unwrap();
        let tensor = listing.tensors.iter().find(|tensor| tensor.key == key)?;
        Some(
            tensor
                .retainers
                .iter()
                .map(|retainer| retainer.scope.rank)
                .collect(),
        )
    }

    /// Both ranks meet from their own threads; the last to state is the lender, which lends
    /// `key` to the meeting and then publishes it, read-only and retained by its own scope, as
    /// its derivation publishes the records of the other rank. A server of host storage alone
    /// creates no device storage, so the record lies in host storage. The lender fails right
    /// after it published when `fails`. Returns each member's result and the lender.
    fn meet(clients: &[Arc<StorageClient>; 2], key: Key, fails: bool) -> Vec<Result<Handed>> {
        let shares = HostPlan::shares(2);
        std::thread::scope(|scope| {
            let handles: Vec<_> = shares
                .into_iter()
                .zip(clients)
                .enumerate()
                .map(|(member, (share, client))| {
                    scope.spawn(move || {
                        share.state(Some(stated(member)), |_, lend| {
                            lend.lend(client, 1 - member, [key]);
                            let (number, _, storage) =
                                client.allocate("publishing the lent record", HOST, 4, None)?;
                            std::fs::File::from(storage).write_all(&[7; 4]).unwrap();
                            let record = byte_tensor(key, "lent".into(), 0, 4, Sharing::Shared);
                            client.put("publishing the lent record", vec![number], vec![record])?;
                            client.record_retained_at([key], HOST);
                            if fails {
                                return Err(Error::Invalid("the lender failed".into()));
                            }
                            Ok(Some(plan(member)))
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }

    /// The handed results of both members, and the lender's place among them.
    fn handed(results: Vec<Result<Handed>>) -> (Vec<Handed>, usize) {
        let handed: Vec<Handed> = results.into_iter().map(Result::unwrap).collect();
        let lender = handed[0].plan.as_ref().unwrap().lender;
        assert_eq!(handed[1].plan.as_ref().unwrap().lender, lender);
        (handed, lender)
    }

    /// The lender fails after its derivation published the other rank's record and before
    /// either rank took anything: both ranks read the failure, and the record is released.
    #[test]
    fn a_record_the_failed_lender_derived_is_released() {
        let server = StorageServer::start();
        let (mut head, clients) = ranks(&server);
        let key = Key([1; 32]);
        let results = meet(&clients, key, true);
        assert!(results.iter().all(Result::is_err));
        assert_eq!(retainers(&mut head, key), None);
    }

    /// The rank a record was derived for fails before it took it: the end of its part releases
    /// the record, while the lender's part is still open.
    #[test]
    fn a_record_its_rank_did_not_take_is_released() {
        let server = StorageServer::start();
        let (mut head, clients) = ranks(&server);
        let key = Key([2; 32]);
        let (mut handed, lender) = handed(meet(&clients, key, false));
        let taker = handed.remove(1 - lender);
        drop(taker);
        assert_eq!(retainers(&mut head, key), None);
        handed.remove(0).handoff.end();
    }

    /// The rank a record was derived for takes it and ends its part before the lender ends its
    /// own, then ends its retention of the record, as a conversion ends its staging's: the
    /// record is released at once, without waiting for the lender's part.
    #[test]
    fn a_record_its_rank_took_and_released_leaves_before_the_lender_s_part_ends() {
        let server = StorageServer::start();
        let (mut head, clients) = ranks(&server);
        let key = Key([4; 32]);
        let (mut handed, lender) = handed(meet(&clients, key, false));
        let taker = 1 - lender;
        let taking = handed.remove(taker);

        let (found, _) = clients[taker]
            .get("taking the lent record", vec![key], Mode::Read, vec![HOST])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);
        clients[taker].record_retained_at([key], HOST);
        taking.handoff.end();
        assert_eq!(retainers(&mut head, key), Some(vec![taker as u32]));

        clients[taker]
            .end_retention(&BTreeSet::from([key]), "releasing the converted staging")
            .unwrap();
        assert_eq!(retainers(&mut head, key), None);
        handed.remove(0).handoff.end();
    }

    /// The lender fails after the plan was handed and before the other rank took its record:
    /// the record stays retained by the lender meanwhile, and once the rank took it, it alone
    /// retains it.
    #[test]
    fn a_record_outlives_the_lender_that_failed_before_its_rank_took_it() {
        let server = StorageServer::start();
        let (mut head, clients) = ranks(&server);
        let key = Key([3; 32]);
        let (mut handed, lender) = handed(meet(&clients, key, false));
        let taker = 1 - lender;
        let taking = handed.remove(taker);
        drop(handed);
        assert_eq!(retainers(&mut head, key), Some(vec![lender as u32]));

        let (found, _) = clients[taker]
            .get("taking the lent record", vec![key], Mode::Read, vec![HOST])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);
        clients[taker].record_retained_at([key], HOST);
        taking.handoff.end();
        assert_eq!(retainers(&mut head, key), Some(vec![taker as u32]));
    }

    /// Multiple ranks step through several waves of different lengths; only `driver_rank` runs
    /// `derive_wave` per wave, and all ranks finish together with `WaveStep::AllDone`.
    #[test]
    fn wave_meeting_coordinates_multi_rank_waves_to_completion() {
        let server = StorageServer::start();
        let (_head, clients) = ranks(&server);
        let meeting = WaveMeeting::new(2, 0);
        let totals = [3usize, 5usize];
        let driver_calls = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Vec<usize>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let meeting = Arc::clone(&meeting);
                    let client = Arc::clone(&clients[0]);
                    let driver_calls = &driver_calls;
                    scope.spawn(move || {
                        let guard = meeting.participant();
                        let mut cursor = 0usize;
                        let mut seen = Vec::new();
                        let mut wave_seq = 0usize;
                        loop {
                            let step = meeting
                                .step(rank, wave_seq, cursor, |cursors| {
                                    driver_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                    let mut slices = BTreeMap::new();
                                    for (&r, &c) in cursors {
                                        if c < totals[r] {
                                            let end = (c + 2).min(totals[r]);
                                            slices.insert(
                                                r,
                                                WaveRankSlice {
                                                    range: c..end,
                                                    stagings: Vec::new(),
                                                },
                                            );
                                        }
                                    }
                                    if slices.is_empty() {
                                        return Ok(None);
                                    }
                                    Ok(Some(WaveDecision::derived(Arc::clone(&client), 0, slices)))
                                })
                                .unwrap();
                            match step {
                                WaveStep::AllDone => break,
                                WaveStep::Run { slice, .. } => {
                                    if let Some(slice) = slice {
                                        seen.extend(slice.range.clone());
                                        cursor = slice.range.end;
                                    }
                                    wave_seq += 1;
                                }
                            }
                        }
                        guard.finish();
                        seen
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(results[0], vec![0, 1, 2]);
        assert_eq!(results[1], vec![0, 1, 2, 3, 4]);
        // 3 active waves (cursors 0->2, 2->4, 4->5) + 1 final check returning AllDone.
        assert_eq!(driver_calls.into_inner(), 4);
    }

    /// A converting rank dropping its `WaveParticipant` early wakes peer ranks with an error
    /// instead of deadlocking the wave barrier.
    #[test]
    fn wave_meeting_unblocks_peers_when_a_rank_drops_early() {
        let meeting = WaveMeeting::new(2, 0);
        let outcome = std::thread::scope(|scope| {
            let peer = Arc::clone(&meeting);
            let handle = scope.spawn(move || {
                let guard = peer.participant();
                let res = peer.step(1, 0, 0, |_| unreachable!("only driver calls derive_wave"));
                if res.is_ok() {
                    guard.finish();
                }
                res
            });
            let failing = meeting.participant();
            drop(failing);
            handle.join().unwrap()
        });
        assert!(outcome.is_err());
    }
}
