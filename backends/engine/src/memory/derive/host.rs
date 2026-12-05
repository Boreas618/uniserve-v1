//! The one copy manifest of a host's ranks: the ranks of this process that derive their weights at
//! one point (every rank's load, or every rank's reload of a target's weights) each state the
//! weights they need on their GPU, and one of them computes a single manifest whose target holds
//! every rank, each fixed on its GPU (`docs/architecture.md`, Copy manifests).
//!
//! One manifest for the host is what lets the copies of all its ranks run in permutation rounds
//! in which every GPU sends to one GPU and receives from one: a manifest per rank sees only the
//! copies into its own GPU, so the ranks' copies would crowd each source's egress and each
//! Grace's pool without the plan seeing it. The GPUs themselves were chosen before the ranks
//! started (the leader's placement of the target, `storage::manifest::place`).
//!
//! The ranks meet in memory: each states once ([`HostShare::state`]); the last to state computes
//! the manifest with the closure it gives, and every rank waits for that outcome. A rank that
//! leaves before it stated (its load failed earlier) drops its share, which ends the meeting with
//! an error for the others rather than leaving them waiting.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use service::lock;
use storage::manifest::{Gpu, Manifest, Request, Storage};

use crate::error::{Error, Result};

/// What one rank states for the host's manifest: its place among the process's ranks, its GPU,
/// the weights it needs there as the manifest's storages, and the digests of their tensors.
pub(crate) struct Stated {
    pub(crate) member: usize,
    pub(crate) gpu: Gpu,
    pub(crate) storages: Vec<Storage>,
    pub(crate) fingerprints: BTreeMap<String, String>,
}

/// The host's manifest and the request it was computed from: target rank `i` is the member
/// `members[i]` states, on its GPU.
pub(crate) struct Plan {
    pub(crate) request: Request,
    pub(crate) manifest: Manifest,
    pub(crate) members: Vec<usize>,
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

#[derive(Default)]
struct Meeting {
    stated: Vec<Stated>,
    arrived: usize,
    outcome: Option<Outcome>,
}

impl HostPlan {
    /// A meeting of `expected` ranks, and each rank's share of it.
    pub(crate) fn shares(expected: usize) -> Vec<HostShare> {
        let plan = Arc::new(Self {
            expected,
            state: Mutex::new(Meeting::default()),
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
}

/// One rank's share of the host's meeting: stated once, or dropped, which ends the meeting for
/// the ranks still waiting.
pub(crate) struct HostShare(Option<Arc<HostPlan>>);

impl HostShare {
    /// States what this rank needs (`None`: nothing a source may give) and returns the host's
    /// plan once every rank stated. The last rank to state computes it with `compute`, over every
    /// rank's statement in the order of their members; the others wait.
    ///
    /// # Errors
    ///
    /// When the computation fails, or a rank of the meeting left before it stated.
    pub(crate) fn state(
        mut self,
        stated: Option<Stated>,
        compute: impl FnOnce(&[Stated]) -> Result<Option<Plan>>,
    ) -> Result<Option<Arc<Plan>>> {
        let Some(plan) = self.0.take() else {
            return Err(Error::Invariant(
                "a rank stated its weights to the host twice".into(),
            ));
        };
        let all = {
            let mut meeting = lock(&plan.state);
            if let Some(outcome) = &meeting.outcome {
                return read(outcome);
            }
            meeting.stated.extend(stated);
            meeting.arrived += 1;
            (meeting.arrived == plan.expected).then(|| std::mem::take(&mut meeting.stated))
        };

        if let Some(mut all) = all {
            all.sort_by_key(|stated| stated.member);
            let outcome = match compute(&all) {
                Ok(computed) => Ok(computed.map(Arc::new)),
                Err(error) => Err(crate::error::report(&error)),
            };
            plan.end(outcome.clone());
            return read(&outcome);
        }

        let mut meeting = lock(&plan.state);
        loop {
            if let Some(outcome) = &meeting.outcome {
                return read(outcome);
            }
            meeting = plan
                .ready
                .wait(meeting)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl Drop for HostShare {
    fn drop(&mut self) {
        if let Some(plan) = self.0.take() {
            plan.end(Err(
                "a rank of this process left before it stated its weights to the host".into(),
            ));
        }
    }
}

fn read(outcome: &Outcome) -> Result<Option<Arc<Plan>>> {
    outcome
        .clone()
        .map_err(|reason| Error::Invalid(format!("computing the host's copy manifest: {reason}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stated(member: usize) -> Stated {
        Stated {
            member,
            gpu: [member as u8; 16],
            storages: Vec::new(),
            fingerprints: BTreeMap::new(),
        }
    }

    /// Three ranks stating from their own threads: one computes, over every statement in the
    /// order of the members, and all read the same plan.
    #[test]
    fn the_last_rank_to_state_computes_for_every_rank() {
        let shares = HostPlan::shares(3);
        let computed = std::sync::atomic::AtomicUsize::new(0);
        let plans: Vec<Result<Option<Arc<Plan>>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shares
                .into_iter()
                .enumerate()
                .map(|(member, share)| {
                    let computed = &computed;
                    scope.spawn(move || {
                        share.state(Some(stated(2 - member)), |all| {
                            computed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let members: Vec<usize> =
                                all.iter().map(|stated| stated.member).collect();
                            assert_eq!(members, [0, 1, 2]);
                            let request = Request {
                                source: storage::manifest::Epoch { ranks: Vec::new() },
                                target: storage::manifest::Epoch { ranks: Vec::new() },
                                gpus: Vec::new(),
                                links: Vec::new(),
                                ends: Vec::new(),
                                task_ns: 0,
                                pools: Vec::new(),
                                rows: Vec::new(),
                            };
                            let manifest = Manifest::compute(&request).unwrap();
                            Ok(Some(Plan {
                                request,
                                manifest,
                                members,
                            }))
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
        for plan in plans {
            let plan = plan.unwrap().unwrap();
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
            let handle = scope.spawn(move || waiting.state(Some(stated(1)), |_| Ok(None)));
            drop(leaving);
            handle.join().unwrap()
        });
        assert!(outcome.is_err());
    }
}
