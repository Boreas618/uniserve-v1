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
//! egress and each Grace's pool without the plan seeing it, and a task per rank would keep its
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
//! its weight is written) releases the record, and its storage leaves its GPU's quota then, which
//! the load's peak of device storage assumes (`super::peak`). A record its rank did not take (the
//! rank failed, or the lender failed after it derived and before the handoff) has the lender as
//! its only retainer, so the end of that rank's part releases it. The release does not depend on
//! the lender's thread: the meeting holds the lender's client.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};

use service::lock;
use storage::Key;
use storage::manifest::{Gpu, Request, Storage};

use crate::error::{Error, Result};
use crate::memory::client::StorageClient;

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

/// The request of the host's manifest and what the manifest gave each rank: target rank `i` is
/// the member `members[i]` states, on its GPU, and `parts[i]` is its part. The member `lender`
/// derived every rank's weights.
pub(crate) struct Plan {
    pub(crate) request: Request,
    pub(crate) members: Vec<usize>,
    pub(crate) parts: Vec<super::Part>,
    pub(crate) lender: usize,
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
    lent: Option<Lent>,
}

/// Records the lender's scope retains for other ranks, by the member each was derived for, and
/// the lender's client that ends that retention.
struct Lent {
    lender: Arc<StorageClient>,
    keys: BTreeMap<usize, BTreeSet<Key>>,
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
        let (lender, keys) = {
            let mut meeting = lock(&self.state);
            let Some(lent) = meeting.lent.as_mut() else {
                return;
            };
            let Some(keys) = member.and_then(|member| lent.keys.remove(&member)) else {
                return;
            };
            (Arc::clone(&lent.lender), keys)
        };
        // No caller takes an error: it is logged, and the records stay retained by the lender's
        // epoch until that epoch ends.
        if let Err(error) = lender.end_retention(
            &keys,
            "ending the lender's retention of the weights it derived for a rank of the host",
        ) {
            tracing::warn!(
                records = keys.len(),
                error = %crate::error::report(&error),
                "the records derived for a rank of the host stay retained by the lender's scope"
            );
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
            .get_or_insert_with(|| Lent {
                lender: Arc::clone(lender),
                keys: BTreeMap::new(),
            })
            .keys
            .entry(member)
            .or_default()
            .extend(keys);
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
            let outcome = match compute(&all, &Lend(&plan)) {
                Ok(computed) => Ok(computed.map(Arc::new)),
                Err(error) => Err(crate::error::report(&error)),
            };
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
    use crate::memory::client::{StorageLaunch, byte_tensor};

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
            links: Vec::new(),
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        Plan {
            request,
            members: vec![0, 1],
            parts: Vec::new(),
            lender,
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
        let client = |rank| StorageClient::connect_rank(&launch, GROUP, rank, 1).unwrap();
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
                            client.call("publishing the lent record", |client| {
                                let (number, _, storage) = client.allocate(HOST, 4, None)?;
                                std::fs::File::from(storage).write_all(&[7; 4]).unwrap();
                                let record = byte_tensor(key, "lent".into(), 0, 4, Sharing::Shared);
                                client.put(vec![number], vec![record])
                            })?;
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
            .call("taking the lent record", |client| {
                client.get(vec![key], Mode::Read, vec![HOST])
            })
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
            .call("taking the lent record", |client| {
                client.get(vec![key], Mode::Read, vec![HOST])
            })
            .unwrap();
        assert_eq!(found.tensors.len(), 1);
        clients[taker].record_retained_at([key], HOST);
        taking.handoff.end();
        assert_eq!(retainers(&mut head, key), Some(vec![taker as u32]));
    }
}
