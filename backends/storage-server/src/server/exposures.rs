//! RDMA exposure registrations, peer staging, and borrow revocations tracked for the
//! Transfer Server ([`super::transfers::Transfers`]).

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{Allocation, ErrorKind, Exposed, FabricExport, Registration, Response};

use crate::ClientId;
use crate::buffer_pool::Revoke;

/// Bytes of one of this host's allocations: the allocation, and the first byte and the end
/// of the range in it.
pub(super) type Bytes = (Allocation, u64, u64);

/// Whether a range of `ranges` and a range of `others` share a byte.
pub(super) fn overlap(ranges: &[Bytes], others: &[Bytes]) -> bool {
    ranges.iter().any(|(allocation, start, end)| {
        others
            .iter()
            .any(|(other, first, stop)| allocation == other && start < stop && first < end)
    })
}

/// Whether `of`/`ranges` of a reader or task is reached by a revocation of `deployment` over
/// `bytes` (or every range of `deployment` when `unplaced`).
pub(super) fn reached(
    deployment: &str,
    bytes: &[Bytes],
    unplaced: bool,
    of: &str,
    ranges: &[Bytes],
) -> bool {
    of == deployment && (unplaced || overlap(bytes, ranges))
}

/// A peer's exposure, checked and resolved ([`crate::server::Server::expose`]), which the Transfer
/// Server registers ([`crate::server::Server::begin_exposure`]).
pub(in crate::server) struct Exposing {
    deployment: String,
    /// The ranges, as the Transfer Server registers them, and as their bytes.
    ranges: Vec<Exposed>,
    bytes: Vec<Bytes>,
    fabric: Vec<Option<FabricExport>>,
    transport: hlse::kv::Transport,
}

impl Exposing {
    pub(super) fn new(
        deployment: String,
        ranges: Vec<Exposed>,
        bytes: Vec<Bytes>,
        fabric: Vec<Option<FabricExport>>,
        transport: hlse::kv::Transport,
    ) -> Self {
        Self {
            deployment,
            ranges,
            bytes,
            fabric,
            transport,
        }
    }
}

/// A peer's exposure the server responds to once its Transfer Server reported
/// the registrations: the peer's client and request, its deployment, the bytes of each range,
/// and each range's fabric export, when its allocation's creator recorded a fabric handle.
struct Exposure {
    client: ClientId,
    request: u64,
    deployment: String,
    ranges: Vec<Bytes>,
    fabric: Vec<Option<FabricExport>>,
}

/// An exposure registered and not ended: its reader, its deployment, the bytes of its ranges,
/// and whether it handed a fabric handle out, which its reader copies over the NVLink fabric with
/// its own copy engines.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct Live {
    peer: ClientId,
    deployment: String,
    ranges: Vec<Bytes>,
    fabric: bool,
}

/// The revocation of a borrow whose connection closed: what the pool asked, the bytes of the
/// borrowed blocks on this host, and what may still read them.
struct Revocation {
    deployment: String,
    asked: Revoke,
    /// The borrowed blocks' bytes on this host.
    bytes: Vec<Bytes>,
    /// Whether the server knows no place of the borrowed blocks, which makes every reader of
    /// the deployment's storage one that may read them.
    unplaced: bool,
    /// The exposures that may still read the blocks, until each one's deregistration is
    /// reported or its reader ended it.
    exposures: BTreeMap<u64, Awaited>,
    /// The Transfer Server's tasks that may still copy the blocks, until each one's end is
    /// reported or its process exited.
    tasks: BTreeSet<u64>,
}

impl Revocation {
    /// Whether the revoked blocks share a byte of `ranges`.
    fn reaches(&self, ranges: &[Bytes]) -> bool {
        self.unplaced || overlap(&self.bytes, ranges)
    }

    /// Whether nothing may read the revoked blocks any more.
    fn done(&self) -> bool {
        self.exposures.is_empty() && self.tasks.is_empty()
    }
}

/// An exposure a revocation waits for: its reader, whether it handed a fabric handle out, and,
/// once the Transfer Server that registered it lost its connection, that process.
struct Awaited {
    peer: ClientId,
    fabric: bool,
    process: Option<u32>,
}

/// Outcome of handling a Transfer Server registration report ([`Exposures::registered`]).
pub(super) enum RegisteredOutcome {
    Done,
    Deregister,
    Reply {
        client: ClientId,
        request: u64,
        reply: Box<Response>,
        deregister: bool,
    },
}

/// All RDMA exposure registrations, peer staging, and borrow revocations.
///
/// Only quiescent fields (`next_registration`, `live`, `staged`) serialize across a switchover
/// boundary; in-flight maps are guaranteed empty by [`Exposures::quiescent`].
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Exposures {
    /// Peers' exposures waiting for the Transfer Server's registrations, by
    /// the number of their `Event::Register`.
    #[serde(skip)]
    pending: BTreeMap<u64, Exposure>,
    next_registration: u64,
    /// Exposures registered and not ended, by that number.
    live: BTreeMap<u64, Live>,
    /// The peer connections whose exposures the Transfer Server placed in their staging since it
    /// connected: each one's staging is released when its connection closes.
    staged: BTreeSet<ClientId>,
    /// The exposures of a Transfer Server that lost its connection, with its process, which
    /// may hold their registrations until it exits.
    #[serde(skip)]
    dying: BTreeMap<u64, (Live, u32)>,
    /// The revocations of borrows whose connections closed, until nothing reads their blocks.
    #[serde(skip)]
    revocations: Vec<Revocation>,
}

impl Exposures {
    /// Whether no exposure waits for the Transfer Server's registration, none of a lost Transfer
    /// Server waits for its process, and no revocation waits for its readers.
    pub(super) fn quiescent(&self) -> bool {
        self.pending.is_empty() && self.dying.is_empty() && self.revocations.is_empty()
    }

    /// Clones the quiescent state (`next_registration`, `live`, `staged`) for a switchover
    /// boundary without altering this instance.
    pub(super) fn clone_quiescent(&self) -> Self {
        Self {
            next_registration: self.next_registration,
            live: self.live.clone(),
            staged: self.staged.clone(),
            ..Self::new()
        }
    }
}

impl Exposures {
    pub(super) fn new() -> Self {
        Self {
            pending: BTreeMap::new(),
            next_registration: 1,
            live: BTreeMap::new(),
            staged: BTreeSet::new(),
            dying: BTreeMap::new(),
            revocations: Vec::new(),
        }
    }

    /// The bytes the exposures of the peer connection `peer` take of its staging: those the
    /// Transfer Server places and those live.
    pub(super) fn staged_bytes(&self, peer: ClientId) -> u64 {
        let length =
            |ranges: &[Bytes]| -> u64 { ranges.iter().map(|(_, start, end)| end - start).sum() };
        let placing = self
            .pending
            .values()
            .filter(|exposure| exposure.client == peer)
            .map(|exposure| length(&exposure.ranges));
        let live = self
            .live
            .values()
            .filter(|live| live.peer == peer)
            .map(|live| length(&live.ranges));
        placing.chain(live).sum()
    }

    /// Whether a revocation of `deployment` holds a byte of `ranges`: a new reader of the
    /// lent blocks is refused while their borrow is revoked.
    pub(super) fn revoking(&self, deployment: &str, ranges: &[Bytes]) -> bool {
        self.revocations
            .iter()
            .any(|revocation| revocation.deployment == deployment && revocation.reaches(ranges))
    }

    /// Allocates a registration number, marks `client` staged, records the pending exposure, and
    /// returns the parameters needed to emit `Event::Register`.
    pub(super) fn begin(
        &mut self,
        client: ClientId,
        request: u64,
        exposing: Exposing,
    ) -> (u64, Vec<Exposed>, hlse::kv::Transport) {
        let number = self.next_registration;
        self.next_registration += 1;
        self.staged.insert(client);
        let Exposing {
            deployment,
            ranges,
            bytes,
            fabric,
            transport,
        } = exposing;
        self.pending.insert(
            number,
            Exposure {
                client,
                request,
                deployment,
                ranges: bytes,
                fabric,
            },
        );
        (number, ranges, transport)
    }

    /// Handles the Transfer Server's registration report for exposure `number`.
    pub(super) fn registered(
        &mut self,
        number: u64,
        metadata: &[u8],
        ranges: &[Registration],
        failure: Option<&str>,
    ) -> RegisteredOutcome {
        let revoked = self
            .revocations
            .iter()
            .any(|revocation| revocation.exposures.contains_key(&number));
        let Some(exposure) = self.pending.remove(&number) else {
            // The peer disconnected meanwhile: nobody reads what was registered for it.
            return if failure.is_none() {
                RegisteredOutcome::Deregister
            } else {
                self.exposure_ended(number, None);
                RegisteredOutcome::Done
            };
        };
        let (reply, deregister) = match failure {
            Some(message) => {
                // Nothing of it was registered: no revocation waits for it.
                self.exposure_ended(number, None);
                (
                    Response::Error {
                        kind: ErrorKind::Resource,
                        message: message.to_owned(),
                    },
                    false,
                )
            }
            None if revoked => (
                Response::Error {
                    kind: ErrorKind::Invalid,
                    message:
                        "an exposed range holds blocks of a lend whose borrow is being revoked"
                            .into(),
                },
                true,
            ),
            None => {
                // Each range's registration is the range alone, from its first byte.
                let regions = (ranges.len() == exposure.ranges.len()
                    && ranges
                        .iter()
                        .zip(&exposure.ranges)
                        .all(|(range, (_, start, end))| range.bytes == end - start))
                .then(|| {
                    ranges
                        .iter()
                        .zip(&exposure.fabric)
                        .map(|(range, fabric)| Registration {
                            fabric: *fabric,
                            ..range.clone()
                        })
                        .collect::<Vec<_>>()
                });
                match regions {
                    Some(regions) => {
                        self.live.insert(
                            number,
                            Live {
                                peer: exposure.client,
                                deployment: exposure.deployment.clone(),
                                ranges: exposure.ranges.clone(),
                                fabric: exposure.fabric.iter().any(Option::is_some),
                            },
                        );
                        (
                            Response::Exposed {
                                exposure: number,
                                metadata: metadata.to_vec(),
                                regions,
                            },
                            false,
                        )
                    }
                    None => (
                        Response::Error {
                            kind: ErrorKind::Resource,
                            message:
                                "the Transfer Server reported other ranges than the exposure's"
                                    .into(),
                        },
                        true,
                    ),
                }
            }
        };
        RegisteredOutcome::Reply {
            client: exposure.client,
            request: exposure.request,
            reply: Box::new(reply),
            deregister,
        }
    }

    /// Handles a peer's `Request::Unexpose` for `exposure`, returning whether to deregister it.
    pub(super) fn unexpose(&mut self, peer: ClientId, exposure: u64) -> bool {
        let mut deregister = false;
        if self
            .live
            .get(&exposure)
            .is_some_and(|live| live.peer == peer)
            && self.live.remove(&exposure).is_some()
        {
            deregister = true;
        }
        if self
            .dying
            .get(&exposure)
            .is_some_and(|(live, _)| live.peer == peer)
        {
            self.dying.remove(&exposure);
        }
        self.exposure_ended(exposure, Some(peer));
        deregister
    }

    /// Handles the Transfer Server's deregistration report for `number`.
    pub(super) fn deregistered(&mut self, number: u64) {
        self.exposure_ended(number, None);
    }

    /// Exposure `number` can no longer be read: its registrations are undone (`reader` `None`),
    /// which ends it for every revocation unless it handed a fabric handle out, or its reader
    /// `reader` ended it, which ends it for every revocation.
    fn exposure_ended(&mut self, number: u64, reader: Option<ClientId>) {
        for revocation in &mut self.revocations {
            let ended = revocation
                .exposures
                .get(&number)
                .is_some_and(|awaited| match reader {
                    Some(peer) => awaited.peer == peer,
                    None => !awaited.fabric,
                });
            if ended {
                revocation.exposures.remove(&number);
            }
        }
    }

    /// Records a borrow revocation across pending, live, and dying exposures plus matching
    /// `tasks`, returning the live exposure numbers to deregister.
    pub(super) fn revoke(
        &mut self,
        deployment: String,
        asked: Revoke,
        bytes: Vec<Bytes>,
        unplaced: bool,
        tasks: BTreeSet<u64>,
    ) -> Vec<u64> {
        let matches =
            |of: &str, ranges: &[Bytes]| reached(&deployment, &bytes, unplaced, of, ranges);
        let mut exposures = BTreeMap::new();
        let live: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, live)| matches(&live.deployment, &live.ranges))
            .map(|(&number, _)| number)
            .collect();
        for (&number, exposure) in &self.pending {
            if matches(&exposure.deployment, &exposure.ranges) {
                let fabric = exposure.fabric.iter().any(Option::is_some);
                exposures.insert(
                    number,
                    Awaited {
                        peer: exposure.client,
                        fabric,
                        process: None,
                    },
                );
            }
        }
        for (&number, (live, pid)) in &self.dying {
            if matches(&live.deployment, &live.ranges) {
                exposures.insert(
                    number,
                    Awaited {
                        peer: live.peer,
                        fabric: live.fabric,
                        process: Some(*pid),
                    },
                );
            }
        }
        let mut to_deregister = Vec::with_capacity(live.len());
        for number in live {
            if let Some(live) = self.live.remove(&number) {
                to_deregister.push(number);
                exposures.insert(
                    number,
                    Awaited {
                        peer: live.peer,
                        fabric: live.fabric,
                        process: None,
                    },
                );
            }
        }
        let (session, owner) = asked.lend();
        tracing::info!(
            deployment,
            session,
            owner = owner.0,
            exposures = exposures.len(),
            tasks = tasks.len(),
            "a borrow's connection closed: revoking what may still read its blocks"
        );
        self.revocations.push(Revocation {
            deployment,
            asked,
            bytes,
            unplaced,
            exposures,
            tasks,
        });
        to_deregister
    }

    /// Removes and returns every revocation that nothing waits on any more.
    pub(super) fn take_settled(&mut self) -> Vec<(String, Revoke)> {
        let (done, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.revocations)
            .into_iter()
            .partition(Revocation::done);
        self.revocations = waiting;
        done.into_iter()
            .map(|revocation| {
                let (session, owner) = revocation.asked.lend();
                tracing::info!(
                    deployment = revocation.deployment,
                    session,
                    owner = owner.0,
                    "a borrow's blocks are read no more: its lend's blocks are released"
                );
                (revocation.deployment, revocation.asked)
            })
            .collect()
    }

    /// Marks `task` ended across all pending revocations.
    pub(super) fn task_ended(&mut self, task: u64) {
        for revocation in &mut self.revocations {
            revocation.tasks.remove(&task);
        }
    }

    /// Cleans up exposures belonging to disconnected peer `id`, returning `(live_to_deregister,
    /// had_staging)`.
    pub(super) fn client_gone(&mut self, id: ClientId) -> (Vec<u64>, bool) {
        // A peer that left waits for no exposure, and reads none any more:
        // the registrations its exposures held go. A revocation that waits for one waits for
        // its deregistration still, since the peer's host may read it until then.
        self.pending.retain(|_, exposure| exposure.client != id);
        let ended: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, live)| live.peer == id)
            .map(|(number, _)| *number)
            .collect();
        for number in &ended {
            self.live.remove(number);
        }
        let had_staging = self.staged.remove(&id);
        (ended, had_staging)
    }

    /// Transitions all exposures of a disconnected Transfer Server `pid` to dying and returns the
    /// held client responses that must now fail as unavailable.
    pub(super) fn server_gone(&mut self, pid: u32) -> Vec<(ClientId, u64, Response)> {
        let mut refused = Vec::new();
        // Its agent ends with it: the exposures it held end once it exited, the regions it
        // was registering are refused, and the next one registers them when a peer asks
        // again. A revocation that waits for one of them waits for that exit.
        for (number, live) in std::mem::take(&mut self.live) {
            self.dying.insert(number, (live, pid));
        }
        self.staged.clear();
        for revocation in &mut self.revocations {
            for awaited in revocation.exposures.values_mut() {
                awaited.process.get_or_insert(pid);
            }
        }
        for (_, exposure) in std::mem::take(&mut self.pending) {
            refused.push((
                exposure.client,
                exposure.request,
                Response::Error {
                    kind: ErrorKind::Unavailable,
                    message: "the Transfer Server ended before it registered the ranges".into(),
                },
            ));
        }
        refused
    }

    /// Drops dying exposures and revocation waits belonging to exited Transfer Server processes
    /// and ended/lingering tasks; returns whether any revocation state changed.
    pub(super) fn settle_lost(
        &mut self,
        ended: &[u64],
        lingering: &[u64],
        exited: impl Fn(u32) -> bool,
    ) -> bool {
        self.dying.retain(|_, (_, pid)| !exited(*pid));
        let mut changed = !ended.is_empty() || !lingering.is_empty();
        for revocation in &mut self.revocations {
            for task in ended.iter().chain(lingering) {
                revocation.tasks.remove(task);
            }
            let before = revocation.exposures.len();
            revocation
                .exposures
                .retain(|_, awaited| awaited.fabric || !awaited.process.is_some_and(&exited));
            changed |= revocation.exposures.len() != before;
        }
        changed
    }

    /// Removes and returns live exposure numbers touching `allocation` so they are deregistered.
    pub(super) fn allocation_released(&mut self, allocation: &Allocation) -> Vec<u64> {
        let exposed: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, live)| live.ranges.iter().any(|(of, ..)| of == allocation))
            .map(|(&number, _)| number)
            .collect();
        for number in &exposed {
            self.live.remove(number);
        }
        exposed
    }
}
