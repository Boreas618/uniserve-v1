//! RDMA exposure registrations, peer staging, and borrow revocations tracked for the
//! Transfer Server ([`super::transfers::Transfers`]).

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{
    Allocation, ErrorKind, FabricExport, PeerReader, Registration, Response,
};

use super::succession::{EmptyWitness, MustBeEmpty};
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
/// Server registers ([`crate::server::Server::begin_exposure`]) and the server responds to once
/// registrations arrive.
pub(in crate::server) struct Exposure {
    pub(super) client: ClientId,
    pub(super) request: u64,
    pub(super) deployment: String,
    pub(super) ranges: Vec<Bytes>,
    pub(super) fabric: Vec<Option<FabricExport>>,
    pub(super) reader: Option<PeerReader>,
}

/// An exposure registered and not ended: its reader, its deployment, the bytes of its ranges,
/// whether it handed a fabric handle out, its reader lineage (if supplied), and whether it is a
/// fabric-only exposure that registered no RDMA staging in the Transfer Server.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct Live {
    peer: ClientId,
    deployment: String,
    ranges: Vec<Bytes>,
    fabric: bool,
    reader: Option<PeerReader>,
    #[serde(default)]
    fabric_only: bool,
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

/// An exposure a revocation waits for: its reader connection, optional Transfer Server lineage,
/// whether it handed a fabric handle out, whether the original peer TCP connection already closed,
/// and, once the local Transfer Server that registered it lost its connection, that process.
struct Awaited {
    peer: ClientId,
    reader: Option<PeerReader>,
    fabric: bool,
    peer_disconnected: bool,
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

/// Persistent RDMA exposure state serialized whole-struct across live switchover.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct ExposuresState {
    next_registration: u64,
    /// Exposures registered and not ended, by registration number.
    live: BTreeMap<u64, Live>,
    /// Peer connections whose exposures the Transfer Server placed in their staging since it
    /// connected: each one's staging is released when its connection closes.
    staged: BTreeSet<ClientId>,
}

impl Default for ExposuresState {
    fn default() -> Self {
        Self {
            next_registration: 1,
            live: BTreeMap::new(),
            staged: BTreeSet::new(),
        }
    }
}

/// Transient in-flight exposure work that must be empty at a switchover boundary (`MustBeEmpty`).
#[derive(Default)]
pub(in crate::server) struct ExposuresInFlight {
    /// Peers' exposures waiting for the Transfer Server's registrations, by `Event::Register` id.
    pending: BTreeMap<u64, Exposure>,
    /// Exposures of a Transfer Server that lost its connection, with its PID.
    dying: BTreeMap<u64, (Live, u32)>,
    /// Revocations of borrows whose connections closed, until nothing reads their blocks.
    revocations: Vec<Revocation>,
}

impl MustBeEmpty for ExposuresInFlight {
    fn is_empty(&self) -> bool {
        let Self {
            pending,
            dying,
            revocations,
        } = self;
        pending.is_empty() && dying.is_empty() && revocations.is_empty()
    }
}

/// All RDMA exposure registrations, peer staging, and borrow revocations.
pub(super) struct Exposures {
    persistent: ExposuresState,
    in_flight: ExposuresInFlight,
}

impl Exposures {
    pub(super) fn new() -> Self {
        Self {
            persistent: ExposuresState::default(),
            in_flight: ExposuresInFlight::default(),
        }
    }

    /// Restores [`Exposures`] from a whole-struct [`ExposuresState`] boundary snapshot.
    pub(super) fn restore(persistent: ExposuresState) -> Self {
        Self {
            persistent,
            in_flight: ExposuresInFlight::default(),
        }
    }

    /// Proves that all in-flight exposure registrations, dying exposures, and revocations are
    /// empty at a switchover boundary.
    pub(super) fn prove_empty(&self) -> Option<EmptyWitness<ExposuresInFlight>> {
        self.in_flight.prove_empty()
    }

    /// Snapshots persistent exposure state once [`ExposuresInFlight`] is proved empty.
    pub(super) fn checkpoint_state(
        &self,
        _empty: &EmptyWitness<ExposuresInFlight>,
    ) -> ExposuresState {
        let Self {
            persistent,
            in_flight: _,
        } = self;
        persistent.clone()
    }

    /// Returns `(exposure_id, allocations)` for every currently live staged exposure so `Transfers`
    /// can re-derive `exposure_gpus` accurately on restore. Fabric-only exposures never register
    /// staging or pin a GPU context in the Transfer Server and are excluded.
    pub(super) fn live_allocations(&self) -> Vec<(u64, Vec<Allocation>)> {
        self.persistent
            .live
            .iter()
            .filter(|(_, live)| !live.fabric_only)
            .map(|(&number, live)| {
                let allocations = live
                    .ranges
                    .iter()
                    .map(|(alloc, ..)| alloc.clone())
                    .collect();
                (number, allocations)
            })
            .collect()
    }

    /// The bytes the exposures of the peer connection `peer` take of its staging: those the
    /// Transfer Server places and those live (excluding fabric-only exposures, which allocate zero
    /// staging bytes).
    pub(super) fn staged_bytes(&self, peer: ClientId) -> u64 {
        let length =
            |ranges: &[Bytes]| -> u64 { ranges.iter().map(|(_, start, end)| end - start).sum() };
        let placing = self
            .in_flight
            .pending
            .values()
            .filter(|exposure| exposure.client == peer)
            .map(|exposure| length(&exposure.ranges));
        let live = self
            .persistent
            .live
            .values()
            .filter(|live| live.peer == peer && !live.fabric_only)
            .map(|live| length(&live.ranges));
        placing.chain(live).sum()
    }

    /// Whether a revocation of `deployment` holds a byte of `ranges`: a new reader of the
    /// lent blocks is refused while their borrow is revoked.
    pub(super) fn revoking(&self, deployment: &str, ranges: &[Bytes]) -> bool {
        self.in_flight
            .revocations
            .iter()
            .any(|revocation| revocation.deployment == deployment && revocation.reaches(ranges))
    }

    /// Allocates a registration number, marks `exposure.client` staged, and records the pending
    /// exposure.
    pub(super) fn begin(&mut self, exposure: Exposure) -> u64 {
        let number = self.persistent.next_registration;
        self.persistent.next_registration += 1;
        self.persistent.staged.insert(exposure.client);
        self.in_flight.pending.insert(number, exposure);
        number
    }

    /// Records a fabric-only live exposure synchronously without touching the Transfer Server's
    /// RDMA staging, returning the immediate [`Response::Exposed`] reply with empty `metadata`.
    pub(super) fn expose_fabric_only(
        &mut self,
        exposure: Exposure,
        regions: Vec<Registration>,
    ) -> Response {
        let number = self.persistent.next_registration;
        self.persistent.next_registration += 1;
        self.persistent.live.insert(
            number,
            Live {
                peer: exposure.client,
                deployment: exposure.deployment,
                ranges: exposure.ranges,
                fabric: true,
                reader: exposure.reader,
                fabric_only: true,
            },
        );
        Response::Exposed {
            exposure: number,
            metadata: Vec::new(),
            regions,
        }
    }

    /// Records that a proven peer Transfer Server of `deployment` is now running at
    /// `reader.generation`: any revoked exposure from an older generation of the same
    /// `reader.server` is provably stopped because a Storage Server never spawns generation `G+1`
    /// until generation `G` has exited and been reaped via kernel `pidfd`. Returns whether any
    /// revocation entry was settled.
    pub(super) fn note_reader_generation(&mut self, deployment: &str, reader: PeerReader) -> bool {
        let mut changed = false;
        for revocation in &mut self.in_flight.revocations {
            if revocation.deployment != deployment {
                continue;
            }
            let before = revocation.exposures.len();
            revocation.exposures.retain(|_, awaited| {
                !awaited.reader.is_some_and(|old| {
                    old.server == reader.server && old.generation < reader.generation
                })
            });
            changed |= revocation.exposures.len() != before;
        }
        changed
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
            .in_flight
            .revocations
            .iter()
            .any(|revocation| revocation.exposures.contains_key(&number));
        let Some(exposure) = self.in_flight.pending.remove(&number) else {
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
                        self.persistent.live.insert(
                            number,
                            Live {
                                peer: exposure.client,
                                deployment: exposure.deployment.clone(),
                                ranges: exposure.ranges.clone(),
                                fabric: exposure.fabric.iter().any(Option::is_some),
                                reader: exposure.reader,
                                fabric_only: false,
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
    pub(super) fn unexpose(
        &mut self,
        peer: ClientId,
        deployment: &str,
        exposure: u64,
        reader: Option<PeerReader>,
    ) -> bool {
        if let Some(reader) = reader {
            self.note_reader_generation(deployment, reader);
        }
        let mut deregister = false;
        if self
            .persistent
            .live
            .get(&exposure)
            .is_some_and(|live| live.peer == peer)
            && let Some(live) = self.persistent.live.remove(&exposure)
        {
            deregister = !live.fabric_only;
        }
        if self
            .in_flight
            .dying
            .get(&exposure)
            .is_some_and(|(live, _)| live.peer == peer)
        {
            self.in_flight.dying.remove(&exposure);
        }
        self.exposure_ended(exposure, Some((peer, deployment, reader)));
        deregister
    }

    /// Handles the Transfer Server's deregistration report for `number`.
    pub(super) fn deregistered(&mut self, number: u64) {
        self.exposure_ended(number, None);
    }

    /// Exposure `number` can no longer be read: its registrations are undone (`reader` `None`),
    /// which ends it for every revocation unless it handed a fabric handle out, or an
    /// authenticated peer of `deployment` explicitly ended it via `Request::Unexpose` (matching
    /// either the original peer connection, the same `PeerReader` lineage across reconnect, or an
    /// already-disconnected peer connection whose Transfer Server reconnected to finish cleanup).
    fn exposure_ended(
        &mut self,
        number: u64,
        reader: Option<(ClientId, &str, Option<PeerReader>)>,
    ) {
        for revocation in &mut self.in_flight.revocations {
            let ended = revocation
                .exposures
                .get(&number)
                .is_some_and(|awaited| match reader {
                    Some((peer, deployment, peer_reader)) => {
                        revocation.deployment == deployment
                            && (awaited.peer == peer
                                || (awaited.reader.is_some() && awaited.reader == peer_reader)
                                || awaited.peer_disconnected)
                    }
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
            .persistent
            .live
            .iter()
            .filter(|(_, live)| matches(&live.deployment, &live.ranges))
            .map(|(&number, _)| number)
            .collect();
        for (&number, exposure) in &self.in_flight.pending {
            if matches(&exposure.deployment, &exposure.ranges) {
                // Pending exposures have never sent `Response::Exposed`, so no fabric handle has
                // been handed out to the peer: deregistering (or registration failure) proves no
                // remote reader can ever import it (`fabric: false`).
                exposures.insert(
                    number,
                    Awaited {
                        peer: exposure.client,
                        reader: exposure.reader,
                        fabric: false,
                        peer_disconnected: false,
                        process: None,
                    },
                );
            }
        }
        for (&number, (live, pid)) in &self.in_flight.dying {
            if matches(&live.deployment, &live.ranges) {
                exposures.insert(
                    number,
                    Awaited {
                        peer: live.peer,
                        reader: live.reader,
                        fabric: live.fabric,
                        peer_disconnected: false,
                        process: Some(*pid),
                    },
                );
            }
        }
        let mut to_deregister = Vec::with_capacity(live.len());
        for number in live {
            if let Some(live) = self.persistent.live.remove(&number) {
                if !live.fabric_only {
                    to_deregister.push(number);
                }
                exposures.insert(
                    number,
                    Awaited {
                        peer: live.peer,
                        reader: live.reader,
                        fabric: live.fabric,
                        peer_disconnected: false,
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
        self.in_flight.revocations.push(Revocation {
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
        let (done, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight.revocations)
            .into_iter()
            .partition(Revocation::done);
        self.in_flight.revocations = waiting;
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
        for revocation in &mut self.in_flight.revocations {
            revocation.tasks.remove(&task);
        }
    }

    /// Cleans up exposures belonging to disconnected peer `id`, returning `(live_to_deregister,
    /// had_staging)`.
    pub(super) fn client_gone(&mut self, id: ClientId) -> (Vec<u64>, bool) {
        // A peer that left waits for no exposure, and reads none any more:
        // the registrations its exposures held go. A revocation that waits for one waits for
        // its deregistration (or explicit reconnected `Unexpose` / generation advance for fabric
        // handles), since the peer's host may still read it until then.
        self.in_flight
            .pending
            .retain(|_, exposure| exposure.client != id);
        for revocation in &mut self.in_flight.revocations {
            for awaited in revocation.exposures.values_mut() {
                if awaited.peer == id {
                    awaited.peer_disconnected = true;
                }
            }
        }
        let ended: Vec<u64> = self
            .persistent
            .live
            .iter()
            .filter(|(_, live)| live.peer == id)
            .map(|(number, _)| *number)
            .collect();
        let mut to_deregister = Vec::with_capacity(ended.len());
        for number in ended {
            if let Some(live) = self.persistent.live.remove(&number)
                && !live.fabric_only
            {
                to_deregister.push(number);
            }
        }
        let had_staging = self.persistent.staged.remove(&id);
        (to_deregister, had_staging)
    }

    /// Transitions all exposures of a disconnected Transfer Server `pid` to dying and returns the
    /// held client responses that must now fail as unavailable.
    pub(super) fn server_gone(&mut self, pid: u32) -> Vec<(ClientId, u64, Response)> {
        let mut refused = Vec::new();
        // Its agent ends with it: the exposures it held end once it exited, the regions it
        // was registering are refused, and the next one registers them when a peer asks
        // again. A revocation that waits for one of them waits for that exit.
        for (number, live) in std::mem::take(&mut self.persistent.live) {
            self.in_flight.dying.insert(number, (live, pid));
        }
        self.persistent.staged.clear();
        for revocation in &mut self.in_flight.revocations {
            for awaited in revocation.exposures.values_mut() {
                awaited.process.get_or_insert(pid);
            }
        }
        for (_, exposure) in std::mem::take(&mut self.in_flight.pending) {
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
        self.in_flight.dying.retain(|_, (_, pid)| !exited(*pid));
        let mut changed = !ended.is_empty() || !lingering.is_empty();
        for revocation in &mut self.in_flight.revocations {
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

    /// Removes live exposures touching `allocation` and returns the staged exposure numbers to
    /// deregister in the Transfer Server.
    pub(super) fn allocation_released(&mut self, allocation: &Allocation) -> Vec<u64> {
        let exposed: Vec<u64> = self
            .persistent
            .live
            .iter()
            .filter(|(_, live)| live.ranges.iter().any(|(of, ..)| of == allocation))
            .map(|(&number, _)| number)
            .collect();
        let mut to_deregister = Vec::with_capacity(exposed.len());
        for number in exposed {
            if let Some(live) = self.persistent.live.remove(&number)
                && !live.fabric_only
            {
                to_deregister.push(number);
            }
        }
        to_deregister
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::storage::protocol::FabricHandle;
    use ::storage::runtime::{
        Class, Context, Group, GroupId, Medium, Open, OwnerId, Region, Request as PoolRequest,
        RequestId, VERSIONS,
    };

    fn dummy_range() -> Vec<Bytes> {
        vec![(Allocation::Storage { storage: 1 }, 0, 4096)]
    }

    /// Produces a genuine [`Revoke`] token from a real [`crate::buffer_pool::BufferPool`] borrow
    /// whose peer disconnected.
    fn real_revoke() -> Revoke {
        let mut pool = crate::buffer_pool::BufferPool::new((u64::MAX, u64::MAX));
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    space: "kv".into(),
                    name: "kv".into(),
                    tier: Medium::Device,
                    unit_bytes: 64,
                    part_bytes: 64,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: "gpu".into(),
                },
                Region {
                    space: "rows".into(),
                    name: "rows".into(),
                    tier: Medium::Device,
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 2,
                    limit: 3,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(64, 64)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "gpu".into(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        use crate::buffer_pool::{Input as PoolInput, Output as PoolOutput};
        use hlse_core::Machine;

        let client = 1;
        Machine::take(&mut pool, PoolInput::Admit { client, open });
        assert!(matches!(
            pool.next_response(),
            Some(PoolOutput::Admitted(Ok(_)))
        ));
        let queue = (client, 0);
        Machine::take(
            &mut pool,
            PoolInput::Request {
                queue,
                id: RequestId(1),
                request: PoolRequest::Attach {
                    owner: OwnerId(7),
                    group: GroupId(0),
                },
                budget: usize::MAX,
            },
        );
        Machine::take(
            &mut pool,
            PoolInput::Request {
                queue,
                id: RequestId(2),
                request: PoolRequest::Lend {
                    owner: OwnerId(7),
                    lease: 1_000_000,
                    after: Vec::new(),
                },
                budget: usize::MAX,
            },
        );
        Machine::take(
            &mut pool,
            PoolInput::Borrow {
                peer: 10,
                client,
                owner: OwnerId(7),
            },
        );
        assert!(matches!(
            pool.next_response(),
            Some(PoolOutput::Borrowed(Some(_)))
        ));
        Machine::take(&mut pool, PoolInput::BorrowerGone { peer: 10 });
        let mut asked = Vec::new();
        while let Some(output) = pool.next_response() {
            if let PoolOutput::Revoke(revoke) = output {
                asked.push(revoke);
            }
        }
        assert_eq!(asked.len(), 1);
        asked.remove(0)
    }

    fn reg() -> Registration {
        Registration {
            key: 1,
            address: 0x1000,
            bytes: 4096,
            end: ::storage::protocol::LinkEnd::Host,
            fabric: None,
        }
    }

    /// A pending fabric exposure never sent `Response::Exposed`, so revoking it and failing or
    /// deregistering it settles the revocation instead of hanging forever.
    #[test]
    fn revoked_pending_fabric_exposure_settles_on_deregister() {
        let mut exposures = Exposures::new();
        let num = exposures.begin(Exposure {
            client: 10,
            request: 1,
            deployment: "dep".into(),
            ranges: dummy_range(),
            fabric: vec![Some(FabricExport {
                handle: FabricHandle([1; 64]),
                bytes: 4096,
                offset: 0,
            })],
            reader: None,
        });
        let to_deregister = exposures.revoke(
            "dep".into(),
            real_revoke(),
            dummy_range(),
            false,
            BTreeSet::new(),
        );
        assert!(to_deregister.is_empty());
        assert!(exposures.take_settled().is_empty());

        let outcome = exposures.registered(num, b"meta", &[reg()], None);
        assert!(matches!(
            outcome,
            RegisteredOutcome::Reply {
                deregister: true,
                ..
            }
        ));
        exposures.deregistered(num);
        assert_eq!(exposures.take_settled().len(), 1);
        assert!(exposures.prove_empty().is_some());
    }

    /// A live fabric exposure whose peer disconnects and reconnects on a new TCP connection settles
    /// when that peer delivers `Request::Unexpose` carrying its `PeerReader` lineage.
    #[test]
    fn revoked_fabric_exposure_settles_on_reconnected_unexpose() {
        let mut exposures = Exposures::new();
        let reader = PeerReader {
            server: [0xAB; 16],
            generation: 3,
        };
        let num = exposures.begin(Exposure {
            client: 10,
            request: 1,
            deployment: "dep".into(),
            ranges: dummy_range(),
            fabric: vec![Some(FabricExport {
                handle: FabricHandle([2; 64]),
                bytes: 4096,
                offset: 0,
            })],
            reader: Some(reader),
        });
        assert!(matches!(
            exposures.registered(num, b"meta", &[reg()], None),
            RegisteredOutcome::Reply {
                deregister: false,
                ..
            }
        ));
        let to_deregister = exposures.revoke(
            "dep".into(),
            real_revoke(),
            dummy_range(),
            false,
            BTreeSet::new(),
        );
        assert_eq!(to_deregister, vec![num]);
        // Deregistering local staging alone must not settle a fabric exposure while a peer may
        // still access the exposed fabric memory.
        exposures.deregistered(num);
        assert!(exposures.take_settled().is_empty());

        // Original TCP connection disconnects; revocation still waits.
        let _ = exposures.client_gone(10);
        assert!(exposures.take_settled().is_empty());

        // Same peer reconnects as a brand-new `ClientId(99)` and delivers `Unexpose`.
        assert!(!exposures.unexpose(99, "dep", num, Some(reader)));
        assert_eq!(exposures.take_settled().len(), 1);
        assert!(exposures.prove_empty().is_some());
    }

    /// When a remote Transfer Server crashes and restarts (advancing `PeerReader::generation`),
    /// any revoked fabric exposure held by the dead generation settles on the next `Expose` or
    /// `Unexpose` from the new generation (never for an unrelated server or deployment).
    #[test]
    fn revoked_fabric_exposure_settles_when_reader_generation_advances() {
        let mut exposures = Exposures::new();
        let old_reader = PeerReader {
            server: [0xCD; 16],
            generation: 1,
        };
        let num = exposures.begin(Exposure {
            client: 10,
            request: 1,
            deployment: "dep".into(),
            ranges: dummy_range(),
            fabric: vec![Some(FabricExport {
                handle: FabricHandle([3; 64]),
                bytes: 4096,
                offset: 0,
            })],
            reader: Some(old_reader),
        });
        let _ = exposures.registered(num, b"meta", &[reg()], None);
        let _ = exposures.revoke(
            "dep".into(),
            real_revoke(),
            dummy_range(),
            false,
            BTreeSet::new(),
        );
        exposures.deregistered(num);

        // Unrelated server or same generation must not settle.
        assert!(!exposures.note_reader_generation(
            "dep",
            PeerReader {
                server: [0xEE; 16],
                generation: 9,
            }
        ));
        assert!(!exposures.note_reader_generation("dep", old_reader));
        assert!(exposures.take_settled().is_empty());

        // Generation 2 from the same server proves generation 1 exited via kernel pidfd.
        assert!(exposures.note_reader_generation(
            "dep",
            PeerReader {
                server: [0xCD; 16],
                generation: 2,
            }
        ));
        assert_eq!(exposures.take_settled().len(), 1);
        assert!(exposures.prove_empty().is_some());
    }

    /// A fabric-only exposure occupies zero staging bytes, does not appear in `live_allocations()`
    /// (which tracks Transfer Server GPU context pins), sends no `Event::Deregister` on `Unexpose`,
    /// `revoke`, `client_gone`, or `allocation_released`, and still participates in borrow
    /// revocations until explicit `Unexpose` or `PeerReader::generation` advance.
    #[test]
    fn fabric_only_exposure_skips_deregister_while_preserving_revocation_safety() {
        let mut exposures = Exposures::new();
        let reader = PeerReader {
            server: [0xEF; 16],
            generation: 4,
        };
        let fabric = FabricExport {
            handle: FabricHandle([9; 64]),
            bytes: 4096,
            offset: 0,
        };
        let region = Registration {
            end: ::storage::protocol::LinkEnd::Device { gpu: [1; 16] },
            key: 0,
            address: 0,
            bytes: 4096,
            fabric: Some(fabric),
        };
        let reply = exposures.expose_fabric_only(
            Exposure {
                client: 20,
                request: 1,
                deployment: "dep".into(),
                ranges: dummy_range(),
                fabric: vec![Some(fabric)],
                reader: Some(reader),
            },
            vec![region.clone()],
        );
        let Response::Exposed {
            exposure: num,
            metadata,
            regions,
        } = reply
        else {
            panic!("expected Response::Exposed");
        };
        assert!(metadata.is_empty());
        assert_eq!(regions, vec![region]);
        assert_eq!(exposures.staged_bytes(20), 0);
        assert!(exposures.live_allocations().is_empty());

        // Revocation must NOT ask the Transfer Server to deregister a fabric-only exposure,
        // yet MUST wait for explicit `Unexpose` before settling the borrow.
        let to_deregister = exposures.revoke(
            "dep".into(),
            real_revoke(),
            dummy_range(),
            false,
            BTreeSet::new(),
        );
        assert!(to_deregister.is_empty());
        assert!(exposures.take_settled().is_empty());

        assert!(!exposures.unexpose(20, "dep", num, Some(reader)));
        assert_eq!(exposures.take_settled().len(), 1);
        assert!(exposures.prove_empty().is_some());

        // `client_gone` and `allocation_released` also emit no `Deregister` for fabric-only
        // exposures, and `had_staging` stays false.
        let _ = exposures.expose_fabric_only(
            Exposure {
                client: 21,
                request: 2,
                deployment: "dep".into(),
                ranges: dummy_range(),
                fabric: vec![Some(fabric)],
                reader: None,
            },
            vec![reg()],
        );
        let (gone_dereg, had_staging) = exposures.client_gone(21);
        assert!(gone_dereg.is_empty());
        assert!(!had_staging);

        let _ = exposures.expose_fabric_only(
            Exposure {
                client: 22,
                request: 3,
                deployment: "dep".into(),
                ranges: dummy_range(),
                fabric: vec![Some(fabric)],
                reader: None,
            },
            vec![reg()],
        );
        assert!(
            exposures
                .allocation_released(&Allocation::Storage { storage: 1 })
                .is_empty()
        );
        assert!(exposures.prove_empty().is_some());
    }

    /// Snapshots serialized before `Live::fabric_only` existed deserialize with
    /// `fabric_only == false` so live switchover continues deregistering staged exposures.
    #[test]
    fn legacy_exposures_state_without_fabric_only_restores_as_staged() {
        let legacy_json = serde_json::json!({
            "next_registration": 2,
            "live": {
                "1": {
                    "peer": 7,
                    "deployment": "dep",
                    "ranges": [[{"storage": {"storage": 1}}, 0, 4096]],
                    "fabric": false,
                    "reader": null
                }
            },
            "staged": [7]
        });
        let state: ExposuresState = serde_json::from_value(legacy_json).unwrap();
        let mut exposures = Exposures::restore(state);
        assert_eq!(exposures.staged_bytes(7), 4096);
        assert_eq!(exposures.live_allocations().len(), 1);
        assert!(exposures.unexpose(7, "dep", 1, None));
    }
}
