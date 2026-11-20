//! The server's side of its Transfer Server, which copies bytes between the
//! storage the server holds.
//!
//! The server runs the Transfer Server ([`crate::transfer`]) as a child
//! process ([`Process`]) and starts it again when it ends. It says hello on the channel the
//! server made for it as [`Role::Transfer`](::storage::protocol::Role::Transfer), reports the
//! bandwidth of every link and its CUDA contexts' device storage
//! ([`Request::Measured`](::storage::protocol::Request::Measured)), and runs
//! the tasks heads and workers submit:
//!
//! 1. A client's [`Request::Submit`] names its spans by [`Region`]. The
//!    server checks that every region is storage of the client's deployment
//!    and every span lies within its region and writes no read-only tensor,
//!    resolves each region to an [`Allocation`] and a byte offset, and
//!    forwards the task as [`Event::Task`]. The first task that copies
//!    an allocation gives the Transfer Server its descriptor
//!    ([`Event::Allocation`]); a released allocation is taken back
//!    ([`Event::AllocationReleased`]) and unmapped once no task copies it.
//! 2. The Transfer Server reports each task's progress and end
//!    ([`Request::Copied`]), which the server relays to the submitter
//!    ([`Event::TaskProgress`], [`Event::TaskEnded`]).
//! 3. A cancellation, by task or by update, and a submitter whose connection
//!    closes cancel tasks ([`Event::Cancel`]); each still ends with its
//!    report, since bytes may be in flight until then.
//!
//! The server submits tasks of its own too: an epoch's weights moving
//! between its GPUs and host storage ([`crate::moves`]) copy whole storages,
//! and each task's end goes to its move rather than to a client.
//!
//! A span's source on another host ([`Region::Remote`]) is forwarded as
//! that host's region ([`Allocation::Remote`]), which this server cannot
//! check: the Transfer Server has that host's server expose it and READs
//! it. A span's destination on another host, of a source of this host, is
//! forwarded alike, and the Transfer Server WRITEs it (a handoff's push).
//! The other direction serves another host's Transfer Server, a
//! [`Role::Peer`]: its [`Request::Expose`](::storage::protocol::Request::Expose)
//! names regions of a deployment here, which the server checks as a
//! task's sources, gives the Transfer Server, and has it register with its
//! NIXL agent ([`Event::Register`]); the peer's request waits until the
//! Transfer Server reports the ranges and its agent's metadata
//! ([`Request::Registered`](::storage::protocol::Request::Registered)), which
//! respond to it ([`Response::Exposed`]). The exposure lives until the peer ends it
//! ([`Request::Unexpose`](::storage::protocol::Request::Unexpose)) or its
//! connection closes; the Transfer Server then lets its registrations go
//! ([`Event::Deregister`]), and the GPU contexts they held with them.
//!
//! When the Transfer Server's connection closes, the server ends its
//! process, and every task it held fails once that process has exited,
//! since it may copy until then: a task's end is produced only after the
//! task stopped touching its regions (`tools/verification/device-storage`,
//! S4). The update a task served then aborts, and the next Transfer Server
//! maps the allocations of new tasks again. An
//! exposure waiting for it is refused, and the next Transfer Server's agent
//! registers the regions afresh when a peer asks again. While none is
//! connected a submission or an exposure is refused
//! ([`ErrorKind::Unavailable`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use ::storage::protocol::{
    Access, Allocation, ContextBytes, ErrorKind, Event, FabricExport, FabricHandle, Link,
    LinkBandwidth, LinkEnd, Move, Priority, Region, Registration, Response, Role, Span,
    TaskListing, TaskStatus, TaskTotal, Throttle, TransferListing,
};

use crate::child::Process;
use crate::{Attachment, ClientId, Handling, Server, StorageId, invalid};

/// A task the Transfer Server runs, as the server keeps it.
pub(super) struct Task {
    /// Who learns of the task's progress and end.
    owner: Owner,
    deployment: String,
    /// The update a head's task serves; `None` for a task the server runs for itself (a pool's
    /// task, a move of an epoch's weights), which no head's cancellation by update names.
    update: Option<u64>,
    priority: Priority,
    /// The bytes of all its spans, and those copied so far.
    bytes: u64,
    copied: u64,
    cancelled: bool,
    /// The Transfer Server process that ran the task lost its connection: this process (0 when
    /// it had already been reaped) may still copy the task's spans until it exits, and the task
    /// ends, as failed, only once it has ([`Server::settle_lost_tasks`]).
    lost: Option<u32>,
}

/// Who submitted a task, and learns of its progress and end.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Owner {
    /// A head or a worker, which receives its events.
    Client(ClientId),
    /// Item `index` of the server's own weight move `number`.
    Move { number: u64, index: usize },
    /// The buffer pool task the server numbered `number`: a transfer
    /// between worker groups ([`crate::sessions`]).
    Pool { number: u64 },
}

/// The Transfer Server process, its connection and its tasks.
pub(super) struct Transfers {
    pub(super) process: Process,
    /// The connected Transfer Server's client.
    pub(super) client: Option<ClientId>,
    pub(super) tasks: BTreeMap<u64, Task>,
    next_task: u64,
    sessions: BTreeMap<u64, ClientId>,
    next_session: u64,
    /// The allocations the connected Transfer Server was given.
    given: BTreeSet<Allocation>,
    /// What it measured: every link of this host when it started, and the
    /// links from other hosts it timed since.
    links: Vec<LinkBandwidth>,
    contexts: Vec<ContextBytes>,
    /// Peers' exposures waiting for the Transfer Server's registrations, by
    /// the number of their [`Event::Register`].
    exposures: BTreeMap<u64, Exposure>,
    next_registration: u64,
    /// Exposures registered and not ended, by that number, with the peer
    /// that holds each.
    live: BTreeMap<u64, ClientId>,
    /// What each deployment's tasks copied since the server started, by
    /// priority (indexed by [`Priority::rank`]): the bytes of the tasks
    /// submitted, and the bytes copied of them as the Transfer Server
    /// reported its progress. An exec of the process passes them over, so an
    /// epoch change's head reads how much its update moved across execs.
    totals: BTreeMap<String, [Total; Priority::COUNT]>,
}

/// The bytes one deployment's tasks of one priority submitted and copied.
#[derive(Debug, Clone, Copy, Default)]
struct Total {
    bytes: u64,
    copied: u64,
}

impl Transfers {
    pub(super) fn new(process: Process) -> Self {
        Self {
            process,
            client: None,
            tasks: BTreeMap::new(),
            next_task: 1,
            sessions: BTreeMap::new(),
            next_session: 1,
            given: BTreeSet::new(),
            links: Vec::new(),
            contexts: Vec::new(),
            exposures: BTreeMap::new(),
            next_registration: 1,
            live: BTreeMap::new(),
            totals: BTreeMap::new(),
        }
    }

    /// What `deployment`'s tasks copied, by priority, highest first; the
    /// priorities it submitted no task of are left out.
    pub(super) fn totals(&self, deployment: &str) -> Vec<TaskTotal> {
        let Some(totals) = self.totals.get(deployment) else {
            return Vec::new();
        };
        Priority::ORDER
            .iter()
            .zip(totals)
            .filter(|(_, total)| total.bytes > 0)
            .map(|(&priority, total)| TaskTotal {
                priority,
                bytes: total.bytes,
                copied: total.copied,
            })
            .collect()
    }

    /// Every deployment's totals, as an exec of the process passes them over.
    pub(super) fn task_totals(&self) -> Vec<(String, Vec<TaskTotal>)> {
        self.totals
            .keys()
            .map(|deployment| (deployment.clone(), self.totals(deployment)))
            .collect()
    }

    /// Takes over the totals a predecessor passed on.
    pub(super) fn resume_totals(&mut self, handoff: Vec<(String, Vec<TaskTotal>)>) {
        for (deployment, totals) in handoff {
            let entry = self.totals.entry(deployment).or_default();
            for total in totals {
                entry[total.priority.rank()] = Total {
                    bytes: total.bytes,
                    copied: total.copied,
                };
            }
        }
    }

    /// Records task `task` and counts its bytes in its deployment's total.
    fn insert(&mut self, task: u64, entry: Task) {
        self.totals.entry(entry.deployment.clone()).or_default()[entry.priority.rank()].bytes +=
            entry.bytes;
        self.tasks.insert(task, entry);
    }
}

/// A peer's exposure the server responds to once its Transfer Server reported
/// the registrations: the peer's client and request, and its regions.
struct Exposure {
    client: ClientId,
    request: u64,
    regions: Vec<(usize, u64)>,
    fabric: Vec<Option<(FabricHandle, u64)>>,
}

impl Exposure {
    /// The fabric handle of a region at `base` in allocation `index`, as
    /// the reader imports it: the whole allocation, and the region's
    /// offset in it.
    fn fabric_at(&self, index: usize, base: u64) -> Option<FabricExport> {
        let (handle, bytes) = self.fabric.get(index).copied().flatten()?;
        Some(FabricExport {
            handle,
            bytes,
            offset: base,
        })
    }
}

/// One of the server's allocations as the Transfer Server maps it
/// ([`Event::Allocation`], the Transfer Server's own `Mapping` of it): the
/// allocation, the end of the link it lies at and its size.
struct Mapping {
    allocation: Allocation,
    end: LinkEnd,
    bytes: u64,
    /// The descriptor the Transfer Server needs, unless it is an
    /// allocation of another host.
    attachment: Option<Attachment>,
    /// Whether the Transfer Server maps it for writing.
    writable: bool,
}

impl Server {
    /// The deployment of a head's or a worker's role.
    fn deployment_of(role: &Role) -> Option<&str> {
        match role {
            Role::Head { deployment, .. } => Some(deployment),
            Role::Worker { scope, .. } => Some(&scope.deployment),
            _ => None,
        }
    }

    /// A head's or a worker's transfer request.
    pub(super) fn transfer_request(
        &mut self,
        id: ClientId,
        request: &::storage::protocol::Request,
        role: &Role,
    ) -> Result<Handling, (ErrorKind, String)> {
        use ::storage::protocol::Request;

        let deployment = Self::deployment_of(role)
            .ok_or_else(|| invalid("a transfer request comes from a head or a worker"))?
            .to_owned();
        // A worker reaches its deployment's storage only under the deployment's current claim.
        if let Role::Worker { scope, claim, .. } = role
            && !self.claimed_by(&scope.deployment, *claim)
        {
            let pid = self.clients.get(&id).map_or(0, |client| client.pid);
            return Err(crate::stale_claim(pid, scope));
        }
        match request {
            Request::Submit {
                spans,
                priority,
                update,
            } => {
                let owner = Owner::Client(id);
                let task = self.submit_for(owner, &deployment, spans, *priority, Some(*update))?;
                Ok(Handling::Response(Response::Submitted { task }, Vec::new()))
            }
            Request::OpenSession { gpus } => {
                let transfer = self.transfers.client.ok_or_else(unavailable)?;
                if gpus.iter().any(|gpu| {
                    !self
                        .transfers
                        .contexts
                        .iter()
                        .any(|context| context.gpu == *gpu)
                }) {
                    return Err(invalid("a transfer session requires local GPUs"));
                }
                let session = self.transfers.next_session;
                self.transfers.next_session += 1;
                self.transfers.sessions.insert(session, id);
                self.events.push((
                    transfer,
                    Event::Session {
                        session,
                        gpus: gpus.clone(),
                    },
                    Vec::new(),
                ));
                Ok(Handling::Response(
                    Response::SessionOpened { session },
                    Vec::new(),
                ))
            }
            Request::CloseSession { session } => {
                if self.transfers.sessions.get(session) != Some(&id) {
                    return Err(invalid("the connection owns no such transfer session"));
                }
                self.close_transfer(*session);
                Ok(Handling::Response(Response::SessionClosed, Vec::new()))
            }
            Request::Cancel { tasks, update } => {
                let selected: BTreeSet<u64> = tasks.iter().copied().collect();
                let cancelled = self.cancel_where(|task_id, task| {
                    task.deployment == deployment
                        && (selected.contains(&task_id)
                            || task.update.is_some() && task.update == *update)
                });
                Ok(Handling::Response(
                    Response::Cancelled { tasks: cancelled },
                    Vec::new(),
                ))
            }
            Request::Throttle { links, throttle } => {
                if !matches!(role, Role::Head { .. }) {
                    return Err(invalid("a head throttles links"));
                }
                self.throttle(&deployment, links, *throttle)?;
                Ok(Handling::Response(Response::Throttled, Vec::new()))
            }
            _ => Err(invalid("not a transfer request")),
        }
    }

    /// A report of the Transfer Server's.
    pub(super) fn transfer_report(
        &mut self,
        request: &::storage::protocol::Request,
    ) -> Result<Handling, (ErrorKind, String)> {
        use ::storage::protocol::Request;

        match request {
            Request::Measured { links, contexts } => {
                // A later report adds links from other hosts as copies
                // timed them; the latest measurement of a link stands.
                let known = &mut self.transfers.links;
                for measured in links {
                    match known.iter_mut().find(|entry| entry.link == measured.link) {
                        Some(entry) => entry.clone_from(measured),
                        None => known.push(measured.clone()),
                    }
                }
                let known = &mut self.transfers.contexts;
                for context in contexts {
                    tracing::info!(
                        gpu = %platform::DeviceUuid(context.gpu),
                        bytes = context.bytes,
                        "the Transfer Server's CUDA context"
                    );
                    match known.iter_mut().find(|entry| entry.gpu == context.gpu) {
                        Some(entry) => *entry = *context,
                        None => known.push(*context),
                    }
                }
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Copied {
                task,
                bytes,
                status,
            } => {
                self.copied(*task, *bytes, status.clone());
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Registered {
                request,
                metadata,
                ranges,
                failure,
            } => {
                self.registered(*request, metadata, ranges, failure.as_deref());
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            _ => Err(invalid("not a request of the Transfer Server")),
        }
    }

    /// A peer's [`Request::Expose`](::storage::protocol::Request::Expose) of
    /// `regions` of `deployment`: each is a retained tensor or a host
    /// region's part of the deployment, checked as a task's source is, and the Transfer
    /// Server is given each allocation it does not hold yet. The request
    /// then waits for the registrations ([`Server::begin_exposure`]).
    pub(super) fn expose(
        &mut self,
        deployment: &str,
        regions: &[Region],
        transport: scheduling::kv::Transport,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        if regions.is_empty() {
            return Err(invalid("an exposure names at least one region"));
        }

        let mut allocations: Vec<Allocation> = Vec::new();
        let mut index_by_alloc: HashMap<Allocation, usize> = HashMap::new();
        let mut placed = Vec::with_capacity(regions.len());
        let mut needed = BTreeMap::new();
        for region in regions {
            if !matches!(region, Region::Tensor { .. } | Region::Part { .. }) {
                return Err(invalid(
                    "a host exposes its own retained tensors and host regions' parts",
                ));
            }
            let (mapping, base) = self.resolve(deployment, region, false)?;
            let index = match index_by_alloc.get(&mapping.allocation) {
                Some(&index) => index,
                None => {
                    let index = allocations.len();
                    allocations.push(mapping.allocation.clone());
                    index_by_alloc.insert(mapping.allocation.clone(), index);
                    index
                }
            };
            placed.push((index, base));
            need(&mut needed, mapping);
        }
        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        // A storage's creator may have recorded its fabric handle, which a
        // reader of the same fabric prefers to a READ.
        let fabric = allocations
            .iter()
            .map(|allocation| match allocation {
                Allocation::Storage { storage } => self.storages.get(storage).and_then(|entry| {
                    entry
                        .record
                        .fabric
                        .map(|handle| (handle, entry.record.bytes))
                }),
                _ => None,
            })
            .collect();
        Ok(Handling::Exposing {
            allocations,
            regions: placed,
            fabric,
            transport,
        })
    }

    /// Have the Transfer Server register an exposure's allocations with its agent of
    /// `transport`, and hold the connection of `client`, the peer, until it reports them and
    /// `request` gets its response: requests get their responses in order. `allocations`,
    /// `regions` and `fabric` are the exposure as [`Server::expose`] resolved it: its
    /// allocations, each region's allocation and offset in it, and each allocation's fabric
    /// handle with its bytes.
    pub(super) fn begin_exposure(
        &mut self,
        client: ClientId,
        request: u64,
        allocations: Vec<Allocation>,
        regions: Vec<(usize, u64)>,
        fabric: Vec<Option<(FabricHandle, u64)>>,
        transport: scheduling::kv::Transport,
    ) {
        let Some(transfer_server) = self.transfers.client else {
            self.respond(client, request, error_reply(unavailable()), &[]);
            return;
        };
        if let Some(entry) = self.clients.get_mut(&client) {
            entry.held = true;
        }
        let number = self.transfers.next_registration;
        self.transfers.next_registration += 1;
        tracing::debug!(
            exposure = number,
            allocations = allocations.len(),
            "registering allocations for another host"
        );
        self.events.push((
            transfer_server,
            Event::Register {
                request: number,
                allocations,
                transport,
            },
            Vec::new(),
        ));
        self.transfers.exposures.insert(
            number,
            Exposure {
                client,
                request,
                regions,
                fabric,
            },
        );
    }

    /// The Transfer Server registered the allocations of exposure
    /// `number`, or failed to: the peer's request gets its response, and its
    /// connection's next requests are served.
    fn registered(
        &mut self,
        number: u64,
        metadata: &[u8],
        ranges: &[Registration],
        failure: Option<&str>,
    ) {
        tracing::debug!(
            exposure = number,
            failure,
            "the Transfer Server registered an exposure"
        );
        let Some(exposure) = self.transfers.exposures.remove(&number) else {
            // The peer disconnected meanwhile: nobody reads what was
            // registered for it.
            if failure.is_none() {
                self.deregister(number);
            }
            return;
        };
        let reply = match failure {
            Some(message) => error_reply((ErrorKind::Resource, message.to_owned())),
            None => {
                // Each region's range runs from its first byte to the end
                // of its allocation.
                let regions = exposure
                    .regions
                    .iter()
                    .map(|&(index, base)| {
                        let range = ranges.get(index).filter(|range| base <= range.bytes)?;
                        Some(Registration {
                            end: range.end.clone(),
                            key: range.key,
                            address: range.address + base,
                            bytes: range.bytes - base,
                            fabric: exposure.fabric_at(index, base),
                        })
                    })
                    .collect::<Option<Vec<_>>>();
                match regions {
                    Some(regions) => {
                        self.transfers.live.insert(number, exposure.client);
                        Response::Exposed {
                            exposure: number,
                            metadata: metadata.to_vec(),
                            regions,
                        }
                    }
                    None => {
                        self.deregister(number);
                        error_reply((
                            ErrorKind::Resource,
                            "the Transfer Server reported no range for an exposed region".into(),
                        ))
                    }
                }
            }
        };
        self.release_exposure(exposure, reply);
    }

    /// A peer's [`Request::Unexpose`](::storage::protocol::Request::Unexpose):
    /// its exposure `exposure` ends, unless it holds no such exposure.
    pub(super) fn unexpose(&mut self, peer: ClientId, exposure: u64) -> Handling {
        if self.transfers.live.get(&exposure) == Some(&peer) {
            self.transfers.live.remove(&exposure);
            self.deregister(exposure);
        }
        Handling::Response(Response::Unexposed, Vec::new())
    }

    /// Have the Transfer Server let the registrations of exposure `number`
    /// go.
    fn deregister(&mut self, number: u64) {
        if let Some(transfer_server) = self.transfers.client {
            self.events.push((
                transfer_server,
                Event::Deregister { request: number },
                Vec::new(),
            ));
        }
    }

    /// Respond to a peer's exposure with `reply` and serve its connection on.
    fn release_exposure(&mut self, exposure: Exposure, reply: Response) {
        self.respond(exposure.client, exposure.request, reply, &[]);
        if let Some(client) = self.clients.get_mut(&exposure.client) {
            client.held = false;
        }
        self.serve_queue(exposure.client);
    }

    /// Check and forward a transfer of `owner`'s; returns its task.
    pub(super) fn submit_for(
        &mut self,
        owner: Owner,
        deployment: &str,
        spans: &[Span],
        priority: Priority,
        update: Option<u64>,
    ) -> Result<u64, (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        if spans.is_empty() {
            return Err(invalid("a transfer copies at least one span"));
        }

        // Every span is checked before anything is given or forwarded, so
        // a refused task copies nothing.
        let mut moves = Vec::with_capacity(spans.len());
        let mut needed: BTreeMap<Allocation, Mapping> = BTreeMap::new();
        let mut bytes = 0_u64;
        for span in spans {
            if span.bytes == 0 || span.rows == 0 {
                return Err(invalid("a span copies at least one byte"));
            }
            // Rows at a pitch: each pitch holds a row, and every row lies
            // in the span's regions, which its extent from the first row's
            // start to the last row's end checks.
            if span.rows > 1
                && (span.source_pitch < span.bytes || span.destination_pitch < span.bytes)
            {
                return Err(invalid(
                    "a span's rows overlap: a pitch is shorter than a row",
                ));
            }
            let extent = |pitch: u64| {
                (span.rows - 1)
                    .checked_mul(pitch)
                    .and_then(|start| start.checked_add(span.bytes))
                    .ok_or_else(|| invalid("a span's rows overflow"))
            };
            let crossing = invalid(
                "a span copies to or from this host's storage, not between two other hosts",
            );
            // Another host's destination: that host checks it once the Transfer Server asks
            // it to expose the region, and the span's source is this host's.
            if let Region::Remote {
                endpoint,
                region,
                transport,
            } = &span.destination
            {
                if matches!(span.source, Region::Remote { .. }) {
                    return Err(crossing);
                }
                let (source, base) = self.resolve(deployment, &span.source, false)?;
                if matches!(source.allocation, Allocation::Fabric { .. }) {
                    return Err(crossing);
                }
                let source_offset = within(
                    &source,
                    base,
                    span.source_offset,
                    extent(span.source_pitch)?,
                    "source",
                )?;
                bytes = span
                    .bytes
                    .checked_mul(span.rows)
                    .and_then(|copied| bytes.checked_add(copied))
                    .ok_or_else(|| invalid("the spans' bytes overflow"))?;
                moves.push(Move {
                    source: source.allocation.clone(),
                    source_offset,
                    destination: remote(deployment, endpoint, region, *transport)?,
                    destination_offset: span.destination_offset,
                    bytes: span.bytes,
                    rows: span.rows,
                    source_pitch: span.source_pitch,
                    destination_pitch: span.destination_pitch,
                });
                need(&mut needed, source);
                continue;
            }
            let (destination, base) = self.resolve(deployment, &span.destination, true)?;
            let destination_offset = within(
                &destination,
                base,
                span.destination_offset,
                extent(span.destination_pitch)?,
                "destination",
            )?;
            let (source, source_offset) = match &span.source {
                // Another host's region: that host checks it, and the span
                // against it, once the Transfer Server asks it to expose
                // the region.
                Region::Remote {
                    endpoint,
                    region,
                    transport,
                } => {
                    if matches!(destination.allocation, Allocation::Fabric { .. }) {
                        return Err(crossing);
                    }
                    let source = remote(deployment, endpoint, region, *transport)?;
                    (source, span.source_offset)
                }
                region => {
                    let (source, base) = self.resolve(deployment, region, false)?;
                    if matches!(source.allocation, Allocation::Fabric { .. })
                        && matches!(destination.allocation, Allocation::Fabric { .. })
                    {
                        return Err(crossing);
                    }
                    let offset = within(
                        &source,
                        base,
                        span.source_offset,
                        extent(span.source_pitch)?,
                        "source",
                    )?;
                    let allocation = source.allocation.clone();
                    need(&mut needed, source);
                    (allocation, offset)
                }
            };
            bytes = span
                .bytes
                .checked_mul(span.rows)
                .and_then(|copied| bytes.checked_add(copied))
                .ok_or_else(|| invalid("the spans' bytes overflow"))?;
            moves.push(Move {
                source,
                source_offset,
                destination: destination.allocation.clone(),
                destination_offset,
                bytes: span.bytes,
                rows: span.rows,
                source_pitch: span.source_pitch,
                destination_pitch: span.destination_pitch,
            });
            need(&mut needed, destination);
        }

        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        let task = Task {
            owner,
            deployment: deployment.to_owned(),
            update,
            priority,
            bytes,
            copied: 0,
            cancelled: false,
            lost: None,
        };
        Ok(self.forward_task(transfer_server, task, moves))
    }

    /// Have the Transfer Server copy the whole of storage `source` into
    /// storage `target`, `bytes` of each, for item `index` of the weight
    /// move `number` of `deployment` ([`crate::moves`]), which learns of its
    /// end ([`Server::moved`]). Weight moves wait for no promotion.
    pub(super) fn copy_storage(
        &mut self,
        deployment: &str,
        (source, target): (StorageId, StorageId),
        bytes: u64,
        (number, index): (u64, usize),
    ) -> Result<(), (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        let (Some(from), Some(to)) = (self.storages.get(&source), self.storages.get(&target))
        else {
            return Err(invalid("a moved storage was released"));
        };
        let mapping = |storage: StorageId, record: &::storage::protocol::StorageRecord| Mapping {
            allocation: Allocation::Storage { storage },
            end: LinkEnd::from(record.location),
            bytes: record.bytes,
            attachment: Some(Attachment::Storage(storage)),
            writable: false,
        };
        let from = mapping(source, &from.record);
        let to = Mapping {
            writable: true,
            ..mapping(target, &to.record)
        };
        // One row of the whole storage; its pitches are unused.
        let moves = vec![Move {
            source: from.allocation.clone(),
            source_offset: 0,
            destination: to.allocation.clone(),
            destination_offset: 0,
            bytes,
            rows: 1,
            source_pitch: bytes,
            destination_pitch: bytes,
        }];
        self.give(transfer_server, from.allocation.clone(), &from);
        self.give(transfer_server, to.allocation.clone(), &to);

        let task = Task {
            owner: Owner::Move { number, index },
            deployment: deployment.to_owned(),
            update: None,
            priority: Priority::Background,
            bytes,
            copied: 0,
            cancelled: false,
            lost: None,
        };
        self.forward_task(transfer_server, task, moves);
        Ok(())
    }

    /// Numbers `task`, keeps it, and hands its moves to the Transfer Server, whose client is
    /// `transfer_server`, once the request being handled gets its response. Returns its number.
    fn forward_task(&mut self, transfer_server: ClientId, task: Task, moves: Vec<Move>) -> u64 {
        let number = self.transfers.next_task;
        self.transfers.next_task += 1;
        let priority = task.priority;
        tracing::info!(
            task = number,
            spans = moves.len(),
            bytes = task.bytes,
            ?priority,
            "forwarding a transfer task"
        );
        self.transfers.insert(number, task);
        self.events.push((
            transfer_server,
            Event::Task {
                task: number,
                priority,
                moves,
            },
            Vec::new(),
        ));
        number
    }

    /// Give the Transfer Server `allocation` with its descriptor, unless it
    /// has it already.
    fn give(&mut self, transfer_server: ClientId, allocation: Allocation, mapping: &Mapping) {
        if !self.transfers.given.insert(allocation.clone()) {
            return;
        }
        let Some(attachment) = mapping.attachment else {
            return;
        };
        self.events.push((
            transfer_server,
            Event::Allocation {
                allocation,
                end: mapping.end.clone(),
                bytes: mapping.bytes,
                writable: mapping.writable,
            },
            vec![attachment],
        ));
    }

    /// The allocation `region` names, for the caller's `deployment`, with the
    /// offset of the region's first byte in it; a `destination` is written,
    /// so it is no read-only tensor.
    fn resolve(
        &self,
        deployment: &str,
        region: &Region,
        destination: bool,
    ) -> Result<(Mapping, u64), (ErrorKind, String)> {
        match region {
            Region::Tensor { key, at } => {
                // The copy at `at`, or the key's only copy.
                let copies: Vec<_> = self
                    .copies_of(key, at.as_slice())
                    .into_iter()
                    .filter_map(|id| self.tensors.get(&id))
                    .filter(|tensor| {
                        tensor
                            .retainers
                            .iter()
                            .any(|retainer| retainer.scope.deployment == deployment)
                    })
                    .collect();
                let tensor = match copies.as_slice() {
                    [tensor] => *tensor,
                    [] => {
                        return Err(invalid(&format!(
                            "{key:?} is no retained tensor of {deployment}"
                        )));
                    }
                    _ => {
                        return Err(invalid(&format!(
                            "{key:?} has a copy at several locations; a region names one"
                        )));
                    }
                };
                if destination && tensor.access == Access::ReadOnly {
                    return Err(invalid(&format!(
                        "{} is read-only and is not written",
                        tensor.name
                    )));
                }
                let storage = self
                    .storages
                    .get(&tensor.storage)
                    .ok_or_else(|| invalid(&format!("{} has no storage", tensor.name)))?;
                let end = LinkEnd::from(storage.record.location);
                let mapping = Mapping {
                    allocation: Allocation::Storage {
                        storage: tensor.storage,
                    },
                    end,
                    bytes: storage.record.bytes,
                    attachment: Some(Attachment::Storage(tensor.storage)),
                    writable: self.writable(tensor.storage),
                };
                Ok((mapping, tensor.offset))
            }
            Region::Part { region, rank } => {
                let (storage, bytes) = self.part_storage(deployment, region, *rank).ok_or_else(
                    || {
                        invalid(&format!(
                            "rank {rank} holds no part of a host region {region} of {deployment}"
                        ))
                    },
                )?;
                let mapping = Mapping {
                    allocation: Allocation::Storage { storage },
                    end: LinkEnd::Host,
                    bytes,
                    attachment: Some(Attachment::Storage(storage)),
                    writable: true,
                };
                Ok((mapping, 0))
            }
            Region::Fabric {
                handle,
                gpu,
                bytes,
                offset,
            } => {
                let mapping = Mapping {
                    allocation: Allocation::Fabric {
                        handle: *handle,
                        gpu: *gpu,
                        bytes: *bytes,
                    },
                    end: LinkEnd::Device { gpu: *gpu },
                    bytes: *bytes,
                    attachment: None,
                    writable: destination,
                };
                Ok((mapping, *offset))
            }
            Region::Remote { .. } => Err(invalid(if destination {
                "another host's destination is WRITTEN from storage of this host"
            } else {
                "another host exposes its own retained tensors and host regions' parts"
            })),
        }
    }

    /// Whether the Transfer Server maps `storage` for writing: it holds an
    /// exclusive tensor. Read-only tensors are immutable, so a storage of
    /// read-only tensors alone is mapped read-only.
    fn writable(&self, storage: StorageId) -> bool {
        self.storages
            .get(&storage)
            .is_some_and(|entry| entry.exclusive_tensors > 0)
    }

    /// Cancel every task `selected` picks that is not cancelled yet;
    /// returns how many.
    fn cancel_where(&mut self, selected: impl Fn(u64, &Task) -> bool) -> u64 {
        let mut cancelled = 0;
        for (&id, task) in &mut self.transfers.tasks {
            if task.cancelled || !selected(id, task) {
                continue;
            }
            task.cancelled = true;
            cancelled += 1;
            if let Some(transfer_server) = self.transfers.client {
                self.events
                    .push((transfer_server, Event::Cancel { task: id }, Vec::new()));
            }
        }
        cancelled
    }

    /// Cancels the Transfer Server's task of the buffer pool task `number`.
    pub(super) fn cancel_pool_transfer(&mut self, number: u64) {
        self.cancel_where(|_, task| task.owner == Owner::Pool { number });
    }

    /// See [`Request::Throttle`](::storage::protocol::Request::Throttle).
    /// Without links, a halving names the tasks of `deployment`, whose links
    /// the Transfer Server knows.
    fn throttle(
        &mut self,
        deployment: &str,
        links: &[Link],
        throttle: Throttle,
    ) -> Result<(), (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        let tasks = if links.is_empty() && throttle == Throttle::Halve {
            self.transfers
                .tasks
                .iter()
                .filter(|(_, task)| task.deployment == deployment)
                .map(|(&id, _)| id)
                .collect()
        } else {
            Vec::new()
        };
        self.events.push((
            transfer_server,
            Event::Throttle {
                links: links.to_vec(),
                throttle,
                tasks,
            },
            Vec::new(),
        ));
        Ok(())
    }

    /// The Transfer Server reported task `task`.
    fn copied(&mut self, task: u64, bytes: u64, end: Option<TaskStatus>) {
        let Some(entry) = self.transfers.tasks.get_mut(&task) else {
            return;
        };
        // Each report states the task's bytes copied so far: its total
        // grows by what the task copied since its previous report.
        let grown = bytes.saturating_sub(entry.copied);
        entry.copied = bytes;
        let owner = entry.owner;
        if let Some(totals) = self.transfers.totals.get_mut(&entry.deployment) {
            totals[entry.priority.rank()].copied += grown;
        }
        if end.is_some() {
            self.transfers.tasks.remove(&task);
        }
        let finished = end.is_some();
        match (owner, end) {
            (Owner::Client(client), Some(status)) => {
                let ended = Event::TaskEnded {
                    task,
                    bytes,
                    status,
                };
                self.events.push((client, ended, Vec::new()));
            }
            (Owner::Client(client), None) => {
                self.events
                    .push((client, Event::TaskProgress { task, bytes }, Vec::new()));
            }
            (Owner::Move { number, index }, Some(end)) => self.moved(number, index, &end),
            (Owner::Pool { number }, Some(end)) => {
                // A buffer pool's task responds to its request complete or failed alone: the reason
                // of a failure is the server's record.
                if let TaskStatus::Failed { failure, message } = &end {
                    tracing::warn!(task, ?failure, %message, "a buffer pool's transfer task failed");
                }
                self.end_pool_task(number, end == TaskStatus::Complete);
            }
            (Owner::Move { .. } | Owner::Pool { .. }, None) => {}
        }
        if finished {
            self.traced(|_| serde_json::json!({ "kind": "task_end", "task": task }));
        }
    }

    fn close_transfer(&mut self, session: u64) {
        self.transfers.sessions.remove(&session);
        if let Some(transfer) = self.transfers.client {
            self.events.push((
                transfer,
                Event::Session {
                    session,
                    gpus: Vec::new(),
                },
                Vec::new(),
            ));
        }
    }

    /// A client's connection closed: the tasks it submitted are cancelled,
    /// since nobody waits for them any more.
    pub(super) fn transfer_client_gone(&mut self, id: ClientId) {
        let sessions: Vec<_> = self
            .transfers
            .sessions
            .iter()
            .filter(|(_, owner)| **owner == id)
            .map(|(&session, _)| session)
            .collect();
        for session in sessions {
            self.close_transfer(session);
        }
        // A peer that left waits for no exposure, and reads none any more:
        // the registrations its exposures held go.
        self.transfers
            .exposures
            .retain(|_, exposure| exposure.client != id);
        let ended: Vec<u64> = self
            .transfers
            .live
            .iter()
            .filter(|(_, peer)| **peer == id)
            .map(|(number, _)| *number)
            .collect();
        for number in ended {
            self.transfers.live.remove(&number);
            self.deregister(number);
        }
        let cancelled = self.cancel_where(|_, task| task.owner == Owner::Client(id));
        if cancelled > 0 {
            tracing::info!(
                tasks = cancelled,
                "cancelled the transfers of a client that disconnected"
            );
        }
    }

    /// The Transfer Server's connection closed: its process is ended, every
    /// task it held fails once the process has exited ([`Self::settle_lost_tasks`]),
    /// and the next one is given the allocations of new tasks afresh.
    pub(super) fn transfer_server_gone(&mut self) {
        tracing::warn!("the Transfer Server disconnected");
        self.transfers.client = None;
        self.transfers.given.clear();
        self.transfers.links.clear();
        self.transfers.contexts.clear();
        self.transfers.sessions.clear();
        // The process may still copy until it has exited: it is ended, and its tasks end
        // once it has, so no submitter reads a destination or reuses a source a copy of
        // theirs still touches.
        let pid = self.transfers.process.pid().unwrap_or(0);
        self.transfers.process.kill();
        for entry in self.transfers.tasks.values_mut() {
            entry.lost = Some(pid);
        }
        // The device storage it was creating for a move is never reported.
        self.moves_lost_allocations();
        // Its agent ended with it: the exposures it held end, the regions it
        // was registering are refused, and the next one registers them when
        // a peer asks again.
        self.transfers.live.clear();
        for (_, exposure) in std::mem::take(&mut self.transfers.exposures) {
            let reply = error_reply((
                ErrorKind::Unavailable,
                "the Transfer Server ended before it registered the regions".into(),
            ));
            self.release_exposure(exposure, reply);
        }
    }

    /// The tasks as the server's trace states them ([`crate::trace`]): each one's owner (a
    /// client, or the server's own buffer pool task or weight move), its priority as the model
    /// orders them (a larger one first), whether it is cancelled, and whether its Transfer
    /// Server lost its connection.
    pub(super) fn trace_tasks(&self) -> serde_json::Value {
        let tasks: BTreeMap<String, serde_json::Value> = self
            .transfers
            .tasks
            .iter()
            .map(|(id, task)| {
                let owner = match task.owner {
                    Owner::Client(client) => crate::trace::client(client),
                    Owner::Move { .. } => "move".to_owned(),
                    Owner::Pool { .. } => "pool".to_owned(),
                };
                let value = serde_json::json!({
                    "owner": owner,
                    "priority": 4 - task.priority.rank(),
                    "cancelled": task.cancelled,
                    "lost": task.lost.is_some(),
                });
                (id.to_string(), value)
            })
            .collect();
        serde_json::json!(tasks)
    }

    /// Ends, as failed, every task whose Transfer Server lost its connection
    /// and has since exited: no copy of it is in flight any more. Each ends as
    /// its owner learns of an end: a client by its event, a weight move by its
    /// item, a buffer pool's task by its part.
    pub(super) fn settle_lost_tasks(&mut self) {
        let running = self.transfers.process.pid();
        let ended: Vec<u64> = self
            .transfers
            .tasks
            .iter()
            .filter(|(_, entry)| entry.lost.is_some_and(|pid| running != Some(pid)))
            .map(|(&task, _)| task)
            .collect();
        let failed = TaskStatus::Failed {
            failure: ::storage::protocol::TaskFailure::Ended,
            message: "the Transfer Server ended".into(),
        };
        for task in ended {
            let Some(entry) = self.transfers.tasks.remove(&task) else {
                continue;
            };
            match entry.owner {
                Owner::Client(client) => {
                    self.events.push((
                        client,
                        Event::TaskEnded {
                            task,
                            bytes: entry.copied,
                            status: failed.clone(),
                        },
                        Vec::new(),
                    ));
                }
                Owner::Move { number, index } => self.moved(number, index, &failed),
                Owner::Pool { number } => self.end_pool_task(number, false),
            }
        }
    }

    /// The server released `allocation`: the Transfer Server, if it was
    /// given it, unmaps it once no task copies it.
    pub(super) fn allocation_released(&mut self, allocation: Allocation) {
        if !self.transfers.given.remove(&allocation) {
            return;
        }
        if let Some(transfer_server) = self.transfers.client {
            self.events.push((
                transfer_server,
                Event::AllocationReleased { allocation },
                Vec::new(),
            ));
        }
    }

    /// The device storage the connected Transfer Server's CUDA context takes
    /// on each GPU while it holds one, as it measured it; it reserves the
    /// context itself while it holds it.
    pub(super) fn transfer_contexts(&self) -> Vec<([u8; 16], u64)> {
        self.transfers
            .contexts
            .iter()
            .map(|context| (context.gpu, context.bytes))
            .collect()
    }

    /// The bandwidth of copies from host storage to `gpu` the connected
    /// Transfer Server measured, in bytes per second.
    pub(super) fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        let link = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Device { gpu },
        };
        self.transfers
            .links
            .iter()
            .find(|measured| measured.link == link)
            .map(|measured| measured.bytes_per_second)
    }

    /// The Transfer Server in a listing, while it is connected.
    pub(super) fn listed_transfer(&self) -> Option<TransferListing> {
        let client = self.clients.get(&self.transfers.client?)?;
        Some(TransferListing {
            pid: client.pid,
            links: self.transfers.links.clone(),
            contexts: self.transfers.contexts.clone(),
            tasks: self
                .transfers
                .tasks
                .iter()
                .map(|(&task, entry)| TaskListing {
                    task,
                    deployment: entry.deployment.clone(),
                    update: entry.update,
                    priority: entry.priority,
                    bytes: entry.bytes,
                    copied: entry.copied,
                    cancelled: entry.cancelled,
                })
                .collect(),
        })
    }
}

/// The offset in `mapping`'s allocation of a span's `offset` in a region
/// whose first byte lies at `base` there, once the span's `bytes` from there
/// lie within the allocation.
fn within(
    mapping: &Mapping,
    base: u64,
    offset: u64,
    bytes: u64,
    side: &str,
) -> Result<u64, (ErrorKind, String)> {
    let start = base.checked_add(offset);
    match start.and_then(|start| start.checked_add(bytes).map(|end| (start, end))) {
        Some((start, end)) if end <= mapping.bytes => Ok(start),
        _ => Err(invalid(&format!(
            "a span's {side} of {bytes} bytes at offset {offset} reaches past its region's {} \
             bytes from offset {base}",
            mapping.bytes
        ))),
    }
}

/// Note that the Transfer Server needs `mapping`'s descriptor, mapped for
/// writing when any span writes it.
fn need(needed: &mut BTreeMap<Allocation, Mapping>, mapping: Mapping) {
    if mapping.attachment.is_some() {
        needed
            .entry(mapping.allocation.clone())
            .and_modify(|known| known.writable |= mapping.writable)
            .or_insert(mapping);
    }
}

/// The allocation of `region`, of `deployment`, at the Storage Server of
/// another host listening at `endpoint`: a retained tensor or a host
/// region's part there, which that host checks once the Transfer Server asks it to expose
/// the region.
fn remote(
    deployment: &str,
    endpoint: &str,
    region: &Region,
    transport: scheduling::kv::Transport,
) -> Result<Allocation, (ErrorKind, String)> {
    if !matches!(region, Region::Tensor { .. } | Region::Part { .. }) {
        return Err(invalid(
            "another host's region is one of its retained tensors or host regions' parts",
        ));
    }
    if endpoint.is_empty() {
        return Err(invalid(
            "another host's region names the endpoint of its Storage Server",
        ));
    }
    Ok(Allocation::Remote {
        endpoint: endpoint.to_owned(),
        deployment: deployment.to_owned(),
        region: Box::new(region.clone()),
        transport,
    })
}

fn error_reply((kind, message): (ErrorKind, String)) -> Response {
    Response::Error { kind, message }
}

pub(super) fn unavailable() -> (ErrorKind, String) {
    (
        ErrorKind::Unavailable,
        "no Transfer Server is connected".into(),
    )
}
