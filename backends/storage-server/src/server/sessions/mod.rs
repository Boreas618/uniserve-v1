//! The server's side of the buffer pools: the sessions of engine epochs.
//!
//! The pools and their queue pairs live on a thread of their own
//! ([`polling`]); the main loop responds to what travels on the socket and runs
//! the pools' tasks on its children.
//!
//! - **Sessions.** An engine's main process, a head of its epoch, opens the
//!   epoch's session ([`Request::Open`]) and gets one queue pair per
//!   scheduler. It opens it only on the host and under its deployment's
//!   current claim, whose token it states in its hello as its workers do,
//!   for an epoch the claim holds; the session is then the opening
//!   connection's, and only that connection grants, withdraws, places remote
//!   ranks of and closes it. The session speaks the server's version of the interface
//!   (`storage::runtime::VERSIONS`), whose window its `Open` states; the pool
//!   refuses any other. The engine closes it ([`Request::Close`]) once its
//!   workers stopped.
//!   When its connection closes first, the session closes only once the
//!   engine's processes have exited and no GPU lists them (A7), the
//!   evidence a shoot-down gathers, never on the connection's close alone:
//!   the processes are the main process and every worker of the epoch the
//!   server knows.
//! - **Where units lie.** A rank states where its part of a device region's
//!   units lies ([`Request::Place`]); the head states it for a rank of
//!   another host, whose tensors that host's Storage Server retains
//!   ([`Request::PlaceRemote`]). A part is named by the rank's index in its
//!   worker group: the ranks of one index, in every group and replica of a
//!   deployment, hold the same share of every unit, so a task matches the
//!   ranks of two memories by it. A host region is one memfd per part,
//!   which the server creates on the host's huge pages when it has them and
//!   admits with the host's storage part by part, as each rank of this host
//!   takes its part ([`Request::HostPart`]): a region whose ranks lie on
//!   several hosts holds on each host only that host's parts, so `Open`
//!   admits nothing of it. A rank of another host has its part on its own
//!   host, which the head's [`Request::PlaceRemote`] for that rank names.
//!   The part of one index on each host is a
//!   host part of its own, which holds the host copies written there: a
//!   rank states the host its part lies on as it would a memory, and the
//!   head states it for a rank of another host, and a task reaches a host
//!   part only where such a place states it. With them a task's runs turn
//!   into the Transfer Server's spans and the connector's pages.
//!
//!   A part is mapped writable by every process that takes it: each rank of
//!   its index, in every epoch that names the region, stores the blocks the
//!   pool hands it device to host into its part and loads them back through
//!   one registration of the whole part with its device, and the Transfer
//!   Server and the connector fill and drain it. A unit that holds a
//!   published block's host copy is therefore writable by each of those
//!   processes as far as memory protection goes; what keeps it unwritten is
//!   the pool's accounting, which hands a rank a unit to store into only
//!   while the unit's block is that rank's private block. Protection does not
//!   reach finer than a registration: a device's copies write a registered
//!   range whatever the process's own mapping allows, so making published
//!   units read-only takes a registration per unit (a unit is one group's page,
//!   no multiple of the huge page the part may lie on) whose protection
//!   follows its block's state in every process that maps the part, on
//!   devices that register host memory read-only at all (GB200 does not), or
//!   stores that only the server's Transfer Server writes. Neither exists. The
//!   whole storages that hold published content alone, the host copies of an
//!   epoch's weights, are sealed read-only ([`super::moves`]).
//! - **Segments.** The head grants a device region's memory space each
//!   segment the engine's ranks created ([`Request::Grant`]), and withdraws
//!   one before they release it ([`Request::Withdraw`]); `Open`'s response
//!   states each region's segment table.
//! - **Tasks.** A transfer between worker groups goes to the Transfer
//!   Server as one task of spans, field by field and rank by rank, from each
//!   rank of the memory the content is in to the rank of the same index of
//!   the target memory; a region no rank placed (slot rows, product
//!   buffers) is memory of the ranks' own processes, whose copies move no
//!   bytes. A crossing (`Replicate`) is such a task too, from the run its
//!   block's writer wrote in one main process's product buffer to the
//!   block's run in another's. The spans into a rank of another host run on
//!   that host's Transfer Server, and a source on another host is read from
//!   there ([`hosts`]). A prefetch from the remote store and a put to it go
//!   to the connector as the pages of each part of the host region, a block
//!   of `n` units being `n` pages under keys derived from its key
//!   ([`unit_key`]): a prefetch's into the host parts it fills, a put's from
//!   a host part of each index that holds the copy; the pages of a part on
//!   another host go to that host's connector ([`Request::Pages`]). A task
//!   that cannot reach every part of a unit moves none of it. A child's
//!   report ends the task; a child's loss ends its tasks as failed once its
//!   process has exited, so an end is reported only when nothing touches
//!   the blocks any more (A5). A part on another host ends with that host's
//!   report alone: a part whose helper's connection failed is lost, as is a
//!   part whose Transfer Server, here or there, did not see its copies with
//!   another host end (`TaskStatus::Lost`). A lost part fails its task in
//!   the pool at once, and the task, quarantined once no other part can
//!   report, keeps its blocks held for as long as this process serves, and
//!   across its execs.

mod arena;
mod handoff;
mod hosts;
mod imports;
mod polling;
use polling::Notice;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use storage::ServerSettings;
use storage::protocol::{
    BufferPoolListing, ErrorKind, Holding, Key, PageShape, Region, Response, RetainedWeights,
    Segment, Span, UnitLayout, UnitRun,
};
use storage::runtime::{Medium, Open, RequestId};

use super::peers::Secrets;
use super::{Handling, StorageId, invalid, resource};
use crate::ClientId;
use crate::buffer_pool::{ClientId as PoolSession, NamedPage, NamedRun, QueueId, Revoke};
use hosts::Here;
use polling::HostPart;

#[cfg(doc)]
use storage::protocol::Request;

/// The tokens a block brought from the remote store holds: the store keeps
/// no count, and it keeps whole blocks.
const BLOCK_TOKENS: u16 = 64;

/// A task of a pool: the session's queue pair and the request that started it.
pub(super) type PoolTask = (QueueId, RequestId);

/// Where a rank states the units of a device region lie: its deployment, the
/// region, the device memory and the part (the rank's index in its group).
type Place = (String, String, String, u32);

/// A session: its deployment and its epoch.
pub(super) type Session = (String, u64);

/// An engine's session: its deployment, its epoch and the launch generation of the engine that
/// opened it. An epoch has a session per engine of it on the host: the serving engine's, its
/// standby's, a lost engine's beside its relaunch's.
pub(super) type Engine = (String, u64, u64);

/// The pages of a part of a host region a connector task moves, with the
/// copy of the pool's task each page is of.
type Pages = (Vec<(Key, u32)>, Vec<usize>);

/// A host region a session stated: the limit of its numbering, its bytes of
/// a unit, summed over the parts, and the bytes of one part.
type HostRegion = (u32, u64, u64);

/// Where a part of a host region lies: its index, the endpoint of its host's
/// Storage Server (none for this host) and its bytes of a unit.
type PartHost = (u32, Option<String>, u64);

/// Where the parts of a host region lie ([`Sessions::part_hosts`]): how many
/// parts a unit has, and each part known.
type PartHosts = (u32, Vec<PartHost>);

/// An opaque pending notice taken from the buffer pool's thread for [`Sessions::prepare_notice`].
pub(super) struct Pending(Notice);

/// Opaque remote transfer spans carried back into [`Sessions::finish_transfer_start`].
pub(super) struct RemoteTransfers(Vec<(String, Vec<(Span, Here)>)>);

/// One local connector pool's pages and copy indices for a buffer pool task.
pub(super) type LocalPages = (u64, Vec<(Key, u32)>, Vec<usize>);

/// Local child-process work a buffer pool notice asks the server's main loop to execute.
pub(super) enum Dispatch {
    CancelTransfer(u64),
    Pages {
        number: u64,
        upload: bool,
        local: Vec<LocalPages>,
    },
    Transfer {
        session: Session,
        number: u64,
        local: Option<Vec<Span>>,
        remote: RemoteTransfers,
    },
    /// The parts of a retired host region, each as its storage and the pool number the connector
    /// maps it under: the main loop releases them ([`Sessions::fit_host_tiers`]).
    Release(Vec<(StorageId, u64)>),
    /// A helper thread finished reading another host's retained weights and manifests for a
    /// waiting local worker ([`storage::protocol::Request::PeerWeights`]).
    PeerWeights {
        client: ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
    },
}

/// The server's sessions and what it keeps for the buffer pools.
pub(crate) struct Sessions {
    thread: polling::Thread,
    /// The open sessions by engine, each with the client of the engine's
    /// main process that opened it, while it is connected, and its number in
    /// the pool.
    open: BTreeMap<Engine, (ClientId, PoolSession)>,
    /// The sessions whose opener's connection closed, each with its number in the pool: each
    /// closes once the server's follow of the engine's processes ends, when all of them have
    /// exited and no GPU lists them ([`Self::close_engine`]).
    gone: BTreeMap<Engine, PoolSession>,
    /// The host regions the sessions stated, by deployment and name.
    hosts: BTreeMap<(String, String), HostRegion>,
    /// The bytes of one rank's part of a unit of every region the sessions stated, by deployment
    /// and name: how the pool's pages of a region are counted in the units its ranks place
    /// ([`Self::units`]).
    part_bytes: BTreeMap<(String, String), u64>,
    /// The parts of the host regions, by deployment, region and part (the
    /// index in their groups of the ranks that share it).
    parts: BTreeMap<(String, String, u32), Part>,
    /// The host regions each engine's session names, by engine, while it is open or waits for
    /// its engine's processes: a host region one of them names is in use.
    host_names: BTreeMap<Engine, Vec<String>>,
    /// The host regions no session names, by deployment and name, in the order they came to be
    /// unnamed, oldest first: each keeps its parts and its cached copies, which a later session
    /// of the same layout finds, until the host tiers outgrow their share of the host's memory
    /// and it retires ([`Self::fit_host_tiers`]). A region a session names again leaves it.
    unnamed: Vec<(String, String)>,
    /// The host regions asked to retire whose blocks were still held, by deployment and name:
    /// their parts are released once the pool reports them retired
    /// ([`Notice::HostRegionRetired`]), and stay if a session names them again first.
    retiring: BTreeSet<(String, String)>,
    /// The pool number the connector maps the next part under. It passes
    /// every part's: a successor numbers its parts above those it takes
    /// over, and its connector, which starts afresh, maps them anew.
    next_pool: u64,
    /// Where the units of the device regions lie, by deployment, region,
    /// device memory and part, as each rank stated it: the endpoint of the
    /// Storage Server of its host when it is another host, at which its runs'
    /// tensors are retained, the runs, and for a KV region how the rank lays
    /// its part of a unit out.
    places: BTreeMap<Place, handoff::Rank>,
    /// The parts of each engine's ranks of other hosts, each with the
    /// endpoint of its host's Storage Server, as the head of the engine's
    /// session stated where those ranks' units lie
    /// ([`Request::PlaceRemote`]): a rank's part of a host region lies on its
    /// own host. They are the engine's, as its ranks are, and go with its
    /// session: another engine of the epoch (its standby) has ranks of its
    /// own.
    remote: BTreeMap<Engine, BTreeSet<(u32, String)>>,
    /// The pools' tasks that run on a child, by the number the server gave
    /// each.
    running: BTreeMap<u64, Running>,
    next: u64,
    /// The tasks of a child whose connection closed, with the child's
    /// process: each ends once that process has exited.
    lost: Vec<(u32, u64)>,
    /// The parts of the pools' tasks this host's Transfer Server reported lost
    /// (`TaskStatus::Lost`: a copy with another host it did not see end), each with that
    /// process: the part ends, as failed, once the process has exited, which ends every copy
    /// it posted, and is never heard of otherwise.
    lost_here: Vec<(u32, u64)>,
    /// The pools' tasks, by deployment, whose every part that did not end is lost
    /// ([`Sessions::parts_lost`]): no end of theirs is heard any more, so they never end
    /// here, and the pool keeps their blocks. Each keeps what holds the borrow of its import's
    /// lend of another host ([`Running::release`]). A restart in place passes them on with the
    /// pools.
    quarantined: BTreeMap<(String, PoolTask), Option<mpsc::Sender<()>>>,
    /// The epochs on trial whose update was rolled back while a session of
    /// theirs was open: the pool rolls each back once its last session
    /// closes.
    rolled: BTreeSet<(String, u64)>,
    /// The epochs a claim retired while a session of theirs was open or waited for its engine's
    /// processes: the segments of each that no storage backs leave the pool's tables once its
    /// last session closes ([`Self::retire_segments`]).
    retired: BTreeSet<(String, u64)>,
    /// The version of the buffer pool's runtime interface each session agreed on when it
    /// opened, by its number in the pool, while it is open or waits for its engine's processes:
    /// its queue pair's records are of that version, and a restart's successor must speak it.
    versions: BTreeMap<PoolSession, u32>,
    /// How long a transfer between worker groups may take. A helper that
    /// runs one on another host cancels it after that long too, and then
    /// goes on waiting for its end.
    transfer_deadline: Duration,
    /// The transports this host's Transfer Server crosses hosts by in a handoff, the first
    /// preferred (`storage_config.handoff_transports`): what every session is told it opens with,
    /// and the only ones an import crosses hosts by.
    transports: Vec<evoserve::kv::Transport>,
    /// The deployments' peer secrets, which the server's admission checks, and which every
    /// helper that talks to another host proves there ([`super::peers`]).
    secrets: Secrets,
}

/// One rank's part of a host region: the storage that holds it, its bytes
/// of a unit, and the pool number the connector maps it under.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Part {
    storage: StorageId,
    bytes: u64,
    pool: u64,
}

/// A pool's task that runs on a child or on another host: its session and
/// the pool's task; the keys of its copies in their order, each with
/// whether every page of it moved so far; and its parts that have not
/// reported, the connector's tasks or the transfers here and on other
/// hosts, with whether every part that reported ended well.
struct Running {
    session: Session,
    task: PoolTask,
    keys: Vec<(Key, bool)>,
    waiting: usize,
    /// Of the parts `waiting`, those lost on another host, whose end is never heard.
    lost: usize,
    ok: bool,
    /// The task was told to stop: what it has not started, it does not.
    stopped: bool,
    /// What stops its transfers on other hosts' Transfer Servers.
    cancels: Vec<hosts::Stop>,
    /// For an import from a lend of another host: what has the helper return the lend once
    /// dropped ([`imports`]).
    release: Option<mpsc::Sender<()>>,
    /// For an import from a lend of this host, the lender's session and owner, whose lend
    /// ends with the task.
    lend: Option<(PoolSession, storage::runtime::OwnerId)>,
    /// For an import, when each of its stages ended, which its logs state.
    import: Option<imports::ImportClock>,
}

impl Running {
    fn new(session: Session, task: PoolTask, keys: Vec<(Key, bool)>) -> Self {
        Self {
            session,
            task,
            keys,
            waiting: 0,
            lost: 0,
            ok: true,
            stopped: false,
            cancels: Vec::new(),
            release: None,
            lend: None,
            import: None,
        }
    }
}

/// What the sessions are as an exec of the process passes them on: the
/// pools' image in this build's newest format ([`crate::buffer_pool::FORMATS`],
/// which the next image checks before it reads the state), the number of
/// queue pairs, whose descriptors travel apart, and what the main loop keeps,
/// with the version of the runtime interface each session agreed on. No task
/// runs then.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct SessionsHandoff {
    #[serde(with = "serde_bytes")]
    image: Vec<u8>,
    /// The queue pairs, whose descriptors travel apart,
    /// [`storage::QueueDescriptors::COUNT`] per queue pair.
    pub(crate) queues: usize,
    /// The open sessions. A session whose opener's connection closed is not among them: an
    /// exec waits until every such session closed, since the server's follow of its engine's
    /// processes does not cross it.
    open: Vec<(Engine, (ClientId, PoolSession))>,
    hosts: Vec<((String, String), HostRegion)>,
    #[serde(default)]
    part_bytes: Vec<((String, String), u64)>,
    parts: Vec<((String, String, u32), Part)>,
    places: Vec<(Place, handoff::Rank)>,
    remote: Vec<(Engine, BTreeSet<(u32, String)>)>,
    next: u64,
    rolled: Vec<(String, u64)>,
    #[serde(default)]
    retired: Vec<(String, u64)>,
    versions: Vec<(PoolSession, u32)>,
    /// The quarantined tasks, each by its deployment, its queue pair and its request's number.
    #[serde(default)]
    quarantined: Vec<(String, QueueId, u64)>,
    /// The deployments' peer secrets.
    #[serde(default)]
    secrets: Vec<(String, storage::protocol::PeerSecret)>,
    /// The host regions each open session names.
    #[serde(default)]
    host_names: Vec<(Engine, Vec<String>)>,
    /// The host regions no session names, oldest first.
    #[serde(default)]
    unnamed: Vec<(String, String)>,
    /// The host regions retiring while blocks of theirs are held.
    #[serde(default)]
    retiring: Vec<(String, String)>,
}

impl Sessions {
    /// No session, and the buffer pool's thread started, its transfers between worker groups
    /// and its puts to the remote store bounded as `settings` states
    /// (`transfer_deadline_s`, `put_deadline_s`).
    pub(crate) fn new(settings: &ServerSettings) -> io::Result<Self> {
        let limits = crate::buffer_pool::limits(settings);
        Self::with(polling::Thread::start(limits, None)?, settings)
    }

    /// From now on, records the trace of every buffer pool's inputs in the
    /// directory `trace`.
    pub(crate) fn watch_pools(&self, trace: Option<PathBuf>) {
        self.thread.send(move |pools| pools.watch(trace));
    }

    /// Bounds the transfers and puts that start from now on as `settings` state
    /// (`transfer_deadline_s`, `put_deadline_s`): the pools' tasks, and the waits of the helpers
    /// that run them on other hosts.
    pub(crate) fn configure(&mut self, settings: &ServerSettings) {
        self.transfer_deadline = settings.transfer_deadline();
        self.transports = settings.handoff_transports.clone();
        let limits = crate::buffer_pool::limits(settings);
        self.thread.send(move |pools| pools.limit(limits));
    }

    /// The descriptor that becomes readable when notices wait from the pool thread or helpers.
    pub(super) fn wake(&self) -> BorrowedFd<'_> {
        self.thread.wake()
    }

    /// Freezes the buffer pool thread so it stops taking new requests ahead of an exec handover.
    pub(super) fn freeze(&self) {
        self.thread.send(|pools| pools.freeze());
    }

    /// The operator's listing of every deployment's buffer pool.
    pub(super) fn listing(&self) -> Vec<BufferPoolListing> {
        self.thread
            .call(|pools| pools.listing())
            .unwrap_or_default()
    }

    /// What every deployment's pool holds on each tier, for the cluster directory report.
    pub(super) fn holdings(&self) -> io::Result<Vec<(String, Vec<Holding>)>> {
        self.thread.call(|pools| pools.holdings())
    }

    /// The Mooncake object shape groups for `deployment`'s host regions known on this node,
    /// grouped per host region so directory store-hit queries match only compatible layouts and
    /// tensor-parallel head slices.
    pub(super) fn deployment_shapes(
        &self,
        deployment: &str,
    ) -> Vec<Vec<crate::directory::ObjectShape>> {
        let mut by_region: BTreeMap<&str, Vec<crate::directory::ObjectShape>> = BTreeMap::new();
        for ((of, region, rank), part) in &self.parts {
            if of != deployment {
                continue;
            }
            let shape = part_shape(region, *rank, part.bytes);
            by_region
                .entry(region.as_str())
                .or_default()
                .push(crate::directory::ObjectShape {
                    layout: shape.layout,
                    kv_head_offset: shape.kv_head_offset,
                    kv_head_count: shape.kv_head_count,
                });
        }
        by_region.into_values().collect()
    }

    /// A peer connection closed: its borrows in every deployment's pool are held from now on by
    /// their revocations, which the returned [`Revoke`]s ask for, by deployment. A closed
    /// connection is no end of the reads its host may still run, so no borrow ends here.
    pub(super) fn peer_gone(&self, peer: ClientId) -> Vec<(String, Revoke)> {
        match self.thread.call(move |pools| pools.peer_gone(peer)) {
            Ok(asked) => asked,
            Err(error) => {
                tracing::error!(%error, "the buffer pools' thread ended; no borrow is revoked");
                Vec::new()
            }
        }
    }

    /// The revocation `revoke` of a borrow of `deployment`'s pool is done: nothing can read the
    /// borrowed blocks any more, and the pool releases them.
    pub(super) fn revoked(&self, deployment: &str, revoke: Revoke) {
        let named = deployment.to_owned();
        self.thread.send(move |pools| pools.revoked(&named, revoke));
    }

    /// The deployments' peer secrets, which the server's admission checks and every
    /// conversation of the sessions with another host proves ([`super::peers`]).
    pub(super) fn secrets(&self) -> Secrets {
        self.secrets.clone()
    }

    /// A notifier that wakes the server's main loop with a [`Notice`].
    pub(super) fn notifier(&self) -> polling::Notifier {
        self.thread.notifier()
    }

    /// The units of its region the page `page` of `deployment` covers, as the region's ranks
    /// place them ([`handoff::Rank`]): its first unit and its count, of the bytes of one rank's
    /// part of a unit. A page that does not start and end on a unit's boundary covers no whole
    /// units, and the ranks place no bytes of it apart from its neighbours'.
    ///
    /// # Errors
    ///
    /// A region no session of the deployment stated, or a page that covers no whole units.
    pub(super) fn units(&self, deployment: &str, page: &NamedPage) -> Result<NamedRun, String> {
        let (region, offset, bytes) = page;
        let part = *self
            .part_bytes
            .get(&(deployment.to_owned(), region.clone()))
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let whole = part > 0 && offset % part == 0 && bytes % part == 0;
        let first = u32::try_from(offset / part.max(1)).ok();
        let count = u32::try_from(bytes / part.max(1)).ok();
        match (whole, first, count) {
            (true, Some(first), Some(count)) => Ok((region.clone(), first, count)),
            _ => Err(format!(
                "the page of {region} at byte {offset} of {bytes} bytes covers no whole units of \
                 {part} bytes, which its ranks place"
            )),
        }
    }

    /// The units of the pages `pages` of `deployment`, in order ([`Self::units`]).
    ///
    /// # Errors
    ///
    /// The first page that covers no whole units.
    pub(super) fn runs(
        &self,
        deployment: &str,
        pages: &[NamedPage],
    ) -> Result<Vec<NamedRun>, String> {
        pages
            .iter()
            .map(|page| self.units(deployment, page))
            .collect()
    }

    /// The tensor byte ranges, on this host, of the pages `pages` of `deployment`'s regions in
    /// the memories `memories` (every memory that maps a region, for none named): per local rank
    /// of each, every field's bytes of the units the page covers, as `(tensor key, location,
    /// first byte, end)` with bytes counted from the tensor's first. None when a page covers no
    /// whole units ([`Self::units`]): the ranks place no bytes of it alone.
    pub(super) fn run_bytes(
        &self,
        deployment: &str,
        memories: &[String],
        pages: &[NamedPage],
    ) -> Vec<(Key, storage::Location, u64, u64)> {
        let Ok(runs) = self.runs(deployment, pages) else {
            return self.page_bytes(deployment, memories, pages);
        };
        let mut bytes = Vec::new();
        for ((of, region, memory, _), rank) in &self.places {
            if of != deployment
                || rank.endpoint.is_some()
                || !(memories.is_empty() || memories.iter().any(|named| named == memory))
            {
                continue;
            }
            for (named, first, count) in &runs {
                if named != region {
                    continue;
                }
                let end = first.saturating_add(*count);
                for run in &rank.runs {
                    let (from, to) = (
                        (*first).max(run.first),
                        end.min(run.first.saturating_add(run.count)),
                    );
                    if from >= to {
                        continue;
                    }
                    let start = run.offset + u64::from(from - run.first) * run.bytes;
                    let stop = start + u64::from(to - from) * run.bytes;
                    bytes.push((run.key, run.location, start, stop));
                }
            }
        }
        bytes
    }

    /// [`Self::run_bytes`] of pages that lie inside units (an arena region's): per local rank
    /// that maps each page's region in `memories`, the page's bytes in the rank's one field of
    /// the region, unit by unit. A rank whose units hold several fields places no page's bytes.
    fn page_bytes(
        &self,
        deployment: &str,
        memories: &[String],
        pages: &[NamedPage],
    ) -> Vec<(Key, storage::Location, u64, u64)> {
        let mut bytes = Vec::new();
        for ((of, region, memory, _), rank) in &self.places {
            if of != deployment
                || rank.endpoint.is_some()
                || !(memories.is_empty() || memories.iter().any(|named| named == memory))
            {
                continue;
            }
            let Some(field) = rank.runs.first().map(|run| run.field.as_str()) else {
                continue;
            };
            if rank.runs.iter().any(|run| run.field != field) {
                continue;
            }
            let runs = handoff::RunIndex::new(&rank.runs);
            let Some(unit_bytes) = runs.unit_bytes(field).filter(|bytes| *bytes > 0) else {
                continue;
            };
            for (named, offset, length) in pages {
                if named != region {
                    continue;
                }
                let mut done = 0;
                while done < *length {
                    let byte = offset + done;
                    let within = byte % unit_bytes;
                    let Some(run) = u32::try_from(byte / unit_bytes)
                        .ok()
                        .and_then(|unit| runs.find(field, unit).map(|run| (unit, run)))
                    else {
                        break;
                    };
                    let (unit, run) = run;
                    let stretch = (length - done).min(run.bytes - within);
                    let start = run.offset + u64::from(unit - run.first) * run.bytes + within;
                    bytes.push((run.key, run.location, start, start + stretch));
                    done += stretch;
                }
            }
        }
        bytes
    }

    /// The head published `epoch` of `deployment`: its update is committed,
    /// and what it made in the buffer pool is every epoch's.
    pub(super) fn commit_update(&self, deployment: &str, epoch: u64) {
        let named = deployment.to_owned();
        self.thread
            .send(move |pools| pools.commit_update(&named, epoch));
    }

    /// The head retired `epoch` of `deployment` on trial: its update is
    /// rolled back, and what it made in the buffer pool is evicted once its
    /// last session is closed.
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        let session = (deployment.to_owned(), epoch);
        let held = self
            .open
            .keys()
            .chain(self.gone.keys())
            .any(|(of, at, _)| of == deployment && *at == epoch);
        if held {
            self.rolled.insert(session);
            return;
        }
        let named = deployment.to_owned();
        self.thread
            .send(move |pools| pools.roll_back(&named, epoch));
    }

    /// A claim of `deployment` retired `epochs`, which end their retention of what they created:
    /// each epoch's segments that no storage of the deployment backs any more (`retained` lists
    /// the segments of the storages the server still holds) leave the pool's memory spaces
    /// ([`polling::Pools::forget_retired`]) once no session of the epoch is open or waits for
    /// its engine's processes, whose ranks may still map them. An epoch retired earlier whose
    /// last session closed since leaves them now; call with no `epochs` once a session closed.
    pub(super) fn retire_segments(
        &mut self,
        deployment: &str,
        epochs: &[u64],
        retained: BTreeSet<Segment>,
    ) {
        self.retired
            .extend(epochs.iter().map(|epoch| (deployment.to_owned(), *epoch)));
        let held: BTreeSet<u64> = self
            .open
            .keys()
            .chain(self.gone.keys())
            .filter(|(of, ..)| of == deployment)
            .map(|(_, epoch, _)| *epoch)
            .collect();
        let ended: Vec<u64> = self
            .retired
            .iter()
            .filter(|(of, epoch)| of == deployment && !held.contains(epoch))
            .map(|(_, epoch)| *epoch)
            .collect();
        if ended.is_empty() {
            return;
        }
        for epoch in &ended {
            self.retired.remove(&(deployment.to_owned(), *epoch));
        }

        let named = deployment.to_owned();
        let forgotten = self
            .thread
            .call(move |pools| pools.forget_retired(&named, &ended, &retained));
        if let Err(error) = forgotten {
            tracing::error!(%error, "the buffer pools' thread did not withdraw a retired epoch's segments");
        }
    }

    /// Whether a retired epoch of `deployment` still waits for its last session to close before
    /// its segments leave the pool's tables ([`Self::retire_segments`]).
    pub(super) fn retiring_segments(&self, deployment: &str) -> bool {
        self.retired.iter().any(|(of, _)| of == deployment)
    }

    fn with(thread: polling::Thread, settings: &ServerSettings) -> io::Result<Self> {
        Ok(Self {
            thread,
            open: BTreeMap::new(),
            gone: BTreeMap::new(),
            hosts: BTreeMap::new(),
            part_bytes: BTreeMap::new(),
            parts: BTreeMap::new(),
            host_names: BTreeMap::new(),
            unnamed: Vec::new(),
            retiring: BTreeSet::new(),
            next_pool: 1,
            places: BTreeMap::new(),
            remote: BTreeMap::new(),
            running: BTreeMap::new(),
            next: 1,
            lost: Vec::new(),
            lost_here: Vec::new(),
            quarantined: BTreeMap::new(),
            rolled: BTreeSet::new(),
            retired: BTreeSet::new(),
            versions: BTreeMap::new(),
            transfer_deadline: settings.transfer_deadline(),
            transports: settings.handoff_transports.clone(),
            secrets: Secrets::default(),
        })
    }

    /// Whether no pool task runs on a child or another host and the buffer pool's thread is
    /// frozen with no task outstanding but the quarantined ones and those that wait only for
    /// parts lost on this host's Transfer Server, which end once it exited: a restart may hand
    /// it over, having stopped that process ([`Self::settle_lost`]).
    ///
    /// # Errors
    ///
    /// The buffer pool's thread ended, so nothing can be passed on.
    pub(crate) fn quiet(&self) -> io::Result<bool> {
        let unheard = |number: &u64, running: &Running| {
            let here = self.lost_here.iter().filter(|(_, of)| of == number).count();
            running.waiting <= running.lost + here
        };
        if !self.lost.is_empty()
            || !self
                .running
                .iter()
                .all(|(number, running)| unheard(number, running))
        {
            return Ok(false);
        }
        let disregarded: BTreeSet<(String, PoolTask)> = self
            .quarantined
            .keys()
            .cloned()
            .chain(
                self.running
                    .values()
                    .map(|running| (running.session.0.clone(), running.task)),
            )
            .collect();
        self.thread.call(move |pools| pools.quiet(&disregarded))
    }

    /// The sessions for a successor, with the queue pairs' descriptors. The server hands over
    /// only once no session waits for its engine's processes.
    pub(crate) fn hand_over(&mut self) -> io::Result<(SessionsHandoff, Vec<OwnedFd>)> {
        // A task that waits only for parts no end of which this process heard (its Transfer
        // Server did not exit when the restart stopped it) is quarantined in the successor.
        for (_, running) in std::mem::take(&mut self.running) {
            self.quarantine(running);
        }
        self.lost_here.clear();
        let (image, descriptors) = self.thread.call(|pools| pools.hand_over())??;
        let handoff = SessionsHandoff {
            image,
            queues: descriptors.len(),
            open: std::mem::take(&mut self.open).into_iter().collect(),
            hosts: std::mem::take(&mut self.hosts).into_iter().collect(),
            part_bytes: std::mem::take(&mut self.part_bytes).into_iter().collect(),
            parts: std::mem::take(&mut self.parts).into_iter().collect(),
            places: std::mem::take(&mut self.places).into_iter().collect(),
            remote: std::mem::take(&mut self.remote).into_iter().collect(),
            next: self.next,
            rolled: std::mem::take(&mut self.rolled).into_iter().collect(),
            retired: std::mem::take(&mut self.retired).into_iter().collect(),
            versions: std::mem::take(&mut self.versions).into_iter().collect(),
            quarantined: std::mem::take(&mut self.quarantined)
                .into_keys()
                .map(|(deployment, (queue, request))| (deployment, queue, request.0))
                .collect(),
            secrets: self.secrets.all(),
            host_names: std::mem::take(&mut self.host_names).into_iter().collect(),
            unnamed: std::mem::take(&mut self.unnamed),
            retiring: std::mem::take(&mut self.retiring).into_iter().collect(),
        };
        Ok((handoff, descriptors))
    }

    /// The versions of the runtime interface the sessions agreed on: each one a restart's
    /// successor must speak to go on with them.
    pub(crate) fn versions(&self) -> BTreeSet<u32> {
        self.versions.values().copied().collect()
    }

    /// The sessions a predecessor passed on, the buffer pool's thread
    /// going on with its pools and queue pairs.
    pub(crate) fn resume(
        handoff: SessionsHandoff,
        queues: Vec<OwnedFd>,
        settings: &ServerSettings,
    ) -> io::Result<Self> {
        let image = Some((handoff.image, queues));
        let limits = crate::buffer_pool::limits(settings);
        let thread = polling::Thread::start(limits, image)?;
        let mut sessions = Self::with(thread, settings)?;
        sessions.open = handoff.open.into_iter().collect();
        sessions.hosts = handoff.hosts.into_iter().collect();
        sessions.part_bytes = handoff.part_bytes.into_iter().collect();
        sessions.parts = handoff.parts.into_iter().collect();
        sessions.next_pool = sessions
            .parts
            .values()
            .map(|part| part.pool + 1)
            .max()
            .unwrap_or(1);
        sessions.places = handoff.places.into_iter().collect();
        sessions.remote = handoff.remote.into_iter().collect();
        sessions.next = handoff.next;
        sessions.rolled = handoff.rolled.into_iter().collect();
        sessions.retired = handoff.retired.into_iter().collect();
        sessions.versions = handoff.versions.into_iter().collect();
        sessions.quarantined = handoff
            .quarantined
            .into_iter()
            .map(|(deployment, queue, request)| ((deployment, (queue, RequestId(request))), None))
            .collect();
        sessions.secrets = Secrets::of(handoff.secrets);
        sessions.host_names = handoff.host_names.into_iter().collect();
        sessions.unnamed = handoff.unnamed;
        sessions.retiring = handoff.retiring.into_iter().collect();
        // The pool's thread goes on waiting for the regions that were retiring.
        for (deployment, region) in sessions.retiring.clone() {
            sessions
                .thread
                .send(move |pools| pools.watch_retiring(&deployment, &region));
        }
        Ok(sessions)
    }

    /// See [`Request::Open`], from the local head `id` of `epoch` of `deployment`, the main
    /// process of the engine of launch `generation`.
    pub(super) fn open_pool(
        &mut self,
        id: ClientId,
        (deployment, epoch, generation): (&str, u64, u64),
        open: &Open,
    ) -> Result<Handling, (ErrorKind, String)> {
        if open.epoch != epoch {
            return Err(invalid(&format!(
                "a head of epoch {epoch} opens no session of epoch {}",
                open.epoch
            )));
        }
        // One session per engine: another engine of the epoch (its standby, a relaunch beside a
        // lost engine) opens one of its own.
        let engine = (deployment.to_owned(), epoch, generation);
        if self.open.contains_key(&engine) || self.gone.contains_key(&engine) {
            return Err((
                ErrorKind::Held,
                format!(
                    "the session of engine {generation} of epoch {epoch} of {deployment} is \
                     open, or its engine's processes have not left yet"
                ),
            ));
        }

        // The host regions new to the deployment: the server creates and admits
        // their parts as the ranks of this host ask (`Request::HostPart`).
        let new: Vec<_> = open
            .regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .filter(|region| {
                !self
                    .hosts
                    .contains_key(&(deployment.to_owned(), region.name.clone()))
            })
            .collect();

        let (named, layout) = (deployment.to_owned(), open.clone());
        let opened = self
            .thread
            .call(move |pools| pools.open(&named, &layout))
            .map_err(resource)?;
        let (pool, mut opened, descriptors) = opened.map_err(|refusal| invalid(&refusal))?;
        // The session's scheduler names its imports' transport from these.
        opened.transports = self
            .transports
            .iter()
            .map(|transport| storage::runtime::transport_code(*transport))
            .collect();
        // The pool states the version it opened the session in, from the window both speak.
        if let Some(version) = opened.version {
            self.versions.insert(pool, version);
        }
        for region in new {
            self.hosts.insert(
                (deployment.to_owned(), region.name.clone()),
                (region.limit, region.unit_bytes, region.part_bytes),
            );
        }
        for region in &open.regions {
            self.part_bytes.insert(
                (deployment.to_owned(), region.name.clone()),
                region.part_bytes,
            );
        }
        // The host regions the session names are in use: none of them retires, and one that was
        // retiring keeps its parts, the pool having reopened it.
        let names: Vec<String> = open
            .regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .map(|region| region.name.clone())
            .collect();
        let named = |(of, region): &(String, String)| of == deployment && names.contains(region);
        self.unnamed.retain(|held| !named(held));
        self.retiring.retain(|held| !named(held));
        self.host_names.insert(engine.clone(), names);
        self.open.insert(engine, (id, pool));
        Ok(Handling::Descriptors(Response::Opened(opened), descriptors))
    }

    /// The engine whose session the local head `id` of `epoch` of `deployment` holds open.
    fn session_head(
        &self,
        id: ClientId,
        deployment: &str,
        epoch: u64,
    ) -> Result<Engine, (ErrorKind, String)> {
        let held = self
            .open
            .iter()
            .find(|((of, at, _), (head, _))| of == deployment && *at == epoch && *head == id);
        let Some((engine, _)) = held else {
            return Err(invalid(&format!(
                "no session of epoch {epoch} of {deployment} is open"
            )));
        };
        Ok(engine.clone())
    }

    /// What the end of `engine`'s session leaves of its epoch, the server
    /// holding it open no more: when it was its epoch's last session, the
    /// return is whether the epoch's update was rolled back while it was open, which the pool
    /// then rolls back. An epoch's other sessions (its engine's standby) keep both.
    fn epoch_ends(&mut self, engine: &Engine) -> bool {
        let (deployment, epoch, _) = engine;
        let others = self
            .open
            .keys()
            .chain(self.gone.keys())
            .any(|(of, at, _)| of == deployment && at == epoch);
        if others {
            return false;
        }
        let session = (deployment.clone(), *epoch);
        self.rolled.remove(&session)
    }

    /// See [`Request::Grant`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn grant(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
        segment: Segment,
        (first, units): (u32, u32),
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        self.thread
            .call(move |pools| pools.grant(&named, &region_name, segment, first, units))
            .map_err(resource)?
            .map_err(|refusal| invalid(&format!("{region}: {refusal}")))?;
        tracing::debug!(
            deployment,
            region,
            epoch = segment.epoch,
            ordinal = segment.ordinal,
            first,
            units,
            "a segment joined a memory space"
        );
        Ok(Handling::Response(Response::Granted, Vec::new()))
    }

    /// See [`Request::Withdraw`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn withdraw(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
        segment: Segment,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        self.thread
            .call(move |pools| pools.withdraw(&named, &region_name, segment))
            .map_err(resource)?
            .map_err(|refusal| invalid(&format!("{region}: {refusal}")))?;
        tracing::debug!(
            deployment,
            region,
            epoch = segment.epoch,
            ordinal = segment.ordinal,
            "a segment left a memory space"
        );
        Ok(Handling::Response(Response::Withdrawn, Vec::new()))
    }

    /// Closes the session of `engine` in its buffer pool, open or waiting for its engine's
    /// processes: the server's ledger closed it, at its opener's [`Request::Close`] or once the
    /// processes of an engine whose opener's connection closed are out, so no worker of the
    /// engine still writes its blocks. Returns once the pool closed it.
    pub(super) fn close_engine(&mut self, engine: &Engine) {
        let Some(pool) = self
            .open
            .remove(engine)
            .map(|(_, pool)| pool)
            .or_else(|| self.gone.remove(engine))
        else {
            return;
        };
        self.versions.remove(&pool);
        self.remote.remove(engine);
        // The host regions the session named that no other session names become unnamed, after
        // those unnamed before them.
        for region in self.host_names.remove(engine).unwrap_or_default() {
            let deployment = &engine.0;
            let named = self
                .host_names
                .iter()
                .any(|((of, ..), names)| of == deployment && names.contains(&region));
            let held = (deployment.clone(), region);
            if !named && !self.unnamed.contains(&held) && !self.retiring.contains(&held) {
                self.unnamed.push(held);
            }
        }
        let rolled = self.epoch_ends(engine);
        let (named, epoch, _) = engine.clone();
        let closed = self.thread.call(move |pools| {
            pools.close(&named, pool);
            if rolled {
                pools.roll_back(&named, epoch);
            }
        });
        if let Err(error) = closed {
            tracing::error!(%error, "the buffer pools' thread did not close a session");
        }
    }

    /// See [`Request::Place`], after verifying the worker holds a current claim.
    pub(super) fn place(
        &mut self,
        deployment: &str,
        (region, memory, part): (&str, &str, u32),
        runs: &[UnitRun],
        layout: Option<UnitLayout>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Some(run) = runs.iter().find(|run| run.count == 0 || run.bytes == 0) {
            return Err(invalid(&format!(
                "a run of {} holds no unit or no byte",
                run.field
            )));
        }
        let hosted = self
            .hosts
            .contains_key(&(deployment.to_owned(), region.to_owned()));
        let taken = (deployment.to_owned(), region.to_owned(), part);
        let held = self.parts.contains_key(&taken);
        if hosted && (memory.is_empty() || !runs.is_empty() || !held) {
            return Err(invalid(&format!(
                "a place of the host region {region} names the host of a part this host holds, \
                 and no run"
            )));
        }
        let place = (
            deployment.to_owned(),
            region.to_owned(),
            memory.to_owned(),
            part,
        );
        let rank = handoff::Rank {
            endpoint: None,
            runs: runs.to_vec(),
            layout,
        };
        self.places.insert(place, rank);
        Ok(Handling::Response(Response::Placed, Vec::new()))
    }

    /// See [`Request::PlaceRemote`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn place_remote(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        (region, memory, part): (&str, &str, u32),
        (endpoint, layout): (&str, Option<UnitLayout>),
        runs: &[UnitRun],
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        if endpoint.is_empty() {
            return Err(invalid(
                "a rank of another host names the endpoint of its host's Storage Server",
            ));
        }
        if let Some(run) = runs.iter().find(|run| run.count == 0 || run.bytes == 0) {
            return Err(invalid(&format!(
                "a run of {} holds no unit or no byte",
                run.field
            )));
        }
        let hosted = self
            .hosts
            .contains_key(&(deployment.to_owned(), region.to_owned()));
        if hosted && (memory.is_empty() || !runs.is_empty()) {
            return Err(invalid(&format!(
                "a place of the host region {region} names the host of its part, and no run"
            )));
        }
        let place = (
            deployment.to_owned(),
            region.to_owned(),
            memory.to_owned(),
            part,
        );
        let rank = handoff::Rank {
            endpoint: Some(endpoint.to_owned()),
            runs: runs.to_vec(),
            layout,
        };
        self.places.insert(place, rank);
        self.remote
            .entry(engine)
            .or_default()
            .insert((part, endpoint.to_owned()));
        Ok(Handling::Response(Response::Placed, Vec::new()))
    }

    /// The bytes the parts of the host region `region` of `deployment` take on this host: each
    /// part's bytes of a unit over the region's numbering.
    fn region_bytes(&self, deployment: &str, region: &str) -> u64 {
        let limit = self
            .hosts
            .get(&(deployment.to_owned(), region.to_owned()))
            .map_or(0, |(limit, ..)| u64::from(*limit));
        self.parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| limit.saturating_mul(part.bytes))
            .sum()
    }

    /// The storages of every part of a host region this host holds.
    pub(super) fn part_storages(&self) -> Vec<StorageId> {
        self.parts.values().map(|part| part.storage).collect()
    }

    /// Keeps the host tiers within their share of the host's memory before `adding` more bytes
    /// of parts: half of `room`, the host memory available to them (what the host has available
    /// and what their parts already take). The host tiers are the parts of every host region of
    /// every deployment, named by a session or not. While they and `adding` outgrow that share,
    /// the host region that has been unnamed longest retires ([`polling::Pools::retire_region`]):
    /// its cached copies leave the pool, and its parts are released once nothing holds a block
    /// of it, at once when nothing does. Returns the parts of the regions retired at once, for
    /// the main loop to release; a region still held is released on its
    /// [`Notice::HostRegionRetired`].
    ///
    /// Within the share, a region no session names keeps its parts and its copies, so a session
    /// of the same layout that opens later, as after a restart, finds them.
    pub(super) fn fit_host_tiers(&mut self, adding: u64, room: u64) -> Vec<(StorageId, u64)> {
        let leaving: u64 = self
            .retiring
            .iter()
            .map(|(deployment, region)| self.region_bytes(deployment, region))
            .sum();
        let held: u64 = self
            .parts
            .keys()
            .map(|(deployment, region, _)| (deployment.clone(), region.clone()))
            .collect::<BTreeSet<_>>()
            .iter()
            .map(|(deployment, region)| self.region_bytes(deployment, region))
            .sum();
        let share = room / 2;
        let mut kept = held.saturating_sub(leaving).saturating_add(adding);

        let mut released = Vec::new();
        while kept > share && !self.unnamed.is_empty() {
            let (deployment, region) = self.unnamed.remove(0);
            let bytes = self.region_bytes(&deployment, &region);
            let (named, name) = (deployment.clone(), region.clone());
            let retired = match self
                .thread
                .call(move |pools| pools.retire_region(&named, &name))
            {
                Ok(retired) => retired,
                Err(error) => {
                    tracing::error!(%error, "the buffer pools' thread retired no host region");
                    self.unnamed.insert(0, (deployment, region));
                    break;
                }
            };
            tracing::info!(
                deployment,
                region,
                bytes,
                held = kept,
                share,
                retired,
                "the host tiers outgrow their share of the host's memory; an unnamed host region \
                 retires"
            );
            if retired {
                released.extend(self.release_region(&deployment, &region));
            } else {
                self.retiring.insert((deployment, region));
            }
            kept = kept.saturating_sub(bytes);
        }
        released
    }

    /// Forgets the retired host region `region` of `deployment` and returns its parts on this
    /// host, each as its storage and the pool number the connector maps it under, for the main
    /// loop to release: a session that names the region again creates its parts anew.
    fn release_region(&mut self, deployment: &str, region: &str) -> Vec<(StorageId, u64)> {
        let key = (deployment.to_owned(), region.to_owned());
        self.hosts.remove(&key);
        self.part_bytes.remove(&key);
        self.unnamed.retain(|held| *held != key);
        self.retiring.remove(&key);
        self.places
            .retain(|(of, name, ..), _| !(of == deployment && name == region));
        let released: Vec<(StorageId, u64)> = self
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| (part.storage, part.pool))
            .collect();
        self.parts
            .retain(|(of, name, _), _| !(of == deployment && name == region));
        tracing::info!(
            deployment,
            region,
            parts = released.len(),
            "a retired host region's parts are released"
        );
        released
    }

    /// The pool reported the retiring host region `region` of `deployment` retired: its parts
    /// are released, unless a session named it again meanwhile.
    fn host_region_retired(&mut self, deployment: &str, region: &str) -> Option<Dispatch> {
        let key = (deployment.to_owned(), region.to_owned());
        if !self.retiring.contains(&key) {
            return None;
        }
        // The main loop takes the notice after the thread sent it: a session that opened
        // meanwhile reopened the region, and its parts stay.
        let (named, name) = key.clone();
        let retired = self
            .thread
            .call(move |pools| pools.still_retired(&named, &name))
            .unwrap_or(false);
        if !retired {
            self.retiring.remove(&key);
            return None;
        }
        Some(Dispatch::Release(self.release_region(deployment, region)))
    }

    /// Validates a `Request::HostPart` against known host regions and parts. Returns
    /// `Ok(Ok((limit, storage)))` if the part already exists, or `Ok(Err(limit))` if the caller
    /// should allocate a new backing storage of `limit * bytes` bytes and record it via
    /// [`Self::insert_host_part`].
    pub(super) fn check_host_part(
        &self,
        deployment: &str,
        (region, part): (&str, u32),
        bytes: u64,
    ) -> Result<Result<(u32, StorageId), u32>, (ErrorKind, String)> {
        let Some(&(limit, unit_bytes, _)) =
            self.hosts.get(&(deployment.to_owned(), region.to_owned()))
        else {
            return Err(invalid(&format!(
                "{region} is no host region a session of {deployment} stated"
            )));
        };
        let key = (deployment.to_owned(), region.to_owned(), part);
        if let Some(held) = self.parts.get(&key) {
            if held.bytes != bytes {
                return Err(invalid(&format!(
                    "part {part} of {region} holds {} bytes of a unit, not {bytes}",
                    held.bytes
                )));
            }
            return Ok(Ok((limit, held.storage)));
        }
        let others: u64 = self
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| part.bytes)
            .sum();
        if bytes == 0 || others + bytes > unit_bytes {
            return Err(invalid(&format!(
                "{region}'s parts would hold {} of its {unit_bytes} bytes of a unit",
                others + bytes
            )));
        }
        Ok(Err(limit))
    }

    /// Records a newly created backing storage for a host region part.
    pub(super) fn insert_host_part(
        &mut self,
        deployment: &str,
        (region, part): (&str, u32),
        storage: StorageId,
        bytes: u64,
    ) {
        let pool = self.next_pool;
        self.next_pool += 1;
        self.parts.insert(
            (deployment.to_owned(), region.to_owned(), part),
            Part {
                storage,
                bytes,
                pool,
            },
        );
    }

    /// Returns every host-region part that `mark_offered` accepts as not yet offered to the
    /// connector: `(pool_id, page_shape, unit_limit, storage_id)`.
    pub(super) fn unoffered_parts(
        &self,
        mut mark_offered: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, PageShape, u32, StorageId)> {
        let mut offered = Vec::new();
        for ((deployment, region, rank), part) in &self.parts {
            if !mark_offered(part.pool) {
                continue;
            }
            let limit = self
                .hosts
                .get(&(deployment.clone(), region.clone()))
                .map_or(0, |(limit, ..)| *limit);
            offered.push((
                part.pool,
                part_shape(region, *rank, part.bytes),
                limit,
                part.storage,
            ));
        }
        offered
    }

    /// The storage id of rank `rank`'s part of the host region `region` of `deployment`.
    pub(super) fn part_storage_id(
        &self,
        deployment: &str,
        region: &str,
        rank: u32,
    ) -> Option<StorageId> {
        self.parts
            .get(&(deployment.to_owned(), region.to_owned(), rank))
            .map(|part| part.storage)
    }

    /// Resolves and validates a remote head's `Request::Pages` target, returning its connector
    /// pool id.
    pub(super) fn pages_pool(
        &self,
        deployment: &str,
        (region, part): (&str, u32),
        pages: &[(Key, u32)],
    ) -> Result<u64, (ErrorKind, String)> {
        let held = self
            .parts
            .get(&(deployment.to_owned(), region.to_owned(), part));
        let Some(pool) = held.map(|held| held.pool) else {
            return Err(invalid(&format!(
                "this host holds no part {part} of a host region {region} of {deployment}"
            )));
        };
        let limit = self
            .hosts
            .get(&(deployment.to_owned(), region.to_owned()))
            .map_or(0, |(limit, ..)| *limit);
        if let Some((_, unit)) = pages.iter().find(|(_, unit)| *unit >= limit) {
            return Err(invalid(&format!(
                "unit {unit} lies past the {limit} units of {region}"
            )));
        }
        Ok(pool)
    }

    /// Moves `engine`'s open session, whose opener's connection closed, into the sessions that
    /// wait for their engine's processes to be out ([`Self::close_engine`]).
    pub(super) fn mark_engine_gone(&mut self, engine: &Engine) {
        if let Some((_, pool)) = self.open.remove(engine) {
            self.gone.insert(engine.clone(), pool);
        }
    }

    /// Drains all waiting notices from the buffer pool's thread and remote helpers.
    pub(super) fn take_notices(&self) -> Vec<Pending> {
        self.thread.notices().into_iter().map(Pending).collect()
    }

    /// Applies one notice to the session state and returns any local child-process work the main
    /// loop must perform.
    pub(super) fn prepare_notice(
        &mut self,
        Pending(notice): Pending,
        connector_connected: bool,
    ) -> Option<Dispatch> {
        match notice {
            Notice::StartTask {
                session,
                task,
                copies,
            } => self.start_pool_task(session, task, copies, connector_connected),
            Notice::StartImport {
                session,
                task,
                work,
            } => self.start_import(session, task, work),
            Notice::StopTask { deployment, task } => self
                .stop_pool_task(&deployment, task)
                .map(Dispatch::CancelTransfer),
            Notice::TaskEnded { number, ok } => {
                self.end_pool_task(number, ok);
                None
            }
            Notice::PartsLost { number, parts } => {
                self.parts_lost(number, parts);
                None
            }
            Notice::PagesMoved { number, parts } => {
                for (keys, moved) in parts {
                    self.pool_pages_moved(number, &keys, &moved);
                }
                None
            }
            Notice::Borrowed {
                number,
                endpoint,
                work,
                lent,
            } => self.borrowed(number, &endpoint, &work, lent),
            Notice::Returned { number, returned } => {
                self.returned(number, returned);
                None
            }
            Notice::HostRegionRetired { deployment, region } => {
                self.host_region_retired(&deployment, &region)
            }
            Notice::PeerWeights {
                client,
                request,
                result,
            } => Some(Dispatch::PeerWeights {
                client,
                request,
                result,
            }),
        }
    }

    /// Completes starting a pool transfer after the main loop submitted (or skipped) its local
    /// spans: fails the task immediately if the local submission failed, otherwise launches every
    /// remote helper transfer.
    pub(super) fn finish_transfer_start(
        &mut self,
        session: Session,
        number: u64,
        local_ok: Result<(), String>,
        RemoteTransfers(remote): RemoteTransfers,
        port: Option<u16>,
    ) {
        if let Err(reason) = local_ok {
            tracing::warn!(deployment = session.0, %reason, "a buffer pool task cannot run");
            let parts = self
                .running
                .get(&number)
                .map_or(1, |running| running.waiting);
            self.end_pool_parts(number, parts, false);
            return;
        }
        let deployment = session.0.as_str();
        let mut failed = 0;
        for (endpoint, spans) in remote {
            let started = hosts::Stop::new().and_then(|(cancel, cancelled)| {
                hosts::transfer_at(
                    (self.thread.notifier(), self.secrets.clone()),
                    number,
                    endpoint,
                    session.clone(),
                    spans,
                    port,
                    (cancelled, self.transfer_deadline),
                )
                .map(|()| cancel)
            });
            match started {
                Ok(cancel) => {
                    if let Some(running) = self.running.get_mut(&number) {
                        running.cancels.push(cancel);
                    }
                }
                Err(error) => {
                    tracing::warn!(deployment, %error, "a transfer on another host cannot start");
                    failed += 1;
                }
            }
        }
        if let Some(running) = self.running.get_mut(&number)
            && let Some(clock) = running.import.as_mut()
        {
            clock.submitted(deployment, number);
        }
        if failed > 0 {
            self.end_pool_parts(number, failed, false);
        }
    }

    /// The connector moved the pages of a pool task's part, `results` one
    /// per page, each of the copy `keys` names.
    pub(super) fn pool_pages_moved(&mut self, number: u64, keys: &[usize], results: &[bool]) {
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        for (page, copy) in keys.iter().enumerate() {
            if !results.get(page).copied().unwrap_or(false)
                && let Some((_, moved)) = running.keys.get_mut(*copy)
            {
                *moved = false;
            }
        }
        running.waiting = running.waiting.saturating_sub(1);
        if running.waiting > running.lost {
            return;
        }
        let Some(running) = self.running.remove(&number) else {
            return;
        };
        if running.lost > 0 {
            self.quarantine(running);
            return;
        }
        // The keys done, in order, up to the first that did not move whole.
        let done = running.keys.iter().take_while(|(_, moved)| *moved).count();
        let whole = done == running.keys.len();
        let ((deployment, _), task) = (running.session, running.task);
        self.thread.send(move |pools| {
            for _ in 0..done {
                pools.done(&deployment, task, BLOCK_TOKENS);
            }
            if !whole {
                pools.ended(&deployment, task, false);
            }
        });
    }

    /// A part of a pool's task ended on a child or on another host, which
    /// touches its blocks no more: the task ends with its last part, as
    /// having copied everything when every part did. An import's lend of this host ends after
    /// its task: the pool learns of the task's end, and then gives the lend back. One of another
    /// host is returned by the helper that borrowed it first, and the task ends once the
    /// lender acknowledged it ([`Self::returned`]).
    pub(super) fn end_pool_task(&mut self, number: u64, ok: bool) {
        self.end_pool_parts(number, 1, ok);
    }

    /// `parts` of the pool task `number` ended, all well or not; the task ends with its last
    /// part ([`Self::end_pool_task`]).
    fn end_pool_parts(&mut self, number: u64, parts: usize, ok: bool) {
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        running.ok &= ok;
        running.waiting = running.waiting.saturating_sub(parts);
        if running.waiting > running.lost {
            return;
        }
        let Some(mut running) = self.running.remove(&number) else {
            return;
        };
        if running.lost > 0 {
            self.quarantine(running);
            return;
        }
        if let Some(clock) = running.import.as_mut() {
            clock.copied();
        }
        if let Some(release) = &running.release {
            // A lend of another host: the import read what that host held lent only if the
            // borrow still stood once its reads ended, which the lender's acknowledgment of its
            // return shows (a borrow whose connection failed is revoked there, and its blocks
            // given again). The helper returns it now, and the task ends once it reported.
            let _ = release.send(());
            self.running.insert(number, running);
            return;
        }
        if let Some(clock) = &running.import {
            clock.ended(&running.session.0, number, running.ok);
        }
        let ((deployment, _), task, ok) = (running.session, running.task, running.ok);
        let lend = running.lend;
        self.thread.send(move |pools| {
            pools.ended(&deployment, task, ok);
            // An import's lend of this host ends once the pool took the task's end.
            if let Some((session, owner)) = lend {
                pools.give_back(&deployment, session, owner);
            }
        });
    }

    /// The helper of the import `number` returned its lend of another host (`returned`), or
    /// could not, the borrow's connection having failed: the task, whose parts all ended,
    /// ends, as having copied everything only when every part did and the lender acknowledged
    /// the return. A borrow whose connection failed may have been revoked and its blocks given
    /// again while the import read them, so what the import copied is not taken then.
    fn returned(&mut self, number: u64, returned: bool) {
        let Some(running) = self.running.remove(&number) else {
            return;
        };
        if !returned {
            tracing::warn!(
                deployment = running.session.0,
                "the borrow of a handoff's lend of another host ended with its connection; the import failed"
            );
        }
        let ok = running.ok && returned;
        if let Some(clock) = &running.import {
            clock.ended(&running.session.0, number, ok);
        }
        let ((deployment, _), task) = (running.session, running.task);
        self.thread
            .send(move |pools| pools.ended(&deployment, task, ok));
    }

    /// This host's Transfer Server, the process `pid`, reported the end of its part of the pool
    /// task `number`: the part ends with it, except a part whose copies it did not see end
    /// ([`storage::protocol::TaskStatus::Lost`]). That one fails the task at once, as a part
    /// lost on another host does, but ends, as failed, once that process has exited
    /// ([`Self::settle_lost`]): every copy it posted ends with it. With no process known (`pid`
    /// `None`), the one that reported it has exited already.
    pub(super) fn transfer_ended(
        &mut self,
        number: u64,
        status: &storage::protocol::TaskStatus,
        pid: Option<u32>,
    ) {
        match (status, pid) {
            (storage::protocol::TaskStatus::Complete, _) => self.end_pool_task(number, true),
            (storage::protocol::TaskStatus::Lost { .. }, Some(pid)) => {
                self.part_lost_here(number, pid);
            }
            (storage::protocol::TaskStatus::Lost { .. }, None)
            | (
                storage::protocol::TaskStatus::Cancelled
                | storage::protocol::TaskStatus::Failed { .. },
                _,
            ) => self.end_pool_task(number, false),
        }
    }

    /// The part of the pool task `number` on this host's Transfer Server, the process `pid`, is
    /// lost: its copies may still read or write the task's blocks until that process exits. The
    /// pool fails the task at once ([`polling::Pools::lost`]), which answers its request, stops
    /// its other parts and keeps its blocks; the part ends once the process has exited.
    fn part_lost_here(&mut self, number: u64, pid: u32) {
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        running.ok = false;
        let ((deployment, _), task) = (running.session.clone(), running.task);
        tracing::warn!(
            deployment,
            pid,
            "the Transfer Server lost a copy of a buffer pool task; the task failed and its blocks stay held until that process exits"
        );
        self.thread.send(move |pools| pools.lost(&deployment, task));
        self.lost_here.push((pid, number));
    }

    /// `parts` of the pool task `number` were lost: the helper's connection to the host that runs
    /// them failed, or the Transfer Server that runs them did not see their copies end, while
    /// they may still read or write the task's blocks, and their end is never heard. The pool
    /// fails the task at once
    /// ([`polling::Pools::lost`]), which answers its request and stops its other parts, and keeps
    /// its blocks; the task waits for its other parts' ends, and is quarantined once only lost
    /// ones remain.
    pub(super) fn parts_lost(&mut self, number: u64, parts: usize) {
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        running.ok = false;
        running.lost = (running.lost + parts).min(running.waiting);
        let ((deployment, _), task) = (running.session.clone(), running.task);
        tracing::warn!(
            deployment,
            parts,
            "parts of a buffer pool task on another host were lost; the task failed and its blocks stay held"
        );
        let waiting = running.waiting > running.lost;
        self.thread.send(move |pools| pools.lost(&deployment, task));
        if waiting {
            return;
        }
        if let Some(running) = self.running.remove(&number) {
            self.quarantine(running);
        }
    }

    /// A task whose parts that did not end are all lost ([`Self::parts_lost`]) never ends here:
    /// the pool, which failed it, keeps every block its copies read and write (R9). An import's
    /// lend of this host ends now, as at the task's end, since the copies hold the lent blocks
    /// they read; a lend of another host stays borrowed for as long as this process serves,
    /// since that host's Transfer Server may still read the lent blocks for the task.
    fn quarantine(&mut self, running: Running) {
        let ((deployment, _), task) = (running.session, running.task);
        tracing::warn!(
            deployment,
            session = task.0.0,
            request = task.1.0,
            "a buffer pool task is quarantined: another host may still copy it, so its blocks stay held"
        );
        if let Some((session, owner)) = running.lend {
            let named = deployment.clone();
            self.thread
                .send(move |pools| pools.give_back(&named, session, owner));
        }
        self.quarantined.insert((deployment, task), running.release);
    }

    /// The child process `pid` that ran a pool's task lost its connection:
    /// the task ends as failed once that process has exited.
    pub(super) fn pool_task_lost(&mut self, number: u64, pid: Option<u32>) {
        match pid {
            Some(pid) => self.lost.push((pid, number)),
            None => self.end_pool_task(number, false),
        }
    }

    /// Ends lost pool tasks whose child process is no longer in `running`.
    pub(super) fn settle_lost(&mut self, running: [Option<u32>; 2]) {
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.lost = still;
        for (_, number) in out {
            self.end_pool_task(number, false);
        }
        // A part lost on this host's Transfer Server ends once that process has exited: the
        // process's end ends every copy it posted, the proof its report could not give.
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost_here)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.lost_here = still;
        for (pid, number) in out {
            tracing::info!(
                pid,
                "the Transfer Server that lost a copy of a buffer pool task exited; the part ends"
            );
            self.end_pool_task(number, false);
        }
    }

    /// How many parts a unit of the host region `region` of `deployment` has, and the bytes of
    /// a part; `None` for a region the deployment's sessions state no host region by.
    fn host_parts(&self, deployment: &str, region: &str) -> Option<(u32, u64)> {
        let key = (deployment.to_owned(), region.to_owned());
        let &(_, unit_bytes, part_bytes) = self.hosts.get(&key)?;
        let count = u32::try_from(unit_bytes.checked_div(part_bytes)?).ok()?;
        Some((count, part_bytes))
    }

    /// Where the parts of the host region `region` of `deployment` lie, as
    /// far as this server knows, and how many parts a unit has.
    fn part_hosts(
        &self,
        deployment: &str,
        session: Option<PoolSession>,
        region: &str,
    ) -> PartHosts {
        let Some((count, part_bytes)) = self.host_parts(deployment, region) else {
            return (0, Vec::new());
        };

        let mut hosts: Vec<(u32, Option<String>, u64)> = self
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|((_, _, part), held)| (*part, None, held.bytes))
            .collect();
        let engines: Vec<&Engine> = self
            .open
            .iter()
            .map(|(engine, (_, pool))| (engine, *pool))
            .chain(self.gone.iter().map(|(engine, pool)| (engine, *pool)))
            .filter(|((of, ..), pool)| of == deployment && session.is_none_or(|of| of == *pool))
            .map(|(engine, _)| engine)
            .collect();
        let elsewhere: BTreeSet<(u32, String)> = engines
            .into_iter()
            .filter_map(|engine| self.remote.get(engine))
            .flat_map(|parts| parts.iter().cloned())
            .filter(|(part, _)| *part < count && !hosts.iter().any(|(held, ..)| held == part))
            .collect();
        hosts.extend(
            elsewhere
                .into_iter()
                .map(|(part, endpoint)| (part, Some(endpoint), part_bytes)),
        );
        (count, hosts)
    }

    /// Where the host parts `named` of the host region `region` of `deployment` lie.
    fn parts_at(
        &self,
        deployment: &str,
        session: Option<PoolSession>,
        region: &str,
        named: &[HostPart],
    ) -> PartHosts {
        if named.is_empty() {
            return self.part_hosts(deployment, session, region);
        }
        let Some((count, part_bytes)) = self.host_parts(deployment, region) else {
            return (0, Vec::new());
        };

        let placed = |(host, part): &HostPart| {
            let place = (
                deployment.to_owned(),
                region.to_owned(),
                host.clone(),
                *part,
            );
            let rank = self.places.get(&place)?;
            let bytes = match &rank.endpoint {
                None => {
                    let held = (deployment.to_owned(), region.to_owned(), *part);
                    self.parts.get(&held)?.bytes
                }
                Some(_) => part_bytes,
            };
            Some((*part, rank.endpoint.clone(), bytes))
        };
        let parts = named
            .iter()
            .filter(|(_, part)| *part < count)
            .filter_map(placed)
            .collect();
        (count, parts)
    }

    /// The ranks of a deployment's memory that placed a region's units,
    /// by rank index, with where their units lie.
    fn ranks(&self, deployment: &str, region: &str, memory: &str) -> BTreeMap<u32, &handoff::Rank> {
        self.places
            .iter()
            .filter(|((of, name, at, _), _)| of == deployment && name == region && at == memory)
            .map(|((_, _, _, rank), placed)| (*rank, placed))
            .collect()
    }

    /// A pool's task starts: a transfer goes to the Transfer Servers of the
    /// hosts its destinations lie on, a prefetch from the remote store and
    /// a put to the connector; whatever cannot run ends at once as failed.
    fn start_pool_task(
        &mut self,
        session: Session,
        task: PoolTask,
        copies: Vec<polling::Copy>,
        connector_connected: bool,
    ) -> Option<Dispatch> {
        let number = self.next;
        self.next += 1;
        let keys: Vec<(Key, bool)> = copies
            .iter()
            .filter_map(|copy| copy.key.map(|key| (key, true)))
            .collect();
        let deployment = session.0.clone();
        let running = Running::new(session.clone(), task, keys);
        self.running.insert(number, running);
        let started = if copies.iter().all(|copy| copy.key.is_none()) {
            self.transfer_blocks(&session, number, &copies)
        } else if copies.iter().all(|copy| copy.reads.is_empty()) {
            // Copies that read nothing are a prefetch's from the remote store.
            self.move_pages(&session, number, &copies, false, connector_connected)
        } else {
            self.move_pages(&session, number, &copies, true, connector_connected)
        };
        match started {
            Ok(Some(dispatch)) => Some(dispatch),
            // Nothing to move: the task has ended.
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                tracing::warn!(deployment, %reason, "a buffer pool task cannot run");
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// Builds transfer spans across local and remote Transfer Servers for a pool task.
    fn transfer_blocks(
        &mut self,
        session: &Session,
        number: u64,
        copies: &[polling::Copy],
    ) -> Result<Option<Dispatch>, String> {
        let deployment = session.0.as_str();
        let mut tasks: BTreeMap<Option<String>, Vec<(Span, Here)>> = BTreeMap::new();
        for polling::Copy {
            reads,
            writes,
            from: (from, _),
            to: (to, _),
            ..
        } in copies
        {
            let Some(to) = to.first() else {
                // The slot row: memory of the ranks' own processes.
                continue;
            };
            let (reads, writes) = (
                self.runs(deployment, reads)?,
                self.runs(deployment, writes)?,
            );
            for write in &writes {
                let (region, first, count) = write;
                let read = match (reads.iter().find(|read| *read == write), reads.as_slice()) {
                    (Some(read), _) | (None, [read]) => read,
                    _ => return Err(format!("no run the copy reads fills {region}'s")),
                };
                let (source_region, source_first, source_count) = read;
                if source_count != count {
                    return Err(format!(
                        "{count} units of {region} would hold {source_count} of {source_region}"
                    ));
                }

                // The content is read from a memory that holds it and whose
                // ranks placed the region's units.
                let destinations = self.ranks(deployment, region, to);
                let source = from
                    .iter()
                    .map(|memory| (memory, self.ranks(deployment, source_region, memory)))
                    .find(|(_, sources)| !sources.is_empty());
                let Some((from, sources)) = source else {
                    if destinations.is_empty() && read == write {
                        continue;
                    }
                    return Err(format!(
                        "no rank of a memory that holds {source_region}'s units placed them"
                    ));
                };
                if destinations.is_empty() {
                    return Err(format!("no rank of {to} placed the units of {region}"));
                }
                for (rank, destination) in destinations {
                    let source = sources.get(&rank).ok_or_else(|| {
                        format!("rank {rank} of {from} placed no unit of {source_region}")
                    })?;
                    let (source_at, at) = (&source.endpoint, &destination.endpoint);
                    let firsts = (*source_first, *first);
                    for mut span in spans(&source.runs, &destination.runs, firsts, *count)? {
                        let here = match (source_at, at) {
                            (source_at, at) if source_at == at => Here::Neither,
                            // A media deployment's products cross hosts over NIXL.
                            (Some(endpoint), _) => {
                                span.source = Region::Remote {
                                    endpoint: endpoint.clone(),
                                    region: Box::new(span.source),
                                    transport: evoserve::kv::Transport::Nixl,
                                };
                                Here::Neither
                            }
                            (None, _) => Here::Source(evoserve::kv::Transport::Nixl),
                        };
                        tasks.entry(at.clone()).or_default().push((span, here));
                    }
                }
            }
        }
        Ok(self.prepare_transfer(session, number, tasks))
    }

    /// Records the waiting count for `tasks` and packages local/remote transfers into a
    /// [`Dispatch::Transfer`], or returns `None` if there is nothing to transfer.
    fn prepare_transfer(
        &mut self,
        session: &Session,
        number: u64,
        mut tasks: BTreeMap<Option<String>, Vec<(Span, Here)>>,
    ) -> Option<Dispatch> {
        if tasks.is_empty() {
            return None;
        }
        let local = tasks
            .remove(&None)
            .map(|spans| spans.into_iter().map(|(span, _)| span).collect());
        let remote: Vec<(String, Vec<(Span, Here)>)> = tasks
            .into_iter()
            .filter_map(|(endpoint, spans)| endpoint.map(|endpoint| (endpoint, spans)))
            .collect();
        let parts = remote.len() + usize::from(local.is_some());
        if let Some(running) = self.running.get_mut(&number) {
            running.waiting = parts;
        }
        Some(Dispatch::Transfer {
            session: session.clone(),
            number,
            local,
            remote: RemoteTransfers(remote),
        })
    }

    /// A prefetch's or a put's pages as one connector task per part of the host region.
    fn move_pages(
        &mut self,
        session: &Session,
        number: u64,
        copies: &[polling::Copy],
        upload: bool,
        connector_connected: bool,
    ) -> Result<Option<Dispatch>, String> {
        if !connector_connected {
            return Err("no connector is connected".into());
        }
        let deployment = session.0.as_str();
        // The engine whose session submitted the task: where its ranks' parts lie.
        let engine = self.running.get(&number).map(|running| running.task.0.0);
        // Per part of this host, its pool and its pages with the copy each is
        // of; per other host, the same per region and part.
        let mut pages: BTreeMap<u64, Pages> = BTreeMap::new();
        let mut elsewhere: BTreeMap<String, BTreeMap<(String, u32), Pages>> = BTreeMap::new();
        for (index, copy) in copies.iter().enumerate() {
            let polling::Copy {
                key,
                writes,
                from: (_, holding),
                to: (_, filled),
                ..
            } = copy;
            let (Some(key), Some(page)) = (key, writes.first()) else {
                continue;
            };
            let (region, first, count) = &self.units(deployment, page)?;
            let named = if upload { holding } else { filled };
            let (parts, mut hosts) = self.parts_at(deployment, engine, region, named);
            if parts == 0 {
                return Err(format!("{region} is no host region of {deployment}"));
            }
            if !upload && hosts.len() < named.len() {
                return Err(format!(
                    "a part of {region} the copy fills is placed nowhere"
                ));
            }
            if upload && !named.is_empty() {
                one_of_each(&mut hosts);
            }
            if let Some(part) = (0..parts).find(|part| hosts.iter().all(|(at, ..)| at != part)) {
                return Err(format!(
                    "part {part} of {region} lies on no host this server knows"
                ));
            }
            for (part, host, _) in hosts {
                let (keys, of) = match host {
                    None => {
                        let held = (deployment.to_owned(), region.clone(), part);
                        let Some(pool) = self.parts.get(&held).map(|held| held.pool) else {
                            continue;
                        };
                        pages.entry(pool).or_default()
                    }
                    Some(endpoint) => elsewhere
                        .entry(endpoint)
                        .or_default()
                        .entry((region.clone(), part))
                        .or_default(),
                };
                for unit in 0..*count {
                    keys.push((unit_key(key, unit), first + unit));
                    of.push(index);
                }
            }
        }
        if pages.is_empty() && elsewhere.is_empty() {
            return Ok(None);
        }

        let parts = pages.len() + elsewhere.values().map(BTreeMap::len).sum::<usize>();
        if let Some(running) = self.running.get_mut(&number) {
            running.waiting = parts;
        }
        for (endpoint, remote_parts) in elsewhere {
            let remote_parts: Vec<(String, u32, Pages)> = remote_parts
                .into_iter()
                .map(|((region, part), pages)| (region, part, pages))
                .collect();
            let keys: Vec<Vec<usize>> = remote_parts
                .iter()
                .map(|(.., (_, of))| of.clone())
                .collect();
            // A connector's task cannot be cancelled, so its helper has no stop.
            let started = hosts::pages_at(
                (self.thread.notifier(), self.secrets.clone()),
                number,
                endpoint,
                (session.clone(), upload),
                remote_parts,
            );
            if let Err(error) = started {
                tracing::warn!(deployment, %error, "pages on another host cannot be moved");
                for keys in keys {
                    self.pool_pages_moved(number, &keys, &[]);
                }
            }
        }
        let local = pages
            .into_iter()
            .map(|(pool, (pages, keys))| (pool, pages, keys))
            .collect();
        Ok(Some(Dispatch::Pages {
            number,
            upload,
            local,
        }))
    }

    /// A pool's task is past its deadline or its session closed: cancels remote helpers and
    /// returns the task number so the caller can cancel any local transfer task.
    fn stop_pool_task(&mut self, deployment: &str, task: PoolTask) -> Option<u64> {
        let (number, running) = self
            .running
            .iter_mut()
            .find(|(_, running)| running.session.0 == deployment && running.task == task)?;
        running.stopped = true;
        for cancel in &running.cancels {
            cancel.stop();
        }
        Some(*number)
    }
}

/// The key of unit `unit` of a block of `key` in the remote store: the
/// block's key for its first unit, and a key derived from it for each other
/// one, so that every unit is one object of the store.
fn unit_key(key: &Key, unit: u32) -> Key {
    if unit == 0 {
        return *key;
    }
    let mut digest = storage::key::Digest::new(b"evoserve block unit");
    digest.bytes(&key.0);
    digest.number(u64::from(unit));
    digest.key()
}

/// What a part of a host region is to the connector: a pool of pages of one
/// unit's bytes of the part each, whose layout is the region's name, so
/// that a region of one name on every host stores its blocks under the same
/// objects.
fn part_shape(region: &str, rank: u32, bytes: u64) -> PageShape {
    let mut layout = storage::key::Digest::new(b"evoserve host region");
    layout.text(region);
    PageShape {
        layout: layout.key(),
        kv_head_offset: rank,
        kv_head_count: 1,
        page_bytes: bytes,
    }
}

/// Spans that copy `count` units from the runs of one memory (`from`),
/// from unit `firsts.0` on, into the runs of another (`to`), from unit
/// `firsts.1` on: per field the destination holds, one span per stretch of
/// units one run of each holds.
fn spans(
    from: &[UnitRun],
    to: &[UnitRun],
    firsts: (u32, u32),
    count: u32,
) -> Result<Vec<Span>, String> {
    let from = handoff::RunIndex::new(from);
    let to = handoff::RunIndex::new(to);
    spans_indexed(&from, &to, firsts, count)
}

/// [`spans`] over pre-indexed runs so callers copying many unit pairs across segmented ranks
/// resolve each stretch in O(log segments) instead of rescanning every run per unit.
fn spans_indexed(
    from: &handoff::RunIndex<'_>,
    to: &handoff::RunIndex<'_>,
    (source_first, first): (u32, u32),
    count: u32,
) -> Result<Vec<Span>, String> {
    let fields = to.fields();
    let mut spans = Vec::new();
    for field in fields {
        let mut done = 0;
        while done < count {
            let (read, unit) = (source_first + done, first + done);
            let (Some(source), Some(destination)) = (from.find(field, read), to.find(field, unit))
            else {
                return Err(format!(
                    "unit {read}'s {field}, or unit {unit}'s it fills, lies in no run of its rank"
                ));
            };
            if source.bytes != destination.bytes {
                return Err(format!(
                    "the ranks hold {field} at {} and {} bytes a unit",
                    source.bytes, destination.bytes
                ));
            }
            let stretch = (count - done)
                .min(source.first + source.count - read)
                .min(destination.first + destination.count - unit);
            spans.push(Span {
                source: Region::Tensor {
                    key: source.key,
                    at: Some(source.location),
                },
                source_offset: source.offset + u64::from(read - source.first) * source.bytes,
                destination: Region::Tensor {
                    key: destination.key,
                    at: Some(destination.location),
                },
                destination_offset: destination.offset
                    + u64::from(unit - destination.first) * destination.bytes,
                bytes: u64::from(stretch) * source.bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            });
            done += stretch;
        }
    }
    Ok(spans)
}

/// Keeps of the parts `hosts` states one of each part index, this host's
/// where it holds one: the parts a read of a copy all of them hold takes.
fn one_of_each(hosts: &mut Vec<PartHost>) {
    hosts.sort_by_key(|(part, at, _)| (*part, at.is_some()));
    hosts.dedup_by_key(|(part, ..)| *part);
}
