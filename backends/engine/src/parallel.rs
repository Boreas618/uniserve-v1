//! Cross-rank coordination off the device: the host collectives of a rank group.
//!
//! A [`HostGroup`] connects every member of a rank group to every other member once, when the
//! group forms, and runs small host-side collectives over those connections: byte gathers,
//! fixed-width record gathers, byte broadcasts and integer reductions. It carries startup
//! agreement (block sizes, cache capacity, slot fits), the comparison of the ranks' buckets,
//! warm-up broadcasts, the bootstrap bytes of device communicators (NCCL unique ids) and an expert
//! union's agreement on each step. Device collectives never use it.
//!
//! **Connections.** Every pair of members holds one connection of the workspace's framed kind
//! (`service::Connection`). Two members that are threads of one process are connected by a socket
//! pair the process creates ([`HostGroup::local`]): nothing outside the process can reach it, and
//! no listener exists for it. Two members of different processes, which a group whose ranks span
//! several hosts has, are connected over TCP ([`HostGroup::world`]).
//!
//! **Forming a group across processes.** The process that holds member 0 serves the group's
//! rendezvous on the listener its daemon reserved before the process existed, so the endpoint
//! every process was given is live from the start. Every other process binds a listener of its
//! own before it announces it, connects to the rendezvous once and states the members it holds
//! and that listener ([`Formation::Join`]). Once every member is stated, the rendezvous responds
//! every process with the endpoint of each member's process ([`Formation::Table`]). Each member
//! then connects once to every lower member another process holds, opening the connection with
//! the two members it joins ([`Formation::Pair`]), and each process accepts the connections of
//! the higher members on its listener. A process connects on a thread of its own while it
//! accepts, so no two processes wait on each other's backlog. Every frame states the build, the
//! epoch and which of the epoch's groups forms (its serving ranks, or one verifier group's): a
//! frame of another build, epoch or group fails the formation by name. A connection whose
//! first frame is no frame of the formation is closed, and it holds up nothing: the formation
//! reads every connection as its bytes arrive.
//!
//! **Waits.** The formation waits for processes that may not exist yet, so it is bounded by the
//! epoch's join bound (`worker_config.join_timeout`). Once formed, a collective waits for the
//! other members without a bound of its own: a member whose process exits closes its
//! connections, and a TCP connection fails once the peer's host stops responding
//! (`service::Liveness`), so the collective fails with the connection.
//!
//! **Collective ordering.** Every member must call the same collectives in the same order, and one
//! member runs one collective at a time. A collective queues its sends on every connection and
//! reads the others' values while the sends drain, so members that send to each other at once
//! never wait on one another, whatever the size of the values.

use std::net::TcpListener;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ops::collective::Meeting;
use serde::{Deserialize, Serialize};
use service::{Connection, Endpoint, Listener, lock, poll_fd, readable_fd, wait_until};

use crate::error::{Error, Result};
use crate::process::control::host::{CancelSignal, current_cancel};

/// Shared lock-free abort signal for all local members of one [`HostGroup`].
///
/// Dropping the write end of the internal `UnixStream` pair delivers an immediate level-triggered
/// `POLLHUP` wakeup to every sibling thread sleeping inside `wait_until` without touching
/// [`HostGroup::peers`] (avoiding lock inversion while a sibling holds its peer connections).
struct AbortSignal {
    aborted: AtomicBool,
    wake_read: UnixStream,
    wake_write: Mutex<Option<UnixStream>>,
}

impl AbortSignal {
    fn new() -> Result<Self> {
        let (wake_read, wake_write) = UnixStream::pair()
            .map_err(|error| Error::transport_source("a host group's abort wake pipe", error))?;
        wake_read.set_nonblocking(true).map_err(|error| {
            Error::transport_source("configuring a host group's abort wake pipe", error)
        })?;
        Ok(Self {
            aborted: AtomicBool::new(false),
            wake_read,
            wake_write: Mutex::new(Some(wake_write)),
        })
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn wake_fd(&self) -> RawFd {
        self.wake_read.as_raw_fd()
    }

    fn trigger(&self) {
        self.aborted.store(true, Ordering::Release);
        let _ = lock(&self.wake_write).take();
    }
}

/// The meeting of `ranks` ranks of this process before each device launch in which they wait
/// for one another ([`Meeting`]), ended when the epoch of the calling thread is cancelled: a rank
/// of an epoch that stops does not come, and the ranks waiting for it must not wait on.
pub(crate) fn meeting(ranks: usize) -> Arc<Meeting> {
    let meeting = Meeting::new(ranks);

    if let Some(cancel) = current_cancel() {
        let ended = Arc::downgrade(&meeting);
        cancel.on_cancel(move || {
            if let Some(meeting) = ended.upgrade() {
                meeting.end("the epoch of the group's ranks was cancelled");
            }
        });
    }
    meeting
}

/// Zero-syscall in-process fixed-width all-gather for [`HostGroup::local`].
///
/// Replaces per-step Unix-socket framing and `poll(2)` syscalls on in-process expert unions with
/// a double-buffered shared memory gather woken immediately on [`HostGroup::abort`] or epoch
/// cancellation.
struct LocalGather {
    size: usize,
    state: Mutex<LocalGatherState>,
    ready: Condvar,
}

struct LocalGatherState {
    round: u64,
    arrived: usize,
    width: usize,
    aborted: bool,
    /// Double-buffered gather payloads indexed by `round & 1`.
    slots: [Vec<u8>; 2],
    /// Remaining readers for each slot; a round never overwrites a slot until every prior reader
    /// has copied its output out.
    slot_readers: [usize; 2],
}

impl LocalGather {
    fn new(size: usize) -> Arc<Self> {
        let gather = Arc::new(Self {
            size,
            state: Mutex::new(LocalGatherState {
                round: 0,
                arrived: 0,
                width: 0,
                aborted: false,
                slots: [Vec::new(), Vec::new()],
                slot_readers: [0, 0],
            }),
            ready: Condvar::new(),
        });
        if let Some(cancel) = current_cancel() {
            let weak = Arc::downgrade(&gather);
            cancel.on_cancel(move || {
                if let Some(gather) = weak.upgrade() {
                    gather.abort();
                }
            });
        }
        gather
    }

    fn abort(&self) {
        let mut state = lock(&self.state);
        state.aborted = true;
        self.ready.notify_all();
    }

    fn all_gather_fixed(
        &self,
        rank: usize,
        abort: &AbortSignal,
        local: &[u8],
        records: &mut [u8],
    ) -> Result<()> {
        let width = local.len();
        let cancel = current_cancel();
        let mut state = lock(&self.state);

        // Wait if the slot for `state.round` still has slow readers from `round - 2`.
        loop {
            if state.aborted || abort.is_aborted() {
                return Err(Error::transport("host group aborted"));
            }
            if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::transport("epoch shutting down"));
            }
            let slot = (state.round & 1) as usize;
            if state.slot_readers[slot] == 0 {
                break;
            }
            state = service::wait(&self.ready, state);
        }

        let my_round = state.round;
        let slot = (my_round & 1) as usize;
        if state.arrived == 0 {
            state.width = width;
            let total = self.size * width;
            if state.slots[slot].len() != total {
                state.slots[slot].resize(total, 0);
            }
        } else if state.width != width {
            state.aborted = true;
            self.ready.notify_all();
            return Err(Error::transport(format!(
                "host group member {rank} sent a record of width {width}, expected {}",
                state.width
            )));
        }

        state.slots[slot][rank * width..(rank + 1) * width].copy_from_slice(local);
        state.arrived += 1;

        if state.arrived == self.size {
            state.arrived = 0;
            state.round += 1;
            state.slot_readers[slot] = self.size - 1;
            records.copy_from_slice(&state.slots[slot]);
            self.ready.notify_all();
            return Ok(());
        }

        while state.round == my_round {
            if state.aborted || abort.is_aborted() {
                return Err(Error::transport("host group aborted"));
            }
            if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::transport("epoch shutting down"));
            }
            state = service::wait(&self.ready, state);
        }

        records.copy_from_slice(&state.slots[slot]);
        state.slot_readers[slot] = state.slot_readers[slot].saturating_sub(1);
        if state.slot_readers[slot] == 0 {
            self.ready.notify_all();
        }
        Ok(())
    }
}

/// One member's connections to every other member of a group.
pub(crate) struct HostGroup {
    /// This member's index in the group.
    rank: usize,
    /// How many members the group has.
    size: usize,
    /// The connection to each member by index; `None` at this member's own index. One collective
    /// holds them at a time.
    peers: Mutex<Vec<Option<Connection>>>,
    /// Shared local abort signal for this group's members; triggering it wakes every sibling rank
    /// currently blocked inside a collective without affecting any other epoch slot or host group.
    abort: Arc<AbortSignal>,
    /// Per-member high-water mark (`round + 1`) recording that member `i` has already entered
    /// `round` or had an `expert_join(round)` claimed for delivery by another local union member.
    /// Shared across all local members of the group to prevent redundant `N*(N-1)` join broadcasts.
    peer_rounds: Arc<[AtomicU64]>,
    /// Zero-syscall in-process fixed-width gather when every member of the group lives in this
    /// process ([`HostGroup::local`]); `None` for cross-process [`HostGroup::world`] groups.
    local_gather: Option<Arc<LocalGather>>,
    /// Where the group's members in this process meet before each device launch in which they
    /// wait for one another ([`HostGroup::meeting`]); shared by them.
    meeting: Arc<Meeting>,
}

/// The [`Rendezvous::formation`] of the group an epoch's serving ranks form.
pub(crate) const SERVING: u64 = 0;

/// Where the members of a group whose ranks span several processes meet, and what admits a
/// process there.
pub(crate) struct Rendezvous {
    /// The socket the daemon reserved for the rendezvous, which the process that holds member 0
    /// inherited and serves; `None` in every other process.
    pub(crate) listener: Option<TcpListener>,
    /// The rendezvous's endpoint, as every process of the group was given it (`host:port`).
    pub(crate) endpoint: String,
    /// The epoch the group's ranks serve, by the engine number of its scheduler node: a frame of
    /// another epoch is refused.
    pub(crate) epoch: u64,
    /// Which group of the epoch's ranks forms here: [`SERVING`] for the serving ranks, and a
    /// distinct formation number for auxiliary verification groups, so a process of an ended group
    /// that reaches a later group's rendezvous is refused rather than taken for one of its
    /// members.
    pub(crate) formation: u64,
    /// How long the processes wait for one another to form the group
    /// (`worker_config.join_timeout`).
    pub(crate) timeout: Duration,
}

impl HostGroup {
    /// Every member of a group of `size` members that are all threads of this process, in member
    /// order: each pair of members is connected by a socket pair. A group of one member has no
    /// connection: a rank that serves alone still agrees its block size and slot count over a
    /// group, so capacity fitting takes one shape for every deployment size.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a group of no member, and a transport error when a socket pair
    /// cannot be made.
    pub(crate) fn local(size: usize) -> Result<Vec<Self>> {
        if size == 0 {
            return Err(Error::Invalid(
                "a host group has at least one member".into(),
            ));
        }

        let abort = Arc::new(AbortSignal::new()?);
        let peer_rounds: Arc<[AtomicU64]> = (0..size).map(|_| AtomicU64::new(0)).collect();
        let local_gather = LocalGather::new(size);
        let meeting = meeting(size);
        Ok(socket_pairs(size)?
            .into_iter()
            .enumerate()
            .map(|(rank, peers)| Self {
                rank,
                size,
                peers: Mutex::new(peers),
                abort: Arc::clone(&abort),
                peer_rounds: Arc::clone(&peer_rounds),
                local_gather: Some(Arc::clone(&local_gather)),
                meeting: Arc::clone(&meeting),
            })
            .collect())
    }

    /// The members `held` of a group of `size` members whose others are held by other processes,
    /// in the order of `held`, formed at `rendezvous` (module documentation). Two members this
    /// process holds are connected by a socket pair.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `held` names a member outside the group or twice, or the
    /// rendezvous's listener is held by another process than member 0's; a transport error when
    /// the rendezvous cannot be reached, a frame of another build or epoch arrives, the processes
    /// state the members inconsistently, or the group does not form within the rendezvous's
    /// timeout.
    pub(crate) fn world(rendezvous: Rendezvous, held: &[usize], size: usize) -> Result<Vec<Self>> {
        let mut seen = vec![false; size];
        for &member in held {
            if member >= size || std::mem::replace(&mut seen[member], true) {
                return Err(Error::Invalid(format!(
                    "this process holds member {member} of a host group of {size} twice or \
                     outside it"
                )));
            }
        }
        if seen.first().copied() != Some(rendezvous.listener.is_some()) {
            return Err(Error::Invalid(
                "the process that holds the host group's first member serves its rendezvous, \
                 and only it"
                    .into(),
            ));
        }

        let deadline = Instant::now() + rendezvous.timeout;
        let identity = Identity {
            build: proto::ENGINE_BUILD.to_owned(),
            epoch: rendezvous.epoch,
            formation: rendezvous.formation,
        };
        let (listener, table) = match rendezvous.listener {
            Some(listener) => {
                let listener = Listener::from_tcp(listener).map_err(|error| {
                    Error::transport_source("the host group's rendezvous", error)
                })?;
                let table = serve(
                    &listener,
                    &rendezvous.endpoint,
                    &identity,
                    held,
                    size,
                    deadline,
                )?;
                (listener, table)
            }
            None => join(&rendezvous.endpoint, &identity, held, size, deadline)?,
        };

        // Each member's connections: socket pairs to the members held here, then the connections
        // dialled to and accepted from the members of other processes.
        let mut groups: Vec<Vec<Option<Connection>>> = Vec::with_capacity(held.len());
        for locals in socket_pairs(held.len())? {
            let mut peers: Vec<Option<Connection>> = (0..size).map(|_| None).collect();
            for (place, connection) in locals.into_iter().enumerate() {
                peers[held[place]] = connection;
            }
            groups.push(peers);
        }

        let slot_ctx = crate::process::control::host::EpochContext::current();
        let (dialled, accepted) = std::thread::scope(|scope| {
            let dialling = slot_ctx.spawn_scoped(scope, || dial(&table, &identity, held, deadline));
            let accepted = accept_pairs(&listener, &identity, held, size, deadline);
            let dialled = dialling
                .join()
                .map_err(|_| Error::Invariant("the host group's dialling panicked".into()))?;
            Ok::<_, Error>((dialled?, accepted?))
        })?;
        for (member, peer, connection) in dialled.into_iter().chain(accepted) {
            let place = held
                .iter()
                .position(|&held| held == member)
                .ok_or_else(|| {
                    Error::Invariant(format!("host group member {member} is not held here"))
                })?;
            groups[place][peer] = Some(connection);
        }

        let abort = Arc::new(AbortSignal::new()?);
        let peer_rounds: Arc<[AtomicU64]> = (0..size).map(|_| AtomicU64::new(0)).collect();
        let meeting = meeting(held.len());
        Ok(groups
            .into_iter()
            .zip(held)
            .map(|(peers, &rank)| Self {
                rank,
                size,
                peers: Mutex::new(peers),
                abort: Arc::clone(&abort),
                peer_rounds: Arc::clone(&peer_rounds),
                local_gather: None,
                meeting: Arc::clone(&meeting),
            })
            .collect())
    }

    /// This member's index.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// How many members the group has.
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Where the group's members in this process meet on the host before each device launch in
    /// which they wait for one another, as the members of an expert union do before each launch
    /// of their exchange (`ops::Context::set_exchange`); `None` for a group with one member in
    /// this process, which meets no one.
    pub(crate) fn meeting(&self) -> Option<Arc<Meeting>> {
        (self.meeting.ranks() > 1).then(|| Arc::clone(&self.meeting))
    }

    /// Aborts this host group's local members immediately, waking any sibling rank currently
    /// blocked in a collective or in the group's meeting without affecting any other epoch slot
    /// or host group.
    pub(crate) fn abort(&self) {
        self.abort.trigger();
        if let Some(gather) = &self.local_gather {
            gather.abort();
        }
        self.meeting.end("the host group of the ranks was aborted");
    }

    /// Returns whether [`HostGroup::abort`] has been triggered on this group.
    pub(crate) fn is_aborted(&self) -> bool {
        self.abort.is_aborted()
    }

    /// Marks this rank as having entered union step `round` so concurrent peers skip enqueueing a
    /// redundant `expert_join` for it.
    pub(crate) fn mark_round_entered(&self, round: u64) {
        if let Some(slot) = self.peer_rounds.get(self.rank) {
            slot.fetch_max(round.saturating_add(1), Ordering::AcqRel);
        }
    }

    /// Returns whether any peer other than `self.rank` has neither entered `round` nor been
    /// claimed for an `expert_join(round)` notification yet.
    pub(crate) fn any_peer_unnotified(&self, round: u64) -> bool {
        let target = round.saturating_add(1);
        self.peer_rounds
            .iter()
            .enumerate()
            .any(|(peer, slot)| peer != self.rank && slot.load(Ordering::Acquire) < target)
    }

    /// Atomically claims the right to enqueue `expert_join(round)` to `peer`.
    ///
    /// Returns `true` for at most one sender per `(peer, round)`, and `false` if `peer` already
    /// entered `round` itself or another peer already claimed `expert_join(round)` for `peer`.
    pub(crate) fn claim_peer_join(&self, peer: usize, round: u64) -> bool {
        let target = round.saturating_add(1);
        self.peer_rounds
            .get(peer)
            .is_some_and(|slot| slot.fetch_max(target, Ordering::AcqRel) < target)
    }

    /// Records that every peer has been notified for union step `round` (used after a broadcast
    /// join hook completes).
    pub(crate) fn mark_all_peers_notified(&self, round: u64) {
        let target = round.saturating_add(1);
        for slot in self.peer_rounds.iter() {
            slot.fetch_max(target, Ordering::AcqRel);
        }
    }

    /// Gathers `value` from every member and returns the values in member order.
    ///
    /// # Errors
    ///
    /// A transport error when a peer is lost.
    pub(crate) fn all_gather_bytes(&self, value: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut values = vec![Vec::new(); self.size()];
        values[self.rank] = value.to_vec();
        self.exchange(Some(value), None, |member, received| {
            values[member] = received;
            Ok(())
        })?;
        Ok(values)
    }

    /// Gathers one fixed-width record from every member into `records`, member-major.
    ///
    /// Every member passes a record of the same width.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `records` is not one record per member, and a transport error when
    /// a peer is lost or sends a record of another width.
    pub(crate) fn all_gather_fixed(&self, local: &[u8], records: &mut [u8]) -> Result<()> {
        let width = local.len();
        if records.len() != width * self.size() {
            return Err(Error::Invalid(format!(
                "a fixed host gather of {width}-byte records fills one record per member, not \
                 {} bytes",
                records.len()
            )));
        }

        if let Some(gather) = &self.local_gather {
            return gather.all_gather_fixed(self.rank, &self.abort, local, records);
        }

        records[self.rank * width..(self.rank + 1) * width].copy_from_slice(local);
        self.exchange(Some(local), None, |member, received| {
            if received.len() != width {
                return Err(Error::transport(format!(
                    "host group member {member} sent a record of another width"
                )));
            }
            records[member * width..(member + 1) * width].copy_from_slice(&received);
            Ok(())
        })
    }

    /// Gathers one fixed-width record from every member of `members` into `records` in `members`
    /// order (`0..members.len()`), exchanging frames only over the pairwise connections joining
    /// `members`.
    ///
    /// Disjoint subgroups of a [`HostGroup`] may call this concurrently and for different numbers
    /// of rounds without interfering on each other's connections.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `records` is not `local.len() * members.len()`, when `members`
    /// names an out-of-range or duplicate rank, or when this rank is not in `members`; a transport
    /// error when a peer is lost or sends a record of another width.
    pub(crate) fn all_gather_subgroup(
        &self,
        members: &[usize],
        local: &[u8],
        records: &mut [u8],
    ) -> Result<()> {
        let width = local.len();
        let expected = width
            .checked_mul(members.len())
            .ok_or_else(|| Error::Invalid("subgroup host gather byte length overflows".into()))?;
        if records.len() != expected {
            return Err(Error::Invalid(format!(
                "a fixed subgroup host gather of {width}-byte records fills {expected} bytes, not \
                 {} bytes",
                records.len()
            )));
        }

        let mut my_pos = None;
        for (pos, &member) in members.iter().enumerate() {
            if member >= self.size() {
                return Err(Error::Invalid(format!(
                    "subgroup member {member} is outside the host group of {}",
                    self.size()
                )));
            }
            if members[..pos].contains(&member) {
                return Err(Error::Invalid(format!(
                    "subgroup names member {member} more than once"
                )));
            }
            if member == self.rank {
                my_pos = Some(pos);
            }
        }
        let my_pos = my_pos.ok_or_else(|| {
            Error::Invalid(format!(
                "host group member {} is not in the subgroup",
                self.rank
            ))
        })?;

        records[my_pos * width..(my_pos + 1) * width].copy_from_slice(local);
        let others: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&member| member != self.rank)
            .collect();
        if self.abort.is_aborted() {
            return Err(Error::transport("host group aborted"));
        }
        if others.is_empty() {
            return Ok(());
        }

        self.exchange_peers(Some(local), &others, &others, |member, received| {
            if received.len() != width {
                return Err(Error::transport(format!(
                    "host group member {member} sent a record of another width"
                )));
            }
            let pos = members
                .iter()
                .position(|&m| m == member)
                .ok_or_else(|| Error::Invariant(format!("unexpected subgroup member {member}")))?;
            records[pos * width..(pos + 1) * width].copy_from_slice(&received);
            Ok(())
        })
    }

    /// Broadcasts member `root`'s bytes and returns them on every member. Only `root` supplies
    /// `value`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `root` is outside the group, when `root` supplies no value or when
    /// another member supplies one, and a transport error when the connection to `root` is lost.
    pub(crate) fn broadcast_bytes(&self, value: Option<&[u8]>, root: usize) -> Result<Vec<u8>> {
        if root >= self.size() {
            return Err(Error::Invalid(
                "broadcast root is outside the host group".into(),
            ));
        }
        if root == self.rank {
            let value = value
                .ok_or_else(|| Error::Invalid("the broadcast root must supply its value".into()))?;
            self.exchange(Some(value), Some(&[]), |_, _| Ok(()))?;
            return Ok(value.to_vec());
        }
        if value.is_some() {
            return Err(Error::Invalid(
                "only the broadcast root supplies a value".into(),
            ));
        }

        let mut broadcast = Vec::new();
        self.exchange(None, Some(&[root]), |_, received| {
            broadcast = received;
            Ok(())
        })?;
        Ok(broadcast)
    }

    /// Reduces every member's integers to their element-wise minimum, which every member returns.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] when the members pass different counts of values, and a transport
    /// error when a peer is lost.
    pub(crate) fn all_reduce_min(&self, values: &[i64]) -> Result<Vec<i64>> {
        let encoded: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut result = values.to_vec();
        for record in self.all_gather_bytes(&encoded)? {
            let other = decode_integers(&record)?;
            if other.len() != result.len() {
                return Err(Error::Invariant(format!(
                    "host group members reduce {} and {} values",
                    other.len(),
                    result.len()
                )));
            }
            for (value, other) in result.iter_mut().zip(other) {
                *value = (*value).min(other);
            }
        }
        Ok(result)
    }

    /// The core of every collective: sends `value`, when given, to every other member and takes
    /// one value from each member of `sources` (every other member when `None`) with `take`, all
    /// at once. Every send is queued and written as its socket takes it while the values of the
    /// others are read, so the members' sends never wait on each other's reads.
    fn exchange(
        &self,
        value: Option<&[u8]>,
        sources: Option<&[usize]>,
        take: impl FnMut(usize, Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        let all_others: Vec<usize> = (0..self.size)
            .filter(|&member| member != self.rank)
            .collect();
        let targets: &[usize] = if value.is_some() { &all_others } else { &[] };
        let sources: &[usize] = sources.unwrap_or(&all_others);
        self.exchange_peers(value, targets, sources, take)
    }

    /// Exchanges frames only with the specified `targets` (sends) and `sources` (receives) so
    /// disjoint subgroups can run independent collectives over their own pairwise connections.
    fn exchange_peers(
        &self,
        value: Option<&[u8]>,
        targets: &[usize],
        sources: &[usize],
        mut take: impl FnMut(usize, Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        if self.abort.is_aborted() {
            return Err(Error::transport("host group aborted"));
        }
        let mut peers = lock(&self.peers);
        let peer_count = peers.len();
        let mut want_write = vec![false; peer_count];
        if let Some(value) = value {
            let frame = BorrowedValue(value);
            for &member in targets {
                let connection = peers[member].as_mut().ok_or_else(|| {
                    Error::Invariant(format!("host group has no connection to {member}"))
                })?;
                connection
                    .send(&frame)
                    .map_err(|error| lost(member, error))?;
                want_write[member] = connection.wants_write();
            }
        }

        let mut waiting: Vec<usize> = sources.to_vec();
        let mut want_read = vec![false; peer_count];
        for &member in &waiting {
            want_read[member] = true;
        }
        let cancel = current_cancel();
        let mut descriptors: Vec<libc::pollfd> = Vec::with_capacity(peer_count + 2);

        loop {
            if self.abort.is_aborted() {
                return Err(Error::transport("host group aborted"));
            }
            if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::transport("epoch shutting down"));
            }
            // Every value that arrived whole is taken.
            let mut index = 0;
            while index < waiting.len() {
                let member = waiting[index];
                let connection = peers[member].as_mut().ok_or_else(|| {
                    Error::Invariant(format!("host group has no connection to {member}"))
                })?;
                match connection.try_recv::<Value>() {
                    Ok(Some(Value(received))) => {
                        take(member, received)?;
                        want_read[member] = false;
                        waiting.swap_remove(index);
                    }
                    Ok(None) => index += 1,
                    Err(error) => return Err(lost(member, error)),
                }
            }

            // Every send writes what its socket takes now.
            let mut writing = false;
            for &member in targets {
                if want_write[member]
                    && let Some(connection) = peers[member].as_mut()
                {
                    let flushed = connection
                        .try_flush()
                        .map_err(|error| lost(member, error))?;
                    want_write[member] = !flushed;
                    writing |= !flushed;
                }
            }
            if waiting.is_empty() && !writing {
                return Ok(());
            }

            // Sleep until a value can be read or a send can be written.
            descriptors.clear();
            for (member, peer) in peers.iter().enumerate() {
                let Some(connection) = peer.as_ref() else {
                    continue;
                };
                let mut events = 0;
                if want_read[member] {
                    events |= libc::POLLIN;
                }
                if want_write[member] {
                    events |= libc::POLLOUT;
                }
                if events != 0 {
                    descriptors.push(poll_fd(connection.as_raw_fd(), events));
                }
            }
            descriptors.push(readable_fd(self.abort.wake_fd()));
            if let Some(fd) = cancel.as_deref().and_then(CancelSignal::wake_fd) {
                descriptors.push(readable_fd(fd));
            }
            wait_until(&mut descriptors, None)
                .map_err(|error| Error::transport_source("waiting on a host group", error))?;
        }
    }
}

/// Borrowed slice frame for sends so collectives copy once (into the connection's outbox) rather
/// than cloning into an owned `Value` first.
struct BorrowedValue<'a>(&'a [u8]);

impl service::Message for BorrowedValue<'_> {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        Ok(self.0.to_vec())
    }

    fn decode(_payload: &[u8]) -> std::io::Result<Self> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "BorrowedValue is send-only",
        ))
    }
}

/// Sends `message` and flushes every queued byte on `connection` before `deadline`, preventing
/// handshake deadlocks when a non-blocking `send()` experiences a short write before the caller
/// waits for a reply (`POLLIN`).
fn deliver_until(
    connection: &mut Connection,
    message: &impl service::Message,
    deadline: Instant,
    what: &str,
) -> Result<()> {
    let cancel = current_cancel();
    connection
        .send(message)
        .map_err(|error| Error::transport_source(what, error))?;
    loop {
        if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport("epoch shutting down"));
        }
        if connection
            .try_flush()
            .map_err(|error| Error::transport_source(what, error))?
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(Error::transport(format!("{what} did not finish in time")));
        }
        let mut descriptors = Vec::with_capacity(2);
        descriptors.push(poll_fd(connection.as_raw_fd(), libc::POLLOUT));
        if let Some(fd) = cancel.as_deref().and_then(CancelSignal::wake_fd) {
            descriptors.push(readable_fd(fd));
        }
        wait_until(&mut descriptors, Some(deadline))
            .map_err(|error| Error::transport_source(what, error))?;
    }
}

/// One member's value in a collective: a frame whose payload is the value.
struct Value(Vec<u8>);

impl service::Message for Value {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        Ok(self.0.clone())
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        Ok(Self(payload.to_vec()))
    }
}

/// What every frame of a group's formation states: the build its process runs, since the
/// formation's frames and the collectives' values are this build's, the epoch, and which of the
/// epoch's groups forms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Identity {
    /// The process's build (`proto::ENGINE_BUILD`).
    build: String,
    /// The engine number of the epoch's scheduler node.
    epoch: u64,
    /// The group of the epoch's ranks ([`Rendezvous::formation`]).
    formation: u64,
}

/// A frame of a group's formation across processes, in MessagePack (module documentation).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum Formation {
    /// A process's statement at the rendezvous: the members it holds, and the endpoint its
    /// listener accepts their peers' connections at, bound before it is stated.
    Join {
        identity: Identity,
        members: Vec<u32>,
        endpoint: String,
    },
    /// The rendezvous's response to every process: the endpoint of each member's process, by
    /// member.
    Table { endpoints: Vec<String> },
    /// The first frame of a connection between members of two processes: member `from` dialled
    /// member `to`, the lower of the two.
    Pair {
        identity: Identity,
        from: u32,
        to: u32,
    },
}

impl service::Message for Formation {
    /// A table states one endpoint per member; a longer frame is no frame of a formation.
    const MAX_BYTES: usize = 1 << 20;

    fn encode(&self) -> std::io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

/// Refuses `identity` when it is not `ours`: a process of another build, epoch or group.
fn same_epoch(identity: &Identity, ours: &Identity) -> Result<()> {
    if identity == ours {
        return Ok(());
    }
    Err(Error::transport(format!(
        "a process of build {} and epoch {} (group {}) reached the host group of build {} and \
         epoch {} (group {})",
        identity.build, identity.epoch, identity.formation, ours.build, ours.epoch, ours.formation
    )))
}

/// Serves the rendezvous on `listener`, as the process holding the members `held` (member 0
/// among them) at `endpoint`: accepts every other process's statement until every member of the
/// group's `size` is stated once, then responds to each with the table, which it returns.
fn serve(
    listener: &Listener,
    endpoint: &str,
    identity: &Identity,
    held: &[usize],
    size: usize,
    deadline: Instant,
) -> Result<Vec<String>> {
    let mut endpoints: Vec<Option<String>> = (0..size).map(|_| None).collect();
    for &member in held {
        endpoints[member] = Some(endpoint.to_owned());
    }
    let mut stated = held.len();
    let mut joined: Vec<Connection> = Vec::new();

    gather(
        listener,
        deadline,
        "the processes of the host group stating their members",
        stated == size,
        |connection, frame| {
            let Formation::Join {
                identity: theirs,
                members,
                endpoint,
            } = frame
            else {
                return Err(Error::transport(
                    "a process opened the host group's rendezvous with no statement of members",
                ));
            };
            same_epoch(&theirs, identity)?;
            for member in members {
                let slot = usize::try_from(member)
                    .ok()
                    .and_then(|member| endpoints.get_mut(member))
                    .ok_or_else(|| {
                        Error::transport(format!(
                            "a process states member {member} of a host group of {size}"
                        ))
                    })?;
                if slot.replace(endpoint.clone()).is_some() {
                    return Err(Error::transport(format!(
                        "two processes state host group member {member}"
                    )));
                }
                stated += 1;
            }
            joined.push(connection);
            Ok(stated == size)
        },
    )?;

    let table: Vec<String> = endpoints.into_iter().flatten().collect();
    let response = Formation::Table {
        endpoints: table.clone(),
    };
    for mut connection in joined {
        deliver_until(
            &mut connection,
            &response,
            deadline,
            "responding to a host group's process",
        )?;
    }
    Ok(table)
}

/// Joins the rendezvous at `endpoint` as the process holding the members `held`: binds a listener
/// on the interface the rendezvous is reached through, states it with the members, and returns it
/// with the table the rendezvous responds.
fn join(
    endpoint: &str,
    identity: &Identity,
    held: &[usize],
    size: usize,
    deadline: Instant,
) -> Result<(Listener, Vec<String>)> {
    let rendezvous: Endpoint = endpoint.parse().map_err(|error| {
        Error::transport_source(
            format!("the host group's rendezvous {endpoint}"),
            std::io::Error::from(error),
        )
    })?;
    let mut connection = Connection::connect(&rendezvous).map_err(|error| {
        Error::transport_source(
            format!("reaching the host group's rendezvous at {endpoint}"),
            error,
        )
    })?;
    let interface = connection
        .local_addr()
        .ok_or_else(|| Error::transport("the host group's rendezvous is reached over no TCP"))?
        .ip();
    let listener = Listener::bind(&Endpoint::tcp(std::net::SocketAddr::new(interface, 0)))
        .map_err(|error| Error::transport_source("the host group's listener", error))?;

    let members = held
        .iter()
        .map(|&member| {
            u32::try_from(member)
                .map_err(|_| Error::Invalid("a host group member beyond u32".into()))
        })
        .collect::<Result<Vec<u32>>>()?;
    deliver_until(
        &mut connection,
        &Formation::Join {
            identity: identity.clone(),
            members,
            endpoint: listener.endpoint().to_string(),
        },
        deadline,
        "stating this process's members",
    )?;

    let cancel = current_cancel();
    let response = loop {
        if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport("epoch shutting down"));
        }
        if let Some(frame) = connection
            .try_recv::<Formation>()
            .map_err(|error| Error::transport_source("awaiting the host group's table", error))?
        {
            break frame;
        }
        if Instant::now() >= deadline {
            return Err(Error::transport(format!(
                "the host group's rendezvous at {endpoint} responded with no table in time"
            )));
        }
        let mut descriptors = Vec::with_capacity(2);
        descriptors.push(readable_fd(connection.as_raw_fd()));
        if let Some(fd) = cancel.as_deref().and_then(CancelSignal::wake_fd) {
            descriptors.push(readable_fd(fd));
        }
        wait_until(&mut descriptors, Some(deadline))
            .map_err(|error| Error::transport_source("awaiting the host group's table", error))?;
    };
    let Formation::Table { endpoints } = response else {
        return Err(Error::transport(
            "the host group's rendezvous responded with no table",
        ));
    };
    if endpoints.len() != size {
        return Err(Error::transport(format!(
            "the host group's table names {} members of {size}",
            endpoints.len()
        )));
    }
    Ok((listener, endpoints))
}

/// Connects each member of `held` to every lower member of another process, at that process's
/// endpoint in `table`, and opens each connection with its pair: `(member, peer, connection)`,
/// the member held here first.
fn dial(
    table: &[String],
    identity: &Identity,
    held: &[usize],
    deadline: Instant,
) -> Result<Vec<(usize, usize, Connection)>> {
    let cancel = current_cancel();
    let mut dialled = Vec::new();
    for &from in held {
        for to in (0..from).filter(|to| !held.contains(to)) {
            if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::transport("epoch shutting down"));
            }
            if Instant::now() >= deadline {
                return Err(Error::transport(format!(
                    "connecting to host group member {to} did not end in time"
                )));
            }
            let endpoint: Endpoint = table[to].parse().map_err(|error| {
                Error::transport_source(
                    format!("host group member {to}'s endpoint {}", table[to]),
                    std::io::Error::from(error),
                )
            })?;
            let mut connection = Connection::connect(&endpoint).map_err(|error| {
                Error::transport_source(format!("connecting to host group member {to}"), error)
            })?;
            deliver_until(
                &mut connection,
                &Formation::Pair {
                    identity: identity.clone(),
                    from: from as u32,
                    to: to as u32,
                },
                deadline,
                &format!("joining host group member {to}"),
            )?;
            dialled.push((from, to, connection));
        }
    }
    Ok(dialled)
}

/// Accepts on `listener`, for each member of `held`, the connection of every higher member of a
/// group of `size` that another process holds: `(member, peer, connection)`, the member held here
/// first, as [`dial`] returns them.
fn accept_pairs(
    listener: &Listener,
    identity: &Identity,
    held: &[usize],
    size: usize,
    deadline: Instant,
) -> Result<Vec<(usize, usize, Connection)>> {
    let expected: usize = held
        .iter()
        .map(|&to| (to + 1..size).filter(|from| !held.contains(from)).count())
        .sum();
    let mut accepted: Vec<(usize, usize, Connection)> = Vec::with_capacity(expected);

    gather(
        listener,
        deadline,
        "the host group's members connecting",
        expected == 0,
        |connection, frame| {
            let Formation::Pair {
                identity: theirs,
                from,
                to,
            } = frame
            else {
                return Err(Error::transport(
                    "a member's connection opened with no statement of its pair",
                ));
            };
            same_epoch(&theirs, identity)?;
            let (from, to) = (from as usize, to as usize);
            if !held.contains(&to) || held.contains(&from) || from <= to || from >= size {
                return Err(Error::transport(format!(
                    "host group member {from} connected to member {to}, which is not its pair \
                     here"
                )));
            }
            if accepted
                .iter()
                .any(|(member, peer, _)| (*member, *peer) == (to, from))
            {
                return Err(Error::transport(format!(
                    "host group member {from} connected to member {to} twice"
                )));
            }
            accepted.push((to, from, connection));
            Ok(accepted.len() == expected)
        },
    )?;
    Ok(accepted)
}

/// Accepts connections on `listener` and hands each connection's first frame to `take` as it
/// arrives, until `take` says the formation has what it waits for (at once when `complete`); a
/// connection whose first frame is no frame of the formation is closed and the rest go on. `what`
/// names the wait in the error of a formation that `deadline` ends.
fn gather(
    listener: &Listener,
    deadline: Instant,
    what: &str,
    complete: bool,
    mut take: impl FnMut(Connection, Formation) -> Result<bool>,
) -> Result<()> {
    if complete {
        return Ok(());
    }

    let cancel = current_cancel();
    let mut pending: Vec<Connection> = Vec::new();
    loop {
        if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport("epoch shutting down"));
        }
        while let Some(connection) = listener
            .try_accept()
            .map_err(|error| Error::transport_source("accepting a host group connection", error))?
        {
            pending.push(connection);
        }

        let mut index = 0;
        while index < pending.len() {
            match pending[index].try_recv::<Formation>() {
                Ok(Some(frame)) => {
                    if take(pending.swap_remove(index), frame)? {
                        return Ok(());
                    }
                }
                Ok(None) => index += 1,
                Err(error) => {
                    tracing::warn!(%error, "a connection to the host group sent no frame of it");
                    pending.swap_remove(index);
                }
            }
        }

        if Instant::now() >= deadline {
            return Err(Error::transport(format!("{what} did not end in time")));
        }
        let mut descriptors: Vec<libc::pollfd> = std::iter::once(listener.as_raw_fd())
            .chain(pending.iter().map(AsRawFd::as_raw_fd))
            .chain(cancel.as_deref().and_then(CancelSignal::wake_fd))
            .map(readable_fd)
            .collect();
        wait_until(&mut descriptors, Some(deadline))
            .map_err(|error| Error::transport_source("waiting on a host group", error))?;
    }
}

/// The connections of `size` members of this process to one another, by member and peer: each pair
/// of members is connected by a socket pair, of which each member holds one end.
fn socket_pairs(size: usize) -> Result<Vec<Vec<Option<Connection>>>> {
    let end = |stream: UnixStream| {
        Connection::new(stream)
            .map_err(|error| Error::transport_source("a host group's socket pair", error))
    };

    let mut peers: Vec<Vec<Option<Connection>>> = (0..size)
        .map(|_| (0..size).map(|_| None).collect())
        .collect();
    let pairs = (0..size).flat_map(|lower| (lower + 1..size).map(move |higher| (lower, higher)));
    for (lower, higher) in pairs {
        let (low, high) = UnixStream::pair()
            .map_err(|error| Error::transport_source("a host group's socket pair", error))?;
        peers[lower][higher] = Some(end(low)?);
        peers[higher][lower] = Some(end(high)?);
    }
    Ok(peers)
}

/// The failure of a collective whose connection to `member` failed with `error`.
fn lost(member: usize, error: std::io::Error) -> Error {
    Error::transport_source(format!("host group member {member}"), error)
}

fn decode_integers(bytes: &[u8]) -> Result<Vec<i64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(Error::transport("host group integer record is malformed"));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| i64::from_le_bytes(*word))
        .collect())
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};
    use std::net::TcpStream;

    use super::*;

    /// Runs `body` on every member of a group of `size` members of this process, one thread each.
    fn group<T: Send>(size: usize, body: impl Fn(HostGroup) -> T + Sync) -> Vec<T> {
        let members = HostGroup::local(size).unwrap();
        std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|member| {
                    let body = &body;
                    scope.spawn(move || body(member))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }

    /// The rendezvous of epoch 7 at `endpoint`, which a test's processes form their group at
    /// within a bound only a defect reaches; `listener` for the process that holds member 0.
    fn rendezvous(listener: Option<TcpListener>, endpoint: &str) -> Rendezvous {
        Rendezvous {
            listener,
            endpoint: endpoint.to_owned(),
            epoch: 7,
            formation: SERVING,
            timeout: Duration::from_secs(30),
        }
    }

    /// Forms a group of `size` members spread over processes at the rendezvous `listener` serves,
    /// each process holding the members of one entry of `processes` (the first holds member 0),
    /// one thread per process, and runs `body` on every member, one thread each; returns the
    /// results by member.
    fn world<T: Send>(
        listener: TcpListener,
        processes: &[&[usize]],
        size: usize,
        body: impl Fn(HostGroup) -> T + Sync,
    ) -> Vec<T> {
        let endpoint = listener.local_addr().unwrap().to_string();
        let mut listener = Some(listener);
        let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
            let handles: Vec<_> = processes
                .iter()
                .map(|held| {
                    let rendezvous = rendezvous(listener.take(), &endpoint);
                    let body = &body;
                    scope.spawn(move || {
                        let members = HostGroup::world(rendezvous, held, size).unwrap();
                        std::thread::scope(|threads| {
                            let handles: Vec<_> = members
                                .into_iter()
                                .map(|member| threads.spawn(move || (member.rank(), body(member))))
                                .collect();
                            handles
                                .into_iter()
                                .map(|handle| handle.join().unwrap())
                                .collect::<Vec<_>>()
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().unwrap())
                .collect()
        });
        results.sort_by_key(|(member, _)| *member);
        results.into_iter().map(|(_, result)| result).collect()
    }

    #[test]
    fn members_gather_every_value_in_member_order() {
        let results = group(4, |group| {
            group.all_gather_bytes(&[group.rank() as u8; 3]).unwrap()
        });
        for values in results {
            assert_eq!(
                values,
                (0..4u8).map(|rank| vec![rank; 3]).collect::<Vec<_>>()
            );
        }
    }

    /// Values far beyond any socket buffer gather as small ones do: every member sends to every
    /// other at once, and none waits for another to read first.
    #[test]
    fn large_values_gather_without_deadlock() {
        let results = group(3, |group| {
            let value = vec![group.rank() as u8; 16 << 20];
            group.all_gather_bytes(&value).unwrap()
        });
        for values in results {
            for (rank, value) in values.iter().enumerate() {
                assert_eq!(value.len(), 16 << 20);
                assert!(value.iter().all(|&byte| byte == rank as u8));
            }
        }
    }

    #[test]
    fn fixed_records_gather_in_member_order() {
        let results = group(3, |group| {
            let mut records = [0_u8; 3 * 24];
            for round in 0..3_u8 {
                group
                    .all_gather_fixed(&[group.rank() as u8 + 10 * round; 24], &mut records)
                    .unwrap();
            }
            records
        });
        for records in results {
            for (member, record) in records.chunks(24).enumerate() {
                assert!(record.iter().all(|&byte| byte == member as u8 + 20));
            }
        }
    }

    #[test]
    fn broadcast_delivers_the_roots_value() {
        let results = group(3, |group| {
            let value = (group.rank() == 1).then_some(&b"store:1234"[..]);
            group.broadcast_bytes(value, 1).unwrap()
        });
        assert!(results.iter().all(|value| value == b"store:1234"));
    }

    #[test]
    fn reductions_agree_on_every_member() {
        let results = group(3, |group| {
            let values = [10 - group.rank() as i64, group.rank() as i64 * 7];
            group.all_reduce_min(&values).unwrap()
        });
        for minimum in results {
            assert_eq!(minimum, vec![8, 0]);
        }
    }

    #[test]
    fn a_single_member_group_needs_no_connection() {
        let group = HostGroup::local(1).unwrap().remove(0);
        assert_eq!(group.all_reduce_min(&[3]).unwrap(), vec![3]);
        assert_eq!(group.broadcast_bytes(Some(b"x"), 0).unwrap(), b"x");
    }

    /// A member that goes away fails the others' next collective instead of leaving them waiting.
    #[test]
    fn a_lost_member_fails_the_collective() {
        let results = group(3, |group| {
            if group.rank() == 1 {
                drop(group);
                return None;
            }
            Some(group.all_gather_bytes(b"value").is_err())
        });
        assert_eq!(results, [Some(true), None, Some(true)]);
    }

    /// Members spread over three processes, each holding members that are not consecutive, form
    /// one group whose collectives reach every member in member order.
    #[test]
    fn members_of_several_processes_form_one_group() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let results = world(listener, &[&[0, 4], &[1, 2], &[3, 5]], 6, |group| {
            let gathered = group.all_gather_bytes(&[group.rank() as u8]).unwrap();
            let root = (group.rank() == 5).then_some(&b"id"[..]);
            let broadcast = group.broadcast_bytes(root, 5).unwrap();
            (gathered, broadcast)
        });
        assert_eq!(results.len(), 6);
        for (gathered, broadcast) in results {
            assert_eq!(
                gathered,
                (0..6u8).map(|rank| vec![rank]).collect::<Vec<_>>()
            );
            assert_eq!(broadcast, b"id");
        }
    }

    /// Another program reaching the rendezvous (a client probing the port, or one that connects
    /// and stays silent) neither stops nor joins the group: the members form the group, and the
    /// client's connection is closed without a response.
    #[test]
    fn a_stranger_on_the_rendezvous_does_not_stop_the_group() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let mut stranger = TcpStream::connect(&endpoint).unwrap();
        stranger
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let silent = TcpStream::connect(&endpoint).unwrap();

        let results = world(listener, &[&[0], &[1], &[2]], 3, |group| {
            group.all_gather_bytes(&[group.rank() as u8]).unwrap()
        });
        for values in results {
            assert_eq!(values, vec![vec![0], vec![1], vec![2]]);
        }

        let mut response = Vec::new();
        assert_eq!(stranger.read_to_end(&mut response).unwrap_or(0), 0);
        drop(silent);
    }

    /// A process of another epoch at the rendezvous fails the formation by name.
    #[test]
    fn a_process_of_another_epoch_fails_the_formation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let mut other = rendezvous(None, &endpoint);
        other.epoch = 8;

        let (served, joined) = std::thread::scope(|scope| {
            let joining = scope.spawn(|| HostGroup::world(other, &[1], 2).map(drop));
            let served = HostGroup::world(rendezvous(Some(listener), &endpoint), &[0], 2);
            (served.map(drop), joining.join().unwrap())
        });
        let refused = served.unwrap_err().to_string();
        assert!(refused.contains("epoch 8"), "{refused}");
        assert!(joined.is_err());
    }

    /// A process of another group of the same epoch (an ended shadow sandbox's) fails the
    /// formation by name rather than joining as a member.
    #[test]
    fn a_process_of_another_group_fails_the_formation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let mut sandbox = rendezvous(Some(listener), &endpoint);
        sandbox.formation = 3;
        let mut ended = rendezvous(None, &endpoint);
        ended.formation = 2;

        let (served, joined) = std::thread::scope(|scope| {
            let joining = scope.spawn(|| HostGroup::world(ended, &[1], 2).map(drop));
            let served = HostGroup::world(sandbox, &[0], 2);
            (served.map(drop), joining.join().unwrap())
        });
        let refused = served.unwrap_err().to_string();
        assert!(refused.contains("(group 2)"), "{refused}");
        assert!(joined.is_err());
    }

    /// A process that never arrives fails the formation once the rendezvous's bound passes.
    #[test]
    fn a_process_that_never_arrives_fails_the_formation_in_time() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let mut alone = rendezvous(Some(listener), &endpoint);
        alone.timeout = Duration::from_millis(50);

        let refused = HostGroup::world(alone, &[0], 2).map(drop).unwrap_err();
        assert!(refused.to_string().contains("in time"), "{refused}");
    }

    /// Disjoint subgroups run independent rounds without cross-talk, and subsequent full-group
    /// collectives remain aligned even when one subgroup ran fewer rounds than the other.
    #[test]
    fn disjoint_subgroups_gather_independently_before_full_group_barrier() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let results = world(listener, &[&[0, 1, 2], &[3, 4, 5]], 6, |group| {
            let sub_a = [0usize, 3, 5];
            let sub_b = [1usize, 2, 4];
            if sub_a.contains(&group.rank()) {
                // Subgroup A runs 1 round.
                let mut out = [0u8; 6];
                group
                    .all_gather_subgroup(
                        &sub_a,
                        &(group.rank() as u16 + 100).to_le_bytes(),
                        &mut out,
                    )
                    .unwrap();
                assert_eq!(
                    out,
                    [100u16, 103, 105]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect::<Vec<_>>()
                        .as_slice()
                );
            } else {
                // Subgroup B runs 3 rounds concurrently with A finishing early.
                for round in 0u16..3 {
                    let mut out = [0u8; 6];
                    group
                        .all_gather_subgroup(
                            &sub_b,
                            &(group.rank() as u16 + round * 10).to_le_bytes(),
                            &mut out,
                        )
                        .unwrap();
                    let expected: Vec<u8> = [1u16, 2, 4]
                        .into_iter()
                        .flat_map(|r| (r + round * 10).to_le_bytes())
                        .collect();
                    assert_eq!(out.as_slice(), expected.as_slice());
                }
            }
            // Full-group collective afterwards confirms zero stray frames across subgroups.
            let mut all = [0u8; 6];
            group
                .all_gather_fixed(&[group.rank() as u8], &mut all)
                .unwrap();
            all
        });
        for all in results {
            assert_eq!(all, [0, 1, 2, 3, 4, 5]);
        }
    }

    #[test]
    fn subgroup_gather_rejects_invalid_membership_and_buffer_length() {
        let members = HostGroup::local(3).unwrap();
        let r0 = &members[0];
        let mut buf = [0u8; 4];
        assert!(
            r0.all_gather_subgroup(&[1, 2], &[0u8; 2], &mut buf)
                .is_err()
        );
        assert!(
            r0.all_gather_subgroup(&[0, 0], &[0u8; 2], &mut buf)
                .is_err()
        );
        assert!(
            r0.all_gather_subgroup(&[0, 3], &[0u8; 2], &mut buf)
                .is_err()
        );
        let mut short = [0u8; 3];
        assert!(
            r0.all_gather_subgroup(&[0, 1], &[0u8; 2], &mut short)
                .is_err()
        );
        // Single-member subgroup copies directly without touching any socket.
        let mut single = [0u8; 2];
        r0.all_gather_subgroup(&[0], &[7, 9], &mut single).unwrap();
        assert_eq!(single, [7, 9]);
    }

    /// Aborting one [`HostGroup`] wakes sibling ranks blocked inside `all_gather_bytes` within
    /// milliseconds (even while the failing ranks' `HostGroup` handles remain alive) without
    /// affecting any independent serving [`HostGroup`].
    #[test]
    fn abort_wakes_siblings_blocked_in_all_gather_immediately_without_affecting_other_groups() {
        let failing: Vec<Arc<HostGroup>> = HostGroup::local(4)
            .unwrap()
            .into_iter()
            .map(Arc::new)
            .collect();
        let serving = HostGroup::local(4).unwrap();

        let began = Instant::now();
        std::thread::scope(|scope| {
            let mut blocked = Vec::new();
            for (rank, member) in failing.iter().enumerate().take(2) {
                let group = Arc::clone(member);
                blocked.push(scope.spawn(move || group.all_gather_bytes(&[rank as u8; 72])));
            }

            // Wait deterministically until ranks 0 and 1 have sent their 72-byte payloads to
            // rank 2 (confirming both have passed pre-entry checks and entered the `poll` loop
            // waiting for peer replies), while holding `failing[2]` and `failing[3]` alive
            // (mirroring `LoadedRank::union` staying owned by `ranks` during `open_ranks_with`).
            {
                let peers = lock(&failing[2].peers);
                for rank in 0..2 {
                    let fd = peers[rank].as_ref().unwrap().as_raw_fd();
                    let mut pfd = [poll_fd(fd, libc::POLLIN)];
                    wait_until(&mut pfd, Some(Instant::now() + Duration::from_secs(2))).unwrap();
                    assert_ne!(pfd[0].revents & libc::POLLIN, 0);
                }
            }
            failing[2].abort();

            for handle in blocked {
                let err = handle
                    .join()
                    .unwrap()
                    .expect_err("aborted rank must fail all_gather_bytes immediately");
                assert!(err.to_string().contains("host group aborted"), "{err}");
            }

            // A late rank entering after abort fails immediately as well.
            let late_err = failing[3]
                .all_gather_bytes(&[3u8; 72])
                .expect_err("post-abort all_gather_bytes must fail immediately");
            assert!(
                late_err.to_string().contains("host group aborted"),
                "{late_err}"
            );

            // An independent serving epoch's host group remains completely unaffected.
            let serving_handles: Vec<_> = serving
                .into_iter()
                .map(|member| scope.spawn(move || member.all_gather_bytes(&[member.rank() as u8])))
                .collect();
            for handle in serving_handles {
                let gathered = handle.join().unwrap().unwrap();
                assert_eq!(gathered, vec![vec![0], vec![1], vec![2], vec![3]]);
            }
        });
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "abort wakeup took {:?}",
            began.elapsed()
        );
    }

    /// The members of a host group that this process holds share one meeting, in which a member
    /// that reached a launch waits for every other one, and a group with one member here meets
    /// no one.
    #[test]
    fn the_members_of_a_host_group_in_this_process_share_one_meeting() {
        let alone = HostGroup::local(1).unwrap();
        assert!(alone[0].meeting().is_none());

        let members = HostGroup::local(2).unwrap();
        let meetings: Vec<Arc<Meeting>> = members
            .iter()
            .map(|member| member.meeting().expect("two members meet"))
            .collect();
        assert!(Arc::ptr_eq(&meetings[0], &meetings[1]));
        assert_eq!(meetings[0].ranks(), 2);

        // One round: each member passes once both have arrived.
        std::thread::scope(|scope| {
            let other = scope.spawn(|| meetings[1].meet());
            meetings[0].meet().expect("the round completes");
            other.join().unwrap().expect("the round completes");
        });
    }

    /// A rank that waits in a meeting for a rank of a cancelled epoch is released when the epoch
    /// is cancelled, and so is a rank waiting for a member of an aborted host group: neither
    /// waits for a rank that will not come.
    #[test]
    fn a_meeting_ends_when_its_epoch_is_cancelled_or_its_host_group_is_aborted() {
        use crate::process::control::host::EpochContext;

        // The meeting of an epoch's ranks, made on a thread of the epoch.
        let cancel = Arc::new(CancelSignal::default());
        let mut epoch = EpochContext::default();
        epoch.cancel = Some(Arc::clone(&cancel));
        let of_epoch = {
            let _entered = epoch.enter();
            meeting(2)
        };

        // The meeting of a host group no epoch cancels.
        let members = HostGroup::local(2).unwrap();
        let of_group = members[0].meeting().expect("two members meet");

        std::thread::scope(|scope| {
            let waits_for_epoch = scope.spawn(|| of_epoch.meet());
            let waits_for_group = scope.spawn(|| of_group.meet());

            // Whether an end finds its rank already waiting or not yet arrived, the rank fails.
            cancel.trigger();
            members[1].abort();

            let cancelled = waits_for_epoch.join().unwrap().unwrap_err();
            assert!(
                cancelled.to_string().contains("was cancelled"),
                "{cancelled}"
            );
            let aborted = waits_for_group.join().unwrap().unwrap_err();
            assert!(aborted.to_string().contains("was aborted"), "{aborted}");
        });

        // A rank that arrives after the end fails at once.
        assert!(of_epoch.meet().is_err());
        assert!(of_group.meet().is_err());
    }

    /// In-process `HostGroup::local` fixed-width gather runs back-to-back rounds across concurrent
    /// threads without socket syscalls and wakes immediately on `HostGroup::abort`.
    #[test]
    fn local_fixed_gather_runs_pipelined_rounds_and_wakes_on_abort() {
        let members = HostGroup::local(4).unwrap();
        std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .iter()
                .map(|member| {
                    scope.spawn(move || {
                        let mut records = [0u8; 4 * 8];
                        for round in 0_u64..128 {
                            let val = (round << 4) | (member.rank() as u64);
                            member
                                .all_gather_fixed(&val.to_le_bytes(), &mut records)
                                .unwrap();
                            for peer in 0..4 {
                                let got = u64::from_le_bytes(
                                    records[peer * 8..(peer + 1) * 8].try_into().unwrap(),
                                );
                                assert_eq!(got, (round << 4) | (peer as u64));
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle.join().unwrap();
            }
        });

        let aborted = HostGroup::local(2).unwrap();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let mut records = [0u8; 16];
                aborted[0].all_gather_fixed(&[1u8; 8], &mut records)
            });
            std::thread::sleep(Duration::from_millis(5));
            aborted[1].abort();
            assert!(waiter.join().unwrap().is_err());
        });
    }
}
