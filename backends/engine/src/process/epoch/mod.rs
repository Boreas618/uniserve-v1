//! The epoch's jobs: the drain that ends an epoch's serving beside the
//! epoch that serves next, the release of the KV planes' segments a drain to another layout gives
//! back, the growth of the regions into memory the quota frees, and the promotion that opens
//! admission.
//!
//! A drain to an epoch of another layout gives the device memory back as its requests end: each
//! scheduler shrinks its device regions by `Resize` and reports each shrink (`Output::Shrunk`);
//! the engine then releases the segments of the KV planes the region no longer covers
//! ([`release`]) on every rank of the region, its peers' included, and reports the release to its
//! daemon once per host the ranks lie on ([`by_host`]); the daemon has the scheduler node of each
//! engine of the other epoch with ranks on that host grow into it on every rank it holds
//! ([`grow`]). Memory moves between the epochs' regions one segment at a time, and only through
//! the GPU's quota.
//!
//! The session's layout states which memory each region is: the head's view of it
//! ([`StorageClient::session`]) is where these jobs read a region's name, its reserved units,
//! the units it serves, its segment table and the worker groups whose ranks map it. A region of
//! the KV planes serves the epoch's capacity, within the numbering the buffer pool holds for it:
//! an epoch of the same layout shares the regions of the epoch it succeeds, which keep the
//! serving epoch's sizes through the target's start, and resizes them to its own capacity when
//! it is promoted ([`promote`]). A promotion of the epoch it succeeds, at a rollback, resizes them
//! to that epoch's sizes again, within the segments its own ranks map: the target's segments past
//! them leave the region, and the space once the target's storage is gone. An update abandoned
//! before its switch resizes nothing. A model that keeps a recurrent state keeps its state blocks
//! in the KV region beside its pages, so every job names a KV region whose memory the ranks
//! change.

use std::collections::HashMap;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::memory::pool::info::CacheTable;
use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender};
use proto::config::ParallelConfig;
use proto::request::MigrationCause;
use service::lock;
use storage::Segment;
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};

use crate::memory::client::StorageClient;
use crate::memory::room::RoomAsk;
use crate::process::binding::{Released, WeightBinding};
use crate::scheduler::{self, Message};

/// Starts the drain of every scheduler: each admits nothing
/// new from here on, ends its waiting requests as migratable at once and its running ones by
/// themselves or at `deadline`; with no deadline (a complete drain, before an epoch that processes
/// requests otherwise) it runs every request it holds to its end, admitting the queued ones in
/// their turn. With `shrink` it gives its device regions back as they end.
/// Returns each scheduler's reply, in the schedulers' order, which arrives once it holds no
/// request (and with `shrink`, once its regions responded to their last `Resize`); a drained
/// scheduler then forms no batch until it is resumed ([`promote`]).
///
/// The replies are the caller's to wait for: a request ends only once the daemon acknowledged
/// its last tokens, which reach the daemon through the control thread.
///
/// # Errors
///
/// When a scheduler has stopped.
pub(crate) fn drain(
    schedulers: &[Sender<Message>],
    deadline: Option<Instant>,
    shrink: bool,
    lend: bool,
) -> Result<Vec<Receiver<()>>> {
    drain_for(MigrationCause::Drain, schedulers, deadline, shrink, lend)
}

/// [`drain`] for `cause`: the requests that leave by the deadline are migratable for it. With
/// `lend`, a request still running at the deadline leaves with a lend of its positions, for the
/// KV cache's lease (`Message::Drain`).
pub(crate) fn drain_for(
    cause: MigrationCause,
    schedulers: &[Sender<Message>],
    deadline: Option<Instant>,
    shrink: bool,
    lend: bool,
) -> Result<Vec<Receiver<()>>> {
    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, inbox) in schedulers.iter().enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Drain(cause, deadline, shrink, lend, reply))
            .map_err(|_| stopped(index))?;
        replies.push(replied);
    }
    Ok(replies)
}

/// Releases what a shrink of device region `region` to `units` units gave back
/// (`Output::Shrunk`): the head withdraws the segments of the KV planes the region no longer
/// covers, the last first, and the ranks of the worker groups that map the region release them,
/// here and on the peers. Returns, for this process (`None`) and each peer that holds such
/// ranks (by its first rank), the CUDA ordinals of the devices whose ranks gave segments back,
/// and the bytes released on each, which the daemon is told per host (`Shrunk`, [`by_host`]);
/// no process and no byte when nothing was released.
///
/// A shrink to `units` gives back the region's units from `reserved + units` on, so a segment
/// none of whose units past the reserved ones lies below `reserved + units` holds none of the
/// region's once nothing holds a block there. A held block keeps its units in the region until
/// it is let go: the Storage Server then refuses that segment's withdrawal, and it and the
/// segments below it stay for a later shrink.
///
/// # Errors
///
/// A region the session does not state, or a rank's failure to release what the head withdrew.
pub(crate) fn release(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    region: u8,
    units: u32,
) -> Result<(Released, u64)> {
    let (from, released, part_bytes, groups) = {
        let mut head = lock(head);
        let (open, opened) = session(&head)?;
        let index = index_of(opened, region)?;
        let stated = open
            .regions
            .get(index)
            .context("the session states no such region")?;
        let table = opened.segments.get(index).cloned().unwrap_or_default();
        let (reserved, part_bytes) = (stated.reserved, stated.part_bytes);
        let groups = groups_of(open, index);

        let end = reserved.saturating_add(units);
        let first = table
            .iter()
            .position(|&(_, start, _)| start.max(reserved) >= end)
            .unwrap_or(table.len());

        let (from, withdrawn) = withdraw_from(&mut head, index, first);
        if let Err(refusal) = withdrawn {
            tracing::info!(
                region,
                units,
                %refusal,
                "a segment past the shrunk region still holds a unit of it, and stays"
            );
        }
        let released: u64 = table
            .iter()
            .skip(from)
            .map(|&(_, _, units)| u64::from(units))
            .sum();
        (from, released, part_bytes, groups)
    };
    if released == 0 {
        return Ok((Vec::new(), 0));
    }

    let devices =
        binding.release_segments(&groups, region, u32::try_from(from).unwrap_or(u32::MAX))?;
    binding.place_peers(&mut lock(head), Some(&groups))?;
    Ok((devices, released.saturating_mul(part_bytes)))
}

/// The devices a release freed ([`release`]) by host, each host once, as the daemon is told them
/// (`Shrunk`, one per host): this process's on `here`, its host, and a peer's on the host
/// `parallel` places the peer's first rank on (the deployment numbers its ranks over its groups
/// in their order). A host where no released rank holds a device is left out: no quota there
/// changed.
pub(crate) fn by_host(
    parallel: &ParallelConfig,
    here: &str,
    released: Released,
) -> Vec<(String, Vec<u32>)> {
    let mut hosts: Vec<(String, Vec<u32>)> = Vec::new();
    for (first, devices) in released {
        if devices.is_empty() {
            continue;
        }
        let host = match first {
            None => here,
            Some(first) => {
                let placed = parallel
                    .worker_groups
                    .iter()
                    .flat_map(|group| &group.ranks)
                    .nth(usize::try_from(first).unwrap_or(usize::MAX));
                let Some(placed) = placed else {
                    tracing::warn!(first, "a peer's first rank is placed on no host");
                    continue;
                };
                placed.host.as_str()
            }
        };
        match hosts.iter_mut().find(|(known, _)| known == host) {
            Some((_, known)) => known.extend(devices),
            None => hosts.push((host.to_owned(), devices)),
        }
    }
    hosts
}

/// Grows the engine's regions into the memory its GPUs' quotas hold now (`Promote { grow }`,
/// `ResizeCache { Grow }`): the ranks of each region of the KV planes create as many of the
/// segments they gave back as their quotas and devices have room for, the head grants them, and
/// every scheduler resizes its regions to the units the session states of them ([`grow_regions`]),
/// which each reaches as far as its space's free ranges go. Returns each region's number with the
/// units it reached.
///
/// The regions grow in rounds, each creating at most twice the segments per region of the round
/// before, from one, and resizing the schedulers' regions after it, until a round creates none.
/// The driver creates a segment's parts one at a time (one allocation per column of each plane,
/// some 6,000 for a 64-segment region of a data-parallel rank of a 48-layer model, which take
/// seconds), and the ranks of one process create no faster at once than one after another, so a
/// grow that created each region whole before resizing any left every region without units
/// until the last was created: a promotion of an engine whose drain gave all its memory back, a
/// rollback's, admitted nothing for as long. Rounds give every region units within the first,
/// and double what each holds every round after, in as many rounds as the bits of its count.
///
/// # Errors
///
/// A rank's failure or refusal, the Storage Server's refusal of a grant, or a scheduler that
/// stopped.
///
/// Maximum segments per region created in one grow round: `WeightBinding::create_segments`
/// allocates and resets segments off worker threads and outside cache locks, so 256-segment
/// rounds finish large regrows in a handful of rounds while the exponential ramp from 1 still
/// returns the first units immediately.
const MAX_GROW_ROUND: u32 = 256;

pub(crate) fn grow(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    // The regions below their numbering grow while the rounds run: a request they cannot hold
    // yet waits for them, and is decided once the grow ended ([`state_growth`]).
    state_growth(schedulers, head, binding, true)?;
    let grown = (|| -> Result<Vec<(u8, u32)>> {
        let mut round = 1_u32;
        loop {
            let created = create_fitting(&mut lock(head), binding, None, Some(round))?;
            let reached = grow_regions(schedulers, head)?;
            if created == 0 {
                return Ok(reached);
            }
            round = round.saturating_mul(2).min(MAX_GROW_ROUND);
        }
    })();
    let stated = state_growth(schedulers, head, binding, false);
    let reached = grown?;
    stated?;
    Ok(reached)
}

/// States to each scheduler the growth its device KV regions have outstanding
/// (`Message::Growing`): a region whose segments hold fewer units than it serves (its stated
/// units within the numbering it shares) grows toward them while `growing` (a grow's rounds run),
/// or while memory the deployment's other epochs hold on a rank's GPU (`Room::elsewhere`) returns
/// to the quota as they drain, which a `Grow` then creates the region's segments in; any other
/// region has none, and a request it cannot hold ends. The units a region holds are those its
/// space's segment table covers past its reserved units, as the head keeps the table through its
/// grants and withdrawals: a target promoted with its first segments, or a region a release
/// shrank, holds fewer than it serves. The growth is finite and known, never a wait on time.
///
/// # Errors
///
/// A rank's failure to read its room, or a scheduler that stopped.
pub(crate) fn state_growth(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    growing: bool,
) -> Result<()> {
    let regions: Vec<(usize, u8, u32, u32, Vec<GroupId>)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        kv_regions(open)
            .into_iter()
            .filter_map(|index| {
                let stated = open.regions.get(index)?;
                let &(number, _) = opened.regions.get(index)?;
                let scheduler = scheduler_of(open, opened, number).ok()?;
                // The units the region serves, as a promotion resizes it ([`grow_regions`]),
                // and the units its segments hold now.
                let numbered = stated.limit.saturating_sub(stated.reserved);
                let serves = stated.units.min(numbered);
                let held = mapped_units(stated.reserved, opened.segments.get(index));
                Some((scheduler, number, held, serves, groups_of(open, index)))
            })
            .collect()
    };

    for (scheduler, number, held, serves, groups) in regions {
        let outstanding = held < serves
            && (growing
                || binding
                    .device_rooms(&groups, number)?
                    .iter()
                    .any(|(_, room, _)| room.elsewhere > 0));
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        inbox
            .send(Message::Growing(number, outstanding.then_some(serves)))
            .map_err(|_| stopped(scheduler))?;
    }
    Ok(())
}

/// The ranks' side of a grow ([`grow`]) and of a warm start: the ranks of each device region of
/// the KV planes create as many of the segments they gave back as their quotas and devices have
/// room for, every rank up to the same segment ([`WeightBinding::grow_segments`]), and the head
/// grants them. A start creates only its regions' fewest segments before its warm-up, so what it
/// creates here, once its graphs are instantiated and its warm processes reserved
/// ([`settle`]), is the rest of its cache; a relaunch, which created none past the memory its
/// lost predecessor left, creates here what its quota holds past it once its warm process has
/// taken that predecessor's reservation over.
///
/// `arena` is the bytes a deployment states each rank's device arena takes
/// (`kv_cache_config.arena_bytes`) when a start creates its regions: such a region is created
/// whole, and refused, naming the stated bytes and the warm processes of this process's ranks, when a rank's quota cannot hold what
/// it gave back even as the epochs it starts beside drain (`Room::elsewhere`); what those epochs
/// hold now it grows into by `Grow` as they drain. `limit` caps the segments each region creates
/// past the most any of its ranks holds, a round of a grow's ([`grow`]); `None` creates every one
/// that fits. Returns the segments the
/// head granted, over every region.
///
/// # Errors
///
/// A stated arena the quota cannot hold, a rank's failure or refusal, or the Storage
/// Server's refusal of a grant.
pub(crate) fn create_fitting(
    head: &mut StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
) -> Result<usize> {
    let regions = device_regions(head)?;

    let mut created = 0;
    for (index, number, name, groups) in regions {
        if let Some(bytes) = arena {
            whole(binding, &groups, number, (&name, bytes))?;
        }
        let Some(tables) = binding.grow_segments(&groups, number, limit)? else {
            continue;
        };
        // Where the peers' ranks keep the created units is stated before they are granted.
        binding.place_peers(head, Some(&groups))?;
        let granted = grant_held(head, index, &tables)?;
        created += granted;
        tracing::info!(
            region = %name,
            granted,
            "the ranks created the segments their quotas hold and the head granted them"
        );
    }
    Ok(created)
}

/// What an epoch update's target settles once its predecessor exited ([`settle`]): the
/// target loads, divides its GPUs and warms up beside the serving epoch, in the device memory the
/// leader lends the deployment's quota for the update (`Predecessor::lent`), and defers to its
/// promotion everything a GPU's quota would otherwise have to make room for. It keeps the lend
/// until its KV cache fits its own share ([`Lend`]).
///
/// The target serves from its promotion with its schedulers held ([`hold`]): the update drains
/// and stops the predecessor only once every target serves, so the target waits for that exit
/// on its operations thread, after it reported that it serves.
pub(crate) struct Settle {
    /// The epoch of the engine the target succeeds.
    pub(crate) predecessor: u64,
    /// Each rank's fraction of its GPU in the deployment's own share, by the rank's number: the
    /// limit the target states once its KV cache fits it, the lent fraction returned.
    pub(crate) fractions: std::collections::BTreeMap<u32, f64>,
    /// The bytes a stated arena takes on each rank (`kv_cache_config.arena_bytes`).
    pub(crate) arena: Option<u64>,
    /// Where the warm processes ask for room their quotas lack ([`ask_warm_room`]).
    pub(crate) room: std::sync::Arc<dyn RoomAsk>,
    /// Set once the target drains or ends before its predecessor exited (a rollback, a stop):
    /// the wait ends, and the target settles nothing.
    pub(crate) abandoned: std::sync::atomic::AtomicBool,
    /// Set by [`settle`] when the target admits still holding the lend: its KV cache holds more
    /// than its own share beside its warm processes ([`Lend`]).
    pub(crate) keeps_lend: std::sync::atomic::AtomicBool,
}

/// The lend an epoch update's target keeps past its admission, and what returns it.
///
/// A target of its predecessor's layout maps the predecessor's whole KV cache, which was sized
/// beside the predecessor's warm process; its own warm process may be larger. Its settle reserves
/// that process under the limit it started with, its share with the lend, which always holds it.
/// The KV segments it shares with its predecessor count in the quota until the commit's claim
/// retires the predecessor's epoch, so a give-back before then frees nothing: the target admits
/// with the lend, and its first grow once the predecessor's storage is retired gives back the
/// cache's tail past its share ([`return_lend`]) and states its share alone before it grows.
#[derive(Clone, Debug)]
pub(crate) struct Lend {
    /// The epoch whose retirement lets the target's give-back free the quota.
    pub(crate) predecessor: u64,
    /// Each rank's fraction of its GPU in the deployment's own share, by the rank's number.
    pub(crate) fractions: std::collections::BTreeMap<u32, f64>,
}

impl Settle {
    /// The lend the target keeps past its settle, if it kept one ([`Lend`]).
    pub(crate) fn kept_lend(&self) -> Option<Lend> {
        self.keeps_lend
            .load(std::sync::atomic::Ordering::Acquire)
            .then(|| Lend {
                predecessor: self.predecessor,
                fractions: self.fractions.clone(),
            })
    }

    /// Ends the wait for the predecessor's exit: the target drains or ends unsettled.
    pub(crate) fn abandon(&self) {
        self.abandoned
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn abandoned(&self) -> bool {
        self.abandoned.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// How often a target polls its GPUs' quotas for the exit of its predecessor: the switch pause
/// is that exit to the first admission, so the poll bounds what it adds to the pause.
const PREDECESSOR_POLL: Duration = Duration::from_millis(20);

/// Settles a start's memory once its ranks are warm, here and on every peer: the ranks
/// instantiate their graphs, the warm processes are reserved in their GPUs' quotas, and only then
/// does the KV cache take the quota past the fewest segments the start created before its
/// warm-up (`ModelRunner::divide`). No segment of another epoch is given back while the start
/// instantiates: an epoch update's target settles only once its predecessor exited.
///
/// A start of no predecessor (`recovers`) may map more than the fewest segments: a relaunch maps
/// the KV cache its lost engine left, sized beside that engine's warm process. Its regions hold
/// no request before its promotion, so a warm process its quota does not hold beside them first
/// takes their tail back ([`give_back_for_warm`]), and only what that leaves lacking is asked of
/// `room` ([`ask_warm_room`]), which only a recovery is given. A target reserves under its share
/// with the lend (`Rank::lent`), which holds its warm process, and gives back nothing here.
///
/// A start of no predecessor settles at its start; an epoch update's target settles at its
/// promotion ([`settle`]), once its predecessor exited.
///
/// # Errors
///
/// A driver that refuses an instantiation, the room that was not made, a quota that refuses the
/// reservation, or a stated arena the quota cannot hold.
pub(crate) fn settle_warm(
    head: &mut StorageClient,
    binding: &WeightBinding,
    (room, recovers): (&dyn RoomAsk, bool),
    arena: Option<u64>,
) -> Result<()> {
    binding
        .instantiate_graphs()
        .context("instantiating the warm-up's graphs")?;
    if recovers {
        give_back_for_warm(head, binding)?;
    }
    ask_warm_room(head, binding, room)?;
    binding
        .reserve_serving()
        .context("reserving the warm processes in their GPUs' quotas")?;
    create_fitting(head, binding, arena, None)?;
    Ok(())
}

/// Gives back the tail of each KV region a start of no predecessor maps until every warm process
/// fits its GPU's quota beside what remains ([`WeightBinding::warm_rooms`]): per region, the
/// fewest tail segments whose units cover what each device lacks, segment 0 kept, the regions
/// in order, each region's release counted toward the devices the later ones share. What one
/// release of every segment past the first leaves lacking is left to [`ask_warm_room`]. The
/// start's regions hold no request before its promotion, so the head withdraws the segments at
/// once and the ranks release them; the cache grows into them again as its quota allows
/// ([`grow`]).
///
/// # Errors
///
/// A rank's failure to measure its process or read its quota, the Storage Server's refusal of a
/// withdrawal, or a rank's failure to release.
fn give_back_for_warm(head: &mut StorageClient, binding: &WeightBinding) -> Result<()> {
    let regions = device_regions(head)?;
    let asked: Vec<(Vec<GroupId>, u8)> = regions
        .iter()
        .map(|(_, number, _, groups)| (groups.clone(), *number))
        .collect();
    let wanted = binding
        .warm_rooms(&asked)
        .context("measuring the warm processes beside the KV planes")?;
    if wanted.is_empty() {
        return Ok(());
    }

    // What each GPU lacks: the room the quota must hold, less the room it holds now.
    let mut lacking: std::collections::BTreeMap<[u8; 16], u64> = std::collections::BTreeMap::new();
    for (_, number, _, groups) in &regions {
        for (gpu, room, _) in binding.device_rooms(groups, *number)? {
            if let Some(&(_, bytes)) = wanted.iter().find(|(wanted, _)| *wanted == gpu) {
                lacking.insert(gpu, bytes.saturating_sub(room.quota.min(room.free)));
            }
        }
    }

    for (index, number, name, groups) in regions {
        if lacking.values().all(|&bytes| bytes == 0) {
            break;
        }
        let table = session(head)?
            .1
            .segments
            .get(index)
            .cloned()
            .unwrap_or_default();
        let rooms = binding.device_rooms(&groups, number)?;
        let freed_from = |first: usize| -> u64 {
            table
                .iter()
                .skip(first)
                .map(|&(_, _, units)| u64::from(units))
                .sum()
        };
        let covers = |first: usize| {
            let units = freed_from(first);
            rooms.iter().all(|(gpu, _, unit_bytes)| {
                units.saturating_mul(*unit_bytes) >= lacking.get(gpu).copied().unwrap_or(0)
            })
        };
        // Segment 0 holds the unit a pooled table names where a row holds no page: it stays.
        let first = (1..table.len())
            .rev()
            .find(|&first| covers(first))
            .unwrap_or(1);
        if first >= table.len() {
            continue;
        }

        let (from, withdrawn) = withdraw_from(head, index, first);
        binding.release_segments(&groups, number, u32::try_from(from).unwrap_or(u32::MAX))?;
        binding.place_peers(head, Some(&groups))?;
        withdrawn.context("withdrawing the KV cache's tail segments for the warm processes")?;

        let units = freed_from(from);
        for (gpu, _, unit_bytes) in &rooms {
            if let Some(bytes) = lacking.get_mut(gpu) {
                *bytes = bytes.saturating_sub(units.saturating_mul(*unit_bytes));
            }
        }
        tracing::info!(
            region = %name,
            given_back = table.len().saturating_sub(from),
            kept = from,
            "a start of no predecessor gave back its KV cache's tail for its warm processes"
        );
    }
    Ok(())
}

/// Settles an epoch update's target at its promotion (`Promote`), before it admits: waits until
/// its predecessor's processes exited on every GPU of the target, here and on every peer
/// (`WeightBinding::predecessor_gpus`), and settles the target's memory ([`settle_warm`]) under
/// the limit it started with, its share with the lend: its graphs are instantiated, its warm
/// processes reserved and its KV cache created within its share in what the predecessor left.
/// Then, when every GPU's KV cache fits the target's own share, the target states that share
/// alone (`settle.fractions`), returning the lend; otherwise it keeps the lend
/// ([`Settle::kept_lend`]) until its first grow once the predecessor's storage is retired
/// ([`return_lend`]). Returns when the predecessor's exit was seen.
///
/// So no graph of the target is instantiated while its predecessor's memory is given back: the
/// predecessor's KV segments, its graph pools and its graphs' executables were all released
/// before the first instantiation. `None` when the target was abandoned first
/// ([`Settle::abandon`]): nothing is settled then.
///
/// # Errors
///
/// A quota that cannot be read, here or on a peer, or a failure of [`settle_warm`].
pub(crate) fn settle(
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    settle: &Settle,
) -> Result<Option<Instant>> {
    let began = Instant::now();
    let mut told = None::<Instant>;
    loop {
        if settle.abandoned() {
            tracing::info!(
                predecessor = settle.predecessor,
                waited_ms = began.elapsed().as_millis() as u64,
                "the target ends before its predecessor exited and settles nothing"
            );
            return Ok(None);
        }
        let held = binding
            .predecessor_gpus(settle.predecessor)
            .context("reading the predecessor's reservations in the target's GPUs' quotas")?;
        if held.is_empty() {
            break;
        }
        // One line as the wait begins and one a minute after: the predecessor exits once it
        // drained and the update stopped it, which may take the drain's deadline.
        if told.is_none_or(|told| told.elapsed() >= Duration::from_secs(60)) {
            let gpus: Vec<String> = held.iter().map(storage::protocol::gpu_name).collect();
            tracing::info!(
                predecessor = settle.predecessor,
                waited_ms = began.elapsed().as_millis() as u64,
                gpus = %gpus.join(", "),
                "the target waits for its predecessor's exit before it instantiates its graphs"
            );
            told = Some(Instant::now());
        }
        std::thread::sleep(PREDECESSOR_POLL);
    }
    let exited = Instant::now();

    let mut head = lock(head);
    settle_warm(
        &mut head,
        binding,
        (settle.room.as_ref(), false),
        settle.arena,
    )?;
    if owes_share(&head, binding)? {
        settle
            .keeps_lend
            .store(true, std::sync::atomic::Ordering::Release);
        tracing::info!(
            predecessor = settle.predecessor,
            "the target admits with the lend: its KV cache holds more than its share beside its \
             warm processes, and gives the rest back once its predecessor's storage is retired"
        );
    } else {
        binding
            .set_fractions(&settle.fractions, 0.0)
            .context("stating the deployment's own share, the lend returned")?;
        tracing::info!(
            predecessor = settle.predecessor,
            "the target returned the lend as it settled: its KV cache fits its share"
        );
    }
    Ok(Some(exited))
}

/// Whether the KV cache of any GPU of the session's KV regions holds more than the share of the
/// GPU the deployment states, beside everything else the quota reserves: what it must give back
/// before an epoch update's lend can be returned (`Rank::lent`, `Room::quota_deficit`).
///
/// # Errors
///
/// A rank's quota or device that cannot be read, here or on a peer.
fn owes_share(head: &StorageClient, binding: &WeightBinding) -> Result<bool> {
    for (_, number, _, groups) in device_regions(head)? {
        let rooms = binding.device_rooms(&groups, number)?;
        if rooms.iter().any(|(_, room, _)| room.quota_deficit > 0) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Returns the lend an epoch update's target kept past its admission ([`Lend`]), once the claim
/// that retires its predecessor's epoch released the storage the two shared: the KV cache gives
/// back its tail until it fits the target's share ([`operations::set_shares`], whose requests
/// are waited for within `wait`, none of them yielding), and every rank then states its share
/// alone. Returns whether the lend was returned: `false` while the predecessor's epoch still
/// holds storage, when a give-back would free none of the quota.
///
/// # Errors
///
/// As [`operations::set_shares`]: the lend stands, and the next grow returns it.
pub(crate) fn return_lend(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    lend: &Lend,
    wait: Duration,
) -> Result<bool> {
    if binding.holds_storage_of(lend.predecessor)? {
        return Ok(false);
    }
    crate::process::operations::set_shares(
        schedulers,
        head,
        binding,
        (&lend.fractions, 0.0),
        false,
        wait,
    )?;
    tracing::info!(
        predecessor = lend.predecessor,
        "the target returned the lend: its KV cache fits its share"
    );
    Ok(true)
}

/// Asks `room` for room in the quota of every GPU whose warm process, its graphs instantiated,
/// passes what the quota holds beside the start's segments ([`WeightBinding::warm_rooms`]), on
/// this process's ranks and every peer's, in one ask. The leader makes a recovery's room from the
/// closed epochs it retained, and refuses every other ask: no serving epoch gives back its KV
/// cache for a start, and the start gives back none of its own once its graphs are instantiated.
///
/// # Errors
///
/// A rank's failure to measure its process or read its quota, or the room that was not made.
fn ask_warm_room(head: &StorageClient, binding: &WeightBinding, room: &dyn RoomAsk) -> Result<()> {
    let regions: Vec<(Vec<GroupId>, u8)> = device_regions(head)?
        .into_iter()
        .map(|(_, number, _, groups)| (groups, number))
        .collect();
    let rooms = binding
        .warm_rooms(&regions)
        .context("measuring the warm processes beside the KV planes")?;
    if rooms.is_empty() {
        return Ok(());
    }

    let wanted: Vec<String> = rooms
        .iter()
        .map(|(gpu, bytes)| {
            let gpu: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
            format!("GPU {gpu}'s quota must hold {bytes} bytes")
        })
        .collect();
    room.ask(&rooms).map_err(|reason| {
        anyhow::anyhow!(
            "the warm processes pass their GPUs' quotas beside the start's segments ({}), and no \
             room was made: {reason}",
            wanted.join("; ")
        )
    })
}

/// Refuses a device region `name` (numbered `number`) of a deployment that states an arena of
/// `bytes` bytes whose ranks, those of the worker groups `groups`, cannot hold every segment
/// they gave back: what the deployment's quota
/// of a rank's GPU and its device have room for, with what other epochs of the deployment hold
/// there, which returns as they drain ([`create_fitting`]).
///
/// # Errors
///
/// The refusal, naming the stated arena, the bytes the given-back segments take on the rank's GPU, its
/// room, and the warm processes this process's ranks reserved; a rank's failure to state its
/// segments or its room.
fn whole(
    binding: &WeightBinding,
    groups: &[GroupId],
    number: u8,
    (name, stated): (&str, u64),
) -> Result<()> {
    // Every rank of a region holds the same segments; the units given back are the most any
    // rank's table leaves uncreated.
    let given_back: u64 = binding
        .segment_tables(groups, number)?
        .iter()
        .flatten()
        .map(|table| {
            table
                .segments
                .iter()
                .skip(table.held as usize)
                .map(|segment| u64::from(segment.units))
                .sum()
        })
        .max()
        .unwrap_or(0);
    if given_back == 0 {
        return Ok(());
    }

    for (gpu, room, unit_bytes) in binding.device_rooms(groups, number)? {
        let needed = given_back.saturating_mul(unit_bytes);
        if room.holds(needed, room.elsewhere) {
            continue;
        }
        let processes: Vec<String> = binding
            .warm_processes()
            .into_iter()
            .map(|(device, bytes)| format!("{bytes} bytes on device {}", device.0))
            .collect();
        let gpu: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
        bail!(
            "kv_cache_config.arena_bytes = {stated} does not fit beside the warm process: \
             region {name} needs {needed} more bytes on GPU {gpu}, whose quota leaves {} and \
             whose device has {} free, with {} that other epochs hold; the warm processes of \
             this process's ranks hold {}",
            room.quota,
            room.free,
            room.elsewhere,
            if processes.is_empty() {
                "nothing reserved".to_owned()
            } else {
                processes.join(", ")
            }
        );
    }
    Ok(())
}

/// Opens admission on an engine a drain or its start parked (`docs/architecture.md`, `Promote`):
/// an epoch update's target first settles its memory once its predecessor exited (`settling`,
/// [`settle`]), the graph pools a parked engine gave back are restored at the addresses the
/// graphs hold, what the ranks' processes hold beside their pools is reserved in their GPUs'
/// quotas once, the
/// session's head (`head`, none on a peer, whose regions the scheduler node's head states) has
/// every scheduler resize its regions to the units the session states of them
/// ([`grow_regions`]), and every scheduler admits again. The regions a drain shrank grow by
/// [`grow`].
///
/// A peer's opening (no `head`) restores and reserves nothing itself: the scheduler node's
/// opening does both on every peer's ranks over their links ([`WeightBinding::restore_graphs`],
/// [`WeightBinding::reserve_serving`]), and a target's settle instantiates and reserves every
/// peer's warm process the same way.
///
/// The resize is where the epoch's sizes take effect: the start resizes no region, and a parked
/// engine grows none ([`crate::process::lifecycle::grow`]), so the regions a target of the same
/// layout shares with the serving engine keep the serving epoch's sizes until the target's
/// promotion at the switch resizes them to its own device cache's capacity and host pools, and
/// an update abandoned before its switch leaves them as they were. A rollback's promotion of the
/// engine the target succeeded resizes them to that engine's sizes again, a region of the KV
/// planes to no more than the segments the engine's ranks map ([`grow_regions`]). A shrink that
/// stops short of the pages the arena's ledger still holds leaves the engine's allocator the room
/// it was given before, or the units asked for when more, and none past them: the region shrinks
/// off the units past them in the scheduler as their pages come free.
///
/// # Errors
///
/// A device or quota that refuses the graph pools or the reservation, or a scheduler that
/// stopped; nothing admits then.
pub(crate) fn promote(
    schedulers: &[Sender<Message>],
    head: Option<&Mutex<StorageClient>>,
    binding: &WeightBinding,
    settling: Option<&Settle>,
) -> Result<()> {
    let Some(head) = head else {
        resume(schedulers);
        return Ok(());
    };

    // An epoch update's target settles first, once its predecessor exited: its schedulers hold
    // the requests routed to it from its promotion (`began`) until the admission below.
    let began = Instant::now();
    let exited = match settling {
        Some(settling) => match settle(head, binding, settling)? {
            Some(exited) => Some(exited),
            // Abandoned: the drain or the end that abandoned it owns the schedulers now.
            None => return Ok(()),
        },
        None => None,
    };

    binding
        .restore_graphs()
        .context("restoring the promoted engine's graph pools")?;
    binding
        .reserve_serving()
        .context("reserving what the ranks hold in their devices' quotas")?;

    // The regions are resized first, so the first request admitted finds what the epoch states,
    // and the growth they have outstanding (a target's while the serving epoch's memory returns)
    // is stated before any request is admitted.
    grow_regions(schedulers, head).context("resizing the promoted engine's regions")?;
    state_growth(schedulers, head, binding, false)
        .context("stating the promoted engine's growth outstanding")?;
    resume(schedulers);
    if let (Some(exited), Some(settling)) = (exited, settling) {
        tracing::info!(
            predecessor = settling.predecessor,
            admission_pause_ms = began.elapsed().as_millis() as u64,
            settle_ms = exited.elapsed().as_millis() as u64,
            "the target admits: its requests waited from its promotion through the \
             predecessor's drain and exit, and its settle from that exit"
        );
    }
    Ok(())
}

/// The session the head opened: its layout, and the buffer pool's response with each region's
/// segment table as the Storage Server holds it.
///
/// # Errors
///
/// When the head opened no session: a peer's process, or one still starting.
pub(super) fn session(head: &StorageClient) -> Result<(&Open, &Opened)> {
    head.session()
        .context("this process holds no session with the buffer pool")
}

/// The index among the session's regions of the region the buffer pool numbers `number`.
fn index_of(opened: &Opened, number: u8) -> Result<usize> {
    opened
        .regions
        .iter()
        .position(|&(numbered, _)| numbered == number)
        .with_context(|| format!("the session states no region {number}"))
}

/// The regions of the session the ranks' KV planes back, by index: the device
/// regions a class of blocks of a fixed size takes its blocks from. A class sized by each request
/// (a product, a stored trajectory) takes its blocks from memory of the ranks' own processes.
pub(super) fn kv_regions(open: &Open) -> Vec<usize> {
    let mut regions: Vec<usize> = open
        .groups
        .iter()
        .flat_map(|group| group.regions.iter().zip(&open.classes))
        // A context class's pages lie in the group's arena; a class of units, in its region.
        .filter(|(_, class)| class.context.is_some() || class.units > 0)
        .flat_map(|(regions, _)| regions.iter().map(|&region| usize::from(region)))
        .filter(|&index| {
            open.regions
                .get(index)
                .is_some_and(|region| region.tier == Medium::Device)
        })
        .collect();

    regions.sort_unstable();
    regions.dedup();
    regions
}

/// The units past `reserved` that the segment table `table` of a device region of the KV planes
/// covers, as the session's head keeps it: each entry is `(segment, first unit, units)` counted
/// from the region's first unit, the reserved ones included. The head's table is the segments
/// this engine's ranks map: those the table held at `Open`, which every rank imported, and those
/// its head granted since, less those it withdrew. A region with no table covers none.
fn mapped_units(reserved: u32, table: Option<&Segments>) -> u32 {
    table
        .and_then(|table| {
            table
                .iter()
                .map(|&(_, first, units)| first.saturating_add(units))
                .max()
        })
        .unwrap_or(0)
        .saturating_sub(reserved)
}

/// A device region of the ranks' KV planes: its index in the session's regions, its number, its
/// name and the worker groups whose ranks map it.
type DeviceRegion = (usize, u8, String, Vec<GroupId>);

/// The session's device regions of the ranks' KV planes ([`kv_regions`]).
///
/// # Errors
///
/// When the head opened no session.
fn device_regions(head: &StorageClient) -> Result<Vec<DeviceRegion>> {
    let (open, opened) = session(head)?;
    Ok(kv_regions(open)
        .into_iter()
        .filter_map(|index| {
            let name = open.regions.get(index)?.name.clone();
            let &(number, _) = opened.regions.get(index)?;
            Some((index, number, name, groups_of(open, index)))
        })
        .collect())
}

/// The worker groups whose ranks map the session's region at `index`: those that take a class's
/// blocks from it or keep their slot rows in it.
pub(super) fn groups_of(open: &Open, index: usize) -> Vec<GroupId> {
    open.groups
        .iter()
        .filter(|group| {
            usize::from(group.slots) == index
                || group
                    .regions
                    .iter()
                    .flatten()
                    .any(|&region| usize::from(region) == index)
        })
        .map(|group| group.id)
        .collect()
}

/// Every region a scheduler's queue pair uses, by the scheduler's position in the session's
/// order and the region's number: the slot rows and the regions of every class of the groups the
/// scheduler lists, each once; and the host region of each class's host copies, which every
/// scheduler shares, under the first scheduler only, so that one queue pair resizes it.
pub(super) fn scheduler_regions(open: &Open, opened: &Opened) -> Vec<(usize, u8)> {
    let mut used: Vec<(usize, u8)> = Vec::new();
    if !open.schedulers.is_empty() {
        for (index, _) in open.classes.iter().filter_map(|class| class.host) {
            let Some(&(number, _)) = opened.regions.get(usize::from(index)) else {
                continue;
            };
            if !used.contains(&(0, number)) {
                used.push((0, number));
            }
        }
    }
    for (scheduler, listed) in open.schedulers.iter().enumerate() {
        for group in open
            .groups
            .iter()
            .filter(|group| listed.contains(&group.id))
        {
            let indices =
                std::iter::once(group.slots).chain(group.regions.iter().flatten().copied());
            for index in indices {
                let Some(&(number, _)) = opened.regions.get(usize::from(index)) else {
                    continue;
                };
                if !used.contains(&(scheduler, number)) {
                    used.push((scheduler, number));
                }
            }
        }
    }
    used
}

/// The position, in the session's order of schedulers, of the scheduler whose queue pair uses the
/// region the buffer pool numbers `number`: the one whose `Resize` changes it.
///
/// # Errors
///
/// When no scheduler's queue pair uses the region.
pub(super) fn scheduler_of(open: &Open, opened: &Opened, number: u8) -> Result<usize> {
    scheduler_regions(open, opened)
        .into_iter()
        .find(|&(_, used)| used == number)
        .map(|(scheduler, _)| scheduler)
        .with_context(|| format!("no scheduler's queue pair uses region {number}"))
}

/// Withdraws the segments of the session's region at `index` from position `first` of its
/// segment table on, the last first, so that what is withdrawn is always the table's tail.
/// Returns the position of the lowest segment withdrawn (the table's length when none was), from
/// which the ranks release them, and the first refusal, which leaves that segment and the ones
/// below it in the table: the Storage Server refuses a segment a region holds a unit of.
pub(super) fn withdraw_from(
    head: &mut StorageClient,
    index: usize,
    first: usize,
) -> (usize, Result<()>) {
    let (name, table) = match session(head) {
        Ok((open, opened)) => (
            open.regions.get(index).map(|region| region.name.clone()),
            opened.segments.get(index).cloned().unwrap_or_default(),
        ),
        Err(error) => return (0, Err(error)),
    };
    let Some(name) = name else {
        return (table.len(), Ok(()));
    };

    let mut from = table.len();
    for at in (first..table.len()).rev() {
        let Some(&(segment, _, _)) = table.get(at) else {
            break;
        };
        if let Err(refusal) = head.withdraw(&name, segment) {
            return (from, Err(refusal));
        }
        from = at;
    }
    (from, Ok(()))
}

/// Grants the segments every rank of the session's region at `index` holds now beyond those its
/// space's table holds, as `tables` (the region's ranks', none for a rank whose planes are not
/// split) state them: segment `i` holds the units from the sum of the units of the segments
/// before it. Returns how many were granted.
///
/// # Errors
///
/// The Storage Server's refusal.
pub(super) fn grant_held(
    head: &mut StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
) -> Result<usize> {
    // A segment joins the space only once every rank that maps the region holds it.
    let held = tables.iter().flatten().map(|table| table.held).min();
    let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) else {
        return Ok(0);
    };

    let (name, granted) = {
        let (open, opened) = session(head)?;
        let name = open
            .regions
            .get(index)
            .map(|region| region.name.clone())
            .context("the session states no such region")?;
        (name, opened.segments.get(index).map_or(0, Vec::len))
    };

    let mut first: u32 = table
        .segments
        .iter()
        .take(granted)
        .map(|segment| segment.units)
        .sum();
    let mut count = 0;
    for segment in table.segments.iter().take(held as usize).skip(granted) {
        let stated = Segment {
            epoch: segment.epoch,
            ordinal: segment.ordinal,
        };
        head.grant(&name, stated, first, segment.units)?;
        first = first.saturating_add(segment.units);
        count += 1;
    }
    Ok(count)
}

/// Resizes the regions each scheduler's queue pair uses to the units the session states each
/// serves, within the numbering the buffer pool holds for it, and returns each region's number
/// with the units it reached. A device region of the KV planes serves the
/// epoch's capacity, from the numbering the epoch's own division stated (`StorageClient::open`),
/// and never past the units of the segments the engine's ranks map ([`mapped_units`]);
/// every other region serves what the epoch's layout asked for, or the fewer a region of a warm
/// media rank's slots kept (`StorageClient::keep_units`). A grow takes what its space's free
/// ranges hold and a shrink frees what its blocks let it; either may stop short, and a scheduler
/// whose shrink stopped short shrinks the region again as the units held past it come free.
/// Every region is asked before any reply is waited for.
///
/// The session asks for no unit of a region whose memory the ranks create once it is open, so
/// this is how a promoted engine's regions ([`promote`]), and a woken engine's, reach the
/// segments the head granted. A region an earlier epoch opened keeps that epoch's numbering and
/// units at `Open`, so this is how the epoch's own statement of its device arena
/// (`kv_cache_config.arena_bytes`) and of its host tier (`kv_cache_config.host_gib`) takes effect
/// on a region of the same layout, a shrink to fewer units and a
/// grow back alike, once the epoch is promoted.
///
/// # Errors
///
/// When the head opened no session, or a scheduler has stopped.
pub(super) fn grow_regions(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
) -> Result<Vec<(u8, u32)>> {
    let targets: Vec<(usize, u8, u32)> = {
        let head = lock(head);
        let (open, opened) = session(&head)?;
        let kv = kv_regions(open);

        let mut targets = Vec::new();
        for (scheduler, number) in scheduler_regions(open, opened) {
            {
                let Ok(index) = index_of(opened, number) else {
                    continue;
                };
                let Some(stated) = open.regions.get(index) else {
                    continue;
                };
                if stated.tier == Medium::Remote {
                    continue;
                }
                // The units the region serves, never past the numbering it shares with the
                // epochs that named it before.
                let numbered = stated.limit.saturating_sub(stated.reserved);
                let mut units = stated.units.min(numbered);
                // A region of the KV planes takes no unit past the segments this engine's ranks
                // map: the space's free ranges may hold units of segments only another epoch's
                // ranks created (a target's tail, which its promotion grew the shared region
                // into), and a promotion of this engine at a rollback shrinks the region off
                // them, so its blocks never lie in memory its ranks do not map, and the
                // segments leave the space once their epoch's storage is gone.
                if kv.contains(&index) {
                    units = units.min(mapped_units(stated.reserved, opened.segments.get(index)));
                }
                targets.push((scheduler, number, units));
            }
        }
        targets
    };

    let mut replies = Vec::with_capacity(targets.len());
    for (scheduler, number, units) in targets {
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::Resize(number, units, reply))
            .map_err(|_| stopped(scheduler))?;
        replies.push((scheduler, number, replied));
    }

    replies
        .into_iter()
        .map(|(scheduler, number, replied)| {
            let reached = replied.recv().map_err(|_| stopped(scheduler))?;
            Ok((number, reached))
        })
        .collect()
}

/// The scheduler at `index` of the session's has stopped: its thread ended, on a fault it
/// reported itself (`Output::Failed`) or at its shutdown.
pub(super) fn stopped(index: usize) -> anyhow::Error {
    anyhow!("scheduler {index} has stopped")
}

/// Sends every scheduler the message `message` makes with a reply channel, then waits for every
/// reply, and returns them in the schedulers' order. Every scheduler is asked before any reply is
/// waited for, so they respond at once.
///
/// # Errors
///
/// When a scheduler has stopped before it replied.
pub(super) fn ask<T>(
    schedulers: &[Sender<Message>],
    message: impl Fn(Sender<T>) -> Message,
) -> Result<Vec<T>> {
    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, inbox) in schedulers.iter().enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox.send(message(reply)).map_err(|_| stopped(index))?;
        replies.push((index, replied));
    }

    replies
        .into_iter()
        .map(|(index, replied)| replied.recv().map_err(|_| stopped(index)))
        .collect()
}

/// The first refusal among the schedulers' replies, naming the scheduler and `what` it refused.
///
/// # Errors
///
/// The first scheduler's refusal.
pub(super) fn every(replies: Vec<Result<(), scheduler::Error>>, what: &str) -> Result<()> {
    for (index, reply) in replies.into_iter().enumerate() {
        reply.map_err(|error| anyhow!("scheduler {index} refused {what}: {error}"))?;
    }
    Ok(())
}

/// Sends `Hold` to every scheduler: each admits its arrivals, whose imports start, and forms no
/// batch until its `Resume` ([`promote`]).
pub(crate) fn hold(schedulers: &[Sender<Message>]) {
    for inbox in schedulers {
        let _ = inbox.send(Message::Hold);
    }
}

/// Sends `Resume` to every scheduler: each forms batches again from its next step, and one a
/// drain parked admits again. A scheduler that has stopped reported its own end.
pub(super) fn resume(schedulers: &[Sender<Message>]) {
    for inbox in schedulers {
        let _ = inbox.send(Message::Resume);
    }
}

/// Runs `work` at one batch boundary of every scheduler: each
/// is sent `Pause`, the work runs once every one replied that it has no batch in flight, and each
/// is sent `Resume`, whether the work, or a pause, failed or not. The schedulers keep taking
/// their messages while paused, so the work may send them `SetPolicy`, `Flush` or `Resize` and
/// wait for the replies.
///
/// # Errors
///
/// What the work fails with, or a scheduler that stopped before it paused; the work does not
/// run then.
pub(crate) fn at_boundary<T>(
    schedulers: &[Sender<Message>],
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let paused = ask(schedulers, Message::Pause);
    let done = paused.and_then(|_| work());

    resume(schedulers);
    done
}

/// Coordinates a peer process's staged module load with the scheduler node's batch boundary so
/// `cuLibraryLoadData` / `cuKernelGetFunction` never run on a peer while TP/EP collectives are in
/// flight.
///
/// The peer's preparation thread compiles and reads modules off-boundary, then calls
/// [`Self::stage_and_wait`] (when at least one uncached module needs a CUDA driver load) or
/// [`Self::finish_early`] (when nothing needs loading or staging failed). The peer's operations
/// thread handles [`DataOperation::AwaitModules`] and [`DataOperation::LoadModules`] from the
/// scheduler node.
#[derive(Default)]
pub(crate) struct PeerModules {
    state: Mutex<PeerModulesState>,
    changed: Condvar,
}

#[derive(Default)]
struct PeerModulesState {
    closed: bool,
    entries: HashMap<u64, StagedPeer>,
}

enum StagedPeer {
    /// Host staging succeeded; `load` is `Some` when a CUDA driver load is needed at the boundary.
    Ready {
        load: Option<Box<dyn FnOnce() -> Result<()> + Send>>,
        done: Option<Sender<Result<()>>>,
    },
    /// Host staging failed before reaching the boundary.
    Failed(String),
    /// The generation was discarded or cancelled before the boundary ran.
    Cancelled,
}

impl PeerModules {
    /// Records that generation `generation` finished host staging without needing a CUDA driver
    /// load (`Ok(())`) or failed before loading (`Err(reason)`).
    pub(crate) fn finish_early(&self, generation: u64, result: std::result::Result<(), String>) {
        let mut state = lock(&self.state);
        if matches!(state.entries.get(&generation), Some(StagedPeer::Cancelled)) {
            return;
        }
        let entry = match result {
            Ok(()) => StagedPeer::Ready {
                load: None,
                done: None,
            },
            Err(reason) => StagedPeer::Failed(reason),
        };
        state.entries.insert(generation, entry);
        self.changed.notify_all();
    }

    /// Publishes `load` for generation `generation` and waits until the scheduler node executes it
    /// inside a batch boundary (`DataOperation::LoadModules`) or the generation is cancelled.
    pub(crate) fn stage_and_wait(
        &self,
        generation: u64,
        load: Box<dyn FnOnce() -> Result<()> + Send>,
    ) -> Result<()> {
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        {
            let mut state = lock(&self.state);
            if state.closed {
                bail!("the peer closed before loading generation {generation}'s modules");
            }
            if matches!(state.entries.get(&generation), Some(StagedPeer::Cancelled)) {
                bail!("generation {generation} was discarded before its modules loaded");
            }
            state.entries.insert(
                generation,
                StagedPeer::Ready {
                    load: Some(load),
                    done: Some(done_tx),
                },
            );
            self.changed.notify_all();
        }
        done_rx.recv().map_err(|_| {
            anyhow!("generation {generation} was cancelled before its modules loaded")
        })?
    }

    /// Waits on the peer's operations thread until host staging for `generation` completes and
    /// returns whether `DataOperation::LoadModules` must run inside the scheduler node's boundary.
    pub(crate) fn await_staged(&self, generation: u64, bound: Duration) -> Result<bool> {
        let deadline = Instant::now() + bound;
        let mut state = lock(&self.state);
        loop {
            if state.closed {
                bail!("the peer closed while waiting for generation {generation}'s modules");
            }
            match state.entries.get(&generation) {
                Some(StagedPeer::Ready { load, .. }) => {
                    let needs_load = load.is_some();
                    if !needs_load {
                        state.entries.remove(&generation);
                    }
                    return Ok(needs_load);
                }
                Some(StagedPeer::Failed(reason)) => {
                    let reason = reason.clone();
                    state.entries.remove(&generation);
                    bail!("staging generation {generation}'s modules failed: {reason}");
                }
                Some(StagedPeer::Cancelled) => {
                    state.entries.remove(&generation);
                    bail!("generation {generation} was cancelled while staging its modules");
                }
                None => {}
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!(
                    "this process did not stage generation {generation}'s modules within {} s",
                    bound.as_secs()
                );
            }
            let (guard, _) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = guard;
        }
    }

    /// Executes the staged CUDA module load for `generation` (called while the scheduler node
    /// holds a batch boundary) and delivers the outcome to both the peer's preparation thread and
    /// the scheduler node.
    pub(crate) fn run_load(&self, generation: u64) -> Result<()> {
        let entry = lock(&self.state).entries.remove(&generation);
        let Some(StagedPeer::Ready { load, done }) = entry else {
            return Ok(());
        };
        let result = match load {
            Some(load) => load(),
            None => Ok(()),
        };
        match result {
            Ok(()) => {
                if let Some(done) = done {
                    let _ = done.send(Ok(()));
                }
                Ok(())
            }
            Err(error) => {
                let message = format!("{error:#}");
                if let Some(done) = done {
                    let _ = done.send(Err(anyhow!("{message}")));
                }
                Err(error)
            }
        }
    }

    /// Cancels any pending staged load for `generation`, waking both the preparation thread and
    /// the peer operations thread.
    pub(crate) fn cancel(&self, generation: u64) {
        let mut state = lock(&self.state);
        state.entries.insert(generation, StagedPeer::Cancelled);
        self.changed.notify_all();
    }

    /// Marks the peer closed, waking any waiting thread so shutdown never blocks.
    pub(crate) fn close(&self) {
        let mut state = lock(&self.state);
        state.closed = true;
        state.entries.clear();
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests;
