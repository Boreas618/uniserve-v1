//! The copy threads that run copies: one thread per link and copy runner, its
//! queue of pieces by priority, and its link's byte budget.
//!
//! A task's moves become pieces, each queued on the copy thread of its link and of
//! the GPU whose copy engine runs it (or the CPU, between host buffers, or the
//! NIXL agent, for a READ from another host). A copy thread repeatedly takes one
//! chunk off the front piece of its highest priority that has one, waits until its
//! link's budget covers the chunk, and copies it. Every runner copies through one
//! loop ([`Copier`]): it submits a chunk, keeps its link's chunks in flight, and
//! counts a chunk copied once the host saw it complete.
//!
//! - **Chunks.** A chunk lasts the configured chunk time at the link's
//!   bandwidth, as the host's calibration states it, and at least the link's
//!   fixed cost of one copy, in whole pages ([`Sizing`]): a copy engine is never
//!   held by one copy much longer than that, far below a scheduler step of the
//!   epoch executing beside the transfers, and a task of a higher priority starts
//!   on the next chunk.
//! - **Budgets.** A link may move its budget's share of its bandwidth: a token
//!   bucket refilled at that rate, holding at most the chunks the thread keeps in
//!   flight, and charged before each chunk. The share follows [`Throttle`]'s
//!   policy: whole at first, halved by a head down to [`Throttle::FLOOR`] while its
//!   scheduler steps slow down, and grown back by [`Throttle::RESTORE_PER_SECOND`]
//!   of the bandwidth per second after its restoration. A chunk waits for its
//!   budget on a timed wait that a throttle change cuts short, since the change
//!   alters the refill rate, and so does the end of its task, which abandons it.
//! - **Completion.** A GPU copy thread keeps its link's chunks in flight on its
//!   own stream, so its copy engine never waits for the host, and counts a chunk
//!   copied once the blocking event recorded after it completed. A network copy
//!   thread keeps its link's NIXL READs posted and counts a chunk copied once its
//!   READ completed, as the host observes it: a READ passes through no CUDA
//!   stream. A task ends when its last chunk completed: complete, cancelled or
//!   failed. A cancelled or failed task's queued pieces leave at once, and it
//!   ends once its submitted chunks completed, since only then are its regions
//!   free of copies: a cancellation never cuts the wait for a chunk in flight.
//!   A network chunk the transport neither reports complete nor shows stopped,
//!   past its bound or after a failure, may still read and write its regions:
//!   its task ends lost ([`TaskStatus::Lost`]), and the chunk's transfer and
//!   the mappings and holds of its ends stay with the process for its life
//!   ([`Copied::Lost`]), so the transport never writes storage released or
//!   mapped anew.
//! - **Rounds.** A task's pieces copy in the rounds its submission states
//!   (`storage::protocol::Rounds`): only the pieces of its earliest round left are queued, and
//!   once every chunk of them completed the next round's are queued, on the copy threads of
//!   their links, starting those that do not run. A plan whose rounds each give every end one
//!   partner so runs as planned, instead of crowding an end that several free-running sources
//!   copy into at once. A cancelled or failed task's later rounds leave with its queued pieces.
//! - **Links from other hosts.** The calibration states the rate of copies from
//!   another host into each end of this host, over the NVLink fabric and by READ;
//!   the first copy thread of such a link reports the link at that rate, so the
//!   listing names the links tasks copied over. A source another host exposed
//!   with a fabric handle is copied over the fabric only into a GPU the
//!   calibration states that rate for, and READ otherwise. A link the
//!   calibration does not state fails the chunks queued for it.
//! - **Threads and contexts.** A copy thread stays parked on a condition variable
//!   across idle gaps so successive tasks reuse its OS thread, CUDA stream, and
//!   RDMA host bounce buffers without teardown/recreation latency. On explicit
//!   memory-pressure reclaim (`Event::Reclaim`) or shutdown, parked threads
//!   holding a reclaimed GPU drop their stream and [`Hold`] immediately so that
//!   GPU's context still closes to 0 MiB ([`super::contexts`]).
//!
//! A device fault (a failed copy submission or completion) leaves the CUDA
//! context unusable, so the process ends: the Storage Server fails every
//! task it held and starts a new Transfer Server. A failed READ (another
//! host or the network failed) fails its task alone.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ::storage::protocol::{
    FabricExport, Link, LinkBandwidth, LinkEnd, LinkShare, Priority, Span, TaskFailure, TaskStatus,
    Throttle,
};
use hlse::kv::Transport;
use platform::{
    Admission, Background, CopyBatch, DeviceId, DeviceRange, Event, Pending, Pitched, PitchedBatch,
    SmCopyBatch, Stream,
};

use super::calibration::{Calibration, Cost, RemotePath, Sizing};
use super::contexts::{Contexts, Hold};
use super::fabric_cache::{CacheToken, FabricCache, FabricKey, Tracked};
use super::network::{Inbound, Lease, Network, Source};
use super::storage::{Fabric, Mapping};
use super::storage_name;
use super::transport::{
    ActiveTransfer, RegionHandle, RemoteHardware, RemoteSourceKey, descriptor_count, remote_path,
    select_remote_path,
};

/// What runs a copy thread's copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Runner {
    /// The copy engines of this GPU, on a stream of the copy thread's.
    Device(DeviceId),
    /// The CPU, between host buffers.
    Host,
    /// This process's NIXL agent or Transfer Engine, with READs from and
    /// WRITEs into another host through the network adapters.
    Network,
}

/// A copy thread: the link it moves bytes over, what runs its copies, and,
/// for a link from or to another host's storage, the path its copies take.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ThreadKey {
    pub(super) link: Link,
    pub(super) runner: Runner,
    /// `None` for a link within the host.
    pub(super) path: Option<RemotePath>,
}

/// One end of a piece: an allocation the server gave, another host's
/// allocation imported on the copy thread's GPU, or another host's storage that a
/// READ reaches. Each holds the GPU whose context reaches it, declared after
/// what lives in that context, so that it is dropped last.
#[derive(Clone)]
pub(super) enum End {
    /// An allocation the server gave, and the hold on the GPU whose session
    /// maps or registers it: a device allocation's own GPU; for host
    /// storage, the GPU whose copy engines run the copy, and none when the
    /// CPU copies it or a READ writes it.
    Given {
        mapped: Arc<Mapping>,
        hold: Option<Hold>,
    },
    /// Another host's allocation of the fabric, imported on the GPU that
    /// runs the copy, which `_hold` holds.
    Fabric {
        import: Arc<Tracked<Fabric>>,
        _hold: Hold,
    },
    Remote(Arc<Source>),
}

impl End {
    /// Whether the end is host storage of this host (registered, so page-locked), which a GPU's
    /// copy engines reach over the host interface.
    fn on_host(&self) -> bool {
        matches!(self, End::Given { mapped, .. } if matches!(mapped.link_end(), LinkEnd::Host))
    }

    /// Bounds- and permission-checked host pointer for `[offset, offset + bytes)` in this
    /// process's own host mapping, used by [`HostCopier`].
    fn host_ptr(&self, offset: u64, bytes: u64, write: bool) -> Result<*mut u8, String> {
        match self {
            End::Given { mapped, hold: None } => mapped.host_ptr(offset, bytes, write),
            End::Remote(_) => {
                Err("another host's storage is read by a READ, not copied by address".into())
            }
            _ => Err("a copy's runner does not reach one of its ends".into()),
        }
    }

    /// Fixed-stride segment granularity in bytes when this end is a GPU-registered host
    /// allocation; `None` for device allocations, fabric imports, or remote sources.
    fn host_segment_bytes(&self, background: &Background) -> Result<Option<u64>, String> {
        match self {
            End::Given {
                mapped,
                hold: Some(hold),
            } if matches!(mapped.link_end(), LinkEnd::Host) => Ok(Some(
                hold.session(background)?.host_segment_bytes(mapped) as u64,
            )),
            _ => Ok(None),
        }
    }

    /// Non-blocking sibling of [`Self::device_range_for`]: populates `cache` when the underlying
    /// mapping/segment is already cached or uncontended, and records its `(id, seg_idx)` key in
    /// `skipped` without blocking when another copy thread is already importing/registering it.
    fn try_device_range_for(
        &self,
        background: &Background,
        offset: u64,
        bytes: u64,
        cache: &mut HashMap<(u64, u64), (DeviceRange, u64)>,
        skipped: &mut HashSet<(u64, u64)>,
    ) -> Result<(), String> {
        match self {
            End::Given {
                mapped,
                hold: Some(hold),
            } => {
                let id = mapped.id();
                match mapped.link_end() {
                    LinkEnd::Device { .. } => {
                        let key = (id, 0);
                        if cache.contains_key(&key) || skipped.contains(&key) {
                            return Ok(());
                        }
                        match hold
                            .session(background)?
                            .try_device_range(background, mapped)?
                        {
                            Some(range) => {
                                cache.insert(key, (range, 0));
                            }
                            None => {
                                skipped.insert(key);
                            }
                        }
                        Ok(())
                    }
                    LinkEnd::Host => {
                        let session = hold.session(background)?;
                        let seg_bytes = session.host_segment_bytes(mapped) as u64;
                        let seg_idx =
                            segment_index_for_offset(offset, bytes, mapped.bytes(), seg_bytes);
                        let key = (id, seg_idx);
                        if cache.contains_key(&key) || skipped.contains(&key) {
                            return Ok(());
                        }
                        let seg_idx_usize = usize::try_from(seg_idx)
                            .map_err(|_| "a host segment index exceeds the address space")?;
                        match session.try_host_range_segment(background, mapped, seg_idx_usize)? {
                            Some(resolved) => {
                                cache.insert(key, resolved);
                            }
                            None => {
                                skipped.insert(key);
                            }
                        }
                        Ok(())
                    }
                    LinkEnd::Remote { .. } => {
                        Err("the server gives allocations of this host only".into())
                    }
                }
            }
            End::Fabric { import, .. } => {
                let _ = import.try_range(background)?;
                Ok(())
            }
            End::Remote(_) => {
                Err("another host's storage is read by a READ, not copied by address".into())
            }
            End::Given { hold: None, .. } => {
                Err("a copy's runner does not reach one of its ends".into())
            }
        }
    }

    /// Resolves the end's base [`DeviceRange`] and its starting byte offset inside the allocation
    /// for `[offset, offset + bytes)`. Device and fabric allocations return `(whole_range, 0)`;
    /// host allocations return the single fixed-stride segment containing `[offset, offset + bytes)`
    /// so sparse host-region `memfd`s never pin unfaulted tail pages.
    fn device_range_for(
        &self,
        background: &Background,
        offset: u64,
        bytes: u64,
        cache: &mut HashMap<(u64, u64), (DeviceRange, u64)>,
    ) -> Result<(DeviceRange, u64), String> {
        match self {
            End::Given {
                mapped,
                hold: Some(hold),
            } => {
                let id = mapped.id();
                match mapped.link_end() {
                    LinkEnd::Device { .. } => {
                        if let Some(&cached) = cache.get(&(id, 0)) {
                            return Ok(cached);
                        }
                        let range = hold.session(background)?.device_range(background, mapped)?;
                        cache.insert((id, 0), (range, 0));
                        Ok((range, 0))
                    }
                    LinkEnd::Host => {
                        let session = hold.session(background)?;
                        let seg_bytes = session.host_segment_bytes(mapped) as u64;
                        let seg_idx =
                            segment_index_for_offset(offset, bytes, mapped.bytes(), seg_bytes);
                        if let Some(&cached) = cache.get(&(id, seg_idx)) {
                            return Ok(cached);
                        }
                        let seg_idx_usize = usize::try_from(seg_idx)
                            .map_err(|_| "a host segment index exceeds the address space")?;
                        let resolved =
                            session.host_range_segment(background, mapped, seg_idx_usize)?;
                        cache.insert((id, seg_idx), resolved);
                        Ok(resolved)
                    }
                    LinkEnd::Remote { .. } => {
                        Err("the server gives allocations of this host only".into())
                    }
                }
            }
            End::Fabric { import, .. } => Ok((import.range(background)?, 0)),
            End::Remote(_) => {
                Err("another host's storage is read by a READ, not copied by address".into())
            }
            End::Given { hold: None, .. } => {
                Err("a copy's runner does not reach one of its ends".into())
            }
        }
    }

    /// Builds a [`platform::Lease`] for `[offset, offset + bytes)` of this end, caching
    /// per-allocation (and for host allocations, per-segment) [`DeviceRange`] lookups in `cache`
    /// across a batched submission so many small pieces acquire the GPU session lock once per
    /// segment instead of once per piece.
    fn lease_cached(
        &self,
        background: &Background,
        offset: u64,
        bytes: u64,
        cache: &mut HashMap<(u64, u64), (DeviceRange, u64)>,
    ) -> Result<platform::Lease, String> {
        let (base, seg_start) = self.device_range_for(background, offset, bytes, cache)?;
        let rel_offset = offset
            .checked_sub(seg_start)
            .ok_or_else(|| "a piece's offset precedes its host segment".to_owned())?;
        let rel_offset = usize::try_from(rel_offset)
            .map_err(|_| "a piece's range runs past the address space")?;
        let bytes =
            usize::try_from(bytes).map_err(|_| "a piece's range exceeds the address space")?;
        let range = base
            .slice(rel_offset, bytes)
            .map_err(|error| format!("a piece's range: {error}"))?;
        let owner = Arc::new(self.clone());
        // SAFETY: `owner` keeps the allocation (`Mapping`, `Fabric`) and the GPU session `Hold`
        // alive for the full lifetime of the lease; `range` is a verified slice of `base`.
        Ok(unsafe {
            match self.on_host() {
                true => platform::Lease::page_locked(owner, range),
                false => platform::Lease::new(owner, range),
            }
        })
    }
}

/// Segment index containing `[offset, offset + bytes)` within a mapping of `total_bytes`,
/// clamping a zero-byte end-of-mapping slice onto the final segment.
fn segment_index_for_offset(offset: u64, bytes: u64, total_bytes: u64, seg_bytes: u64) -> u64 {
    if bytes == 0 && offset == total_bytes && offset > 0 {
        (offset - 1) / seg_bytes
    } else {
        offset / seg_bytes
    }
}

/// Whether `[offset, offset + extent)` lies strictly within a single fixed-stride segment when
/// `segment` is `Some(s)`.
fn within_single_segment(offset: u64, extent: u64, segment: Option<u64>) -> Result<bool, String> {
    let Some(seg) = segment else {
        return Ok(true);
    };
    if extent == 0 {
        return Ok(true);
    }
    let last = offset
        .checked_add(extent - 1)
        .ok_or_else(|| "a copy span overflows the address space".to_owned())?;
    Ok(offset / seg == last / seg)
}

/// Splits a contiguous 1D span into sub-spans that never cross `segments` (`(src, dst)`)
/// boundaries.
fn push_1d_segmented<E: Clone>(
    (source, destination): (&E, &E),
    (mut src_off, mut dst_off): (u64, u64),
    mut rem: u64,
    (src_segment, dst_segment): (Option<u64>, Option<u64>),
    out: &mut Vec<Span<E>>,
) {
    while rem > 0 {
        let mut step = rem;
        if let Some(seg) = src_segment {
            step = step.min(seg - (src_off % seg));
        }
        if let Some(seg) = dst_segment {
            step = step.min(seg - (dst_off % seg));
        }
        out.push(Span {
            source: source.clone(),
            source_offset: src_off,
            destination: destination.clone(),
            destination_offset: dst_off,
            bytes: step,
            rows: 1,
            source_pitch: step,
            destination_pitch: step,
        });
        src_off += step;
        dst_off += step;
        rem -= step;
    }
}

/// Coalesced run of consecutive 2D rows sharing the same `(src_seg, dst_seg)` segment indices.
struct SegmentedRowRun {
    src_start: u64,
    dst_start: u64,
    rows: u64,
    src_seg: Option<u64>,
    dst_seg: Option<u64>,
}

/// Splits `piece` into the minimum sequence of sub-spans such that every emitted sub-span lies
/// strictly within a single fixed-stride segment on each end where `src_segment`/`dst_segment` is
/// `Some(seg_bytes)`.
///
/// Fast path: when neither end is segmented or the entire span already fits in one segment on
/// every segmented end, pushes `piece.clone()` directly. For 2D pitched spans (`rows > 1`),
/// consecutive rows sharing the same `(src_seg, dst_seg)` remain coalesced as one pitched sub-span;
/// any individual row crossing a segment boundary splits cleanly into 1D sub-spans.
fn split_span_for_segments<E: Clone>(
    piece: &Span<E>,
    src_segment: Option<u64>,
    dst_segment: Option<u64>,
    out: &mut Vec<Span<E>>,
) -> Result<(), String> {
    if (src_segment.is_none() && dst_segment.is_none()) || piece.bytes == 0 || piece.rows == 0 {
        out.push(piece.clone());
        return Ok(());
    }
    let src_extent = piece_extent(piece.rows, piece.bytes, piece.source_pitch)
        .ok_or_else(|| "a piece's source range overflows".to_owned())?;
    let dst_extent = piece_extent(piece.rows, piece.bytes, piece.destination_pitch)
        .ok_or_else(|| "a piece's destination range overflows".to_owned())?;
    if within_single_segment(piece.source_offset, src_extent, src_segment)?
        && within_single_segment(piece.destination_offset, dst_extent, dst_segment)?
    {
        out.push(piece.clone());
        return Ok(());
    }
    if piece.rows == 1 {
        push_1d_segmented(
            (&piece.source, &piece.destination),
            (piece.source_offset, piece.destination_offset),
            piece.bytes,
            (src_segment, dst_segment),
            out,
        );
        return Ok(());
    }

    // Coalesce consecutive rows that each lie in one segment and share the same (src_seg, dst_seg).
    let mut run: Option<SegmentedRowRun> = None;
    let flush_run = |run: &mut Option<SegmentedRowRun>, out: &mut Vec<Span<E>>| {
        if let Some(active) = run.take() {
            out.push(Span {
                source: piece.source.clone(),
                source_offset: active.src_start,
                destination: piece.destination.clone(),
                destination_offset: active.dst_start,
                bytes: piece.bytes,
                rows: active.rows,
                source_pitch: piece.source_pitch,
                destination_pitch: piece.destination_pitch,
            });
        }
    };

    for row in 0..piece.rows {
        let r_src = row
            .checked_mul(piece.source_pitch)
            .and_then(|step| piece.source_offset.checked_add(step))
            .ok_or_else(|| "a piece's source row overflows".to_owned())?;
        let r_dst = row
            .checked_mul(piece.destination_pitch)
            .and_then(|step| piece.destination_offset.checked_add(step))
            .ok_or_else(|| "a piece's destination row overflows".to_owned())?;
        let single_row_fits = within_single_segment(r_src, piece.bytes, src_segment)?
            && within_single_segment(r_dst, piece.bytes, dst_segment)?;
        if !single_row_fits {
            flush_run(&mut run, out);
            push_1d_segmented(
                (&piece.source, &piece.destination),
                (r_src, r_dst),
                piece.bytes,
                (src_segment, dst_segment),
                out,
            );
            continue;
        }
        let src_seg_idx = src_segment.map(|s| r_src / s);
        let dst_seg_idx = dst_segment.map(|d| r_dst / d);
        match &mut run {
            Some(active) if active.src_seg == src_seg_idx && active.dst_seg == dst_seg_idx => {
                active.rows += 1;
            }
            _ => {
                flush_run(&mut run, out);
                run = Some(SegmentedRowRun {
                    src_start: r_src,
                    dst_start: r_dst,
                    rows: 1,
                    src_seg: src_seg_idx,
                    dst_seg: dst_seg_idx,
                });
            }
        }
    }
    flush_run(&mut run, out);
    Ok(())
}

/// Maximum wait time past a network chunk's expected arrival, so a wedged RDMA operation or hung
/// peer cannot pin a copy thread forever: a chunk not seen to end by then is lost
/// ([`Copied::Lost`]), and its regions stay held.
const NETWORK_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// A task as the copy threads run it.
struct TaskState {
    /// Pieces queued and not taken whole.
    pieces: usize,
    /// Chunks submitted, or waiting for their budget, and not completed.
    running: usize,
    copied: u64,
    /// How the task ends, once a cancellation, a failure or a lost chunk decided it; a lost
    /// chunk decides it whatever decided it before.
    end: Option<TaskStatus>,
    reported: Instant,
    /// When the task's pieces were queued, and how many there were: the
    /// task's time on the copy threads, which its end reports.
    queued: Instant,
    queued_pieces: usize,
    /// The links its pieces copy over, which a halving of its tasks names.
    links: HashSet<Link>,
    /// Per-link bandwidth share caps in `[Throttle::FLOOR, 1.0]` for pre-copy tasks, combined with
    /// each link's serving-step feedback throttle (`min(throttle_share, cap)`).
    pre_copy: HashMap<Link, f64>,
    /// The spans of its rounds after the one queued, by round, and the priority they queue at.
    later: BTreeMap<u32, Vec<(ThreadKey, Span<End>)>>,
    priority: Priority,
    /// The timeline of its rounds, which its end reports beside a copy manifest's prediction.
    timeline: Timeline,
}

/// When each round of a task ran: the round's queueing, its first chunk's start and its last
/// chunk's end. The wait from a round's queueing to its first chunk is what the barrier between
/// rounds costs beyond the copies (copy threads that ended with the round before start again);
/// a round's span from its first chunk to its last is its copy time.
#[derive(Default)]
struct Timeline {
    /// The round queued last: when it queued and when its first chunk started.
    current: Option<(Instant, Option<Instant>)>,
    /// Each ended round's wait before its first chunk and its copy time, in seconds.
    rounds: Vec<(f64, f64)>,
}

impl Timeline {
    fn queued(&mut self, now: Instant) {
        self.current = Some((now, None));
    }

    fn started(&mut self, now: Instant) {
        if let Some((_, first @ None)) = &mut self.current {
            *first = Some(now);
        }
    }

    fn ended(&mut self, now: Instant) {
        if let Some((queued, first)) = self.current.take() {
            let first = first.unwrap_or(now);
            self.rounds.push((
                first.duration_since(queued).as_secs_f64(),
                now.duration_since(first).as_secs_f64(),
            ));
        }
    }
}

/// A link's byte budget: a share of its bandwidth, and the token bucket
/// that holds the link to it.
struct Budget {
    share: f64,
    /// When a restoration started, and the share then.
    restoring: Option<(Instant, f64)>,
    /// Number of times serving-step feedback (`Throttle::Halve`) lowered this link's budget.
    halvings: u64,
    /// Bytes the link may move before it waits; negative while a chunk
    /// charged ahead of its rate.
    tokens: f64,
    refilled: Instant,
}

impl Budget {
    fn new(now: Instant) -> Self {
        Self {
            share: 1.0,
            restoring: None,
            halvings: 0,
            tokens: f64::INFINITY,
            refilled: now,
        }
    }

    fn share(&self, now: Instant) -> f64 {
        match self.restoring {
            Some((since, from)) => (from
                + Throttle::RESTORE_PER_SECOND * now.duration_since(since).as_secs_f64())
            .min(1.0),
            None => self.share,
        }
    }

    /// Effective share combining serving-step feedback throttle with a task's pre-copy cap.
    fn effective_share(&self, now: Instant, cap: f64) -> f64 {
        self.share(now).min(cap).clamp(Throttle::FLOOR, 1.0)
    }

    fn change(&mut self, throttle: Throttle, now: Instant) {
        let share = self.share(now);
        match throttle {
            Throttle::Halve => {
                self.share = (share / 2.0).max(Throttle::FLOOR);
                self.restoring = None;
                self.halvings = self.halvings.saturating_add(1);
            }
            Throttle::Restore => {
                self.share = share;
                if self.restoring.is_none() && share < 1.0 {
                    self.restoring = Some((now, share));
                }
            }
        }
    }

    /// Add the tokens the link earned since the last refill, at its effective share of
    /// `bandwidth` bytes per second, up to `capacity` bytes.
    fn refill(&mut self, bandwidth: f64, capacity: f64, now: Instant, cap: f64) {
        let rate = self.effective_share(now, cap) * bandwidth;
        let elapsed = now.duration_since(self.refilled).as_secs_f64();
        self.refilled = now;
        self.tokens = (self.tokens + rate * elapsed).min(capacity);
    }

    /// Charge `bytes` of a link of `bandwidth`, whose bucket holds `capacity` bytes.
    fn charge(&mut self, bytes: u64, bandwidth: f64, capacity: f64, now: Instant, cap: f64) {
        self.refill(bandwidth, capacity, now, cap);
        self.tokens -= bytes as f64;
    }

    /// How long until the bytes charged are covered, at the link's effective share now.
    fn delay(&mut self, bandwidth: f64, capacity: f64, now: Instant, cap: f64) -> Duration {
        self.refill(bandwidth, capacity, now, cap);
        let rate = self.effective_share(now, cap) * bandwidth;
        if self.tokens >= 0.0 || rate <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(-self.tokens / rate)
        }
    }

    /// Give back `bytes` a chunk charged and did not copy.
    fn refund(&mut self, bytes: u64) {
        self.tokens += bytes as f64;
    }
}

/// The spans of one copy thread, by priority, each tagged with its task ID.
#[derive(Default)]
struct Queue {
    levels: [VecDeque<(u64, Span<End>)>; Priority::COUNT],
}

/// What the copy threads share with the main thread.
struct State {
    tasks: HashMap<u64, TaskState>,
    queues: HashMap<ThreadKey, Queue>,
    /// The copy threads whose thread runs.
    running: HashSet<ThreadKey>,
    /// Copy threads a task's next round queued pieces on while they did not run, which the
    /// Transfer Server's main thread starts ([`Threads::reports`]).
    starting: Vec<ThreadKey>,
    budgets: HashMap<Link, Budget>,
    /// Each report: the task, the bytes it copied, and its end once it
    /// ended.
    reports: Vec<(u64, u64, Option<TaskStatus>)>,
    /// Links from other hosts copy threads started on, at their calibrated
    /// bandwidths, not reported yet.
    remote_links: Vec<LinkBandwidth>,
    /// Links from other hosts reported so far.
    reported_links: HashSet<Link>,
    /// What lost chunks may still use ([`Copied::Lost`]): kept while the process runs, since
    /// only the process's end shows that the transport stopped using it.
    stranded: Vec<Box<dyn Send>>,
    /// Monotonic counter incremented whenever `next_round` enqueues pieces so parked threads wake.
    work_seq: u64,
    /// Per-device reclaim generation incremented by `CopyThreads::release_device` so parked copy
    /// threads release streams and GPU `Hold`s for reclaimed devices.
    device_reclaim_gen: HashMap<DeviceId, u64>,
    /// Set by `CopyThreads::shutdown` so parked copy threads exit cleanly.
    stopping: bool,
}

/// Maximum number of small pieces coalesced into a single batched GPU copy submission and
/// completion event on a device copy thread (matching [`platform::COPY_BATCH_CAPACITY`] while
/// keeping preemption latency bounded by `Sizing::bytes`).
const MAX_DEVICE_BATCH_PIECES: usize = platform::COPY_BATCH_CAPACITY;

/// Maximum number of small pieces coalesced into a single RDMA submission on a network copy
/// thread, reducing per-piece NIXL/UCX descriptor-list and agent-mutex overhead by orders of
/// magnitude while keeping pacing and preemption latency bounded by `Sizing::bytes`.
const MAX_NETWORK_BATCH_PIECES: usize = 256;

/// Maximum individual row descriptors packed into a single RDMA request so 2D pitched batches
/// keep per-request NIXL/UCX critical sections bounded.
const MAX_NETWORK_BATCH_DESCRIPTORS: usize = 512;

/// What a copy thread does next.
enum Next {
    /// Copy this batch of one or more chunks belonging to `task`.
    Batch(u64, Vec<Span<End>>),
    /// Nothing is queued: complete the oldest batch in flight.
    Busy,
    /// Nothing is queued or in flight; drop auxiliary GPU streams/holds for these devices before
    /// parking again.
    ReleaseAuxDevices(Vec<DeviceId>),
    /// Nothing is queued or in flight and either shutdown or this device's reclaim was requested:
    /// the thread left `state.running` and exits.
    Exit,
}

impl State {
    /// Takes a batch of up to `max_pieces` chunks (totaling at most `chunk` bytes after the first
    /// piece) belonging to the same task from the highest-priority non-empty queue of `thread`.
    ///
    /// Always takes at least one chunk (splitting an oversized piece just as single-chunk dequeue
    /// does) and stops at task boundaries so per-task pacing caps, cancellation, and progress
    /// accounting remain exact.
    fn take_batch(
        &mut self,
        thread: &ThreadKey,
        chunk: u64,
        max_pieces: usize,
    ) -> Option<(u64, Vec<Span<End>>)> {
        let max_pieces = max_pieces.max(1);
        let queue = self.queues.get_mut(thread)?;
        let level = queue.levels.iter_mut().find(|level| !level.is_empty())?;

        let mut taken_batch = Vec::new();
        let mut total_bytes: u64 = 0;
        let mut whole_taken: usize = 0;
        let mut task_id: Option<u64> = None;

        while taken_batch.len() < max_pieces {
            let Some((front_task, front)) = level.front_mut() else {
                break;
            };
            if let Some(expected_task) = task_id
                && *front_task != expected_task
            {
                break;
            }
            let remaining = if taken_batch.is_empty() {
                chunk
            } else {
                let left = chunk.saturating_sub(total_bytes);
                if left == 0 || (front.rows > 1 && front.bytes > left) {
                    break;
                }
                left
            };

            let item_task = *front_task;
            let mut taken = front.clone();
            let whole = if front.rows > 1 {
                // Rows at a pitch are taken whole, as many as fit the remaining budget, and at
                // least one for the first piece in the batch.
                let rows = (remaining / front.bytes.max(1)).clamp(1, front.rows);
                taken.rows = rows;
                front.rows -= rows;
                front.source_offset += rows * front.source_pitch;
                front.destination_offset += rows * front.destination_pitch;
                front.rows == 0
            } else {
                let bytes = front.bytes.min(remaining);
                taken.bytes = bytes;
                front.bytes -= bytes;
                front.source_offset += bytes;
                front.destination_offset += bytes;
                front.bytes == 0
            };

            task_id.get_or_insert(item_task);
            total_bytes = total_bytes.saturating_add(taken.copied());
            if whole {
                level.pop_front();
                whole_taken += 1;
            }
            taken_batch.push(taken);

            if total_bytes >= chunk {
                break;
            }
        }

        let task_id = task_id?;
        if let Some(task) = self.tasks.get_mut(&task_id) {
            task.pieces -= whole_taken;
            task.running += taken_batch.len();
            task.timeline.started(Instant::now());
        }
        Some((task_id, taken_batch))
    }

    /// Take every queued span of `task` out of its queue. The caller drops
    /// them once it released the lock: the last holds of a GPU close its
    /// session as they drop.
    fn dequeue(&mut self, task: u64) -> Vec<Span<End>> {
        let mut dequeued = Vec::new();
        for queue in self.queues.values_mut() {
            for level in &mut queue.levels {
                let (kept, removed): (VecDeque<_>, VecDeque<_>) = std::mem::take(level)
                    .into_iter()
                    .partition(|(item_task, _)| *item_task != task);
                *level = kept;
                dequeued.extend(removed.into_iter().map(|(_, span)| span));
            }
        }
        if let Some(state) = self.tasks.get_mut(&task) {
            state.pieces = 0;
            let later = std::mem::take(&mut state.later);
            dequeued.extend(later.into_values().flatten().map(|(_, span)| span));
        }
        dequeued
    }

    /// Queue the spans of `task`'s next round on their copy threads, noting the threads that do
    /// not run for the main thread to start; false when it has no round left.
    fn next_round(&mut self, task: u64) -> bool {
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        let Some((_, pieces)) = state.later.pop_first() else {
            return false;
        };
        state.pieces = pieces.len();
        state.timeline.queued(Instant::now());
        let level = state.priority.rank();
        for (thread, span) in pieces {
            if self.running.insert(thread.clone()) {
                self.starting.push(thread.clone());
            }
            self.queues.entry(thread).or_default().levels[level].push_back((task, span));
        }
        self.work_seq = self.work_seq.wrapping_add(1);
        true
    }

    /// Whether `task` ended or its end is decided: a chunk of it waiting for
    /// its budget is not copied.
    fn ended(&self, task: u64) -> bool {
        self.tasks
            .get(&task)
            .is_none_or(|state| state.end.is_some())
    }

    /// Report `task` ended when nothing of it is queued or running, or its
    /// progress when it last reported at least `progress` ago. Returns
    /// whether a report was made.
    fn report(&mut self, task: u64, now: Instant, progress: Duration) -> bool {
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        if state.pieces == 0 && state.running == 0 {
            state.timeline.ended(now);
        }
        // A round ended: the next one queues, unless the task's end is decided.
        if state.pieces == 0 && state.running == 0 && state.end.is_none() && self.next_round(task) {
            self.reports.push((task, self.tasks[&task].copied, None));
            return true;
        }
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        if state.pieces == 0 && state.running == 0 {
            let end = state.end.take().unwrap_or(TaskStatus::Complete);
            let copied = state.copied;
            // The task's time on the copy threads: the waits before each round's first chunk
            // (the barriers between rounds) and the rounds' copy times, in milliseconds.
            let rounds = &state.timeline.rounds;
            let waits: f64 = rounds.iter().map(|(wait, _)| wait).sum();
            let copies: Vec<u64> = rounds
                .iter()
                .map(|(_, copy)| (copy * 1e3).round() as u64)
                .collect();
            let budget_halvings: u64 = state
                .links
                .iter()
                .filter_map(|link| self.budgets.get(link))
                .map(|budget| budget.halvings)
                .sum();
            tracing::info!(
                task,
                pieces = state.queued_pieces,
                bytes = copied,
                queued_ms = now.duration_since(state.queued).as_millis() as u64,
                rounds = rounds.len(),
                round_waits_ms = (waits * 1e3).round() as u64,
                round_copies_ms = ?copies,
                budget_halvings,
                "a transfer task left the threads"
            );
            self.tasks.remove(&task);
            self.reports.push((task, copied, Some(end)));
            return true;
        }
        if now.duration_since(state.reported) >= progress {
            state.reported = now;
            self.reports.push((task, state.copied, None));
            return true;
        }
        false
    }

    /// `count` chunks of `task` completed together, copying `bytes`, failed, or were lost. Returns
    /// whether a report was made, and the pieces a failure or a loss dequeued.
    fn complete_batch(
        &mut self,
        task: u64,
        count: usize,
        bytes: u64,
        copied: Copied,
        now: Instant,
        progress: Duration,
    ) -> (bool, Vec<Span<End>>) {
        let (end, held) = match copied {
            Copied::Whole => (None, None),
            Copied::Failed(message) => (
                Some(TaskStatus::Failed {
                    failure: TaskFailure::Copy,
                    message,
                }),
                None,
            ),
            Copied::Lost { message, held } => (Some(TaskStatus::Lost { message }), Some(held)),
        };
        // A lost chunk's transfer and ends outlive its task, whatever becomes of the task.
        self.stranded.extend(held);
        let Some(state) = self.tasks.get_mut(&task) else {
            return (false, Vec::new());
        };
        state.running -= count;
        let dequeued = match end {
            None => {
                state.copied += bytes;
                Vec::new()
            }
            Some(end) => {
                let lost = matches!(end, TaskStatus::Lost { .. });
                if state.end.is_none()
                    || (lost && !matches!(state.end, Some(TaskStatus::Lost { .. })))
                {
                    state.end = Some(end);
                }
                self.dequeue(task)
            }
        };
        (self.report(task, now, progress), dequeued)
    }

    /// `count` chunks of `task` that waited for their budget are not copied: their task ended
    /// meanwhile. Returns whether a report was made.
    fn abandon_batch(&mut self, task: u64, count: usize, now: Instant, progress: Duration) -> bool {
        if let Some(state) = self.tasks.get_mut(&task) {
            state.running -= count;
        }
        self.report(task, now, progress)
    }
}

/// The state behind its lock, the main thread's wake-up, and what every copy
/// thread sizes its chunks by.
struct Shared {
    state: Mutex<State>,
    /// Signalled when a budget's rate changes or a task's end is decided, which
    /// a chunk waiting for its budget takes up at once.
    paced: Condvar,
    /// Signalled when new pieces are queued, a device reclaim is requested, or shutdown begins so
    /// parked copy threads wake immediately.
    work_available: Condvar,
    /// The write end of the main thread's wake pipe, written when a report
    /// is made.
    wake: OwnedFd,
    calibration: Arc<Calibration>,
    /// Each GPU's UUID, by the device that runs its copy threads.
    gpus: HashMap<DeviceId, [u8; 16]>,
    /// The time a chunk lasts at its link's bandwidth, in nanoseconds: the server may change it
    /// while threads run ([`CopyThreads::pace`]), and each thread sizes its next chunk by the
    /// value it reads then.
    chunk: AtomicU64,
    /// How often a running task reports its progress at most, in nanoseconds, read at each
    /// report.
    progress: AtomicU64,
    /// The host's page size, which chunks are whole multiples of.
    page: u64,
}

/// `duration` in whole nanoseconds, the longest a `u64` holds at most.
fn nanoseconds(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }

    /// The time a chunk lasts at its link's bandwidth now.
    fn chunk(&self) -> Duration {
        Duration::from_nanos(self.chunk.load(Ordering::Relaxed))
    }

    /// How often a running task reports its progress at most now.
    fn progress(&self) -> Duration {
        Duration::from_nanos(self.progress.load(Ordering::Relaxed))
    }

    fn wake_main(&self) {
        let _ = rustix::io::write(&self.wake, b"x");
    }

    /// The cost of `thread`'s link, as the host's calibration states it: a
    /// link within the host; or copies from another host along the thread's
    /// path, into the link's destination for a READ and through the runner's
    /// GPU over the fabric, which is reported the first time a thread starts
    /// on it.
    fn cost(&self, thread: &ThreadKey) -> Result<Cost, String> {
        let link = &thread.link;
        let Some(path) = thread.path else {
            return self.calibration.link(link).ok_or_else(|| {
                format!(
                    "the host's calibration states no link from {} to {}",
                    storage_name(&link.source),
                    storage_name(&link.destination)
                )
            });
        };
        let end = match (path, thread.runner) {
            // A WRITE's local end is its source, whose RDMA rate the READs into it measure.
            (RemotePath::Read | RemotePath::Mooncake, _)
                if matches!(link.destination, LinkEnd::Remote { .. }) =>
            {
                link.source.clone()
            }
            (RemotePath::Read | RemotePath::Mooncake, _) => link.destination.clone(),
            (RemotePath::Fabric, Runner::Device(device)) => {
                let gpu = self
                    .gpus
                    .get(&device)
                    .ok_or_else(|| format!("{device} is not calibrated"))?;
                LinkEnd::Device { gpu: *gpu }
            }
            (RemotePath::Fabric, Runner::Host | Runner::Network) => {
                return Err(
                    "a GPU of this host copies another host's storage of the fabric".into(),
                );
            }
        };
        let cost = self.calibration.remote(path, &end).ok_or_else(|| {
            format!(
                "the host's calibration states no rate of copies from another host ({path:?}) \
                 into {}",
                storage_name(&end)
            )
        })?;
        let mut state = self.lock();
        if state.reported_links.insert(link.clone()) {
            tracing::info!(
                ?link,
                gigabytes_per_second = cost.bytes_per_second as f64 / 1e9,
                "copies over a link from another host start"
            );
            state.remote_links.push(LinkBandwidth {
                link: link.clone(),
                bytes_per_second: cost.bytes_per_second,
            });
            drop(state);
            self.wake_main();
        }
        Ok(cost)
    }

    /// Sleeps up to `duration` on `paced`, waking immediately when `CopyThreads::shutdown` sets
    /// `stopping` (`WaitAction::Cancel`) or `CopyThreads::cancel(task)` ends `task`
    /// (`WaitAction::PollNow`).
    fn wait_transfer_slice(&self, task: u64, duration: Duration) -> crate::timer::WaitAction {
        let state = self.lock();
        if state.stopping {
            return crate::timer::WaitAction::Cancel;
        }
        if state.ended(task) {
            return crate::timer::WaitAction::PollNow;
        }
        let (state, _) = ::service::wait_timeout(&self.paced, state, duration);
        if state.stopping {
            crate::timer::WaitAction::Cancel
        } else if state.ended(task) {
            crate::timer::WaitAction::PollNow
        } else {
            crate::timer::WaitAction::Continue
        }
    }

    fn is_stopping_or_ended(&self, task: u64) -> bool {
        let state = self.lock();
        state.stopping || state.ended(task)
    }

    fn device_reclaim_gen(&self, device: DeviceId) -> u64 {
        self.lock()
            .device_reclaim_gen
            .get(&device)
            .copied()
            .unwrap_or(0)
    }

    /// Non-blocking check for queued or in-flight work on `thread`. Returns `None` when nothing
    /// is queued and `busy` is false so the caller can flush burst telemetry and park.
    fn try_next_batch(
        &self,
        thread: &ThreadKey,
        chunk: u64,
        max_pieces: usize,
        busy: bool,
    ) -> Option<Next> {
        let mut state = self.lock();
        if let Some((task, pieces)) = state.take_batch(thread, chunk, max_pieces) {
            return Some(Next::Batch(task, pieces));
        }
        if busy {
            return Some(Next::Busy);
        }
        None
    }

    /// Parks an idle copy thread on `work_available` until new pieces arrive for `thread`,
    /// `pinned_device` or an `aux_device_gens` entry is reclaimed, or shutdown begins. A thread
    /// returning [`Next::Exit`] leaves `state.running` under the same lock that observed its
    /// queue empty, so any piece queued afterwards spawns a fresh thread.
    fn wait_next_batch(
        &self,
        thread: &ThreadKey,
        chunk: u64,
        max_pieces: usize,
        pinned_device: Option<(DeviceId, u64)>,
        aux_device_gens: Option<&HashMap<DeviceId, u64>>,
    ) -> Next {
        let mut state = self.lock();
        loop {
            if let Some((task, pieces)) = state.take_batch(thread, chunk, max_pieces) {
                return Next::Batch(task, pieces);
            }
            if state.stopping {
                state.running.remove(thread);
                return Next::Exit;
            }
            if let Some((device, seen_gen)) = pinned_device
                && state.device_reclaim_gen.get(&device).copied().unwrap_or(0) != seen_gen
            {
                state.running.remove(thread);
                return Next::Exit;
            }
            if let Some(aux_gens) = aux_device_gens {
                let reclaimed: Vec<DeviceId> = aux_gens
                    .iter()
                    .filter(|(device, seen_gen)| {
                        state.device_reclaim_gen.get(device).copied().unwrap_or(0) != **seen_gen
                    })
                    .map(|(device, _)| *device)
                    .collect();
                if !reclaimed.is_empty() {
                    return Next::ReleaseAuxDevices(reclaimed);
                }
            }
            state = ::service::wait(&self.work_available, state);
        }
    }

    /// Charge a batch of `count` chunks (`bytes` total) of `task` to `link`'s budget and wait until
    /// the budget covers it. The wait is cut short by a change of the budget's rate (a throttle)
    /// and by the end of `task`, which abandons the batch and refunds its bytes. Returns whether
    /// the batch is to be copied.
    fn pace_batch(
        &self,
        link: &Link,
        task: u64,
        count: usize,
        bytes: u64,
        sizing: &Sizing,
    ) -> bool {
        let capacity = (sizing.depth as u64 * sizing.bytes) as f64;
        let mut state = self.lock();
        let cap = state
            .tasks
            .get(&task)
            .and_then(|task| task.pre_copy.get(link))
            .copied()
            .unwrap_or(1.0);
        let charged = Instant::now();
        state
            .budgets
            .entry(link.clone())
            .or_insert_with(|| Budget::new(charged))
            .charge(bytes, sizing.bandwidth, capacity, charged, cap);
        loop {
            let now = Instant::now();
            if state.ended(task) {
                if let Some(budget) = state.budgets.get_mut(link) {
                    budget.refund(bytes);
                }
                let reported = state.abandon_batch(task, count, now, self.progress());
                drop(state);
                if reported {
                    self.wake_main();
                }
                return false;
            }
            let delay = state
                .budgets
                .get_mut(link)
                .map_or(Duration::ZERO, |budget| {
                    budget.delay(sizing.bandwidth, capacity, now, cap)
                });
            if delay.is_zero() {
                return true;
            }
            state = ::service::wait_timeout(&self.paced, state, delay).0;
        }
    }

    /// `pieces`, a batch of chunks belonging to `task`, completed, failed or were lost; the
    /// caller drops them after.
    fn complete_batch(&self, task: u64, pieces: &[Span<End>], copied: Copied) {
        if pieces.is_empty() {
            return;
        }
        let bytes: u64 = pieces.iter().map(Span::copied).sum();
        let failed = !matches!(copied, Copied::Whole);
        let (reported, dequeued, woke_work) = {
            let mut state = self.lock();
            let before = state.work_seq;
            let (reported, dequeued) = state.complete_batch(
                task,
                pieces.len(),
                bytes,
                copied,
                Instant::now(),
                self.progress(),
            );
            (reported, dequeued, state.work_seq != before)
        };
        drop(dequeued);
        if woke_work {
            self.work_available.notify_all();
        }
        if failed {
            // The task's chunks waiting for their budget are abandoned.
            self.paced.notify_all();
        }
        if reported {
            self.wake_main();
        }
    }

    /// Fail every chunk queued for `thread` with `message`, until nothing is
    /// queued: the thread cannot copy. It removes itself from `running` and exits immediately.
    fn refuse(&self, thread: &ThreadKey, message: &str) {
        loop {
            let next = {
                let mut state = self.lock();
                match state.take_batch(thread, u64::MAX, 1) {
                    Some(batch) => Some(batch),
                    None => {
                        state.running.remove(thread);
                        None
                    }
                }
            };
            let Some((task, pieces)) = next else {
                return;
            };
            self.complete_batch(task, &pieces, Copied::Failed(message.to_owned()));
        }
    }
}

/// How copies are cut and reported: the Transfer Server's options.
pub(super) struct Policy {
    /// The time a chunk lasts at its link's bandwidth.
    pub(super) chunk: Duration,
    /// How often a running task reports its progress at most.
    pub(super) progress: Duration,
}

/// The copy threads and their shared state, as the main thread drives them.
pub(super) struct CopyThreads {
    shared: Arc<Shared>,
    /// The NIXL agent network copy threads post their READs with.
    network: Arc<Network>,
    /// The GPUs' contexts, which GPU copy threads hold while their threads run.
    contexts: Arc<Contexts>,
    /// Managed handles of spawned copy threads, reaped as they exit and joined on shutdown.
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl CopyThreads {
    /// Copy threads that cut and report copies by `policy` at the rates of
    /// `calibration` on `gpus` (each one's device and UUID), and wake the main
    /// thread through `wake`.
    pub(super) fn new(
        wake: OwnedFd,
        policy: &Policy,
        (calibration, gpus): (Arc<Calibration>, HashMap<DeviceId, [u8; 16]>),
        network: Arc<Network>,
        contexts: Arc<Contexts>,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    tasks: HashMap::new(),
                    queues: HashMap::new(),
                    running: HashSet::new(),
                    budgets: HashMap::new(),
                    reports: Vec::new(),
                    starting: Vec::new(),
                    remote_links: Vec::new(),
                    reported_links: HashSet::new(),
                    stranded: Vec::new(),
                    work_seq: 0,
                    device_reclaim_gen: HashMap::new(),
                    stopping: false,
                }),
                paced: Condvar::new(),
                work_available: Condvar::new(),
                wake,
                calibration,
                gpus,
                chunk: AtomicU64::new(nanoseconds(policy.chunk)),
                progress: AtomicU64::new(nanoseconds(policy.progress)),
                page: rustix::param::page_size() as u64,
            }),
            network,
            contexts,
            handles: Vec::new(),
        }
    }

    /// Queue task `task`'s pieces at `priority`, the pieces of its earliest round first: each
    /// later round's queue once every chunk of the round before it completed.
    pub(super) fn submit(
        &mut self,
        task: u64,
        priority: Priority,
        pieces: Vec<ScheduledSpan>,
        pre_copy: Vec<LinkShare>,
    ) {
        self.reap_finished();
        let mut state = self.shared.lock();
        let now = Instant::now();
        let queued_pieces = pieces.len();
        let links = pieces
            .iter()
            .map(|(thread, _, _)| thread.link.clone())
            .collect();
        let pre_copy: HashMap<Link, f64> = pre_copy
            .into_iter()
            .map(|entry| {
                let share = entry.share();
                (entry.link, share)
            })
            .collect();
        let mut later: BTreeMap<u32, Vec<(ThreadKey, Span<End>)>> = BTreeMap::new();
        for (thread, round, span) in pieces {
            later.entry(round).or_default().push((thread, span));
        }
        state.tasks.insert(
            task,
            TaskState {
                pieces: 0,
                running: 0,
                copied: 0,
                end: None,
                reported: now,
                queued: now,
                queued_pieces,
                links,
                pre_copy,
                later,
                priority,
                timeline: Timeline::default(),
            },
        );
        state.next_round(task);
        let started = std::mem::take(&mut state.starting);
        drop(state);
        self.shared.work_available.notify_all();
        for thread in started {
            self.spawn(thread);
        }
    }

    /// End task `task` at once as `end`, before it copied anything: it
    /// cannot run, or it was cancelled before its pieces were queued.
    pub(super) fn end(&mut self, task: u64, end: TaskStatus) {
        self.shared.lock().reports.push((task, 0, Some(end)));
        self.shared.wake_main();
    }

    /// Cancel task `task`: its queued pieces leave, its chunks waiting for
    /// their budget are abandoned, and it ends once its submitted chunks
    /// completed, or were lost.
    pub(super) fn cancel(&mut self, task: u64) {
        let mut state = self.shared.lock();
        let Some(entry) = state.tasks.get_mut(&task) else {
            return;
        };
        if entry.end.is_none() {
            entry.end = Some(TaskStatus::Cancelled);
        }
        let dequeued = state.dequeue(task);
        let reported = state.report(task, Instant::now(), self.shared.progress());
        drop(state);
        drop(dequeued);
        self.shared.paced.notify_all();
        if reported {
            self.shared.wake_main();
        }
    }

    /// Cut every chunk from now on by `policy`: each thread sizes its next chunk by the new chunk
    /// time, and each task reports its progress by the new period from its next report.
    pub(super) fn pace(&self, policy: &Policy) {
        self.shared
            .chunk
            .store(nanoseconds(policy.chunk), Ordering::Relaxed);
        self.shared
            .progress
            .store(nanoseconds(policy.progress), Ordering::Relaxed);
    }

    /// Change the budgets of `links` and of every link a task of `tasks`
    /// copies over; a restoration that names neither restores every link
    /// whose budget is reduced.
    pub(super) fn throttle(&mut self, links: &[Link], tasks: &[u64], throttle: Throttle) {
        let now = Instant::now();
        let mut state = self.shared.lock();
        let mut changed: HashSet<Link> = links.iter().cloned().collect();
        for task in tasks {
            if let Some(entry) = state.tasks.get(task) {
                changed.extend(entry.links.iter().cloned());
            }
        }
        if changed.is_empty() && tasks.is_empty() && throttle == Throttle::Restore {
            changed = state
                .budgets
                .iter()
                .filter(|(_, budget)| budget.share(now) < 1.0)
                .map(|(link, _)| link.clone())
                .collect();
        }
        for link in changed {
            state
                .budgets
                .entry(link)
                .or_insert_with(|| Budget::new(now))
                .change(throttle, now);
        }
        drop(state);
        // Chunks waiting for their budget wait by the new rate.
        self.shared.paced.notify_all();
    }

    /// The reports made since the last call.
    pub(super) fn reports(&mut self) -> Vec<(u64, u64, Option<TaskStatus>)> {
        self.reap_finished();
        let (reports, starting) = {
            let mut state = self.shared.lock();
            (
                std::mem::take(&mut state.reports),
                std::mem::take(&mut state.starting),
            )
        };
        // The copy threads a task's next round queued pieces on while they did not run.
        for thread in starting {
            self.spawn(thread);
        }
        reports
    }

    /// The links from other hosts copy threads started on since the last
    /// call, at their calibrated bandwidths.
    pub(super) fn remote_links(&mut self) -> Vec<LinkBandwidth> {
        std::mem::take(&mut self.shared.lock().remote_links)
    }

    /// Signals parked copy threads holding a stream or [`Hold`] on `device` to release them once
    /// idle so `Contexts::request_release(device)` can close `device`'s CUDA context back to 0 MiB.
    pub(super) fn release_device(&mut self, device: DeviceId) {
        self.reap_finished();
        {
            let mut state = self.shared.lock();
            let generation = state.device_reclaim_gen.entry(device).or_insert(0);
            *generation = generation.wrapping_add(1);
        }
        self.shared.work_available.notify_all();
    }

    /// Cancels all active tasks, wakes paced and parked threads, and joins every running copy thread.
    pub(super) fn shutdown(&mut self) {
        let dequeued = {
            let mut state = self.shared.lock();
            state.stopping = true;
            let task_ids: Vec<u64> = state.tasks.keys().copied().collect();
            let mut dequeued = Vec::new();
            for task in task_ids {
                if let Some(entry) = state.tasks.get_mut(&task)
                    && entry.end.is_none()
                {
                    entry.end = Some(TaskStatus::Cancelled);
                }
                dequeued.extend(state.dequeue(task));
            }
            dequeued
        };
        drop(dequeued);
        self.shared.paced.notify_all();
        self.shared.work_available.notify_all();

        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current && handle.join().is_err() {
                tracing::warn!("a Transfer Server copy thread panicked");
            }
        }
    }

    fn reap_finished(&mut self) {
        let mut index = 0;
        while index < self.handles.len() {
            if self.handles[index].is_finished() {
                let handle = self.handles.swap_remove(index);
                if handle.join().is_err() {
                    tracing::warn!("a Transfer Server copy thread panicked");
                }
            } else {
                index += 1;
            }
        }
    }

    /// Start a thread for the copy thread `thread`.
    fn spawn(&mut self, thread: ThreadKey) {
        let shared = Arc::clone(&self.shared);
        let network = Arc::clone(&self.network);
        let contexts = Arc::clone(&self.contexts);
        // The Transfer Server serves no online steps: a copy thread's driver calls (starting its
        // GPU's session, mapping and registering the storage it copies) enter the gate at once.
        let spawned = platform::background::spawn(
            std::thread::Builder::new().name("hlse-transfer-thread".into()),
            Admission::Immediate,
            move |background| {
                let born = Instant::now();
                let cost = match shared.cost(&thread) {
                    Ok(cost) => cost,
                    Err(message) => {
                        tracing::warn!(message, "a copy thread cannot copy");
                        shared.refuse(&thread, &message);
                        return;
                    }
                };
                match thread.runner {
                    Runner::Device(device) => {
                        device_thread(
                            background,
                            &shared,
                            &thread,
                            &contexts,
                            device,
                            (cost, born),
                        );
                    }
                    Runner::Host => run(&shared, &thread, &mut HostCopier, cost, born),
                    Runner::Network => {
                        let mut copier =
                            NetworkCopier::new(background, &shared, &network, &contexts, cost);
                        run(&shared, &thread, &mut copier, cost, born);
                    }
                }
            },
        );
        match spawned {
            Ok(handle) => self.handles.push(handle),
            Err(error) => fatal("starting a copy thread", &error),
        }
    }
}

impl Drop for CopyThreads {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// What runs one copy thread's chunks: it submits one batch of chunks, and later
/// waits until the batch completed, as the host observes it.
trait Copier {
    /// A submitted batch's copy, until it is waited for.
    type Flight;

    /// Whether a submitted copy runs on after [`Copier::submit_batch`] returns
    /// (copy engines, READs), so that the thread keeps several in flight; the
    /// CPU's copies end within it.
    const ASYNCHRONOUS: bool;

    /// Maximum pieces coalesced into one submission and completion event.
    const MAX_BATCH_PIECES: usize = 1;

    /// Submit `pieces`'s copies (always non-empty, all belonging to `task`); an error fails
    /// the task, and no copy runs.
    fn submit_batch(&mut self, task: u64, pieces: &[Span<End>]) -> Result<Self::Flight, String>;

    /// Wait until `flight`, the copies of `pieces`, completed, whatever became of `task`
    /// meanwhile: returns how they came out.
    fn complete_batch(&mut self, task: u64, pieces: &[Span<End>], flight: Self::Flight) -> Copied;

    /// If this copier pins one GPU's stream and [`Hold`] for its whole lifetime (`DeviceCopier`),
    /// returns `(device, observed_reclaim_gen)` so an idle reclaim wakes and exits this thread.
    fn pinned_device(&self) -> Option<(DeviceId, u64)> {
        None
    }

    /// Optional per-device reclaim generations for auxiliary GPU streams held by a non-device
    /// copier (`NetworkCopier` host-bounce unpack streams).
    fn aux_device_gens(&self) -> Option<&HashMap<DeviceId, u64>> {
        None
    }

    /// Drops auxiliary GPU streams/holds for `devices` while keeping the thread warm.
    fn release_aux_devices(&mut self, _devices: &[DeviceId]) {}
}

/// How a submitted chunk's copy came out, as its copier saw it.
enum Copied {
    /// Every byte arrived.
    Whole,
    /// The copy failed, and touches its regions no more.
    Failed(String),
    /// The copy was not seen to end: it may still read its source and write its destination.
    /// `held` is what it may still use, its transfer and its piece with the mappings and holds
    /// of its ends, which the process keeps for its life.
    Lost {
        message: String,
        held: Box<dyn Send>,
    },
}

/// Where a copy thread's time went, from its start to its end: what a task's measured copy time
/// is read against beside its links' calibrated rates.
#[derive(Default)]
struct Spent {
    chunks: u64,
    batches: u64,
    bytes: u64,
    /// Waiting for the link's budget to cover a batch ([`Shared::pace_batch`]).
    paced: Duration,
    /// Submitting batches to the runner.
    submitting: Duration,
    /// Waiting for batches in flight to complete.
    completing: Duration,
}

impl Spent {
    /// Logs the thread's end: its link and runner, its chunks, batches and bytes, the time from its
    /// start (`born`) to its first batch (holding the GPU and making its stream, for a GPU's copy
    /// engines) and from then to its end, and the parts of the latter it paced, submitted and
    /// waited for completions.
    fn log(&self, thread: &ThreadKey, born: Instant, first: Option<Instant>) {
        let ended = Instant::now();
        let first = first.unwrap_or(ended);
        let millis = |duration: Duration| duration.as_secs_f64() * 1e3;
        let copying = ended.duration_since(first);
        tracing::info!(
            source = %super::storage_name(&thread.link.source),
            destination = %super::storage_name(&thread.link.destination),
            runner = ?thread.runner,
            chunks = self.chunks,
            batches = self.batches,
            bytes = self.bytes,
            setup_ms = millis(first.duration_since(born)),
            copying_ms = millis(copying),
            paced_ms = millis(self.paced),
            submitting_ms = millis(self.submitting),
            completing_ms = millis(self.completing),
            gigabytes_per_second = self.bytes as f64 / copying.as_secs_f64().max(1e-9) / 1e9,
            "a copy thread ended"
        );
    }
}

/// Run `thread`'s chunks with `copier`, sized by the link's `cost`, parking across idle gaps
/// until shutdown or device reclaim; the thread started at `born`.
fn run<C: Copier>(
    shared: &Shared,
    thread: &ThreadKey,
    copier: &mut C,
    cost: Cost,
    mut born: Instant,
) {
    let mut chunk = shared.chunk();
    let mut sizing = Sizing::of(cost, chunk, shared.page, C::ASYNCHRONOUS);
    let mut flight: VecDeque<(u64, Vec<Span<End>>, C::Flight)> =
        VecDeque::with_capacity(sizing.depth);
    let mut spent = Spent::default();
    let mut first: Option<Instant> = None;
    let complete =
        |copier: &mut C,
         spent: &mut Spent,
         (task, pieces, submitted): (u64, Vec<Span<End>>, C::Flight)| {
            let waiting = Instant::now();
            let copied = copier.complete_batch(task, &pieces, submitted);
            spent.completing += waiting.elapsed();
            shared.complete_batch(task, &pieces, copied);
        };
    loop {
        // A chunk time the server changed sizes the next batch; batches in flight keep theirs.
        let paced = shared.chunk();
        if paced != chunk {
            chunk = paced;
            sizing = Sizing::of(cost, chunk, shared.page, C::ASYNCHRONOUS);
        }
        let next = match shared.try_next_batch(
            thread,
            sizing.bytes,
            C::MAX_BATCH_PIECES,
            !flight.is_empty(),
        ) {
            Some(next) => next,
            None => {
                if first.is_some() {
                    spent.log(thread, born, first);
                    spent = Spent::default();
                    first = None;
                }
                let parked = shared.wait_next_batch(
                    thread,
                    sizing.bytes,
                    C::MAX_BATCH_PIECES,
                    copier.pinned_device(),
                    copier.aux_device_gens(),
                );
                if matches!(parked, Next::Batch(..)) {
                    born = Instant::now();
                }
                parked
            }
        };
        let (task, pieces) = match next {
            Next::Batch(task, pieces) => (task, pieces),
            Next::Busy => {
                // Nothing is queued: the oldest batch in flight completes first.
                if let Some(oldest) = flight.pop_front() {
                    complete(copier, &mut spent, oldest);
                }
                continue;
            }
            Next::ReleaseAuxDevices(devices) => {
                copier.release_aux_devices(&devices);
                continue;
            }
            Next::Exit => {
                if first.is_some() {
                    spent.log(thread, born, first);
                }
                return;
            }
        };
        let batch_bytes: u64 = pieces.iter().map(Span::copied).sum();
        let pacing = Instant::now();
        first.get_or_insert(pacing);
        let paced = shared.pace_batch(&thread.link, task, pieces.len(), batch_bytes, &sizing);
        spent.paced += pacing.elapsed();
        if !paced {
            continue;
        }
        let submitting = Instant::now();
        let submitted = copier.submit_batch(task, &pieces);
        spent.submitting += submitting.elapsed();
        match submitted {
            Ok(submitted) => {
                spent.chunks += pieces.len() as u64;
                spent.batches += 1;
                spent.bytes += batch_bytes;
                flight.push_back((task, pieces, submitted));
            }
            Err(message) => {
                shared.complete_batch(task, &pieces, Copied::Failed(message));
                continue;
            }
        }
        if flight.len() >= sizing.depth
            && let Some(oldest) = flight.pop_front()
        {
            complete(copier, &mut spent, oldest);
        }
    }
}

/// Builds an [`SmCopyBatch`] for a single contiguous or 2D strided intra-GPU device copy
/// (used by link calibration).
pub(super) fn sm_copy_batch(
    destination: platform::Lease,
    source: platform::Lease,
    rows: u64,
    row_bytes: u64,
    destination_pitch: u64,
    source_pitch: u64,
) -> platform::Result<SmCopyBatch> {
    let mut batch = SmCopyBatch::with_capacity(usize::try_from(rows).unwrap_or(0));
    for row in 0..rows {
        let dst_row = destination.slice(row * destination_pitch, row_bytes)?;
        let src_row = source.slice(row * source_pitch, row_bytes)?;
        batch.push(dst_row, src_row)?;
    }
    Ok(batch)
}

/// Run `thread`'s chunks on `device`'s hardware copy engines (for intra-GPU, cross-GPU NVLink
/// P2P, and host-device paths alike), until nothing is queued or in flight.
///
/// The thread holds the GPU and makes its stream in the GPU's context. A
/// context it cannot retain, or a stream it cannot make (the GPU has no
/// storage left for them), fails the copy thread's chunks, not the process:
/// no copy ran in the context.
fn device_thread(
    background: &Background,
    shared: &Shared,
    thread: &ThreadKey,
    contexts: &Contexts,
    device: DeviceId,
    (cost, born): (Cost, Instant),
) {
    // Snapshot the device's reclaim generation *before* taking `Hold` so an `Event::Reclaim` that
    // arrives while we initialize or copy still causes this thread to exit as soon as it goes idle.
    let reclaim_gen = shared.device_reclaim_gen(device);
    // Locals drop in reverse order: the copier (its stream), then the hold, which may release the
    // context. Every chunk in flight completed when `run` returns.
    let started = contexts.hold(device).and_then(|hold| {
        hold.session(background)?;
        // Transient stream kept warm while parked and dropped immediately on `Event::Reclaim` or
        // shutdown before `_hold` drops so `PrimaryContext` still returns to 0 MiB.
        let stream = Stream::transient(device)
            .map_err(|error| format!("creating a stream for transfers on {device}: {error}"))?;
        Ok((hold, stream))
    });
    let (_hold, stream) = match started {
        Ok(started) => started,
        Err(message) => {
            tracing::warn!(message, "a GPU thread cannot copy");
            shared.refuse(thread, &message);
            return;
        }
    };
    let mut copier = DeviceCopier {
        background,
        stream,
        device,
        reclaim_gen,
    };
    run(shared, thread, &mut copier, cost, born);
}

fn intervals_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Whether `(dst, src)` conflicts with any earlier `(dst, src)` pair in the current batch
/// (WAW, RAW, or WAR hazard).
fn batch_conflicts(
    dsts: &[(u64, u64)],
    srcs: &[(u64, u64)],
    dst: (u64, u64),
    src: (u64, u64),
) -> bool {
    dsts.iter()
        .any(|&d| intervals_overlap(dst, d) || intervals_overlap(src, d))
        || srcs.iter().any(|&s| intervals_overlap(dst, s))
}

/// Copies on one GPU, on a stream of the copy thread's: batches contiguous (`rows == 1`) and
/// pitched (`rows > 1`) transfers into `CopyBatch` / `PitchedBatch` calls behind one completion
/// event per batch so small KV/weight spans saturate HBM/NVLink without per-piece event stalls.
struct DeviceCopier<'a> {
    /// The copy thread's capability: resolving an end maps or registers its storage in the GPU's
    /// session the first time a copy reaches it.
    background: &'a Background,
    stream: Stream,
    device: DeviceId,
    reclaim_gen: u64,
}

impl Copier for DeviceCopier<'_> {
    /// The leases of the batch's ends, behind the blocking point recorded after its copies.
    type Flight = Event<Pending>;

    const ASYNCHRONOUS: bool = true;
    const MAX_BATCH_PIECES: usize = MAX_DEVICE_BATCH_PIECES;

    fn submit_batch(&mut self, _task: u64, pieces: &[Span<End>]) -> Result<Event<Pending>, String> {
        submit_device_copies(self.background, &self.stream, pieces)
    }

    fn complete_batch(
        &mut self,
        _task: u64,
        _pieces: &[Span<End>],
        completion: Event<Pending>,
    ) -> Copied {
        if let Err(error) = completion.wait() {
            fatal("waiting for a copy", &error);
        }
        Copied::Whole
    }

    fn pinned_device(&self) -> Option<(DeviceId, u64)> {
        Some((self.device, self.reclaim_gen))
    }
}

/// Submits a batch of device/host-device copies on `stream` behind one blocking completion event,
/// splitting across fixed-stride CUDA host registration segments and preserving WAW/RAW/WAR order.
fn submit_device_copies(
    background: &Background,
    stream: &Stream,
    pieces: &[Span<End>],
) -> Result<Event<Pending>, String> {
    // Split any piece whose host end crosses a fixed-stride host registration boundary so
    // every lease lies strictly inside one lazily registered host segment.
    let mut expanded: Vec<Span<End>> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let src_seg = piece.source.host_segment_bytes(background)?;
        let dst_seg = piece.destination.host_segment_bytes(background)?;
        split_span_for_segments(piece, src_seg, dst_seg, &mut expanded)?;
    }

    // Compute validated byte extents once for both resolution passes.
    let mut extents: Vec<(u64, u64)> = Vec::with_capacity(expanded.len());
    for piece in &expanded {
        // Each end's lease spans the rows the piece copies: the last row starts `rows - 1`
        // pitches past the first.
        let dst_span = pitched_extent(piece.rows, piece.bytes, piece.destination_pitch)
            .ok_or_else(|| "a piece's destination extent is empty or overflows".to_owned())?;
        let src_span = pitched_extent(piece.rows, piece.bytes, piece.source_pitch)
            .ok_or_else(|| "a piece's source extent is empty or overflows".to_owned())?;
        extents.push((dst_span, src_span));
    }

    // Pass 1 (non-blocking work-stealing): resolve every uncontended allocation/segment in this
    // batch first, skipping any entry another copy thread is already importing/registering so
    // concurrent copy threads import distinct segments in parallel instead of colliding in
    // lockstep on `TryOnce::init`.
    let mut range_cache: HashMap<(u64, u64), (DeviceRange, u64)> = HashMap::new();
    let mut skipped: HashSet<(u64, u64)> = HashSet::new();
    for (piece, &(dst_span, src_span)) in expanded.iter().zip(&extents) {
        piece.destination.try_device_range_for(
            background,
            piece.destination_offset,
            dst_span,
            &mut range_cache,
            &mut skipped,
        )?;
        piece.source.try_device_range_for(
            background,
            piece.source_offset,
            src_span,
            &mut range_cache,
            &mut skipped,
        )?;
    }

    // Pass 2: build every end's lease up front (caching per-(allocation, segment) `DeviceRange`
    // across the batch) so any mapping error fails cleanly before submitting CUDA work, waiting
    // only on entries skipped in Pass 1 that another copy thread has not yet published.
    let mut resolved: Vec<(platform::Lease, platform::Lease, &Span<End>)> =
        Vec::with_capacity(expanded.len());
    for (piece, &(dst_span, src_span)) in expanded.iter().zip(&extents) {
        let destination = piece.destination.lease_cached(
            background,
            piece.destination_offset,
            dst_span,
            &mut range_cache,
        )?;
        let source = piece.source.lease_cached(
            background,
            piece.source_offset,
            src_span,
            &mut range_cache,
        )?;
        resolved.push((destination, source, piece));
    }

    // Fast path for a single contiguous chunk (e.g. multi-GiB weight derivation wave): issue
    // one direct `cuMemcpyAsync` without building batch vectors.
    if resolved.len() == 1 && resolved[0].2.rows == 1 {
        let (destination, source, _) = &resolved[0];
        return match platform::copy(destination, source, stream).and_then(Event::record) {
            Ok(pending) => Ok(pending),
            Err(error) => fatal("submitting a copy", &error),
        };
    }

    let mut recording = Event::recording(stream);
    let mut copy_batch = CopyBatch::new();
    let mut pitched_batch = PitchedBatch::new();
    let mut dsts: Vec<(u64, u64)> = Vec::new();
    let mut srcs: Vec<(u64, u64)> = Vec::new();

    let flush = |stream: &Stream,
                 recording: &mut Event<platform::Recording>,
                 copy_batch: &mut CopyBatch,
                 pitched_batch: &mut PitchedBatch,
                 dsts: &mut Vec<(u64, u64)>,
                 srcs: &mut Vec<(u64, u64)>|
     -> platform::Result<()> {
        if !copy_batch.is_empty() {
            recording.join(copy_batch.submit(stream)?)?;
            *copy_batch = CopyBatch::new();
        }
        if !pitched_batch.is_empty() {
            recording.join(pitched_batch.submit(stream)?)?;
            *pitched_batch = PitchedBatch::new();
        }
        dsts.clear();
        srcs.clear();
        Ok(())
    };

    let submit_result: platform::Result<()> = (|| {
        for (destination, source, piece) in resolved {
            let dst_interval = (
                destination.address(),
                destination.address().saturating_add(destination.bytes()),
            );
            let src_interval = (
                source.address(),
                source.address().saturating_add(source.bytes()),
            );
            if intervals_overlap(dst_interval, src_interval) {
                // Self-overlapping copy must run in strict stream order outside unordered
                // batches.
                flush(
                    stream,
                    &mut recording,
                    &mut copy_batch,
                    &mut pitched_batch,
                    &mut dsts,
                    &mut srcs,
                )?;
                if piece.rows == 1 {
                    recording.join(platform::copy(&destination, &source, stream)?)?;
                } else {
                    let mut single = PitchedBatch::new();
                    single.push(Pitched {
                        destination,
                        destination_pitch: piece.destination_pitch as usize,
                        destination_layer: 0,
                        source,
                        source_pitch: piece.source_pitch as usize,
                        source_layer: 0,
                        width: piece.bytes as usize,
                        height: piece.rows as usize,
                        depth: 1,
                    })?;
                    recording.join(single.submit(stream)?)?;
                }
                continue;
            }

            if batch_conflicts(&dsts, &srcs, dst_interval, src_interval) {
                flush(
                    stream,
                    &mut recording,
                    &mut copy_batch,
                    &mut pitched_batch,
                    &mut dsts,
                    &mut srcs,
                )?;
            }
            if piece.rows == 1 {
                copy_batch.push(destination, source)?;
            } else {
                pitched_batch.push(Pitched {
                    destination,
                    destination_pitch: piece.destination_pitch as usize,
                    destination_layer: 0,
                    source,
                    source_pitch: piece.source_pitch as usize,
                    source_layer: 0,
                    width: piece.bytes as usize,
                    height: piece.rows as usize,
                    depth: 1,
                })?;
            }
            dsts.push(dst_interval);
            srcs.push(src_interval);
        }
        flush(
            stream,
            &mut recording,
            &mut copy_batch,
            &mut pitched_batch,
            &mut dsts,
            &mut srcs,
        )
    })();

    // The thread blocks on the single event recorded for the whole batch, holding no core
    // meanwhile.
    match submit_result.and_then(|()| recording.record()) {
        Ok(pending) => Ok(pending),
        Err(error) => fatal("submitting a copy", &error),
    }
}

/// The CPU, between host buffers.
struct HostCopier;

impl Copier for HostCopier {
    type Flight = ();

    const ASYNCHRONOUS: bool = false;

    fn submit_batch(&mut self, _task: u64, pieces: &[Span<End>]) -> Result<(), String> {
        for piece in pieces {
            let row_bytes = usize::try_from(piece.bytes)
                .map_err(|_| "a host copy row exceeds the address space".to_owned())?;
            for row in 0..piece.rows {
                let src_off = row
                    .checked_mul(piece.source_pitch)
                    .and_then(|step| piece.source_offset.checked_add(step))
                    .ok_or_else(|| "a host copy source row overflows".to_owned())?;
                let dst_off = row
                    .checked_mul(piece.destination_pitch)
                    .and_then(|step| piece.destination_offset.checked_add(step))
                    .ok_or_else(|| "a host copy destination row overflows".to_owned())?;
                let src = piece.source.host_ptr(src_off, piece.bytes, false)? as *const u8;
                let dst = piece.destination.host_ptr(dst_off, piece.bytes, true)?;
                // SAFETY: `host_ptr` validated writable permission on `dst` and exact
                // `[offset, offset + row_bytes)` bounds within both host mappings owned by
                // `piece`; `ptr::copy` permits intra-allocation overlap.
                unsafe {
                    std::ptr::copy(src, dst, row_bytes);
                }
            }
        }
        Ok(())
    }

    fn complete_batch(&mut self, _task: u64, _pieces: &[Span<End>], (): ()) -> Copied {
        Copied::Whole
    }
}

type NetworkSubBatch = (String, Vec<Span<Arc<Source>, RegionHandle>>);

/// GPU unpack spans grouped by destination [`DeviceId`].
type DeviceUnpackGroups = Vec<(DeviceId, Vec<Span<End>>)>;

/// One coalesced contiguous 1D remote RDMA READ feeding a local host bounce buffer.
struct BounceRead {
    source: Arc<Source>,
    source_offset: u64,
    bounce_offset: u64,
    bytes: u64,
}

/// Unpack coordinates for one original piece after its coalesced [`BounceRead`] lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BounceUnpack {
    piece_index: usize,
    bounce_offset: u64,
}

/// Coalesced 1D RDMA read plan + local unpack map for a batch containing 2D strided spans.
struct StridedBouncePlan {
    reads: Vec<BounceRead>,
    unpacks: Vec<BounceUnpack>,
    total_bounce_bytes: u64,
}

/// Bounce state held by an in-flight [`NetworkFlight`] until its RDMA READs complete and unpack.
struct BounceState {
    mapping: Arc<Mapping>,
    unpacks: Vec<BounceUnpack>,
}

/// In-flight RDMA transfer(s) submitted for one [`NetworkCopier`] batch.
struct NetworkFlight {
    /// Transfers already posted on the RDMA transport (length 1 for the common homogeneous,
    /// disjoint batch).
    active: Vec<ActiveTransfer>,
    /// Deferred sub-batches that overlap an earlier destination range in the same batch and must
    /// post sequentially only after `active` completes.
    serialized: VecDeque<NetworkSubBatch>,
    /// Failure from posting a later sub-batch after an earlier one was already posted:
    /// `complete_batch` waits/settles all `active` transfers before surfacing this error.
    post_error: Option<String>,
    /// When the batch's bytes are due at the link's calibrated bandwidth.
    due: Instant,
    /// Present when this flight coalesced strided spans into a host bounce buffer that
    /// `complete_batch` unpacks locally once `active` completes.
    bounce: Option<BounceState>,
}

/// This process's NIXL agent and Transfer Engine, with batched READs from another host's storage
/// into this host's and WRITEs the other way.
struct NetworkCopier<'a> {
    /// The copy thread's capability: a READ's destination is registered with the agent in its
    /// GPU's session the first time a READ reaches it.
    background: &'a Background,
    shared: &'a Shared,
    network: &'a Network,
    contexts: &'a Arc<Contexts>,
    /// Calibrated link bandwidth and per-copy fixed overhead.
    cost: Cost,
    /// When the bytes of the READs posted so far are due at `cost.bytes_per_second`.
    due: Instant,
    /// Reusable page-locked host bounce buffers registered for RDMA + local unpack.
    /// Declared before `streams` so every pooled `Mapping` drops (and forgets its CUDA host
    /// registrations) while cached GPU `Hold`s are still alive.
    bounce_pool: Vec<Arc<Mapping>>,
    /// Single reusable host compaction buffer used when strided remote spans land contiguously
    /// on a GPU, turning 2D strided reads into coalesced 1D H2D copies. Declared before `streams`.
    compact_buffer: Option<Arc<Mapping>>,
    /// Lazily created transient copy streams per destination GPU for host-bounce unpack; tuple
    /// order drops `Stream` before `Hold`.
    streams: HashMap<DeviceId, (Stream, Hold)>,
    /// Reclaim generation observed when each cached `streams` entry's `Hold` was acquired.
    stream_reclaim_gens: HashMap<DeviceId, u64>,
}

impl<'a> NetworkCopier<'a> {
    fn new(
        background: &'a Background,
        shared: &'a Shared,
        network: &'a Network,
        contexts: &'a Arc<Contexts>,
        cost: Cost,
    ) -> Self {
        Self {
            background,
            shared,
            network,
            contexts,
            cost,
            due: Instant::now(),
            bounce_pool: Vec::new(),
            compact_buffer: None,
            streams: HashMap::new(),
            stream_reclaim_gens: HashMap::new(),
        }
    }

    fn allocate_host_buffer(&self, name: &str, min_bytes: u64) -> Result<Arc<Mapping>, String> {
        let size = min_bytes.max(1);
        let (descriptor, actual_bytes) = crate::memory::shared_memory(name, size, None, false)
            .map_err(|error| format!("creating host bounce buffer {name}: {error}"))?;
        let contexts = Arc::clone(self.contexts);
        let on_drop: Arc<dyn Fn(u64) + Send + Sync> = Arc::new(move |id| contexts.forget(id));
        Ok(Arc::new(Mapping::created(
            LinkEnd::Host,
            actual_bytes,
            descriptor,
            None,
            on_drop,
        )))
    }

    fn acquire_bounce(&mut self, min_bytes: u64) -> Result<Arc<Mapping>, String> {
        if let Some((index, _)) = self
            .bounce_pool
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.bytes() >= min_bytes)
            .min_by_key(|(_, buf)| buf.bytes())
        {
            return Ok(self.bounce_pool.swap_remove(index));
        }
        // Drop one undersized idle buffer so growing chunk sizes do not accumulate stale slots.
        if let Some((smallest, _)) = self
            .bounce_pool
            .iter()
            .enumerate()
            .min_by_key(|(_, buf)| buf.bytes())
        {
            self.bounce_pool.swap_remove(smallest);
        }
        self.allocate_host_buffer("hlse-rdma-bounce", min_bytes)
    }

    fn acquire_compact(&mut self, min_bytes: u64) -> Result<Arc<Mapping>, String> {
        if let Some(buf) = self.compact_buffer.take()
            && buf.bytes() >= min_bytes
        {
            return Ok(buf);
        }
        self.allocate_host_buffer("hlse-rdma-compact", min_bytes)
    }

    fn device_stream(&mut self, device: DeviceId) -> Result<&Stream, String> {
        if !self.streams.contains_key(&device) {
            let reclaim_gen = self.shared.device_reclaim_gen(device);
            let hold = self.contexts.hold(device)?;
            hold.session(self.background)?;
            let stream = Stream::transient(device)
                .map_err(|error| format!("creating a stream for transfers on {device}: {error}"))?;
            // Tuple drop order: `Stream` (field 0) drops before `Hold` (field 1).
            self.streams.insert(device, (stream, hold));
            self.stream_reclaim_gens.insert(device, reclaim_gen);
        }
        Ok(&self.streams[&device].0)
    }

    fn run_device_unpack(&mut self, gpu_groups: DeviceUnpackGroups) -> Result<(), String> {
        let background = self.background;
        let mut pending: Vec<Event<Pending>> = Vec::with_capacity(gpu_groups.len());
        for (device, spans) in gpu_groups {
            if spans.is_empty() {
                continue;
            }
            let stream = self.device_stream(device)?;
            pending.push(submit_device_copies(background, stream, &spans)?);
        }
        for event in pending {
            if let Err(error) = event.wait() {
                fatal("waiting for a bounce unpack copy", &error);
            }
        }
        Ok(())
    }

    fn submit_bounce_batch(
        &mut self,
        task: u64,
        pieces: &[Span<End>],
        plan: StridedBouncePlan,
    ) -> Result<NetworkFlight, String> {
        let bounce = self.acquire_bounce(plan.total_bounce_bytes)?;
        let mut reg_cache: HashMap<Transport, RegionHandle> = HashMap::new();
        let mut resolved: Vec<ResolvedNetworkItem> = Vec::with_capacity(plan.reads.len());
        let bounce_key = bounce.id();

        for read in plan.reads {
            let transport = read.source.reach.transport();
            let local = match reg_cache.get(&transport) {
                Some(&handle) => handle,
                None => {
                    let handle =
                        self.network
                            .register_local(self.background, transport, &bounce, None)?;
                    reg_cache.insert(transport, handle);
                    handle
                }
            };
            let dst_interval = (
                read.bounce_offset,
                read.bounce_offset.saturating_add(read.bytes),
            );
            let span = Span {
                source: read.source,
                source_offset: read.source_offset,
                destination: local,
                destination_offset: read.bounce_offset,
                bytes: read.bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            };
            resolved.push((span, bounce_key, dst_interval));
        }

        let (disjoint, mut serialized) = partition_network_sub_batches(resolved);
        debug_assert!(
            serialized.is_empty(),
            "coalesced bounce reads target strictly disjoint bounce intervals"
        );
        let mut active = Vec::with_capacity(disjoint.len());
        let mut post_error = None;
        for sub in disjoint {
            match post_sub_batch(self.network, &sub) {
                Ok(transfer) => active.push(transfer),
                Err(error) => {
                    if active.is_empty() {
                        self.bounce_pool.push(bounce);
                        return Err(error);
                    }
                    serialized.clear();
                    post_error = Some(error);
                    break;
                }
            }
        }
        let seconds = plan.total_bounce_bytes as f64 / self.cost.bytes_per_second.max(1) as f64;
        self.due = self.due.max(Instant::now()) + Duration::from_secs_f64(seconds);
        tracing::debug!(
            task,
            pieces = pieces.len(),
            reads = active.len() + serialized.len(),
            bounce_bytes = plan.total_bounce_bytes,
            "posted a coalesced bounce transfer with another host"
        );
        Ok(NetworkFlight {
            active,
            serialized,
            post_error,
            due: self.due,
            bounce: Some(BounceState {
                mapping: bounce,
                unpacks: plan.unpacks,
            }),
        })
    }

    fn unpack_bounce(&mut self, pieces: &[Span<End>], bounce: BounceState) -> Result<(), String> {
        let mut all_gpu = true;
        let mut all_host = true;
        let mut all_dst_contiguous = true;
        let mut any_src_strided = false;
        let mut total_useful: u64 = 0;

        for piece in pieces {
            total_useful = total_useful.saturating_add(piece.copied());
            match &piece.destination {
                End::Given { hold: Some(_), .. } => all_host = false,
                End::Given { hold: None, .. } => all_gpu = false,
                _ => {
                    self.bounce_pool.push(bounce.mapping);
                    return Err(
                        "a READ moves bytes from another host's storage into this host's".into(),
                    );
                }
            }
            if piece.rows > 1 && piece.destination_pitch != piece.bytes {
                all_dst_contiguous = false;
            }
            if piece.rows > 1 && piece.source_pitch != piece.bytes {
                any_src_strided = true;
            }
        }

        // Fast path 1: Host destinations unpack directly via CPU row copies.
        if all_host {
            let result = unpack_strided_row_copy(&bounce.mapping, pieces, &bounce.unpacks);
            self.bounce_pool.push(bounce.mapping);
            return result;
        }

        // Fast path 2 (e.g. `dp8 -> tp8` head extraction): remote source was 2D strided while
        // every local GPU destination is 1D contiguous. Compact rows on CPU into a contiguous
        // host buffer so PCIe carries coalesced 1D H2D copies instead of strided 2D reads.
        if all_gpu && all_dst_contiguous && any_src_strided && total_useful > 0 {
            let compact = match self.acquire_compact(total_useful) {
                Ok(buf) => buf,
                Err(error) => {
                    self.bounce_pool.push(bounce.mapping);
                    return Err(error);
                }
            };
            let gpu_groups =
                compact_strided_into_host(&bounce.mapping, &compact, pieces, &bounce.unpacks);
            // CPU finished reading `bounce.mapping`; return it to the pool immediately.
            self.bounce_pool.push(bounce.mapping);
            let result = match gpu_groups {
                Ok(groups) => self.run_device_unpack(groups),
                Err(error) => Err(error),
            };
            self.compact_buffer = Some(compact);
            return result;
        }

        // General path (e.g. `dp4tep2 -> dp8` strided GPU scatter): issue batched GPU
        // `PitchedBatch`/`CopyBatch` unpacks directly from the pinned host bounce buffer, and
        // CPU row copies for any host destinations in the same batch.
        let mut gpu_groups: Vec<(DeviceId, Vec<Span<End>>)> = Vec::new();
        for unpack in &bounce.unpacks {
            let piece = &pieces[unpack.piece_index];
            if piece.bytes == 0 || piece.rows == 0 {
                continue;
            }
            match &piece.destination {
                End::Given { hold: None, .. } => {
                    if let Err(error) = unpack_single_host_piece(&bounce.mapping, piece, *unpack) {
                        self.bounce_pool.push(bounce.mapping);
                        return Err(error);
                    }
                }
                End::Given {
                    hold: Some(hold), ..
                } => {
                    let device = hold.device();
                    let span = Span {
                        source: End::Given {
                            mapped: Arc::clone(&bounce.mapping),
                            hold: Some(hold.clone()),
                        },
                        source_offset: unpack.bounce_offset,
                        destination: piece.destination.clone(),
                        destination_offset: piece.destination_offset,
                        bytes: piece.bytes,
                        rows: piece.rows,
                        source_pitch: piece.source_pitch,
                        destination_pitch: piece.destination_pitch,
                    };
                    if let Some((_, list)) = gpu_groups.iter_mut().find(|(d, _)| *d == device) {
                        list.push(span);
                    } else {
                        gpu_groups.push((device, vec![span]));
                    }
                }
                _ => {
                    self.bounce_pool.push(bounce.mapping);
                    return Err(
                        "a READ moves bytes from another host's storage into this host's".into(),
                    );
                }
            }
        }
        let result = self.run_device_unpack(gpu_groups);
        self.bounce_pool.push(bounce.mapping);
        result
    }
}

impl Copier for NetworkCopier<'_> {
    type Flight = NetworkFlight;

    const ASYNCHRONOUS: bool = true;
    const MAX_BATCH_PIECES: usize = MAX_NETWORK_BATCH_PIECES;

    fn submit_batch(&mut self, task: u64, pieces: &[Span<End>]) -> Result<Self::Flight, String> {
        let needs_tcp_device_bounce = pieces.iter().any(|piece| {
            matches!(&piece.source, End::Remote(source) if source.reach.is_tcp())
                && matches!(&piece.destination, End::Given { hold: Some(_), .. })
        });
        if (pieces.iter().any(|piece| piece.folded_rows().0 > 1) || needs_tcp_device_bounce)
            && let Some(plan) = plan_strided_bounce(pieces, self.cost)?
        {
            return self.submit_bounce_batch(task, pieces, plan);
        }
        if needs_tcp_device_bounce {
            let plan = plan_tcp_device_bounce(pieces)?;
            return self.submit_bounce_batch(task, pieces, plan);
        }

        let (disjoint, mut serialized) =
            prepare_network_sub_batches(self.background, self.network, pieces)?;
        let mut active = Vec::with_capacity(disjoint.len());
        let mut post_error = None;
        for sub in disjoint {
            match post_sub_batch(self.network, &sub) {
                Ok(transfer) => active.push(transfer),
                Err(error) => {
                    if active.is_empty() {
                        return Err(error);
                    }
                    // Earlier sub-batches are already in flight on the NIC: return them inside
                    // `NetworkFlight` so `complete_batch` settles every in-flight transfer before
                    // failing the task and releasing `pieces`.
                    serialized.clear();
                    post_error = Some(error);
                    break;
                }
            }
        }
        let batch_bytes: u64 = pieces.iter().map(Span::copied).sum();
        let seconds = batch_bytes as f64 / self.cost.bytes_per_second.max(1) as f64;
        self.due = self.due.max(Instant::now()) + Duration::from_secs_f64(seconds);
        tracing::debug!(
            task,
            pieces = pieces.len(),
            batches = active.len() + serialized.len(),
            bytes = batch_bytes,
            "posted a batched transfer with another host"
        );
        Ok(NetworkFlight {
            active,
            serialized,
            post_error,
            due: self.due,
            bounce: None,
        })
    }

    fn complete_batch(
        &mut self,
        task: u64,
        pieces: &[Span<End>],
        mut flight: Self::Flight,
    ) -> Copied {
        // Wait for every already-posted transfer. If any transfer fails, settle every remaining
        // in-flight transfer in `flight.active` before returning `Failed` so no RDMA operation can
        // outlive `pieces`'s buffers; any unsettled transfer escalates to `Copied::Lost`.
        let mut first_error: Option<String> = None;
        let mut unsettled: Vec<ActiveTransfer> = Vec::new();
        for mut transfer in flight.active {
            let wait_due = if first_error.is_some() {
                Instant::now()
            } else {
                flight.due
            };
            if let Err(error) = transfer.wait_cancellable(wait_due, NETWORK_WAIT_TIMEOUT, |slice| {
                self.shared.wait_transfer_slice(task, slice)
            }) {
                let message = format!("a transfer with another host failed: {error}");
                if first_error.is_none() {
                    first_error = Some(message.clone());
                }
                if transfer.settle() {
                    tracing::debug!(task, message, "a transfer with another host ended");
                } else {
                    tracing::error!(
                        task,
                        message,
                        "a transfer with another host was not seen to end; its regions stay held \
                         while this process runs"
                    );
                    unsettled.push(transfer);
                }
            }
        }
        if !unsettled.is_empty() {
            let message = first_error
                .unwrap_or_else(|| "a transfer with another host was not seen to end".to_owned());
            let held_bounce = flight.bounce.map(|b| b.mapping);
            return Copied::Lost {
                message,
                held: Box::new((pieces.to_vec(), unsettled, held_bounce)),
            };
        }
        if let Some(message) = first_error {
            if let Some(bounce) = flight.bounce {
                self.bounce_pool.push(bounce.mapping);
            }
            return Copied::Failed(message);
        }
        if let Some(message) = flight.post_error {
            if let Some(bounce) = flight.bounce {
                self.bounce_pool.push(bounce.mapping);
            }
            return Copied::Failed(message);
        }

        // Run any deferred WAW-overlapping sub-batches strictly sequentially now that earlier
        // writes completed, skipping any unposted work if the task was cancelled or shutting down.
        while let Some(sub) = flight.serialized.pop_front() {
            if self.shared.is_stopping_or_ended(task) {
                if let Some(bounce) = flight.bounce {
                    self.bounce_pool.push(bounce.mapping);
                }
                return Copied::Failed(
                    "the transfer task was cancelled before posting a deferred sub-batch"
                        .to_owned(),
                );
            }
            let mut transfer = match post_sub_batch(self.network, &sub) {
                Ok(transfer) => transfer,
                Err(message) => {
                    if let Some(bounce) = flight.bounce {
                        self.bounce_pool.push(bounce.mapping);
                    }
                    return Copied::Failed(message);
                }
            };
            if let Err(error) =
                transfer.wait_cancellable(Instant::now(), NETWORK_WAIT_TIMEOUT, |slice| {
                    self.shared.wait_transfer_slice(task, slice)
                })
            {
                let message = format!("a transfer with another host failed: {error}");
                if transfer.settle() {
                    tracing::debug!(task, message, "a transfer with another host ended");
                    if let Some(bounce) = flight.bounce {
                        self.bounce_pool.push(bounce.mapping);
                    }
                    return Copied::Failed(message);
                }
                tracing::error!(
                    task,
                    message,
                    "a transfer with another host was not seen to end; its regions stay held \
                     while this process runs"
                );
                let held_bounce = flight.bounce.map(|b| b.mapping);
                return Copied::Lost {
                    message,
                    held: Box::new((pieces.to_vec(), transfer, held_bounce)),
                };
            }
        }

        if let Some(bounce) = flight.bounce
            && let Err(message) = self.unpack_bounce(pieces, bounce)
        {
            return Copied::Failed(message);
        }

        tracing::debug!(
            task,
            pieces = pieces.len(),
            "a batched transfer with another host completed"
        );
        Copied::Whole
    }

    fn aux_device_gens(&self) -> Option<&HashMap<DeviceId, u64>> {
        Some(&self.stream_reclaim_gens)
    }

    fn release_aux_devices(&mut self, devices: &[DeviceId]) {
        for device in devices {
            self.streams.remove(device);
            self.stream_reclaim_gens.remove(device);
        }
    }
}

/// Builds a direct 1:1 host-bounce READ plan for TCP data-plane transfers targeting GPU device
/// destinations (for example 1D contiguous spans where `plan_strided_bounce` did not fire):
/// TCP sockets stream bytes into `NetworkCopier::bounce_pool`, and `unpack_bounce` copies them
/// H2D into destination VRAM via the GPU's hardware copy engine.
fn plan_tcp_device_bounce(pieces: &[Span<End>]) -> Result<StridedBouncePlan, String> {
    let mut reads = Vec::with_capacity(pieces.len());
    let mut unpacks = Vec::with_capacity(pieces.len());
    let mut total_bounce_bytes = 0u64;

    for (piece_index, piece) in pieces.iter().enumerate() {
        let End::Remote(source) = &piece.source else {
            return Err("a READ moves bytes from another host's storage into this host's".into());
        };
        let extent = piece_extent(piece.rows, piece.bytes, piece.source_pitch)
            .ok_or_else(|| "a piece's source range overflows".to_owned())?;
        if !source.holds(piece.source_offset, extent) {
            return Err(format!(
                "a move's bytes lie outside what {} exposed",
                source.endpoint
            ));
        }
        let bounce_offset = total_bounce_bytes;
        total_bounce_bytes = total_bounce_bytes
            .checked_add(extent)
            .ok_or_else(|| "TCP bounce buffer size overflows".to_owned())?;
        reads.push(BounceRead {
            source: Arc::clone(source),
            source_offset: piece.source_offset - source.offset,
            bounce_offset,
            bytes: extent,
        });
        unpacks.push(BounceUnpack {
            piece_index,
            bounce_offset,
        });
    }
    Ok(StridedBouncePlan {
        reads,
        unpacks,
        total_bounce_bytes,
    })
}

/// Coalesces a batch containing 2D strided RDMA READs into contiguous 1D remote reads per
/// registered remote buffer ([`RemoteSourceKey`]).
///
/// Adjacent intervals sharing a remote registration merge whenever their gap is at most the
/// participating spans' inter-row stride padding (`source_pitch - bytes`), keeping over-read
/// bounded by the span's own stride factor while coalescing contiguous blocks and multi-layer KV
/// spans into single multi-MiB RDMA READs. Returns `Ok(None)` when any piece cannot use the bounce
/// path or would exceed the link's calibrated bandwidth-delay product per eliminated descriptor.
fn plan_strided_bounce(
    pieces: &[Span<End>],
    cost: Cost,
) -> Result<Option<StridedBouncePlan>, String> {
    if pieces.is_empty() {
        return Ok(None);
    }

    // Calibrated break-even bytes per eliminated RDMA descriptor (bandwidth * fixed overhead,
    // floored by one OS page so synthetic low-overhead costs still cover small row strides).
    let page = rustix::param::page_size() as u64;
    let bdp_bytes = u64::try_from(
        u128::from(cost.bytes_per_second) * u128::from(cost.overhead_ns) / 1_000_000_000,
    )
    .unwrap_or(u64::MAX);
    let max_extra_per_desc = bdp_bytes.max(page);

    struct PieceRange {
        piece_index: usize,
        source: Arc<Source>,
        start: u64,
        end: u64,
        stride_pad: u64,
    }

    let mut group_indices: HashMap<RemoteSourceKey, usize> = HashMap::new();
    let mut groups: Vec<Vec<PieceRange>> = Vec::new();
    let mut unpacks: Vec<BounceUnpack> = Vec::with_capacity(pieces.len());
    for idx in 0..pieces.len() {
        unpacks.push(BounceUnpack {
            piece_index: idx,
            bounce_offset: 0,
        });
    }

    for (piece_index, piece) in pieces.iter().enumerate() {
        let (End::Remote(source), End::Given { .. }) = (&piece.source, &piece.destination) else {
            return Err("a READ moves bytes from another host's storage into this host's".into());
        };
        if piece.bytes == 0 || piece.rows == 0 {
            continue;
        }
        let Some(source_key) = source.reach.source_key() else {
            return Ok(None);
        };
        let src_extent = piece_extent(piece.rows, piece.bytes, piece.source_pitch)
            .ok_or_else(|| "a piece's source range overflows".to_owned())?;
        let src_end = piece
            .source_offset
            .checked_add(src_extent)
            .ok_or_else(|| "a piece's source range overflows".to_owned())?;
        if src_end > source.len {
            return Err(format!(
                "a piece's source range [{}, {src_end}) exceeds remote exposure length {}",
                piece.source_offset, source.len
            ));
        }

        let (folded_rows, _) = piece.folded_rows();
        if folded_rows > 1 && piece.source_pitch > piece.bytes {
            let useful = piece.copied();
            let extra = src_extent.saturating_sub(useful);
            let budget = (folded_rows - 1).saturating_mul(max_extra_per_desc);
            if extra > budget {
                return Ok(None);
            }
        }

        let stride_pad = if piece.rows > 1 {
            piece.source_pitch.saturating_sub(piece.bytes)
        } else {
            0
        };
        let group_idx = match group_indices.get(&source_key) {
            Some(&idx) => idx,
            None => {
                let idx = groups.len();
                group_indices.insert(source_key, idx);
                groups.push(Vec::new());
                idx
            }
        };
        groups[group_idx].push(PieceRange {
            piece_index,
            source: Arc::clone(source),
            start: piece.source_offset,
            end: src_end,
            stride_pad,
        });
    }

    let mut reads: Vec<BounceRead> = Vec::new();
    let mut total_bounce_bytes: u64 = 0;

    for mut group in groups {
        group.sort_unstable_by_key(|entry| (entry.start, entry.end, entry.piece_index));
        let mut iter = group.into_iter();
        let Some(first) = iter.next() else {
            continue;
        };
        let mut cur_source = first.source;
        let mut cur_start = first.start;
        let mut cur_end = first.end;
        let mut cur_max_pad = first.stride_pad;
        let mut members: Vec<(usize, u64)> = vec![(first.piece_index, first.start)];

        let flush = |reads: &mut Vec<BounceRead>,
                     unpacks: &mut [BounceUnpack],
                     total_bounce_bytes: &mut u64,
                     source: Arc<Source>,
                     start: u64,
                     end: u64,
                     members: &mut Vec<(usize, u64)>|
         -> Result<(), String> {
            let len = end - start;
            let bounce_offset = *total_bounce_bytes;
            *total_bounce_bytes = total_bounce_bytes
                .checked_add(len)
                .ok_or_else(|| "a bounce buffer's size overflows".to_owned())?;
            for (piece_index, piece_start) in members.drain(..) {
                unpacks[piece_index] = BounceUnpack {
                    piece_index,
                    bounce_offset: bounce_offset + (piece_start - start),
                };
            }
            reads.push(BounceRead {
                source,
                source_offset: start,
                bounce_offset,
                bytes: len,
            });
            Ok(())
        };

        for entry in iter {
            let merge_limit = cur_end.saturating_add(cur_max_pad.max(entry.stride_pad));
            if entry.start <= merge_limit {
                cur_end = cur_end.max(entry.end);
                cur_max_pad = cur_max_pad.max(entry.stride_pad);
                members.push((entry.piece_index, entry.start));
            } else {
                flush(
                    &mut reads,
                    &mut unpacks,
                    &mut total_bounce_bytes,
                    cur_source,
                    cur_start,
                    cur_end,
                    &mut members,
                )?;
                cur_source = entry.source;
                cur_start = entry.start;
                cur_end = entry.end;
                cur_max_pad = entry.stride_pad;
                members.push((entry.piece_index, entry.start));
            }
        }
        flush(
            &mut reads,
            &mut unpacks,
            &mut total_bounce_bytes,
            cur_source,
            cur_start,
            cur_end,
            &mut members,
        )?;
    }

    if total_bounce_bytes == 0 {
        return Ok(None);
    }

    Ok(Some(StridedBouncePlan {
        reads,
        unpacks,
        total_bounce_bytes,
    }))
}

fn unpack_single_host_piece(
    bounce: &Mapping,
    piece: &Span<End>,
    unpack: BounceUnpack,
) -> Result<(), String> {
    if piece.bytes == 0 || piece.rows == 0 {
        return Ok(());
    }
    let (rows, row_bytes) = piece.folded_rows();
    let row_bytes_usize = usize::try_from(row_bytes)
        .map_err(|_| "a host unpack row exceeds the address space".to_owned())?;
    for row in 0..rows {
        let src_off = row
            .checked_mul(piece.source_pitch)
            .and_then(|step| unpack.bounce_offset.checked_add(step))
            .ok_or_else(|| "a bounce unpack source row overflows".to_owned())?;
        let dst_off = row
            .checked_mul(piece.destination_pitch)
            .and_then(|step| piece.destination_offset.checked_add(step))
            .ok_or_else(|| "a bounce unpack destination row overflows".to_owned())?;
        let src = bounce.host_ptr(src_off, row_bytes, false)? as *const u8;
        let dst = piece.destination.host_ptr(dst_off, row_bytes, true)?;
        // SAFETY: `bounce` is a private memfd distinct from `piece.destination`; both pointers
        // were bounds- and permission-checked for `row_bytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, row_bytes_usize);
        }
    }
    Ok(())
}

fn unpack_strided_row_copy(
    bounce: &Mapping,
    pieces: &[Span<End>],
    unpacks: &[BounceUnpack],
) -> Result<(), String> {
    for &unpack in unpacks {
        unpack_single_host_piece(bounce, &pieces[unpack.piece_index], unpack)?;
    }
    Ok(())
}

/// Copies one piece's strided rows from `bounce` into contiguous bytes starting at
/// `*compact_offset` inside `compact`, advancing `*compact_offset` and returning the copied byte
/// count.
fn compact_piece_rows(
    bounce: &Mapping,
    compact: &Mapping,
    piece: &Span<End>,
    unpack: BounceUnpack,
    compact_offset: &mut u64,
) -> Result<u64, String> {
    let (rows, row_bytes) = piece.folded_rows();
    let row_bytes_usize = usize::try_from(row_bytes)
        .map_err(|_| "a compacted row exceeds the address space".to_owned())?;
    let piece_start = *compact_offset;
    for row in 0..rows {
        let src_off = row
            .checked_mul(piece.source_pitch)
            .and_then(|step| unpack.bounce_offset.checked_add(step))
            .ok_or_else(|| "a bounce compact source row overflows".to_owned())?;
        let src = bounce.host_ptr(src_off, row_bytes, false)? as *const u8;
        let dst = compact.host_ptr(*compact_offset, row_bytes, true)?;
        // SAFETY: `bounce` and `compact` are distinct host memfd allocations and both ranges
        // were bounds- and permission-checked for `row_bytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, row_bytes_usize);
        }
        *compact_offset = compact_offset
            .checked_add(row_bytes)
            .ok_or_else(|| "a compacted buffer offset overflows".to_owned())?;
    }
    Ok(*compact_offset - piece_start)
}

/// Compacts strided remote rows from `bounce` into contiguous slices of `compact` on CPU and
/// builds coalesced 1D H2D GPU copy spans grouped by destination [`DeviceId`].
fn compact_strided_into_host(
    bounce: &Mapping,
    compact: &Arc<Mapping>,
    pieces: &[Span<End>],
    unpacks: &[BounceUnpack],
) -> Result<DeviceUnpackGroups, String> {
    let mut compact_offset: u64 = 0;
    let mut gpu_groups: DeviceUnpackGroups = Vec::new();

    for &unpack in unpacks {
        let piece = &pieces[unpack.piece_index];
        if piece.bytes == 0 || piece.rows == 0 {
            continue;
        }
        let End::Given {
            mapped: dst_mapped,
            hold: Some(hold),
        } = &piece.destination
        else {
            return Err("compact_strided_into_host requires GPU destinations".into());
        };
        let piece_start = compact_offset;
        let piece_bytes = compact_piece_rows(bounce, compact, piece, unpack, &mut compact_offset)?;
        let device = hold.device();
        let list = if let Some((_, existing)) = gpu_groups.iter_mut().find(|(d, _)| *d == device) {
            existing
        } else {
            let index = gpu_groups.len();
            gpu_groups.push((device, Vec::new()));
            &mut gpu_groups[index].1
        };

        // Coalesce consecutive 1D spans targeting adjacent offsets in the same GPU allocation.
        let merged = if let Some(prev) = list.last_mut()
            && let End::Given {
                mapped: prev_mapped,
                ..
            } = &prev.destination
            && prev_mapped.id() == dst_mapped.id()
            && prev.destination_offset.checked_add(prev.bytes) == Some(piece.destination_offset)
            && prev.source_offset.checked_add(prev.bytes) == Some(piece_start)
        {
            prev.bytes = prev.bytes.saturating_add(piece_bytes);
            true
        } else {
            false
        };
        if !merged {
            list.push(Span {
                source: End::Given {
                    mapped: Arc::clone(compact),
                    hold: Some(hold.clone()),
                },
                source_offset: piece_start,
                destination: piece.destination.clone(),
                destination_offset: piece.destination_offset,
                bytes: piece_bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            });
        }
    }

    Ok(gpu_groups)
}

fn post_sub_batch(network: &Network, sub: &NetworkSubBatch) -> Result<ActiveTransfer, String> {
    let refs: Vec<Span<&super::transport::RemoteTarget, RegionHandle>> = sub
        .1
        .iter()
        .map(|span| span.with_ends(&span.source.reach, span.destination))
        .collect();
    network.post_reads(&sub.0, &refs)
}

/// Resolves local registrations (cached per `(transport, mapping_id)` across the batch) and
/// partitions `pieces` into disjoint batched RDMA requests plus any deferred WAW-overlapping
/// sub-batches.
fn prepare_network_sub_batches(
    background: &Background,
    network: &Network,
    pieces: &[Span<End>],
) -> Result<(Vec<NetworkSubBatch>, VecDeque<NetworkSubBatch>), String> {
    let mut reg_cache: HashMap<(Transport, u64, u64), (RegionHandle, u64)> = HashMap::new();
    let mut resolved = Vec::with_capacity(pieces.len());
    let mut segmented: Vec<Span<End>> = Vec::new();
    for piece in pieces {
        let (End::Remote(source), End::Given { mapped, hold }) =
            (&piece.source, &piece.destination)
        else {
            return Err("a READ moves bytes from another host's storage into this host's".into());
        };
        let dst_seg = hold.is_none().then(|| mapped.host_rdma_segment_bytes());
        segmented.clear();
        split_span_for_segments(piece, None, dst_seg, &mut segmented)?;

        let dst_key = mapped.id();
        let transport = source.reach.transport();
        for sub in segmented.drain(..) {
            let span = piece_extent(sub.rows, sub.bytes, sub.destination_pitch)
                .ok_or_else(|| "a piece's destination range overflows".to_owned())?;
            let dst_end = sub
                .destination_offset
                .checked_add(span)
                .ok_or_else(|| "a piece's destination range overflows".to_owned())?;
            let dst_interval = (sub.destination_offset, dst_end);

            let (seg_idx, (local, seg_start)) = if let Some(seg_bytes) = dst_seg {
                let seg_idx = segment_index_for_offset(
                    sub.destination_offset,
                    span,
                    mapped.bytes(),
                    seg_bytes,
                );
                let cache_key = (transport, dst_key, seg_idx);
                let entry = match reg_cache.get(&cache_key) {
                    Some(&cached) => cached,
                    None => {
                        let seg_idx_usize = usize::try_from(seg_idx)
                            .map_err(|_| "a host RDMA segment index exceeds the address space")?;
                        let seg_bytes_usize = usize::try_from(seg_bytes)
                            .map_err(|_| "a host RDMA segment size exceeds the address space")?;
                        let handle = network.register_local_host_segment(
                            transport,
                            mapped,
                            seg_idx_usize,
                            seg_bytes_usize,
                        )?;
                        reg_cache.insert(cache_key, handle);
                        handle
                    }
                };
                (seg_idx, entry)
            } else {
                let cache_key = (transport, dst_key, 0);
                let entry = match reg_cache.get(&cache_key) {
                    Some(&cached) => cached,
                    None => {
                        let handle = (
                            network.register_local(background, transport, mapped, hold.as_ref())?,
                            0,
                        );
                        reg_cache.insert(cache_key, handle);
                        handle
                    }
                };
                (0, entry)
            };
            let _ = seg_idx;
            let rel_dst_offset =
                sub.destination_offset
                    .checked_sub(seg_start)
                    .ok_or_else(|| {
                        "a piece's destination offset precedes its host segment".to_owned()
                    })?;
            let mut item = sub.with_ends(Arc::clone(source), local);
            item.destination_offset = rel_dst_offset;
            resolved.push((item, dst_key, dst_interval));
        }
    }

    Ok(partition_network_sub_batches(resolved))
}

type ResolvedNetworkItem = (Span<Arc<Source>, RegionHandle>, u64, (u64, u64));

/// Partitions resolved RDMA items into disjoint batched sub-batches (bounded by
/// [`MAX_NETWORK_BATCH_DESCRIPTORS`] and compatible remote target) plus sequential `serialized`
/// sub-batches whenever a WAW destination overlap hazard is present.
fn partition_network_sub_batches(
    resolved: Vec<ResolvedNetworkItem>,
) -> (Vec<NetworkSubBatch>, VecDeque<NetworkSubBatch>) {
    let mut disjoint: Vec<NetworkSubBatch> = Vec::new();
    let mut serialized: VecDeque<NetworkSubBatch> = VecDeque::new();
    let mut dst_ranges: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    let mut current_descs: usize = 0;
    let mut in_serialized = false;

    for (span, dst_key, dst_interval) in resolved {
        let item_descs = descriptor_count(&span);
        let overlaps_prior = dst_ranges
            .get(&dst_key)
            .is_some_and(|ranges| ranges.iter().any(|&d| intervals_overlap(dst_interval, d)));

        if overlaps_prior {
            // A destination-overlap (WAW) hazard requires earlier writes to complete before this
            // piece is posted; move into sequential `serialized` sub-batches and reset trackers.
            in_serialized = true;
            dst_ranges.clear();
            let endpoint = span.source.endpoint.clone();
            serialized.push_back((endpoint, vec![span]));
            dst_ranges.entry(dst_key).or_default().push(dst_interval);
            current_descs = item_descs;
            continue;
        }

        let target_list: Option<&mut NetworkSubBatch> = if in_serialized {
            serialized.back_mut()
        } else {
            disjoint.last_mut()
        };
        let can_append = target_list.as_ref().is_some_and(|batch| {
            batch.0 == span.source.endpoint
                && batch
                    .1
                    .first()
                    .is_some_and(|first| first.source.reach.same_target(&span.source.reach))
                && current_descs.saturating_add(item_descs) <= MAX_NETWORK_BATCH_DESCRIPTORS
        });

        if can_append && let Some(batch) = target_list {
            batch.1.push(span);
            current_descs = current_descs.saturating_add(item_descs);
        } else {
            let endpoint = span.source.endpoint.clone();
            let new_batch = (endpoint, vec![span]);
            if in_serialized {
                serialized.push_back(new_batch);
            } else {
                disjoint.push(new_batch);
            }
            current_descs = item_descs;
        }
        dst_ranges.entry(dst_key).or_default().push(dst_interval);
    }

    (disjoint, serialized)
}

/// Overflow-safe byte extent spanned by `rows` pitched rows of `bytes` each separated by `pitch`.
///
/// Returns `None` if `rows == 0`, `bytes == 0`, or the extent overflows `u64`.
pub(super) fn pitched_extent(rows: u64, bytes: u64, pitch: u64) -> Option<u64> {
    if rows == 0 || bytes == 0 {
        return None;
    }
    (rows - 1)
        .checked_mul(pitch)
        .and_then(|step| step.checked_add(bytes))
}

fn piece_extent(rows: u64, bytes: u64, pitch: u64) -> Option<u64> {
    pitched_extent(rows, bytes, pitch)
}

/// Coalesces physically contiguous [`Inbound`] moves within each task round to shrink span count
/// before exposure, registration, and RDMA submission.
///
/// - Contiguous 2D moves (`rows > 1 && bytes == remote_pitch == local_pitch`) are folded into 1D.
/// - When all moves in a round write pairwise-disjoint destination intervals (true for all KV,
///   GDN, MTP, and weight migrations; note source and destination live on different hosts so
///   RAW/WAR is impossible), moves are sorted by `(remote_offset, local_offset)` per
///   `(endpoint, deployment, direction, transport, region, local_id)` bucket and every contiguous
///   run is merged into one move.
/// - If any two moves in a round have overlapping destination intervals (WAW hazard), input order
///   is strictly preserved and only consecutive contiguous moves are merged.
fn coalesce_inbound(moves: Vec<Inbound>) -> Vec<Inbound> {
    if moves.is_empty() {
        return moves;
    }

    // Group by round in ascending round order while folding contiguous 2D moves into 1D.
    let mut by_round: BTreeMap<u32, Vec<Inbound>> = BTreeMap::new();
    for mut m in moves {
        if m.rows > 1
            && m.bytes == m.remote_pitch
            && m.bytes == m.local_pitch
            && let Some(total) = m.bytes.checked_mul(m.rows)
        {
            m.bytes = total;
            m.rows = 1;
            m.remote_pitch = 0;
            m.local_pitch = 0;
        }
        by_round.entry(m.round).or_default().push(m);
    }

    let mut out = Vec::new();
    for (_, round_moves) in by_round {
        if round_moves.len() <= 1 {
            out.extend(round_moves);
            continue;
        }
        if inbound_destinations_disjoint(&round_moves) {
            coalesce_disjoint_inbound(round_moves, &mut out);
        } else {
            coalesce_adjacent_inbound(round_moves, &mut out);
        }
    }
    out
}

/// Returns whether every move in `moves` writes a strictly disjoint destination byte interval.
fn inbound_destinations_disjoint(moves: &[Inbound]) -> bool {
    let mut local_dsts: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();

    for m in moves {
        let Some(extent) = piece_extent(m.rows, m.bytes, m.local_pitch) else {
            return false;
        };
        let Some(end) = m.local_offset.checked_add(extent) else {
            return false;
        };
        local_dsts
            .entry(m.local.id())
            .or_default()
            .push((m.local_offset, end));
    }

    let all_disjoint = |intervals: &mut [(u64, u64)]| {
        intervals.sort_unstable();
        intervals.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    };
    local_dsts
        .values_mut()
        .all(|intervals| all_disjoint(intervals))
}

fn can_merge_inbound(prev: &Inbound, next: &Inbound) -> bool {
    prev.rows == 1
        && next.rows == 1
        && prev.bytes > 0
        && next.bytes > 0
        && prev.round == next.round
        && prev.transport == next.transport
        && prev.local.id() == next.local.id()
        && prev.endpoint == next.endpoint
        && prev.deployment == next.deployment
        && prev.region == next.region
        && prev.remote_offset.checked_add(prev.bytes) == Some(next.remote_offset)
        && prev.local_offset.checked_add(prev.bytes) == Some(next.local_offset)
        && prev.bytes.checked_add(next.bytes).is_some()
}

fn coalesce_disjoint_inbound(moves: Vec<Inbound>, out: &mut Vec<Inbound>) {
    type BucketKey = (String, String, Transport, ::storage::protocol::Region, u64);
    let mut order: Vec<BucketKey> = Vec::new();
    let mut buckets: HashMap<BucketKey, Vec<Inbound>> = HashMap::new();
    for m in moves {
        let key = (
            m.endpoint.clone(),
            m.deployment.clone(),
            m.transport,
            m.region.clone(),
            m.local.id(),
        );
        let bucket = buckets.entry(key.clone()).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        bucket.push(m);
    }

    for key in order {
        let Some(mut bucket) = buckets.remove(&key) else {
            continue;
        };
        bucket.sort_unstable_by_key(|m| (m.remote_offset, m.local_offset));
        coalesce_adjacent_inbound(bucket, out);
    }
}

fn coalesce_adjacent_inbound(moves: Vec<Inbound>, out: &mut Vec<Inbound>) {
    let base = out.len();
    for m in moves {
        if out.len() > base
            && let Some(last) = out.last_mut()
            && can_merge_inbound(last, &m)
        {
            last.bytes += m.bytes;
        } else {
            out.push(m);
        }
    }
}

/// A resolved transfer span paired with its copy thread and task round.
pub(super) type ScheduledSpan = (ThreadKey, u32, Span<End>);

/// A task's spans from other hosts, each on its copy thread and round, and the exposures
/// it ends when it ends.
pub(super) struct Sources {
    pub(super) pieces: Vec<ScheduledSpan>,
    pub(super) leases: Vec<Lease>,
}

/// Computes the `(endpoint, deployment, transport)` exposure groups whose moves can all be served
/// purely over the NVLink fabric (`Request::Expose { fabric_only: true }`), avoiding unnecessary
/// multi-GiB RDMA bounce-buffer allocation on the lending GPU.
fn fabric_only_exposure_groups(
    network: &Network,
    calibration: &Calibration,
    hardware: RemoteHardware,
    moves: &[Inbound],
) -> HashSet<(String, String, Transport)> {
    let mut eligible: HashMap<(String, String, Transport), bool> = HashMap::new();
    for inbound in moves {
        let key = (
            inbound.endpoint.clone(),
            inbound.deployment.clone(),
            inbound.transport,
        );
        let source_is_device_tensor = matches!(
            inbound.region,
            ::storage::protocol::Region::Tensor {
                at: Some(::storage::protocol::Location::Device { .. }),
                ..
            }
        );
        let move_uses_fabric = source_is_device_tensor
            && select_remote_path(
                inbound.transport,
                network.transports(),
                hardware,
                true,
                inbound.hold.is_some(),
                network.fabric_reachable(&inbound.endpoint),
            ) == RemotePath::Fabric
            && calibration
                .remote(RemotePath::Fabric, &inbound.local.link_end())
                .is_some();
        eligible
            .entry(key)
            .and_modify(|all| *all &= move_uses_fabric)
            .or_insert(move_uses_fabric);
    }
    eligible
        .into_iter()
        .filter_map(|(key, all)| all.then_some(key))
        .collect()
}

/// Internal outcome of [`build_pieces`]: distinguishes a fatal preparation error from a
/// fabric-only exposure that must be re-exposed with full RDMA staging after an unreachable or
/// locally failing fabric import.
enum BuildError {
    Fatal((TaskFailure, String)),
    NeedsRdmaFallback,
}

/// Exposes remote regions through `network`, checks each span against its exposed range,
/// registers local allocations (or imports NVLink fabric handles when [`select_remote_path`]
/// selects [`RemotePath::Fabric`]), and builds the spans for task `task`. When a fabric-only
/// exposure cannot import on this host, releases it and transparently re-exposes once with RDMA
/// staging. Releases any exposures acquired if preparing any move fails.
pub(super) fn pieces(
    background: &Background,
    network: &Network,
    calibration: &Calibration,
    hardware: RemoteHardware,
    task: u64,
    moves: Vec<Inbound>,
    cancelled: &AtomicBool,
) -> Result<Sources, (TaskFailure, String)> {
    let raw_moves = moves.len();
    let moves = coalesce_inbound(moves);
    let mut allow_fabric_only = true;
    loop {
        let fabric_only_groups = if allow_fabric_only {
            fabric_only_exposure_groups(network, calibration, hardware, &moves)
        } else {
            HashSet::new()
        };
        // The time other hosts took to expose their ranges, and this host to register its own
        // allocations with the transport (the first registration of an allocation is the slow
        // one): the stages of a task's copies from other hosts before any is posted.
        let exposing = Instant::now();
        let (sources, leases) = network.expose_sources(&moves, &fabric_only_groups, cancelled)?;
        let expose_ms = exposing.elapsed().as_millis() as u64;
        let registering = Instant::now();
        match build_pieces(
            background,
            network,
            calibration,
            hardware,
            &moves,
            &sources,
            cancelled,
        ) {
            Ok(pieces) => {
                tracing::info!(
                    task,
                    raw_moves,
                    pieces = pieces.len(),
                    expose_ms,
                    register_ms = registering.elapsed().as_millis() as u64,
                    "a transfer task's pieces from other hosts are ready"
                );
                return Ok(Sources { pieces, leases });
            }
            Err(BuildError::NeedsRdmaFallback) if allow_fabric_only => {
                network.unexpose(leases);
                allow_fabric_only = false;
            }
            Err(BuildError::NeedsRdmaFallback) => {
                network.unexpose(leases);
                return Err((
                    TaskFailure::Copy,
                    "a peer returned a fabric-only exposure after RDMA staging was requested"
                        .into(),
                ));
            }
            Err(BuildError::Fatal(failed)) => {
                network.unexpose(leases);
                return Err(failed);
            }
        }
    }
}

fn build_pieces(
    background: &Background,
    network: &Network,
    calibration: &Calibration,
    hardware: RemoteHardware,
    moves: &[Inbound],
    sources: &super::network::ExposedSources,
    cancelled: &AtomicBool,
) -> Result<Vec<ScheduledSpan>, BuildError> {
    let copy_err = |message: String| BuildError::Fatal((TaskFailure::Copy, message));
    let fabric_cache = network.fabric_cache();

    struct ColdFabric {
        key: FabricKey,
        endpoint: String,
        import: Arc<Tracked<Fabric>>,
        cache_token: Option<CacheToken>,
        is_fabric_only: bool,
        hold: Hold,
    }

    // Cache `hold.session(background)` once per local GPU per task instead of locking `Slot` on
    // every span, and collect every cold unique `(fabric_handle, device)` entry for parallel
    // 2-pass non-blocking work-stealing before assembling pieces.
    let mut sessions_ready: HashSet<DeviceId> = HashSet::new();
    let mut sessions_failed: HashMap<DeviceId, String> = HashMap::new();
    let mut cold_seen: HashSet<FabricKey> = HashSet::new();
    let mut cold_imports: Vec<ColdFabric> = Vec::new();
    for copy in moves {
        let Some(source) = super::network::exposed_source(sources, copy) else {
            continue;
        };
        let selected = select_remote_path(
            copy.transport,
            network.transports(),
            hardware,
            source.fabric.is_some(),
            copy.hold.is_some(),
            network.fabric_reachable(&source.endpoint),
        );
        if selected != RemotePath::Fabric {
            continue;
        }
        if calibration
            .remote(RemotePath::Fabric, &copy.local.link_end())
            .is_none()
        {
            return Err(copy_err(format!(
                "the host's calibration states no rate of copies from another host \
                 ({selected:?}) into {}",
                storage_name(&copy.local.link_end())
            )));
        }
        let (Some(fabric), Some(hold)) = (source.fabric, &copy.hold) else {
            continue;
        };
        if !matches!(source.end, LinkEnd::Remote { gpu: Some(_), .. }) {
            continue;
        }
        let Ok(device) = copy.local.device() else {
            continue;
        };
        let key: FabricKey = (fabric.handle.0, device);
        if !cold_seen.insert(key) {
            continue;
        }
        let import = fabric_cache.fabric(fabric.handle.0, fabric.bytes, device);
        if import.is_imported() {
            if let Some(token) = &source.cache_token {
                fabric_cache.promote_strong(token, key, &import);
            }
            continue;
        }
        let is_fabric_only = matches!(source.reach, super::transport::RemoteTarget::FabricOnly);
        cold_imports.push(ColdFabric {
            key,
            endpoint: source.endpoint.clone(),
            import,
            cache_token: source.cache_token.clone(),
            is_fabric_only,
            hold: hold.clone(),
        });
    }

    // 2-pass non-blocking work-stealing over cold fabric imports so concurrent helper threads
    // import distinct handles in parallel instead of colliding in lockstep on `TryOnce::init`.
    if !cold_imports.is_empty() {
        let mut skipped = Vec::new();
        for item in cold_imports {
            if cancelled.load(Ordering::Acquire) {
                return Err(copy_err(
                    "the task was cancelled while registering local regions".into(),
                ));
            }
            let device = item.key.1;
            if sessions_failed.contains_key(&device) {
                continue;
            }
            if !sessions_ready.contains(&device) {
                match item.hold.session(background) {
                    Ok(_) => {
                        sessions_ready.insert(device);
                    }
                    Err(message) => {
                        sessions_failed.insert(device, message);
                        continue;
                    }
                }
            }
            if !network.fabric_reachable(&item.endpoint) {
                if item.is_fabric_only {
                    return Err(BuildError::NeedsRdmaFallback);
                }
                continue;
            }
            match item.import.try_range(background) {
                Ok(Some(_)) => {
                    if let Some(token) = &item.cache_token {
                        fabric_cache.promote_strong(token, item.key, &item.import);
                    }
                }
                Ok(None) => {
                    skipped.push(item);
                }
                Err(message) => {
                    network.mark_fabric_unreachable(&item.endpoint);
                    tracing::warn!(
                        message,
                        endpoint = item.endpoint,
                        "a source's fabric handle did not import; using READ for subsequent \
                         transfers from this peer"
                    );
                    if item.is_fabric_only {
                        return Err(BuildError::NeedsRdmaFallback);
                    }
                }
            }
        }
        for item in skipped {
            if cancelled.load(Ordering::Acquire) {
                return Err(copy_err(
                    "the task was cancelled while registering local regions".into(),
                ));
            }
            if !network.fabric_reachable(&item.endpoint) {
                if item.is_fabric_only {
                    return Err(BuildError::NeedsRdmaFallback);
                }
                continue;
            }
            match item.import.range(background) {
                Ok(_) => {
                    if let Some(token) = &item.cache_token {
                        fabric_cache.promote_strong(token, item.key, &item.import);
                    }
                }
                Err(message) => {
                    network.mark_fabric_unreachable(&item.endpoint);
                    tracing::warn!(
                        message,
                        endpoint = item.endpoint,
                        "a source's fabric handle did not import; using READ for subsequent \
                         transfers from this peer"
                    );
                    if item.is_fabric_only {
                        return Err(BuildError::NeedsRdmaFallback);
                    }
                }
            }
        }
    }

    let mut pieces = Vec::with_capacity(moves.len());
    // Reuse already-looked-up shared `Arc<Tracked<Fabric>>` within this task to avoid repeated
    // cache table locks across hundreds of spans referencing the same segment.
    let mut task_imports: HashMap<FabricKey, Arc<Tracked<Fabric>>> = HashMap::new();
    // Each local allocation (or host segment) is checked/registered with a transport once per task
    // instead of once per span, avoiding thousands of redundant `Session::live` mutex locks.
    let mut registered_local: HashSet<(Transport, u64, u64)> = HashSet::new();
    for copy in moves {
        if cancelled.load(Ordering::Acquire) {
            return Err(copy_err(
                "the task was cancelled while registering local regions".into(),
            ));
        }
        let transport = copy.transport;
        // Another host checked each range against its region and registered it alone: the
        // span lies in one of them, from its first row's start to its last row's end, and its
        // offsets count from that range's first byte from here on.
        let Some(source) = super::network::exposed_source(sources, copy) else {
            return Err(copy_err(format!(
                "a span of {} rows of {} bytes at offset {} and pitch {} lies in no range {} \
                 exposed",
                copy.rows, copy.bytes, copy.remote_offset, copy.remote_pitch, copy.endpoint
            )));
        };
        let is_fabric_only = matches!(source.reach, super::transport::RemoteTarget::FabricOnly);
        let remote_offset = copy.remote_offset - source.offset;
        let local = End::Given {
            mapped: Arc::clone(&copy.local),
            hold: copy.hold.clone(),
        };
        let round = copy.round;
        let read = Span {
            source: End::Remote(Arc::clone(source)),
            source_offset: remote_offset,
            destination: local,
            destination_offset: copy.local_offset,
            bytes: copy.bytes,
            rows: copy.rows,
            source_pitch: copy.remote_pitch,
            destination_pitch: copy.local_pitch,
        };
        let End::Given { mapped, hold } = &read.destination else {
            unreachable!("a READ's destination is this host's allocation");
        };
        let selected = select_remote_path(
            transport,
            network.transports(),
            hardware,
            source.fabric.is_some(),
            hold.is_some(),
            network.fabric_reachable(&source.endpoint),
        );
        if selected == RemotePath::Fabric {
            // Do not silently degrade a selected fabric transfer to NIXL READ when calibration
            // lacks its cost: calibration and execution share the same path derivation, so a
            // missing cost entry is a real configuration/calibration error.
            if calibration
                .remote(RemotePath::Fabric, &mapped.link_end())
                .is_none()
            {
                return Err(copy_err(format!(
                    "the host's calibration states no rate of copies from another host \
                     ({selected:?}) into {}",
                    storage_name(&mapped.link_end())
                )));
            }
            let (Some(fabric), Some(hold)) = (source.fabric, hold) else {
                unreachable!("select_remote_path chose Fabric only for a fabric source into a GPU");
            };
            match over_fabric(
                background,
                source,
                fabric,
                mapped,
                hold,
                fabric_cache,
                &mut task_imports,
                &mut sessions_ready,
                &mut sessions_failed,
            ) {
                Ok((thread, import)) => {
                    let source_offset = fabric
                        .offset
                        .checked_add(read.source_offset)
                        .ok_or_else(|| copy_err("a span's source offset overflows".into()))?;
                    pieces.push((
                        thread,
                        round,
                        Span {
                            source: import,
                            source_offset,
                            ..read
                        },
                    ));
                    continue;
                }
                Err(FabricError::ImportUnreachable(message)) => {
                    network.mark_fabric_unreachable(&source.endpoint);
                    tracing::warn!(
                        message,
                        endpoint = source.endpoint,
                        "a source's fabric handle did not import; using READ for subsequent \
                         transfers from this peer"
                    );
                    if is_fabric_only {
                        return Err(BuildError::NeedsRdmaFallback);
                    }
                }
                Err(FabricError::Local(message)) => {
                    tracing::warn!(
                        message,
                        endpoint = source.endpoint,
                        "local fabric setup failed; falling back to READ without marking peer \
                         fabric unreachable"
                    );
                    if is_fabric_only {
                        return Err(BuildError::NeedsRdmaFallback);
                    }
                }
            }
        } else if is_fabric_only {
            return Err(BuildError::NeedsRdmaFallback);
        }
        let fallback_path = remote_path(transport);
        let link = Link {
            source: source.end.clone(),
            destination: mapped.link_end(),
        };
        if hold.is_some() {
            let reg_key = (transport, mapped.id(), 0);
            if !registered_local.contains(&reg_key) {
                network
                    .register_local(background, transport, mapped, hold.as_ref())
                    .map_err(copy_err)?;
                registered_local.insert(reg_key);
            }
            pieces.push((
                ThreadKey {
                    link,
                    runner: Runner::Network,
                    path: Some(fallback_path),
                },
                round,
                read,
            ));
        } else {
            let seg_bytes = mapped.host_rdma_segment_bytes();
            let seg_bytes_usize = usize::try_from(seg_bytes).map_err(|_| {
                copy_err("a host RDMA segment size exceeds the address space".into())
            })?;
            let mut sub_reads = Vec::new();
            split_span_for_segments(&read, None, Some(seg_bytes), &mut sub_reads)
                .map_err(copy_err)?;
            for sub in sub_reads {
                let span = piece_extent(sub.rows, sub.bytes, sub.destination_pitch)
                    .ok_or_else(|| copy_err("a piece's destination range overflows".into()))?;
                let seg_idx = segment_index_for_offset(
                    sub.destination_offset,
                    span,
                    mapped.bytes(),
                    seg_bytes,
                );
                let reg_key = (transport, mapped.id(), seg_idx);
                if !registered_local.contains(&reg_key) {
                    let seg_idx_usize = usize::try_from(seg_idx).map_err(|_| {
                        copy_err("a host RDMA segment index exceeds the address space".into())
                    })?;
                    network
                        .register_local_host_segment(
                            transport,
                            mapped,
                            seg_idx_usize,
                            seg_bytes_usize,
                        )
                        .map_err(copy_err)?;
                    registered_local.insert(reg_key);
                }
                pieces.push((
                    ThreadKey {
                        link: link.clone(),
                        runner: Runner::Network,
                        path: Some(fallback_path),
                    },
                    round,
                    sub,
                ));
            }
        }
    }
    Ok(pieces)
}

/// Distinguishes local device/session failures (which must not poison a peer's fabric
/// reachability) from cross-host fabric handle import failures.
enum FabricError {
    Local(String),
    ImportUnreachable(String),
}

/// The copy thread and the source end of a move from `source`, which its host
/// exposed with the fabric handle `fabric`, into `destination`, copied over
/// the NVLink fabric by the copy engines of the destination's GPU, which
/// `hold` holds. Caller must confirm the host's calibration states a rate of
/// copies over the fabric into `destination`.
#[expect(
    clippy::too_many_arguments,
    reason = "shares per-task session and fabric lookup caches across spans without extra allocation"
)]
fn over_fabric(
    background: &Background,
    source: &Source,
    fabric: FabricExport,
    destination: &Mapping,
    hold: &Hold,
    fabric_cache: &FabricCache,
    task_imports: &mut HashMap<FabricKey, Arc<Tracked<Fabric>>>,
    sessions_ready: &mut HashSet<DeviceId>,
    sessions_failed: &mut HashMap<DeviceId, String>,
) -> Result<(ThreadKey, End), FabricError> {
    let LinkEnd::Remote { gpu: Some(gpu), .. } = &source.end else {
        return Err(FabricError::Local(
            "a fabric handle names device storage".into(),
        ));
    };
    let device = destination.device().map_err(FabricError::Local)?;
    if let Some(message) = sessions_failed.get(&device) {
        return Err(FabricError::Local(message.clone()));
    }
    if !sessions_ready.contains(&device) {
        // The destination's GPU context, which the import lives in.
        match hold.session(background) {
            Ok(_) => {
                sessions_ready.insert(device);
            }
            Err(message) => {
                sessions_failed.insert(device, message.clone());
                return Err(FabricError::Local(message));
            }
        }
    }
    let key: FabricKey = (fabric.handle.0, device);
    let import = Arc::clone(
        task_imports
            .entry(key)
            .or_insert_with(|| fabric_cache.fabric(fabric.handle.0, fabric.bytes, device)),
    );
    import
        .range(background)
        .map_err(FabricError::ImportUnreachable)?;
    if let Some(token) = &source.cache_token {
        fabric_cache.promote_strong(token, key, &import);
    }
    Ok((
        ThreadKey {
            link: Link {
                source: LinkEnd::Device { gpu: *gpu },
                destination: destination.link_end(),
            },
            runner: Runner::Device(device),
            path: Some(RemotePath::Fabric),
        },
        End::Fabric {
            import,
            _hold: hold.clone(),
        },
    ))
}

/// End the process after a device fault: its CUDA contexts are no longer
/// trusted. The Storage Server fails every task and starts another.
pub(super) fn fatal(what: &str, error: &dyn std::fmt::Display) -> ! {
    tracing::error!(%error, "the Transfer Server failed {what}; it ends");
    std::process::exit(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_combines_pre_copy_cap_with_throttle_halving_and_counts_triggers() {
        let t0 = Instant::now();
        let mut budget = Budget::new(t0);
        let bw = 1_000_000_000.0; // 1 GB/s
        let cap_bytes = 1_000_000.0; // 1 MB bucket

        // Drain the bucket with a 2 MB charge at pre-copy cap 0.5 -> deficit 1 MB -> 2 ms delay
        // at 0.5 GB/s, while a full-rate task (cap 1.0) on the same bucket sees 1 ms delay.
        budget.charge(2_000_000, bw, cap_bytes, t0, 0.5);
        let paced = budget.delay(bw, cap_bytes, t0, 0.5);
        assert!(
            (paced.as_secs_f64() - 0.002).abs() < 1e-6,
            "expected 2 ms delay at 0.5 share, got {paced:?}"
        );
        let full = budget.delay(bw, cap_bytes, t0, 1.0);
        assert!(
            (full.as_secs_f64() - 0.001).abs() < 1e-6,
            "expected 1 ms delay at 1.0 share, got {full:?}"
        );

        // Serving-step feedback halving lowers the shared budget.
        budget.change(Throttle::Halve, t0);
        assert!((budget.effective_share(t0, 0.8) - 0.5).abs() < 1e-9);
        assert!((budget.effective_share(t0, 0.25) - 0.25).abs() < 1e-9);

        budget.change(Throttle::Halve, t0);
        assert!((budget.effective_share(t0, 1.0) - 0.25).abs() < 1e-9);

        // Restoration grows share back toward 1.0.
        budget.change(Throttle::Restore, t0);
        let t_later = t0 + Duration::from_secs(1);
        assert!(budget.effective_share(t_later, 1.0) > 0.25);
    }

    #[test]
    fn sm_copy_batch_slices_single_row_and_pitched_rows_to_row_bytes() {
        let lender = platform::Lender::new();
        let lease = |base: usize, len: usize| {
            // SAFETY: synthetic device range used only to verify descriptor address/length slicing
            // without submitting any GPU copy; `lender` outlives every lease in this test.
            unsafe { lender.lease_foreign(base as *mut std::ffi::c_void, len) }
        };
        let dst = lease(0x1000_0000, 1 << 20);
        let src = lease(0x2000_0000, 1 << 20);

        // A single-row batch over a larger backing lease must copy only `row_bytes`, not the
        // entire backing lease (regression: `rows == 1` skipped slicing during calibration).
        let single = sm_copy_batch(dst.clone(), src.clone(), 1, 65_536, 131_072, 131_072).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single.total_bytes(), 65_536);
        let single_descs = single.descriptors();
        assert_eq!(single_descs[0].dst, 0x1000_0000);
        assert_eq!(single_descs[0].src, 0x2000_0000);
        assert_eq!(single_descs[0].bytes, 65_536);

        // Multi-row strided batch advances each descriptor by its pitch.
        let pitched = sm_copy_batch(dst, src, 3, 256, 1024, 512).unwrap();
        assert_eq!(pitched.len(), 3);
        assert_eq!(pitched.total_bytes(), 768);
        let descs = pitched.descriptors();
        assert_eq!(descs[1].dst, 0x1000_0000 + 1024);
        assert_eq!(descs[1].src, 0x2000_0000 + 512);
        assert_eq!(descs[2].dst, 0x1000_0000 + 2048);
        assert_eq!(descs[2].src, 0x2000_0000 + 1024);
    }

    fn test_end() -> End {
        let (_read, write) = rustix::pipe::pipe().unwrap();
        let gpus = crate::transfer::devices::Gpus::of(&[]).unwrap();
        let mapping = Arc::new(Mapping::new(
            LinkEnd::Host,
            4096,
            true,
            write,
            &gpus,
            Arc::new(|_| {}),
            None,
        ));
        End::Given {
            mapped: mapping,
            hold: None,
        }
    }

    fn test_span(bytes: u64, rows: u64, pitch: u64) -> Span<End> {
        Span {
            source: test_end(),
            source_offset: 0,
            destination: test_end(),
            destination_offset: 0,
            bytes,
            rows,
            source_pitch: pitch,
            destination_pitch: pitch,
        }
    }

    fn test_shared() -> (Arc<Shared>, OwnedFd, ThreadKey) {
        let (wake_read, wake_write) = rustix::pipe::pipe().unwrap();
        let thread = ThreadKey {
            link: Link {
                source: LinkEnd::Host,
                destination: LinkEnd::Host,
            },
            runner: Runner::Host,
            path: None,
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                tasks: HashMap::new(),
                queues: HashMap::new(),
                running: HashSet::new(),
                budgets: HashMap::new(),
                reports: Vec::new(),
                starting: Vec::new(),
                remote_links: Vec::new(),
                reported_links: HashSet::new(),
                stranded: Vec::new(),
                work_seq: 0,
                device_reclaim_gen: HashMap::new(),
                stopping: false,
            }),
            paced: Condvar::new(),
            work_available: Condvar::new(),
            wake: wake_write,
            calibration: Arc::new(Calibration {
                format: crate::transfer::calibration::FORMAT,
                method: crate::transfer::calibration::Method {
                    chunk_us: 1000,
                    sample_bytes: 0,
                    samples: 0,
                },
                gpus: Vec::new(),
                links: Vec::new(),
                ends: Vec::new(),
                remote: Vec::new(),
                platform: None,
                pools: Vec::new(),
                rows: Vec::new(),
            }),
            gpus: HashMap::new(),
            chunk: AtomicU64::new(nanoseconds(Duration::from_millis(1))),
            progress: AtomicU64::new(nanoseconds(Duration::from_secs(60))),
            page: 4096,
        });
        (shared, wake_read, thread)
    }

    fn enqueue_task(
        shared: &Shared,
        thread: &ThreadKey,
        task: u64,
        priority: Priority,
        pieces: Vec<Span<End>>,
    ) {
        let now = Instant::now();
        let count = pieces.len();
        let mut state = shared.lock();
        state.running.insert(thread.clone());
        state.tasks.insert(
            task,
            TaskState {
                pieces: count,
                running: 0,
                copied: 0,
                end: None,
                reported: now,
                queued: now,
                queued_pieces: count,
                links: HashSet::from([thread.link.clone()]),
                pre_copy: HashMap::new(),
                later: BTreeMap::new(),
                priority,
                timeline: Timeline::default(),
            },
        );
        let level = &mut state.queues.entry(thread.clone()).or_default().levels[priority.rank()];
        for span in pieces {
            level.push_back((task, span));
        }
    }

    #[test]
    fn take_batch_coalesces_same_task_small_pieces_and_respects_boundaries() {
        let (shared, _wake_read, thread) = test_shared();

        // Task 1 queues 5 small 10 KiB pieces; Task 2 queues 2 small 10 KiB pieces on the same
        // priority level.
        enqueue_task(
            &shared,
            &thread,
            1,
            Priority::Request,
            (0..5).map(|_| test_span(10_240, 1, 10_240)).collect(),
        );
        enqueue_task(
            &shared,
            &thread,
            2,
            Priority::Request,
            (0..2).map(|_| test_span(10_240, 1, 10_240)).collect(),
        );

        // Max pieces = 3 caps the first batch at 3 pieces even though byte budget (1 MiB) fits all.
        let (task1, batch1) = shared.lock().take_batch(&thread, 1 << 20, 3).unwrap();
        assert_eq!(task1, 1);
        assert_eq!(batch1.len(), 3);
        {
            let state = shared.lock();
            assert_eq!(state.tasks[&1].pieces, 2);
            assert_eq!(state.tasks[&1].running, 3);
        }

        // Next batch takes the remaining 2 pieces of task 1 and stops at the task 2 boundary.
        let (task1b, batch2) = shared.lock().take_batch(&thread, 1 << 20, 10).unwrap();
        assert_eq!(task1b, 1);
        assert_eq!(batch2.len(), 2);
        {
            let state = shared.lock();
            assert_eq!(state.tasks[&1].pieces, 0);
            assert_eq!(state.tasks[&1].running, 5);
        }

        // Completing batch1 and abandoning batch2 settles task 1 cleanly.
        shared.complete_batch(task1, &batch1, Copied::Whole);
        let reported =
            shared
                .lock()
                .abandon_batch(1, batch2.len(), Instant::now(), Duration::from_secs(60));
        assert!(reported);
        assert!(!shared.lock().tasks.contains_key(&1));

        // Task 2 now dequeues cleanly with a byte cap that splits its second piece.
        let (task2, batch3) = shared.lock().take_batch(&thread, 15_360, 10).unwrap();
        assert_eq!(task2, 2);
        assert_eq!(batch3.len(), 2);
        assert_eq!(batch3[0].bytes, 10_240);
        assert_eq!(batch3[1].bytes, 5_120);
        let (task2b, batch4) = shared.lock().take_batch(&thread, 15_360, 10).unwrap();
        assert_eq!(task2b, 2);
        assert_eq!(batch4.len(), 1);
        assert_eq!(batch4[0].bytes, 5_120);
        assert_eq!(batch4[0].source_offset, 5_120);
        assert_eq!(batch4[0].destination_offset, 5_120);
    }

    #[test]
    fn batch_conflicts_accepts_disjoint_and_detects_destination_or_raw_hazards() {
        let mut dsts = Vec::new();
        let mut srcs = Vec::new();
        assert!(!batch_conflicts(&dsts, &srcs, (1000, 1200), (5000, 5200)));
        dsts.push((1000, 1200));
        srcs.push((5000, 5200));

        assert!(!batch_conflicts(&dsts, &srcs, (1200, 1400), (5200, 5400)));
        dsts.push((1200, 1400));
        srcs.push((5200, 5400));

        assert!(batch_conflicts(&dsts, &srcs, (1150, 1250), (6000, 6100)));
        assert!(batch_conflicts(&dsts, &srcs, (7000, 7200), (1100, 1300)));
        assert!(batch_conflicts(&dsts, &srcs, (5100, 5300), (8000, 8200)));
        assert!(intervals_overlap((2000, 2500), (2400, 2900)));
        assert!(!intervals_overlap((2000, 2500), (2500, 3000)));
    }

    #[test]
    fn run_coalesces_520_small_pieces_into_three_batched_submissions() {
        struct CountingBatchCopier {
            submitted_sizes: Vec<usize>,
            completed_batches: usize,
        }

        impl Copier for CountingBatchCopier {
            type Flight = usize;
            const ASYNCHRONOUS: bool = true;
            const MAX_BATCH_PIECES: usize = MAX_DEVICE_BATCH_PIECES;

            fn submit_batch(&mut self, _task: u64, pieces: &[Span<End>]) -> Result<usize, String> {
                self.submitted_sizes.push(pieces.len());
                Ok(pieces.len())
            }

            fn complete_batch(
                &mut self,
                _task: u64,
                _pieces: &[Span<End>],
                _flight: usize,
            ) -> Copied {
                self.completed_batches += 1;
                Copied::Whole
            }
        }

        let (shared, _wake_read, thread) = test_shared();
        let piece_bytes = 224 * 1024;
        let count = 520_usize;
        enqueue_task(
            &shared,
            &thread,
            42,
            Priority::Request,
            (0..count)
                .map(|_| test_span(piece_bytes, 1, piece_bytes))
                .collect(),
        );

        // High-bandwidth intra-GPU link (~3 TB/s, 10 us overhead -> chunk ~3 GB, depth = 2).
        let cost = Cost {
            bytes_per_second: 3_000_000_000_000,
            overhead_ns: 10_000,
        };
        let mut copier = CountingBatchCopier {
            submitted_sizes: Vec::new(),
            completed_batches: 0,
        };
        // Drain all queued pieces and exit once idle (no parked wait in synchronous unit test).
        shared.lock().stopping = true;
        run(&shared, &thread, &mut copier, cost, Instant::now());

        // All small pieces complete in strictly fewer batched submissions than piece count,
        // each batch bounded by `MAX_DEVICE_BATCH_PIECES`.
        assert_eq!(copier.submitted_sizes.iter().sum::<usize>(), count);
        assert!(copier.submitted_sizes.len() < count);
        assert!(
            copier
                .submitted_sizes
                .iter()
                .all(|&n| n > 0 && n <= MAX_DEVICE_BATCH_PIECES)
        );
        assert_eq!(copier.completed_batches, copier.submitted_sizes.len());

        let reports = std::mem::take(&mut shared.lock().reports);
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].0, 42);
        assert_eq!(reports[0].1, count as u64 * piece_bytes);
        assert!(matches!(reports[0].2, Some(TaskStatus::Complete)));
    }

    fn test_mapping(bytes: u64) -> Arc<Mapping> {
        let (_read, write) = rustix::pipe::pipe().unwrap();
        let gpus = crate::transfer::devices::Gpus::of(&[]).unwrap();
        Arc::new(Mapping::new(
            LinkEnd::Host,
            bytes,
            true,
            write,
            &gpus,
            Arc::new(|_| {}),
            None,
        ))
    }

    fn test_inbound(
        region_id: u64,
        local: &Arc<Mapping>,
        (remote_offset, local_offset): (u64, u64),
        (bytes, rows, pitch): (u64, u64, u64),
        round: u32,
    ) -> Inbound {
        Inbound {
            endpoint: "peer-0:41007".to_owned(),
            deployment: "dep".to_owned(),
            transport: Transport::Nixl,
            region: ::storage::protocol::Region::Part {
                region: format!("region-{region_id}"),
                rank: 0,
            },
            remote_offset,
            local: Arc::clone(local),
            hold: None,
            local_offset,
            bytes,
            rows,
            remote_pitch: pitch,
            local_pitch: pitch,
            round,
        }
    }

    #[test]
    fn coalesce_inbound_merges_out_of_order_disjoint_contiguous_runs_and_folds_2d() {
        let local_a = test_mapping(1 << 30);
        let local_b = test_mapping(1 << 30);

        // Construct 2,560 fragmented 176 KiB spans across 4 (region, local) buckets in shuffled
        // reverse order: each bucket has 640 contiguous spans -> must collapse to 4 spans total,
        // plus 1 contiguous 2D move folded into 1D and merged with its neighbor, plus 1 separate
        // round that must never merge across rounds.
        let span = 176 * 1024_u64;
        let mut moves = Vec::new();
        for bucket in 0..4u64 {
            let local = if bucket < 2 { &local_a } else { &local_b };
            let local_base = (bucket % 2) * (512 << 20);
            for i in (0..640u64).rev() {
                moves.push(test_inbound(
                    bucket,
                    local,
                    (i * span, local_base + i * span),
                    (span, 1, 0),
                    0,
                ));
            }
        }
        // Contiguous 2D move immediately extending bucket 0's run (4 rows × 4096 bytes).
        moves.push(test_inbound(
            0,
            &local_a,
            (640 * span, 640 * span),
            (4096, 4, 4096),
            0,
        ));
        // Separate round 1 starting at the next offset must stay separate.
        moves.push(test_inbound(
            0,
            &local_a,
            (640 * span + 16_384, 640 * span + 16_384),
            (4096, 1, 0),
            1,
        ));

        let expected_bytes: u64 = moves.iter().map(|m| m.bytes * m.rows).sum();
        let coalesced = coalesce_inbound(moves);
        let actual_bytes: u64 = coalesced.iter().map(|m| m.bytes * m.rows).sum();
        assert_eq!(actual_bytes, expected_bytes);
        // 4 collapsed buckets in round 0 (bucket 0 absorbs the folded 2D move) + 1 move in round 1.
        assert_eq!(coalesced.len(), 5);
        assert_eq!(coalesced[0].bytes, 640 * span + 16_384);
        assert_eq!(coalesced[0].rows, 1);
        assert_eq!(coalesced[4].round, 1);
        assert_eq!(coalesced[4].bytes, 4096);
    }

    #[test]
    fn coalesce_inbound_preserves_order_on_overlapping_destinations_and_never_absorbs_zero() {
        let local = test_mapping(1 << 20);

        // Overlapping destination (WAW): move 0 writes [0..8192), move 1 writes [4096..12288).
        // Must NOT reorder and must preserve exact sequence.
        let waw_read = vec![
            test_inbound(1, &local, (8192, 0), (8192, 1, 0), 0),
            test_inbound(1, &local, (0, 4096), (8192, 1, 0), 0),
        ];
        let out = coalesce_inbound(waw_read);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].remote_offset, 8192);
        assert_eq!(out[0].local_offset, 0);
        assert_eq!(out[1].remote_offset, 0);
        assert_eq!(out[1].local_offset, 4096);

        // A zero-byte span adjacent to a valid span must never be silently absorbed.
        let with_zero = vec![
            test_inbound(1, &local, (0, 0), (4096, 1, 0), 0),
            test_inbound(1, &local, (4096, 4096), (0, 1, 0), 0),
        ];
        let out_zero = coalesce_inbound(with_zero);
        assert_eq!(out_zero.len(), 2);
        assert_eq!(out_zero[1].bytes, 0);
    }

    #[test]
    fn network_copier_batches_up_to_max_pieces_and_splits_on_waw_or_descriptor_limit() {
        const {
            assert!(NetworkCopier::MAX_BATCH_PIECES == MAX_NETWORK_BATCH_PIECES);
            assert!(NetworkCopier::MAX_BATCH_PIECES >= 256);
        }

        // Verify `run()` with a NetworkCopier-like batch size batches 409 small pieces into 2
        // submissions instead of 409 individual NIXL transfers (the exact rank-1 PD regression).
        struct CountingNetworkCopier {
            batch_sizes: Vec<usize>,
        }
        impl Copier for CountingNetworkCopier {
            type Flight = usize;
            const ASYNCHRONOUS: bool = true;
            const MAX_BATCH_PIECES: usize = MAX_NETWORK_BATCH_PIECES;

            fn submit_batch(&mut self, _task: u64, pieces: &[Span<End>]) -> Result<usize, String> {
                self.batch_sizes.push(pieces.len());
                Ok(pieces.len())
            }
            fn complete_batch(
                &mut self,
                _task: u64,
                _pieces: &[Span<End>],
                _flight: usize,
            ) -> Copied {
                Copied::Whole
            }
        }

        let (shared, _wake_read, thread) = test_shared();
        let piece_bytes = 176 * 1024;
        enqueue_task(
            &shared,
            &thread,
            7,
            Priority::Request,
            (0..409)
                .map(|_| test_span(piece_bytes, 1, piece_bytes))
                .collect(),
        );
        // 50 GB/s RDMA link at 1 ms chunk -> ~50 MiB chunk budget (~290 pieces) capped by 256.
        let cost = Cost {
            bytes_per_second: 50_000_000_000,
            overhead_ns: 30_000,
        };
        let mut copier = CountingNetworkCopier {
            batch_sizes: Vec::new(),
        };
        // Drain all queued pieces and exit once idle (no parked wait in synchronous unit test).
        shared.lock().stopping = true;
        run(&shared, &thread, &mut copier, cost, Instant::now());
        assert_eq!(copier.batch_sizes.iter().sum::<usize>(), 409);
        assert!(copier.batch_sizes.len() < 409);
        assert!(
            copier
                .batch_sizes
                .iter()
                .all(|&n| n > 0 && n <= MAX_NETWORK_BATCH_PIECES)
        );

        // Verify `partition_network_sub_batches`:
        // (a) 200 disjoint pieces for one NIXL peer collapse into 1 single sub-batch;
        // (b) a 2D piece pushing descriptor count over MAX_NETWORK_BATCH_DESCRIPTORS splits;
        // (c) a WAW destination overlap moves into `serialized` so it posts only after prior
        //     writes complete.
        let local_handle = RegionHandle::Nixl(super::super::nixl::Region {
            segment: super::super::nixl::Segment::Device,
            address: 0x1000_0000,
            len: 64 << 20,
            key: 1,
        });
        let source = Arc::new(Source {
            endpoint: "peer-0:41007".to_owned(),
            end: LinkEnd::Remote {
                endpoint: "peer-0:41007".to_owned(),
                gpu: Some([1; 16]),
            },
            reach: super::super::transport::RemoteTarget::Nixl(
                super::super::transport::NixlEndpoint {
                    peer: "nixl-peer-0".to_owned(),
                    region: super::super::nixl::Region {
                        segment: super::super::nixl::Segment::Device,
                        address: 0x2000_0000,
                        len: 64 << 20,
                        key: 2,
                    },
                },
            ),
            offset: 0,
            len: 64 << 20,
            fabric: None,
            cache_token: None,
        });

        let mut items: Vec<ResolvedNetworkItem> = (0..200u64)
            .map(|i| {
                let off = i * 8192;
                (
                    Span {
                        source: Arc::clone(&source),
                        source_offset: off,
                        destination: local_handle,
                        destination_offset: off,
                        bytes: 4096,
                        rows: 1,
                        source_pitch: 0,
                        destination_pitch: 0,
                    },
                    1,
                    (off, off + 4096),
                )
            })
            .collect();

        let (disjoint_only, serialized_empty) = partition_network_sub_batches(items.clone());
        assert_eq!(disjoint_only.len(), 1);
        assert_eq!(disjoint_only[0].1.len(), 200);
        assert!(serialized_empty.is_empty());

        // Add a non-contiguous 2D piece with 400 rows (200 + 400 = 600 > 512) -> splits disjoint.
        let wide_off = 200 * 8192;
        items.push((
            Span {
                source: Arc::clone(&source),
                source_offset: wide_off,
                destination: local_handle,
                destination_offset: wide_off,
                bytes: 4096,
                rows: 400,
                source_pitch: 8192,
                destination_pitch: 8192,
            },
            1,
            (wide_off, wide_off + 400 * 8192),
        ));
        // Add a WAW-overlapping write into offset 0..4096 -> deferred into `serialized`.
        items.push((
            Span {
                source,
                source_offset: 4096,
                destination: local_handle,
                destination_offset: 0,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
            1,
            (0, 4096),
        ));
        let (disjoint, serialized) = partition_network_sub_batches(items);
        assert_eq!(disjoint.len(), 2);
        assert_eq!(disjoint[0].1.len(), 200);
        assert_eq!(disjoint[1].1.len(), 1);
        assert_eq!(serialized.len(), 1);
        assert_eq!(serialized[0].1.len(), 1);
    }

    /// Selecting `RemotePath::Fabric` on a fabric-capable host when the calibration omits fabric
    /// costs fails explicitly instead of silently degrading to NIXL READ.
    #[test]
    fn missing_fabric_calibration_cost_fails_explicitly_without_silent_degradation() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use super::super::calibration::{LinkCost, Method, RemoteCost};
            use super::super::contexts::{Contexts, GpuContext, Reservations};
            use ::storage::protocol::{
                ContextBytes, EndBandwidth, FabricExport, FabricHandle, Region,
            };

            let gpu_uuid = [7u8; 16];
            let gpu_end = LinkEnd::Device { gpu: gpu_uuid };
            let cost = Cost {
                bytes_per_second: 100e9 as u64,
                overhead_ns: 5_000,
            };
            // Calibration times NIXL READ into the GPU, but intentionally omits `RemotePath::Fabric`.
            let calibration = Calibration {
                format: super::super::calibration::FORMAT,
                method: Method {
                    chunk_us: 1000,
                    sample_bytes: 64 << 20,
                    samples: 4,
                },
                gpus: vec![ContextBytes {
                    gpu: gpu_uuid,
                    bytes: 512 << 20,
                }],
                links: vec![
                    LinkCost {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        cost,
                    },
                    LinkCost {
                        link: Link {
                            source: gpu_end.clone(),
                            destination: gpu_end.clone(),
                        },
                        cost,
                    },
                    LinkCost {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: gpu_end.clone(),
                        },
                        cost,
                    },
                    LinkCost {
                        link: Link {
                            source: gpu_end.clone(),
                            destination: LinkEnd::Host,
                        },
                        cost,
                    },
                ],
                ends: vec![
                    EndBandwidth {
                        end: LinkEnd::Host,
                        egress: 100e9 as u64,
                        ingress: 100e9 as u64,
                        duplex: 100e9 as u64,
                    },
                    EndBandwidth {
                        end: gpu_end.clone(),
                        egress: 100e9 as u64,
                        ingress: 100e9 as u64,
                        duplex: 100e9 as u64,
                    },
                ],
                remote: vec![RemoteCost {
                    path: RemotePath::Read,
                    destination: gpu_end.clone(),
                    cost,
                }],
                platform: None,
                pools: Vec::new(),
                rows: Vec::new(),
            };

            let network = Network::new(
                ::storage::settings::Transports::Selected,
                "node".to_owned(),
                None,
                None,
            );
            let (_, wake) = rustix::pipe::pipe().unwrap();
            let (tx, _rx) = std::sync::mpsc::channel();
            let contexts = Arc::new(
                Contexts::new(
                    vec![GpuContext {
                        device: DeviceId(0),
                        uuid: gpu_uuid,
                        total: 1 << 30,
                        context_bytes: 512 << 20,
                        read_only_registration: false,
                    }],
                    Reservations {
                        sender: tx,
                        wake: Arc::new(wake),
                    },
                )
                .unwrap(),
            );
            let hold = contexts.hold(DeviceId(0)).unwrap();

            let (fd, _) =
                crate::memory::shared_memory("test-fabric-err", 4096, None, false).unwrap();
            let local = Arc::new(Mapping::created(
                gpu_end.clone(),
                4096,
                fd,
                Some((DeviceId(0), vec![DeviceId(0)])),
                Arc::new(|_| {}),
            ));
            let region = Region::Part {
                region: "kv".to_owned(),
                rank: 0,
            };
            let source = Arc::new(Source {
                endpoint: "peer:41001".to_owned(),
                end: LinkEnd::Remote {
                    endpoint: "peer:41001".to_owned(),
                    gpu: Some([9u8; 16]),
                },
                reach: super::super::transport::RemoteTarget::Nixl(
                    super::super::transport::NixlEndpoint {
                        peer: "peer-agent".to_owned(),
                        region: super::super::nixl::Region {
                            segment: super::super::nixl::Segment::Device,
                            address: 0x1000,
                            len: 4096,
                            key: 1,
                        },
                    },
                ),
                offset: 0,
                len: 4096,
                fabric: Some(FabricExport {
                    handle: FabricHandle([1u8; 64]),
                    bytes: 4096,
                    offset: 0,
                }),
                cache_token: None,
            });
            let mut sources = super::super::network::ExposedSources::new();
            sources.insert(
                (
                    "peer:41001".to_owned(),
                    "dep".to_owned(),
                    Transport::Nixl,
                    region.clone(),
                ),
                vec![source],
            );
            let moves = vec![Inbound {
                endpoint: "peer:41001".to_owned(),
                deployment: "dep".to_owned(),
                transport: Transport::Nixl,
                region,
                remote_offset: 0,
                local,
                hold: Some(hold),
                local_offset: 0,
                bytes: 4096,
                rows: 1,
                remote_pitch: 0,
                local_pitch: 0,
                round: 0,
            }];
            let cancelled = AtomicBool::new(false);
            let hardware = RemoteHardware {
                has_gpus: true,
                fabric: true,
            };

            let result = build_pieces(
                background,
                &network,
                &calibration,
                hardware,
                &moves,
                &sources,
                &cancelled,
            );
            let err = match result {
                Ok(_) => panic!("expected explicit calibration error for missing Fabric cost"),
                Err(BuildError::Fatal(err)) => err,
                Err(BuildError::NeedsRdmaFallback) => {
                    panic!("expected explicit calibration error, got NeedsRdmaFallback")
                }
            };
            assert_eq!(err.0, TaskFailure::Copy);
            assert!(
                err.1.contains("Fabric"),
                "missing fabric cost must name Fabric instead of silently degrading: {}",
                err.1
            );
        });
    }

    #[test]
    fn split_span_for_segments_preserves_exact_1d_and_2d_coverage_across_boundaries() {
        let seg = 1024u64;

        // Fast path: a span within one segment emits unchanged.
        let small = Span {
            source: 1u32,
            source_offset: 128,
            destination: 2u32,
            destination_offset: 256,
            bytes: 512,
            rows: 1,
            source_pitch: 512,
            destination_pitch: 512,
        };
        let mut out = Vec::new();
        split_span_for_segments(&small, Some(seg), Some(seg), &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].bytes, 512);

        // 1D copy crossing multiple segments with misaligned source and destination offsets.
        let src_buf: Vec<u8> = (0..8192u32)
            .map(|i| (i.wrapping_mul(37) & 0xFF) as u8)
            .collect();
        let mut dst_buf = vec![0u8; 8192];
        let one_d = Span {
            source: 1u32,
            source_offset: 700,
            destination: 2u32,
            destination_offset: 300,
            bytes: 2700,
            rows: 1,
            source_pitch: 2700,
            destination_pitch: 2700,
        };
        out.clear();
        split_span_for_segments(&one_d, Some(seg), Some(seg), &mut out).unwrap();
        assert!(out.len() > 1);
        for sub in &out {
            assert_eq!(sub.rows, 1);
            assert!(within_single_segment(sub.source_offset, sub.bytes, Some(seg)).unwrap());
            assert!(within_single_segment(sub.destination_offset, sub.bytes, Some(seg)).unwrap());
            let s = sub.source_offset as usize;
            let d = sub.destination_offset as usize;
            let n = sub.bytes as usize;
            dst_buf[d..d + n].copy_from_slice(&src_buf[s..s + n]);
        }
        assert_eq!(&dst_buf[300..3000], &src_buf[700..3400]);

        // 2D pitched copy: rows 0..3 lie in seg 0, row 3 crosses seg 0->1 boundary, rows 4..6 lie
        // in seg 1. Same-segment rows stay coalesced and every copied byte matches direct 2D copy.
        let mut dst_split = vec![0u8; 8192];
        let mut dst_direct = vec![0u8; 8192];
        let pitched = Span {
            source: 1u32,
            source_offset: 100,
            destination: 2u32,
            destination_offset: 50,
            bytes: 180,
            rows: 10,
            source_pitch: 300,
            destination_pitch: 260,
        };
        for row in 0..pitched.rows {
            let s = (pitched.source_offset + row * pitched.source_pitch) as usize;
            let d = (pitched.destination_offset + row * pitched.destination_pitch) as usize;
            let n = pitched.bytes as usize;
            dst_direct[d..d + n].copy_from_slice(&src_buf[s..s + n]);
        }
        out.clear();
        split_span_for_segments(&pitched, Some(seg), None, &mut out).unwrap();
        assert!(
            out.iter().any(|sub| sub.rows > 1),
            "consecutive same-segment rows must remain coalesced into pitched sub-spans"
        );
        for sub in &out {
            let src_ext = piece_extent(sub.rows, sub.bytes, sub.source_pitch).unwrap();
            assert!(within_single_segment(sub.source_offset, src_ext, Some(seg)).unwrap());
            for row in 0..sub.rows {
                let s = (sub.source_offset + row * sub.source_pitch) as usize;
                let d = (sub.destination_offset + row * sub.destination_pitch) as usize;
                let n = sub.bytes as usize;
                dst_split[d..d + n].copy_from_slice(&src_buf[s..s + n]);
            }
        }
        assert_eq!(dst_split, dst_direct);
    }

    fn test_memfd_mapping(bytes: u64) -> Arc<Mapping> {
        let (fd, actual) = crate::memory::shared_memory("hlse-test-bounce", bytes, None, false)
            .expect("create memfd");
        Arc::new(Mapping::created(
            LinkEnd::Host,
            actual,
            fd,
            None,
            Arc::new(|_| {}),
        ))
    }

    fn test_remote_source(peer: &str, address: u64, key: u64, len: u64) -> Arc<Source> {
        Arc::new(Source {
            endpoint: format!("{peer}:41007"),
            end: LinkEnd::Remote {
                endpoint: format!("{peer}:41007"),
                gpu: None,
            },
            reach: super::super::transport::RemoteTarget::Nixl(
                super::super::transport::NixlEndpoint {
                    peer: peer.to_owned(),
                    region: super::super::nixl::Region {
                        segment: super::super::nixl::Segment::Host,
                        address,
                        len: usize::try_from(len).expect("len fits usize"),
                        key,
                    },
                },
            ),
            offset: 0,
            len,
            fabric: None,
            cache_token: None,
        })
    }

    #[test]
    fn strided_bounce_coalesces_contiguous_and_strided_remote_spans() {
        let cost = Cost {
            bytes_per_second: 68_700_000_000,
            overhead_ns: 30_000,
        };
        let dst_map = test_mapping(16 << 20);
        let dst_end = End::Given {
            mapped: dst_map,
            hold: None,
        };
        let src_a = test_remote_source("peer-a", 0x1000_0000, 11, 16 << 20);
        let src_b = test_remote_source("peer-a", 0x2000_0000, 12, 16 << 20);

        // 1. E03 pattern: contiguous remote source (`source_pitch == 512`), strided local dst
        // (`destination_pitch == 1024`). Four adjacent 32 KiB tensors collapse into 1 contiguous
        // 128 KiB RDMA READ with zero over-read; a fifth tensor on a distinct remote buffer stays
        // in its own read.
        let mut e03_pieces = Vec::new();
        for idx in [2u64, 0, 3, 1] {
            e03_pieces.push(Span {
                source: End::Remote(Arc::clone(&src_a)),
                source_offset: idx * 32_768,
                destination: dst_end.clone(),
                destination_offset: idx * 65_536,
                bytes: 512,
                rows: 64,
                source_pitch: 512,
                destination_pitch: 1024,
            });
        }
        e03_pieces.push(Span {
            source: End::Remote(Arc::clone(&src_b)),
            source_offset: 0,
            destination: dst_end.clone(),
            destination_offset: 4 * 65_536,
            bytes: 512,
            rows: 64,
            source_pitch: 512,
            destination_pitch: 1024,
        });
        let plan = plan_strided_bounce(&e03_pieces, cost)
            .expect("E03 plan must succeed")
            .expect("E03 batch must coalesce via bounce");
        assert_eq!(plan.reads.len(), 2);
        assert_eq!(plan.reads[0].source_offset, 0);
        assert_eq!(plan.reads[0].bytes, 4 * 32_768);
        assert_eq!(plan.reads[1].source_offset, 0);
        assert_eq!(plan.reads[1].bytes, 32_768);
        assert_eq!(plan.total_bounce_bytes, 5 * 32_768);
        // Unpack offsets follow original piece order (`[2, 0, 3, 1]` then src_b).
        assert_eq!(plan.unpacks[0].bounce_offset, 2 * 32_768);
        assert_eq!(plan.unpacks[1].bounce_offset, 0);
        assert_eq!(plan.unpacks[2].bounce_offset, 3 * 32_768);
        assert_eq!(plan.unpacks[3].bounce_offset, 32_768);
        assert_eq!(plan.unpacks[4].bounce_offset, 4 * 32_768);

        // 2. E04 pattern: strided remote source (`source_pitch == 1024`, `bytes == 512`),
        // contiguous local dst (`destination_pitch == 512`). Adjacent tensors separated only by
        // the 512 B trailing row pad merge into 1 contiguous RDMA READ, while a distant block
        // splits into a second read so unrelated gaps are never over-read.
        let e04_pieces = vec![
            Span {
                source: End::Remote(Arc::clone(&src_a)),
                source_offset: 0,
                destination: dst_end.clone(),
                destination_offset: 0,
                bytes: 512,
                rows: 64,
                source_pitch: 1024,
                destination_pitch: 512,
            },
            Span {
                source: End::Remote(Arc::clone(&src_a)),
                source_offset: 65_536,
                destination: dst_end.clone(),
                destination_offset: 32_768,
                bytes: 512,
                rows: 64,
                source_pitch: 1024,
                destination_pitch: 512,
            },
            Span {
                source: End::Remote(Arc::clone(&src_a)),
                source_offset: 4 << 20,
                destination: dst_end.clone(),
                destination_offset: 65_536,
                bytes: 512,
                rows: 64,
                source_pitch: 1024,
                destination_pitch: 512,
            },
        ];
        let e04_plan = plan_strided_bounce(&e04_pieces, cost)
            .expect("E04 plan must succeed")
            .expect("E04 batch must coalesce via bounce");
        assert_eq!(e04_plan.reads.len(), 2);
        assert_eq!(e04_plan.reads[0].source_offset, 0);
        assert_eq!(e04_plan.reads[0].bytes, 65_536 + 63 * 1024 + 512);
        assert_eq!(e04_plan.reads[1].source_offset, 4 << 20);
        assert_eq!(e04_plan.reads[1].bytes, 63 * 1024 + 512);
        assert_eq!(e04_plan.unpacks[0].bounce_offset, 0);
        assert_eq!(e04_plan.unpacks[1].bounce_offset, 65_536);
        assert_eq!(e04_plan.unpacks[2].bounce_offset, e04_plan.reads[0].bytes);

        // 3. Out-of-bounds remote range fails explicitly.
        let oob = vec![Span {
            source: End::Remote(Arc::clone(&src_a)),
            source_offset: (16 << 20) - 512,
            destination: dst_end.clone(),
            destination_offset: 0,
            bytes: 512,
            rows: 4,
            source_pitch: 1024,
            destination_pitch: 512,
        }];
        assert!(plan_strided_bounce(&oob, cost).is_err());

        // 4. Pathological pitch exceeding calibrated BDP per eliminated descriptor falls back to
        // direct RDMA (`Ok(None)`) without allocating an oversized bounce buffer.
        let huge_src = test_remote_source("peer-a", 0x3000_0000, 13, 1 << 30);
        let huge_pitch = vec![Span {
            source: End::Remote(huge_src),
            source_offset: 0,
            destination: dst_end.clone(),
            destination_offset: 0,
            bytes: 64,
            rows: 16,
            source_pitch: 16 << 20,
            destination_pitch: 64,
        }];
        assert!(plan_strided_bounce(&huge_pitch, cost).unwrap().is_none());

        // 5. FabricOnly source falls back (`Ok(None)`).
        let fabric_src = Arc::new(Source {
            endpoint: "peer-a:41007".to_owned(),
            end: LinkEnd::Remote {
                endpoint: "peer-a:41007".to_owned(),
                gpu: Some([1; 16]),
            },
            reach: super::super::transport::RemoteTarget::FabricOnly,
            offset: 0,
            len: 65_536,
            fabric: None,
            cache_token: None,
        });
        let fabric_piece = vec![Span {
            source: End::Remote(fabric_src),
            source_offset: 0,
            destination: dst_end,
            destination_offset: 0,
            bytes: 512,
            rows: 64,
            source_pitch: 512,
            destination_pitch: 1024,
        }];
        assert!(plan_strided_bounce(&fabric_piece, cost).unwrap().is_none());
    }

    #[test]
    fn strided_bounce_unpack_and_compact_are_bit_exact() {
        let rows = 8u64;
        let row_bytes = 64u64;
        let bounce = test_memfd_mapping(16_384);
        let dst = test_memfd_mapping(16_384);
        let compact = test_memfd_mapping(16_384);

        // Fill `bounce` with a deterministic non-repeating byte pattern.
        let total = 4096usize;
        // SAFETY: `bounce` is an exclusive test memfd mapping of 16384 bytes; `host_ptr` validated
        // writable access for `[0, total)`.
        let bounce_slice = unsafe {
            std::slice::from_raw_parts_mut(bounce.host_ptr(0, total as u64, true).unwrap(), total)
        };
        for (i, byte) in bounce_slice.iter_mut().enumerate() {
            *byte = ((i * 37 + 13) & 0xff) as u8;
        }

        let dummy_src = End::Remote(test_remote_source("peer-a", 0x1000, 1, 16_384));
        let dst_end = End::Given {
            mapped: Arc::clone(&dst),
            hold: None,
        };

        // E03-style scatter: head 0 (contiguous at bounce[0..512)) into even 64B slots and head 1
        // (contiguous at bounce[512..1024)) into odd 64B slots of `dst` (pitch 128).
        let scatter_pieces = vec![
            Span {
                source: dummy_src.clone(),
                source_offset: 0,
                destination: dst_end.clone(),
                destination_offset: 0,
                bytes: row_bytes,
                rows,
                source_pitch: row_bytes,
                destination_pitch: 2 * row_bytes,
            },
            Span {
                source: dummy_src.clone(),
                source_offset: rows * row_bytes,
                destination: dst_end.clone(),
                destination_offset: row_bytes,
                bytes: row_bytes,
                rows,
                source_pitch: row_bytes,
                destination_pitch: 2 * row_bytes,
            },
        ];
        let scatter_unpacks = vec![
            BounceUnpack {
                piece_index: 0,
                bounce_offset: 0,
            },
            BounceUnpack {
                piece_index: 1,
                bounce_offset: rows * row_bytes,
            },
        ];
        unpack_strided_row_copy(&bounce, &scatter_pieces, &scatter_unpacks).unwrap();
        // SAFETY: `dst` is an exclusive test memfd mapping; `host_ptr` validated readable bounds.
        let dst_slice = unsafe {
            std::slice::from_raw_parts(
                dst.host_ptr(0, 2 * rows * row_bytes, false).unwrap(),
                (2 * rows * row_bytes) as usize,
            )
        };
        for r in 0..rows as usize {
            let h0_src = r * row_bytes as usize;
            let h1_src = (rows * row_bytes) as usize + r * row_bytes as usize;
            let dst_base = r * (2 * row_bytes) as usize;
            assert_eq!(
                &dst_slice[dst_base..dst_base + row_bytes as usize],
                &bounce_slice[h0_src..h0_src + row_bytes as usize]
            );
            assert_eq!(
                &dst_slice[dst_base + row_bytes as usize..dst_base + 2 * row_bytes as usize],
                &bounce_slice[h1_src..h1_src + row_bytes as usize]
            );
        }

        // E04-style head extraction via `compact_piece_rows`: read head 1 (offset 64, pitch 128)
        // from interleaved `dst` back into `compact` and verify it matches original head 1 bytes.
        let extract_piece = Span {
            source: dummy_src,
            source_offset: row_bytes,
            destination: dst_end,
            destination_offset: 0,
            bytes: row_bytes,
            rows,
            source_pitch: 2 * row_bytes,
            destination_pitch: row_bytes,
        };
        let mut compact_off = 0u64;
        let copied = compact_piece_rows(
            &dst,
            &compact,
            &extract_piece,
            BounceUnpack {
                piece_index: 0,
                bounce_offset: row_bytes,
            },
            &mut compact_off,
        )
        .unwrap();
        assert_eq!(copied, rows * row_bytes);
        assert_eq!(compact_off, rows * row_bytes);
        // SAFETY: `compact` is an exclusive test memfd mapping; `host_ptr` validated readable
        // bounds for `[0, copied)`.
        let compact_slice = unsafe {
            std::slice::from_raw_parts(compact.host_ptr(0, copied, false).unwrap(), copied as usize)
        };
        let h1_start = (rows * row_bytes) as usize;
        assert_eq!(
            compact_slice,
            &bounce_slice[h1_start..h1_start + copied as usize]
        );
    }

    /// A parked copy thread stays alive across idle gaps so successive tasks reuse the exact same
    /// OS thread and copier state, and exits cleanly when shutdown begins.
    #[test]
    fn copy_thread_parks_across_idle_gaps_and_reuses_same_os_thread_until_shutdown() {
        let (shared, _wake_read, thread) = test_shared();
        let cost = Cost {
            bytes_per_second: 100_000_000_000,
            overhead_ns: 0,
        };

        struct RecordingCopier {
            seen: Arc<Mutex<Vec<(u64, std::thread::ThreadId)>>>,
        }
        impl Copier for RecordingCopier {
            type Flight = ();
            const ASYNCHRONOUS: bool = false;

            fn submit_batch(&mut self, task: u64, _pieces: &[Span<End>]) -> Result<(), String> {
                self.seen
                    .lock()
                    .unwrap()
                    .push((task, std::thread::current().id()));
                Ok(())
            }

            fn complete_batch(&mut self, _task: u64, _pieces: &[Span<End>], (): ()) -> Copied {
                Copied::Whole
            }
        }

        enqueue_task(
            &shared,
            &thread,
            1,
            Priority::Request,
            vec![test_span(4096, 1, 4096)],
        );

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_worker = Arc::clone(&seen);
        let shared_worker = Arc::clone(&shared);
        let thread_worker = thread.clone();
        let handle = std::thread::spawn(move || {
            let mut copier = RecordingCopier { seen: seen_worker };
            run(
                &shared_worker,
                &thread_worker,
                &mut copier,
                cost,
                Instant::now(),
            );
        });

        // Wait for task 1 to finish and the thread to park while remaining in `state.running`.
        let deadline = Instant::now() + Duration::from_secs(5);
        while shared.lock().tasks.contains_key(&1) {
            assert!(Instant::now() < deadline, "task 1 timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            shared.lock().running.contains(&thread),
            "idle copy thread must stay parked in `running`"
        );

        // Enqueue task 2 across the idle gap and wake the parked thread.
        enqueue_task(
            &shared,
            &thread,
            2,
            Priority::Request,
            vec![test_span(4096, 1, 4096)],
        );
        shared.work_available.notify_all();

        let deadline = Instant::now() + Duration::from_secs(5);
        while shared.lock().tasks.contains_key(&2) {
            assert!(Instant::now() < deadline, "task 2 timed out");
            std::thread::sleep(Duration::from_millis(2));
        }

        // Shutdown wakes the parked thread and removes it from `state.running`.
        shared.lock().stopping = true;
        shared.work_available.notify_all();
        handle.join().unwrap();
        assert!(!shared.lock().running.contains(&thread));

        let recorded = seen.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, 1);
        assert_eq!(recorded[1].0, 2);
        assert_eq!(
            recorded[0].1, recorded[1].1,
            "both tasks must run on the exact same parked OS thread"
        );
    }

    /// A parked `DeviceCopier`-style thread exits and drops its GPU hold when its device's reclaim
    /// generation advances, while a parked `NetworkCopier`-style thread drops only the reclaimed
    /// device's auxiliary stream and stays warm for subsequent tasks.
    #[test]
    fn parked_copy_thread_exits_on_device_reclaim_and_releases_aux_devices() {
        let cost = Cost {
            bytes_per_second: 100_000_000_000,
            overhead_ns: 0,
        };

        // Case 1: pinned device thread exits immediately on `device_reclaim_gen` bump.
        {
            let (shared, _wake_read, thread) = test_shared();
            let device = DeviceId(3);
            let reclaim_gen = shared.device_reclaim_gen(device);

            struct PinnedCopier {
                device: DeviceId,
                reclaim_gen: u64,
            }
            impl Copier for PinnedCopier {
                type Flight = ();
                const ASYNCHRONOUS: bool = false;
                fn submit_batch(&mut self, _: u64, _: &[Span<End>]) -> Result<(), String> {
                    Ok(())
                }
                fn complete_batch(&mut self, _: u64, _: &[Span<End>], (): ()) -> Copied {
                    Copied::Whole
                }
                fn pinned_device(&self) -> Option<(DeviceId, u64)> {
                    Some((self.device, self.reclaim_gen))
                }
            }

            enqueue_task(
                &shared,
                &thread,
                10,
                Priority::Request,
                vec![test_span(4096, 1, 4096)],
            );
            let shared_worker = Arc::clone(&shared);
            let thread_worker = thread.clone();
            let handle = std::thread::spawn(move || {
                let mut copier = PinnedCopier {
                    device,
                    reclaim_gen,
                };
                run(
                    &shared_worker,
                    &thread_worker,
                    &mut copier,
                    cost,
                    Instant::now(),
                );
            });

            let deadline = Instant::now() + Duration::from_secs(5);
            while shared.lock().tasks.contains_key(&10) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(shared.lock().running.contains(&thread));

            // Reclaiming a different device does NOT evict `DeviceId(3)`.
            {
                let mut state = shared.lock();
                *state.device_reclaim_gen.entry(DeviceId(7)).or_insert(0) += 1;
            }
            shared.work_available.notify_all();
            std::thread::sleep(Duration::from_millis(20));
            assert!(shared.lock().running.contains(&thread));

            // Reclaiming `DeviceId(3)` wakes and exits the parked device thread.
            {
                let mut state = shared.lock();
                *state.device_reclaim_gen.entry(device).or_insert(0) += 1;
            }
            shared.work_available.notify_all();
            handle.join().unwrap();
            assert!(!shared.lock().running.contains(&thread));
        }

        // Case 2: auxiliary-device copier drops only the reclaimed device and stays alive.
        {
            let (shared, _wake_read, thread) = test_shared();
            let dev_a = DeviceId(0);
            let dev_b = DeviceId(1);
            let released = Arc::new(Mutex::new(Vec::<DeviceId>::new()));

            struct AuxCopier {
                gens: HashMap<DeviceId, u64>,
                released: Arc<Mutex<Vec<DeviceId>>>,
            }
            impl Copier for AuxCopier {
                type Flight = ();
                const ASYNCHRONOUS: bool = false;
                fn submit_batch(&mut self, _: u64, _: &[Span<End>]) -> Result<(), String> {
                    Ok(())
                }
                fn complete_batch(&mut self, _: u64, _: &[Span<End>], (): ()) -> Copied {
                    Copied::Whole
                }
                fn aux_device_gens(&self) -> Option<&HashMap<DeviceId, u64>> {
                    Some(&self.gens)
                }
                fn release_aux_devices(&mut self, devices: &[DeviceId]) {
                    let mut log = self.released.lock().unwrap();
                    for device in devices {
                        self.gens.remove(device);
                        log.push(*device);
                    }
                }
            }

            enqueue_task(
                &shared,
                &thread,
                20,
                Priority::Request,
                vec![test_span(4096, 1, 4096)],
            );
            let shared_worker = Arc::clone(&shared);
            let thread_worker = thread.clone();
            let released_worker = Arc::clone(&released);
            let handle = std::thread::spawn(move || {
                let mut gens = HashMap::new();
                gens.insert(dev_a, shared_worker.device_reclaim_gen(dev_a));
                gens.insert(dev_b, shared_worker.device_reclaim_gen(dev_b));
                let mut copier = AuxCopier {
                    gens,
                    released: released_worker,
                };
                run(
                    &shared_worker,
                    &thread_worker,
                    &mut copier,
                    cost,
                    Instant::now(),
                );
            });

            let deadline = Instant::now() + Duration::from_secs(5);
            while shared.lock().tasks.contains_key(&20) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }

            // Reclaim `dev_a`: AuxCopier drops `dev_a` but stays parked and serves task 21.
            {
                let mut state = shared.lock();
                *state.device_reclaim_gen.entry(dev_a).or_insert(0) += 1;
            }
            shared.work_available.notify_all();
            let deadline = Instant::now() + Duration::from_secs(5);
            while released.lock().unwrap().is_empty() {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(*released.lock().unwrap(), vec![dev_a]);
            assert!(shared.lock().running.contains(&thread));

            enqueue_task(
                &shared,
                &thread,
                21,
                Priority::Request,
                vec![test_span(4096, 1, 4096)],
            );
            shared.work_available.notify_all();
            let deadline = Instant::now() + Duration::from_secs(5);
            while shared.lock().tasks.contains_key(&21) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }

            shared.lock().stopping = true;
            shared.work_available.notify_all();
            handle.join().unwrap();
        }
    }

    /// `Shared::wait_transfer_slice` wakes immediately out of a long wait on task cancellation
    /// (`WaitAction::PollNow`) and on server shutdown (`WaitAction::Cancel`).
    #[test]
    fn wait_transfer_slice_wakes_immediately_on_task_cancel_and_shutdown() {
        let (shared, _wake_read, thread) = test_shared();
        enqueue_task(
            &shared,
            &thread,
            42,
            Priority::Request,
            vec![test_span(4096, 1, 4096)],
        );

        // Task cancel wakes a 60s sleep immediately with `WaitAction::PollNow`.
        let shared_cancel = Arc::clone(&shared);
        let cancel_thread = std::thread::spawn(move || {
            let started = Instant::now();
            let action = shared_cancel.wait_transfer_slice(42, Duration::from_secs(60));
            (action, started.elapsed())
        });
        std::thread::sleep(Duration::from_millis(10));
        {
            let mut state = shared.lock();
            state.tasks.get_mut(&42).unwrap().end = Some(TaskStatus::Cancelled);
        }
        shared.paced.notify_all();
        let (action, elapsed) = cancel_thread.join().unwrap();
        assert_eq!(action, crate::timer::WaitAction::PollNow);
        assert!(elapsed < Duration::from_secs(1));

        // Server shutdown wakes a 60s sleep immediately with `WaitAction::Cancel`.
        enqueue_task(
            &shared,
            &thread,
            43,
            Priority::Request,
            vec![test_span(4096, 1, 4096)],
        );
        let shared_stop = Arc::clone(&shared);
        let stop_thread = std::thread::spawn(move || {
            let started = Instant::now();
            let action = shared_stop.wait_transfer_slice(43, Duration::from_secs(60));
            (action, started.elapsed())
        });
        std::thread::sleep(Duration::from_millis(10));
        shared.lock().stopping = true;
        shared.paced.notify_all();
        let (action, elapsed) = stop_thread.join().unwrap();
        assert_eq!(action, crate::timer::WaitAction::Cancel);
        assert!(elapsed < Duration::from_secs(1));
    }
}
