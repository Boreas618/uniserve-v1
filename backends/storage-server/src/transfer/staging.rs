//! The staging of each peer: bounce buffers through which another host's Transfer Server reads
//! the ranges this host exposes to it, so that its operations reach its own staging alone, never
//! live storage, and so that no exposure registers anything with an agent.
//!
//! A bounce buffer stands between a device's operations and the memory they may not reach
//! directly, as Linux's swiotlb does for devices that cannot address all of memory, and as
//! NCCL's and UCX's staging buffers do for transfers between memory a transport does not
//! register. Here the device is the peer's network adapter: registering each exposed range with
//! the agent for one exposure, and deregistering it at the exposure's end, costs a GPU memory
//! registration per range on every RDMA port (about 1.7 ms per range on four ports), and
//! registering the live storage once for every exposure would let a peer reach storage after its
//! exposure ended. A peer's staging instead is storage this process creates for that peer
//! alone, registered with the agent once, when the peer's first exposure reaches its end:
//!
//! - **Placing.** An exposure's ranges each take a place of their bytes in the staging of the
//!   peer on the range's end (a GPU, or host storage): a READ's ranges are copied into their
//!   places before the exposure is reported, so the peer reads a copy of them as they were then.
//!   Concurrent exposures from the same peer share the live staging and pack into its existing
//!   chunks where they fit; new chunks are allocated on demand as live exposures need.
//! - **Release.** A place returns to its chunk when its exposure ends or rolls back. The instant
//!   all places carved from a chunk have returned (`live_places == 0`), the chunk is removed from
//!   the staging and dropped outside the staging lock: its RDMA registration is undone, its
//!   mapping and physical backing are released, deferred CUDA teardown flushes before
//!   `StorageTag::Staging` lowers back to 0, and its GPU context hold ends. No idle chunk and no
//!   permanent GPU hold remain between exposures.
//!
//! The bytes a place holds before a copy into it are whatever the staging held: a peer reads
//! only the places of its own exposures, so it reads nothing of another peer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ::storage::protocol::LinkEnd;
use hlse::kv::Transport;
use platform::{Background, CopyBatch, DeviceId, DeviceRange, Event, Lease, Recording, Stream};

use super::contexts::{Contexts, Hold, StagingReservation};
use super::storage::Mapping;
use super::transport::RegionHandle;

/// The alignment of a place in its chunk: the host OS virtual memory page size
/// (`rustix::param::page_size()`), so no two places share a page regardless of host architecture.
pub(crate) fn alignment() -> u64 {
    rustix::param::page_size() as u64
}

/// What a staging's new chunk is made of: the end it lies at, the GPU of device storage with
/// every GPU that can address it (without pinning a permanent [`Hold`]), and how live GPU
/// sessions drop entries for a chunk's mapping on teardown.
pub(super) struct Origin {
    pub(super) end: LinkEnd,
    pub(super) device: Option<(DeviceId, Vec<DeviceId>)>,
    pub(super) on_drop: Arc<dyn Fn(u64) + Send + Sync>,
}

/// The staging of one peer connection on one end, for one transport, while at least one exposure
/// uses it.
pub(super) struct Staging {
    transport: Transport,
    origin: Origin,
    state: Mutex<Vec<Chunk>>,
}

/// One live chunk of a staging: storage this process created, registered with the agent of the
/// staging's transport, the free byte ranges of it in offset order, and the count of outstanding
/// places carved from it. When `live_places` returns to 0, the chunk is removed and dropped
/// immediately outside `Staging::state`.
struct Chunk {
    storage: Arc<Storage>,
    free: Vec<(u64, u64)>,
    live_places: usize,
}

/// Physical backing and quota/context ownership of one staging chunk.
///
/// Fields drop strictly in declaration order on both normal teardown and any early error inside
/// [`Staging::create`]:
/// 1. `mapping` first, whose last reference invokes `on_drop` (`Contexts::forget`), undoing its
///    RDMA registration before unmapping its device `PeerMapping` and closing its descriptor;
/// 2. `_reserved` second, queuing `Release::Staging` on `hlse-transfer-release`, which flushes
///    deferred CUDA unmap/release (`platform::reclaim::flush`) before lowering
///    `StorageTag::Staging`;
/// 3. `_hold` last, keeping the GPU's session open until then and enqueuing any deferred
///    `Release::Session` strictly behind `Release::Staging` on the same FIFO release queue.
struct ChunkBacking {
    mapping: Arc<Mapping>,
    _reserved: Option<StagingReservation>,
    _hold: Option<Hold>,
}

/// A chunk's storage: its drop-ordered [`ChunkBacking`], local copy reach, and transport handle.
struct Storage {
    backing: ChunkBacking,
    /// Where this process's copies reach the storage.
    reach: Reach,
    /// The registration, which a peer's operations name.
    region: RegionHandle,
}

/// Where a chunk's copies reach its storage.
enum Reach {
    /// Device storage, as the GPU session's mapping of it states its range: copies lease it.
    Device(DeviceRange),
    /// Host storage mapped in this process: CPU copies resolve checked pointers via `mapping`.
    Host,
}

/// A place of an exposure in its peer's staging. Dropping it returns its bytes to its chunk and
/// immediately releases the chunk if no other place remains in it.
///
/// `storage` is declared before `staging` so any final chunk teardown completes before the
/// enclosing `Staging` shell drops.
pub(super) struct Place {
    storage: Arc<Storage>,
    staging: Arc<Staging>,
    offset: u64,
    bytes: u64,
    /// Set by [`release_places`] when its bytes were already returned under a batched staging lock.
    released: bool,
}

impl Place {
    /// The registration a peer's operations name the place by: its storage's, from the place's
    /// first byte, as many bytes as the place.
    pub(super) fn region(&self) -> Result<RegionHandle, String> {
        self.storage.region.slice(self.offset, self.bytes)
    }

    /// Bounds-checked host pointer to the place's first `bytes` bytes in its chunk.
    fn host_ptr(&self, bytes: u64, write: bool) -> Result<*mut u8, String> {
        if !matches!(self.storage.reach, Reach::Host) {
            return Err("a device staging is copied by the GPU, not the CPU".into());
        }
        if bytes > self.bytes {
            return Err(format!(
                "a staging copy of {bytes} bytes exceeds its place of {} bytes",
                self.bytes
            ));
        }
        self.storage
            .backing
            .mapping
            .host_ptr(self.offset, bytes, write)
    }

    /// A lease of the place's first `bytes` bytes, device storage of its chunk, which shares the
    /// chunk's storage.
    fn lease(&self, bytes: usize) -> Result<Lease, String> {
        let Reach::Device(chunk) = self.storage.reach else {
            return Err("a host staging is copied by the CPU, not a GPU".into());
        };
        let offset = usize::try_from(self.offset).map_err(|_| "a place past the address space")?;
        let range = chunk
            .slice(offset, bytes)
            .map_err(|error| format!("a staging place: {error}"))?;
        // SAFETY: the chunk's storage keeps its mapping, its reservation and the hold on its
        // GPU's session, in which it is mapped, until its last handle drops; the range is a
        // slice of what that mapping states.
        Ok(unsafe { Lease::new(Arc::clone(&self.storage), range) })
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        if !self.released {
            self.staging
                .give_back(&self.storage, self.offset, self.bytes);
        }
    }
}

/// Returns one carved range `[offset, offset + wanted)` back to its chunk inside `chunks`.
/// When that returns the chunk's final live place (`live_places == 0`), removes and returns the
/// emptied [`Chunk`] so the caller drops it outside `Staging::state`.
fn return_to_chunk(
    chunks: &mut Vec<Chunk>,
    storage: &Arc<Storage>,
    offset: u64,
    wanted: u64,
) -> Option<Chunk> {
    let index = chunks
        .iter()
        .position(|chunk| Arc::ptr_eq(&chunk.storage, storage))?;
    let chunk = &mut chunks[index];
    give(&mut chunk.free, offset, wanted);
    debug_assert!(
        chunk.live_places > 0,
        "staging chunk live_places underflow on place return"
    );
    chunk.live_places = chunk.live_places.saturating_sub(1);
    if chunk.live_places == 0 {
        debug_assert_eq!(
            chunk.free,
            vec![(0, chunk.storage.backing.mapping.bytes())],
            "emptied staging chunk must coalesce to its entire byte range"
        );
        Some(chunks.swap_remove(index))
    } else {
        None
    }
}

/// Returns every place already carved in a failing `place_many` batch back to its chunk while
/// holding `Staging::state`, collecting every chunk that became completely idle to drop outside
/// the lock.
fn rollback_allocated(
    chunks: &mut Vec<Chunk>,
    allocated: &[(Arc<Storage>, u64, u64)],
) -> Vec<Chunk> {
    let mut emptied = Vec::new();
    for (storage, offset, prev_bytes) in allocated {
        let prev_wanted = prev_bytes.next_multiple_of(alignment());
        if let Some(chunk) = return_to_chunk(chunks, storage, *offset, prev_wanted) {
            emptied.push(chunk);
        }
    }
    emptied
}

/// Returns every place in `places` to its owning [`Staging`], taking each staging's lock once
/// across all places that belong to it rather than once per place, and dropping any chunks that
/// become idle outside every staging lock.
pub(super) fn release_places(mut places: Vec<Place>) {
    if places.len() <= 1 {
        drop(places);
        return;
    }
    let mut by_staging: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, place) in places.iter().enumerate() {
        let key = Arc::as_ptr(&place.staging) as usize;
        by_staging.entry(key).or_default().push(index);
    }
    let mut emptied = Vec::new();
    for indices in by_staging.into_values() {
        let staging = Arc::clone(&places[indices[0]].staging);
        let mut chunks = ::service::lock(&staging.state);
        for index in indices {
            let place = &mut places[index];
            if place.released {
                continue;
            }
            let wanted = place.bytes.next_multiple_of(alignment());
            if let Some(chunk) = return_to_chunk(&mut chunks, &place.storage, place.offset, wanted)
            {
                emptied.push(chunk);
            }
            place.released = true;
        }
    }
    // Drop emptied chunk descriptors and then `places` outside every `Staging::state` lock so
    // RDMA deregistration and `Contexts::forget` never run under a staging mutex.
    drop(emptied);
    drop(places);
}

impl Staging {
    pub(super) fn new(transport: Transport, origin: Origin) -> Self {
        Self {
            transport,
            origin,
            state: Mutex::new(Vec::new()),
        }
    }

    /// Allocates one place per entry in `sizes`, creating new chunks outside `self.state` so
    /// concurrent chunk creation, quota RPCs, and RDMA registration never block place release or
    /// allocation on existing chunks. On error, rolls back every place reserved earlier in the
    /// batch and immediately drops any chunk that becomes idle outside `self.state`.
    pub(super) fn place_many(
        self: &Arc<Self>,
        background: &Background,
        hold: Option<&Hold>,
        sizes: &[u64],
        mut register: impl FnMut(Transport, &Mapping, Option<&Hold>) -> Result<RegionHandle, String>,
    ) -> Result<Vec<Place>, String> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let align = alignment();
        for &bytes in sizes {
            if bytes.checked_next_multiple_of(align).is_none() {
                return Err(format!("a staging place of {bytes} bytes overflows"));
            }
        }
        let mut allocated: Vec<(Arc<Storage>, u64, u64)> = Vec::with_capacity(sizes.len());
        let mut chunks = ::service::lock(&self.state);
        for (idx, &bytes) in sizes.iter().enumerate() {
            let wanted = bytes.next_multiple_of(align);
            let found = chunks.iter_mut().find_map(|chunk| {
                let offset = take(&mut chunk.free, wanted)?;
                chunk.live_places += 1;
                Some((Arc::clone(&chunk.storage), offset))
            });
            match found {
                Some((storage, offset)) => allocated.push((storage, offset, bytes)),
                None => {
                    // Size the new chunk to cover all remaining places in this batch (rounded up
                    // to device granularity or OS page size inside `self.create`), and release
                    // `self.state` before running staging quota RPCs, device allocation, and RDMA
                    // registration so other helpers can return or take places on existing chunks.
                    let remaining: u64 = sizes[idx..]
                        .iter()
                        .map(|b| b.checked_next_multiple_of(align).unwrap_or(u64::MAX))
                        .fold(0u64, u64::saturating_add);
                    drop(chunks);
                    let created =
                        match self.create(background, remaining.max(wanted), hold, &mut register) {
                            Ok(storage) => Arc::new(storage),
                            Err(error) => {
                                let emptied = {
                                    let mut chunks = ::service::lock(&self.state);
                                    rollback_allocated(&mut chunks, &allocated)
                                };
                                drop(emptied);
                                drop(allocated);
                                return Err(error);
                            }
                        };
                    let mut free = vec![(0, created.backing.mapping.bytes())];
                    let Some(offset) = take(&mut free, wanted) else {
                        let emptied = {
                            let mut chunks = ::service::lock(&self.state);
                            rollback_allocated(&mut chunks, &allocated)
                        };
                        // Drop emptied chunks, rolled-back allocations, and `created` outside
                        // `self.state`: a mapping's last reference undoes its RDMA registration,
                        // which takes the transport agent's locks.
                        drop(emptied);
                        drop(allocated);
                        drop(created);
                        return Err("a new staging chunk holds no place".into());
                    };
                    chunks = ::service::lock(&self.state);
                    chunks.push(Chunk {
                        storage: Arc::clone(&created),
                        free,
                        live_places: 1,
                    });
                    allocated.push((created, offset, bytes));
                }
            }
        }
        drop(chunks);
        Ok(allocated
            .into_iter()
            .map(|(storage, offset, bytes)| self.made(&storage, offset, bytes))
            .collect())
    }

    fn made(self: &Arc<Self>, storage: &Arc<Storage>, offset: u64, bytes: u64) -> Place {
        Place {
            storage: Arc::clone(storage),
            staging: Arc::clone(self),
            offset,
            bytes,
            released: false,
        }
    }

    /// Returns a place's bytes to its chunk, merged with adjacent free ranges, and immediately
    /// drops the chunk outside `self.state` if no live place remains in it.
    fn give_back(&self, storage: &Arc<Storage>, offset: u64, bytes: u64) {
        let wanted = bytes.next_multiple_of(alignment());
        let emptied = {
            let mut chunks = ::service::lock(&self.state);
            return_to_chunk(&mut chunks, storage, offset, wanted)
        };
        drop(emptied);
    }

    /// Creates `bytes` of writable storage at the staging's end and registers it with its
    /// transport via `register`.
    fn create(
        &self,
        background: &Background,
        bytes: u64,
        hold: Option<&Hold>,
        register: impl FnOnce(Transport, &Mapping, Option<&Hold>) -> Result<RegionHandle, String>,
    ) -> Result<Storage, String> {
        let Origin {
            end,
            device,
            on_drop,
        } = &self.origin;
        let backing = match device {
            Some((device, readers)) => {
                let hold = hold.ok_or_else(|| {
                    "a device staging chunk requires an active GPU context hold".to_owned()
                })?;
                // Device storage counts in the GPU's quotas at its whole size, reserved before
                // it is created.
                let granularity = platform::PhysicalAllocation::granularity(background, *device)
                    .map_err(|error| format!("the device storage granularity: {error}"))?;
                let bytes = bytes
                    .checked_next_multiple_of(granularity as u64)
                    .ok_or_else(|| format!("a staging chunk of {bytes} bytes overflows"))?;
                let reserved = hold.reserve_staging(bytes)?;
                // A staging is copied and registered by this process alone and never exposed by
                // a fabric handle: its creating handle goes, and this process's import of the
                // descriptor keeps the storage.
                let (descriptor, actual_bytes, _) =
                    super::device_storage(background, *device, bytes)?;
                debug_assert_eq!(actual_bytes, bytes);
                let mapping = Mapping::created(
                    end.clone(),
                    actual_bytes,
                    descriptor,
                    Some((*device, readers.clone())),
                    Arc::clone(on_drop),
                );
                ChunkBacking {
                    mapping: Arc::new(mapping),
                    _reserved: Some(reserved),
                    _hold: Some(hold.clone()),
                }
            }
            None => {
                let (descriptor, bytes) =
                    crate::memory::shared_memory("hlse-staging", bytes, None, false)
                        .map_err(|error| format!("creating host storage for a staging: {error}"))?;
                let mapping =
                    Mapping::created(end.clone(), bytes, descriptor, None, Arc::clone(on_drop));
                ChunkBacking {
                    mapping: Arc::new(mapping),
                    _reserved: None,
                    _hold: None,
                }
            }
        };
        let region = register(self.transport, &backing.mapping, backing._hold.as_ref())?;
        let reach = match &backing._hold {
            Some(hold) => Reach::Device(
                hold.session(background)?
                    .device_range(background, &backing.mapping)?,
            ),
            None => {
                // Fault and cache the host mapping before the staging chunk is published.
                let _ = backing.mapping.host_address()?;
                Reach::Host
            }
        };
        tracing::info!(
            ?end,
            bytes = backing.mapping.bytes(),
            transport = ?self.transport,
            "registered a peer's staging"
        );
        Ok(Storage {
            backing,
            reach,
            region,
        })
    }
}

/// Takes `bytes` from the first free range that holds them, returning their offset.
fn take(free: &mut Vec<(u64, u64)>, bytes: u64) -> Option<u64> {
    let index = free.iter().position(|&(_, len)| len >= bytes)?;
    let (offset, len) = free[index];
    if len == bytes {
        free.remove(index);
    } else {
        free[index] = (offset + bytes, len - bytes);
    }
    Some(offset)
}

/// Returns `bytes` at `offset` to the free ranges, merged with those that touch them.
fn give(free: &mut Vec<(u64, u64)>, offset: u64, bytes: u64) {
    let index = free.partition_point(|&(start, _)| start < offset);
    free.insert(index, (offset, bytes));
    if index + 1 < free.len() && free[index].0 + free[index].1 == free[index + 1].0 {
        free[index].1 += free[index + 1].1;
        free.remove(index + 1);
    }
    if index > 0 && free[index - 1].0 + free[index - 1].1 == free[index].0 {
        free[index - 1].1 += free[index].1;
        free.remove(index);
    }
}

/// One range of an allocation an exposure names: the allocation, the hold on its GPU for
/// device storage, and the range's first byte in it.
pub(super) struct Range<'a> {
    pub(super) mapped: &'a Mapping,
    pub(super) hold: Option<&'a Hold>,
    pub(super) offset: u64,
}

/// Reusable pool of per-GPU transient copy streams for [`place`], eliminating per-exposure
/// `cuStreamCreate` / `cuStreamDestroy` churn while still releasing every cached stream and GPU
/// [`Hold`] immediately on `Event::Reclaim` (`release_device`) or server shutdown (`clear`).
#[derive(Default)]
pub(super) struct StagingStreams {
    state: Mutex<StagingStreamsState>,
}

#[derive(Default)]
struct StagingStreamsState {
    /// Idle streams per GPU; tuple drop order drops `Stream` before `Hold`.
    idle: HashMap<DeviceId, Vec<(Stream, Hold, u64)>>,
    /// Per-device reclaim generation bumped on `release_device` so in-flight streams returned
    /// after a reclaim drop instead of re-entering `idle`.
    reclaim_gen: HashMap<DeviceId, u64>,
    /// Set on `clear` during shutdown so returned streams drop immediately.
    clearing: bool,
}

impl StagingStreams {
    /// Checks out a cached stream for `device`, or creates a fresh `(Stream, Hold)` outside the
    /// pool lock if none is idle.
    fn acquire(
        self: &Arc<Self>,
        background: &Background,
        contexts: &Contexts,
        device: DeviceId,
    ) -> Result<PooledStagingStream, String> {
        let gen_now = {
            let mut state = ::service::lock(&self.state);
            let gen_now = state.reclaim_gen.get(&device).copied().unwrap_or(0);
            while let Some((stream, hold, gen_stream)) =
                state.idle.get_mut(&device).and_then(Vec::pop)
            {
                if !state.clearing && gen_stream == gen_now {
                    return Ok(PooledStagingStream {
                        pool: Arc::clone(self),
                        device,
                        entry: Some((stream, hold, gen_stream)),
                    });
                }
                // Stale generation from before a reclaim: drop outside the lock below.
                drop(state);
                drop((stream, hold));
                state = ::service::lock(&self.state);
            }
            gen_now
        };
        let hold = contexts.hold(device)?;
        hold.session(background)?;
        let stream = Stream::transient(device).map_err(|error| {
            format!("creating a stream for a staging copy on {device}: {error}")
        })?;
        Ok(PooledStagingStream {
            pool: Arc::clone(self),
            device,
            entry: Some((stream, hold, gen_now)),
        })
    }

    /// Drops every cached stream and GPU [`Hold`] for `device` outside the pool lock and advances
    /// `device`'s reclaim generation so in-flight streams drop on return instead of re-caching.
    pub(super) fn release_device(&self, device: DeviceId) {
        let dropped = {
            let mut state = ::service::lock(&self.state);
            let entry = state.reclaim_gen.entry(device).or_insert(0);
            *entry = entry.wrapping_add(1);
            state.idle.remove(&device).unwrap_or_default()
        };
        drop(dropped);
    }

    /// Drops every cached stream and GPU [`Hold`] across all GPUs during shutdown.
    pub(super) fn clear(&self) {
        let dropped: Vec<_> = {
            let mut state = ::service::lock(&self.state);
            state.clearing = true;
            state
                .idle
                .drain()
                .flat_map(|(_, streams)| streams)
                .collect()
        };
        drop(dropped);
    }
}

struct PooledStagingStream {
    pool: Arc<StagingStreams>,
    device: DeviceId,
    entry: Option<(Stream, Hold, u64)>,
}

impl PooledStagingStream {
    fn stream(&self) -> &Stream {
        #[expect(
            clippy::expect_used,
            reason = "PooledStagingStream owns its Stream until Drop returns or drops it"
        )]
        &self
            .entry
            .as_ref()
            .expect("pooled staging stream present")
            .0
    }
}

impl Drop for PooledStagingStream {
    fn drop(&mut self) {
        let Some((stream, hold, gen_stream)) = self.entry.take() else {
            return;
        };
        let mut state = ::service::lock(&self.pool.state);
        let current_gen = state.reclaim_gen.get(&self.device).copied().unwrap_or(0);
        if !state.clearing && gen_stream == current_gen {
            state
                .idle
                .entry(self.device)
                .or_default()
                .push((stream, hold, gen_stream));
            return;
        }
        drop(state);
        drop((stream, hold));
    }
}

struct DeviceStagingStream {
    device: DeviceId,
    stream: PooledStagingStream,
    batch: CopyBatch,
}

impl DeviceStagingStream {
    fn flush(&mut self, issued: &mut Vec<(DeviceId, Event<Recording>)>) -> Result<(), String> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let batch = std::mem::replace(&mut self.batch, CopyBatch::new());
        let submitted = batch
            .submit(self.stream.stream())
            .map_err(|error| format!("submitting a staging copy batch: {error}"))?;
        issued.push((self.device, submitted));
        Ok(())
    }
}

/// Copies each range of `ranges` into its place of `places`, and returns once every copy
/// completed: device-to-device ranges batched onto reusable per-GPU streams via [`CopyBatch`] and
/// awaited via blocking CUDA events (`Event::record().wait()`), device-to-host TCP staging ranges
/// via `platform::copy_to_host`, and host-to-host ranges by the CPU.
pub(super) fn place(
    background: &Background,
    contexts: &Contexts,
    stream_pool: &Arc<StagingStreams>,
    ranges: &[Range<'_>],
    places: &[Place],
) -> Result<(), String> {
    let mut streams: Vec<DeviceStagingStream> = Vec::new();
    let mut issued: Vec<(DeviceId, Event<Recording>)> = Vec::new();
    let copied = issue(
        background,
        contexts,
        stream_pool,
        ranges,
        places,
        &mut streams,
        &mut issued,
    );

    // Every copy issued completes via blocking CUDA event wait before returning, whether or not an
    // earlier copy failed: `ranges` are borrowed for this call alone, so no copy may remain active
    // after returning.
    let mut sync_error = None;
    for (device, event) in issued {
        if let Err(error) = event.wait()
            && sync_error.is_none()
        {
            sync_error = Some(format!("waiting for a staging copy on {device}: {error}"));
        }
    }
    drop(streams);
    if let Some(error) = sync_error {
        return Err(error);
    }
    copied
}

/// Issues the copies [`place`] makes, caching per-allocation [`DeviceRange`] lookups and batching
/// device copies per GPU into [`CopyBatch`] submissions whose events live in `issued`.
fn issue(
    background: &Background,
    contexts: &Contexts,
    stream_pool: &Arc<StagingStreams>,
    ranges: &[Range<'_>],
    places: &[Place],
    streams: &mut Vec<DeviceStagingStream>,
    issued: &mut Vec<(DeviceId, Event<Recording>)>,
) -> Result<(), String> {
    let mut range_cache: HashMap<(DeviceId, u64), DeviceRange> = HashMap::new();
    let range_owner: Arc<()> = Arc::new(());

    for (range, place) in ranges.iter().zip(places) {
        let bytes =
            usize::try_from(place.bytes).map_err(|_| "a range exceeds the address space")?;
        match range.hold {
            Some(hold) => {
                let device = range.mapped.device()?;
                let offset =
                    usize::try_from(range.offset).map_err(|_| "a range past the address space")?;
                let base = match range_cache.get(&(device, range.mapped.id())) {
                    Some(&cached) => cached,
                    None => {
                        let resolved = hold
                            .session(background)?
                            .device_range(background, range.mapped)?;
                        range_cache.insert((device, range.mapped.id()), resolved);
                        resolved
                    }
                };
                let span = base
                    .slice(offset, bytes)
                    .map_err(|error| format!("a staged range: {error}"))?;
                // SAFETY: the range is a slice of the allocation's mapping in the GPU's session,
                // which `hold` keeps open; the caller keeps the allocation for the call, and
                // `place` waits for every copy it issued before it returns.
                let source = unsafe { Lease::new(Arc::clone(&range_owner), span) };
                let entry = match streams.iter().position(|entry| entry.device == device) {
                    Some(index) => &mut streams[index],
                    None => {
                        let stream = stream_pool.acquire(background, contexts, device)?;
                        streams.push(DeviceStagingStream {
                            device,
                            stream,
                            batch: CopyBatch::new(),
                        });
                        let last = streams.len() - 1;
                        &mut streams[last]
                    }
                };
                match place.storage.reach {
                    Reach::Device(_) => {
                        let destination = place.lease(bytes)?;
                        entry
                            .batch
                            .push(destination, source)
                            .map_err(|error| format!("staging a copy into batch: {error}"))?;
                    }
                    Reach::Host => {
                        // Device-to-host staging (TCP cross-host data plane on non-RDMA hosts):
                        // flush any pending D2D batch on this stream, then copy device bytes into
                        // the host staging place via the GPU copy engine.
                        entry.flush(issued)?;
                        let dst_ptr = place.host_ptr(place.bytes, true)?;
                        // SAFETY: `host_ptr` validated writable bounds `[offset, offset + bytes)`
                        // inside the host staging mapping owned by `place`, disjoint from live
                        // storage and not accessed concurrently before `register` reports it.
                        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes) };
                        platform::copy_to_host(
                            background,
                            dst_slice,
                            &source,
                            entry.stream.stream(),
                        )
                        .map_err(|error| {
                            format!("copying a device range to host staging on {device}: {error}")
                        })?;
                    }
                }
            }
            None => {
                let destination = place.host_ptr(place.bytes, true)?;
                let source = range.mapped.host_ptr(range.offset, place.bytes, false)? as *const u8;
                // SAFETY: `host_ptr` validated writable permissions and exact `[offset, offset + bytes)`
                // bounds inside both host mappings, which outlive the copy; the mappings are
                // distinct allocations (live storage vs peer staging) and cannot overlap; no other
                // access runs concurrently.
                unsafe {
                    std::ptr::copy_nonoverlapping(source, destination, bytes);
                }
            }
        }
    }

    for entry in streams.iter_mut() {
        entry.flush(issued)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Places are taken first-fit, and bytes given back merge with the free ranges they touch,
    /// so a staging whose places all returned holds one free range again.
    #[test]
    fn places_return_whole_to_their_chunk() {
        let mut free = vec![(0, 100)];
        assert_eq!(take(&mut free, 30), Some(0));
        assert_eq!(take(&mut free, 30), Some(30));
        assert_eq!(take(&mut free, 30), Some(60));
        assert_eq!(take(&mut free, 30), None, "10 bytes are left");
        give(&mut free, 30, 30);
        assert_eq!(take(&mut free, 40), None, "no free range holds 40 bytes");
        give(&mut free, 0, 30);
        assert_eq!(free, vec![(0, 60), (90, 10)]);
        assert_eq!(take(&mut free, 40), Some(0));
        give(&mut free, 0, 40);
        give(&mut free, 60, 30);
        assert_eq!(free, vec![(0, 100)]);
    }

    #[test]
    fn place_many_and_release_places_drop_idle_chunks_and_roll_back_on_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        platform::background::run(platform::Admission::Immediate, |background| {
            let dropped_mappings = Arc::new(AtomicUsize::new(0));
            let dropped_hook = Arc::clone(&dropped_mappings);
            let staging = Arc::new(Staging::new(
                Transport::Mooncake,
                Origin {
                    end: LinkEnd::Host,
                    device: None,
                    on_drop: Arc::new(move |_| {
                        dropped_hook.fetch_add(1, Ordering::AcqRel);
                    }),
                },
            ));

            let dummy_reg = |_: Transport, mapping: &Mapping, _: Option<&Hold>| {
                Ok(RegionHandle::Mooncake(mapping.host_address()?))
            };

            // Allocate 64 page-aligned places in a single lock, verify disjointness and contiguity.
            let align = alignment();
            let sizes = vec![align; 64];
            let mut places = staging
                .place_many(background, None, &sizes, dummy_reg)
                .unwrap();
            assert_eq!(places.len(), 64);
            for (i, place) in places.iter().enumerate() {
                assert_eq!(place.offset, i as u64 * align);
                assert_eq!(place.bytes, align);
            }
            let (chunk_bytes, free_after_alloc) = {
                let state = ::service::lock(&staging.state);
                assert_eq!(state.len(), 1);
                assert_eq!(state[0].live_places, 64);
                (
                    state[0].storage.backing.mapping.bytes(),
                    state[0].free.clone(),
                )
            };
            let expected_free = if chunk_bytes > 64 * align {
                vec![(64 * align, chunk_bytes - 64 * align)]
            } else {
                Vec::new()
            };
            assert_eq!(free_after_alloc, expected_free);

            // Releasing 63 of 64 places keeps the chunk alive and coalesces the freed range.
            let tail = places.split_off(1);
            release_places(tail);
            {
                let state = ::service::lock(&staging.state);
                assert_eq!(state.len(), 1);
                assert_eq!(state[0].live_places, 1);
                assert_eq!(state[0].free, vec![(align, chunk_bytes - align)]);
            }
            assert_eq!(dropped_mappings.load(Ordering::Acquire), 0);

            // A failing registration when a second chunk is needed drops the failed chunk's
            // mapping immediately and rolls back earlier batch places into chunk 0 without
            // disturbing the still-live first place.
            let fail_on_new_chunk = |_: Transport, _: &Mapping, _: Option<&Hold>| {
                Err("simulated registration failure".to_owned())
            };
            let err = staging
                .place_many(
                    background,
                    None,
                    &[align, chunk_bytes + align],
                    fail_on_new_chunk,
                )
                .err()
                .unwrap();
            assert!(err.contains("simulated registration failure"), "{err}");
            assert_eq!(dropped_mappings.load(Ordering::Acquire), 1);
            {
                let state = ::service::lock(&staging.state);
                assert_eq!(state.len(), 1);
                assert_eq!(state[0].live_places, 1);
                assert_eq!(
                    state[0].free,
                    vec![(align, chunk_bytes - align)],
                    "first place in failed batch must be rolled back"
                );
            }

            // Dropping the final live place immediately removes and drops chunk 0.
            release_places(places);
            assert!(
                ::service::lock(&staging.state).is_empty(),
                "emptied chunk must be removed immediately"
            );
            assert_eq!(dropped_mappings.load(Ordering::Acquire), 2);

            // Overflowing sizes are rejected upfront without creating any chunk.
            let overflow_err = staging
                .place_many(background, None, &[align, u64::MAX], dummy_reg)
                .err()
                .unwrap();
            assert!(overflow_err.contains("overflows"), "{overflow_err}");
            assert!(::service::lock(&staging.state).is_empty());
            assert_eq!(dropped_mappings.load(Ordering::Acquire), 2);

            // Mid-batch rollback when a chunk's only other live place drops while chunk 2 is being
            // created: rolling back batch place 0 makes chunk 0 completely idle and drops it
            // immediately outside `self.state`.
            let peer_places = staging
                .place_many(background, None, &[align, align], dummy_reg)
                .unwrap();
            let chunk_bytes = ::service::lock(&staging.state)[0]
                .storage
                .backing
                .mapping
                .bytes();
            let mut peer_places = peer_places;
            let free_slot = peer_places.split_off(1);
            release_places(free_slot);
            let mut peer_places = Some(peer_places);
            let err = staging
                .place_many(
                    background,
                    None,
                    &[align, chunk_bytes + align],
                    |_, _, _| {
                        // Drop the concurrent exposure's remaining place while batch 2 is outside
                        // `staging.state` creating chunk 2, then fail chunk 2's registration.
                        if let Some(held) = peer_places.take() {
                            release_places(held);
                        }
                        Err("chunk 2 registration failed".to_owned())
                    },
                )
                .err()
                .unwrap();
            assert!(err.contains("chunk 2 registration failed"), "{err}");
            assert!(
                ::service::lock(&staging.state).is_empty(),
                "rollback of batch place 0 must immediately drop now-idle chunk 0"
            );
            // Both chunk 0 (emptied by rollback) and failed chunk 2's mapping must have dropped.
            assert_eq!(dropped_mappings.load(Ordering::Acquire), 4);
        });
    }

    /// Reproduces `Staging::place_many` holding `self.state` across chunk creation/registration:
    /// while Helper 1 is blocked inside `create`/`register`, Helper 2 returning a place to an
    /// existing chunk (`release_places` / `give_back`) must proceed immediately without blocking.
    #[test]
    fn place_many_does_not_hold_state_lock_across_chunk_creation() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let staging = Arc::new(Staging::new(
                Transport::Mooncake,
                Origin {
                    end: LinkEnd::Host,
                    device: None,
                    on_drop: Arc::new(|_| {}),
                },
            ));
            let dummy_reg = |_: Transport, mapping: &Mapping, _: Option<&Hold>| {
                Ok(RegionHandle::Mooncake(mapping.host_address()?))
            };

            // Pre-populate chunk 0 and hold one place in it.
            let align = alignment();
            let held_places = staging
                .place_many(background, None, &[align], dummy_reg)
                .unwrap();
            let chunk0_bytes = ::service::lock(&staging.state)[0]
                .storage
                .backing
                .mapping
                .bytes();

            // Helper 1 requests a place larger than chunk 0 so it must create a new chunk. It pauses
            // inside `register` until released by the main test thread.
            let (in_create_tx, in_create_rx) = std::sync::mpsc::sync_channel(1);
            let (unblock_tx, unblock_rx) = std::sync::mpsc::sync_channel(1);
            let staging_bg = Arc::clone(&staging);
            let creator = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    staging_bg.place_many(
                        background,
                        None,
                        &[chunk0_bytes + align],
                        move |_, mapping, _| {
                            in_create_tx.send(()).unwrap();
                            unblock_rx.recv().unwrap();
                            Ok(RegionHandle::Mooncake(mapping.host_address()?))
                        },
                    )
                },
            )
            .expect("the operating system starts a thread");
            in_create_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("creator must reach chunk registration");

            // While Helper 1 is blocked inside `create`, dropping `held_places` (calling `give_back`
            // on `staging.state`) must complete immediately without waiting on Helper 1.
            let (released_tx, released_rx) = std::sync::mpsc::sync_channel(1);
            let releaser = std::thread::spawn(move || {
                release_places(held_places);
                let _ = released_tx.send(());
            });
            let release_outcome = released_rx.recv_timeout(std::time::Duration::from_millis(500));

            let _ = unblock_tx.send(());
            let created_places = creator.join().unwrap().unwrap();
            releaser.join().unwrap();
            release_places(created_places);

            release_outcome.expect(
                "Staging::place_many held staging.state lock across chunk creation/registration",
            );
            assert!(
                ::service::lock(&staging.state).is_empty(),
                "all staging chunks must drop once all places return"
            );
        });
    }

    /// Simulates 200 consecutive updates with varying exposure sizes, overlapping concurrent
    /// exposures, and mid-batch aborts on one persistent peer connection: every completed or
    /// aborted exposure returns chunk count to 0 with 1:1 drop parity and lets `Weak<Staging>`
    /// expire cleanly.
    #[test]
    fn repeated_exposures_with_varying_sizes_never_accumulate_chunks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        platform::background::run(platform::Admission::Immediate, |background| {
            let created_chunks = Arc::new(AtomicUsize::new(0));
            let dropped_chunks = Arc::new(AtomicUsize::new(0));
            let align = alignment();

            let mut weak_staging = std::sync::Weak::<Staging>::new();
            for round in 0u64..200 {
                let staging = weak_staging.upgrade().unwrap_or_else(|| {
                    let dropped = Arc::clone(&dropped_chunks);
                    let fresh = Arc::new(Staging::new(
                        Transport::Mooncake,
                        Origin {
                            end: LinkEnd::Host,
                            device: None,
                            on_drop: Arc::new(move |_| {
                                dropped.fetch_add(1, Ordering::AcqRel);
                            }),
                        },
                    ));
                    weak_staging = Arc::downgrade(&fresh);
                    fresh
                });

                let count = ((round % 8) + 1) as usize;
                let size_a = ((round % 16) + 1) * align;
                let sizes_a = vec![size_a; count];
                let reg_created = Arc::clone(&created_chunks);
                let places_a = staging
                    .place_many(background, None, &sizes_a, move |_, mapping, _| {
                        reg_created.fetch_add(1, Ordering::AcqRel);
                        Ok(RegionHandle::Mooncake(mapping.host_address()?))
                    })
                    .unwrap();

                // Every 5th round overlaps a second concurrent exposure that forces a second chunk
                // and releases out of order.
                if round % 5 == 0 {
                    let size_b = ((round % 7) + 17) * align;
                    let reg_created_b = Arc::clone(&created_chunks);
                    let places_b = staging
                        .place_many(background, None, &[size_b], move |_, mapping, _| {
                            reg_created_b.fetch_add(1, Ordering::AcqRel);
                            Ok(RegionHandle::Mooncake(mapping.host_address()?))
                        })
                        .unwrap();
                    release_places(places_a);
                    release_places(places_b);
                } else {
                    release_places(places_a);
                }

                // Every 10th round aborts a registration mid-batch.
                if round % 10 == 0 {
                    let err = staging
                        .place_many(background, None, &[align * 4], |_, _, _| {
                            Err("aborted exposure".to_owned())
                        })
                        .err()
                        .unwrap();
                    assert!(err.contains("aborted exposure"));
                    // Failed registration dropped the transient mapping too, so count it as created
                    // to keep 1:1 accounting exact.
                    created_chunks.fetch_add(1, Ordering::AcqRel);
                }

                assert!(
                    ::service::lock(&staging.state).is_empty(),
                    "round {round} left idle staging chunks pinned"
                );
                drop(staging);
                assert!(
                    weak_staging.upgrade().is_none(),
                    "round {round} left strong Staging reference alive after exposure ended"
                );
            }

            assert!(created_chunks.load(Ordering::Acquire) >= 200);
            assert_eq!(
                dropped_chunks.load(Ordering::Acquire),
                created_chunks.load(Ordering::Acquire),
                "every created staging chunk mapping must have been dropped"
            );
        });
    }

    /// Verifies Axiom 2 drop ordering on [`ChunkBacking`]: dropping a device staging chunk invokes
    /// `Mapping::on_drop` (`Contexts::forget`) synchronously BEFORE `StagingReservation` emits
    /// `ReleaseStaging` on `hlse-transfer-release`, which in turn runs BEFORE any deferred
    /// `TransferContext` session release (`WindowBegin` / `WindowEnd(0)`), returning both
    /// `StorageTag::Staging` and `StorageTag::TransferContext` to 0.
    #[test]
    fn chunk_backing_drops_mapping_before_releasing_staging_quota_and_context_hold() {
        use std::sync::mpsc;

        use ::storage::protocol::StorageTag;

        use super::super::StagingQuotas;
        use super::super::contexts::{Contexts, GpuContext, Reservation, Reservations};

        let (_reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let gpu0 = [42u8; 16];
        let contexts = Contexts::new(
            vec![GpuContext {
                device: DeviceId(0),
                uuid: gpu0,
                total: 8 << 30,
                context_bytes: 512 << 20,
                read_only_registration: false,
            }],
            Reservations {
                sender,
                wake: Arc::new(writer),
            },
        )
        .unwrap();

        let mut quotas = StagingQuotas::default();
        let next_req = std::cell::Cell::new(1u64);
        let ledger_staging = std::cell::Cell::new(0u64);
        let mut submit = |_gpu: [u8; 16], _total: u64, bytes: u64, _expect_reply: bool| {
            let id = next_req.get();
            next_req.set(id + 1);
            ledger_staging.set(bytes);
            Ok::<u64, ()>(id)
        };

        let hold = contexts.hold(DeviceId(0)).unwrap();
        let reserve_hold = hold.clone();
        let chunk_bytes = 64 << 20;
        let reserve_thread =
            std::thread::spawn(move || reserve_hold.reserve_staging(chunk_bytes).unwrap());

        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("expected ReserveStaging RPC")
        {
            Reservation::ReserveStaging {
                gpu,
                total,
                bytes,
                response,
            } => {
                assert_eq!((gpu, bytes), (gpu0, chunk_bytes));
                quotas
                    .reserve(gpu, total, bytes, response, &mut submit)
                    .unwrap();
                assert_eq!(ledger_staging.get(), chunk_bytes);
                quotas.on_reply(1, Ok(()), &mut submit).unwrap();
            }
            _ => panic!("expected ReserveStaging"),
        }
        let reserved = reserve_thread.join().unwrap();

        // Arm an explicit context release while the chunk holds `Hold`; it must wait until the
        // chunk drops.
        contexts.request_release(DeviceId(0));

        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let on_drop_events = Arc::clone(&events);
        let (fd, _) =
            crate::memory::shared_memory("test-chunk-backing", 4096, None, false).unwrap();
        let mapping = Mapping::created(
            LinkEnd::Host,
            4096,
            fd,
            None,
            Arc::new(move |_| {
                ::service::lock(&on_drop_events).push("mapping_forget");
            }),
        );
        let backing = ChunkBacking {
            mapping: Arc::new(mapping),
            _reserved: Some(reserved),
            _hold: Some(hold),
        };

        // Dropping `ChunkBacking` must fire `mapping_forget` synchronously first, then enqueue
        // `ReleaseStaging` on `hlse-transfer-release` returning the ledger to exact 0.
        drop(backing);
        assert_eq!(
            ::service::lock(&events).as_slice(),
            &["mapping_forget"],
            "Mapping::on_drop must run synchronously before ReleaseStaging settles"
        );

        match receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("expected ReleaseStaging after ChunkBacking drop")
        {
            Reservation::ReleaseStaging { gpu, total, bytes } => {
                assert_eq!((gpu, bytes), (gpu0, chunk_bytes));
                quotas.release(gpu, total, bytes, &mut submit).unwrap();
                assert_eq!(
                    ledger_staging.get(),
                    0,
                    "StorageTag::Staging ledger must settle back to 0"
                );
            }
            other => {
                let tag = match other {
                    Reservation::Quota { item, .. } => Some(item),
                    Reservation::WindowEnd { tag, .. } => Some(tag),
                    _ => None,
                };
                panic!(
                    "expected ReleaseStaging before any other release RPC (saw tag={tag:?}, expected {:?})",
                    StorageTag::Staging
                );
            }
        }

        drop(contexts);
    }

    #[test]
    fn staging_streams_release_device_advances_generation_and_clear_marks_clearing() {
        let pool = StagingStreams::default();
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        assert_eq!(
            ::service::lock(&pool.state)
                .reclaim_gen
                .get(&dev0)
                .copied()
                .unwrap_or(0),
            0
        );
        pool.release_device(dev0);
        {
            let state = ::service::lock(&pool.state);
            assert_eq!(state.reclaim_gen.get(&dev0).copied(), Some(1));
            assert_eq!(state.reclaim_gen.get(&dev1).copied().unwrap_or(0), 0);
            assert!(!state.clearing);
        }
        pool.clear();
        assert!(::service::lock(&pool.state).clearing);
    }
}
