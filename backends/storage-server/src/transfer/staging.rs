//! The staging of each peer: bounce buffers through which another host's Transfer Server reads
//! and writes the ranges this host exposes to it, so that its operations reach its own staging
//! alone, never live storage, and so that no exposure registers anything with an agent.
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
//! - **Landing.** A written exposure whose peer ended it after its task completed has its places
//!   copied into its ranges before its end is reported, so the bytes reach live storage only
//!   through this process's own copy, within the ranges the server checked, and never after the
//!   exposure ended.
//! - **Release.** A place returns to its staging when its exposure ends. A peer's staging grows
//!   by whole chunks as its live exposures need, bounded by `peer_staging_bytes` when configured
//!   unless one exposure needs more, and ends when its connection ends and no exposure holds it: its registrations are undone, then
//!   its storage released.
//!
//! The bytes a place holds before a copy into it are whatever the staging held: a peer reads
//! only the places of its own exposures, so it reads nothing of another peer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ::storage::protocol::LinkEnd;
use hlse::kv::Transport;
use platform::{CopyBatch, DeviceId, DeviceRange, Event, Lease, Recording, Stream};

use super::contexts::{Hold, StagingReservation};
use super::storage::Mapping;
use super::transport::RegionHandle;

/// The alignment of a place in its chunk: a page, so that no two places share one.
const ALIGNMENT: u64 = 4096;

/// What a staging's new chunk is made of: the end it lies at, the GPU of device storage with
/// every GPU that can address it and the hold on it, and how this process makes storage there.
pub(super) struct Origin {
    pub(super) end: LinkEnd,
    pub(super) device: Option<(DeviceId, Vec<DeviceId>, Hold)>,
    pub(super) on_drop: Arc<dyn Fn(u64) + Send + Sync>,
}

/// The staging of one peer connection on one end, for one transport.
pub(super) struct Staging {
    transport: Transport,
    origin: Origin,
    state: Mutex<Vec<Chunk>>,
}

/// One chunk of a staging: storage this process created, registered with the agent of the
/// staging's transport, and the free byte ranges of it, in the order of their offsets.
struct Chunk {
    storage: Arc<Storage>,
    free: Vec<(u64, u64)>,
}

/// A chunk's storage. Fields drop in order: the mapping first, whose last reference undoes its
/// registration and unmaps it, then the reservation of device storage in the GPU's quotas, which
/// ends once the storage is free, then the hold on its GPU, which keeps the GPU's session, in
/// which the device storage is mapped and registered, open until then.
struct Storage {
    mapping: Arc<Mapping>,
    _reserved: Option<StagingReservation>,
    _hold: Option<Hold>,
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

/// A place of an exposure in its peer's staging. Dropping it returns its bytes to the staging.
pub(super) struct Place {
    staging: Arc<Staging>,
    storage: Arc<Storage>,
    offset: u64,
    bytes: u64,
    /// Set by [`release_places`] when its bytes were already returned under a batched staging lock.
    released: bool,
}

impl Place {
    /// The registration a peer's operations name the place by: its storage's, from the place's
    /// first byte, as many bytes as the place.
    pub(super) fn region(&self) -> RegionHandle {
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
        self.storage.mapping.host_ptr(self.offset, bytes, write)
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

/// Returns every place already carved in a failing `place_many` batch back to its chunk's free
/// list while holding `Staging::state`.
fn rollback_allocated(chunks: &mut [Chunk], allocated: Vec<(Arc<Storage>, u64, u64)>) {
    for (storage, offset, prev_bytes) in allocated {
        let prev_wanted = prev_bytes.next_multiple_of(ALIGNMENT);
        if let Some(chunk) = chunks
            .iter_mut()
            .find(|chunk| Arc::ptr_eq(&chunk.storage, &storage))
        {
            give(&mut chunk.free, offset, prev_wanted);
        }
    }
}

/// Returns every place in `places` to its owning [`Staging`], taking each staging's lock once
/// across all places that belong to it rather than once per place.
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
    for indices in by_staging.into_values() {
        let staging = Arc::clone(&places[indices[0]].staging);
        let mut chunks = ::service::lock(&staging.state);
        for index in indices {
            let place = &mut places[index];
            if place.released {
                continue;
            }
            let wanted = place.bytes.next_multiple_of(ALIGNMENT);
            if let Some(chunk) = chunks
                .iter_mut()
                .find(|chunk| Arc::ptr_eq(&chunk.storage, &place.storage))
            {
                give(&mut chunk.free, place.offset, wanted);
            }
            place.released = true;
        }
    }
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
    /// batch so nothing leaks in the staging.
    pub(super) fn place_many(
        self: &Arc<Self>,
        sizes: &[u64],
        mut register: impl FnMut(Transport, &Mapping, Option<&Hold>) -> Result<RegionHandle, String>,
    ) -> Result<Vec<Place>, String> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let mut allocated: Vec<(Arc<Storage>, u64, u64)> = Vec::with_capacity(sizes.len());
        let mut chunks = ::service::lock(&self.state);
        for (idx, &bytes) in sizes.iter().enumerate() {
            let wanted = bytes.next_multiple_of(ALIGNMENT);
            let found = chunks.iter_mut().find_map(|chunk| {
                let offset = take(&mut chunk.free, wanted)?;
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
                        .map(|b| b.next_multiple_of(ALIGNMENT))
                        .fold(0u64, u64::saturating_add);
                    drop(chunks);
                    let created = match self.create(remaining.max(wanted), &mut register) {
                        Ok(storage) => Arc::new(storage),
                        Err(error) => {
                            let mut chunks = ::service::lock(&self.state);
                            rollback_allocated(&mut chunks, allocated);
                            return Err(error);
                        }
                    };
                    let mut free = vec![(0, created.mapping.bytes())];
                    let Some(offset) = take(&mut free, wanted) else {
                        {
                            let mut chunks = ::service::lock(&self.state);
                            rollback_allocated(&mut chunks, allocated);
                        }
                        // Drop `created` outside `self.state` so `StagingReservation::drop` never
                        // flushes deferred driver work while holding the chunk table lock.
                        drop(created);
                        return Err("a new staging chunk holds no place".into());
                    };
                    chunks = ::service::lock(&self.state);
                    chunks.push(Chunk {
                        storage: Arc::clone(&created),
                        free,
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
            staging: Arc::clone(self),
            storage: Arc::clone(storage),
            offset,
            bytes,
            released: false,
        }
    }

    /// Returns a place's bytes to its chunk, merged with the free ranges beside them.
    fn give_back(&self, storage: &Arc<Storage>, offset: u64, bytes: u64) {
        let wanted = bytes.next_multiple_of(ALIGNMENT);
        let mut chunks = ::service::lock(&self.state);
        if let Some(chunk) = chunks
            .iter_mut()
            .find(|chunk| Arc::ptr_eq(&chunk.storage, storage))
        {
            give(&mut chunk.free, offset, wanted);
        }
    }

    /// Creates `bytes` of writable storage at the staging's end and registers it with its
    /// transport via `register`.
    fn create(
        &self,
        bytes: u64,
        register: impl FnOnce(Transport, &Mapping, Option<&Hold>) -> Result<RegionHandle, String>,
    ) -> Result<Storage, String> {
        let Origin {
            end,
            device,
            on_drop,
        } = &self.origin;
        let (mapping, reserved, hold) = match device {
            Some((device, readers, hold)) => {
                // Device storage counts in the GPU's quotas at its whole size, reserved before
                // it is created.
                let granularity = platform::PhysicalAllocation::granularity(*device)
                    .map_err(|error| format!("the device storage granularity: {error}"))?;
                let bytes = bytes.next_multiple_of(granularity as u64);
                let reserved = hold.reserve_staging(bytes)?;
                // A staging is copied and registered by this process alone and never exposed by
                // a fabric handle: its creating handle goes, and this process's import of the
                // descriptor keeps the storage.
                let (descriptor, bytes, _) = super::device_storage(*device, bytes)?;
                let mapping = Mapping::created(
                    end.clone(),
                    bytes,
                    descriptor,
                    Some((*device, readers.clone())),
                    Arc::clone(on_drop),
                );
                (mapping, Some(reserved), Some(hold.clone()))
            }
            None => {
                let (descriptor, bytes) =
                    crate::memory::shared_memory("hlse-staging", bytes, None, false)
                        .map_err(|error| format!("creating host storage for a staging: {error}"))?;
                let mapping =
                    Mapping::created(end.clone(), bytes, descriptor, None, Arc::clone(on_drop));
                (mapping, None, None)
            }
        };
        let region = register(self.transport, &mapping, hold.as_ref())?;
        let reach = match &hold {
            Some(hold) => Reach::Device(hold.session()?.device_range(&mapping)?),
            None => {
                // Fault and cache the host mapping before the staging chunk is published.
                let _ = mapping.host_address()?;
                Reach::Host
            }
        };
        tracing::info!(
            ?end,
            bytes = mapping.bytes(),
            transport = ?self.transport,
            "registered a peer's staging"
        );
        Ok(Storage {
            mapping: Arc::new(mapping),
            _reserved: reserved,
            _hold: hold,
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

/// Which way a copy between ranges and their places goes.
#[derive(Clone, Copy)]
pub(super) enum Way {
    /// From each range into its place: a READ's exposure, before it is reported.
    Place,
    /// From each place into its range: a written exposure's landing.
    Land,
}

/// One range of an allocation an exposure names: the allocation, the hold on its GPU for
/// device storage, and the range's first byte in it.
pub(super) struct Range<'a> {
    pub(super) mapped: &'a Mapping,
    pub(super) hold: Option<&'a Hold>,
    pub(super) offset: u64,
}

struct DeviceStagingStream {
    device: DeviceId,
    stream: Stream,
    batch: CopyBatch,
    /// Destination ranges staged in `batch` during [`Way::Land`] to detect overlapping writes.
    land_dsts: Vec<(u64, u64)>,
}

impl DeviceStagingStream {
    fn flush(&mut self, issued: &mut Vec<Event<Recording>>) -> Result<(), String> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let batch = std::mem::replace(&mut self.batch, CopyBatch::new());
        self.land_dsts.clear();
        let submitted = batch
            .submit(&self.stream)
            .map_err(|error| format!("submitting a staging copy batch: {error}"))?;
        issued.push(submitted);
        Ok(())
    }
}

/// Copies each range of `ranges` into its place of `places` or out of it, as `way` says, and
/// returns once every copy completed: device ranges batched onto one stream per GPU via
/// [`CopyBatch`], host ranges by the CPU. Each range and its place lie at the same end, and the
/// place holds the range's bytes.
pub(super) fn copy(ranges: &[Range<'_>], places: &[Place], way: Way) -> Result<(), String> {
    let mut streams: Vec<DeviceStagingStream> = Vec::new();
    let mut issued: Vec<Event<Recording>> = Vec::new();
    let copied = issue(ranges, places, way, &mut streams, &mut issued);

    // Every copy issued completes before this returns, whether or not an earlier copy or stream
    // synchronization failed: `ranges` are borrowed for this call alone, so no stream may remain
    // active after returning.
    let mut sync_error = None;
    for entry in &streams {
        if let Err(error) = entry.stream.synchronize()
            && sync_error.is_none()
        {
            sync_error = Some(format!(
                "waiting for a staging copy on {}: {error}",
                entry.device
            ));
        }
    }
    drop(issued);
    if let Some(error) = sync_error {
        return Err(error);
    }
    copied
}

/// Issues the copies [`copy`] makes, caching per-allocation [`DeviceRange`] lookups and batching
/// device copies per GPU into [`CopyBatch`] submissions whose events live in `issued`.
fn issue(
    ranges: &[Range<'_>],
    places: &[Place],
    way: Way,
    streams: &mut Vec<DeviceStagingStream>,
    issued: &mut Vec<Event<Recording>>,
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
                        let resolved = hold.session()?.device_range(range.mapped)?;
                        range_cache.insert((device, range.mapped.id()), resolved);
                        resolved
                    }
                };
                let span = base
                    .slice(offset, bytes)
                    .map_err(|error| format!("a staged range: {error}"))?;
                // SAFETY: the range is a slice of the allocation's mapping in the GPU's session,
                // which `hold` keeps open; the caller keeps the allocation for the call, and
                // `copy` waits for every copy it issued before it returns.
                let ranged = unsafe { Lease::new(Arc::clone(&range_owner), span) };
                let placed = place.lease(bytes)?;
                let (destination, source) = match way {
                    Way::Place => (placed, ranged),
                    Way::Land => (ranged, placed),
                };
                let entry = match streams.iter().position(|entry| entry.device == device) {
                    Some(index) => &mut streams[index],
                    None => {
                        let stream = Stream::transient(device).map_err(|error| {
                            format!("creating a stream for a staging copy on {device}: {error}")
                        })?;
                        streams.push(DeviceStagingStream {
                            device,
                            stream,
                            batch: CopyBatch::new(),
                            land_dsts: Vec::new(),
                        });
                        let last = streams.len() - 1;
                        &mut streams[last]
                    }
                };
                // Flush on `Way::Land` if a peer exposed overlapping destination ranges;
                // `CopyBatch::submit` chunks hardware submissions internally.
                let dst_interval = (
                    destination.address(),
                    destination.address().saturating_add(destination.bytes()),
                );
                if matches!(way, Way::Land)
                    && entry
                        .land_dsts
                        .iter()
                        .any(|&(start, end)| dst_interval.0 < end && start < dst_interval.1)
                {
                    entry.flush(issued)?;
                }
                entry
                    .batch
                    .push(destination, source)
                    .map_err(|error| format!("staging a copy into batch: {error}"))?;
                if matches!(way, Way::Land) {
                    entry.land_dsts.push(dst_interval);
                }
            }
            None => {
                let (destination, source) = match way {
                    Way::Place => (
                        place.host_ptr(place.bytes, true)?,
                        range.mapped.host_ptr(range.offset, place.bytes, false)? as *const u8,
                    ),
                    Way::Land => (
                        range.mapped.host_ptr(range.offset, place.bytes, true)?,
                        place.host_ptr(place.bytes, false)? as *const u8,
                    ),
                };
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
    fn place_many_and_release_places_coalesce_free_list_and_roll_back_on_error() {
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

        // Allocate 64 page-aligned places in a single lock, verify disjointness and contiguity.
        let sizes = vec![4096_u64; 64];
        let places = staging.place_many(&sizes, dummy_reg).unwrap();
        assert_eq!(places.len(), 64);
        for (i, place) in places.iter().enumerate() {
            assert_eq!(place.offset, i as u64 * ALIGNMENT);
            assert_eq!(place.bytes, 4096);
        }
        let (chunk_bytes, free_after_alloc) = {
            let state = ::service::lock(&staging.state);
            (state[0].storage.mapping.bytes(), state[0].free.clone())
        };
        let expected_free = if chunk_bytes > 64 * ALIGNMENT {
            vec![(64 * ALIGNMENT, chunk_bytes - 64 * ALIGNMENT)]
        } else {
            Vec::new()
        };
        assert_eq!(free_after_alloc, expected_free);

        // Batch release returns all 64 places in one lock, coalescing back to the whole chunk.
        release_places(places);
        let free_after_release = ::service::lock(&staging.state)[0].free.clone();
        assert_eq!(free_after_release, vec![(0, chunk_bytes)]);

        // A failing registration when a second chunk is needed rolls back earlier batch places.
        let fail_on_new_chunk = |_: Transport, _: &Mapping, _: Option<&Hold>| {
            Err("simulated registration failure".to_owned())
        };
        let err = staging
            .place_many(&[4096, chunk_bytes + 4096], fail_on_new_chunk)
            .err()
            .unwrap();
        assert!(err.contains("simulated registration failure"), "{err}");
        assert_eq!(
            ::service::lock(&staging.state)[0].free,
            vec![(0, chunk_bytes)],
            "first place in failed batch must be rolled back"
        );
    }

    /// Reproduces `Staging::place_many` holding `self.state` across chunk creation/registration:
    /// while Helper 1 is blocked inside `create`/`register`, Helper 2 returning a place to an
    /// existing chunk (`release_places` / `give_back`) must proceed immediately without blocking.
    #[test]
    fn place_many_does_not_hold_state_lock_across_chunk_creation() {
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
        let held_places = staging.place_many(&[4096], dummy_reg).unwrap();
        let chunk0_bytes = ::service::lock(&staging.state)[0].storage.mapping.bytes();

        // Helper 1 requests a place larger than chunk 0 so it must create a new chunk. It pauses
        // inside `register` until released by the main test thread.
        let (in_create_tx, in_create_rx) = std::sync::mpsc::sync_channel(1);
        let (unblock_tx, unblock_rx) = std::sync::mpsc::sync_channel(1);
        let staging_bg = Arc::clone(&staging);
        let creator = std::thread::spawn(move || {
            staging_bg.place_many(&[chunk0_bytes + 4096], move |_, mapping, _| {
                in_create_tx.send(()).unwrap();
                unblock_rx.recv().unwrap();
                Ok(RegionHandle::Mooncake(mapping.host_address()?))
            })
        });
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
    }
}
