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
//!   by whole chunks as its live exposures need, which the server bounds to
//!   [`STAGING_BYTES`](::storage::protocol::STAGING_BYTES) unless one exposure needs more, and
//!   ends when its connection ends and no exposure holds it: its registrations are undone, then
//!   its storage released.
//!
//! The bytes a place holds before a copy into it are whatever the staging held: a peer reads
//! only the places of its own exposures, so it reads nothing of another peer.

use std::sync::{Arc, Mutex};

use ::storage::protocol::LinkEnd;
use hlse::kv::Transport;
use platform::{DeviceId, DeviceRange, Event, Lease, Recording, Stream};

use super::contexts::{Hold, StagingReservation};
use super::storage::Mapping;
use super::transport::RegionHandle;

/// The least bytes of one chunk of a staging: a quarter of the bytes a peer's live exposures
/// take at most on one host, so that a staging of a peer at that bound holds four chunks and a
/// handoff of tens of megabytes fits a chunk.
const CHUNK_BYTES: u64 = ::storage::protocol::STAGING_BYTES / 4;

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
        self.staging
            .give_back(&self.storage, self.offset, self.bytes);
    }
}

impl Staging {
    pub(super) fn new(transport: Transport, origin: Origin) -> Self {
        Self {
            transport,
            origin,
            state: Mutex::new(Vec::new()),
        }
    }

    /// A place of `bytes` in this staging, in a chunk with room for it, or in a new chunk of at
    /// least [`CHUNK_BYTES`] this process creates and registers with its transport via `register`.
    pub(super) fn place(
        self: &Arc<Self>,
        bytes: u64,
        register: impl FnOnce(Transport, &Mapping, Option<&Hold>) -> Result<RegionHandle, String>,
    ) -> Result<Place, String> {
        let wanted = bytes.next_multiple_of(ALIGNMENT);
        let mut chunks = ::service::lock(&self.state);
        for chunk in chunks.iter_mut() {
            if let Some(offset) = take(&mut chunk.free, wanted) {
                return Ok(self.made(&chunk.storage, offset, bytes));
            }
        }
        // Made under the lock: placing in this staging waits for the chunk, which the next
        // places of the peer's exposures take too.
        let storage = Arc::new(self.create(wanted.max(CHUNK_BYTES), register)?);
        let mut free = vec![(0, storage.mapping.bytes())];
        let offset = take(&mut free, wanted).ok_or("a new staging chunk holds no place")?;
        chunks.push(Chunk {
            storage: Arc::clone(&storage),
            free,
        });
        Ok(self.made(&storage, offset, bytes))
    }

    fn made(self: &Arc<Self>, storage: &Arc<Storage>, offset: u64, bytes: u64) -> Place {
        Place {
            staging: Arc::clone(self),
            storage: Arc::clone(storage),
            offset,
            bytes,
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

/// Copies each range of `ranges` into its place of `places` or out of it, as `way` says, and
/// returns once every copy completed: device ranges on a stream of their GPU, host ranges by the
/// CPU. Each range and its place lie at the same end, and the place holds the range's bytes.
pub(super) fn copy(ranges: &[Range<'_>], places: &[Place], way: Way) -> Result<(), String> {
    let mut streams: Vec<(DeviceId, Stream)> = Vec::new();
    let mut issued: Vec<Event<Recording>> = Vec::new();
    let copied = issue(ranges, places, way, &mut streams, &mut issued);

    // Every copy issued completes before this returns, whether or not an earlier copy or stream
    // synchronization failed: `ranges` are borrowed for this call alone, so no stream may remain
    // active after returning.
    let mut sync_error = None;
    for (device, stream) in &streams {
        if let Err(error) = stream.synchronize()
            && sync_error.is_none()
        {
            sync_error = Some(format!("waiting for a staging copy on {device}: {error}"));
        }
    }
    drop(issued);
    if let Some(error) = sync_error {
        return Err(error);
    }
    copied
}

/// Issues the copies [`copy`] makes, the device ones on `streams` (one per GPU), with what they
/// hold in `issued`.
fn issue(
    ranges: &[Range<'_>],
    places: &[Place],
    way: Way,
    streams: &mut Vec<(DeviceId, Stream)>,
    issued: &mut Vec<Event<Recording>>,
) -> Result<(), String> {
    for (range, place) in ranges.iter().zip(places) {
        let bytes =
            usize::try_from(place.bytes).map_err(|_| "a range exceeds the address space")?;
        match range.hold {
            Some(hold) => {
                let device = range.mapped.device()?;
                let offset =
                    usize::try_from(range.offset).map_err(|_| "a range past the address space")?;
                let span = hold
                    .session()?
                    .device_range(range.mapped)?
                    .slice(offset, bytes)
                    .map_err(|error| format!("a staged range: {error}"))?;
                // SAFETY: the range is a slice of the allocation's mapping in the GPU's session,
                // which `hold` keeps open; the caller keeps the allocation for the call, and
                // `copy` waits for every copy it issued before it returns.
                let ranged = unsafe { Lease::new(Arc::new(()), span) };
                let placed = place.lease(bytes)?;
                let (destination, source) = match way {
                    Way::Place => (placed, ranged),
                    Way::Land => (ranged, placed),
                };
                let stream = match streams.iter().position(|(of, _)| *of == device) {
                    Some(index) => &streams[index].1,
                    None => {
                        let stream = Stream::transient(device).map_err(|error| {
                            format!("creating a stream for a staging copy on {device}: {error}")
                        })?;
                        streams.push((device, stream));
                        &streams[streams.len() - 1].1
                    }
                };
                // No peer operation reaches the place meanwhile: a READ's place is reported only
                // after this copy, and a landing follows the peer's end of its operations.
                let submitted = platform::copy(&destination, &source, stream)
                    .map_err(|error| format!("submitting a staging copy: {error}"))?;
                issued.push(submitted);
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{give, take};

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
}
