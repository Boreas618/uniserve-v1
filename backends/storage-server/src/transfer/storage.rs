//! The storage the Transfer Server copies between, mapped into its process.
//!
//! The server gives each allocation once, with its descriptor
//! ([`Event::Allocation`](::storage::protocol::Event::Allocation)), and keeps
//! it given until it takes the allocation back. What the Transfer Server
//! maps of it depends on what reaches it:
//!
//! | Allocation | Mapping | For | Lives |
//! | --- | --- | --- | --- |
//! | host storage, a host region's part | the memfd mapped into the process | the CPU's copies | until the server takes it back and no copy holds it |
//! | the same | that mapping registered with this process's NIXL agent | this host's READs from another host into it and WRITEs from it into another host | the same |
//! | device storage | its CUDA VMM allocation imported on its GPU, every GPU that can address it granted access | copy engines | while the GPU's context is held ([`super::contexts`]) |
//! | the same | that mapping registered with the NIXL agent | this host's READs and WRITEs, as above | the same |
//! | a byte range of either, an exposure to another host names | a place of that range's bytes in the staging of the exposure's peer: storage of the range's end this process created and registered ([`super::staging`]), which the range is copied into for a READ and out of for a landed WRITE | another host's READs and WRITEs, which reach the place alone | the place and its chunk until the server ends every exposure holding a place in that chunk ([`super::network::Exposure`]) |
//! | host storage, a host region's part | a mapping of the GPU's own, registered in its context (for reads alone where the device supports it) | the GPU's copy engines | the same |
//! | another host's device allocation | its fabric handle imported on the GPU that runs the copy | copy engines | the task |
//!
//! What lives in a GPU's context belongs to that GPU's session, so that the
//! context is released once no work needs it; a session drops what it made
//! for an allocation once the allocation is taken back and no copy holds it
//! ([`Mapping`]'s drop). Only successful mappings and registrations are cached;
//! transient failures (such as temporary OOM or registration pressure) are
//! retried by subsequent tasks rather than permanently poisoning the entry.
//! Read-only content (a storage of read-only tensors) is mapped read-only,
//! a guard beside the server's check that no copy writes it. Another host
//! reaches only its own staging, never an allocation the server gave: the
//! registrations this host's own copies use are none of an exposure's, and a
//! range reaches the staging only through this process's copies of it.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ::storage::protocol::LinkEnd;
use hlse::kv::Transport;
use platform::{Background, DeviceId, PeerMapping, Protection, ShareableHandle};

use super::TryOnce;
use super::devices::Gpus;
use super::transport::{RegionHandle, RegisteredRange};

/// The id of the next allocation given, by which sessions keep what they
/// made for it.
static IDS: AtomicU64 = AtomicU64::new(1);

/// Returns the host OS page size in bytes (`sysconf(_SC_PAGESIZE)`).
pub(super) fn os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size)
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(4096)
}

/// Greatest common divisor for alignment calculations.
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

/// Least common multiple of two positive alignments, saturating cleanly on overflow.
pub(super) fn lcm_usize(a: usize, b: usize) -> usize {
    let a = a.max(1);
    let b = b.max(1);
    let g = gcd_usize(a, b).max(1);
    (a / g).saturating_mul(b).max(1)
}

/// Alignment floor in bytes for registering subranges of `descriptor`: the maximum of the host OS
/// page size and the backing `memfd` block size (`fstat.st_blksize`, which reflects hugetlb page
/// size when huge pages back the descriptor).
fn descriptor_page_size(descriptor: &OwnedFd) -> usize {
    let os_page = os_page_size();
    let blk = rustix::fs::fstat(descriptor)
        .ok()
        .and_then(|stat| usize::try_from(stat.st_blksize).ok())
        .filter(|&n| n > 0)
        .unwrap_or(os_page);
    os_page.max(blk)
}

/// Hardware segment granularity in bytes for incremental host RDMA registration when no GPU
/// context owns the registration: the first visible GPU's CUDA VMM granularity when any GPU is
/// present, else the kernel's transparent hugepage PMD size if reported, else `page_size`.
fn rdma_host_granularity(gpus: &Gpus, page_size: usize) -> usize {
    if let Some(gpu) = gpus.iter().next()
        && let Ok(gran) = platform::HandleType::Descriptor.granularity(gpu.device)
        && gran > 0
    {
        return lcm_usize(gran, page_size);
    }
    if let Ok(text) = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
        && let Ok(pmd) = text.trim().parse::<usize>()
        && pmd > 0
    {
        return lcm_usize(pmd, page_size);
    }
    page_size
}

/// Maps a host `memfd` once (`MAP_SHARED`, touching zero sparse pages) and lazily registers only
/// the fixed-stride segments actually reached by transfers.
///
/// Field drop order is load-bearing: `segments` drop (unregistering with CUDA) before `map`
/// unmaps the virtual address range.
pub(super) struct SegmentedHostRange<R> {
    segments: Mutex<HashMap<usize, Arc<TryOnce<R>>>>,
    segment_bytes: usize,
    length: usize,
    map: Arc<HostMap>,
}

impl<R> SegmentedHostRange<R> {
    pub(super) fn new(map: HostMap, length: usize, segment_bytes: usize) -> Result<Self, String> {
        if length == 0 {
            return Err("host storage cannot be empty".into());
        }
        if segment_bytes == 0 {
            return Err("host segment granularity must be positive".into());
        }
        if map.bytes() < length {
            return Err(format!(
                "host mapping of {} bytes cannot cover {length} bytes",
                map.bytes()
            ));
        }
        Ok(Self {
            segments: Mutex::new(HashMap::new()),
            segment_bytes,
            length,
            map: Arc::new(map),
        })
    }

    /// Shared handle to the backing [`HostMap`], passed to deferred host registrations so the
    /// virtual address range stays mapped until every deferred unregistration completes.
    pub(super) fn mapping(&self) -> Arc<HostMap> {
        Arc::clone(&self.map)
    }

    /// Byte bounds `(seg_start, seg_len)` of `seg_idx` within `[0, self.length)`.
    pub(super) fn segment_bounds(&self, seg_idx: usize) -> Result<(usize, usize), String> {
        let seg_start = seg_idx
            .checked_mul(self.segment_bytes)
            .ok_or_else(|| "a host segment index overflows the address space".to_owned())?;
        if seg_start >= self.length {
            return Err(format!(
                "host segment {seg_idx} starts at {seg_start}, past {} mapped bytes",
                self.length
            ));
        }
        let seg_len = self.segment_bytes.min(self.length - seg_start);
        Ok((seg_start, seg_len))
    }

    /// Ensures segment `seg_idx` is registered via `register(ptr, seg_len)` and extracts `V` from
    /// the live registration, returning `(value, seg_start)`.
    ///
    /// Slow registration runs outside `self.segments`'s lock; transient errors are never cached.
    pub(super) fn ensure_segment<V>(
        &self,
        seg_idx: usize,
        register: impl FnOnce(*mut u8, usize) -> Result<R, String>,
        extract: impl FnOnce(&R) -> V,
    ) -> Result<(V, u64), String> {
        let (seg_start, seg_len) = self.segment_bounds(seg_idx)?;
        let slot = {
            let mut segments = ::service::lock(&self.segments);
            Arc::clone(segments.entry(seg_idx).or_default())
        };
        let ptr = self.map.ptr_at(seg_start, seg_len)?;
        let registered = slot.get_or_try_init(|| register(ptr, seg_len))?;
        Ok((extract(registered), seg_start as u64))
    }

    /// Non-blocking sibling of [`Self::ensure_segment`]: returns `Ok(None)` immediately when
    /// another thread is currently registering `seg_idx`.
    pub(super) fn try_ensure_segment<V>(
        &self,
        seg_idx: usize,
        register: impl FnOnce(*mut u8, usize) -> Result<R, String>,
        extract: impl FnOnce(&R) -> V,
    ) -> Result<Option<(V, u64)>, String> {
        let (seg_start, seg_len) = self.segment_bounds(seg_idx)?;
        let slot = {
            let mut segments = ::service::lock(&self.segments);
            Arc::clone(segments.entry(seg_idx).or_default())
        };
        let ptr = self.map.ptr_at(seg_start, seg_len)?;
        let Some(registered) = slot.try_get_or_try_init(|| register(ptr, seg_len))? else {
            return Ok(None);
        };
        Ok(Some((extract(registered), seg_start as u64)))
    }
}

type RemoteSegmentMap = HashMap<(Transport, usize), Arc<TryOnce<RegisteredRange>>>;

/// One allocation the server gave.
pub(super) struct Mapping {
    id: u64,
    end: LinkEnd,
    bytes: u64,
    writable: bool,
    /// Backing alignment floor in bytes for host allocations (`max(os_page, st_blksize)`).
    host_page_size: usize,
    /// Fixed-stride segment size in bytes for incremental host RDMA registrations.
    host_rdma_segment_bytes: usize,
    /// For a device allocation: its GPU, as this process numbers it, and
    /// every GPU that can address it; `None` when this process does not
    /// see the GPU.
    device: Option<(DeviceId, Vec<DeviceId>)>,
    /// Drops what live GPU sessions made for this allocation once no copy holds it.
    on_drop: Arc<dyn Fn(u64) + Send + Sync>,
    /// Whole-buffer RDMA registrations for compact non-sparse allocations (e.g. peer staging
    /// chunks). Declared before `host` so registrations deregister before unmapping.
    remote: Mutex<HashMap<Transport, Arc<TryOnce<RegisteredRange>>>>,
    /// Per-segment RDMA registrations for sparse host-region allocations, keyed by
    /// `(transport, seg_idx)`. Declared before `host` so registrations deregister before
    /// unmapping.
    remote_segments: Mutex<RemoteSegmentMap>,
    host: TryOnce<HostMap>,
    /// The host NUMA node a host allocation's first page lies on, found at
    /// its first use.
    node: TryOnce<u32>,
    /// The allocation's POSIX handle or memfd. Every mapping holds its own
    /// reference, so the descriptor only needs to outlive their creation.
    descriptor: OwnedFd,
    /// For an allocation of a storage the server numbers: this process's hold on the storage.
    /// Declared last, so it ends after the descriptor closed and the drop queued the sessions'
    /// teardown of their mappings ([`Held`]).
    _hold: Option<StorageHold>,
}

/// The storages the server numbers that this process still holds an allocation of, and how
/// many: a task that copies one holds its allocation after the server took it back, until its
/// copies end. A storage the server freed is reported released only once this process holds
/// nothing of it ([`super::TransferServer::release`]).
pub(super) struct Held {
    counts: Mutex<HashMap<u64, usize>>,
    /// The write end of the main thread's wake pipe: a release waits on the main thread for the
    /// last hold of its storages to end.
    wake: Arc<OwnedFd>,
}

impl Held {
    pub(super) fn new(wake: Arc<OwnedFd>) -> Arc<Self> {
        Arc::new(Self {
            counts: Mutex::new(HashMap::new()),
            wake,
        })
    }

    /// A hold on `storage` until the returned value drops.
    pub(super) fn hold(self: &Arc<Self>, storage: u64) -> StorageHold {
        *::service::lock(&self.counts).entry(storage).or_default() += 1;
        StorageHold {
            held: Arc::clone(self),
            storage,
        }
    }

    /// Whether this process holds an allocation of `storage`.
    pub(super) fn holds(&self, storage: u64) -> bool {
        ::service::lock(&self.counts).contains_key(&storage)
    }
}

/// A hold on one storage the server numbers ([`Held`]).
pub(super) struct StorageHold {
    held: Arc<Held>,
    storage: u64,
}

impl Drop for StorageHold {
    fn drop(&mut self) {
        {
            let mut counts = ::service::lock(&self.held.counts);
            if let Some(count) = counts.get_mut(&self.storage) {
                *count -= 1;
                if *count == 0 {
                    counts.remove(&self.storage);
                }
            }
        }
        // A full pipe already wakes the main thread.
        let _ = rustix::io::write(&*self.held.wake, b"x");
    }
}

impl Mapping {
    fn build(
        end: LinkEnd,
        (bytes, writable): (u64, bool),
        descriptor: OwnedFd,
        device: Option<(DeviceId, Vec<DeviceId>)>,
        gpus: Option<&Gpus>,
        on_drop: Arc<dyn Fn(u64) + Send + Sync>,
        hold: Option<StorageHold>,
    ) -> Self {
        let host_page_size = if end == LinkEnd::Host {
            descriptor_page_size(&descriptor)
        } else {
            os_page_size()
        };
        let host_rdma_segment_bytes = if end == LinkEnd::Host {
            gpus.map_or(host_page_size, |gpus| {
                rdma_host_granularity(gpus, host_page_size)
            })
        } else {
            host_page_size
        };
        Self {
            id: IDS.fetch_add(1, Ordering::Relaxed),
            end,
            bytes,
            writable,
            host_page_size,
            host_rdma_segment_bytes,
            device,
            on_drop,
            remote: Mutex::new(HashMap::new()),
            remote_segments: Mutex::new(HashMap::new()),
            host: TryOnce::new(),
            node: TryOnce::new(),
            descriptor,
            _hold: hold,
        }
    }

    pub(super) fn new(
        end: LinkEnd,
        bytes: u64,
        writable: bool,
        descriptor: OwnedFd,
        gpus: &Gpus,
        on_drop: Arc<dyn Fn(u64) + Send + Sync>,
        hold: Option<StorageHold>,
    ) -> Self {
        let device = match &end {
            LinkEnd::Device { gpu } => gpus
                .by_uuid(*gpu)
                .map(|found| (found.device, found.readers.clone())),
            LinkEnd::Host | LinkEnd::Remote { .. } => None,
        };
        Self::build(
            end,
            (bytes, writable),
            descriptor,
            device,
            Some(gpus),
            on_drop,
            hold,
        )
    }

    /// Writable storage this process created for itself, a peer's staging ([`super::staging`]):
    /// device storage on `device` (its GPU, as this process numbers it, and every GPU that can
    /// address it) when `end` names a GPU, host storage otherwise.
    pub(super) fn created(
        end: LinkEnd,
        bytes: u64,
        descriptor: OwnedFd,
        device: Option<(DeviceId, Vec<DeviceId>)>,
        on_drop: Arc<dyn Fn(u64) + Send + Sync>,
    ) -> Self {
        Self::build(end, (bytes, true), descriptor, device, None, on_drop, None)
    }

    pub(super) fn backing_page_size(&self) -> usize {
        self.host_page_size
    }

    pub(super) fn host_rdma_segment_bytes(&self) -> u64 {
        self.host_rdma_segment_bytes as u64
    }

    pub(super) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn link_end(&self) -> LinkEnd {
        self.end.clone()
    }

    pub(super) fn is_device(&self) -> bool {
        matches!(self.end, LinkEnd::Device { .. })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn writable(&self) -> bool {
        self.writable
    }

    /// Imports this device allocation onto `device` with access for every reader GPU.
    pub(super) fn import_device(
        &self,
        background: &Background,
        device: DeviceId,
    ) -> Result<PeerMapping, String> {
        let protection = if self.writable {
            Protection::ReadWrite
        } else {
            Protection::ReadOnly
        };
        PeerMapping::import_retained(
            background,
            device,
            &self.descriptor,
            self.length()?,
            self.readers(),
            protection,
        )
        .map_err(|error| format!("mapping a device allocation: {error}"))
    }

    /// Maps this host allocation into the process for a GPU's host-memory registration,
    /// returning the mapping together with its byte length.
    pub(super) fn map_host(&self) -> Result<(HostMap, usize), String> {
        let length = self.length()?;
        let map = HostMap::new(&self.descriptor, length, self.writable)
            .map_err(|error| format!("mapping host storage: {error}"))?;
        Ok((map, length))
    }

    /// The device this device allocation lies on; an error names a GPU this
    /// process does not see.
    pub(super) fn device(&self) -> Result<DeviceId, String> {
        match (&self.end, &self.device) {
            (_, Some((device, _))) => Ok(*device),
            (LinkEnd::Device { gpu }, None) => Err(format!(
                "GPU {} is not visible to the Transfer Server",
                platform::DeviceUuid(*gpu)
            )),
            (LinkEnd::Host, None) => Err("host storage lies on no GPU".into()),
            (LinkEnd::Remote { .. }, None) => {
                Err("another host's storage lies on no GPU here".into())
            }
        }
    }

    /// The GPUs whose copy engines can address this device allocation,
    /// its own first.
    pub(super) fn readers(&self) -> &[DeviceId] {
        self.device
            .as_ref()
            .map_or(&[], |(_, readers)| readers.as_slice())
    }

    /// Whether `reader`'s copy engines can address this device allocation.
    pub(super) fn readable_by(&self, reader: DeviceId) -> bool {
        self.readers().contains(&reader)
    }

    fn host_map(&self) -> Result<&HostMap, String> {
        self.host.get_or_try_init(|| {
            HostMap::new(&self.descriptor, self.length()?, self.writable)
                .map_err(|error| format!("mapping host storage: {error}"))
        })
    }

    /// The address of byte 0 of a host allocation in this process, for the CPU's copies and NIXL.
    pub(super) fn host_address(&self) -> Result<u64, String> {
        Ok(self.host_map()?.address())
    }

    /// Bounds- and permission-checked host pointer for `[offset, offset + bytes)` inside this host
    /// allocation, used before every CPU `ptr::copy` / `ptr::copy_nonoverlapping`.
    pub(super) fn host_ptr(&self, offset: u64, bytes: u64, write: bool) -> Result<*mut u8, String> {
        if write && !self.writable {
            return Err("refusing to write through a read-only host allocation".into());
        }
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "a host copy range overflows".to_owned())?;
        if end > self.bytes {
            return Err(format!(
                "a host copy range [{offset}, {end}) exceeds the allocation's {} bytes",
                self.bytes
            ));
        }
        let offset = usize::try_from(offset)
            .map_err(|_| "a host copy offset exceeds the address space".to_owned())?;
        let bytes = usize::try_from(bytes)
            .map_err(|_| "a host copy length exceeds the address space".to_owned())?;
        self.host_map()?.ptr_at(offset, bytes)
    }

    /// The host NUMA node a host allocation lies on: the node of its first
    /// page, as the kernel places it under the allocation's memory policy. The
    /// page is touched first, so a page no copy wrote yet is placed now.
    pub(super) fn numa_node(&self) -> Result<u32, String> {
        let address = self.host_address()?;
        let node = self.node.get_or_try_init(|| {
            let page = address as *mut std::ffi::c_void;
            // SAFETY: the mapping holds at least one readable byte at its
            // first address; reading it faults the page in.
            let _ = unsafe { std::ptr::read_volatile(page.cast::<u8>()) };
            let mut status: libc::c_int = 0;
            let pages = [page];
            // SAFETY: `move_pages` of this process (pid 0) with no target
            // nodes moves nothing and writes the node of each of the one
            // page into `status`.
            let queried = unsafe {
                libc::syscall(
                    libc::SYS_move_pages,
                    0,
                    1_u64,
                    pages.as_ptr(),
                    std::ptr::null::<libc::c_int>(),
                    &mut status,
                    0,
                )
            };
            if queried != 0 {
                return Err(format!(
                    "finding the NUMA node of host storage: {}",
                    io::Error::last_os_error()
                ));
            }
            u32::try_from(status).map_err(|_| {
                format!(
                    "finding the NUMA node of host storage: {}",
                    io::Error::from_raw_os_error(-status)
                )
            })
        })?;
        Ok(*node)
    }

    /// Registers this host allocation for `transport` on first use via `register` and returns its
    /// [`RegionHandle`], the local end of this host's own READs and WRITEs with another host. Host
    /// registrations take no CUDA context and live as long as the allocation; device allocations
    /// register in their GPU's session instead
    /// ([`Session::device_region`](super::contexts::Session::device_region)).
    ///
    /// `register` receives `(address, len, writable)` where `address..address + len` stays mapped
    /// (and writable when `writable` is true) until after the returned [`RegisteredRange`]
    /// drops (`Mapping` declares `remote` before `host`), and no Rust reference to those bytes
    /// exists.
    pub(super) fn host_region(
        &self,
        transport: Transport,
        register: impl FnOnce(u64, usize, bool) -> Result<RegisteredRange, String>,
    ) -> Result<RegionHandle, String> {
        if self.end != LinkEnd::Host {
            return Err("a device allocation registers in its GPU's session".into());
        }
        let slot = {
            let mut remote = ::service::lock(&self.remote);
            Arc::clone(remote.entry(transport).or_default())
        };
        let registration = slot.get_or_try_init(|| {
            let (address, len) = (self.host_address()?, self.length()?);
            register(address, len, self.writable)
        })?;
        Ok(registration.region())
    }

    /// Registers a single fixed-stride segment `seg_idx` of this host allocation for `transport`
    /// on first use via `register(address, len, writable)`, returning `(RegionHandle, seg_start)`.
    ///
    /// Sparse host-region `memfd`s span hundreds of GiB of virtual address range; registering one
    /// fixed-stride segment at a time prevents RDMA memory registration (`ibv_reg_mr`) from
    /// faulting and pinning the unfaulted sparse tail into physical RAM.
    pub(super) fn host_region_segment(
        &self,
        transport: Transport,
        seg_idx: usize,
        segment_bytes: usize,
        register: impl FnOnce(u64, usize, bool) -> Result<RegisteredRange, String>,
    ) -> Result<(RegionHandle, u64), String> {
        if self.end != LinkEnd::Host {
            return Err("a device allocation registers in its GPU's session".into());
        }
        if segment_bytes == 0 {
            return Err("host RDMA segment granularity must be positive".into());
        }
        let total = self.length()?;
        let seg_start = seg_idx
            .checked_mul(segment_bytes)
            .ok_or_else(|| "a host RDMA segment index overflows the address space".to_owned())?;
        if seg_start >= total {
            return Err(format!(
                "host RDMA segment {seg_idx} starts at {seg_start}, past {total} mapped bytes"
            ));
        }
        let seg_len = segment_bytes.min(total - seg_start);
        let slot = {
            let mut remote = ::service::lock(&self.remote_segments);
            Arc::clone(remote.entry((transport, seg_idx)).or_default())
        };
        let registration = slot.get_or_try_init(|| {
            let ptr = self.host_map()?.ptr_at(seg_start, seg_len)?;
            register(ptr as u64, seg_len, self.writable)
        })?;
        Ok((registration.region(), seg_start as u64))
    }

    pub(super) fn length(&self) -> Result<usize, String> {
        usize::try_from(self.bytes).map_err(|_| "the allocation exceeds the address space".into())
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // The server took the allocation back and no copy holds it: the
        // sessions drop its mappings and registrations, which hold its
        // physical storage.
        (self.on_drop)(self.id);
    }
}

/// A device allocation of another host of the NVLink fabric, imported on
/// the GPU that runs the copies of one task.
pub(super) struct Fabric {
    handle: [u8; 64],
    bytes: u64,
    device: DeviceId,
    mapping: TryOnce<PeerMapping>,
}

impl Fabric {
    pub(super) fn new(handle: [u8; 64], bytes: u64, device: DeviceId) -> Self {
        Self {
            handle,
            bytes,
            device,
            mapping: TryOnce::new(),
        }
    }

    /// Whether this handle has already been imported into `self.device` (lock-free fast path).
    pub(super) fn is_imported(&self) -> bool {
        self.mapping.get().is_some()
    }

    /// The allocation's range on the importing GPU, as its import states it.
    pub(super) fn range(&self, background: &Background) -> Result<platform::DeviceRange, String> {
        let mapping = self.mapping.get_or_try_init(|| {
            let bytes = usize::try_from(self.bytes)
                .map_err(|_| "the allocation exceeds the address space".to_owned())?;
            PeerMapping::import(
                background,
                self.device,
                &ShareableHandle::Fabric(self.handle),
                bytes,
            )
            .map_err(|error| format!("importing a fabric handle: {error}"))
        })?;
        Ok(platform::DeviceRange::from(mapping))
    }

    /// Non-blocking sibling of [`Self::range`]: returns `Ok(None)` when another copy thread is
    /// currently importing this fabric handle.
    pub(super) fn try_range(
        &self,
        background: &Background,
    ) -> Result<Option<platform::DeviceRange>, String> {
        let Some(mapping) = self.mapping.try_get_or_try_init(|| {
            let bytes = usize::try_from(self.bytes)
                .map_err(|_| "the allocation exceeds the address space".to_owned())?;
            PeerMapping::import(
                background,
                self.device,
                &ShareableHandle::Fabric(self.handle),
                bytes,
            )
            .map_err(|error| format!("importing a fabric handle: {error}"))
        })?
        else {
            return Ok(None);
        };
        Ok(Some(platform::DeviceRange::from(mapping)))
    }
}

/// A shared mapping of a whole memfd, unmapped on drop.
pub(super) struct HostMap {
    address: *mut c_void,
    bytes: usize,
}

// SAFETY: the mapping is plain shared memory; the struct only passes out
// its address, and copies through it are ordered by the copy threads' tasks.
unsafe impl Send for HostMap {}
// SAFETY: as for Send above; shared references only read the address.
unsafe impl Sync for HostMap {}

impl HostMap {
    /// Map the memfd `descriptor`, which holds at least `bytes`, for
    /// reading, and for writing when `writable`.
    ///
    /// The whole memfd is mapped: a host region's memfd may hold huge pages,
    /// whose size it is rounded up to, and a huge-page mapping is unmapped
    /// only whole.
    pub(super) fn new(descriptor: &OwnedFd, bytes: usize, writable: bool) -> io::Result<Self> {
        use rustix::mm::{MapFlags, ProtFlags, mmap};

        let size = usize::try_from(rustix::fs::fstat(descriptor)?.st_size)
            .map_err(|_| io::Error::other("a memfd's size is negative"))?;
        if size == 0 {
            return Err(io::Error::other("a host storage memfd cannot be empty"));
        }
        if size < bytes {
            return Err(io::Error::other(format!(
                "a memfd of {size} bytes holds no allocation of {bytes} bytes"
            )));
        }
        let bytes = size;
        let protection = if writable {
            ProtFlags::READ | ProtFlags::WRITE
        } else {
            ProtFlags::READ
        };
        // SAFETY: a new shared mapping of the memfd, which this struct
        // unmaps on drop.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes,
                protection,
                MapFlags::SHARED,
                descriptor,
                0,
            )
        }?;
        Ok(Self { address, bytes })
    }

    pub(super) fn address(&self) -> u64 {
        self.address as u64
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns a pointer to `offset` after validating `[offset, offset + bytes)` lies within the
    /// mapped memfd length.
    pub(super) fn ptr_at(&self, offset: usize, bytes: usize) -> Result<*mut u8, String> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "a host mapping range overflows".to_owned())?;
        if end > self.bytes {
            return Err(format!(
                "a host mapping range [{offset}, {end}) exceeds the mapping's {} bytes",
                self.bytes
            ));
        }
        // SAFETY: `offset <= end <= self.bytes`, so adding `offset` stays within the `mmap`
        // allocation (or one-past-the-end when `bytes == 0`).
        Ok(unsafe { self.address.cast::<u8>().add(offset) })
    }
}

impl Drop for HostMap {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made; nothing copies through it once
        // its owner drops it.
        if let Err(error) = unsafe { rustix::mm::munmap(self.address, self.bytes) } {
            tracing::warn!(%error, "unmapping host storage failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_storage_stays_held_until_its_last_allocation_drops_and_each_drop_wakes() {
        let (reader, writer) = rustix::pipe::pipe_with(
            rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
        )
        .unwrap();
        let held = Held::new(Arc::new(writer));

        // The server's allocation and a task's hold of the same storage after the server gave
        // it again.
        let given = held.hold(7);
        let copying = held.hold(7);
        let other = held.hold(8);
        assert!(held.holds(7));

        drop(given);
        assert!(held.holds(7), "a task still copies the storage");

        drop(copying);
        assert!(!held.holds(7));
        assert!(held.holds(8));

        let mut woken = [0_u8; 8];
        assert!(
            rustix::io::read(&reader, &mut woken).unwrap() > 0,
            "dropping storage holds must signal the wake pipe"
        );
        drop(other);
    }

    #[test]
    fn host_ptr_rejects_out_of_bounds_overflow_and_readonly_writes() {
        let (fd, _) = crate::memory::shared_memory("test-host-ptr", 4096, None, false).unwrap();
        let gpus = Gpus::of(&[]).unwrap();
        let readonly = Mapping::new(
            LinkEnd::Host,
            4096,
            false,
            fd,
            &gpus,
            Arc::new(|_| {}),
            None,
        );

        assert!(readonly.host_ptr(0, 4096, false).is_ok());
        assert!(readonly.host_ptr(0, 1, true).is_err());
        assert!(readonly.host_ptr(4096, 1, false).is_err());
        assert!(readonly.host_ptr(u64::MAX, 1, false).is_err());

        let (fd_rw, _) =
            crate::memory::shared_memory("test-host-ptr-rw", 4096, None, false).unwrap();
        let writable = Mapping::new(
            LinkEnd::Host,
            4096,
            true,
            fd_rw,
            &gpus,
            Arc::new(|_| {}),
            None,
        );
        assert!(writable.host_ptr(1024, 3072, true).is_ok());
        assert!(writable.host_ptr(1024, 3073, true).is_err());
    }

    #[test]
    fn host_region_does_not_cache_transient_registration_errors() {
        let (fd, _) =
            crate::memory::shared_memory("test-host-region-retry", 4096, None, false).unwrap();
        let gpus = Gpus::of(&[]).unwrap();
        let mapping = Mapping::new(LinkEnd::Host, 4096, true, fd, &gpus, Arc::new(|_| {}), None);

        let mut calls = 0usize;
        let first = mapping.host_region(Transport::Nixl, |_addr, _len, _writable| {
            calls += 1;
            Err("transient RDMA OOM".to_owned())
        });
        assert!(first.is_err());
        assert_eq!(calls, 1);

        // Second call must invoke the registrar again instead of replaying the cached error.
        let second = mapping.host_region(Transport::Nixl, |_addr, _len, _writable| {
            calls += 1;
            Err("second transient failure".to_owned())
        });
        assert_eq!(second.unwrap_err(), "second transient failure");
        assert_eq!(calls, 2);
    }

    #[test]
    fn sparse_two_gib_memfd_segmented_registration_pins_only_touched_segments() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        const TWO_GIB: usize = 2 << 30;
        let (fd, _) =
            crate::memory::shared_memory("test-sparse-2gib", TWO_GIB as u64, None, false).unwrap();
        let blocks_bytes = |f: &OwnedFd| -> u64 {
            let stat = rustix::fs::fstat(f).unwrap();
            (stat.st_blocks as u64).saturating_mul(512)
        };
        assert_eq!(
            blocks_bytes(&fd),
            0,
            "fresh sparse memfd must allocate 0 blocks"
        );

        let page = descriptor_page_size(&fd);
        let segment_bytes = lcm_usize(2 << 20, page);
        assert!(
            segment_bytes < TWO_GIB / 64,
            "segment size {segment_bytes} must be far smaller than 2 GiB"
        );

        let map = HostMap::new(&fd, TWO_GIB, true).unwrap();
        let base_addr = map.address() as usize;
        assert_eq!(
            blocks_bytes(&fd),
            0,
            "mmap(MAP_SHARED) over a 2 GiB sparse memfd must fault 0 pages"
        );

        let drops = Arc::new(AtomicUsize::new(0));
        struct FakeReg {
            addr: usize,
            len: usize,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for FakeReg {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }

        let range = SegmentedHostRange::<FakeReg>::new(map, TWO_GIB, segment_bytes).unwrap();
        let mut seen = Vec::new();

        // Transient registration error must not be cached.
        let err = range
            .ensure_segment(
                0,
                |_ptr, _len| Err("transient cuda register error".to_owned()),
                |r| (r.addr, r.len),
            )
            .unwrap_err();
        assert_eq!(err, "transient cuda register error");

        // Register segment 0 (offset 0) and a high segment at 1 GiB without touching anything
        // between them or in the remaining 1 GiB tail.
        let mid_seg = (1 << 30) / segment_bytes;
        for &seg in &[0usize, mid_seg] {
            let drops_clone = Arc::clone(&drops);
            let ((addr, len), seg_start) = range
                .ensure_segment(
                    seg,
                    |ptr, seg_len| {
                        seen.push((ptr as usize - base_addr, seg_len));
                        // Write a single byte inside the registered segment to fault only one page.
                        // SAFETY: `ptr` is valid and writable for `seg_len` bytes inside `HostMap`.
                        unsafe { std::ptr::write_volatile(ptr, 0xA5) };
                        Ok(FakeReg {
                            addr: ptr as usize,
                            len: seg_len,
                            drops: drops_clone,
                        })
                    },
                    |r| (r.addr, r.len),
                )
                .unwrap();
            assert_eq!(seg_start as usize, seg * segment_bytes);
            assert_eq!(addr, base_addr + seg * segment_bytes);
            assert_eq!(len, segment_bytes);
        }

        // Re-fetching an already registered segment hits cache with zero extra registration calls.
        let ((cached_addr, cached_len), cached_start) = range
            .ensure_segment(
                0,
                |_ptr, _len| panic!("already-registered segment must not re-register"),
                |r| (r.addr, r.len),
            )
            .unwrap();
        assert_eq!(
            (cached_addr, cached_len, cached_start),
            (base_addr, segment_bytes, 0)
        );
        assert_eq!(
            seen,
            vec![(0, segment_bytes), (mid_seg * segment_bytes, segment_bytes)],
            "only the two touched segments may be registered, never the full 2 GiB sparse file"
        );
        let allocated = blocks_bytes(&fd);
        assert!(
            allocated > 0 && allocated <= (2 * segment_bytes) as u64,
            "sparse 2 GiB memfd allocated {allocated} bytes; expected <= 2 segments ({})",
            2 * segment_bytes
        );

        drop(range);
        assert_eq!(
            drops.load(Ordering::Acquire),
            2,
            "both registered segments must unregister cleanly on drop"
        );

        // Verify cross-host RDMA segmented registration (`Mapping::host_region_segment`) likewise
        // passes only `segment_bytes` (never the 2 GiB total) and does not cache transient errors.
        let gpus = Gpus::of(&[]).unwrap();
        let mapping = Mapping::new(
            LinkEnd::Host,
            TWO_GIB as u64,
            true,
            fd,
            &gpus,
            Arc::new(|_| {}),
            None,
        );
        let mut rdma_calls = Vec::new();
        let rdma_err = mapping
            .host_region_segment(
                Transport::Nixl,
                mid_seg,
                segment_bytes,
                |addr, len, writable| {
                    rdma_calls.push((addr, len, writable));
                    Err("transient rdma register".to_owned())
                },
            )
            .unwrap_err();
        assert_eq!(rdma_err, "transient rdma register");
        assert_eq!(rdma_calls.len(), 1);
        assert_eq!(rdma_calls[0].1, segment_bytes);
        assert!(rdma_calls[0].2);
        let expected_addr = mapping.host_address().unwrap() + (mid_seg * segment_bytes) as u64;
        assert_eq!(rdma_calls[0].0, expected_addr);
    }
}
