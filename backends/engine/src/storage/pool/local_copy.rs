//! In-process device buffer address registry for zero-IPC same-context P2P copies between
//! co-resident epochs inside one `hlse engine` host process.
//!
//! Each rank registers its mapped weight tensors and KV arena segments by `(Key, gpu_uuid)` with
//! an `Arc` keepalive token. When a sibling epoch in the same OS process derives weights
//! (`TP4 <-> TP2`) or executes a Storage Server delegated `Event::LocalCopy` for KV pre-copy /
//! switch-tail import, spans resolve directly to live `(DeviceId, u64)` device pointers with zero
//! IPC handle export/import and zero Transfer Server round-trips.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use platform::{Access, DeviceId, Lease, Pitched, ReadWrite};
use service::lock;
use storage::protocol::{Region, Span};
use storage::{Key, Location};

use crate::error::{Error, Result};
use crate::process::control::host::CancelSignal;
use crate::storage::allocation::Storage;
use crate::storage::pool::arena::{EventWaiters, wait_state_or_cancel};

/// Validated byte layout of one linear (`rows == 0`) or 2D pitched (`rows > 0`) [`Span`] checked
/// against source and destination buffer byte lengths, shared by in-process KV `LocalCopy` and
/// local weight derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValidatedSpan {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) src_pitch: usize,
    pub(crate) dst_pitch: usize,
    /// Total bytes from `source_offset` to the end of the last read row (for slicing the source
    /// [`Lease`]).
    pub(crate) src_extent: u64,
    /// Total bytes from `destination_offset` to the end of the last written row (for slicing the
    /// destination [`Lease`]).
    pub(crate) dst_extent: u64,
    /// Payload bytes actually transferred (`width * height`).
    pub(crate) payload_bytes: u64,
}

impl ValidatedSpan {
    /// Builds a validated [`Pitched`] copy over sliced source and destination leases.
    pub(crate) fn into_pitched<A: Access>(
        self,
        source: Lease,
        destination: Lease<A>,
    ) -> Result<Pitched<A>> {
        let copy = Pitched {
            destination,
            destination_pitch: self.dst_pitch,
            destination_layer: self.height,
            source,
            source_pitch: self.src_pitch,
            source_layer: self.height,
            width: self.width,
            height: self.height,
            depth: 1,
        };
        copy.validate()?;
        Ok(copy)
    }
}

/// Validates one linear (`rows == 0`) or 2D pitched (`rows > 0`) [`Span`] against
/// `(src_len, dst_len)`, collapsing tightly packed 2D spans into canonical 1D (`height == 1`) and
/// rejecting overlapping pitches, overflows, and out-of-bounds offsets.
///
/// Returns `Ok(None)` when the span copies zero bytes.
pub(crate) fn validate_span_bounds(
    span: &Span,
    src_len: u64,
    dst_len: u64,
) -> Result<Option<ValidatedSpan>> {
    let row_bytes = usize::try_from(span.bytes)
        .map_err(|_| Error::Invalid("copy span width exceeds address space".into()))?;
    if row_bytes == 0 {
        return Ok(None);
    }
    if span.rows == 0 {
        let src_end = span
            .source_offset
            .checked_add(span.bytes)
            .ok_or_else(|| Error::Invalid("copy source offset overflow".into()))?;
        let dst_end = span
            .destination_offset
            .checked_add(span.bytes)
            .ok_or_else(|| Error::Invalid("copy destination offset overflow".into()))?;
        if src_end > src_len || dst_end > dst_len {
            return Err(Error::Invalid(format!(
                "copy span out of bounds (src {src_end}/{src_len}, dst {dst_end}/{dst_len})"
            )));
        }
        return Ok(Some(ValidatedSpan {
            width: row_bytes,
            height: 1,
            src_pitch: row_bytes,
            dst_pitch: row_bytes,
            src_extent: span.bytes,
            dst_extent: span.bytes,
            payload_bytes: span.bytes,
        }));
    }

    let rows = usize::try_from(span.rows)
        .map_err(|_| Error::Invalid("pitched copy rows exceed address space".into()))?;
    let src_pitch = usize::try_from(span.source_pitch)
        .map_err(|_| Error::Invalid("pitched copy source_pitch exceeds address space".into()))?;
    let dst_pitch = usize::try_from(span.destination_pitch).map_err(|_| {
        Error::Invalid("pitched copy destination_pitch exceeds address space".into())
    })?;
    if rows > 1 && (src_pitch < row_bytes || dst_pitch < row_bytes) {
        return Err(Error::Invalid(format!(
            "pitched copy row_bytes {row_bytes} exceeds pitches (src {src_pitch}, dst {dst_pitch})"
        )));
    }
    let last_row = span.rows - 1;
    let src_extent = last_row
        .checked_mul(span.source_pitch)
        .and_then(|v| v.checked_add(span.bytes))
        .ok_or_else(|| Error::Invalid("pitched copy source extent overflow".into()))?;
    let dst_extent = last_row
        .checked_mul(span.destination_pitch)
        .and_then(|v| v.checked_add(span.bytes))
        .ok_or_else(|| Error::Invalid("pitched copy destination extent overflow".into()))?;
    let src_end = span
        .source_offset
        .checked_add(src_extent)
        .ok_or_else(|| Error::Invalid("pitched copy source offset overflow".into()))?;
    let dst_end = span
        .destination_offset
        .checked_add(dst_extent)
        .ok_or_else(|| Error::Invalid("pitched copy destination offset overflow".into()))?;
    if src_end > src_len || dst_end > dst_len {
        return Err(Error::Invalid(format!(
            "pitched copy span out of bounds (src {src_end}/{src_len}, dst {dst_end}/{dst_len})"
        )));
    }
    let payload_bytes = span
        .bytes
        .checked_mul(span.rows)
        .ok_or_else(|| Error::Invalid("pitched copy total bytes overflow".into()))?;
    if (rows == 1 || (src_pitch == row_bytes && dst_pitch == row_bytes))
        && let Ok(total) = usize::try_from(payload_bytes)
    {
        return Ok(Some(ValidatedSpan {
            width: total,
            height: 1,
            src_pitch: total,
            dst_pitch: total,
            src_extent: payload_bytes,
            dst_extent: payload_bytes,
            payload_bytes,
        }));
    }
    Ok(Some(ValidatedSpan {
        width: row_bytes,
        height: rows,
        src_pitch,
        dst_pitch,
        src_extent,
        dst_extent,
        payload_bytes,
    }))
}

#[cfg(test)]
#[derive(Clone)]
enum Keepalive {
    Strong(Arc<dyn Any + Send + Sync>),
    Weak(Weak<dyn Any + Send + Sync>),
}

#[cfg(test)]
impl Keepalive {
    fn pin(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        match self {
            Self::Strong(arc) => Some(Arc::clone(arc)),
            Self::Weak(weak) => weak.upgrade(),
        }
    }
}

/// Weak backing stored inside [`LiveDeviceBuffer`]: retains NO strong `Arc` and NO live
/// `platform::Lease` while idle (preventing both `Arc` cycles with `Storage` and permanent
/// `Rule::Leased` blocks on VMM unmap), minting fresh leases strictly while a copy is active.
#[derive(Clone)]
enum BufferBacking {
    Storage {
        storage: Weak<Storage>,
        offset: u64,
        dual_ro: bool,
        writable: bool,
    },
    #[cfg(test)]
    Synthetic {
        read_ptr: u64,
        write_ptr: Option<u64>,
        keepalive: Keepalive,
    },
}

enum PinnedBacking {
    Storage {
        storage: Arc<Storage>,
        offset: u64,
        dual_ro: bool,
        writable: bool,
    },
    #[cfg(test)]
    Synthetic {
        read_ptr: u64,
        write_ptr: Option<u64>,
        keepalive: Arc<dyn Any + Send + Sync>,
    },
}

enum DstLease {
    Kernel(Lease),
    WriteAlias(Lease<ReadWrite>),
}

impl PinnedBacking {
    fn keepalive_arc(&self) -> Arc<dyn Any + Send + Sync> {
        match self {
            Self::Storage { storage, .. } => Arc::clone(storage) as Arc<dyn Any + Send + Sync>,
            #[cfg(test)]
            Self::Synthetic { keepalive, .. } => Arc::clone(keepalive),
        }
    }

    fn read_lease(&self, offset: u64, bytes: u64) -> Result<Lease> {
        match self {
            Self::Storage {
                storage,
                offset: base,
                ..
            } => {
                let start = base
                    .checked_add(offset)
                    .ok_or_else(|| Error::Invalid("buffer read lease offset overflow".into()))?;
                Ok(storage.lease().slice(start, bytes)?)
            }
            #[cfg(test)]
            Self::Synthetic { read_ptr, .. } => {
                let addr = read_ptr
                    .checked_add(offset)
                    .ok_or_else(|| Error::Invalid("synthetic read address overflow".into()))?;
                let len = usize::try_from(bytes)
                    .map_err(|_| Error::Invalid("synthetic read length exceeds usize".into()))?;
                // SAFETY: synthetic pure-CPU test lease never dereferenced on a device;
                // `keepalive` stays pinned in the caller's `BufferLeaseGuard`.
                Ok(unsafe {
                    platform::Lender::new().lease_foreign(addr as *mut std::ffi::c_void, len)
                })
            }
        }
    }

    fn write_lease(&self, offset: u64, bytes: u64) -> Option<DstLease> {
        match self {
            Self::Storage {
                storage,
                offset: base,
                dual_ro,
                writable,
            } => {
                if !*writable {
                    return None;
                }
                let start = base.checked_add(offset)?;
                if *dual_ro {
                    storage
                        .write_lease_at(start, bytes)
                        .ok()
                        .map(DstLease::WriteAlias)
                } else {
                    storage
                        .lease()
                        .slice(start, bytes)
                        .ok()
                        .map(DstLease::Kernel)
                }
            }
            #[cfg(test)]
            Self::Synthetic {
                read_ptr,
                write_ptr,
                ..
            } => {
                let addr = write_ptr.unwrap_or(*read_ptr).checked_add(offset)?;
                let len = usize::try_from(bytes).ok()?;
                // SAFETY: synthetic pure-CPU test lease never dereferenced on a device;
                // `keepalive` stays pinned in the caller's `BufferLeaseGuard`.
                Some(DstLease::Kernel(unsafe {
                    platform::Lender::new().lease_foreign(addr as *mut std::ffi::c_void, len)
                }))
            }
        }
    }
}

/// A single live device-memory mapping registered inside the current `hlse engine` process.
#[derive(Clone)]
pub(crate) struct LiveDeviceBuffer {
    pub(crate) device: DeviceId,
    pub(crate) gpu: [u8; 16],
    pub(crate) bytes: u64,
    backing: BufferBacking,
}

impl LiveDeviceBuffer {
    /// Registers a live [`Storage`] segment or tensor slice without taking a strong reference or
    /// granting an idle trace lease.
    pub(crate) fn from_storage(
        device: DeviceId,
        gpu: [u8; 16],
        storage: Weak<Storage>,
        offset: u64,
        bytes: u64,
        dual_ro: bool,
        writable: bool,
    ) -> Self {
        Self {
            device,
            gpu,
            bytes,
            backing: BufferBacking::Storage {
                storage,
                offset,
                dual_ro,
                writable,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        device: DeviceId,
        gpu: [u8; 16],
        ptr: u64,
        write_ptr: Option<u64>,
        bytes: u64,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            device,
            gpu,
            bytes,
            backing: BufferBacking::Synthetic {
                read_ptr: ptr,
                write_ptr,
                keepalive: Keepalive::Strong(keepalive),
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn new_weak(
        device: DeviceId,
        gpu: [u8; 16],
        ptr: u64,
        write_ptr: Option<u64>,
        bytes: u64,
        keepalive: Weak<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            device,
            gpu,
            bytes,
            backing: BufferBacking::Synthetic {
                read_ptr: ptr,
                write_ptr,
                keepalive: Keepalive::Weak(keepalive),
            },
        }
    }

    fn prefers_write_alias(&self) -> bool {
        match &self.backing {
            BufferBacking::Storage { dual_ro, .. } => *dual_ro,
            #[cfg(test)]
            BufferBacking::Synthetic { write_ptr, .. } => write_ptr.is_some(),
        }
    }

    fn is_writable(&self) -> bool {
        match &self.backing {
            BufferBacking::Storage { writable, .. } => *writable,
            #[cfg(test)]
            BufferBacking::Synthetic { .. } => true,
        }
    }

    fn pin(&self) -> Option<PinnedBacking> {
        match &self.backing {
            BufferBacking::Storage {
                storage,
                offset,
                dual_ro,
                writable,
            } => storage.upgrade().map(|storage| PinnedBacking::Storage {
                storage,
                offset: *offset,
                dual_ro: *dual_ro,
                writable: *writable,
            }),
            #[cfg(test)]
            BufferBacking::Synthetic {
                read_ptr,
                write_ptr,
                keepalive,
            } => keepalive.pin().map(|keepalive| PinnedBacking::Synthetic {
                read_ptr: *read_ptr,
                write_ptr: *write_ptr,
                keepalive,
            }),
        }
    }
}

/// Reference-counted active-copy tracker for one live entry in [`DeviceBufferRegistry`].
///
/// Every in-flight `LocalCopy` ([`ResolvedCopyPlan`]) or local weight derivation
/// ([`PinnedDeviceBuffer`]) acquires a [`BufferLeaseGuard`] under [`DeviceBufferRegistry::entries`]
/// before any device pointer leaves the registry. Unmapping paths detach the entry from `entries`
/// first (preventing any new acquisition) and then wait on this state OUTSIDE all locks until
/// `active == 0`.
struct BufferLeaseInner {
    active: usize,
    waiters: EventWaiters,
}

struct BufferLeaseState {
    inner: Mutex<BufferLeaseInner>,
    drained: Condvar,
}

impl BufferLeaseState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(BufferLeaseInner {
                active: 0,
                waiters: EventWaiters::default(),
            }),
            drained: Condvar::new(),
        }
    }

    fn acquire(self: &Arc<Self>) -> BufferLeaseGuard {
        let mut inner = lock(&self.inner);
        inner.active = inner.active.saturating_add(1);
        drop(inner);
        BufferLeaseGuard {
            state: Arc::clone(self),
        }
    }

    fn wait_drained(&self, cancel: Option<&CancelSignal>) -> std::result::Result<(), usize> {
        wait_state_or_cancel(
            &self.inner,
            &self.drained,
            cancel,
            |inner| &mut inner.waiters,
            |inner| inner.active == 0,
            |inner| inner.active,
        )
    }
}

/// RAII lease guard held by an active in-process copy until its asynchronous GPU work completes
/// (`CopyTicket::wait()`).
struct BufferLeaseGuard {
    state: Arc<BufferLeaseState>,
}

impl Drop for BufferLeaseGuard {
    fn drop(&mut self) {
        let mut inner = lock(&self.state.inner);
        debug_assert!(inner.active > 0);
        inner.active = inner.active.saturating_sub(1);
        let empty = inner.active == 0;
        if empty {
            inner.waiters.wake_all();
        }
        drop(inner);
        if empty {
            self.state.drained.notify_all();
        }
    }
}

/// Active pinned lease of one [`LiveDeviceBuffer`] returned by [`DeviceBufferRegistry::get`].
///
/// Field drop order is load-bearing: `_lease` drops BEFORE `backing` so VMM drain waiters wake
/// only after the copy finished while the backing `Storage` is still alive.
pub(crate) struct PinnedDeviceBuffer {
    pub(crate) device: DeviceId,
    pub(crate) bytes: u64,
    _lease: BufferLeaseGuard,
    backing: PinnedBacking,
}

impl PinnedDeviceBuffer {
    /// Mints a read [`Lease`] covering `[offset, offset + bytes)` of this pinned buffer.
    pub(crate) fn slice_lease(&self, offset: u64, bytes: u64) -> Result<Lease> {
        self.backing.read_lease(offset, bytes)
    }

    /// Whether `device` has direct VMM read access to this pinned buffer without falling back to
    /// unbatched `cuMemcpyPeerAsync`.
    pub(crate) fn is_accessible_from(&self, device: DeviceId) -> bool {
        if self.device == device {
            return true;
        }
        match &self.backing {
            PinnedBacking::Storage { storage, .. } => storage.lease().is_accessible_from(device),
            #[cfg(test)]
            PinnedBacking::Synthetic { .. } => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn read_ptr(&self) -> u64 {
        match &self.backing {
            PinnedBacking::Storage {
                storage, offset, ..
            } => storage.address().saturating_add(*offset),
            PinnedBacking::Synthetic { read_ptr, .. } => *read_ptr,
        }
    }

    #[cfg(test)]
    fn keepalive_ref(&self) -> &Arc<dyn Any + Send + Sync> {
        match &self.backing {
            PinnedBacking::Synthetic { keepalive, .. } => keepalive,
            PinnedBacking::Storage { .. } => unreachable!("test helper expects synthetic backing"),
        }
    }
}

/// Resolved linear or native 2D strided [`Pitched`] copies alongside active lease guards and
/// keepalive handles that pin every source and destination segment mapping until
/// `CopyTicket::wait()` finishes.
///
/// Field drop order is load-bearing: `ops` and `write_alias_ops` drop FIRST (returning any
/// unsubmitted trace leases), `_leases` drops NEXT (unblocking VMM drain waiters only after all
/// trace leases returned), and `_keepalives` drops LAST so every backing `Storage` stays alive.
pub(crate) struct ResolvedCopyPlan {
    pub(crate) ops: Vec<(DeviceId, DeviceId, Pitched)>,
    pub(crate) write_alias_ops: Vec<(DeviceId, DeviceId, Pitched<ReadWrite>)>,
    pub(crate) total_bytes: u64,
    _leases: Vec<BufferLeaseGuard>,
    _keepalives: Vec<Arc<dyn Any + Send + Sync>>,
}

impl ResolvedCopyPlan {
    /// Total number of resolved [`Pitched`] copy operations across both kernel-writable and
    /// dual-alias destinations.
    pub(crate) fn op_count(&self) -> usize {
        self.ops.len() + self.write_alias_ops.len()
    }

    /// Drops the planned [`Pitched`] vectors once `CopyEngine::submit` has transferred every
    /// operand [`Lease`] into its [`CopyTicket`], leaving `CopyTicket` as the sole holder of
    /// live trace leases while `_leases` and `_keepalives` still guard VMM unmap drain.
    pub(crate) fn release_submitted_ops(&mut self) {
        self.ops.clear();
        self.write_alias_ops.clear();
    }
}

/// Detached registrations removed from [`DeviceBufferRegistry`] whose in-flight copy leases must
/// drain before the caller executes CUDA VMM unmap, park, move, or rebind on their virtual
/// addresses.
#[must_use = "call wait() before unmapping the unregistered buffer's virtual addresses"]
pub(crate) struct PendingBufferDrain {
    leases: Vec<Arc<BufferLeaseState>>,
}

impl PendingBufferDrain {
    pub(crate) fn empty() -> Self {
        Self { leases: Vec::new() }
    }

    pub(crate) fn extend(&mut self, other: Self) {
        self.leases.extend(other.leases);
    }

    /// Blocks OUTSIDE any registry or storage mutex until every active copy lease referencing the
    /// detached registrations has completed (`CopyTicket::wait()` + drop), aborting immediately if
    /// `cancel` fires.
    ///
    /// Returns `Ok(())` once `active == 0` for every detached entry, or `Err(remaining)` if
    /// cancelled while copies remain active (caller MUST NOT execute `cuMemUnmap` on error).
    pub(crate) fn wait(self, cancel: Option<&CancelSignal>) -> std::result::Result<(), usize> {
        if self.leases.is_empty() {
            return Ok(());
        }
        let mut remaining_total = 0usize;
        for lease in self.leases {
            if let Err(rem) = lease.wait_drained(cancel) {
                remaining_total = remaining_total.saturating_add(rem);
            }
        }
        if remaining_total == 0 {
            Ok(())
        } else {
            Err(remaining_total)
        }
    }
}

struct RegisteredEntry {
    buffer: LiveDeviceBuffer,
    lease: Arc<BufferLeaseState>,
}

/// Process-wide registry mapping `(Key, gpu_uuid)` to live in-process device buffers across all
/// active co-resident epochs.
///
/// Multiple epochs mapping the same read-only weight or shared `kv_ro` segment each register under
/// their own monotonic token so retiring an earlier epoch unregisters only its token without
/// removing the surviving epoch's mapping.
type BufferEntryMap = HashMap<(Key, [u8; 16]), BTreeMap<u64, RegisteredEntry>>;

pub(crate) struct DeviceBufferRegistry {
    next_token: AtomicU64,
    entries: Mutex<BufferEntryMap>,
}

impl Default for DeviceBufferRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceBufferRegistry {
    pub(crate) fn new() -> Self {
        Self {
            next_token: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Registers `buffer` under `(key, buffer.gpu)` and returns its monotonic token.
    fn register_raw(&self, key: Key, buffer: LiveDeviceBuffer) -> u64 {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        let entry = RegisteredEntry {
            buffer,
            lease: Arc::new(BufferLeaseState::new()),
        };
        let mut entries = lock(&self.entries);
        entries
            .entry((key, entry.buffer.gpu))
            .or_default()
            .insert(token, entry);
        token
    }

    /// Registers `buffer` and returns an RAII guard that removes this registration on drop (or
    /// eagerly via [`BufferRegistration::detach`] / [`BufferRegistration::unregister_and_drain`]).
    pub(crate) fn register(
        self: &Arc<Self>,
        key: Key,
        buffer: LiveDeviceBuffer,
    ) -> BufferRegistration {
        let gpu = buffer.gpu;
        let token = self.register_raw(key, buffer);
        BufferRegistration {
            registry: Arc::clone(self),
            key,
            gpu,
            token,
            detached: AtomicBool::new(false),
        }
    }

    /// Removes the specific registration `token` under `(key, gpu)` and returns its lease tracker
    /// so the caller can drain active in-flight copies OUTSIDE the registry mutex before VMM unmap.
    fn detach_raw(&self, key: Key, gpu: [u8; 16], token: u64) -> PendingBufferDrain {
        let mut entries = lock(&self.entries);
        let removed = if let Some(map) = entries.get_mut(&(key, gpu)) {
            let entry = map.remove(&token);
            if map.is_empty() {
                entries.remove(&(key, gpu));
            }
            entry
        } else {
            None
        };
        drop(entries);
        let mut drain = PendingBufferDrain::empty();
        if let Some(entry) = removed {
            drain.leases.push(entry.lease);
        }
        drain
    }

    /// Removes the specific registration `token` under `(key, gpu)` without waiting on active
    /// leases (used only on `Drop` paths where `Arc<Storage>` keeps the VA alive until copies
    /// finish).
    fn unregister(&self, key: Key, gpu: [u8; 16], token: u64) {
        let _ = self.detach_raw(key, gpu, token);
    }

    /// Looks up the newest live registration for `(key, gpu)`, upgrading its keepalive and
    /// acquiring a [`BufferLeaseGuard`] so the backing VA cannot be unmapped or rebound until the
    /// returned [`PinnedDeviceBuffer`] drops.
    pub(crate) fn get(&self, key: Key, gpu: [u8; 16]) -> Option<PinnedDeviceBuffer> {
        let entries = lock(&self.entries);
        let map = entries.get(&(key, gpu))?;
        for entry in map.values().rev() {
            if let Some(backing) = entry.buffer.pin() {
                let lease = entry.lease.acquire();
                return Some(PinnedDeviceBuffer {
                    device: entry.buffer.device,
                    bytes: entry.buffer.bytes,
                    _lease: lease,
                    backing,
                });
            }
        }
        None
    }

    /// Returns the total number of distinct `(Key, gpu)` entries currently registered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        lock(&self.entries).len()
    }

    /// Resolves every span in `spans` against this process's live device buffers, validating exact
    /// byte bounds for both linear (`rows == 0`) and 2D pitched (`rows > 0`) spans, and acquiring
    /// active [`BufferLeaseGuard`]s on every referenced registration before releasing `self.entries`.
    ///
    /// Returns `None` if ANY span names a non-device region, an unregistered or retiring
    /// `(Key, gpu)` (such as a cross-binary process or unmapping segment), or overflows bounds,
    /// signalling the caller to fall back to the Transfer Server cleanly.
    pub(crate) fn resolve_spans(&self, spans: &[Span]) -> Option<ResolvedCopyPlan> {
        let mut ops = Vec::with_capacity(spans.len());
        let mut write_alias_ops = Vec::new();
        let mut keepalives: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        let mut leases: Vec<BufferLeaseGuard> = Vec::new();
        let mut seen_tokens: HashSet<u64> = HashSet::new();
        let mut total_bytes = 0u64;

        // Memoize resolved `(key, gpu)` source and destination entries across the batch: a single
        // migration import commonly carries hundreds of spans referencing only a handful of live
        // KV segments, so caching avoids redundant registry map probes, `Weak::upgrade()` calls,
        // and base `Storage::lease()` constructions on every span.
        struct CachedSrc {
            device: DeviceId,
            bytes: u64,
            backing: PinnedBacking,
            base_lease: Option<Lease>,
        }
        struct CachedDst {
            device: DeviceId,
            bytes: u64,
            backing: PinnedBacking,
            base_lease: Option<Lease>,
        }
        let mut src_cache: HashMap<(Key, [u8; 16]), CachedSrc> = HashMap::new();
        let mut dst_cache: HashMap<(Key, [u8; 16]), CachedDst> = HashMap::new();

        let entries = lock(&self.entries);
        for span in spans {
            let (
                Region::Tensor {
                    key: src_key,
                    at: Some(Location::Device { gpu: src_gpu }),
                },
                Region::Tensor {
                    key: dst_key,
                    at: Some(Location::Device { gpu: dst_gpu }),
                },
            ) = (&span.source, &span.destination)
            else {
                return None;
            };

            let src_k = (*src_key, *src_gpu);
            if let std::collections::hash_map::Entry::Vacant(slot) = src_cache.entry(src_k) {
                let (src_token, src, src_backing) = entries.get(&src_k).and_then(|map| {
                    map.iter().rev().find_map(|(&token, entry)| {
                        entry.buffer.pin().map(|backing| (token, entry, backing))
                    })
                })?;
                if seen_tokens.insert(src_token) {
                    leases.push(src.lease.acquire());
                    keepalives.push(src_backing.keepalive_arc());
                }
                let base_lease = match &src_backing {
                    PinnedBacking::Storage { storage, .. } => Some(storage.lease()),
                    #[cfg(test)]
                    PinnedBacking::Synthetic { .. } => None,
                };
                slot.insert(CachedSrc {
                    device: src.buffer.device,
                    bytes: src.buffer.bytes,
                    backing: src_backing,
                    base_lease,
                });
            }

            let dst_k = (*dst_key, *dst_gpu);
            if let std::collections::hash_map::Entry::Vacant(slot) = dst_cache.entry(dst_k) {
                // Prefer the newest live writable registration exposing an explicit writable alias
                // (`DualReadOnly`) over a newer non-alias registration for the same `(key, gpu)`
                // so a co-resident RO mapping cannot shadow a `DualReadOnly` segment's writable
                // alias and trigger an RO-VA DMA page fault. Plain writable buffers fall back to
                // the newest live writable registration.
                let (dst_token, dst, dst_backing) = entries.get(&dst_k).and_then(|map| {
                    map.iter()
                        .rev()
                        .filter(|(_, entry)| {
                            entry.buffer.is_writable() && entry.buffer.prefers_write_alias()
                        })
                        .find_map(|(&token, entry)| {
                            entry.buffer.pin().map(|backing| (token, entry, backing))
                        })
                        .or_else(|| {
                            map.iter()
                                .rev()
                                .filter(|(_, entry)| entry.buffer.is_writable())
                                .find_map(|(&token, entry)| {
                                    entry.buffer.pin().map(|backing| (token, entry, backing))
                                })
                        })
                })?;
                if seen_tokens.insert(dst_token) {
                    leases.push(dst.lease.acquire());
                    keepalives.push(dst_backing.keepalive_arc());
                }
                let base_lease = match &dst_backing {
                    PinnedBacking::Storage {
                        storage,
                        dual_ro: false,
                        writable: true,
                        ..
                    } => Some(storage.lease()),
                    _ => None,
                };
                slot.insert(CachedDst {
                    device: dst.buffer.device,
                    bytes: dst.buffer.bytes,
                    backing: dst_backing,
                    base_lease,
                });
            }

            let cached_src = &src_cache[&src_k];
            let cached_dst = &dst_cache[&dst_k];

            let Some(validated) =
                validate_span_bounds(span, cached_src.bytes, cached_dst.bytes).ok()?
            else {
                continue;
            };
            let src_lease = match (&cached_src.base_lease, &cached_src.backing) {
                (
                    Some(base),
                    PinnedBacking::Storage {
                        offset: base_off, ..
                    },
                ) => {
                    let start = base_off.checked_add(span.source_offset)?;
                    base.slice(start, validated.src_extent).ok()?
                }
                _ => cached_src
                    .backing
                    .read_lease(span.source_offset, validated.src_extent)
                    .ok()?,
            };
            let dst_lease = match (&cached_dst.base_lease, &cached_dst.backing) {
                (
                    Some(base),
                    PinnedBacking::Storage {
                        offset: base_off, ..
                    },
                ) => {
                    let start = base_off.checked_add(span.destination_offset)?;
                    DstLease::Kernel(base.slice(start, validated.dst_extent).ok()?)
                }
                _ => cached_dst
                    .backing
                    .write_lease(span.destination_offset, validated.dst_extent)?,
            };
            match dst_lease {
                DstLease::Kernel(dst_lease) => {
                    let pitched = validated.into_pitched(src_lease, dst_lease).ok()?;
                    ops.push((cached_src.device, cached_dst.device, pitched));
                }
                DstLease::WriteAlias(dst_lease) => {
                    let pitched = validated.into_pitched(src_lease, dst_lease).ok()?;
                    write_alias_ops.push((cached_src.device, cached_dst.device, pitched));
                }
            }
            total_bytes = total_bytes.checked_add(validated.payload_bytes)?;
        }

        Some(ResolvedCopyPlan {
            ops,
            write_alias_ops,
            total_bytes,
            _leases: leases,
            _keepalives: keepalives,
        })
    }
}

/// RAII handle unregistering one buffer mapping from [`DeviceBufferRegistry`] when dropped or
/// explicitly detached before CUDA VMM unmap/park/move/rebind.
pub(crate) struct BufferRegistration {
    registry: Arc<DeviceBufferRegistry>,
    key: Key,
    gpu: [u8; 16],
    token: u64,
    detached: AtomicBool,
}

impl BufferRegistration {
    /// Atomically removes this registration from [`DeviceBufferRegistry`] (idempotent) so no new
    /// copy can resolve it, returning a [`PendingBufferDrain`] to wait on OUTSIDE all locks before
    /// unmapping or rebinding the underlying virtual address range.
    pub(crate) fn detach(&self) -> PendingBufferDrain {
        if self.detached.swap(true, Ordering::AcqRel) {
            return PendingBufferDrain::empty();
        }
        self.registry.detach_raw(self.key, self.gpu, self.token)
    }

    /// Detaches this registration and blocks until every active copy referencing it has finished
    /// (`CopyTicket::wait()` + lease drop) or `cancel` triggers.
    pub(crate) fn unregister_and_drain(
        &self,
        cancel: Option<&CancelSignal>,
    ) -> std::result::Result<(), usize> {
        self.detach().wait(cancel)
    }
}

impl Drop for BufferRegistration {
    fn drop(&mut self) {
        if !self.detached.swap(true, Ordering::AcqRel) {
            self.registry.unregister(self.key, self.gpu, self.token);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_supports_multi_epoch_refcounting_and_resolves_linear_and_pitched_spans() {
        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0xA0; 16];
        let gpu1 = [0xB1; 16];
        let k_src = Key([1; 32]);
        let k_dst = Key([2; 32]);

        let keep1: Arc<dyn Any + Send + Sync> = Arc::new(1u64);
        let keep2: Arc<dyn Any + Send + Sync> = Arc::new(2u64);
        let keep_dst: Arc<dyn Any + Send + Sync> = Arc::new(3u64);

        // Two co-resident epochs register the same read-only source buffer.
        let r1 = reg.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 8192, keep1),
        );
        let r2 = reg.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 8192, keep2),
        );
        // Destination has hardware-RO VA and writable alias VA (`write_ptr`).
        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                8192,
                keep_dst,
            ),
        );

        // Dropping epoch 1 keeps epoch 2's registration alive.
        drop(r1);
        assert_eq!(reg.len(), 2);

        let linear = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 64,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 128,
            bytes: 256,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };
        let pitched = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 512,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 1024,
            bytes: 128,
            rows: 3,
            source_pitch: 256,
            destination_pitch: 512,
        };

        let packed_pitched = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 2048,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 4096,
            bytes: 128,
            rows: 4,
            source_pitch: 128,
            destination_pitch: 128,
        };

        let plan = reg
            .resolve_spans(&[linear, pitched, packed_pitched])
            .expect("plan resolves");
        // Native 2D pitched span emits 1 strided `Pitched` copy (never unrolled per row), while a
        // tightly-packed pitched span collapses automatically into 1 contiguous linear `Pitched`.
        assert_eq!(plan.ops.len(), 3);
        assert_eq!(plan.total_bytes, 256 + 3 * 128 + 4 * 128);
        assert_eq!((plan.ops[0].0, plan.ops[0].1), (DeviceId(0), DeviceId(1)));
        assert_eq!(plan.ops[0].2.source.address(), 0x1000_0000 + 64);
        // Must write through `write_ptr` alias, never hardware-RO `ptr`.
        assert_eq!(plan.ops[0].2.destination.address(), 0x3000_0000 + 128);
        assert_eq!(
            (
                plan.ops[0].2.width,
                plan.ops[0].2.height,
                plan.ops[0].2.depth
            ),
            (256, 1, 1)
        );
        assert_eq!((plan.ops[1].0, plan.ops[1].1), (DeviceId(0), DeviceId(1)));
        assert_eq!(plan.ops[1].2.source.address(), 0x1000_0000 + 512);
        assert_eq!(plan.ops[1].2.destination.address(), 0x3000_0000 + 1024);
        assert_eq!(
            (
                plan.ops[1].2.width,
                plan.ops[1].2.height,
                plan.ops[1].2.source_pitch,
                plan.ops[1].2.destination_pitch,
            ),
            (128, 3, 256, 512)
        );
        assert_eq!((plan.ops[2].0, plan.ops[2].1), (DeviceId(0), DeviceId(1)));
        assert_eq!(plan.ops[2].2.source.address(), 0x1000_0000 + 2048);
        assert_eq!(plan.ops[2].2.destination.address(), 0x3000_0000 + 4096);
        assert_eq!(
            (
                plan.ops[2].2.width,
                plan.ops[2].2.height,
                plan.ops[2].2.depth
            ),
            (512, 1, 1)
        );

        // Overlapping pitch (`src_pitch < bytes`) forces clean `None` fallback.
        let bad_pitch = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 128,
            rows: 2,
            source_pitch: 64,
            destination_pitch: 128,
        };
        assert!(reg.resolve_spans(&[bad_pitch]).is_none());

        // Out-of-bounds span or unregistered source forces clean `None` fallback.
        let oob = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 8000,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 512,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };
        assert!(reg.resolve_spans(&[oob]).is_none());

        drop(r2);
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn resolve_spans_prefers_writable_alias_destination_and_retains_distinct_keepalives() {
        use std::sync::atomic::AtomicBool;

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x11; 16];
        let gpu1 = [0x22; 16];
        let k_src = Key([3; 32]);
        let k_dst = Key([4; 32]);

        let src_dropped = Arc::new(AtomicBool::new(false));
        let dst_rw_dropped = Arc::new(AtomicBool::new(false));
        let dst_ro_dropped = Arc::new(AtomicBool::new(false));

        let r_src = reg.register(
            k_src,
            LiveDeviceBuffer::new(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::new(DropFlag(Arc::clone(&src_dropped))),
            ),
        );
        // Earlier epoch registers the DualReadOnly destination with its writable alias `0x3000_0000`.
        let r_dst_rw = reg.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::new(DropFlag(Arc::clone(&dst_rw_dropped))),
            ),
        );
        // Newer sibling registration maps the same `(key, gpu)` read-only (`write_ptr: None`).
        let r_dst_ro = reg.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                None,
                4096,
                Arc::new(DropFlag(Arc::clone(&dst_ro_dropped))),
            ),
        );

        let span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 64,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 128,
            bytes: 256,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };
        let plan = reg
            .resolve_spans(&[span])
            .expect("writable destination alias must remain selected");
        assert_eq!(plan.ops.len(), 1);
        assert_eq!((plan.ops[0].0, plan.ops[0].1), (DeviceId(0), DeviceId(1)));
        assert_eq!(plan.ops[0].2.source.address(), 0x1000_0000 + 64);
        assert_eq!(plan.ops[0].2.destination.address(), 0x3000_0000 + 128);
        assert_eq!((plan.ops[0].2.width, plan.ops[0].2.height), (256, 1));

        // Unregister all entries; the plan must keep both source and writable-destination
        // keepalives pinned until `plan` drops, while the unselected RO registration drops at once.
        drop(r_src);
        drop(r_dst_rw);
        drop(r_dst_ro);
        assert!(dst_ro_dropped.load(Ordering::Acquire));
        assert!(!src_dropped.load(Ordering::Acquire));
        assert!(!dst_rw_dropped.load(Ordering::Acquire));

        drop(plan);
        assert!(src_dropped.load(Ordering::Acquire));
        assert!(dst_rw_dropped.load(Ordering::Acquire));
    }

    #[test]
    fn unregister_and_drain_blocks_until_active_local_copy_plan_drops_and_falls_back_immediately() {
        use std::sync::Barrier;

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x31; 16];
        let gpu1 = [0x32; 16];
        let k_src = Key([0x41; 32]);
        let k_dst = Key([0x42; 32]);

        let src_dropped = Arc::new(AtomicBool::new(false));
        let src_owner: Arc<dyn Any + Send + Sync> = Arc::new(DropFlag(Arc::clone(&src_dropped)));
        let dst_owner: Arc<dyn Any + Send + Sync> = Arc::new(1u64);

        let r_src = reg.register(
            k_src,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::downgrade(&src_owner),
            ),
        );
        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::downgrade(&dst_owner),
            ),
        );

        let span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 256,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        // Active in-flight `LocalCopy` resolves and holds its `ResolvedCopyPlan`.
        let plan = reg
            .resolve_spans(std::slice::from_ref(&span))
            .expect("initial resolve succeeds");

        let detached_barrier = Arc::new(Barrier::new(2));
        let unmapped = Arc::new(AtomicBool::new(false));
        let barrier_bg = Arc::clone(&detached_barrier);
        let unmapped_bg = Arc::clone(&unmapped);

        let give_back = std::thread::spawn(move || {
            let drain = r_src.detach();
            barrier_bg.wait();
            drain.wait(None).expect("active copy drains");
            unmapped_bg.store(true, Ordering::Release);
        });

        // Wait until give-back has detached `r_src` and entered `drain.wait()`.
        detached_barrier.wait();

        // Newly arriving `resolve_spans` and `get` immediately fall back (`None`) without blocking.
        assert!(reg.resolve_spans(std::slice::from_ref(&span)).is_none());
        assert!(reg.get(k_src, gpu0).is_none());

        // Dropping the owning `Arc` while `plan` is active must NOT drop the backing storage yet
        // (because `plan` upgraded `Weak` -> strong `Arc`), and `unmapped` must still be false.
        drop(src_owner);
        assert!(!src_dropped.load(Ordering::Acquire));
        assert!(!unmapped.load(Ordering::Acquire));

        // Dropping `plan` (simulating `CopyTicket::wait()` completion) releases both the lease
        // guard (unblocking give-back) and the last strong `Arc` (zero reference cycle).
        drop(plan);
        give_back.join().expect("give-back thread joins");
        assert!(unmapped.load(Ordering::Acquire));
        assert!(src_dropped.load(Ordering::Acquire));
    }

    #[test]
    fn concurrent_local_copy_resolve_and_give_back_unmap_never_races() {
        use std::sync::atomic::AtomicUsize;

        struct MockSegment {
            unmapped: AtomicBool,
        }

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x51; 16];
        let gpu1 = [0x52; 16];
        let k_src = Key([0x61; 32]);
        let k_dst = Key([0x62; 32]);

        let dst_owner: Arc<dyn Any + Send + Sync> = Arc::new(1u64);
        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::downgrade(&dst_owner),
            ),
        );

        let span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 128,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        let stop = Arc::new(AtomicBool::new(false));
        let completed_copies = Arc::new(AtomicUsize::new(0));
        let fallbacks = Arc::new(AtomicUsize::new(0));
        let race_violations = Arc::new(AtomicUsize::new(0));

        // Shared current segment handle inspected by workers ONLY while holding a live
        // `ResolvedCopyPlan` or `PinnedDeviceBuffer` keepalive.
        std::thread::scope(|scope| {
            for worker_id in 0..4usize {
                let reg = Arc::clone(&reg);
                let stop = Arc::clone(&stop);
                let completed_copies = Arc::clone(&completed_copies);
                let fallbacks = Arc::clone(&fallbacks);
                let race_violations = Arc::clone(&race_violations);
                let span = span.clone();
                scope.spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        if worker_id % 2 == 0 {
                            if let Some(plan) = reg.resolve_spans(std::slice::from_ref(&span)) {
                                // Every keepalive pinned by `plan` must remain mapped until `plan`
                                // drops after simulated DMA work.
                                for keep in &plan._keepalives {
                                    if let Some(seg) = keep.downcast_ref::<MockSegment>()
                                        && seg.unmapped.load(Ordering::Acquire)
                                    {
                                        race_violations.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                std::thread::yield_now();
                                for keep in &plan._keepalives {
                                    if let Some(seg) = keep.downcast_ref::<MockSegment>()
                                        && seg.unmapped.load(Ordering::Acquire)
                                    {
                                        race_violations.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                drop(plan);
                                completed_copies.fetch_add(1, Ordering::Relaxed);
                            } else {
                                fallbacks.fetch_add(1, Ordering::Relaxed);
                                std::thread::yield_now();
                            }
                        } else if let Some(pinned) = reg.get(k_src, gpu0) {
                            if let Some(seg) = pinned.keepalive_ref().downcast_ref::<MockSegment>()
                                && seg.unmapped.load(Ordering::Acquire)
                            {
                                race_violations.fetch_add(1, Ordering::Relaxed);
                            }
                            std::thread::yield_now();
                            if let Some(seg) = pinned.keepalive_ref().downcast_ref::<MockSegment>()
                                && seg.unmapped.load(Ordering::Acquire)
                            {
                                race_violations.fetch_add(1, Ordering::Relaxed);
                            }
                            drop(pinned);
                            completed_copies.fetch_add(1, Ordering::Relaxed);
                        } else {
                            fallbacks.fetch_add(1, Ordering::Relaxed);
                            std::thread::yield_now();
                        }
                    }
                });
            }

            // Rapidly register, expose, detach+drain, and mark unmapped across 200 cycles.
            for _ in 0..200 {
                let seg = Arc::new(MockSegment {
                    unmapped: AtomicBool::new(false),
                });
                let weak_any: Weak<dyn Any + Send + Sync> =
                    Arc::downgrade(&seg) as Weak<dyn Any + Send + Sync>;
                let r_src = reg.register(
                    k_src,
                    LiveDeviceBuffer::new_weak(
                        DeviceId(0),
                        gpu0,
                        0x1000_0000,
                        None,
                        4096,
                        weak_any,
                    ),
                );
                std::thread::yield_now();
                r_src.unregister_and_drain(None).expect("drain completes");
                // Simulates `cuMemUnmap`: must NEVER be observed true by any active copy.
                seg.unmapped.store(true, Ordering::Release);
            }

            stop.store(true, Ordering::Release);
        });

        assert_eq!(
            race_violations.load(Ordering::Acquire),
            0,
            "simulated cuMemUnmap must never observe an active LocalCopy or derive lease"
        );
        assert!(
            completed_copies.load(Ordering::Acquire) > 0,
            "stress test must exercise real concurrent acquisitions"
        );
        assert!(
            fallbacks.load(Ordering::Acquire) > 0,
            "stress test must exercise clean TransferServer fallback while retiring"
        );
    }

    #[test]
    fn weak_registration_skips_expired_owner_and_drain_timeout_refuses_unmap() {
        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x71; 16];
        let gpu1 = [0x72; 16];
        let k_src = Key([0x81; 32]);
        let k_dst = Key([0x82; 32]);

        let live_owner: Arc<dyn Any + Send + Sync> = Arc::new(1u64);
        let expired_owner: Arc<dyn Any + Send + Sync> = Arc::new(2u64);
        let dst_owner: Arc<dyn Any + Send + Sync> = Arc::new(3u64);

        let r_live = reg.register(
            k_src,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::downgrade(&live_owner),
            ),
        );
        let _r_expired = reg.register(
            k_src,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x9000_0000,
                None,
                4096,
                Arc::downgrade(&expired_owner),
            ),
        );
        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::downgrade(&dst_owner),
            ),
        );

        // Drop the newer epoch's owner; lookup must seamlessly skip it and resolve the live epoch.
        drop(expired_owner);
        let pinned = reg.get(k_src, gpu0).expect("live sibling resolves");
        assert_eq!(pinned.read_ptr(), 0x1000_0000);

        // With `pinned` still held, cancelling the epoch aborts `unregister_and_drain`
        // immediately, reporting `Err(1)` active lease rather than returning `Ok(())`.
        let cancel = CancelSignal::default();
        cancel.trigger();
        assert_eq!(r_live.unregister_and_drain(Some(&cancel)), Err(1));
        // Second detach is idempotent (already detached).
        assert_eq!(r_live.unregister_and_drain(Some(&cancel)), Ok(()));
        drop(pinned);
    }
}
