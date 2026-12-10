//! In-process device buffer address registry for zero-IPC same-context P2P copies between
//! co-resident co-resident epochs inside one `hlse engine` host process.
//!
//! Each rank registers its mapped weight tensors and KV arena segments by `(Key, gpu_uuid)` with
//! an `Arc` keepalive token. When a sibling epoch in the same OS process derives weights
//! (`TP4 <-> TP2`) or executes a Storage Server delegated `Event::LocalCopy` for KV pre-copy /
//! switch-tail import, spans resolve directly to live `(DeviceId, u64)` device pointers with zero
//! IPC handle export/import and zero Transfer Server round-trips.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use platform::DeviceId;
use platform::runtime::CopyOp;
use service::lock;
use storage::protocol::{Region, Span};
use storage::{Key, Location};

/// Maximum time a VMM unmap, park, move, or rebind waits for in-flight in-process copies
/// referencing a retiring buffer registration to finish (`CopyTicket::wait()` + lease drop).
///
/// Matches `SplitRelease`'s `RETURN_BOUND`: if an asynchronous copy stream is wedged past this
/// bound, the caller refuses `cuMemUnmap` rather than unmapping live DMA memory.
pub(crate) const COPY_DRAIN_BOUND: Duration = Duration::from_secs(60);

/// Backing keepalive stored inside [`LiveDeviceBuffer`].
///
/// Owners that hold a [`BufferRegistration`] inside or alongside `Storage` (such as segmented KV
/// arenas and `WeightStore` mappings) register a [`Keepalive::Weak`] handle so the registry never
/// forms an `Arc` cycle or retains an unreferenced `Storage`, while every active copy upgrades it
/// to a strong `Arc` before any copy pointer leaves the registry.
#[derive(Clone)]
enum Keepalive {
    #[cfg(test)]
    Strong(Arc<dyn Any + Send + Sync>),
    Weak(Weak<dyn Any + Send + Sync>),
}

impl Keepalive {
    fn pin(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        match self {
            #[cfg(test)]
            Self::Strong(arc) => Some(Arc::clone(arc)),
            Self::Weak(weak) => weak.upgrade(),
        }
    }
}

/// A single live device-memory mapping registered inside the current `hlse engine` process.
#[derive(Clone)]
pub(crate) struct LiveDeviceBuffer {
    pub(crate) device: DeviceId,
    pub(crate) gpu: [u8; 16],
    /// Base device virtual address of the tensor or segment's readable bytes (or writable alias
    /// when `write_ptr` is `None`).
    pub(crate) ptr: u64,
    /// Optional base-private writable alias for hardware read-only (`DualReadOnly`) segments so
    /// destinations writing into `ImmutableArena` never fault on the RO VA.
    pub(crate) write_ptr: Option<u64>,
    pub(crate) bytes: u64,
    keepalive: Keepalive,
}

impl LiveDeviceBuffer {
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
            ptr,
            write_ptr,
            bytes,
            keepalive: Keepalive::Strong(keepalive),
        }
    }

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
            ptr,
            write_ptr,
            bytes,
            keepalive: Keepalive::Weak(keepalive),
        }
    }

    pub(crate) fn read_ptr(&self) -> u64 {
        self.ptr
    }

    pub(crate) fn write_ptr(&self) -> u64 {
        self.write_ptr.unwrap_or(self.ptr)
    }
}

/// Reference-counted active-copy tracker for one live entry in [`DeviceBufferRegistry`].
///
/// Every in-flight `LocalCopy` ([`ResolvedCopyPlan`]) or local weight derivation
/// ([`PinnedDeviceBuffer`]) acquires a [`BufferLeaseGuard`] under [`DeviceBufferRegistry::entries`]
/// before any device pointer leaves the registry. Unmapping paths detach the entry from `entries`
/// first (preventing any new acquisition) and then wait on this state OUTSIDE all locks until
/// `active == 0`.
struct BufferLeaseState {
    active: Mutex<usize>,
    drained: Condvar,
}

impl BufferLeaseState {
    fn new() -> Self {
        Self {
            active: Mutex::new(0),
            drained: Condvar::new(),
        }
    }

    fn acquire(self: &Arc<Self>) -> BufferLeaseGuard {
        let mut active = lock(&self.active);
        *active = active.saturating_add(1);
        drop(active);
        BufferLeaseGuard {
            state: Arc::clone(self),
        }
    }

    fn wait_drained(&self, bound: Duration) -> std::result::Result<(), usize> {
        let deadline = Instant::now() + bound;
        let mut active = lock(&self.active);
        loop {
            if *active == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(*active);
            }
            active = self
                .drained
                .wait_timeout(active, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// RAII lease guard held by an active in-process copy until its asynchronous GPU work completes
/// (`CopyTicket::wait()`).
struct BufferLeaseGuard {
    state: Arc<BufferLeaseState>,
}

impl Drop for BufferLeaseGuard {
    fn drop(&mut self) {
        let mut active = lock(&self.state.active);
        debug_assert!(*active > 0);
        *active = active.saturating_sub(1);
        let empty = *active == 0;
        drop(active);
        if empty {
            self.state.drained.notify_all();
        }
    }
}

/// Active pinned lease of one [`LiveDeviceBuffer`] returned by [`DeviceBufferRegistry::get`].
///
/// Field drop order is load-bearing: `_lease` drops BEFORE `_keepalive` so VMM drain waiters wake
/// only after the copy finished while the backing `Storage` is still alive.
pub(crate) struct PinnedDeviceBuffer {
    pub(crate) device: DeviceId,
    ptr: u64,
    pub(crate) bytes: u64,
    _lease: BufferLeaseGuard,
    _keepalive: Arc<dyn Any + Send + Sync>,
}

impl PinnedDeviceBuffer {
    pub(crate) fn read_ptr(&self) -> u64 {
        self.ptr
    }
}

/// Resolved linear or native 2D strided [`CopyOp`]s alongside active lease guards and keepalive
/// handles that pin every source and destination segment mapping until `CopyTicket::wait()`
/// finishes.
///
/// Field drop order is load-bearing: `_leases` drops BEFORE `_keepalives` so any VMM unmap waiting
/// on these registrations observes the completed copy while every backing `Storage` is still alive.
pub(crate) struct ResolvedCopyPlan {
    pub(crate) ops: Vec<CopyOp>,
    pub(crate) total_bytes: u64,
    _leases: Vec<BufferLeaseGuard>,
    _keepalives: Vec<Arc<dyn Any + Send + Sync>>,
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
    /// detached registrations has completed (`CopyTicket::wait()` + drop), up to `bound`.
    ///
    /// Returns `Ok(())` once `active == 0` for every detached entry, or `Err(remaining)` if any
    /// active copy failed to drain before `bound` (caller MUST NOT execute `cuMemUnmap` on error).
    pub(crate) fn wait(self, bound: Duration) -> std::result::Result<(), usize> {
        if self.leases.is_empty() {
            return Ok(());
        }
        let deadline = Instant::now() + bound;
        let mut remaining_total = 0usize;
        for lease in self.leases {
            let left = deadline.saturating_duration_since(Instant::now());
            if let Err(rem) = lease.wait_drained(left) {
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
            if let Some(keepalive) = entry.buffer.keepalive.pin() {
                let lease = entry.lease.acquire();
                return Some(PinnedDeviceBuffer {
                    device: entry.buffer.device,
                    ptr: entry.buffer.read_ptr(),
                    bytes: entry.buffer.bytes,
                    _lease: lease,
                    _keepalive: keepalive,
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
        let mut keepalives: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        let mut leases: Vec<BufferLeaseGuard> = Vec::new();
        let mut seen_tokens: HashSet<u64> = HashSet::new();
        let mut total_bytes = 0u64;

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

            let (src_token, src, src_keepalive) =
                entries.get(&(*src_key, *src_gpu)).and_then(|map| {
                    map.iter().rev().find_map(|(&token, entry)| {
                        entry
                            .buffer
                            .keepalive
                            .pin()
                            .map(|keepalive| (token, entry, keepalive))
                    })
                })?;

            // Prefer the newest live registration that exposes an explicit writable alias
            // (`write_ptr.is_some()`) over a newer read-only registration (`write_ptr: None`) for
            // the same `(key, gpu)` so a co-resident RO mapping cannot shadow a `DualReadOnly`
            // segment's writable alias and trigger an RO-VA DMA page fault. Plain RW buffers
            // (`write_ptr: None` on every entry) fall back to the newest live registration.
            let (dst_token, dst, dst_keepalive) =
                entries.get(&(*dst_key, *dst_gpu)).and_then(|map| {
                    map.iter()
                        .rev()
                        .filter(|(_, entry)| entry.buffer.write_ptr.is_some())
                        .find_map(|(&token, entry)| {
                            entry
                                .buffer
                                .keepalive
                                .pin()
                                .map(|keepalive| (token, entry, keepalive))
                        })
                        .or_else(|| {
                            map.iter().rev().find_map(|(&token, entry)| {
                                entry
                                    .buffer
                                    .keepalive
                                    .pin()
                                    .map(|keepalive| (token, entry, keepalive))
                            })
                        })
                })?;

            // Deduplicate keepalives and active lease guards by each registration's unique
            // monotonic `token` rather than casting fat `Arc<dyn Any>` pointers to `usize`.
            for (token, entry, keepalive) in [
                (src_token, src, src_keepalive),
                (dst_token, dst, dst_keepalive),
            ] {
                if seen_tokens.insert(token) {
                    leases.push(entry.lease.acquire());
                    keepalives.push(keepalive);
                }
            }

            let src_buf = &src.buffer;
            let dst_buf = &dst.buffer;
            let row_bytes = usize::try_from(span.bytes).ok()?;
            if span.rows == 0 {
                let src_end = span.source_offset.checked_add(span.bytes)?;
                let dst_end = span.destination_offset.checked_add(span.bytes)?;
                if src_end > src_buf.bytes || dst_end > dst_buf.bytes {
                    return None;
                }
                if row_bytes > 0 {
                    ops.push(CopyOp::linear(
                        src_buf.device,
                        src_buf.read_ptr().checked_add(span.source_offset)?,
                        dst_buf.device,
                        dst_buf.write_ptr().checked_add(span.destination_offset)?,
                        row_bytes,
                    ));
                    total_bytes = total_bytes.checked_add(span.bytes)?;
                }
            } else {
                let rows = usize::try_from(span.rows).ok()?;
                let src_pitch = usize::try_from(span.source_pitch).ok()?;
                let dst_pitch = usize::try_from(span.destination_pitch).ok()?;
                if rows > 1 && (src_pitch < row_bytes || dst_pitch < row_bytes) {
                    return None;
                }
                let last_row = span.rows.checked_sub(1)?;
                let src_span_bytes = last_row
                    .checked_mul(span.source_pitch)?
                    .checked_add(span.bytes)?;
                let dst_span_bytes = last_row
                    .checked_mul(span.destination_pitch)?
                    .checked_add(span.bytes)?;
                if span.source_offset.checked_add(src_span_bytes)? > src_buf.bytes
                    || span.destination_offset.checked_add(dst_span_bytes)? > dst_buf.bytes
                {
                    return None;
                }
                if row_bytes > 0 {
                    let span_bytes = span.bytes.checked_mul(span.rows)?;
                    let src_ptr = src_buf.read_ptr().checked_add(span.source_offset)?;
                    let dst_ptr = dst_buf.write_ptr().checked_add(span.destination_offset)?;
                    let copy_op = CopyOp {
                        src_device: src_buf.device,
                        src_ptr,
                        dst_device: dst_buf.device,
                        dst_ptr,
                        row_bytes,
                        rows,
                        src_pitch,
                        dst_pitch,
                    }
                    .normalized();
                    ops.push(copy_op);
                    total_bytes = total_bytes.checked_add(span_bytes)?;
                }
            }
        }

        Some(ResolvedCopyPlan {
            ops,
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

    /// Detaches this registration and blocks up to `bound` until every active copy referencing it
    /// has finished (`CopyTicket::wait()` + lease drop).
    pub(crate) fn unregister_and_drain(&self, bound: Duration) -> std::result::Result<(), usize> {
        self.detach().wait(bound)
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
        // Native 2D pitched span emits 1 strided CopyOp (never unrolled per row), while a
        // tightly-packed pitched span collapses automatically into 1 contiguous linear CopyOp.
        assert_eq!(plan.ops.len(), 3);
        assert_eq!(plan.total_bytes, 256 + 3 * 128 + 4 * 128);
        assert_eq!(
            plan.ops[0],
            CopyOp::linear(
                DeviceId(0),
                0x1000_0000 + 64,
                DeviceId(1),
                // Must write through `write_ptr` alias, never hardware-RO `ptr`.
                0x3000_0000 + 128,
                256,
            )
        );
        assert_eq!(
            plan.ops[1],
            CopyOp {
                src_device: DeviceId(0),
                src_ptr: 0x1000_0000 + 512,
                dst_device: DeviceId(1),
                dst_ptr: 0x3000_0000 + 1024,
                row_bytes: 128,
                rows: 3,
                src_pitch: 256,
                dst_pitch: 512,
            }
        );
        assert_eq!(
            plan.ops[2],
            CopyOp::linear(
                DeviceId(0),
                0x1000_0000 + 2048,
                DeviceId(1),
                0x3000_0000 + 4096,
                512,
            )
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
        assert_eq!(
            plan.ops,
            vec![CopyOp::linear(
                DeviceId(0),
                0x1000_0000 + 64,
                DeviceId(1),
                0x3000_0000 + 128,
                256,
            )]
        );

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
            drain.wait(COPY_DRAIN_BOUND).expect("active copy drains");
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
                            if let Some(seg) = pinned._keepalive.downcast_ref::<MockSegment>()
                                && seg.unmapped.load(Ordering::Acquire)
                            {
                                race_violations.fetch_add(1, Ordering::Relaxed);
                            }
                            std::thread::yield_now();
                            if let Some(seg) = pinned._keepalive.downcast_ref::<MockSegment>()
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
                r_src
                    .unregister_and_drain(COPY_DRAIN_BOUND)
                    .expect("drain completes");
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

        // With `pinned` still held, `unregister_and_drain` with a zero bound must refuse unmap
        // reporting `Err(1)` active lease rather than returning `Ok(())`.
        assert_eq!(r_live.unregister_and_drain(Duration::ZERO), Err(1));
        // Second detach is idempotent (already detached).
        assert_eq!(r_live.unregister_and_drain(Duration::ZERO), Ok(()));
        drop(pinned);
    }
}
