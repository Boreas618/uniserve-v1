//! In-process device buffer address registry for zero-IPC same-context P2P copies between
//! co-resident `EpochSlot`s inside one `hlse engine` host process.
//!
//! Each rank registers its mapped weight tensors and KV arena segments by `(Key, gpu_uuid)` with
//! an `Arc` keepalive token. When a sibling epoch in the same OS process derives weights
//! (`TP4 <-> TP2`) or executes a Storage Server delegated `Event::LocalCopy` for KV pre-copy /
//! switch-tail import, spans resolve directly to live `(DeviceId, u64)` device pointers with zero
//! IPC handle export/import and zero Transfer Server round-trips.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use platform::DeviceId;
use platform::runtime::CopyOp;
use service::lock;
use storage::protocol::{Region, Span};
use storage::{Key, Location};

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
    keepalive: Arc<dyn Any + Send + Sync>,
}

impl LiveDeviceBuffer {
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
            keepalive,
        }
    }

    pub(crate) fn read_ptr(&self) -> u64 {
        self.ptr
    }

    pub(crate) fn write_ptr(&self) -> u64 {
        self.write_ptr.unwrap_or(self.ptr)
    }
}

/// Resolved linear or native 2D strided [`CopyOp`]s alongside keepalive handles that pin every
/// source and destination backing storage until the asynchronous copy ticket completes.
pub(crate) struct ResolvedCopyPlan {
    pub(crate) ops: Vec<CopyOp>,
    pub(crate) total_bytes: u64,
    _keepalives: Vec<Arc<dyn Any + Send + Sync>>,
}

/// Process-wide registry mapping `(Key, gpu_uuid)` to live in-process device buffers across all
/// active `EpochSlot`s.
///
/// Multiple epochs mapping the same read-only weight or shared `kv_ro` segment each register under
/// their own monotonic token so retiring an earlier epoch unregisters only its token without
/// removing the surviving epoch's mapping.
type BufferEntryMap = HashMap<(Key, [u8; 16]), BTreeMap<u64, LiveDeviceBuffer>>;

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
    pub(crate) fn register_raw(&self, key: Key, buffer: LiveDeviceBuffer) -> u64 {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        let mut entries = lock(&self.entries);
        entries
            .entry((key, buffer.gpu))
            .or_default()
            .insert(token, buffer);
        token
    }

    /// Registers `buffer` and returns an RAII guard that removes this registration on drop.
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
        }
    }

    /// Removes the specific registration `token` under `(key, gpu)`.
    pub(crate) fn unregister(&self, key: Key, gpu: [u8; 16], token: u64) {
        let mut entries = lock(&self.entries);
        if let Some(map) = entries.get_mut(&(key, gpu)) {
            map.remove(&token);
            if map.is_empty() {
                entries.remove(&(key, gpu));
            }
        }
    }

    /// Looks up any live registration for `(key, gpu)`, cloning its `Arc` keepalive so the caller
    /// holds the mapping pinned across asynchronous device copies.
    pub(crate) fn get(&self, key: Key, gpu: [u8; 16]) -> Option<LiveDeviceBuffer> {
        let entries = lock(&self.entries);
        entries
            .get(&(key, gpu))
            .and_then(|map| map.values().next_back().cloned())
    }

    /// Returns the total number of distinct `(Key, gpu)` entries currently registered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        lock(&self.entries).len()
    }

    /// Resolves every span in `spans` against this process's live device buffers, validating exact
    /// byte bounds for both linear (`rows == 0`) and 2D pitched (`rows > 0`) spans.
    ///
    /// Returns `None` if ANY span names a non-device region, an unregistered `(Key, gpu)` (such as
    /// a cross-binary process or unmapped segment), or overflows bounds, signalling the caller to
    /// fall back to the Transfer Server cleanly.
    pub(crate) fn resolve_spans(&self, spans: &[Span]) -> Option<ResolvedCopyPlan> {
        let mut ops = Vec::with_capacity(spans.len());
        let mut keepalives: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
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

            let (&src_token, src) = entries
                .get(&(*src_key, *src_gpu))
                .and_then(|map| map.iter().next_back())?;
            // Prefer the newest registration that exposes an explicit writable alias
            // (`write_ptr.is_some()`) over a newer read-only registration (`write_ptr: None`) for
            // the same `(key, gpu)` so a co-resident RO mapping cannot shadow a `DualReadOnly`
            // segment's writable alias and trigger an RO-VA DMA page fault. Plain RW buffers
            // (`write_ptr: None` on every entry) fall back to the newest registration.
            let (&dst_token, dst) = entries.get(&(*dst_key, *dst_gpu)).and_then(|map| {
                map.iter()
                    .rev()
                    .find(|(_, buf)| buf.write_ptr.is_some())
                    .or_else(|| map.iter().next_back())
            })?;

            // Deduplicate keepalives by each registration's unique monotonic `token` rather than
            // casting fat `Arc<dyn Any>` pointers to `usize`.
            for (token, buf) in [(src_token, src), (dst_token, dst)] {
                if seen_tokens.insert(token) {
                    keepalives.push(Arc::clone(&buf.keepalive));
                }
            }

            let row_bytes = usize::try_from(span.bytes).ok()?;
            if span.rows == 0 {
                let src_end = span.source_offset.checked_add(span.bytes)?;
                let dst_end = span.destination_offset.checked_add(span.bytes)?;
                if src_end > src.bytes || dst_end > dst.bytes {
                    return None;
                }
                if row_bytes > 0 {
                    ops.push(CopyOp::linear(
                        src.device,
                        src.read_ptr().checked_add(span.source_offset)?,
                        dst.device,
                        dst.write_ptr().checked_add(span.destination_offset)?,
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
                if span.source_offset.checked_add(src_span_bytes)? > src.bytes
                    || span.destination_offset.checked_add(dst_span_bytes)? > dst.bytes
                {
                    return None;
                }
                if row_bytes > 0 {
                    let span_bytes = span.bytes.checked_mul(span.rows)?;
                    let src_ptr = src.read_ptr().checked_add(span.source_offset)?;
                    let dst_ptr = dst.write_ptr().checked_add(span.destination_offset)?;
                    let copy_op = if rows == 1 {
                        CopyOp::linear(src.device, src_ptr, dst.device, dst_ptr, row_bytes)
                    } else if src_pitch == row_bytes
                        && dst_pitch == row_bytes
                        && let Some(total) = row_bytes.checked_mul(rows)
                    {
                        CopyOp::linear(src.device, src_ptr, dst.device, dst_ptr, total)
                    } else {
                        CopyOp {
                            src_device: src.device,
                            src_ptr,
                            dst_device: dst.device,
                            dst_ptr,
                            row_bytes,
                            rows,
                            src_pitch,
                            dst_pitch,
                        }
                    };
                    ops.push(copy_op);
                    total_bytes = total_bytes.checked_add(span_bytes)?;
                }
            }
        }

        Some(ResolvedCopyPlan {
            ops,
            total_bytes,
            _keepalives: keepalives,
        })
    }
}

/// RAII handle unregistering one buffer mapping from [`DeviceBufferRegistry`] when dropped.
pub(crate) struct BufferRegistration {
    registry: Arc<DeviceBufferRegistry>,
    key: Key,
    gpu: [u8; 16],
    token: u64,
}

impl Drop for BufferRegistration {
    fn drop(&mut self) {
        self.registry.unregister(self.key, self.gpu, self.token);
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
}
