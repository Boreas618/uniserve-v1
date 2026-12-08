//! In-process device buffer address registry for zero-IPC same-context P2P copies between
//! co-resident `EpochSlot`s inside one `hlse engine` host process.
//!
//! Each rank registers its mapped weight tensors and KV arena segments by `(Key, gpu_uuid)` with
//! an `Arc` keepalive token. When a sibling epoch in the same OS process derives weights
//! (`TP4 <-> TP2`) or executes a Storage Server delegated `Event::LocalCopy` for KV pre-copy /
//! switch-tail import, spans resolve directly to live `(DeviceId, u64)` device pointers with zero
//! IPC handle export/import and zero Transfer Server round-trips.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use platform::DeviceId;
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

/// One resolved linear device-to-device copy operation ready for `CopyEngine::submit_ops`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedLinearOp {
    pub(crate) src_device: DeviceId,
    pub(crate) src_ptr: u64,
    pub(crate) dst_device: DeviceId,
    pub(crate) dst_ptr: u64,
    pub(crate) bytes: usize,
}

/// Resolved spans alongside keepalive handles that pin every source and destination backing
/// storage until the asynchronous copy ticket completes.
pub(crate) struct ResolvedCopyPlan {
    pub(crate) ops: Vec<ResolvedLinearOp>,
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
        let mut seen_keepalives: HashMap<usize, ()> = HashMap::new();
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

            let src = entries
                .get(&(*src_key, *src_gpu))
                .and_then(|map| map.values().next_back())?;
            let dst = entries
                .get(&(*dst_key, *dst_gpu))
                .and_then(|map| map.values().next_back())?;

            for buf in [src, dst] {
                let id = Arc::as_ptr(&buf.keepalive).cast::<()>() as usize;
                if seen_keepalives.insert(id, ()).is_none() {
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
                    ops.push(ResolvedLinearOp {
                        src_device: src.device,
                        src_ptr: src.read_ptr().checked_add(span.source_offset)?,
                        dst_device: dst.device,
                        dst_ptr: dst.write_ptr().checked_add(span.destination_offset)?,
                        bytes: row_bytes,
                    });
                    total_bytes = total_bytes.checked_add(span.bytes)?;
                }
            } else {
                let rows = span.rows;
                let last_row = rows.checked_sub(1)?;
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
                    for row in 0..rows {
                        let s_off = span
                            .source_offset
                            .checked_add(row.checked_mul(span.source_pitch)?)?;
                        let d_off = span
                            .destination_offset
                            .checked_add(row.checked_mul(span.destination_pitch)?)?;
                        ops.push(ResolvedLinearOp {
                            src_device: src.device,
                            src_ptr: src.read_ptr().checked_add(s_off)?,
                            dst_device: dst.device,
                            dst_ptr: dst.write_ptr().checked_add(d_off)?,
                            bytes: row_bytes,
                        });
                        total_bytes = total_bytes.checked_add(span.bytes)?;
                    }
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

/// Returns the process-wide [`DeviceBufferRegistry`] shared by all co-resident `EpochSlot`s
/// inside this `hlse engine` host.
pub(crate) fn host_buffers() -> &'static Arc<DeviceBufferRegistry> {
    static HOST_BUFFERS: OnceLock<Arc<DeviceBufferRegistry>> = OnceLock::new();
    HOST_BUFFERS.get_or_init(|| Arc::new(DeviceBufferRegistry::new()))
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

        let plan = reg
            .resolve_spans(&[linear, pitched])
            .expect("plan resolves");
        assert_eq!(plan.ops.len(), 4);
        assert_eq!(plan.total_bytes, 256 + 3 * 128);
        assert_eq!(
            plan.ops[0],
            ResolvedLinearOp {
                src_device: DeviceId(0),
                src_ptr: 0x1000_0000 + 64,
                dst_device: DeviceId(1),
                // Must write through `write_ptr` alias, never hardware-RO `ptr`.
                dst_ptr: 0x3000_0000 + 128,
                bytes: 256,
            }
        );
        assert_eq!(plan.ops[1].src_ptr, 0x1000_0000 + 512);
        assert_eq!(plan.ops[1].dst_ptr, 0x3000_0000 + 1024);
        assert_eq!(plan.ops[3].src_ptr, 0x1000_0000 + 512 + 2 * 256);
        assert_eq!(plan.ops[3].dst_ptr, 0x3000_0000 + 1024 + 2 * 512);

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
}
