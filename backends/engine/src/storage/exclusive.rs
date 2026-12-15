//! Exclusive storage: device storage no other owner of the rank's scope uses, as its owner takes
//! it.
//!
//! An owner whose contents outlive the engine's process takes its storage through
//! [`ExclusiveStorage`] instead of allocating it: the cache planes, which are the memory of a
//! buffer pool region. Two things implement the interface. The rank's
//! [`StorageClient`](crate::storage::client::StorageClient) takes each storage at the host's
//! Storage Server, keyed by the region's memory and what fixes its shape, so every epoch that
//! names the region, and a restarted engine of the same scope, maps the same storage; every
//! one of them maps it writable, and the buffer pool keeps the blocks they write apart.
//! [`LocalStorage`] allocates the same storages in the process, where they end with it: the
//! form of a process that serves no deployment, such as a test or a tool.
//!
//! A segmented storage is one address range whose parts are retained apart, so part of it is
//! given back and created again while every address stays valid: the value and state planes of a
//! KV cache, which a sleep gives back and a wake restores.

use std::sync::Arc;

use platform::{Background, DeviceId, PendingRelease, SegmentKind, StreamFence};
use serde::{Deserialize, Serialize};
use storage::Key;

use crate::error::{Error, Result};
use crate::process::control::host::CancelSignal;
use crate::storage::allocation::Storage;

type DeferredReleaseFn = Box<dyn FnOnce(&Background) -> Result<()> + Send>;

/// Deferred segment teardown work produced by [`ExclusiveStorage::detach_segments_with_keys`].
///
/// Executes per-segment `cuMemUnmap`, awaits `cuMemRelease` on `cuda-reclaim`, drops Storage
/// Server retentions (`Request::Retain`), and updates `StorageClient`'s local ledger **outside**
/// `DualMapping`, `Arena::vmm_gate`, and `WeightBinding::restructure`.
#[must_use]
pub struct PendingKeyRelease {
    finish: Option<DeferredReleaseFn>,
}

impl PendingKeyRelease {
    /// A no-op release that requires no deferred work.
    pub(crate) fn ready() -> Self {
        Self { finish: None }
    }

    /// Wraps deferred out-of-lock teardown work.
    pub(crate) fn deferred(f: impl FnOnce(&Background) -> Result<()> + Send + 'static) -> Self {
        Self {
            finish: Some(Box::new(f)),
        }
    }

    /// Whether no deferred work remains.
    pub(crate) fn is_ready(&self) -> bool {
        self.finish.is_none()
    }

    /// Executes the deferred unmap, `cuMemRelease` wait, and Storage Server key release.
    pub(crate) fn finish(mut self, background: &Background) -> Result<()> {
        match self.finish.take() {
            Some(f) => f(background),
            None => Ok(()),
        }
    }
}

/// One segment of a rank's KV cache planes: an allocation of whole units on
/// every plane, which an epoch created and the Storage Server retains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheSegment {
    /// The epoch that created the segment's storage.
    pub epoch: u64,
    /// The segment's ordinal among those its epoch created.
    pub ordinal: u32,
    /// The units the segment holds.
    pub units: u32,
}

/// One run of a rank's device cache planes, as a copy between processes
/// addresses it: for each unit `u` in `first..first + count`, `bytes` bytes
/// at `offset + (u - first) * bytes` of the retained exclusive tensor `key`
/// on the GPU `gpu`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachePlaneRun {
    pub field: String,
    pub key: Key,
    pub gpu: [u8; 16],
    pub first: u32,
    pub count: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// One exclusive device storage an owner takes: its name, its device, its length and the epoch
/// of its region's memory, which key it at the Storage Server.
#[derive(Debug, Clone, Copy)]
pub struct ExclusiveConfig<'a> {
    /// The storage's name within the rank's scope, such as `prefix_cache.key.values`.
    pub name: &'a str,
    /// The device the storage is on.
    pub device: DeviceId,
    /// The storage's length in bytes.
    pub bytes: usize,
    /// Other local devices that address the storage.
    pub access: &'a [DeviceId],
    /// The epoch whose ranks created the memory of the region the storage belongs to, as the
    /// region's segment table states it (the epoch of its first segment): it keys the storage,
    /// so every epoch that maps the region maps the same storage. `None` for a storage of no
    /// segmented region, which the rank's own epoch keys.
    pub epoch: Option<u64>,
}

/// One exclusive device storage of segments, each part retained on its own ([`Storage::segmented`]).
#[derive(Debug, Clone, Copy)]
pub struct SegmentedConfig<'a> {
    /// The storage's name within the rank's scope; the part of segment `s` that column `c`
    /// holds is retained as `{name}#{c}/{s.ordinal}` of `s.epoch`.
    pub name: &'a str,
    /// The device the storage is on.
    pub device: DeviceId,
    /// The storage's parts in address order.
    pub parts: &'a [SegmentPart],
    /// Other local devices that address the storage.
    pub access: &'a [DeviceId],
    /// The lengths of the spare segments reserved after the parts, in address order: addresses
    /// no part holds, which the owner maps storage of its own process into while it needs it
    /// (`Storage::create_within`). Nothing retains or keys them, and no other process maps them.
    pub spares: &'a [usize],
}

impl SegmentedConfig<'_> {
    /// Each segment's `(length, SegmentKind)`, in address order: the parts' declared kinds, then
    /// the spares as [`SegmentKind::ReadWrite`].
    pub(crate) fn segments(&self) -> Vec<(usize, SegmentKind)> {
        self.parts
            .iter()
            .map(|part| (part.length, part.kind))
            .chain(
                self.spares
                    .iter()
                    .map(|&length| (length, SegmentKind::ReadWrite)),
            )
            .collect()
    }
}

/// One part of a segmented storage: what one column of a cache plane holds of one segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentPart {
    /// Bytes, a multiple of the allocation granularity.
    pub length: usize,
    /// The plane's column the part belongs to.
    pub column: u32,
    /// The segment: the epoch that created its storage and its ordinal there.
    pub segment: CacheSegment,
    /// Whether the part is created when its storage does not exist; one that is not is left
    /// unmapped, as a segment given back.
    pub create: bool,
    /// Access role of this segment in the [`platform::DualMapping`].
    pub kind: SegmentKind,
    /// Whether this segment is process-local (never keyed or retained at a Storage Server), such
    /// as ephemeral `MutableArena` segments and `Guard` holes.
    pub local: bool,
}

impl SegmentPart {
    /// Whether this part is retained at the Storage Server (neither `local` nor a `Guard` hole).
    pub(crate) fn is_retained(&self) -> bool {
        !self.local && self.kind != SegmentKind::Guard
    }
}

/// Where an owner of exclusive device storage takes it.
pub trait ExclusiveStorage {
    /// One storage per config, in order, mapped read-write, each with whether it was created
    /// for the owner.
    ///
    /// A created storage's contents are uninitialized, and its owner resets them. One that
    /// exists holds the finite values last written to it, which the owner keeps: another epoch
    /// that names the region may serve from them, and a restarted engine reads the pages they
    /// hold.
    fn exclusive(
        &self,
        background: &Background,
        configs: &[ExclusiveConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, bool)>>;

    /// Whether this owner allocates process-local storage rather than Storage Server-retained
    /// storage shared across epochs.
    fn is_local(&self) -> bool {
        false
    }

    /// The key the Storage Server retains the storage of `config` under and the UUID of its
    /// GPU, which a copy between processes names it by; `None` for storage local to the
    /// process.
    fn key(&self, config: &ExclusiveConfig<'_>) -> Result<Option<(Key, [u8; 16])>>;

    /// The segmented storage of `config`, with, for each part, whether it was created for the
    /// owner (its contents are uninitialized).
    ///
    /// A part left unmapped ([`Storage::segment_mapped`]) is one whose `create` is unset and
    /// whose storage does not exist.
    fn segmented(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
    ) -> Result<(Arc<Storage>, Vec<bool>)>;

    /// Requests one coalesced exact reclaim on `device` before mapping shared segments if
    /// `bytes` of local segment storage exceeds the device's current free quota. Implementations
    /// not backed by a Storage Server leave this a no-op.
    fn pre_reclaim(&self, _device: DeviceId, _bytes: u64) -> Result<()> {
        Ok(())
    }

    /// Takes multiple segmented storages (such as a KV cache's key and value planes) together so
    /// implementations backed by a Storage Server can import their device VMM mappings in
    /// parallel across planes.
    fn segmented_many(
        &self,
        background: &Background,
        configs: &[SegmentedConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, Vec<bool>)>> {
        configs
            .iter()
            .map(|config| self.segmented(background, config))
            .collect()
    }

    /// The key the Storage Server retains part `index` of `config` under and the UUID of its
    /// GPU, whether the part is mapped or not; `None` for storage local to the process.
    ///
    /// # Errors
    ///
    /// When `config` has no part `index`.
    fn segment_key(
        &self,
        config: &SegmentedConfig<'_>,
        index: usize,
    ) -> Result<Option<(Key, [u8; 16])>>;

    /// Gives back the storage of the parts `segments` of the storage taken for `config`: they
    /// are unmapped here at once, and their storage is freed once no other process maps it.
    ///
    /// Requires a [`StreamFence`] proving all GPU stream accesses to `segments` have completed
    /// (or never started).
    fn release_segments(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        fence: &StreamFence,
    ) -> Result<()>;

    /// Unmaps and releases the mapped parts `segments`, and drops the retained Storage Server keys
    /// for BOTH `segments` and `key_parts` (whose CUDA handles were already released from the
    /// parked free pool without touching any mapped VA slot) in a single retention update.
    ///
    /// The keys are dropped once the handles of `segments` are back at the driver. The caller
    /// has awaited the return of the handles of `key_parts`
    /// ([`crate::storage::allocation::await_returned`]) before it calls this.
    fn release_segments_with_keys(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        _key_parts: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        self.release_segments(background, config, storage, segments, fence)
    }

    /// Detaches mapped segments `segments` from `storage` in host memory (zero `cuMemUnmap` or
    /// Storage Server RPCs under VMM/structural locks) and returns a [`PendingKeyRelease`] that
    /// executes `cuMemUnmap`, awaits `cuMemRelease` for both `parked_returned` and `segments`, and
    /// drops Storage Server retentions for `key_parts` once locks are released.
    fn detach_segments_with_keys(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Arc<Storage>,
        (segments, key_parts): (&[usize], &[usize]),
        parked_returned: Option<PendingRelease<usize>>,
        fence: &StreamFence,
    ) -> Result<PendingKeyRelease> {
        if let Some(parked_returned) = parked_returned {
            let _ = crate::storage::allocation::await_returned(background, parked_returned)?;
        }
        self.release_segments_with_keys(background, config, storage, segments, key_parts, fence)?;
        Ok(PendingKeyRelease::ready())
    }

    /// Gives back the storage of the parts `segments` across all `(config, storage)` planes
    /// together, allowing implementations backed by a Storage Server to release every plane's
    /// keys in one retention update instead of one per plane.
    fn release_many(
        &self,
        background: &Background,
        releases: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        for &(config, storage) in releases {
            self.release_segments(background, config, storage, segments, fence)?;
        }
        Ok(())
    }

    /// Creates the parts `segments` of the storage taken for `config` again, at their
    /// addresses; their contents are uninitialized.
    fn restore_segments(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        let pairs: Vec<(usize, usize)> = segments.iter().map(|&idx| (idx, idx)).collect();
        self.restore_segments_at(background, config, storage, &pairs)
    }

    /// Creates each `(part_idx, vmm_slot)` pair of `config`: `part_idx` names the Storage Server
    /// tensor metadata in `config.parts`, while `vmm_slot` is the unmapped virtual slot in
    /// `storage` where the freshly created physical memory is mapped (and registered). Separating
    /// the two lets parked dual-arena restores allocate under a free lower `part_idx` while
    /// staging strictly through an unmapped upper `DualVmm` virtual slot `[mapped..capacity)`.
    fn restore_segments_at(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        pairs: &[(usize, usize)],
    ) -> Result<()>;

    /// Creates the parts `segments` across all `(config, storage)` planes together, allowing
    /// Storage-Server-backed implementations to publish every plane's parts in one atomic `put`
    /// so a mid-grow crash cannot leave one plane published without the other.
    fn restore_many(
        &self,
        background: &Background,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        for &(config, storage) in restores {
            self.restore_segments(background, config, storage, segments)?;
        }
        Ok(())
    }

    /// Zero-copy maps existing retained segment parts `segments` from shared storage without
    /// allocating new physical memory or zeroing their contents. Returns the length of the
    /// contiguous leading prefix of `segments` that existed and was mapped.
    fn import_existing_segments(
        &self,
        _background: &Background,
        _config: &SegmentedConfig<'_>,
        _storage: &Storage,
        _segments: &[usize],
    ) -> Result<usize> {
        Ok(0)
    }
}

/// Exclusive storage a process allocates for itself, which ends with it.
#[derive(Clone, Default)]
pub struct LocalStorage {
    cancel: Option<Arc<CancelSignal>>,
}

impl LocalStorage {
    /// Creates a process-local exclusive storage allocator with an explicit epoch cancellation
    /// signal propagated into its segmented storages and arena extents.
    pub(crate) fn with_cancel(cancel: Option<Arc<CancelSignal>>) -> Self {
        Self { cancel }
    }

    fn create_part(
        background: &Background,
        storage: &Storage,
        index: usize,
        part: &SegmentPart,
    ) -> Result<()> {
        if part.local {
            storage.create_segment_local(background, index)
        } else {
            storage.create_segment(background, index)?;
            Ok(())
        }
    }
}

impl ExclusiveStorage for LocalStorage {
    fn is_local(&self) -> bool {
        true
    }

    fn exclusive(
        &self,
        background: &Background,
        configs: &[ExclusiveConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, bool)>> {
        configs
            .iter()
            .map(|config| {
                let storage =
                    Storage::exportable(background, config.device, config.bytes, config.access)?;
                Ok((storage, true))
            })
            .collect()
    }

    fn key(&self, _config: &ExclusiveConfig<'_>) -> Result<Option<(Key, [u8; 16])>> {
        Ok(None)
    }

    fn segmented(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
    ) -> Result<(Arc<Storage>, Vec<bool>)> {
        let storage = Storage::segmented(
            background,
            config.device,
            &config.segments(),
            config.access,
            None,
            self.cancel.clone(),
        )?;
        let mut created = vec![false; config.parts.len()];
        for (index, part) in config.parts.iter().enumerate() {
            if !part.create || part.kind == SegmentKind::Guard {
                continue;
            }
            Self::create_part(background, &storage, index, part)?;
            created[index] = true;
        }

        Ok((storage, created))
    }

    fn segment_key(
        &self,
        config: &SegmentedConfig<'_>,
        index: usize,
    ) -> Result<Option<(Key, [u8; 16])>> {
        if index >= config.parts.len() {
            return Err(Error::Invalid(format!(
                "{} has no part {index}",
                config.name
            )));
        }
        Ok(None)
    }

    fn release_segments(
        &self,
        background: &Background,
        _config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        fence: &StreamFence,
    ) -> Result<()> {
        // No Storage Server hears of a process-local give-back, so nothing waits for the
        // handles' return to the driver.
        let permit = storage.prepare_unmap(segments.to_vec(), true, fence)?;
        storage
            .release_segments(background, permit)?
            .into_detached();
        Ok(())
    }

    fn detach_segments_with_keys(
        &self,
        _background: &Background,
        _config: &SegmentedConfig<'_>,
        storage: &Arc<Storage>,
        (segments, _key_parts): (&[usize], &[usize]),
        parked_returned: Option<PendingRelease<usize>>,
        fence: &StreamFence,
    ) -> Result<PendingKeyRelease> {
        let detached = if segments.is_empty() {
            None
        } else {
            let permit = storage.prepare_unmap(segments.to_vec(), true, fence)?;
            Some(storage.detach_release_segments(permit)?)
        };
        if detached.is_none() && parked_returned.is_none() {
            return Ok(PendingKeyRelease::ready());
        }
        Ok(PendingKeyRelease::deferred(move |background| {
            if let Some(parked_returned) = parked_returned {
                parked_returned.into_detached();
            }
            if let Some(detached) = detached {
                detached.execute_and_release(background)?.into_detached();
            }
            Ok(())
        }))
    }

    fn restore_segments_at(
        &self,
        background: &Background,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        for &(part_idx, vmm_slot) in pairs {
            let part = config
                .parts
                .get(part_idx)
                .ok_or_else(|| Error::Invalid(format!("{} has no part {part_idx}", config.name)))?;
            if part.kind == SegmentKind::Guard {
                continue;
            }
            Self::create_part(background, storage, vmm_slot, part)?;
        }
        Ok(())
    }
}
