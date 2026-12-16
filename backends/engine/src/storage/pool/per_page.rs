//! Per-page metadata (`Pages.written` and `Pages.scales`) for appended KV cache classes.
//!
//! Kernels address the KV data arena, `written` flags (1 byte/page, `U8`), and E4M3 `scales`
//! (4 bytes/page, `F32`) with the same 32-bit `page_index = byte_offset / align`.
//!
//! - In single-arena (`WriteProtection::Off`) mode, each plane is a single linear
//!   [`ExclusiveStorage`] spanning `[0, region_bytes / align)` retained under the region's epoch.
//! - In dual-arena (`WriteProtection::Always`) mode, `ImmutableArena` (`[0, region_bytes)`) is
//!   shared across co-resident epochs while `MutableArena` (`[mut_va_start, mut_va_start +
//!   region_bytes)`) is strictly epoch-private (`column = 3`, own `epoch`). To prevent co-resident
//!   epochs' private `MutableArena` resets and writes from clobbering each other's live E4M3
//!   scales, `Arena` aligns `mut_va_start` to `(granularity / 4) * max_scaled_align` via a
//!   zero-physical-byte `SegmentKind::Guard` hole, and each E4M3 scale plane is mapped via
//!   [`ExclusiveStorage::segmented_many`] as `[shared ImmutableArena segment (region_epoch) |
//!   optional Guard (0 physical bytes) | epoch-private MutableArena segment (own_epoch)]`.
//!   `written` flags are never exported to `ScalePlane` or read by kernels and are kept
//!   epoch-private under `own_epoch` (with a zero-physical-byte `Guard` hole whenever the virtual
//!   guard gap spans a full VMM granularity).

use hlse_core::dual_pool::Subregion;
use platform::{
    Background, CopyBatch, DeviceId, DualMapping, Event, Lease, Recording, SegmentKind,
    SmCopyBatch, Stream,
};
use std::sync::Arc;
use tensor::{DType, Tensor};

use super::arena::ARENA;
use super::layout::{Appended, CacheLayout, MAX_ALIGN};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{
    CacheSegment, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};

/// Neutral FP8 E4M3 scale (`1.0f32`) as raw bits for 32-bit fills.
pub(crate) const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// Per-page metadata index layout for one appended KV class.
///
/// Validates that all virtual indices (`0..virtual_indices`) fit in signed 32-bit page table
/// entries (`0..=i32::MAX`) and signed 64-bit slot and byte offsets. In dual-arena mode, valid
/// indices live strictly in `[0, ro_pages)` (`ImmutableArena`) and
/// `[mut_index_base, mut_index_base + rw_pages)` (`MutableArena`); the guard range
/// `[ro_pages, mut_index_base)` is never accessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerPageLayout {
    /// Total virtual page indices exposed on `written` and `scales` tensors.
    pub virtual_indices: usize,
    /// Valid immutable-arena page count at `[0, ro_pages)` (`0` in single-arena mode).
    pub ro_pages: usize,
    /// Starting page index of `MutableArena` (`0` in single-arena mode).
    pub mut_index_base: usize,
    /// Valid mutable-arena page count at `[mut_index_base, mut_index_base + rw_pages)`.
    pub rw_pages: usize,
}

impl PerPageLayout {
    /// Validates a single-arena compact per-page index layout for `mut_pages` pages.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `granularity == 0`, or if the virtual index space exceeds
    /// signed 32-bit page table indices (`i32::MAX`), signed 64-bit cache slots (`i64::MAX`), or
    /// signed `i64` byte offsets.
    pub(crate) fn new(
        mut_pages: usize,
        align: u64,
        positions: u32,
        granularity: usize,
    ) -> Result<Self> {
        Self::validate_indices(0, 0, mut_pages, align, positions, granularity)
    }

    /// Validates a dual-arena per-page index layout with `ImmutableArena` pages `[0, ro_pages)`
    /// and `MutableArena` pages `[mut_index_base, mut_index_base + rw_pages)`.
    pub(crate) fn dual(
        ro_pages: usize,
        mut_index_base: usize,
        rw_pages: usize,
        align: u64,
        positions: u32,
        granularity: usize,
    ) -> Result<Self> {
        if mut_index_base < ro_pages {
            return Err(Error::Invalid(format!(
                "dual per-page mut_index_base ({mut_index_base}) precedes ro_pages ({ro_pages})"
            )));
        }
        Self::validate_indices(
            ro_pages,
            mut_index_base,
            rw_pages,
            align,
            positions,
            granularity,
        )
    }

    fn validate_indices(
        ro_pages: usize,
        mut_index_base: usize,
        rw_pages: usize,
        align: u64,
        positions: u32,
        granularity: usize,
    ) -> Result<Self> {
        if granularity == 0 {
            return Err(Error::Invalid(
                "per-page VMM granularity must be non-zero".into(),
            ));
        }

        let virtual_indices = mut_index_base
            .checked_add(rw_pages)
            .ok_or_else(|| Error::Invalid("virtual per-page index count overflows usize".into()))?;
        let v_u64 = virtual_indices as u64;
        // Page table entries are 32-bit indices read as signed `i32` by attention kernels (with
        // `NO_PAGE = u32::MAX` negative), so every valid page index must fit in `0..=i32::MAX`.
        if v_u64 > i32::MAX as u64 {
            return Err(Error::Invalid(format!(
                "virtual per-page index count {virtual_indices} exceeds i32::MAX"
            )));
        }
        if v_u64
            .checked_mul(u64::from(positions.max(1)))
            .is_none_or(|slots| slots > i64::MAX as u64)
        {
            return Err(Error::Invalid(format!(
                "virtual per-page slots ({virtual_indices} * {}) exceed i64::MAX",
                positions.max(1)
            )));
        }
        if v_u64
            .checked_mul(align.max(1))
            .is_none_or(|bytes| bytes > i64::MAX as u64)
        {
            return Err(Error::Invalid(format!(
                "virtual per-page byte span ({virtual_indices} * {}) exceeds i64::MAX",
                align.max(1)
            )));
        }

        Ok(Self {
            virtual_indices,
            ro_pages,
            mut_index_base,
            rw_pages,
        })
    }

    /// Total index length exposed on the per-page tensors.
    pub const fn indices(self) -> usize {
        self.virtual_indices
    }

    /// Whether this layout separates `ImmutableArena` (`[0, ro_pages)`) and `MutableArena`
    /// (`[mut_index_base, mut_index_base + rw_pages)`).
    pub const fn is_dual(self) -> bool {
        self.ro_pages > 0 || self.mut_index_base > 0
    }

    /// Validates that `[first, first + count)` lies wholly within a backed subregion (never inside
    /// an unmapped guard gap or past `virtual_indices`).
    pub(crate) fn check_range(self, first: u64, count: u64, what: &str) -> Result<()> {
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::Invalid(format!("per-page {what} range overflows u64")))?;
        if !self.is_dual() {
            if end > self.virtual_indices as u64 {
                return Err(Error::Invalid(format!(
                    "per-page {what} [{first}, {end}) exceeds {} indices",
                    self.virtual_indices
                )));
            }
            return Ok(());
        }
        let in_ro = end <= self.ro_pages as u64;
        let in_rw = first >= self.mut_index_base as u64 && end <= self.virtual_indices as u64;
        if !in_ro && !in_rw {
            return Err(Error::Invalid(format!(
                "per-page {what} [{first}, {end}) falls outside backed dual ranges \
                 ([0, {}) and [{}, {}))",
                self.ro_pages, self.mut_index_base, self.virtual_indices
            )));
        }
        Ok(())
    }
}

/// Page index span of one appended class's arena backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PerPageSpan {
    /// Single-arena mode (`WriteProtection::Off`): `[0, pages)`.
    Linear { pages: usize },
    /// Dual-arena mode (`WriteProtection::Always`): `ImmutableArena` `[0, ro_pages)` and
    /// `MutableArena` `[mut_index_base, mut_index_base + rw_pages)`.
    Dual {
        ro_pages: usize,
        mut_index_base: usize,
        rw_pages: usize,
    },
}

/// Device and Storage Server ownership parameters when opening per-page metadata.
pub(crate) struct Taken<'a> {
    pub(crate) device: DeviceId,
    pub(crate) peers: &'a [DeviceId],
    /// Epoch that owns shared `ImmutableArena` / single-arena segments (`None` when unsegmented).
    pub(crate) epoch: Option<u64>,
    /// Epoch of the rank opening this arena (keys epoch-private `MutableArena` scale segments and
    /// `written` flags in dual-arena mode).
    pub(crate) own_epoch: u64,
    pub(crate) owner: &'a dyn ExclusiveStorage,
    pub(crate) stream: &'a Stream,
}

/// Device backing for one appended class's per-page metadata.
enum PerPageBacking {
    /// Meta arena (no device storage).
    Meta,
    /// Device storage backed by [`ExclusiveStorage`] (`written` flags and per-part E4M3 `scales`).
    Device {
        device: DeviceId,
        indices: usize,
        /// Exact physical GPU bytes mapped across `written` and all `scales` planes (excluding any
        /// zero-physical-byte `SegmentKind::Guard` virtual holes).
        mapped_bytes: usize,
        written: Arc<Storage>,
        scales: Vec<Option<Arc<Storage>>>,
    },
}

/// One appended class's per-page state (`written` flags and per-part E4M3 `scales`).
pub(crate) struct PerPage {
    pub(crate) class: u8,
    pub(crate) layout: PerPageLayout,
    pub(crate) align: u64,
    /// Retained scale plane keys for `ImmutableArena` (or single-arena) `ScalePlane` handoffs,
    /// in the parts' order.
    scale_keys_ro: Vec<Option<(storage::Key, [u8; 16])>>,
    /// Retained scale plane keys for epoch-private `MutableArena` `ScalePlane` handoffs (identical
    /// to `scale_keys_ro` in single-arena mode), in the parts' order.
    scale_keys_rw: Vec<Option<(storage::Key, [u8; 16])>>,
    scaled_parts: Vec<bool>,
    backing: PerPageBacking,
}

impl PerPage {
    /// Returns the retained `(Key, gpu_uuid)` scale plane keys for `subregion` (`Mutable` uses the
    /// epoch-private `kv_rw` scale segment in dual-arena mode; `Immutable` and single-arena `None`
    /// use the shared `kv_ro` / single-arena scale plane).
    pub(crate) fn scale_keys_for(
        &self,
        subregion: Option<Subregion>,
    ) -> &[Option<(storage::Key, [u8; 16])>] {
        match subregion {
            Some(Subregion::Mutable) => &self.scale_keys_rw,
            Some(Subregion::Immutable) | None => &self.scale_keys_ro,
        }
    }

    /// Creates meta per-page state (no device memory) for appended class `class` over `span`.
    pub(crate) fn meta(
        class: u8,
        appended: &Appended,
        positions: u32,
        span: PerPageSpan,
    ) -> Result<Self> {
        let granularity = MAX_ALIGN as usize;
        let layout = match span {
            PerPageSpan::Linear { pages } => {
                PerPageLayout::new(pages, appended.align, positions, granularity)?
            }
            PerPageSpan::Dual {
                ro_pages,
                mut_index_base,
                rw_pages,
            } => PerPageLayout::dual(
                ro_pages,
                mut_index_base,
                rw_pages,
                appended.align,
                positions,
                granularity,
            )?,
        };
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();
        let parts_len = appended.parts.len();
        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys_ro: vec![None; parts_len],
            scale_keys_rw: vec![None; parts_len],
            scaled_parts,
            backing: PerPageBacking::Meta,
        })
    }

    /// Creates per-page state for appended class `class` over `mut_pages` pages (meta when
    /// `device` is `None`, or process-local device storage when `device` is `Some`, which the
    /// capability of background work it carries allocates).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the index bounds overflow.
    #[cfg(test)]
    pub(crate) fn new(
        class: u8,
        appended: &Appended,
        positions: u32,
        mut_pages: usize,
        device: Option<(&Background, DeviceId, &Stream)>,
    ) -> Result<Self> {
        let granularity = match &device {
            Some((background, dev, _)) => DualMapping::granularity(background, *dev)?,
            None => MAX_ALIGN as usize,
        };
        let layout = PerPageLayout::new(mut_pages, appended.align, positions, granularity)?;
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();

        let backing = match device {
            Some((background, dev, stream)) => {
                let mut init = Event::recording(stream);
                let written = Storage::exportable(background, dev, mut_pages.max(1), &[])?;
                if mut_pages > 0 {
                    let flags = written.lease().slice(0, mut_pages as u64)?;
                    init.join(platform::fill_u8(&flags, 0, stream)?)?;
                }
                let mut scales = Vec::with_capacity(scaled_parts.len());
                let mut mapped_bytes = written.bytes();
                for &scaled in &scaled_parts {
                    if !scaled {
                        scales.push(None);
                        continue;
                    }
                    let bytes = mut_pages.checked_mul(4).ok_or_else(|| {
                        Error::Invalid("per-page scale byte length overflows".into())
                    })?;
                    let storage = Storage::exportable(background, dev, bytes.max(4), &[])?;
                    if mut_pages > 0 {
                        let entries = storage.lease().slice(0, bytes as u64)?;
                        init.join(platform::fill_u32(&entries, UNIT_SCALE, stream)?)?;
                    }
                    mapped_bytes += storage.bytes();
                    scales.push(Some(storage));
                }
                init.wait()?;
                PerPageBacking::Device {
                    device: dev,
                    indices: mut_pages,
                    mapped_bytes,
                    written,
                    scales,
                }
            }
            None => PerPageBacking::Meta,
        };

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys_ro: vec![None; appended.parts.len()],
            scale_keys_rw: vec![None; appended.parts.len()],
            scaled_parts,
            backing,
        })
    }

    /// Creates per-page state for an arena backed by `taken`:
    /// - In [`PerPageSpan::Linear`] mode (`WriteProtection::Off`), `arena.written/{class}` and
    ///   each E4M3 part's `arena.scale/{class}/{part}` are requested in one batched
    ///   [`ExclusiveStorage::exclusive`] call under `taken.epoch` (`region_epoch`).
    /// - In [`PerPageSpan::Dual`] mode (`WriteProtection::Always`), `arena.written/{class}` is
    ///   allocated epoch-private under `taken.own_epoch` (using a zero-physical-byte `Guard` hole
    ///   when the virtual guard span exceeds one VMM granularity), and each E4M3 part's
    ///   `arena.scale/{class}/{part}` is mapped via [`ExclusiveStorage::segmented_many`] with
    ///   segment 0 (`column = 0`, `region_epoch`) shared across co-resident epochs for
    ///   `ImmutableArena`, an optional `Guard` hole (`0` physical bytes), and the final segment
    ///   (`column = 3`, `own_epoch`) strictly epoch-private for `MutableArena`.
    ///
    /// All initialization fills are joined into `init` so their leases stay alive until the caller
    /// waits on `init`.
    pub(crate) fn open_shared(
        background: &Background,
        class: u8,
        appended: &Appended,
        positions: u32,
        span: PerPageSpan,
        taken: &Taken<'_>,
        init: &mut Event<Recording>,
    ) -> Result<Self> {
        let granularity = DualMapping::granularity(background, taken.device)?;
        match span {
            PerPageSpan::Linear { pages } => Self::open_linear_shared(
                background,
                class,
                appended,
                positions,
                pages,
                granularity,
                taken,
                init,
            ),
            PerPageSpan::Dual {
                ro_pages,
                mut_index_base,
                rw_pages,
            } => Self::open_dual_shared(
                background,
                class,
                appended,
                positions,
                (ro_pages, mut_index_base, rw_pages),
                granularity,
                taken,
                init,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_linear_shared(
        background: &Background,
        class: u8,
        appended: &Appended,
        positions: u32,
        indices: usize,
        granularity: usize,
        taken: &Taken<'_>,
        init: &mut Event<Recording>,
    ) -> Result<Self> {
        let layout = PerPageLayout::new(indices, appended.align, positions, granularity)?;
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();
        let scale_bytes = indices
            .checked_mul(4)
            .ok_or_else(|| Error::Invalid("per-page scale byte length overflows".into()))?;

        let written_name = format!("{ARENA}.written/{class}");
        let mut names = Vec::with_capacity(1 + appended.parts.len());
        names.push((None, written_name, indices.max(1)));
        for (part, held) in appended.parts.iter().enumerate() {
            if held.scaled() {
                names.push((
                    Some(part),
                    format!("{ARENA}.scale/{class}/{part}"),
                    scale_bytes.max(4),
                ));
            }
        }
        let configs: Vec<ExclusiveConfig<'_>> = names
            .iter()
            .map(|(_, name, bytes)| ExclusiveConfig {
                name,
                device: taken.device,
                bytes: *bytes,
                access: taken.peers,
                epoch: taken.epoch,
            })
            .collect();

        let mut scale_keys = vec![None; appended.parts.len()];
        for ((part, _, _), config) in names.iter().zip(&configs) {
            if let Some(part) = part {
                scale_keys[*part] = taken.owner.key(config)?;
            }
        }

        let mut allocated = taken.owner.exclusive(background, &configs)?.into_iter();
        let (written, created) = allocated.next().ok_or_else(|| {
            Error::Invariant("a class's written flags' storage is missing".into())
        })?;
        // The fills span each storage's `indices` entries; the caller waits on `init` before a
        // reader addresses them, keeping every fill's lease alive until completion. State an
        // earlier epoch of the region created keeps its pages' flags and scales.
        if created && indices > 0 {
            let flags = written.lease().slice(0, indices as u64)?;
            init.join(platform::fill_u8(&flags, 0, taken.stream)?)?;
        }

        let mut mapped_bytes = written.bytes();
        let mut scales = vec![None; appended.parts.len()];
        for (part, _, _) in names.iter().skip(1) {
            let part = part.ok_or_else(|| Error::Invariant("expected scaled part index".into()))?;
            let (storage, created) = allocated
                .next()
                .ok_or_else(|| Error::Invariant("a scale plane's storage is missing".into()))?;
            if created && indices > 0 {
                let entries = storage.lease().slice(0, scale_bytes as u64)?;
                init.join(platform::fill_u32(&entries, UNIT_SCALE, taken.stream)?)?;
            }
            mapped_bytes += storage.bytes();
            scales[part] = Some(storage);
        }

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys_rw: scale_keys.clone(),
            scale_keys_ro: scale_keys,
            scaled_parts,
            backing: PerPageBacking::Device {
                device: taken.device,
                indices,
                mapped_bytes,
                written,
                scales,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn open_dual_shared(
        background: &Background,
        class: u8,
        appended: &Appended,
        positions: u32,
        (ro_pages, mut_index_base, rw_pages): (usize, usize, usize),
        granularity: usize,
        taken: &Taken<'_>,
        init: &mut Event<Recording>,
    ) -> Result<Self> {
        let layout = PerPageLayout::dual(
            ro_pages,
            mut_index_base,
            rw_pages,
            appended.align,
            positions,
            granularity,
        )?;
        let indices = layout.indices();
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();
        let ro_epoch = taken.epoch.unwrap_or(taken.own_epoch);

        // 1. Written flags (`arena.written/{class}`): strictly epoch-private (`own_epoch`) so
        //    co-resident epochs never clobber each other's live mutable-arena written flags. When
        //    the virtual guard span covers at least one full VMM granularity, bridge it with a
        //    zero-physical-byte `SegmentKind::Guard` segment.
        let written_name = format!("{ARENA}.written/{class}");
        let ro_w_end = ro_pages.max(1).next_multiple_of(granularity);
        let rw_w_start = (mut_index_base / granularity) * granularity;
        let rw_w_end = indices.max(1).next_multiple_of(granularity);
        let (written, written_mapped_bytes) = if rw_w_start > ro_w_end {
            let guard_len = rw_w_start - ro_w_end;
            let rw_len = rw_w_end - rw_w_start;
            let parts = [
                SegmentPart {
                    length: ro_w_end,
                    column: 0,
                    segment: CacheSegment {
                        epoch: taken.own_epoch,
                        ordinal: 0,
                        units: 0,
                    },
                    create: true,
                    kind: SegmentKind::ReadWrite,
                    local: true,
                },
                SegmentPart {
                    length: guard_len,
                    column: 2,
                    segment: CacheSegment {
                        epoch: taken.own_epoch,
                        ordinal: 0,
                        units: 0,
                    },
                    create: false,
                    kind: SegmentKind::Guard,
                    local: true,
                },
                SegmentPart {
                    length: rw_len,
                    column: 3,
                    segment: CacheSegment {
                        epoch: taken.own_epoch,
                        ordinal: 0,
                        units: 0,
                    },
                    create: true,
                    kind: SegmentKind::ReadWrite,
                    local: true,
                },
            ];
            let cfg = SegmentedConfig {
                name: &written_name,
                device: taken.device,
                parts: &parts,
                access: taken.peers,
                spares: &[],
            };
            let (storage, created) = taken.owner.segmented(background, &cfg)?;
            if created[0] && ro_pages > 0 {
                let flags = storage.lease().slice(0, ro_pages as u64)?;
                init.join(platform::fill_u8(&flags, 0, taken.stream)?)?;
            }
            if created[2] && rw_pages > 0 {
                let flags = storage
                    .lease()
                    .slice(mut_index_base as u64, rw_pages as u64)?;
                init.join(platform::fill_u8(&flags, 0, taken.stream)?)?;
            }
            (storage, ro_w_end + rw_len)
        } else {
            let cfg = ExclusiveConfig {
                name: &written_name,
                device: taken.device,
                bytes: indices.max(1),
                access: taken.peers,
                epoch: Some(taken.own_epoch),
            };
            let (storage, created) = taken
                .owner
                .exclusive(background, &[cfg])?
                .pop()
                .ok_or_else(|| {
                    Error::Invariant("a class's written flags' storage is missing".into())
                })?;
            if created {
                if ro_pages > 0 {
                    let flags = storage.lease().slice(0, ro_pages as u64)?;
                    init.join(platform::fill_u8(&flags, 0, taken.stream)?)?;
                }
                if rw_pages > 0 {
                    let flags = storage
                        .lease()
                        .slice(mut_index_base as u64, rw_pages as u64)?;
                    init.join(platform::fill_u8(&flags, 0, taken.stream)?)?;
                }
            }
            let bytes = storage.bytes();
            (storage, bytes)
        };

        // 2. E4M3 scale planes (`arena.scale/{class}/{part}`): split on the VMM-aligned
        //    `4 * mut_index_base` boundary so segment 0 (`column = 0`, `ro_epoch`) is live-shared
        //    across co-resident epochs for `ImmutableArena`, any guard gap costs 0 physical bytes,
        //    and the final segment (`column = 3`, `own_epoch`) is strictly epoch-private for
        //    `MutableArena` (preventing cross-epoch scale clobbering while exposing exact per-
        //    subregion `ScalePlane` keys for handoffs and `DeviceBufferRegistry` `LocalCopy`).
        let mut scale_keys_ro = vec![None; appended.parts.len()];
        let mut scale_keys_rw = vec![None; appended.parts.len()];
        let mut scales = vec![None; appended.parts.len()];
        let mut mapped_bytes = written_mapped_bytes;

        let scaled_indices: Vec<usize> = appended.scaled().collect();
        if !scaled_indices.is_empty() {
            let ro_s_raw = ro_pages
                .checked_mul(4)
                .ok_or_else(|| Error::Invalid("immutable scale byte length overflows".into()))?;
            let rw_s_raw = rw_pages
                .checked_mul(4)
                .ok_or_else(|| Error::Invalid("mutable scale byte length overflows".into()))?;
            let rw_s_offset = mut_index_base
                .checked_mul(4)
                .ok_or_else(|| Error::Invalid("mutable scale byte offset overflows".into()))?;
            let ro_s_bytes = ro_s_raw.max(4).next_multiple_of(granularity);
            let rw_s_bytes = rw_s_raw.max(4).next_multiple_of(granularity);
            if !rw_s_offset.is_multiple_of(granularity) || rw_s_offset < ro_s_bytes {
                return Err(Error::Invariant(format!(
                    "dual-arena E4M3 scale mutable offset {rw_s_offset} is not aligned to \
                     granularity {granularity} past immutable bytes {ro_s_bytes} (class {class})"
                )));
            }
            let guard_s_bytes = rw_s_offset - ro_s_bytes;
            let mut parts_template = Vec::with_capacity(3);
            parts_template.push(SegmentPart {
                length: ro_s_bytes,
                column: 0,
                segment: CacheSegment {
                    epoch: ro_epoch,
                    ordinal: 0,
                    units: 0,
                },
                create: true,
                kind: SegmentKind::ReadWrite,
                local: false,
            });
            if guard_s_bytes > 0 {
                parts_template.push(SegmentPart {
                    length: guard_s_bytes,
                    column: 2,
                    segment: CacheSegment {
                        epoch: taken.own_epoch,
                        ordinal: 0,
                        units: 0,
                    },
                    create: false,
                    kind: SegmentKind::Guard,
                    local: true,
                });
            }
            let rw_part_idx = parts_template.len();
            parts_template.push(SegmentPart {
                length: rw_s_bytes,
                column: 3,
                segment: CacheSegment {
                    epoch: taken.own_epoch,
                    ordinal: 0,
                    units: 0,
                },
                create: true,
                kind: SegmentKind::ReadWrite,
                local: false,
            });

            let plane_names: Vec<String> = scaled_indices
                .iter()
                .map(|&part| format!("{ARENA}.scale/{class}/{part}"))
                .collect();
            let configs: Vec<SegmentedConfig<'_>> = plane_names
                .iter()
                .map(|name| SegmentedConfig {
                    name,
                    device: taken.device,
                    parts: &parts_template,
                    access: taken.peers,
                    spares: &[],
                })
                .collect();

            for (&part, cfg) in scaled_indices.iter().zip(&configs) {
                scale_keys_ro[part] = taken.owner.segment_key(cfg, 0)?;
                scale_keys_rw[part] = taken.owner.segment_key(cfg, rw_part_idx)?;
            }

            let allocated = taken.owner.segmented_many(background, &configs)?;
            for (&part, (storage, created)) in scaled_indices.iter().zip(allocated) {
                if !storage.segment_mapped(0)? || !storage.segment_mapped(rw_part_idx)? {
                    return Err(Error::State(
                        "dual-arena E4M3 scale plane failed to map both immutable and mutable segments",
                    ));
                }
                if created[0] && ro_pages > 0 {
                    let entries = storage.lease().slice(0, ro_s_raw as u64)?;
                    init.join(platform::fill_u32(&entries, UNIT_SCALE, taken.stream)?)?;
                }
                if created[rw_part_idx] && rw_pages > 0 {
                    let entries = storage.lease().slice(rw_s_offset as u64, rw_s_raw as u64)?;
                    init.join(platform::fill_u32(&entries, UNIT_SCALE, taken.stream)?)?;
                }
                mapped_bytes += ro_s_bytes + rw_s_bytes;
                scales[part] = Some(storage);
            }
        }

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys_ro,
            scale_keys_rw,
            scaled_parts,
            backing: PerPageBacking::Device {
                device: taken.device,
                indices,
                mapped_bytes,
                written,
                scales,
            },
        })
    }

    pub(crate) fn indices(&self) -> usize {
        self.layout.indices()
    }

    pub(crate) fn layout(&self) -> PerPageLayout {
        self.layout
    }

    /// Exact physical bytes mapped for this class's per-page metadata (zero estimation, excluding
    /// any zero-physical-byte `SegmentKind::Guard` virtual holes).
    pub(crate) fn mapped_bytes(&self) -> usize {
        match &self.backing {
            PerPageBacking::Meta => 0,
            PerPageBacking::Device { mapped_bytes, .. } => *mapped_bytes,
        }
    }

    /// Kernel-facing `(written, scales)` tensors spanning `[0, indices)`.
    pub(crate) fn tensors(&self) -> Result<(Tensor, Vec<Option<Tensor>>)> {
        match &self.backing {
            PerPageBacking::Meta => {
                let indices = self.indices();
                // Non-null aligned meta addresses so planning walks satisfy native `hlse_plan`
                // checks without touching any address.
                let written = ops::meta_at(ops::allocator::ALIGNMENT, &[indices], DType::U8)?;
                let scales = self
                    .scaled_parts
                    .iter()
                    .map(|&scaled| match scaled {
                        true => Ok(Some(ops::meta_at(
                            ops::allocator::ALIGNMENT,
                            &[indices],
                            DType::F32,
                        )?)),
                        false => Ok(None),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((written, scales))
            }
            PerPageBacking::Device {
                device,
                indices,
                written,
                scales,
                ..
            } => {
                let dev = ops::cuda(device.0 as usize);
                // Preserve `Lease::reservation` on dual-arena segmented per-page metadata whose
                // table-indexed `[0, indices)` view spans `[ro, Guard, rw]`; single-arena
                // `Exclusive` storage still mints a direct `TraceId` identically to `slice`.
                let flags = written
                    .lease()
                    .narrow_reservation(written.address(), *indices as u64)?;
                // SAFETY: `flags` spans `indices` U8 entries owned by `written`.
                let written = unsafe { ops::external(&flags, &[*indices], DType::U8, &dev) }?;
                let scales = scales
                    .iter()
                    .map(|scale| {
                        scale
                            .as_ref()
                            .map(|storage| {
                                let entries = storage
                                    .lease()
                                    .narrow_reservation(storage.address(), 4 * *indices as u64)?;
                                // SAFETY: `entries` spans `indices` F32 entries owned by `storage`.
                                Ok(unsafe {
                                    ops::external(&entries, &[*indices], DType::F32, &dev)
                                }?)
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((written, scales))
            }
        }
    }

    /// The scales of field `part` (its index among the class's parts) of `count` pages, the
    /// first at page index `first` and each next `stride` indices on: the bytes of the field's
    /// scale plane from the first page's F32 to the last's, which a pitched copy of rows of one F32
    /// at a pitch of `4 · stride` bytes reads or writes. `None` for a meta arena, which holds no
    /// plane.
    ///
    /// # Errors
    ///
    /// A field the class keeps no scales of, or pages past the plane's indices.
    pub(crate) fn scale_rows(
        &self,
        part: usize,
        (first, stride, count): (u64, u64, u64),
    ) -> Result<Option<Lease>> {
        if !self.scaled_parts.get(part).copied().unwrap_or(false) {
            return Err(Error::Invalid(format!(
                "field {part} of class {} keeps no scales",
                self.class
            )));
        }
        let PerPageBacking::Device { scales, .. } = &self.backing else {
            return Ok(None);
        };
        let plane = scales[part].as_ref().ok_or_else(|| {
            Error::Invariant(format!(
                "field {part} of class {} keeps scales and has no plane",
                self.class
            ))
        })?;
        let spanned = count
            .checked_sub(1)
            .and_then(|last| last.checked_mul(stride))
            .and_then(|last| last.checked_add(1))
            .ok_or_else(|| Error::Invalid("a scale rows span of no page overflows".into()))?;
        self.layout.check_range(first, spanned, "scale rows")?;
        Ok(Some(plane.lease().slice(4 * first, 4 * spanned)?))
    }

    /// Validates `[first, first + count)` and returns `(written_flags_lease, scale_leases)` so
    /// callers can issue per-page resets outside `Mutex<KvStorage>` without holding the pool lock
    /// across CUDA driver calls. Returns `Ok(None)` for meta arenas or empty ranges.
    pub(crate) fn reset_leases(
        &self,
        first: usize,
        count: usize,
    ) -> Result<Option<(Lease, Vec<Lease>)>> {
        if count == 0 {
            return Ok(None);
        }
        self.layout
            .check_range(first as u64, count as u64, "reset")?;
        match &self.backing {
            PerPageBacking::Meta => Ok(None),
            PerPageBacking::Device {
                written, scales, ..
            } => {
                let flags = written.lease().slice(first as u64, count as u64)?;
                let mut scale_leases = Vec::new();
                for scale in scales.iter().flatten() {
                    scale_leases.push(scale.lease().slice(4 * first as u64, 4 * count as u64)?);
                }
                Ok(Some((flags, scale_leases)))
            }
        }
    }

    /// Resets `[first, first + count)` (`written = 0`, `scales = 1.0f32`).
    pub(crate) fn reset_run(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        let Some((flags, scale_leases)) = self.reset_leases(first, count)? else {
            return Ok(issued);
        };
        issued.join(platform::fill_u8(&flags, 0, stream)?)?;
        for entries in &scale_leases {
            issued.join(platform::fill_u32(entries, UNIT_SCALE, stream)?)?;
        }
        Ok(issued)
    }

    /// Resets every backed page of this class (`written = 0`, `scales = 1.0f32`), skipping any
    /// unmapped dual-arena virtual guard gap.
    pub(crate) fn reset_all(&self, stream: &Stream) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        if matches!(self.backing, PerPageBacking::Meta) {
            return Ok(issued);
        }
        if self.layout.is_dual() {
            if self.layout.ro_pages > 0 {
                issued.join(self.reset_run(0, self.layout.ro_pages, stream)?)?;
            }
            if self.layout.rw_pages > 0 {
                issued.join(self.reset_run(
                    self.layout.mut_index_base,
                    self.layout.rw_pages,
                    stream,
                )?)?;
            }
            return Ok(issued);
        }
        self.reset_run(0, self.layout.rw_pages, stream)
    }

    /// Validates `[first, first + count)` and returns the `written` flags lease so callers can
    /// mark pages written outside `Mutex<KvStorage>`. Returns `Ok(None)` for meta arenas or empty
    /// ranges.
    pub(crate) fn written_lease(&self, first: usize, count: usize) -> Result<Option<Lease>> {
        if count == 0 {
            return Ok(None);
        }
        self.layout
            .check_range(first as u64, count as u64, "mark_written")?;
        match &self.backing {
            PerPageBacking::Meta => Ok(None),
            PerPageBacking::Device { written, .. } => {
                Ok(Some(written.lease().slice(first as u64, count as u64)?))
            }
        }
    }

    /// Validates `block_offset` alignment and pushes the `written` flag lease(s) covering every
    /// layer page of one block of `appended` starting at unified arena byte offset `block_offset`
    /// onto `out` (one coalesced slice when layers are contiguous at `appended.align`).
    pub(crate) fn push_block_written_leases(
        &self,
        appended: &Appended,
        block_offset: u64,
        out: &mut Vec<Lease>,
    ) -> Result<()> {
        if !block_offset.is_multiple_of(appended.align) {
            return Err(Error::Invalid(format!(
                "block byte offset {block_offset} of class {} is not aligned to {}",
                self.class, appended.align
            )));
        }
        if appended.layers == 0 {
            return Ok(());
        }
        if appended.bytes == appended.align {
            let first = usize::try_from(block_offset / appended.align)
                .map_err(|_| Error::Invalid("block page index overflows usize".into()))?;
            if let Some(flags) = self.written_lease(first, appended.layers as usize)? {
                out.push(flags);
            }
        } else {
            for layer in 0..appended.layers {
                let first =
                    usize::try_from((block_offset + appended.layer_offset(layer)) / appended.align)
                        .map_err(|_| Error::Invalid("block page index overflows usize".into()))?;
                if let Some(flags) = self.written_lease(first, 1)? {
                    out.push(flags);
                }
            }
        }
        Ok(())
    }

    /// Marks `[first, first + count)` written (`1u8`).
    pub(crate) fn mark_written(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        let Some(flags) = self.written_lease(first, count)? else {
            return Ok(Event::recording(stream));
        };
        Ok(platform::fill_u8(&flags, 1, stream)?)
    }

    fn push_move_range_with(
        &self,
        target: u64,
        source: u64,
        count: u64,
        push: &mut impl FnMut(Lease, Lease) -> Result<()>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.layout.check_range(source, count, "move source")?;
        self.layout.check_range(target, count, "move target")?;
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Device {
                written, scales, ..
            } => {
                push(
                    written.lease().slice(target, count)?,
                    written.lease().slice(source, count)?,
                )?;
                let scale_bytes = count
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("scale range copy bytes overflow u64".into()))?;
                for scale in scales.iter().flatten() {
                    push(
                        scale.lease().slice(4 * target, scale_bytes)?,
                        scale.lease().slice(4 * source, scale_bytes)?,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Pushes coalesced per-page metadata copies for `count` contiguous pages
    /// (`source..source + count` -> `target..target + count`) onto `batch`.
    pub(crate) fn push_move_range(
        &self,
        batch: &mut CopyBatch,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<()> {
        self.push_move_range_with(target, source, count, &mut |dst, src| {
            batch.push(dst, src)?;
            Ok(())
        })
    }

    /// Pushes coalesced per-page metadata copies for `count` contiguous pages
    /// (`source..source + count` -> `target..target + count`) onto a shared [`SmCopyBatch`].
    pub(crate) fn push_sm_move_range(
        &self,
        batch: &mut SmCopyBatch,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<()> {
        self.push_move_range_with(target, source, count, &mut |dst, src| {
            batch.push(dst, src)?;
            Ok(())
        })
    }
}

/// Pushes matching appended-class per-page `written`/`scales` copies for an intra-arena block
/// move (`from_off -> to_off`, `bytes`) via `push_range(meta, target_idx, source_idx, count)`.
///
/// When `explicit_class` is `Some(class)`, routes strictly to that class; otherwise falls back to
/// matching classes whose block byte size and alignment agree with `(from_off, to_off, bytes)`.
pub(crate) fn push_matching_moves(
    layout: &CacheLayout,
    per_page: &[PerPage],
    explicit_class: Option<u8>,
    (from_off, to_off, bytes): (u64, u64, u64),
    mut push_range: impl FnMut(&PerPage, u64, u64, u64) -> Result<()>,
) -> Result<()> {
    for meta in per_page {
        if let Some(target_class) = explicit_class
            && meta.class != target_class
        {
            continue;
        }
        let Some((_, appended)) = layout.appended().find(|(class, _)| *class == meta.class) else {
            continue;
        };
        if appended.block_bytes() != bytes
            || !from_off.is_multiple_of(appended.align)
            || !to_off.is_multiple_of(appended.align)
        {
            continue;
        }
        if appended.bytes == appended.align && appended.layers > 0 {
            let source = from_off / appended.align;
            let target = to_off / appended.align;
            push_range(meta, target, source, u64::from(appended.layers))?;
        } else {
            for layer in 0..appended.layers {
                let offset = appended.layer_offset(layer);
                let source = (from_off + offset) / appended.align;
                let target = (to_off + offset) / appended.align;
                push_range(meta, target, source, 1)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::context::{ContextLayout, StateField};

    fn scaled_appended() -> (CacheLayout, Appended) {
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![1, 64],
        };
        let ctx =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout = CacheLayout::new(&[ctx], 64, DType::F8E4M3).unwrap();
        let appended = layout.appended().next().unwrap().1.clone();
        (layout, appended)
    }

    #[test]
    fn layout_validates_compact_indices() {
        let g = 2 << 20;

        assert_eq!(
            PerPageLayout::new(8192, 65536, 64, g).unwrap(),
            PerPageLayout {
                virtual_indices: 8192,
                ro_pages: 0,
                mut_index_base: 0,
                rw_pages: 8192,
            }
        );

        // Dual layout validates `[0, ro_pages)` and `[mut_index_base, mut_index_base + rw_pages)`
        // and refuses accesses landing in the unmapped `[ro_pages, mut_index_base)` guard gap.
        let dual = PerPageLayout::dual(256, 524_288, 256, 65536, 64, g).unwrap();
        assert!(dual.is_dual());
        assert_eq!(dual.indices(), 524_544);
        assert!(dual.check_range(0, 256, "ro").is_ok());
        assert!(dual.check_range(524_288, 256, "rw").is_ok());
        assert!(dual.check_range(255, 2, "guard_edge").is_err());
        assert!(dual.check_range(256, 1, "guard").is_err());
        assert!(dual.check_range(524_287, 2, "guard_hi").is_err());
        assert!(PerPageLayout::dual(512, 256, 512, 65536, 64, g).is_err());

        // High-capacity 4 KiB-aligned dual arenas whose flattened `I64` cache slots exceed both
        // `i32::MAX` and `u32::MAX` while page indices remain well within `i32::MAX`.
        for count in [40_813_056, 49_349_120, 67_109_376] {
            let layout = PerPageLayout::new(count, 4096, 64, g).unwrap();
            assert_eq!(layout.indices(), count);
        }

        // Zero granularity, indices > `i32::MAX`, or byte spans > `i64::MAX` are refused.
        assert!(PerPageLayout::new(1, 65536, 64, 0).is_err());
        assert!(PerPageLayout::new((i32::MAX as usize) + 1, 4096, 64, g).is_err());
        assert!(PerPageLayout::new(1 << 30, 1 << 34, 64, g).is_err());
    }

    #[test]
    fn meta_per_page_routes_matching_moves() {
        let (layout, appended) = scaled_appended();

        let meta = PerPage::new(0, &appended, layout.positions, 64, None).unwrap();
        assert_eq!(meta.indices(), 64);
        assert_eq!(meta.mapped_bytes(), 0);
        let (written, scales) = meta.tensors().unwrap();
        assert_eq!(written.shape().dims(), &[64]);
        assert_eq!(scales.len(), 2);
        assert!(scales.iter().all(Option::is_some));

        let mut moved = Vec::new();
        let block = appended.block_bytes();
        push_matching_moves(
            &layout,
            &[meta],
            Some(0),
            (0, block, block),
            |p, target, source, count| {
                moved.push((p.class, target, source, count));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].0, 0);
        assert_eq!(moved[0].3, u64::from(appended.layers));
    }

    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn device_per_page_writes_moves_and_resets_flags_and_scales_on_gpu() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use super::super::fault_probe;

            let (layout, appended) = scaled_appended();
            let device = DeviceId(0);
            let stream = Stream::with_least_priority(device).unwrap();
            let state = PerPage::new(
                0,
                &appended,
                layout.positions,
                64,
                Some((background, device, &stream)),
            )
            .unwrap();
            let (written, scales) = state.tensors().unwrap();
            let k_scales = scales[0].as_ref().unwrap();
            let w_op = ops::operand(&written).unwrap();
            let s_op = ops::operand(k_scales).unwrap();
            let w_lease = w_op.lease().unwrap();
            let s_lease = s_op.lease().unwrap();

            let src_idx = 5_u64;
            let dst_idx = 12_u64;
            let want_scale = 2.5_f32;
            fault_probe::write_u8(background, device, &stream, w_op.address() + src_idx, 1)
                .unwrap();
            fault_probe::write_u32(
                background,
                device,
                &stream,
                s_op.address() + src_idx * 4,
                want_scale.to_bits(),
            )
            .unwrap();

            let mut batch = CopyBatch::new();
            state
                .push_move_range(&mut batch, dst_idx, src_idx, 1)
                .unwrap();
            batch.submit(&stream).unwrap().wait().unwrap();

            let mut moved_flag = [0_u8; 1];
            platform::copy_to_host(
                background,
                &mut moved_flag,
                &w_lease.slice(dst_idx, 1).unwrap(),
                &stream,
            )
            .unwrap();
            assert_eq!(moved_flag, [1]);
            let mut moved_scale = [0_u8; 4];
            platform::copy_to_host(
                background,
                &mut moved_scale,
                &s_lease.slice(dst_idx * 4, 4).unwrap(),
                &stream,
            )
            .unwrap();
            assert_eq!(f32::from_le_bytes(moved_scale), want_scale);

            state
                .reset_run(dst_idx as usize, 1, &stream)
                .unwrap()
                .wait()
                .unwrap();
            platform::copy_to_host(
                background,
                &mut moved_flag,
                &w_lease.slice(dst_idx, 1).unwrap(),
                &stream,
            )
            .unwrap();
            assert_eq!(moved_flag, [0]);
            platform::copy_to_host(
                background,
                &mut moved_scale,
                &s_lease.slice(dst_idx * 4, 4).unwrap(),
                &stream,
            )
            .unwrap();
            assert_eq!(f32::from_le_bytes(moved_scale), 1.0_f32);
        });
    }
}
