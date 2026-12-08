//! 2 MiB VMM-aligned per-page metadata (`Pages.written` and `Pages.scales`) for appended KV cache
//! classes.
//!
//! Immutable page indices `[0, immut_pages)` reside in a [`SegmentKind::DualReadOnly`] segment
//! (hardware RO to kernels, writable only by the base via `Lease<ReadWrite>`); any unbacked gap up to
//! `mutable_index_base` is a zero-byte [`SegmentKind::Guard`] hole; and mutable indices
//! `[mutable_index_base, virtual_indices)` reside in a [`SegmentKind::ReadWrite`] segment,
//! flanked by leading and trailing [`SegmentKind::Guard`] holes. Zero kernel interface changes
//! are required.

use std::sync::Arc;

use platform::{
    CopyBatch, DeviceId, DualMapping, Event, Lease, ReadWrite, Recording, SegmentKind, SmCopyBatch,
    Stream,
};
use tensor::{DType, Tensor};

use super::arena::ARENA;
use super::layout::{Appended, MAX_ALIGN};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{ExclusiveConfig, ExclusiveStorage};

/// Neutral FP8 E4M3 scale (`1.0f32`) as raw bits for 32-bit fills.
pub(crate) const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// 2 MiB VMM-aligned per-page metadata layout for one appended KV class.
///
/// Alignment invariant: for U8 `written` (1 byte/page) and F32 `scales` (4 bytes/page), aligning
/// `mutable_index_base` to `granularity` (2 MiB on GB200) places the immutable/mutable boundary
/// on an exact 2 MiB VMM page-table boundary in `written` and an exact 8 MiB (= 4 × 2 MiB)
/// boundary in `scales`. When `immut_pages == 0`, `mutable_index_base == 0` and
/// `virtual_indices == mut_pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerPageLayout {
    /// Number of physical immutable page indices mapped in the RO prefix (`<= mutable_index_base`).
    pub immut_pages: usize,
    /// First mutable page index (`0` when `immut_pages == 0`, otherwise a positive multiple of
    /// VMM granularity).
    pub mutable_index_base: usize,
    /// Total virtual page indices exposed on `written` and `scales` tensors.
    pub virtual_indices: usize,
}

impl PerPageLayout {
    /// Computes the 2 MiB VMM-aligned layout for `(immut_pages, mut_pages)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `granularity == 0` or if the aligned virtual index space
    /// exceeds signed 32-bit page table indices (`i32::MAX`), overflows signed 64-bit cache slots
    /// (`i64::MAX`), or overflows signed `i64` byte offsets.
    pub(crate) fn new(
        immut_pages: usize,
        mut_pages: usize,
        align: u64,
        positions: u32,
        granularity: usize,
    ) -> Result<Self> {
        if granularity == 0 {
            return Err(Error::Invalid(
                "per-page VMM granularity must be non-zero".into(),
            ));
        }

        let mutable_index_base = if immut_pages == 0 {
            0
        } else {
            immut_pages
                .checked_next_multiple_of(granularity)
                .ok_or_else(|| Error::Invalid("immutable per-page alignment overflows".into()))?
        };
        let virtual_indices = mutable_index_base
            .checked_add(mut_pages)
            .ok_or_else(|| Error::Invalid("virtual per-page index count overflows".into()))?;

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
            immut_pages,
            mutable_index_base,
            virtual_indices,
        })
    }

    /// Total index length exposed on the per-page tensors.
    pub const fn indices(self) -> usize {
        self.virtual_indices
    }

    /// First mutable page index (`0` when no immutable partition is present).
    pub const fn mutable_base(self) -> usize {
        self.mutable_index_base
    }
}

enum EntryDst {
    Write(Lease<ReadWrite>),
    Lease(Lease),
}

/// Backing storage of one per-page array (`written` U8 or one E4M3 `scales` F32 array).
///
/// Layout inside `mapping`:
/// - When `immut_pages > 0` and `immut_mapped_bytes < mutable_index_base * elem_bytes`:
///   `[Guard(g), DualReadOnly(immut_mapped_bytes), Guard(gap_bytes), ReadWrite(mut_bytes), Guard(g)]`.
///   Using a zero-byte `Guard` hole for any unused virtual index gap between `immut_mapped_bytes`
///   and `mutable_index_base * elem_bytes` avoids backing unused VA with physical HBM while
///   keeping `mutable_index_base` aligned identically across `written` and `scales` and hardware-
///   faulting out-of-range immutable accesses.
/// - When `immut_pages > 0` and `gap_bytes == 0`:
///   `[Guard(g), DualReadOnly(immut_mapped_bytes), ReadWrite(mut_bytes), Guard(g)]`.
/// - When `immut_pages == 0`:
///   `[Guard(g), ReadWrite(mut_bytes), Guard(g)]`.
struct SplitPerPageArray {
    device: DeviceId,
    mapping: Arc<DualMapping>,
    /// Byte offset inside `mapping.kernel_range` where index 0 begins (after the leading Guard).
    base_offset: usize,
    /// Number of immutable indices backed by segment 1 (`0` when `immut_pages == 0`).
    immut_mapped_indices: usize,
    /// Virtual index where the RW mutable segment begins (`0` when `immut_pages == 0`).
    mutable_index_base: usize,
    /// Element width in bytes (`1` for `written`, `4` for `scales`).
    elem_bytes: usize,
    /// Exposed logical index count (`virtual_indices`).
    indices: usize,
    /// Segment index of the RW mutable portion (`1`, `2`, or `3` depending on immutable/gap layout).
    mut_segment: usize,
}

impl SplitPerPageArray {
    fn open(
        device: DeviceId,
        layout: PerPageLayout,
        elem_bytes: usize,
        fill_word: u32,
        stream: &Stream,
    ) -> Result<Self> {
        let g = DualMapping::granularity(device)?;
        let immut_va_bytes = layout
            .mutable_index_base
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Invalid("immutable per-page byte span overflows".into()))?;
        if immut_va_bytes > 0 && !immut_va_bytes.is_multiple_of(g) {
            return Err(Error::Invalid(format!(
                "immutable per-page byte span {immut_va_bytes} is not aligned to {g}-byte VMM \
                 granularity"
            )));
        }
        let immut_mapped_bytes = if layout.immut_pages > 0 {
            layout
                .immut_pages
                .checked_mul(elem_bytes)
                .ok_or_else(|| Error::Invalid("immutable mapped byte length overflows".into()))?
                .next_multiple_of(g)
        } else {
            0
        };
        if immut_mapped_bytes > immut_va_bytes {
            return Err(Error::Invalid(format!(
                "immutable mapped bytes {immut_mapped_bytes} exceed aligned span {immut_va_bytes}"
            )));
        }
        let gap_bytes = immut_va_bytes - immut_mapped_bytes;
        let mut_indices = layout
            .virtual_indices
            .saturating_sub(layout.mutable_index_base);
        let mut_bytes = mut_indices
            .saturating_mul(elem_bytes)
            .max(elem_bytes)
            .next_multiple_of(g);

        let mut segments = Vec::with_capacity(5);
        segments.push((g, SegmentKind::Guard));
        if immut_mapped_bytes > 0 {
            segments.push((immut_mapped_bytes, SegmentKind::DualReadOnly));
            if gap_bytes > 0 {
                segments.push((gap_bytes, SegmentKind::Guard));
            }
        }
        let mut_segment = segments.len();
        segments.push((mut_bytes, SegmentKind::ReadWrite));
        segments.push((g, SegmentKind::Guard));

        let mut mapping = DualMapping::reserve(device, &segments, &[])?;
        if immut_mapped_bytes > 0 {
            mapping.create_segment_local(1)?;
        }
        mapping.create_segment_local(mut_segment)?;

        let base_offset = mapping
            .segment_offset(1)
            .ok_or_else(|| Error::Invariant("missing payload segment 1".into()))?;
        if immut_mapped_bytes > 0 {
            let mut_off = mapping
                .segment_offset(mut_segment)
                .ok_or_else(|| Error::Invariant("missing mutable segment".into()))?;
            debug_assert_eq!(mut_off, base_offset + immut_va_bytes);
        }
        let mapping = Arc::new(mapping);

        // Initialize every mapped entry (immutable prefix via Lease<ReadWrite>, mutable via RW Lease).
        let mut issued = Event::recording(stream);
        if immut_mapped_bytes > 0 {
            let rw = mapping.segment_write_lease(1)?;
            issued.join(match elem_bytes {
                1 => platform::fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::fill_u32(&rw, fill_word, stream)?,
            })?;
        }
        let mut_lease = mapping.segment_ro_lease(mut_segment)?;
        issued.join(match elem_bytes {
            1 => platform::fill_u8(&mut_lease, fill_word as u8, stream)?,
            _ => platform::fill_u32(&mut_lease, fill_word, stream)?,
        })?;
        drop(issued);

        Ok(Self {
            device,
            mapping,
            base_offset,
            immut_mapped_indices: immut_mapped_bytes / elem_bytes,
            mutable_index_base: layout.mutable_index_base,
            elem_bytes,
            indices: layout.virtual_indices,
            mut_segment,
        })
    }

    /// Exact mapped physical bytes backing this array (zero estimation).
    fn mapped_bytes(&self) -> usize {
        self.mapping.mapped_bytes()
    }

    /// Kernel-facing contiguous `[indices]` tensor: indices `< immut_mapped_indices` are hardware
    /// `ReadOnly`, any gap `[immut_mapped_indices, mutable_index_base)` is an unmapped `GuardPage`,
    /// and indices `>= mutable_index_base` are hardware `ReadWrite`, flanked by guards.
    fn tensor(&self, dtype: DType) -> Result<Tensor> {
        let bytes = (self.indices * self.elem_bytes) as u64;
        let window = self
            .mapping
            .kernel_lease()
            .slice(self.base_offset as u64, bytes)?;
        // SAFETY: `window` spans `indices` elements starting at segment 1, kept mapped by the
        // `DualMapping` owner inside `window`.
        Ok(unsafe {
            ops::external(
                &window,
                &[self.indices],
                dtype,
                &ops::cuda(self.device.0 as usize),
            )
        }?)
    }

    /// Resets every mapped entry (both immutable via `Lease<ReadWrite>` and mutable via RW `Lease`),
    /// cleanly skipping any unmapped guard gap.
    fn reset_all(&self, fill_word: u32, stream: &Stream) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        if self.immut_mapped_indices > 0 {
            let rw = self.mapping.segment_write_lease(1)?;
            issued.join(match self.elem_bytes {
                1 => platform::fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::fill_u32(&rw, fill_word, stream)?,
            })?;
        }
        let mut_indices = self.indices.saturating_sub(self.mutable_index_base);
        if mut_indices > 0 {
            let mut_bytes = (mut_indices * self.elem_bytes) as u64;
            let rw = self
                .mapping
                .segment_ro_lease(self.mut_segment)?
                .slice(0, mut_bytes)?;
            issued.join(match self.elem_bytes {
                1 => platform::fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::fill_u32(&rw, fill_word, stream)?,
            })?;
        }
        Ok(issued)
    }

    /// Fills a mapped run `[first, first + count)` of page indices with `fill_word`, routing
    /// immutable indices through the base-private `Lease<ReadWrite>` and mutable indices through
    /// the RW segment [`Lease`]. Refuses any range overlapping the unmapped guard gap.
    fn fill_run(
        &self,
        first: usize,
        count: usize,
        fill_word: u32,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        if count == 0 {
            return Ok(issued);
        }
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::Invalid("per-page reset range overflows".into()))?;
        if end > self.indices {
            return Err(Error::Invalid(format!(
                "per-page reset [{first}, {end}) exceeds {} indices",
                self.indices
            )));
        }
        if first < self.mutable_index_base && end > self.immut_mapped_indices {
            return Err(Error::Invalid(format!(
                "per-page range [{first}, {end}) crosses unmapped guard gap [{}, {})",
                self.immut_mapped_indices, self.mutable_index_base
            )));
        }

        if end <= self.immut_mapped_indices {
            let byte_off = (first * self.elem_bytes) as u64;
            let byte_len = (count * self.elem_bytes) as u64;
            let rw = self
                .mapping
                .segment_write_lease(1)?
                .slice(byte_off, byte_len)?;
            issued.join(match self.elem_bytes {
                1 => platform::fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::fill_u32(&rw, fill_word, stream)?,
            })?;
        } else {
            let byte_off = ((first - self.mutable_index_base) * self.elem_bytes) as u64;
            let byte_len = (count * self.elem_bytes) as u64;
            let rw = self
                .mapping
                .segment_ro_lease(self.mut_segment)?
                .slice(byte_off, byte_len)?;
            issued.join(match self.elem_bytes {
                1 => platform::fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::fill_u32(&rw, fill_word, stream)?,
            })?;
        }

        Ok(issued)
    }

    /// Resolves source and destination leases for copying `count` contiguous entries
    /// `source..source + count -> target..target + count`, returning [`EntryDst::Write`] whenever
    /// `target` lies inside the hardware-RO immutable prefix.
    fn resolve_copy_range(
        &self,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<(EntryDst, Lease)> {
        if count == 0 {
            return Err(Error::Invalid(
                "per-page range copy requires count > 0".into(),
            ));
        }
        let immut = self.immut_mapped_indices as u64;
        let mut_base = self.mutable_index_base as u64;
        let limit = self.indices as u64;
        let in_immut = |start: u64| start.checked_add(count).is_some_and(|end| end <= immut);
        let in_mut = |start: u64| {
            start >= mut_base && start.checked_add(count).is_some_and(|end| end <= limit)
        };
        if !(in_immut(source) || in_mut(source)) || !(in_immut(target) || in_mut(target)) {
            return Err(Error::Invalid(format!(
                "per-page range copy {source}..{} -> {target}..{} addresses unmapped index \
                 (immut < {immut}, mut >= {mut_base}, limit {limit})",
                source.saturating_add(count),
                target.saturating_add(count),
            )));
        }

        let width = self.elem_bytes as u64;
        let bytes = count
            .checked_mul(width)
            .ok_or_else(|| Error::Invalid("per-page range copy bytes overflow u64".into()))?;
        let src_lease = self
            .mapping
            .kernel_lease()
            .slice(self.base_offset as u64 + source * width, bytes)?;
        let dst = if in_immut(target) {
            EntryDst::Write(
                self.mapping
                    .segment_write_lease(1)?
                    .slice(target * width, bytes)?,
            )
        } else {
            EntryDst::Lease(
                self.mapping
                    .segment_ro_lease(self.mut_segment)?
                    .slice((target - mut_base) * width, bytes)?,
            )
        };
        Ok((dst, src_lease))
    }

    fn copy_range(
        &self,
        batch: &mut CopyBatch,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<()> {
        let (dst, src) = self.resolve_copy_range(target, source, count)?;
        match dst {
            EntryDst::Write(write) => batch.push(write, src)?,
            EntryDst::Lease(lease) => batch.push(lease, src)?,
        }
        Ok(())
    }

    fn copy_range_sm(
        &self,
        batch: &mut SmCopyBatch,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<()> {
        let (dst, src) = self.resolve_copy_range(target, source, count)?;
        match dst {
            EntryDst::Write(write) => batch.push(write, src)?,
            EntryDst::Lease(lease) => batch.push(lease, src)?,
        }
        Ok(())
    }
}

/// Device and Storage Server ownership parameters when opening shared per-page metadata.
pub(crate) struct Taken<'a> {
    pub(crate) device: DeviceId,
    pub(crate) peers: &'a [DeviceId],
    pub(crate) epoch: Option<u64>,
    pub(crate) owner: &'a dyn ExclusiveStorage,
    pub(crate) stream: &'a Stream,
}

/// Device backing for one appended class's per-page metadata.
enum PerPageBacking {
    /// Meta arena (no device storage).
    Meta,
    /// Storage Server-backed single mutable arena whose scale planes (and written flags once
    /// shared) are retained under the region's identity across epochs and reachable by handoff
    /// copies.
    Shared {
        device: DeviceId,
        indices: usize,
        written: Arc<Storage>,
        scales: Vec<Option<Arc<Storage>>>,
    },
    /// 2 MiB-aligned split `[DualReadOnly(immut) | (Guard) | ReadWrite(mut)]`.
    Split {
        written: SplitPerPageArray,
        scales: Vec<Option<SplitPerPageArray>>,
    },
}

/// One appended class's per-page state (`written` flags and per-part E4M3 `scales`).
pub(crate) struct PerPage {
    pub(crate) class: u8,
    pub(crate) layout: PerPageLayout,
    pub(crate) align: u64,
    /// The key each scale plane is retained under at the Storage Server and its GPU, in the
    /// parts' order; `None` for a part of no scales or a plane local to the process.
    pub(crate) scale_keys: Vec<Option<(storage::Key, [u8; 16])>>,
    scaled_parts: Vec<bool>,
    backing: PerPageBacking,
}

impl PerPage {
    /// Creates 2 MiB VMM-aligned per-page state for appended class `class` over `immut_pages`
    /// immutable pages and `mut_pages` mutable pages.
    pub(crate) fn new(
        class: u8,
        appended: &Appended,
        positions: u32,
        (immut_pages, mut_pages): (usize, usize),
        device: Option<(DeviceId, &Stream)>,
    ) -> Result<Self> {
        let granularity = match device {
            Some((dev, _)) => DualMapping::granularity(dev)?,
            None => MAX_ALIGN as usize,
        };
        let layout = PerPageLayout::new(
            immut_pages,
            mut_pages,
            appended.align,
            positions,
            granularity,
        )?;
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();

        let backing = match device {
            Some((dev, stream)) => {
                let written = SplitPerPageArray::open(dev, layout, 1, 0, stream)?;
                let scales = scaled_parts
                    .iter()
                    .map(|&scaled| {
                        scaled
                            .then(|| SplitPerPageArray::open(dev, layout, 4, UNIT_SCALE, stream))
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                PerPageBacking::Split { written, scales }
            }
            None => PerPageBacking::Meta,
        };

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys: vec![None; appended.parts.len()],
            scaled_parts,
            backing,
        })
    }

    /// Creates per-page state for a single mutable arena of `indices` pages backed by `taken`:
    /// when `taken.owner` retains storage at a Storage Server, E4M3 scale planes are taken from it
    /// (`arena.scale/{class}/{part}`) under the region's identity so every epoch mapping the
    /// region shares them and handoff copies reach them; a process-local owner uses [`Self::new`].
    pub(crate) fn open_shared(
        class: u8,
        appended: &Appended,
        positions: u32,
        indices: usize,
        taken: &Taken<'_>,
    ) -> Result<Self> {
        let probe_name = format!("{ARENA}.written/{class}");
        let probe = ExclusiveConfig {
            name: &probe_name,
            device: taken.device,
            bytes: indices.max(1),
            access: taken.peers,
            epoch: taken.epoch,
        };
        if taken.owner.key(&probe)?.is_none() {
            return Self::new(
                class,
                appended,
                positions,
                (0, indices),
                Some((taken.device, taken.stream)),
            );
        }

        let granularity = DualMapping::granularity(taken.device)?;
        let layout = PerPageLayout::new(0, indices, appended.align, positions, granularity)?;
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();

        // The fills span each storage's `indices` entries; the caller drains the stream before a
        // reader addresses them, and each fill holds its storage until then. State an earlier
        // epoch of the region created keeps its pages' flags and scales.
        let (written, created) = taken.owner.exclusive(&[probe])?.pop().ok_or_else(|| {
            Error::Invariant("a class's written flags' storage is missing".into())
        })?;
        if created {
            let flags = written.lease().slice(0, indices as u64)?;
            drop(platform::fill_u8(&flags, 0, taken.stream)?);
        }

        let mut scales = Vec::with_capacity(appended.parts.len());
        let mut scale_keys = Vec::with_capacity(appended.parts.len());
        for (part, held) in appended.parts.iter().enumerate() {
            if !held.scaled() {
                scales.push(None);
                scale_keys.push(None);
                continue;
            }
            let name = format!("{ARENA}.scale/{class}/{part}");
            let config = ExclusiveConfig {
                name: &name,
                device: taken.device,
                bytes: (indices * 4).max(4),
                access: taken.peers,
                epoch: taken.epoch,
            };
            let key = taken.owner.key(&config)?;
            let (storage, created) = taken
                .owner
                .exclusive(&[config])?
                .pop()
                .ok_or_else(|| Error::Invariant("a scale plane's storage is missing".into()))?;
            if created {
                let entries = storage.lease().slice(0, 4 * indices as u64)?;
                drop(platform::fill_u32(&entries, UNIT_SCALE, taken.stream)?);
            }
            scales.push(Some(storage));
            scale_keys.push(key);
        }

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys,
            scaled_parts,
            backing: PerPageBacking::Shared {
                device: taken.device,
                indices,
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

    /// Exact physical bytes mapped for this class's per-page metadata (zero estimation).
    pub(crate) fn mapped_bytes(&self) -> usize {
        match &self.backing {
            PerPageBacking::Meta => 0,
            PerPageBacking::Shared {
                written, scales, ..
            } => written.bytes() + scales.iter().flatten().map(|s| s.bytes()).sum::<usize>(),
            PerPageBacking::Split { written, scales } => {
                written.mapped_bytes()
                    + scales
                        .iter()
                        .flatten()
                        .map(SplitPerPageArray::mapped_bytes)
                        .sum::<usize>()
            }
        }
    }

    /// Kernel-facing `(written, scales)` tensors: `[0, immut_pages)` is hardware RO,
    /// `[mutable_index_base, virtual_indices)` is hardware RW.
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
            PerPageBacking::Shared {
                device,
                indices,
                written,
                scales,
            } => {
                let dev = ops::cuda(device.0 as usize);
                let flags = written.lease().slice(0, *indices as u64)?;
                // SAFETY: `flags` spans `indices` U8 entries owned by `written`.
                let written = unsafe { ops::external(&flags, &[*indices], DType::U8, &dev) }?;
                let scales = scales
                    .iter()
                    .map(|scale| {
                        scale
                            .as_ref()
                            .map(|storage| {
                                let entries = storage.lease().slice(0, 4 * *indices as u64)?;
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
            PerPageBacking::Split { written, scales } => {
                let written = written.tensor(DType::U8)?;
                let scales = scales
                    .iter()
                    .map(|arr| arr.as_ref().map(|a| a.tensor(DType::F32)).transpose())
                    .collect::<Result<Vec<_>>>()?;
                Ok((written, scales))
            }
        }
    }

    /// Resets `[first, first + count)` (`written = 0`, `scales = 1.0f32`), routing immutable
    /// ranges through base-private `Lease<ReadWrite>`.
    pub(crate) fn reset_run(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                let mut issued = Event::recording(stream);
                if count == 0 {
                    return Ok(issued);
                }
                let flags = written.lease().slice(first as u64, count as u64)?;
                issued.join(platform::fill_u8(&flags, 0, stream)?)?;
                for scale in scales.iter().flatten() {
                    let entries = scale.lease().slice(4 * first as u64, 4 * count as u64)?;
                    issued.join(platform::fill_u32(&entries, UNIT_SCALE, stream)?)?;
                }
                Ok(issued)
            }
            PerPageBacking::Split { written, scales } => {
                let mut issued = written.fill_run(first, count, 0, stream)?;
                for arr in scales.iter().flatten() {
                    issued.join(arr.fill_run(first, count, UNIT_SCALE, stream)?)?;
                }
                Ok(issued)
            }
        }
    }

    /// Resets every mapped page of this class (`written = 0`, `scales = 1.0f32`).
    pub(crate) fn reset_all(&self, stream: &Stream) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Shared { indices, .. } => self.reset_run(0, *indices, stream),
            PerPageBacking::Split { written, scales } => {
                let mut issued = written.reset_all(0, stream)?;
                for arr in scales.iter().flatten() {
                    issued.join(arr.reset_all(UNIT_SCALE, stream)?)?;
                }
                Ok(issued)
            }
        }
    }

    /// Marks `[first, first + count)` written (`1u8`) via base-private `Lease<ReadWrite>` for
    /// immutable pages or RW [`Lease`] for mutable pages.
    pub(crate) fn mark_written(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Shared { written, .. } => {
                if count == 0 {
                    return Ok(Event::recording(stream));
                }
                let flags = written.lease().slice(first as u64, count as u64)?;
                Ok(platform::fill_u8(&flags, 1, stream)?)
            }
            PerPageBacking::Split { written, .. } => written.fill_run(first, count, 1, stream),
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
        if count == 0 {
            return Ok(());
        }
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                batch.push(
                    written.lease().slice(target, count)?,
                    written.lease().slice(source, count)?,
                )?;
                let scale_bytes = count
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("scale range copy bytes overflow u64".into()))?;
                for scale in scales.iter().flatten() {
                    batch.push(
                        scale.lease().slice(4 * target, scale_bytes)?,
                        scale.lease().slice(4 * source, scale_bytes)?,
                    )?;
                }
                Ok(())
            }
            PerPageBacking::Split { written, scales } => {
                written.copy_range(batch, target, source, count)?;
                for arr in scales.iter().flatten() {
                    arr.copy_range(batch, target, source, count)?;
                }
                Ok(())
            }
        }
    }

    /// Pushes per-page metadata copies for a page move (`source` -> `target`) onto `batch`.
    #[cfg(test)]
    pub(crate) fn push_move(&self, batch: &mut CopyBatch, target: u64, source: u64) -> Result<()> {
        self.push_move_range(batch, target, source, 1)
    }

    /// Pushes coalesced per-page metadata copies for `count` contiguous pages
    /// (`source..source + count` -> `target..target + count`) onto a shared [`SmCopyBatch`] so
    /// `Publisher` and `move_pages` carry `written` flags and FP8 `scales` in one descriptor per
    /// multi-layer KV block (`pdl = false`).
    pub(crate) fn push_sm_move_range(
        &self,
        batch: &mut SmCopyBatch,
        target: u64,
        source: u64,
        count: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                batch.push(
                    written.lease().slice(target, count)?,
                    written.lease().slice(source, count)?,
                )?;
                let scale_bytes = count
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("scale range copy bytes overflow u64".into()))?;
                for scale in scales.iter().flatten() {
                    batch.push(
                        scale.lease().slice(4 * target, scale_bytes)?,
                        scale.lease().slice(4 * source, scale_bytes)?,
                    )?;
                }
                Ok(())
            }
            PerPageBacking::Split { written, scales } => {
                written.copy_range_sm(batch, target, source, count)?;
                for arr in scales.iter().flatten() {
                    arr.copy_range_sm(batch, target, source, count)?;
                }
                Ok(())
            }
        }
    }

    /// Pushes per-page metadata copies (`source` -> `target`) onto a shared [`SmCopyBatch`] so
    /// `Publisher` carries `written` flags and FP8 `scales` in the same batched SM copy launch
    /// (`pdl = false`).
    pub(crate) fn push_sm_move(
        &self,
        batch: &mut SmCopyBatch,
        target: u64,
        source: u64,
    ) -> Result<()> {
        self.push_sm_move_range(batch, target, source, 1)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use platform::{Device, LaunchConfig, Library};

    use super::*;

    #[test]
    fn layout_aligns_mutable_base_to_vmm_granularity_and_validates_bounds() {
        let g = 2 << 20;

        // Single mutable arena (`immut_pages == 0`): `mutable_index_base == 0`, no inflation.
        assert_eq!(
            PerPageLayout::new(0, 8192, 65536, 64, g).unwrap(),
            PerPageLayout {
                immut_pages: 0,
                mutable_index_base: 0,
                virtual_indices: 8192,
            }
        );

        // Dual arena (120,000 immut + 20,000 mut, page=64, align=64K): aligns immutable/mutable
        // boundary to 2 MiB (`2_097_152`), virtual slots = 2,117,152 * 64 << i32::MAX.
        let layout = PerPageLayout::new(120_000, 20_000, 65536, 64, g).unwrap();
        assert_eq!(
            layout,
            PerPageLayout {
                immut_pages: 120_000,
                mutable_index_base: g,
                virtual_indices: g + 20_000,
            }
        );
        assert_eq!(layout.indices(), g + 20_000);
        assert_eq!(layout.mutable_base(), g);

        // High-capacity 4 KiB-aligned dual arenas whose flattened `I64` cache slots exceed both
        // `i32::MAX` and `u32::MAX` while page indices remain well within `i32::MAX`:
        // - Qwen3.8-Flash-Next TP4: 40,813,056 * 64 = 2,612,035,584 (> i32::MAX)
        // - DeepSeek-V4.1 TP8:      49,349,120 * 64 = 3,158,343,680 (> i32::MAX)
        // - Qwen3.8-Flash-Next TP8: 67,109,376 * 64 = 4,295,000,064 (> u32::MAX)
        assert_eq!(
            PerPageLayout::new(0, 40_813_056, 4096, 64, g)
                .unwrap()
                .indices(),
            40_813_056
        );
        assert_eq!(
            PerPageLayout::new(0, 49_349_120, 4096, 64, g)
                .unwrap()
                .indices(),
            49_349_120
        );
        assert_eq!(
            PerPageLayout::new(0, 67_109_376, 4096, 64, g)
                .unwrap()
                .indices(),
            67_109_376
        );

        // Zero granularity, page indices past `i32::MAX`, or byte spans past `i64::MAX` fail cleanly.
        assert!(PerPageLayout::new(1, 1, 65536, 64, 0).is_err());
        assert!(PerPageLayout::new(0, (i32::MAX as usize) + 1, 4096, 64, g).is_err());
        assert!(PerPageLayout::new(i32::MAX as usize, 1, 4096, 64, g).is_err());
        assert!(PerPageLayout::new(0, 1 << 30, 1 << 34, 64, g).is_err());
    }

    const WRITE_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64

.visible .entry write_u8(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u8 [%rd0], %r0;
    ret;
}

.visible .entry write_u32(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u32 [%rd0], %r0;
    ret;
}
";

    fn launch_write_u8(
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(&handle, WRITE_PTX)?;
        let kernel = lib.kernel("write_u8")?;
        let mut params: [*mut c_void; 2] = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        // SAFETY: `params` matches `write_u8(u64, u32)`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    fn launch_write_u32(
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(&handle, WRITE_PTX)?;
        let kernel = lib.kernel("write_u32")?;
        let mut params: [*mut c_void; 2] = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        // SAFETY: `params` matches `write_u32(u64, u32)`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    fn assert_illegal_address(err: platform::Error, label: &str) {
        match err {
            platform::Error::Driver { code: 700, .. } => {}
            other => panic!("{label}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700), got {other:?}"),
        }
    }

    fn run_child(test_name: &str, mode_env: &str, mode: &str) {
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(test_name)
            .arg("--ignored")
            .arg("--nocapture")
            .env(mode_env, mode)
            .output()
            .expect("spawn child test process");
        assert!(
            output.status.success(),
            "child {test_name} ({mode}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    fn scaled_appended() -> (super::super::layout::CacheLayout, Appended) {
        use crate::storage::context::{ContextLayout, StateField};
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![1, 64],
        };
        let ctx =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout = super::super::layout::CacheLayout::new(&[ctx], 64, DType::F8E4M3).unwrap();
        let appended = layout.appended().next().unwrap().1.clone();
        (layout, appended)
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn high_virtual_aligned_enforces_ro_immut_guard_gap_and_rw_mut_on_gpu() {
        const MODE_ENV: &str = "HLSE_PER_PAGE_SPLIT_FAULT_MODE";
        const TEST_NAME: &str = "storage::pool::per_page::tests::high_virtual_aligned_enforces_ro_immut_guard_gap_and_rw_mut_on_gpu";
        let (layout, appended) = scaled_appended();
        let device = DeviceId(0);
        let g = DualMapping::granularity(device).unwrap();

        if let Ok(mode) = std::env::var(MODE_ENV) {
            let stream = Stream::with_least_priority(device).unwrap();
            let state = PerPage::new(
                0,
                &appended,
                layout.positions,
                (1024, 512),
                Some((device, &stream)),
            )
            .unwrap();
            stream.synchronize().unwrap();
            let (written, scales) = state.tensors().unwrap();
            let k_scales = scales[0].as_ref().unwrap();
            let w_addr = ops::operand(&written).unwrap().address();
            let s_addr = ops::operand(k_scales).unwrap().address();
            let err = match mode.as_str() {
                "write_immut_written" => launch_write_u8(device, &stream, w_addr + 10, 1)
                    .expect_err("kernel write to immutable written must fault"),
                "write_immut_scales" => {
                    launch_write_u32(device, &stream, s_addr + 10 * 4, 3.0_f32.to_bits())
                        .expect_err("kernel write to immutable scales must fault")
                }
                "write_scales_guard_gap" => {
                    let gap_index = (g / 4 + 16) as u64;
                    launch_write_u32(device, &stream, s_addr + gap_index * 4, 2.0_f32.to_bits())
                        .expect_err("kernel write to scales guard gap must fault")
                }
                other => panic!("unexpected mode {other}"),
            };
            assert_illegal_address(err, &mode);
            return;
        }

        let stream = Stream::with_least_priority(device).unwrap();
        let state = PerPage::new(
            0,
            &appended,
            layout.positions,
            (1024, 512),
            Some((device, &stream)),
        )
        .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            state.layout(),
            PerPageLayout {
                immut_pages: 1024,
                mutable_index_base: g,
                virtual_indices: g + 512,
            }
        );
        // written (immut g + mut g) + keys scales (immut g + mut g, gap is 0 B GuardPage!) +
        // values scales (immut g + mut g) = 6 * g exact physical bytes.
        assert_eq!(state.mapped_bytes(), 6 * g);

        let (written, scales) = state.tensors().unwrap();
        let k_scales = scales[0].as_ref().unwrap();
        let w_op = ops::operand(&written).unwrap();
        let s_op = ops::operand(k_scales).unwrap();
        let w_lease = w_op.lease().unwrap();
        let s_lease = s_op.lease().unwrap();

        // Base marks immutable indices 10..20 written via Lease<ReadWrite>.
        drop(state.mark_written(10, 10, &stream).unwrap());
        stream.synchronize().unwrap();
        let mut immut_flags = [0_u8; 10];
        platform::copy_to_host(&mut immut_flags, &w_lease.slice(10, 10).unwrap(), &stream).unwrap();
        assert_eq!(immut_flags, [1_u8; 10]);

        // Kernel writes to mutable index `g + 5` succeed in hardware RW segment.
        let mut_idx = (g + 5) as u64;
        launch_write_u8(device, &stream, w_op.address() + mut_idx, 1).unwrap();
        let want_scale = 2.5_f32;
        launch_write_u32(
            device,
            &stream,
            s_op.address() + mut_idx * 4,
            want_scale.to_bits(),
        )
        .unwrap();

        let mut mut_flag = [0_u8; 1];
        platform::copy_to_host(&mut mut_flag, &w_lease.slice(mut_idx, 1).unwrap(), &stream)
            .unwrap();
        assert_eq!(mut_flag, [1]);
        let mut mut_scale = [0_u8; 4];
        platform::copy_to_host(
            &mut mut_scale,
            &s_lease.slice(mut_idx * 4, 4).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(f32::from_le_bytes(mut_scale), want_scale);

        // Move mutable page `g + 5` metadata into immutable page `42` via base CopyBatch::push.
        let mut batch = CopyBatch::new();
        state.push_move(&mut batch, 42, mut_idx).unwrap();
        batch.submit(&stream).unwrap().wait().unwrap();
        let mut moved_flag = [0_u8; 1];
        platform::copy_to_host(&mut moved_flag, &w_lease.slice(42, 1).unwrap(), &stream).unwrap();
        assert_eq!(moved_flag, [1]);
        let mut moved_scale = [0_u8; 4];
        platform::copy_to_host(
            &mut moved_scale,
            &s_lease.slice(42 * 4, 4).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(f32::from_le_bytes(moved_scale), want_scale);

        // Reset both an immutable run and a mutable run back to (0, 1.0f32).
        drop(state.reset_run(10, 5, &stream).unwrap());
        drop(state.reset_run(g + 5, 1, &stream).unwrap());
        stream.synchronize().unwrap();
        let mut reset_immut = [9_u8; 5];
        platform::copy_to_host(&mut reset_immut, &w_lease.slice(10, 5).unwrap(), &stream).unwrap();
        assert_eq!(reset_immut, [0_u8; 5]);
        platform::copy_to_host(
            &mut mut_scale,
            &s_lease.slice(mut_idx * 4, 4).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(f32::from_le_bytes(mut_scale), 1.0_f32);

        for mode in [
            "write_immut_written",
            "write_immut_scales",
            "write_scales_guard_gap",
        ] {
            run_child(TEST_NAME, MODE_ENV, mode);
        }
    }
}
