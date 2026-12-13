//! Per-page metadata (`Pages.written` and `Pages.scales`) for appended KV cache classes.
//!
//! Kernels address the KV data arena, `written` flags (1 byte/page, `U8`), and E4M3 `scales`
//! (4 bytes/page, `F32`) with the same 32-bit `page_index = byte_offset / align`. Because CUDA
//! VMM access control (`cuMemSetAccess`) operates at 2 MiB (`2_097_152` B) granularity, placing a
//! hardware RO/RW boundary inside 1-byte `written` would require `mutable_index_base >= 2^21`
//! (`Arena::mut_va_start >= 128 GiB..2 TiB` per rank) and break Storage Server shared
//! `arena.written/{class}` / `arena.scale/{class}/{part}` multi-epoch retention and `ScalePlane`
//! handoffs. Production arenas therefore always use a single compact linear per-page layout
//! (`immut_pages == 0`, `mutable_index_base == 0`) backed directly by [`ExclusiveStorage`].

use platform::Background;
use std::sync::Arc;

use platform::{CopyBatch, DeviceId, DualMapping, Event, Lease, Recording, SmCopyBatch, Stream};
use tensor::{DType, Tensor};

use super::arena::ARENA;
use super::layout::{Appended, CacheLayout, MAX_ALIGN};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{ExclusiveConfig, ExclusiveStorage};

/// Neutral FP8 E4M3 scale (`1.0f32`) as raw bits for 32-bit fills.
pub(crate) const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// Per-page metadata index layout for one appended KV class.
///
/// Production arenas always use a compact unified index space (`immut_pages == 0`,
/// `mutable_index_base == 0`, `virtual_indices == mut_pages`); [`Self::new`] validates that all
/// indices fit in signed 32-bit page table entries (`0..=i32::MAX`) and signed 64-bit slot and
/// byte offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerPageLayout {
    /// Immutable prefix count (always `0` in compact arena VA layout).
    pub immut_pages: usize,
    /// First mutable page index (always `0` in compact arena VA layout).
    pub mutable_index_base: usize,
    /// Total virtual page indices exposed on `written` and `scales` tensors.
    pub virtual_indices: usize,
}

impl PerPageLayout {
    /// Validates the compact per-page index layout for `(immut_pages, mut_pages)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `granularity == 0`, if `immut_pages > 0` (splitting 1-byte
    /// `written` at 2 MiB VMM granularity is incompatible with compact `Arena::mut_va_start`), or
    /// if the virtual index space exceeds signed 32-bit page table indices (`i32::MAX`), signed
    /// 64-bit cache slots (`i64::MAX`), or signed `i64` byte offsets.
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
        if immut_pages > 0 {
            return Err(Error::Invalid(format!(
                "split immutable per-page metadata (immut_pages={immut_pages}) is unsupported in \
                 compact arena VA layout: 2 MiB VMM granularity on 1-byte written flags requires \
                 mutable_index_base >= {granularity}"
            )));
        }

        let virtual_indices = mut_pages;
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
            immut_pages: 0,
            mutable_index_base: 0,
            virtual_indices,
        })
    }

    /// Total index length exposed on the per-page tensors.
    pub const fn indices(self) -> usize {
        self.virtual_indices
    }

    /// First mutable page index (always `0` in compact arena VA layout).
    pub const fn mutable_base(self) -> usize {
        self.mutable_index_base
    }
}

/// Device and Storage Server ownership parameters when opening per-page metadata.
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
    /// Linear device storage backed by [`ExclusiveStorage`] (Storage Server-retained under the
    /// region's identity across epochs and reachable by handoff copies, or process-local storage).
    Device {
        device: DeviceId,
        indices: usize,
        written: Arc<Storage>,
        scales: Vec<Option<Arc<Storage>>>,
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
    /// Validates that `[first, first + count)` lies within `0..indices`.
    fn check_range(first: u64, count: u64, indices: usize, what: &str) -> Result<()> {
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::Invalid(format!("per-page {what} range overflows u64")))?;
        if end > indices as u64 {
            return Err(Error::Invalid(format!(
                "per-page {what} [{first}, {end}) exceeds {indices} indices"
            )));
        }
        Ok(())
    }

    /// Creates per-page state for appended class `class` over `mut_pages` pages (meta when
    /// `device` is `None`, or process-local device storage when `device` is `Some`, which the
    /// capability of background work it carries allocates).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `immut_pages > 0` or the index bounds overflow.
    pub(crate) fn new(
        class: u8,
        appended: &Appended,
        positions: u32,
        (immut_pages, mut_pages): (usize, usize),
        device: Option<(&Background, DeviceId, &Stream)>,
    ) -> Result<Self> {
        let granularity = match &device {
            Some((background, dev, _)) => DualMapping::granularity(background, *dev)?,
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
            Some((background, dev, stream)) => {
                let mut init = Event::recording(stream);
                let written = Storage::exportable(background, dev, mut_pages.max(1), &[])?;
                if mut_pages > 0 {
                    let flags = written.lease().slice(0, mut_pages as u64)?;
                    init.join(platform::fill_u8(&flags, 0, stream)?)?;
                }
                let mut scales = Vec::with_capacity(scaled_parts.len());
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
                    scales.push(Some(storage));
                }
                init.wait()?;
                PerPageBacking::Device {
                    device: dev,
                    indices: mut_pages,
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
            scale_keys: vec![None; appended.parts.len()],
            scaled_parts,
            backing,
        })
    }

    /// Creates per-page state for an arena of `indices` pages backed by `taken`:
    /// `arena.written/{class}` and each E4M3 part's `arena.scale/{class}/{part}` are requested in
    /// one batched [`ExclusiveStorage::exclusive`] call so Storage Server-backed arenas share them
    /// across epochs and expose scale keys for handoff copies, while process-local owners allocate
    /// local VMM storage through the same path. All initialization fills are joined into `init` so
    /// their leases stay alive until the caller waits on `init`.
    pub(crate) fn open_shared(
        background: &Background,
        class: u8,
        appended: &Appended,
        positions: u32,
        indices: usize,
        taken: &Taken<'_>,
        init: &mut Event<Recording>,
    ) -> Result<Self> {
        let granularity = DualMapping::granularity(background, taken.device)?;
        let layout = PerPageLayout::new(0, indices, appended.align, positions, granularity)?;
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
            scales[part] = Some(storage);
        }

        Ok(Self {
            class,
            layout,
            align: appended.align,
            scale_keys,
            scaled_parts,
            backing: PerPageBacking::Device {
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
            PerPageBacking::Device {
                written, scales, ..
            } => written.bytes() + scales.iter().flatten().map(|s| s.bytes()).sum::<usize>(),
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
        let PerPageBacking::Device {
            indices, scales, ..
        } = &self.backing
        else {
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
        Self::check_range(first, spanned, *indices, "scale rows")?;
        Ok(Some(plane.lease().slice(4 * first, 4 * spanned)?))
    }

    /// Resets `[first, first + count)` (`written = 0`, `scales = 1.0f32`).
    pub(crate) fn reset_run(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Device {
                indices,
                written,
                scales,
                ..
            } => {
                let mut issued = Event::recording(stream);
                if count == 0 {
                    return Ok(issued);
                }
                Self::check_range(first as u64, count as u64, *indices, "reset")?;
                let flags = written.lease().slice(first as u64, count as u64)?;
                issued.join(platform::fill_u8(&flags, 0, stream)?)?;
                for scale in scales.iter().flatten() {
                    let entries = scale.lease().slice(4 * first as u64, 4 * count as u64)?;
                    issued.join(platform::fill_u32(&entries, UNIT_SCALE, stream)?)?;
                }
                Ok(issued)
            }
        }
    }

    /// Resets every mapped page of this class (`written = 0`, `scales = 1.0f32`).
    pub(crate) fn reset_all(&self, stream: &Stream) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Device { indices, .. } => self.reset_run(0, *indices, stream),
        }
    }

    /// Marks `[first, first + count)` written (`1u8`).
    pub(crate) fn mark_written(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Event::recording(stream)),
            PerPageBacking::Device {
                indices, written, ..
            } => {
                if count == 0 {
                    return Ok(Event::recording(stream));
                }
                Self::check_range(first as u64, count as u64, *indices, "mark_written")?;
                let flags = written.lease().slice(first as u64, count as u64)?;
                Ok(platform::fill_u8(&flags, 1, stream)?)
            }
        }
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
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Device {
                indices,
                written,
                scales,
                ..
            } => {
                Self::check_range(source, count, *indices, "move source")?;
                Self::check_range(target, count, *indices, "move target")?;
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
    fn layout_validates_compact_indices_and_rejects_split_immutable_prefix() {
        let g = 2 << 20;

        // Compact layout (`immut_pages == 0`): `mutable_index_base == 0`, no VA inflation.
        assert_eq!(
            PerPageLayout::new(0, 8192, 65536, 64, g).unwrap(),
            PerPageLayout {
                immut_pages: 0,
                mutable_index_base: 0,
                virtual_indices: 8192,
            }
        );

        // High-capacity 4 KiB-aligned dual arenas whose flattened `I64` cache slots exceed both
        // `i32::MAX` and `u32::MAX` while page indices remain well within `i32::MAX`.
        for count in [40_813_056, 49_349_120, 67_109_376] {
            let layout = PerPageLayout::new(0, count, 4096, 64, g).unwrap();
            assert_eq!(layout.indices(), count);
            assert_eq!(layout.mutable_base(), 0);
        }

        // Non-zero `immut_pages`, zero granularity, indices > `i32::MAX`, or byte spans >
        // `i64::MAX` are refused explicitly.
        assert!(PerPageLayout::new(1024, 512, 65536, 64, g).is_err());
        assert!(PerPageLayout::new(0, 1, 65536, 64, 0).is_err());
        assert!(PerPageLayout::new(0, (i32::MAX as usize) + 1, 4096, 64, g).is_err());
        assert!(PerPageLayout::new(0, 1 << 30, 1 << 34, 64, g).is_err());
    }

    #[test]
    fn meta_per_page_rejects_split_prefix_and_routes_matching_moves() {
        let (layout, appended) = scaled_appended();
        assert!(PerPage::new(0, &appended, layout.positions, (1, 16), None).is_err());

        let meta = PerPage::new(0, &appended, layout.positions, (0, 64), None).unwrap();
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
                (0, 64),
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
