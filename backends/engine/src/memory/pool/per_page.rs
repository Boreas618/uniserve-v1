//! Internal auto-selected per-page metadata (`Pages.written` and `Pages.scales`) for appended
//! KV cache classes.
//!
//! Two hardware write-protected representations exist, chosen strictly internally without exposing
//! any configuration knob:
//!
//! 1. **High virtual page numbers aligned to 2 MiB VMM page-table boundaries**
//!    ([`PerPageStrategy::HighVirtualAligned`], preferred): when all registered kernels are 64-bit
//!    page-index safe, do not allocate scratch proportional to virtual `blocks.shape[0]`, and the
//!    aligned virtual index count fits within kernel and table bounds. Immutable page indices
//!    `[0, immut_pages)` reside in a [`SegmentKind::DualReadOnly`] segment (hardware RO to
//!    kernels, writable by the base via [`WriteLease`]); any unbacked gap up to
//!    `mutable_index_base` is a zero-byte [`SegmentKind::Guard`] hole; and mutable indices
//!    `[mutable_index_base, virtual_indices)` reside in a [`SegmentKind::ReadWrite`] segment,
//!    flanked by leading and trailing [`SegmentKind::Guard`] holes. Zero kernel interface changes
//!    are needed.
//! 2. **Compact page IDs** ([`PerPageStrategy::Compact`], automatic fallback): when high virtual
//!    page numbers cannot be used. Kernel write access to `Pages.written` and `pool_scales` is
//!    removed (both live in a [`SegmentKind::DualReadOnly`] `table_ro` mapping flanked by
//!    [`SegmentKind::Guard`] holes, lent with `Access::Read`). The base updates `written` via
//!    `table_rw` ([`WriteLease`]) at publish and reset; per-step `step_scales` are reduced into
//!    `table_rw` by the base `reduce_scales_f32` micro-kernel (`reduce_scales.ptx`,
//!    `LaunchConfig::pdl = false`).

use std::ffi::c_void;
use std::sync::Arc;

use platform::{
    CopyBatch, Device, DeviceId, DualMapping, Function, Issued, LaunchConfig, Lease, Library,
    SegmentKind, SmCopyBatch, Stream, WriteLease,
};
use tensor::{DType, Tensor};

use super::arena::ARENA;
use super::layout::{Appended, MAX_ALIGN};
use super::tables::NO_PAGE;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::exclusive::{ExclusiveConfig, ExclusiveStorage};

/// Neutral FP8 E4M3 scale (`1.0f32`) as raw bits for 32-bit fills.
pub(crate) const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// Bit 31 flag on a compact `step_indices` entry requesting an exact store (initial write to a
/// freshly placed page, preserving scales `< 1.0f32`) instead of monotonic `atomicMax`.
pub const SCALE_REPLACE_FLAG: u32 = 1 << 31;

/// Alignment of packed sub-arrays inside [`CompactPerPageArray`].
const ARRAY_ALIGN: usize = 256;

/// Minimal base PTX micro-kernel reducing per-step positive E4M3 page scales into `table_rw`.
pub(crate) const REDUCE_SCALES_PTX: &[u8] = include_bytes!("reduce_scales.ptx");

/// Internal capability summary of the registered kernels that index into `Pages.blocks`,
/// `Pages.written`, and `Pages.scales`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelPageIndexCaps {
    /// Registered attention, KV-write, and commit kernels use 64-bit index arithmetic when
    /// computing page offsets.
    pub index_64bit_safe: bool,
    /// No registered kernel sizes temporary scratch or workspace proportional to virtual
    /// `blocks.shape[0]`.
    pub scratch_independent_of_blocks_dim0: bool,
    /// Maximum virtual `blocks.shape[0] * positions` accepted by registered fast-path kernels
    /// (e.g. `i32::MAX` for `fused_attention.cu`'s `num_pages * page <= i32::MAX` check).
    pub max_virtual_slots: u64,
}

impl KernelPageIndexCaps {
    /// Capabilities verified across HLSE's builtin attention, KV-write, and commit kernels
    /// (`packages/kernels/builtin-kernels/src/attention.rs` and `progress.rs`).
    pub const fn builtin_default() -> Self {
        Self {
            index_64bit_safe: true,
            scratch_independent_of_blocks_dim0: true,
            max_virtual_slots: i32::MAX as u64,
        }
    }
}

/// Internally auto-selected representation of per-page `written` flags and E4M3 `scales`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerPageStrategy {
    /// Preferred path: immutable indices `[0, immut_pages)` lie in a hardware RO [`DualMapping`]
    /// aligned to 2 MiB page-table boundaries, with mutable indices starting at
    /// `mutable_index_base` in an RW segment.
    ///
    /// When `immut_pages == 0` (single mutable arena), `mutable_index_base == 0` and
    /// `virtual_indices == mut_pages`.
    HighVirtualAligned {
        /// Number of physical immutable page indices mapped in the RO prefix (`<= mutable_index_base`).
        immut_pages: usize,
        /// First mutable page index (`0` when `immut_pages == 0`, otherwise a positive multiple of
        /// `granularity` so both 1-byte `written` and 4-byte `scales` align to 2 MiB boundaries).
        mutable_index_base: usize,
        /// Total virtual page indices exposed on `written` and `scales` tensors.
        virtual_indices: usize,
    },
    /// Automatic fallback path: compact page IDs `0..total_indices`, hardware RO `written`
    /// maintained by base via `table_rw` at publish/reset, global `pool_scales` in `table_ro`,
    /// and per-step `step_scales` reduced into `table_rw` via `reduce_scales_f32`.
    Compact {
        /// Total compact page indices (`immut_pages + mut_pages`).
        total_indices: usize,
        /// Indices `< immutable_bound` belong to `ImmutableArena` and are skipped by step scale
        /// reduction.
        immutable_bound: usize,
    },
}

impl PerPageStrategy {
    /// Total index length exposed on the per-page tensors.
    pub const fn indices(self) -> usize {
        match self {
            Self::HighVirtualAligned {
                virtual_indices, ..
            } => virtual_indices,
            Self::Compact { total_indices, .. } => total_indices,
        }
    }

    /// Whether kernel write access to `Pages.written` and global `pool_scales` is removed.
    pub const fn is_compact(self) -> bool {
        matches!(self, Self::Compact { .. })
    }

    /// First mutable page index (`0` when no immutable partition is present).
    pub const fn mutable_base(self) -> usize {
        match self {
            Self::HighVirtualAligned {
                mutable_index_base, ..
            } => mutable_index_base,
            Self::Compact {
                immutable_bound, ..
            } => immutable_bound,
        }
    }
}

/// Internally selects between [`PerPageStrategy::HighVirtualAligned`] (preferred) and
/// [`PerPageStrategy::Compact`] (automatic fallback) without exposing any configuration knob.
///
/// Alignment invariant: for U8 `written` (1 byte/page) and F32 `scales` (4 bytes/page), aligning
/// `mutable_index_base` to `granularity` (2,097,152 on GB200) places the immutable/mutable
/// boundary on an exact 2 MiB VMM page-table boundary in `written` and an exact 8 MiB (= 4 × 2
/// MiB) boundary in `scales`.
pub(crate) fn select_per_page_strategy(
    immut_pages: usize,
    mut_pages: usize,
    align: u64,
    positions: u32,
    granularity: usize,
    caps: KernelPageIndexCaps,
) -> PerPageStrategy {
    let compact = PerPageStrategy::Compact {
        total_indices: immut_pages.saturating_add(mut_pages),
        immutable_bound: immut_pages,
    };

    if !caps.index_64bit_safe || !caps.scratch_independent_of_blocks_dim0 || granularity == 0 {
        return compact;
    }

    let mutable_index_base = if immut_pages == 0 {
        0
    } else {
        let Some(aligned) = immut_pages.checked_next_multiple_of(granularity) else {
            return compact;
        };
        aligned
    };

    let Some(virtual_indices) = mutable_index_base.checked_add(mut_pages) else {
        return compact;
    };

    // Virtual page index must stay strictly below `NO_PAGE` (`u32::MAX`), fit kernel virtual slot
    // limits (`virtual_indices * positions <= max_virtual_slots`), and keep 64-bit arena byte
    // addressing (`virtual_indices * align`) within signed `i64` byte offsets.
    let v_u64 = virtual_indices as u64;
    if v_u64 >= u64::from(NO_PAGE) {
        return compact;
    }
    if v_u64
        .checked_mul(u64::from(positions.max(1)))
        .is_none_or(|slots| slots > caps.max_virtual_slots)
    {
        return compact;
    }
    if v_u64
        .checked_mul(align.max(1))
        .is_none_or(|bytes| bytes > i64::MAX as u64)
    {
        return compact;
    }

    PerPageStrategy::HighVirtualAligned {
        immut_pages,
        mutable_index_base,
        virtual_indices,
    }
}

/// Loaded `reduce_scales_f32` micro-kernel for compact-mode step scale reduction into `table_rw`.
pub(crate) struct ScaleReducer {
    kernel: Function,
}

impl ScaleReducer {
    /// Loads `reduce_scales_f32` in `device`'s primary context.
    pub(crate) fn new(device: DeviceId) -> Result<Self> {
        let handle = Device::new(device)?;
        let library = Library::load(&handle, REDUCE_SCALES_PTX)?;
        let kernel = library.kernel("reduce_scales_f32")?;
        Ok(Self { kernel })
    }

    /// Reduces `count` per-step `(page_index | optional SCALE_REPLACE_FLAG, scale)` entries from
    /// `step_indices` (`[>= count]` U32) and `step_scales` (`[>= count]` F32) into
    /// `pool_scales_rw` (`[pool_pages]` F32 in `table_rw`) on `stream`, skipping any index
    /// `< immut_bound` or `>= pool_pages`, and ignoring `0`, negative, Inf, and NaN values.
    ///
    /// Enforces `LaunchConfig::pdl = false` so writes into `table_rw` never PDL-overlap with reads
    /// from `table_ro`. Returns [`Issued`] holding all three leases past the launch.
    pub(crate) fn reduce(
        &self,
        pool_scales_rw: &WriteLease,
        (step_indices, step_scales): (&Lease, &Lease),
        (count, immut_bound, pool_pages): (u32, u32, u32),
        stream: &Stream,
    ) -> Result<Issued> {
        let mut issued = Issued::new(stream);
        if count == 0 {
            return Ok(issued);
        }
        if pool_pages >= SCALE_REPLACE_FLAG {
            return Err(Error::Invalid(format!(
                "compact pool_pages {pool_pages} overlaps SCALE_REPLACE_FLAG"
            )));
        }
        let needed_bytes = u64::from(count) * 4;
        if step_indices.bytes() < needed_bytes || step_scales.bytes() < needed_bytes {
            return Err(Error::Invalid(format!(
                "step scale buffers ({} B indices, {} B scales) are smaller than {count} entries",
                step_indices.bytes(),
                step_scales.bytes()
            )));
        }
        if pool_scales_rw.bytes() < u64::from(pool_pages) * 4 {
            return Err(Error::Invalid(format!(
                "pool_scales_rw ({} B) is smaller than {pool_pages} f32 entries",
                pool_scales_rw.bytes()
            )));
        }

        let threads = 256_u32;
        let grid = count.div_ceil(threads);
        #[expect(
            clippy::disallowed_methods,
            reason = "base micro-kernel reduce_scales_f32 writes pool_scales via table_rw WriteLease"
        )]
        // SAFETY: address stays exclusively inside `reduce_scales_f32` launch params and never
        // enters `ops::Tensor` or `Handles<ObjectEntry>`.
        let mut dst = unsafe { pool_scales_rw.launch_address() };
        let mut idx_ptr = step_indices.address();
        let mut val_ptr = step_scales.address();
        let mut n = count;
        let mut min_mut = immut_bound;
        let mut max_pages = pool_pages;
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut idx_ptr).cast(),
            std::ptr::from_mut(&mut val_ptr).cast(),
            std::ptr::from_mut(&mut n).cast(),
            std::ptr::from_mut(&mut min_mut).cast(),
            std::ptr::from_mut(&mut max_pages).cast(),
        ];

        // Unconditionally `pdl: false` to forbid cross-alias `rw -> ro` PDL overlap.
        let mut config = LaunchConfig::new([grid, 1, 1], [threads, 1, 1]);
        config.pdl = false;

        issued.hold_write(pool_scales_rw.clone());
        issued.hold(step_indices.clone());
        issued.hold(step_scales.clone());

        // SAFETY: `params` matches `reduce_scales_f32(u64, u64, u64, u32, u32, u32)`, bounds are
        // validated above and inside the kernel, and `issued` holds all three leases past the
        // launch on `stream`.
        unsafe { self.kernel.launch_ex(stream, &config, &mut params) }?;
        Ok(issued)
    }
}

/// Per-step mutable scratch holding compact `(page_index, proposed_scale)` outputs before
/// [`ScaleReducer::reduce`] folds them into `table_rw`.
pub struct StepScales {
    indices: Arc<Storage>,
    scales: Arc<Storage>,
    capacity: u32,
}

impl StepScales {
    /// Allocates device scratch for up to `capacity` per-step scale updates.
    pub fn new(device: DeviceId, capacity: u32) -> Result<Self> {
        let cap = capacity.max(1);
        let bytes = (cap as usize) * 4;
        Ok(Self {
            indices: Storage::linear(device, bytes)?,
            scales: Storage::linear(device, bytes)?,
            capacity: cap,
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn indices_lease(&self) -> Lease {
        self.indices.lease()
    }

    pub fn scales_lease(&self) -> Lease {
        self.scales.lease()
    }

    /// Kernel-facing `[count]` U32 page-index scratch tensor.
    pub fn indices_tensor(&self, count: usize) -> Result<Tensor> {
        // SAFETY: `StepScales` owns `self.indices` and its tensor holds its lease.
        unsafe { self.indices.external(0, &[count], DType::U32) }
    }

    /// Kernel-facing `[count]` F32 proposed-scale scratch tensor.
    pub fn scales_tensor(&self, count: usize) -> Result<Tensor> {
        // SAFETY: `StepScales` owns `self.scales` and its tensor holds its lease.
        unsafe { self.scales.external(0, &[count], DType::F32) }
    }
}

/// Backing storage of one per-page array (`written` U8 or one E4M3 `scales` F32 array) under
/// [`PerPageStrategy::HighVirtualAligned`].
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
        immut_pages: usize,
        mutable_index_base: usize,
        virtual_indices: usize,
        elem_bytes: usize,
        fill_word: u32,
        stream: &Stream,
    ) -> Result<Self> {
        let g = DualMapping::granularity(device)?;
        let immut_va_bytes = mutable_index_base
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Invalid("immutable per-page byte span overflows".into()))?;
        if immut_va_bytes > 0 && !immut_va_bytes.is_multiple_of(g) {
            return Err(Error::Invalid(format!(
                "immutable per-page byte span {immut_va_bytes} is not aligned to {g}-byte VMM \
                 granularity"
            )));
        }
        let immut_mapped_bytes = if immut_pages > 0 {
            immut_pages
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
        let mut_indices = virtual_indices.saturating_sub(mutable_index_base);
        let mut_bytes = mut_indices
            .saturating_mul(elem_bytes)
            .max(elem_bytes)
            .next_multiple_of(g);

        let mut layout = Vec::with_capacity(5);
        layout.push((g, SegmentKind::Guard));
        if immut_mapped_bytes > 0 {
            layout.push((immut_mapped_bytes, SegmentKind::DualReadOnly));
            if gap_bytes > 0 {
                layout.push((gap_bytes, SegmentKind::Guard));
            }
        }
        let mut_segment = layout.len();
        layout.push((mut_bytes, SegmentKind::ReadWrite));
        layout.push((g, SegmentKind::Guard));

        let mut mapping = DualMapping::reserve(device, &layout, &[])?;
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

        // Initialize every mapped entry (immutable prefix via WriteLease, mutable via RW Lease).
        let mut issued = Issued::new(stream);
        if immut_mapped_bytes > 0 {
            let rw = mapping.segment_write_lease(1)?;
            issued.join(match elem_bytes {
                1 => platform::write_fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::write_fill_u32(&rw, fill_word, stream)?,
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
            mutable_index_base,
            elem_bytes,
            indices: virtual_indices,
            mut_segment,
        })
    }

    /// Exact mapped physical bytes backing this array (zero estimation).
    fn mapped_bytes(&self) -> usize {
        self.mapping.mapped_bytes()
    }

    /// Kernel-facing contiguous `[indices]` tensor: indices `< immut_mapped_indices` are hardware
    /// `ReadOnly`, any gap `[immut_mapped_indices, mutable_index_base)` is an unmapped `GuardHole`,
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

    /// Resets every mapped entry (both immutable via `WriteLease` and mutable via RW `Lease`),
    /// cleanly skipping any unmapped guard gap.
    fn reset_all(&self, fill_word: u32, stream: &Stream) -> Result<Issued> {
        let mut issued = Issued::new(stream);
        if self.immut_mapped_indices > 0 {
            let rw = self.mapping.segment_write_lease(1)?;
            issued.join(match self.elem_bytes {
                1 => platform::write_fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::write_fill_u32(&rw, fill_word, stream)?,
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
    /// immutable indices through the base-private [`WriteLease`] and mutable indices through the
    /// RW segment [`Lease`]. Refuses any range overlapping the unmapped guard gap.
    fn fill_run(
        &self,
        first: usize,
        count: usize,
        fill_word: u32,
        stream: &Stream,
    ) -> Result<Issued> {
        let mut issued = Issued::new(stream);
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
                1 => platform::write_fill_u8(&rw, fill_word as u8, stream)?,
                _ => platform::write_fill_u32(&rw, fill_word, stream)?,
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

    /// Copies one entry from page `source` to page `target`, handling any combination of
    /// immutable/mutable source and destination (`WriteLease` used whenever `target` lies inside
    /// the hardware-RO immutable prefix).
    fn copy_entry(&self, batch: &mut CopyBatch, target: u64, source: u64) -> Result<()> {
        let immut = self.immut_mapped_indices as u64;
        let mut_base = self.mutable_index_base as u64;
        let limit = self.indices as u64;
        if source >= limit
            || target >= limit
            || (source >= immut && source < mut_base)
            || (target >= immut && target < mut_base)
        {
            return Err(Error::Invalid(format!(
                "per-page copy {source} -> {target} addresses unmapped index (immut < {immut}, mut >= {mut_base}, limit {limit})"
            )));
        }

        let width = self.elem_bytes as u64;
        let src_lease = self
            .mapping
            .kernel_lease()
            .slice(self.base_offset as u64 + source * width, width)?;
        if target < immut {
            let dst_write = self
                .mapping
                .segment_write_lease(1)?
                .slice(target * width, width)?;
            batch.push_write(dst_write, src_lease)?;
        } else {
            let dst_lease = self
                .mapping
                .segment_ro_lease(self.mut_segment)?
                .slice((target - mut_base) * width, width)?;
            batch.push(dst_lease, src_lease)?;
        }
        Ok(())
    }

    fn copy_entry_sm(&self, batch: &mut SmCopyBatch, target: u64, source: u64) -> Result<()> {
        let immut = self.immut_mapped_indices as u64;
        let mut_base = self.mutable_index_base as u64;
        let limit = self.indices as u64;
        if source >= limit
            || target >= limit
            || (source >= immut && source < mut_base)
            || (target >= immut && target < mut_base)
        {
            return Err(Error::Invalid(format!(
                "per-page SM copy {source} -> {target} addresses unmapped index (immut < {immut}, mut >= {mut_base}, limit {limit})"
            )));
        }

        let width = self.elem_bytes as u64;
        let src_lease = self
            .mapping
            .kernel_lease()
            .slice(self.base_offset as u64 + source * width, width)?;
        if target < immut {
            let dst_write = self
                .mapping
                .segment_write_lease(1)?
                .slice(target * width, width)?;
            batch.push_write(dst_write, src_lease)?;
        } else {
            let dst_lease = self
                .mapping
                .segment_ro_lease(self.mut_segment)?
                .slice((target - mut_base) * width, width)?;
            batch.push(dst_lease, src_lease)?;
        }
        Ok(())
    }
}

/// Hardware-RO `DualMapping` (`table_ro` / `table_rw`) holding compact `written` flags and per-part
/// global `pool_scales` for one appended class under [`PerPageStrategy::Compact`].
///
/// Layout inside `mapping`: `[Guard(g), DualReadOnly(mapped_bytes), Guard(g)]`.
/// Kernels see only `segment_ro_lease(1)` (`table_ro`, hardware `ReadOnly`, lent `Access::Read`).
/// Only the base writes `segment_write_lease(1)` (`table_rw`) at publish/reset and via
/// [`ScaleReducer`] (`reduce_scales.ptx`, `pdl = false`).
struct CompactPerPageArray {
    device: DeviceId,
    mapping: Arc<DualMapping>,
    total_indices: usize,
    immutable_bound: usize,
    /// Byte offset of each part's `[total_indices]` F32 `pool_scales` inside segment 1 (`None` for
    /// non-E4M3 parts). `written` (`[total_indices]` U8) always begins at byte offset `0`.
    scale_offsets: Vec<Option<usize>>,
}

impl CompactPerPageArray {
    fn open(
        device: DeviceId,
        total_indices: usize,
        immutable_bound: usize,
        scaled_parts: &[bool],
        stream: &Stream,
    ) -> Result<Self> {
        let g = DualMapping::granularity(device)?;
        let written_bytes = total_indices.max(1);
        let mut cursor = written_bytes.next_multiple_of(ARRAY_ALIGN);
        let scales_bytes = total_indices
            .checked_mul(4)
            .ok_or_else(|| Error::Invalid("compact pool_scales byte length overflows".into()))?;
        let mut scale_offsets = Vec::with_capacity(scaled_parts.len());
        for &scaled in scaled_parts {
            if scaled {
                scale_offsets.push(Some(cursor));
                cursor = cursor
                    .checked_add(scales_bytes.max(4).next_multiple_of(ARRAY_ALIGN))
                    .ok_or_else(|| Error::Invalid("compact per-page layout overflows".into()))?;
            } else {
                scale_offsets.push(None);
            }
        }
        let mapped_bytes = cursor.max(ARRAY_ALIGN).next_multiple_of(g);

        let mut mapping = DualMapping::reserve(
            device,
            &[
                (g, SegmentKind::Guard),
                (mapped_bytes, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
            ],
            &[],
        )?;
        mapping.create_segment_local(1)?;
        let mapping = Arc::new(mapping);

        // Initialize written = 0 and every pool_scales = UNIT_SCALE via base-private WriteLease.
        let rw = mapping.segment_write_lease(1)?;
        let mut issued = Issued::new(stream);
        if total_indices > 0 {
            issued.join(platform::write_fill_u8(
                &rw.slice(0, total_indices as u64)?,
                0,
                stream,
            )?)?;
            for offset in scale_offsets.iter().flatten().copied() {
                issued.join(platform::write_fill_u32(
                    &rw.slice(offset as u64, scales_bytes as u64)?,
                    UNIT_SCALE,
                    stream,
                )?)?;
            }
        }
        drop(issued);

        Ok(Self {
            device,
            mapping,
            total_indices,
            immutable_bound,
            scale_offsets,
        })
    }

    /// Exact mapped physical bytes backing this compact array (zero estimation).
    fn mapped_bytes(&self) -> usize {
        self.mapping.mapped_bytes()
    }

    /// Kernel-facing hardware-RO `(written, pool_scales)` tensors (`table_ro`).
    fn tensors(&self) -> Result<(Tensor, Vec<Option<Tensor>>)> {
        let ro = self.mapping.segment_ro_lease(1)?;
        let dev = ops::cuda(self.device.0 as usize);
        let written_slice = ro.slice(0, self.total_indices as u64)?;
        // SAFETY: `written_slice` is a hardware-RO slice over `mapping` segment 1.
        let written =
            unsafe { ops::external(&written_slice, &[self.total_indices], DType::U8, &dev) }?;

        let scales_bytes = (self.total_indices * 4) as u64;
        let scales = self
            .scale_offsets
            .iter()
            .map(|offset| match offset {
                Some(off) => {
                    let slice = ro.slice(*off as u64, scales_bytes)?;
                    // SAFETY: `slice` is a hardware-RO slice over `mapping` segment 1.
                    Ok(Some(unsafe {
                        ops::external(&slice, &[self.total_indices], DType::F32, &dev)
                    }?))
                }
                None => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;

        Ok((written, scales))
    }

    /// Resets `[first, first + count)` via base-private `table_rw` (`written = 0`, `scales = 1.0`).
    fn reset_run(&self, first: usize, count: usize, stream: &Stream) -> Result<Issued> {
        let mut issued = Issued::new(stream);
        if count == 0 {
            return Ok(issued);
        }
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::Invalid("compact per-page reset overflows".into()))?;
        if end > self.total_indices {
            return Err(Error::Invalid(format!(
                "compact per-page reset [{first}, {end}) exceeds {} indices",
                self.total_indices
            )));
        }
        let rw = self.mapping.segment_write_lease(1)?;
        issued.join(platform::write_fill_u8(
            &rw.slice(first as u64, count as u64)?,
            0,
            stream,
        )?)?;
        for offset in self.scale_offsets.iter().flatten().copied() {
            let at = offset as u64 + (first * 4) as u64;
            issued.join(platform::write_fill_u32(
                &rw.slice(at, (count * 4) as u64)?,
                UNIT_SCALE,
                stream,
            )?)?;
        }
        Ok(issued)
    }

    /// Marks `[first, first + count)` written (`1u8`) via base-private `table_rw` (maintained at
    /// publish).
    fn mark_written(&self, first: usize, count: usize, stream: &Stream) -> Result<Issued> {
        let mut issued = Issued::new(stream);
        if count == 0 {
            return Ok(issued);
        }
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::Invalid("compact mark_written range overflows".into()))?;
        if end > self.total_indices {
            return Err(Error::Invalid(format!(
                "compact mark_written [{first}, {end}) exceeds {} indices",
                self.total_indices
            )));
        }
        let rw = self.mapping.segment_write_lease(1)?;
        issued.join(platform::write_fill_u8(
            &rw.slice(first as u64, count as u64)?,
            1,
            stream,
        )?)?;
        Ok(issued)
    }

    /// Copies compact `written` and `pool_scales` entries from `source` (`table_ro`) to `target`
    /// (`table_rw`) via `CopyBatch::push_write`.
    fn copy_entry(&self, batch: &mut CopyBatch, target: u64, source: u64) -> Result<()> {
        let limit = self.total_indices as u64;
        if source >= limit || target >= limit {
            return Err(Error::Invalid(format!(
                "compact per-page copy {source} -> {target} exceeds {limit} indices"
            )));
        }
        let ro = self.mapping.segment_ro_lease(1)?;
        let rw = self.mapping.segment_write_lease(1)?;
        batch.push_write(rw.slice(target, 1)?, ro.slice(source, 1)?)?;
        for offset in self.scale_offsets.iter().flatten().copied() {
            let base = offset as u64;
            batch.push_write(
                rw.slice(base + target * 4, 4)?,
                ro.slice(base + source * 4, 4)?,
            )?;
        }
        Ok(())
    }

    fn copy_entry_sm(&self, batch: &mut SmCopyBatch, target: u64, source: u64) -> Result<()> {
        let limit = self.total_indices as u64;
        if source >= limit || target >= limit {
            return Err(Error::Invalid(format!(
                "compact per-page SM copy {source} -> {target} exceeds {limit} indices"
            )));
        }
        let ro = self.mapping.segment_ro_lease(1)?;
        let rw = self.mapping.segment_write_lease(1)?;
        batch.push_write(rw.slice(target, 1)?, ro.slice(source, 1)?)?;
        for offset in self.scale_offsets.iter().flatten().copied() {
            let base = offset as u64;
            batch.push_write(
                rw.slice(base + target * 4, 4)?,
                ro.slice(base + source * 4, 4)?,
            )?;
        }
        Ok(())
    }

    /// Reduces per-step `step_scales` for `part` into global `pool_scales` in `table_rw` via
    /// [`ScaleReducer`] (`reduce_scales.ptx`, `pdl = false`), skipping immutable pages
    /// (`< immutable_bound`) and out-of-bounds/non-finite entries.
    fn reduce_scales(
        &self,
        part: usize,
        reducer: &ScaleReducer,
        step_indices: &Lease,
        step_scales: &Lease,
        count: u32,
        stream: &Stream,
    ) -> Result<Issued> {
        let offset = self
            .scale_offsets
            .get(part)
            .copied()
            .flatten()
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "part {part} has no E4M3 pool_scales in compact per-page storage"
                ))
            })?;
        let pool_pages = u32::try_from(self.total_indices)
            .map_err(|_| Error::Invalid("compact pool_pages exceeds u32".into()))?;
        let immut_bound = u32::try_from(self.immutable_bound)
            .map_err(|_| Error::Invalid("compact immutable_bound exceeds u32".into()))?;
        let rw = self
            .mapping
            .segment_write_lease(1)?
            .slice(offset as u64, (self.total_indices * 4) as u64)?;
        reducer.reduce(
            &rw,
            (step_indices, step_scales),
            (count, immut_bound, pool_pages),
            stream,
        )
    }

    /// Returns the base-private `table_ro` lease for testing fault isolation.
    #[cfg(test)]
    fn ro_lease(&self) -> Result<Lease> {
        Ok(self.mapping.segment_ro_lease(1)?)
    }
}

/// What an arena on a device takes its per-page state with: its device and the peers that address
/// it, the epoch that keys its region's memory (`None` for storage the rank's own epoch keys), the
/// rank's storage owner, and the stream the state is initialized on.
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
    /// Preferred 2 MiB-aligned split `[DualReadOnly(immut) | (Guard) | ReadWrite(mut)]`.
    Split {
        written: SplitPerPageArray,
        scales: Vec<Option<SplitPerPageArray>>,
    },
    /// Automatic fallback: compact hardware-RO `DualMapping` (`table_ro` / `table_rw`).
    Compact(CompactPerPageArray),
}

/// One appended class's per-page state (`written` flags and per-part E4M3 `scales`).
pub(crate) struct PerPage {
    pub(crate) class: u8,
    pub(crate) strategy: PerPageStrategy,
    pub(crate) align: u64,
    /// The key each scale plane is retained under at the Storage Server and its GPU, in the
    /// parts' order; `None` for a part of no scales or a plane local to the process.
    pub(crate) scale_keys: Vec<Option<(storage::Key, [u8; 16])>>,
    scaled_parts: Vec<bool>,
    backing: PerPageBacking,
}

impl PerPage {
    /// Creates per-page state for appended class `class` over `immut_pages` immutable pages and
    /// `mut_pages` mutable pages, automatically choosing [`PerPageStrategy::HighVirtualAligned`]
    /// or [`PerPageStrategy::Compact`].
    pub(crate) fn new(
        class: u8,
        appended: &Appended,
        positions: u32,
        (immut_pages, mut_pages): (usize, usize),
        caps: KernelPageIndexCaps,
        device: Option<(DeviceId, &Stream)>,
    ) -> Result<Self> {
        let granularity = match device {
            Some((dev, _)) => DualMapping::granularity(dev)?,
            None => MAX_ALIGN as usize,
        };
        let strategy = select_per_page_strategy(
            immut_pages,
            mut_pages,
            appended.align,
            positions,
            granularity,
            caps,
        );
        let scaled_parts: Vec<bool> = appended.parts.iter().map(|part| part.scaled()).collect();

        let backing = match (strategy, device) {
            (
                PerPageStrategy::HighVirtualAligned {
                    immut_pages,
                    mutable_index_base,
                    virtual_indices,
                },
                Some((dev, stream)),
            ) => {
                let written = SplitPerPageArray::open(
                    dev,
                    immut_pages,
                    mutable_index_base,
                    virtual_indices,
                    1,
                    0,
                    stream,
                )?;
                let scales = scaled_parts
                    .iter()
                    .map(|&scaled| {
                        scaled
                            .then(|| {
                                SplitPerPageArray::open(
                                    dev,
                                    immut_pages,
                                    mutable_index_base,
                                    virtual_indices,
                                    4,
                                    UNIT_SCALE,
                                    stream,
                                )
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                PerPageBacking::Split { written, scales }
            }
            (
                PerPageStrategy::Compact {
                    total_indices,
                    immutable_bound,
                },
                Some((dev, stream)),
            ) => PerPageBacking::Compact(CompactPerPageArray::open(
                dev,
                total_indices,
                immutable_bound,
                &scaled_parts,
                stream,
            )?),
            (_, None) => PerPageBacking::Meta,
        };

        Ok(Self {
            class,
            strategy,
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
        caps: KernelPageIndexCaps,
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
                caps,
                Some((taken.device, taken.stream)),
            );
        }

        let granularity = DualMapping::granularity(taken.device)?;
        let strategy =
            select_per_page_strategy(0, indices, appended.align, positions, granularity, caps);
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
            strategy,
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
        self.strategy.indices()
    }

    pub(crate) fn strategy(&self) -> PerPageStrategy {
        self.strategy
    }

    pub(crate) fn is_compact(&self) -> bool {
        self.strategy.is_compact()
    }

    pub(crate) fn has_scaled_parts(&self) -> bool {
        self.scaled_parts.iter().any(|&scaled| scaled)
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
            PerPageBacking::Compact(compact) => compact.mapped_bytes(),
        }
    }

    /// Kernel-facing `(written, scales)` tensors.
    ///
    /// - Under [`PerPageStrategy::HighVirtualAligned`]: `[0, immut_pages)` is hardware RO,
    ///   `[mutable_index_base, virtual_indices)` is hardware RW.
    /// - Under [`PerPageStrategy::Compact`]: whole `written` and `pool_scales` live in hardware RO
    ///   `table_ro` and are lent `Access::Read`.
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
            PerPageBacking::Compact(compact) => compact.tensors(),
        }
    }

    /// Resets `[first, first + count)` (`written = 0`, `scales = 1.0f32`), routing immutable or
    /// compact ranges through base-private [`WriteLease`].
    pub(crate) fn reset_run(&self, first: usize, count: usize, stream: &Stream) -> Result<Issued> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Issued::new(stream)),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                let mut issued = Issued::new(stream);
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
            PerPageBacking::Compact(compact) => compact.reset_run(first, count, stream),
        }
    }

    /// Resets every mapped page of this class (`written = 0`, `scales = 1.0f32`).
    pub(crate) fn reset_all(&self, stream: &Stream) -> Result<Issued> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Issued::new(stream)),
            PerPageBacking::Shared { indices, .. } => self.reset_run(0, *indices, stream),
            PerPageBacking::Split { written, scales } => {
                let mut issued = written.reset_all(0, stream)?;
                for arr in scales.iter().flatten() {
                    issued.join(arr.reset_all(UNIT_SCALE, stream)?)?;
                }
                Ok(issued)
            }
            PerPageBacking::Compact(compact) => compact.reset_run(0, compact.total_indices, stream),
        }
    }

    /// Marks `[first, first + count)` written (`1u8`) via base-private [`WriteLease`] (used by
    /// base publish paths in both `HighVirtualAligned` immutable prefix and `Compact` mode).
    pub(crate) fn mark_written(
        &self,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Issued> {
        match &self.backing {
            PerPageBacking::Meta => Ok(Issued::new(stream)),
            PerPageBacking::Shared { written, .. } => {
                if count == 0 {
                    return Ok(Issued::new(stream));
                }
                let flags = written.lease().slice(first as u64, count as u64)?;
                Ok(platform::fill_u8(&flags, 1, stream)?)
            }
            PerPageBacking::Split { written, .. } => written.fill_run(first, count, 1, stream),
            PerPageBacking::Compact(compact) => compact.mark_written(first, count, stream),
        }
    }

    /// Pushes per-page metadata copies for a page move (`source` -> `target`) onto `batch`.
    pub(crate) fn push_move(&self, batch: &mut CopyBatch, target: u64, source: u64) -> Result<()> {
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                batch.push(
                    written.lease().slice(target, 1)?,
                    written.lease().slice(source, 1)?,
                )?;
                for scale in scales.iter().flatten() {
                    batch.push(
                        scale.lease().slice(4 * target, 4)?,
                        scale.lease().slice(4 * source, 4)?,
                    )?;
                }
                Ok(())
            }
            PerPageBacking::Split { written, scales } => {
                written.copy_entry(batch, target, source)?;
                for arr in scales.iter().flatten() {
                    arr.copy_entry(batch, target, source)?;
                }
                Ok(())
            }
            PerPageBacking::Compact(compact) => compact.copy_entry(batch, target, source),
        }
    }

    /// Pushes per-page metadata copies (`source` -> `target`) onto a shared [`SmCopyBatch`] so
    /// `Publisher` and `"trial"` evacuation carry `written` flags and FP8 `scales` in the same
    /// batched SM copy launch (`pdl = false`).
    pub(crate) fn push_sm_move(
        &self,
        batch: &mut SmCopyBatch,
        target: u64,
        source: u64,
    ) -> Result<()> {
        match &self.backing {
            PerPageBacking::Meta => Ok(()),
            PerPageBacking::Shared {
                written, scales, ..
            } => {
                batch.push(
                    written.lease().slice(target, 1)?,
                    written.lease().slice(source, 1)?,
                )?;
                for scale in scales.iter().flatten() {
                    batch.push(
                        scale.lease().slice(4 * target, 4)?,
                        scale.lease().slice(4 * source, 4)?,
                    )?;
                }
                Ok(())
            }
            PerPageBacking::Split { written, scales } => {
                written.copy_entry_sm(batch, target, source)?;
                for arr in scales.iter().flatten() {
                    arr.copy_entry_sm(batch, target, source)?;
                }
                Ok(())
            }
            PerPageBacking::Compact(compact) => compact.copy_entry_sm(batch, target, source),
        }
    }

    /// Reduces per-step E4M3 scales into global `pool_scales` (`table_rw`) in `Compact` mode.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if called on a non-compact or non-device `PerPage`, or if `part`
    /// is not E4M3-scaled.
    pub(crate) fn reduce_compact_scales(
        &self,
        part: usize,
        reducer: &ScaleReducer,
        step_indices: &Lease,
        step_scales: &Lease,
        count: u32,
        stream: &Stream,
    ) -> Result<Issued> {
        let PerPageBacking::Compact(compact) = &self.backing else {
            return Err(Error::Invalid(
                "reduce_compact_scales applies only to device Compact per-page storage".into(),
            ));
        };
        compact.reduce_scales(part, reducer, step_indices, step_scales, count, stream)
    }

    #[cfg(test)]
    pub(crate) fn compact_ro_lease(&self) -> Option<Lease> {
        match &self.backing {
            PerPageBacking::Compact(compact) => compact.ro_lease().ok(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_prefers_high_virtual_aligned_when_kernels_and_bounds_allow() {
        let g = 2 << 20;
        let caps = KernelPageIndexCaps::builtin_default();

        // Single mutable arena (immut_pages == 0): mutable_index_base == 0, no inflation.
        assert_eq!(
            select_per_page_strategy(0, 8192, 65536, 64, g, caps),
            PerPageStrategy::HighVirtualAligned {
                immut_pages: 0,
                mutable_index_base: 0,
                virtual_indices: 8192,
            }
        );

        // Dual arena (Qwen3.6 scale: 120,000 immut pages + 20,000 mut pages, page=64, align=64K):
        // aligns immutable/mutable boundary to 2 MiB (`2_097_152`), virtual slots = 2,117,152 * 64
        // = 135,497,728 << i32::MAX -> prefers HighVirtualAligned.
        assert_eq!(
            select_per_page_strategy(120_000, 20_000, 65536, 64, g, caps),
            PerPageStrategy::HighVirtualAligned {
                immut_pages: 120_000,
                mutable_index_base: g,
                virtual_indices: g + 20_000,
            }
        );
    }

    #[test]
    fn selector_auto_falls_back_to_compact_when_kernel_caps_or_bounds_forbid() {
        let g = 2 << 20;
        let caps = KernelPageIndexCaps::builtin_default();

        // Non-64-bit page-index kernel -> auto-fallback to Compact.
        let unsafe_idx = KernelPageIndexCaps {
            index_64bit_safe: false,
            ..caps
        };
        assert_eq!(
            select_per_page_strategy(4096, 1024, 65536, 64, g, unsafe_idx),
            PerPageStrategy::Compact {
                total_indices: 5120,
                immutable_bound: 4096,
            }
        );

        // Kernel sizing scratch by virtual blocks.shape[0] -> auto-fallback to Compact.
        let scratch_dep = KernelPageIndexCaps {
            scratch_independent_of_blocks_dim0: false,
            ..caps
        };
        assert_eq!(
            select_per_page_strategy(4096, 1024, 65536, 64, g, scratch_dep),
            PerPageStrategy::Compact {
                total_indices: 5120,
                immutable_bound: 4096,
            }
        );

        // Virtual slots exceeding max_virtual_slots (e.g. positions = 2048 so 2M * 2048 > i32::MAX)
        // -> auto-fallback to Compact.
        assert_eq!(
            select_per_page_strategy(4096, 1024, 65536, 2048, g, caps),
            PerPageStrategy::Compact {
                total_indices: 5120,
                immutable_bound: 4096,
            }
        );
    }

    #[test]
    fn reduce_scales_ptx_declares_expected_entry_and_guards() {
        let ptx = std::str::from_utf8(REDUCE_SCALES_PTX).expect("valid UTF-8 PTX");
        assert!(ptx.contains(".visible .entry reduce_scales_f32("));
        assert!(ptx.contains("param_immut_bound"));
        assert!(ptx.contains("param_pool_pages"));
        assert!(ptx.contains("atom.global.max.u32"));
        assert!(ptx.contains("st.global.u32"));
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
        use crate::memory::context::{ContextLayout, StateField};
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
        const TEST_NAME: &str = "memory::pool::per_page::tests::high_virtual_aligned_enforces_ro_immut_guard_gap_and_rw_mut_on_gpu";
        let (layout, appended) = scaled_appended();
        let device = DeviceId(0);
        let g = DualMapping::granularity(device).unwrap();

        if let Ok(mode) = std::env::var(MODE_ENV) {
            let stream = Stream::new(device).unwrap();
            let state = PerPage::new(
                0,
                &appended,
                layout.positions,
                (1024, 512),
                KernelPageIndexCaps::builtin_default(),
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
                    // For 1024 immut pages, scales maps 1 * g bytes (= g/4 indices) and places a
                    // GuardHole between index g/4 and mutable_index_base (= g).
                    let gap_index = (g / 4 + 16) as u64;
                    launch_write_u32(device, &stream, s_addr + gap_index * 4, 2.0_f32.to_bits())
                        .expect_err("kernel write to scales guard gap must fault")
                }
                other => panic!("unexpected mode {other}"),
            };
            assert_illegal_address(err, &mode);
            return;
        }

        let stream = Stream::new(device).unwrap();
        let state = PerPage::new(
            0,
            &appended,
            layout.positions,
            (1024, 512),
            KernelPageIndexCaps::builtin_default(),
            Some((device, &stream)),
        )
        .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            state.strategy(),
            PerPageStrategy::HighVirtualAligned {
                immut_pages: 1024,
                mutable_index_base: g,
                virtual_indices: g + 512,
            }
        );
        // written (immut g + mut g) + keys scales (immut g + mut g, gap is 0 B GuardHole!) +
        // values scales (immut g + mut g) = 6 * g exact physical bytes.
        assert_eq!(state.mapped_bytes(), 6 * g);

        let (written, scales) = state.tensors().unwrap();
        let k_scales = scales[0].as_ref().unwrap();
        let w_op = ops::operand(&written).unwrap();
        let s_op = ops::operand(k_scales).unwrap();
        let w_lease = w_op.lease().unwrap();
        let s_lease = s_op.lease().unwrap();

        // Base marks immutable indices 10..20 written via WriteLease.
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

        // Move mutable page `g + 5` metadata into immutable page `42` via base CopyBatch::push_write.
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

    #[test]
    #[ignore = "requires a CUDA device"]
    fn compact_fallback_enforces_ro_written_and_reduces_step_scales_on_gpu() {
        const MODE_ENV: &str = "HLSE_PER_PAGE_COMPACT_FAULT_MODE";
        const TEST_NAME: &str = "memory::pool::per_page::tests::compact_fallback_enforces_ro_written_and_reduces_step_scales_on_gpu";
        let (layout, appended) = scaled_appended();
        let device = DeviceId(0);
        let g = DualMapping::granularity(device).unwrap();
        let compact_caps = KernelPageIndexCaps {
            index_64bit_safe: false,
            ..KernelPageIndexCaps::builtin_default()
        };

        if let Ok(mode) = std::env::var(MODE_ENV) {
            let stream = Stream::new(device).unwrap();
            let state = PerPage::new(
                0,
                &appended,
                layout.positions,
                (16, 32),
                compact_caps,
                Some((device, &stream)),
            )
            .unwrap();
            stream.synchronize().unwrap();
            let (written, scales) = state.tensors().unwrap();
            let k_scales = scales[0].as_ref().unwrap();
            let err = match mode.as_str() {
                "write_compact_written" => launch_write_u8(
                    device,
                    &stream,
                    ops::operand(&written).unwrap().address() + 20,
                    1,
                )
                .expect_err("kernel write to compact table_ro written must fault"),
                "write_compact_scales" => launch_write_u32(
                    device,
                    &stream,
                    ops::operand(k_scales).unwrap().address() + 20 * 4,
                    2.0_f32.to_bits(),
                )
                .expect_err("kernel write to compact table_ro pool_scales must fault"),
                other => panic!("unexpected mode {other}"),
            };
            assert_illegal_address(err, &mode);
            return;
        }

        let stream = Stream::new(device).unwrap();
        let state = PerPage::new(
            0,
            &appended,
            layout.positions,
            (16, 32),
            compact_caps,
            Some((device, &stream)),
        )
        .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            state.strategy(),
            PerPageStrategy::Compact {
                total_indices: 48,
                immutable_bound: 16,
            }
        );
        assert!(state.is_compact());
        assert_eq!(state.mapped_bytes(), g);
        assert!(state.compact_ro_lease().is_some());

        // Base updates `written` via `table_rw`.
        drop(state.mark_written(4, 3, &stream).unwrap());
        stream.synchronize().unwrap();
        let (written, scales) = state.tensors().unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_lease = w_op.lease().unwrap();
        let mut flags = [0_u8; 8];
        platform::copy_to_host(&mut flags, &w_lease.slice(0, 8).unwrap(), &stream).unwrap();
        assert_eq!(flags, [0, 0, 0, 0, 1, 1, 1, 0]);

        // Exercise ScaleReducer (`reduce_scales.ptx`) across valid growth, fresh-page replace
        // `< 1.0f32`, immutable-bound skipping, OOB skipping, and 0/neg/Inf/NaN filtering.
        let reducer = ScaleReducer::new(device).unwrap();
        let step = StepScales::new(device, 16).unwrap();
        let indices: Vec<u32> = vec![
            5,                       // immutable (< 16) -> ignored
            5 | SCALE_REPLACE_FLAG,  // immutable with replace -> ignored
            48,                      // OOB (>= 48) -> ignored
            NO_PAGE,                 // OOB -> ignored
            16,                      // zero -> ignored
            16,                      // negative -> ignored
            16,                      // +Inf -> ignored
            16,                      // NaN -> ignored
            17,                      // mutable grow 2.25
            17,                      // mutable grow 4.50 (wins max)
            17,                      // mutable grow 3.00 (loses max)
            18 | SCALE_REPLACE_FLAG, // fresh page exact store 0.03125 (< 1.0)
        ];
        let vals: Vec<f32> = vec![
            99.0,
            0.25,
            50.0,
            50.0,
            0.0,
            -5.0,
            f32::INFINITY,
            f32::NAN,
            2.25,
            4.50,
            3.00,
            0.03125,
        ];
        assert_eq!(indices.len(), vals.len());
        platform::copy_from_host(
            &step
                .indices_lease()
                .slice(0, (indices.len() * 4) as u64)
                .unwrap(),
            bytemuck::cast_slice(&indices),
            &stream,
        )
        .unwrap()
        .wait()
        .unwrap();
        platform::copy_from_host(
            &step
                .scales_lease()
                .slice(0, (vals.len() * 4) as u64)
                .unwrap(),
            bytemuck::cast_slice(&vals),
            &stream,
        )
        .unwrap()
        .wait()
        .unwrap();

        state
            .reduce_compact_scales(
                0,
                &reducer,
                &step.indices_lease(),
                &step.scales_lease(),
                indices.len() as u32,
                &stream,
            )
            .unwrap()
            .wait()
            .unwrap();

        let k_scales = scales[0].as_ref().unwrap();
        let s_op = ops::operand(k_scales).unwrap();
        let s_lease = s_op.lease().unwrap();
        let mut host_scales = vec![0.0_f32; 48];
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut host_scales),
            &s_lease.slice(0, 48 * 4).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(host_scales[5], 1.0_f32, "immutable page scale untouched");
        assert_eq!(host_scales[16], 1.0_f32, "0/neg/Inf/NaN inputs ignored");
        assert_eq!(host_scales[17], 4.5_f32, "monotonic atomicMax kept 4.5");
        assert_eq!(
            host_scales[18], 0.03125_f32,
            "SCALE_REPLACE_FLAG preserved < 1.0 initial page scale"
        );
        for (i, &s) in host_scales.iter().enumerate() {
            if i != 17 && i != 18 {
                assert_eq!(s, 1.0_f32, "unexpected scale change at index {i}");
            }
        }

        for mode in ["write_compact_written", "write_compact_scales"] {
            run_child(TEST_NAME, MODE_ENV, mode);
        }
    }
}
