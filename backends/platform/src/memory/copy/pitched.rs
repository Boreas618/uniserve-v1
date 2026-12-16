//! Pitched copies: layers of rows at a byte pitch in each operand, submitted
//! as one `cuMemcpy3DBatchAsync` call between device memory and as one
//! `cuMemcpy2DAsync` per layer with a page-locked end.

use super::{COPY_BATCH_CAPACITY, require_batch_stream, trace_copy_entry};
use crate::Background;
use crate::driver::{Handle, driver};
use crate::memory::lease::{Access, Event, Lease, Memory, ReadOnly, Recording};
use crate::sys::cuda as sys;
use crate::{Error, Result, Stream};

/// One pitched copy of `depth` layers of `height` rows of `width` bytes.
///
/// Row `y` of layer `z` starts at `base + (z * layer + y) * pitch` in each
/// operand, where `base` is the first byte its lease lends: `pitch` is the
/// byte distance between rows and `layer` the number of rows between layer
/// starts. With `height == 1` the pitch is unused, and with `depth == 1` the
/// layer is unused. Every row of every layer lies inside its operand's lease
/// ([`Pitched::validate`] / [`PitchedBatch::push`] checks it).
///
/// Parameterized by destination lease access `A` (default [`ReadOnly`], or
/// [`crate::ReadWrite`] for base-private writable dual-mapping aliases).
#[derive(Clone, Debug)]
pub struct Pitched<A: Access = ReadOnly> {
    pub destination: Lease<A>,
    pub destination_pitch: usize,
    pub destination_layer: usize,
    pub source: Lease,
    pub source_pitch: usize,
    pub source_layer: usize,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl<A: Access> Pitched<A> {
    /// Constructs a contiguous 1D pitched copy (`height == 1, depth == 1`) between equal-length
    /// leases.
    pub fn linear(destination: Lease<A>, source: Lease) -> Result<Self> {
        if destination.bytes() != source.bytes() {
            return Err(Error::invalid(format!(
                "linear pitched copy lengths differ (dst={}, src={})",
                destination.bytes(),
                source.bytes()
            )));
        }
        let bytes = usize::try_from(destination.bytes())
            .map_err(|_| Error::invalid("linear pitched copy length exceeds address space"))?;
        let copy = Self {
            destination,
            destination_pitch: bytes,
            destination_layer: 1,
            source,
            source_pitch: bytes,
            source_layer: 1,
            width: bytes,
            height: 1,
            depth: 1,
        };
        copy.validate()?;
        Ok(copy)
    }

    /// Total payload bytes transferred by this copy (`width * height * depth`).
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.width
            .saturating_mul(self.height)
            .saturating_mul(self.depth)
    }

    /// Whether this copy transfers a single contiguous 1D byte range.
    #[must_use]
    pub const fn is_linear(&self) -> bool {
        self.depth == 1
            && (self.height == 1
                || (self.source_pitch == self.width && self.destination_pitch == self.width))
    }

    /// Collapses tightly packed 2D (`depth == 1`) copies into canonical contiguous 1D form and
    /// canonicalizes single-row pitches.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        if self.depth == 1 {
            if self.height == 1 {
                self.source_pitch = self.width;
                self.destination_pitch = self.width;
                self.source_layer = 1;
                self.destination_layer = 1;
            } else if self.source_pitch == self.width
                && self.destination_pitch == self.width
                && let Some(total) = self.width.checked_mul(self.height)
            {
                self.width = total;
                self.height = 1;
                self.source_pitch = total;
                self.destination_pitch = total;
                self.source_layer = 1;
                self.destination_layer = 1;
            }
        }
        self
    }

    /// Validates positive extents, non-overlapping row/layer strides, and that every row of every
    /// layer lies strictly within its source and destination [`Lease`].
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 || self.depth == 0 {
            return Err(Error::invalid("pitched copy extents must be positive"));
        }
        if self.height > 1
            && (self.destination_pitch < self.width || self.source_pitch < self.width)
        {
            return Err(Error::invalid(format!(
                "pitched copy rows of {} bytes overlap with pitches {} and {}",
                self.width, self.destination_pitch, self.source_pitch
            )));
        }
        if self.depth > 1
            && (self.destination_layer < self.height || self.source_layer < self.height)
        {
            return Err(Error::invalid(format!(
                "pitched copy layers of {} rows overlap with layer heights {} and {}",
                self.height, self.destination_layer, self.source_layer
            )));
        }

        for (operand, lease_bytes, pitch, layer) in [
            (
                "destination",
                self.destination.bytes(),
                self.destination_pitch,
                self.destination_layer,
            ),
            (
                "source",
                self.source.bytes(),
                self.source_pitch,
                self.source_layer,
            ),
        ] {
            let span = self.span(pitch, layer).filter(|&span| span <= lease_bytes);
            if span.is_none() {
                return Err(Error::invalid(format!(
                    "a pitched copy's {operand} of {} layers of {} rows of {} bytes at a pitch \
                     of {pitch} and {layer} rows a layer reaches past its lease of {lease_bytes} \
                     bytes",
                    self.depth, self.height, self.width,
                )));
            }
        }
        Ok(())
    }

    /// The bytes an operand of row stride `pitch` and `layer` rows a layer spans from its first
    /// byte to the end of its last row; `None` past the address space.
    pub(crate) fn span(&self, pitch: usize, layer: usize) -> Option<u64> {
        let (row, layer) = self.strides(pitch, layer)?;
        let last_layer = (self.depth - 1).checked_mul(layer)?;
        let last_row = (self.height - 1).checked_mul(row)?;
        let span = last_layer.checked_add(last_row)?.checked_add(self.width)?;
        u64::try_from(span).ok()
    }

    /// An operand's byte distance between rows and between layers: the pitch, or the row itself
    /// when a layer holds one row and the pitch is unused; `layer` rows, or the unused layer of a
    /// one-layer copy.
    fn strides(&self, pitch: usize, layer: usize) -> Option<(usize, usize)> {
        let row = if self.height > 1 { pitch } else { self.width };
        let layer = if self.depth > 1 {
            layer.checked_mul(row)?
        } else {
            0
        };
        Some((row, layer))
    }

    /// Whether both ends are device memory, which the batched call copies.
    pub(crate) fn between_devices(&self) -> bool {
        self.destination.raw_memory() == Memory::Device && self.source.memory() == Memory::Device
    }

    pub(crate) fn dst_address(&self) -> u64 {
        self.destination.raw_address()
    }

    pub(crate) fn dst_trace_id(&self) -> u64 {
        self.destination.trace_id()
    }

    pub(crate) fn src_address(&self) -> u64 {
        self.source.address()
    }

    pub(crate) fn src_trace_id(&self) -> u64 {
        self.source.trace_id()
    }

    pub(crate) fn operand(
        &self,
        pointer: u64,
        pitch: usize,
        layer: usize,
    ) -> sys::CUmemcpy3DOperand {
        // For pointer operands the driver measures rows in bytes (the element
        // of an untyped pointer is one byte) and layers in rows.
        sys::CUmemcpy3DOperand {
            type_: sys::CU_MEMCPY_OPERAND_TYPE_POINTER,
            op: sys::CUmemcpy3DOperand_st__bindgen_ty_1 {
                ptr: sys::CUmemcpy3DOperand_st__bindgen_ty_1__bindgen_ty_1 {
                    ptr: pointer,
                    rowLength: if self.height > 1 { pitch } else { self.width },
                    layerHeight: if self.depth > 1 { layer } else { self.height },
                    locHint: sys::CUmemLocation::default(),
                },
            },
        }
    }
}

/// Pitched copies submitted together: those between device memory as one
/// `cuMemcpy3DBatchAsync_v2` call, those with a page-locked end as one
/// `cuMemcpy2DAsync_v2` per layer. The same ordering rules as
/// [`CopyBatch`](super::CopyBatch) apply.
#[derive(Clone, Debug)]
pub struct PitchedBatch<A: Access = ReadOnly> {
    copies: Vec<Pitched<A>>,
}

impl<A: Access> Default for PitchedBatch<A> {
    fn default() -> Self {
        Self { copies: Vec::new() }
    }
}

impl<A: Access> PitchedBatch<A> {
    /// An empty batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one copy after checking that its rows and layers do not overlap and lie inside
    /// their leases.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a copy of no byte, overlapping rows or layers, or an
    /// operand that reaches past its lease.
    pub fn push(&mut self, copy: Pitched<A>) -> Result<()> {
        copy.validate()?;
        self.copies.push(copy);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.copies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.copies.is_empty()
    }

    pub fn copies(&self) -> &[Pitched<A>] {
        &self.copies
    }

    /// Submits every copy on `stream`, behind the work the stream holds; an
    /// empty batch submits nothing. The copies between device memory are one
    /// `cuMemcpy3DBatchAsync_v2` call per [`COPY_BATCH_CAPACITY`] copies; a copy
    /// with a page-locked end is one `cuMemcpy2DAsync_v2` per layer, reading its
    /// source in stream order. The returned work holds every copy's leases.
    ///
    /// # Errors
    ///
    /// [`Error::Capturing`] on a capturing stream, [`Error::InvalidArgument`] on the legacy
    /// NULL stream; the driver's refusal, after which the copies submitted before it stay held.
    pub fn submit(&self, stream: &Stream) -> Result<Event<Recording>> {
        self.submit_impl(stream, 0, None, true)
    }

    /// Like [`Self::submit`], for page-tracked KV scale transfers whose source contents and
    /// cross-stream ordering are already recorded in `Range::Page` space.
    pub fn submit_paged(&self, stream: &Stream) -> Result<Event<Recording>> {
        self.submit_impl(stream, 0, None, false)
    }

    /// Submits every copy on `stream` with explicit `CUDA_MEMCPY3D_BATCH_OP::flags`, optional
    /// background [`crate::driver_gate`] pacing, and caller-controlled source address-space
    /// tracing (`trace_source = false` for page-tracked KV/state arenas; used by
    /// [`crate::runtime::CopyEngine`]).
    pub(crate) fn submit_with(
        &self,
        stream: &Stream,
        flags: u32,
        background: Option<&Background>,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        self.submit_impl(stream, flags, background, trace_source)
    }

    fn submit_impl(
        &self,
        stream: &Stream,
        flags: u32,
        background: Option<&Background>,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        if self.is_empty() {
            return Ok(issued);
        }
        require_batch_stream(stream, PITCHED_BATCH_CALL)?;
        let _scope = stream.enter()?;

        let (devices, hosts): (Vec<&Pitched<A>>, Vec<&Pitched<A>>) =
            self.copies.iter().partition(|copy| copy.between_devices());
        for copy in hosts {
            trace_copy_entry(
                stream.raw(),
                copy.destination.raw_address(),
                copy.destination.trace_id(),
                &copy.source,
                false,
                trace_source,
            )?;
            issued.hold(copy.destination.clone());
            issued.hold(copy.source.clone());
            let _gate =
                background.map(|bg| crate::driver_gate::enter_driver_op(bg, PITCHED_ENTRY_CALL));
            // SAFETY: both operands lie inside their leases, which `issued` holds.
            unsafe { submit_layers(copy, stream) }?;
        }
        for chunk in devices.chunks(COPY_BATCH_CAPACITY) {
            for copy in chunk {
                trace_copy_entry(
                    stream.raw(),
                    copy.destination.raw_address(),
                    copy.destination.trace_id(),
                    &copy.source,
                    false,
                    trace_source,
                )?;
                issued.hold(copy.destination.clone());
                issued.hold(copy.source.clone());
            }
            let _gate =
                background.map(|bg| crate::driver_gate::enter_driver_op(bg, PITCHED_BATCH_CALL));
            // SAFETY: every operand is device memory inside its lease, held by `issued`.
            unsafe { submit_pitched_batch(chunk, flags, stream) }?;
        }
        Ok(issued)
    }
}

/// The call a pitched copy with a page-locked end issues for each layer.
const PITCHED_ENTRY_CALL: &str = "cuMemcpy2DAsync_v2";

/// Submits each layer of `copy` as one two-dimensional copy between unified
/// addresses: layer `z` starts `z * layer` rows past each operand's base.
///
/// # Safety
/// As for [`PitchedBatch::submit`]; the stream's context is current.
unsafe fn submit_layers<A: Access>(copy: &Pitched<A>, stream: &Stream) -> Result<()> {
    let driver = driver()?;

    // A row's stride in each operand, as the batched call's operands measure
    // it: the pitch, or the row itself when a layer holds one row and the
    // pitch is unused.
    let (source_pitch, destination_pitch) = match copy.height {
        1 => (copy.width, copy.width),
        _ => (copy.source_pitch, copy.destination_pitch),
    };
    for layer in 0..copy.depth {
        let source = copy.source.address() + (layer * copy.source_layer * source_pitch) as u64;
        let destination = copy.destination.raw_address()
            + (layer * copy.destination_layer * destination_pitch) as u64;

        let parameters = sys::CUDA_MEMCPY2D {
            srcMemoryType: sys::CU_MEMORYTYPE_UNIFIED,
            srcDevice: source,
            srcPitch: source_pitch,
            dstMemoryType: sys::CU_MEMORYTYPE_UNIFIED,
            dstDevice: destination,
            dstPitch: destination_pitch,
            WidthInBytes: copy.width,
            Height: copy.height,
            ..Default::default()
        };
        driver.check(
            // SAFETY: the driver reads the parameters during the call only;
            // the caller guarantees the addressed rows.
            unsafe { driver.memcpy_2d_async(&parameters, stream.handle() as Handle) },
            PITCHED_ENTRY_CALL,
        )?;
    }
    Ok(())
}

const PITCHED_BATCH_CALL: &str = "cuMemcpy3DBatchAsync_v2";

/// Submits pitched copies between device storage with one batched call, their
/// sources read in stream order.
///
/// # Safety
/// As for [`PitchedBatch::submit`]; the stream's context is current.
unsafe fn submit_pitched_batch<A: Access>(
    copies: &[&Pitched<A>],
    flags: u32,
    stream: &Stream,
) -> Result<()> {
    let driver = driver()?;

    let mut operations: Vec<sys::CUDA_MEMCPY3D_BATCH_OP> = copies
        .iter()
        .map(|copy| sys::CUDA_MEMCPY3D_BATCH_OP {
            src: copy.operand(copy.source.address(), copy.source_pitch, copy.source_layer),
            dst: copy.operand(
                copy.destination.raw_address(),
                copy.destination_pitch,
                copy.destination_layer,
            ),
            extent: sys::CUextent3D {
                width: copy.width,
                height: copy.height,
                depth: copy.depth,
            },
            srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            flags,
        })
        .collect();

    // SAFETY: the driver reads the operation array during the call only; the
    // caller guarantees the addressed rows.
    driver.check(
        unsafe {
            driver.memcpy_3d_batch_async(
                operations.len(),
                operations.as_mut_ptr(),
                0,
                stream.handle() as Handle,
            )
        },
        PITCHED_BATCH_CALL,
    )
}
