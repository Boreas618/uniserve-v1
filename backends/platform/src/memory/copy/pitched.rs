//! Pitched copies: layers of rows at a byte pitch in each operand, submitted
//! as one `cuMemcpy3DBatchAsync` call between device memory and as one
//! `cuMemcpy2DAsync` per layer with a page-locked end.

use super::{require_batch_stream, trace_copy_ends};
use crate::driver::{Handle, driver};
use crate::memory::lease::{Event, Lease, Memory, Recording};
use crate::sys::cuda as sys;
use crate::{Error, Result, Stream};

/// One pitched copy of `depth` layers of `height` rows of `width` bytes.
///
/// Row `y` of layer `z` starts at `base + (z * layer + y) * pitch` in each
/// operand, where `base` is the first byte its lease lends: `pitch` is the
/// byte distance between rows and `layer` the number of rows between layer
/// starts. With `height == 1` the pitch is unused, and with `depth == 1` the
/// layer is unused. Every row of every layer lies inside its operand's lease
/// ([`PitchedBatch::push`] checks it).
#[derive(Clone, Debug)]
pub struct Pitched {
    pub destination: Lease,
    pub destination_pitch: usize,
    pub destination_layer: usize,
    pub source: Lease,
    pub source_pitch: usize,
    pub source_layer: usize,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl Pitched {
    fn validate(&self) -> Result<()> {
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

        for (operand, lease, pitch, layer) in [
            (
                "destination",
                &self.destination,
                self.destination_pitch,
                self.destination_layer,
            ),
            ("source", &self.source, self.source_pitch, self.source_layer),
        ] {
            let span = self
                .span(pitch, layer)
                .filter(|&span| span <= lease.bytes());
            if span.is_none() {
                return Err(Error::invalid(format!(
                    "a pitched copy's {operand} of {} layers of {} rows of {} bytes at a pitch \
                     of {pitch} and {layer} rows a layer reaches past its lease of {} bytes",
                    self.depth,
                    self.height,
                    self.width,
                    lease.bytes()
                )));
            }
        }
        Ok(())
    }

    /// The bytes an operand of row stride `pitch` and `layer` rows a layer spans from its first
    /// byte to the end of its last row; `None` past the address space.
    fn span(&self, pitch: usize, layer: usize) -> Option<u64> {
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
    fn between_devices(&self) -> bool {
        self.destination.memory() == Memory::Device && self.source.memory() == Memory::Device
    }

    fn operand(&self, pointer: u64, pitch: usize, layer: usize) -> sys::CUmemcpy3DOperand {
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
#[derive(Clone, Debug, Default)]
pub struct PitchedBatch {
    copies: Vec<Pitched>,
}

impl PitchedBatch {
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
    pub fn push(&mut self, copy: Pitched) -> Result<()> {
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

    pub fn copies(&self) -> &[Pitched] {
        &self.copies
    }

    /// Submits every copy on `stream`, behind the work the stream holds; an
    /// empty batch submits nothing. The copies between device memory are one
    /// `cuMemcpy3DBatchAsync_v2` call; a copy with a page-locked end is one
    /// `cuMemcpy2DAsync_v2` per layer, reading its source in stream order. The
    /// returned work holds every copy's leases.
    ///
    /// # Errors
    ///
    /// [`Error::Capturing`] on a capturing stream, [`Error::InvalidArgument`] on the legacy
    /// NULL stream; the driver's refusal, after which the copies submitted before it stay held.
    pub fn submit(&self, stream: &Stream) -> Result<Event<Recording>> {
        let mut issued = Event::recording(stream);
        if self.is_empty() {
            return Ok(issued);
        }
        require_batch_stream(stream, PITCHED_BATCH_CALL)?;
        let _scope = stream.enter()?;

        let (devices, hosts): (Vec<&Pitched>, Vec<&Pitched>) =
            self.copies.iter().partition(|copy| copy.between_devices());
        for copy in hosts {
            trace_copy_ends(stream, &copy.destination, &copy.source, false)?;
            issued.hold(copy.destination.clone());
            issued.hold(copy.source.clone());
            // SAFETY: both operands lie inside their leases, which `issued` holds.
            unsafe { submit_layers(copy, stream) }?;
        }
        if !devices.is_empty() {
            for copy in &devices {
                trace_copy_ends(stream, &copy.destination, &copy.source, false)?;
                issued.hold(copy.destination.clone());
                issued.hold(copy.source.clone());
            }
            // SAFETY: every operand is device memory inside its lease, held by `issued`.
            unsafe { submit_pitched_batch(&devices, stream) }?;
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
unsafe fn submit_layers(copy: &Pitched, stream: &Stream) -> Result<()> {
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
        let destination = copy.destination.address()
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
            unsafe { (driver.memcpy_2d_async)(&parameters, stream.handle() as Handle) },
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
unsafe fn submit_pitched_batch(copies: &[&Pitched], stream: &Stream) -> Result<()> {
    let driver = driver()?;
    let copy = driver.memcpy_3d_batch_async;

    let mut operations: Vec<sys::CUDA_MEMCPY3D_BATCH_OP> = copies
        .iter()
        .map(|copy| sys::CUDA_MEMCPY3D_BATCH_OP {
            src: copy.operand(copy.source.address(), copy.source_pitch, copy.source_layer),
            dst: copy.operand(
                copy.destination.address(),
                copy.destination_pitch,
                copy.destination_layer,
            ),
            extent: sys::CUextent3D {
                width: copy.width,
                height: copy.height,
                depth: copy.depth,
            },
            srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            flags: 0,
        })
        .collect();

    // SAFETY: the driver reads the operation array during the call only; the
    // caller guarantees the addressed rows.
    driver.check(
        unsafe {
            copy(
                operations.len(),
                operations.as_mut_ptr(),
                0,
                stream.handle() as Handle,
            )
        },
        PITCHED_BATCH_CALL,
    )
}
