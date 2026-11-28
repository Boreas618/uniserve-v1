//! Pitched copies: layers of rows at a byte pitch in each operand, submitted
//! as one `cuMemcpy3DBatchAsync` call between device storage and as one
//! `cuMemcpy2DAsync` per layer with a host end ([`Ends`]).

use super::{Ends, require_batch_stream};
use crate::driver::{Handle, driver};
use crate::sys::cuda as sys;
use crate::{Error, Result, Stream};

/// One pitched copy of `depth` layers of `height` rows of `width` bytes.
///
/// Row `y` of layer `z` starts at `base + (z * layer + y) * pitch` in each
/// operand: `pitch` is the byte distance between rows and `layer` the number
/// of rows between layer starts. With `height == 1` the pitch is unused, and
/// with `depth == 1` the layer is unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pitched {
    pub destination: u64,
    pub destination_pitch: usize,
    pub destination_layer: usize,
    pub source: u64,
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
        Ok(())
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

/// Pitched copies submitted together, as [`Ends`] states. The same ordering
/// rules as [`CopyBatch`](super::CopyBatch) apply.
#[derive(Clone, Debug)]
pub struct PitchedBatch {
    copies: Vec<Pitched>,
    ends: Ends,
}

impl PitchedBatch {
    /// An empty batch of pitched copies whose ends are `ends`.
    pub fn new(ends: Ends) -> Self {
        Self {
            copies: Vec::new(),
            ends,
        }
    }

    /// Adds one copy after checking that its rows and layers do not overlap.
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
    /// empty batch submits nothing. An [`Ends::Device`] batch is one
    /// `cuMemcpy3DBatchAsync_v2` call; a batch with a host end is one
    /// `cuMemcpy2DAsync_v2` per layer of each copy, which reads and writes
    /// its ends as [`CopyBatch::submit`](super::CopyBatch::submit) states.
    ///
    /// # Safety
    /// Every addressed row stays valid until the stream reaches the copies,
    /// and each copy's ends are what the batch's [`Ends`] states.
    pub unsafe fn submit(&self, stream: &Stream) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }

        if self.ends != Ends::Device {
            require_batch_stream(stream, PITCHED_ENTRY_CALL)?;
            let _scope = stream.enter()?;
            for copy in &self.copies {
                // SAFETY: forwarded from the caller.
                unsafe { submit_layers(copy, stream) }?;
            }
            return Ok(());
        }

        require_batch_stream(stream, PITCHED_BATCH_CALL)?;
        let _scope = stream.enter()?;

        // SAFETY: forwarded from the caller.
        unsafe { submit_pitched_batch(&self.copies, stream) }
    }
}

/// The call a pitched batch with a host end issues for each layer of a copy.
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
        let source = copy.source + (layer * copy.source_layer * source_pitch) as u64;
        let destination =
            copy.destination + (layer * copy.destination_layer * destination_pitch) as u64;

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
unsafe fn submit_pitched_batch(copies: &[Pitched], stream: &Stream) -> Result<()> {
    let driver = driver()?;
    let copy = driver.memcpy_3d_batch_async;

    let mut operations: Vec<sys::CUDA_MEMCPY3D_BATCH_OP> = copies
        .iter()
        .map(|copy| sys::CUDA_MEMCPY3D_BATCH_OP {
            src: copy.operand(copy.source, copy.source_pitch, copy.source_layer),
            dst: copy.operand(
                copy.destination,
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
