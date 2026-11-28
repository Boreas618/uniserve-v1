//! The read of a step's outputs to the host, issued on the runner's stream behind the step.
//!
//! A replay's outputs lie in its graph's memory, which the next replay of the bucket writes
//! again. Each step's outputs are therefore copied to page-locked host memory by one batched copy
//! on the stream, right behind the step's last work and before anything of a later step is
//! issued, and an event is recorded behind the copy. The host reads the step's outputs once that
//! event has completed, whether or not later steps were issued on the stream meanwhile: this is
//! what lets a step land after the next one was launched ([`Runner::start`](crate::Runner::start)).
//!
//! The memory is a set of turns, one per step whose outputs are issued and not yet read. A turn is
//! taken when a step issues its copy and given back when the host has read it; a step that finds
//! every turn taken gets a new one. The turns are therefore as many as the most steps of the
//! runner ever in flight at once, which the scheduler's queue depth bounds, and none is allocated
//! on the step path once the runner has served its largest outputs.

use std::sync::Arc;

use ops::allocator::ALIGNMENT;
use platform::{CopyBatch, DeviceId, Event, EventFlags, PinnedBuffer, SourceOrder, Stream};
use tensor::{DType, Tensor};

use crate::error::{Error, Result};

/// The page-locked turns a runner's steps read their outputs into.
pub(crate) struct Readback {
    device: DeviceId,
    turns: Vec<Turn>,
    /// Superseded page-locked buffers retained until the next quiescent generation boundary
    /// ([`Self::drain_retired`] followed by `platform::reclaim::flush()`) or runner shutdown so
    /// serving steps never invoke `cuMemFreeHost` on `cuda-reclaim` while another TP rank is
    /// inside an NCCL collective (which would AB-BA deadlock with `cuMemHostAlloc` on the CUDA
    /// driver memory lock).
    retired: Vec<PinnedBuffer>,
}

/// One turn: its memory, sized for the largest outputs it has held, and the event recorded behind
/// the copy into it.
struct Turn {
    memory: Option<PinnedBuffer>,
    event: Arc<Event>,
    /// Whether a step's outputs are in flight to this turn or not yet read from it.
    taken: bool,
}

/// One output tensor read directly from a completed pinned readback turn without copying into a
/// CPU [`Tensor`].
#[derive(Clone, Copy)]
pub(crate) struct HostSlice<'a> {
    pub(crate) dtype: DType,
    pub(crate) bytes: &'a [u8],
}

impl<'a> HostSlice<'a> {
    /// Views this aligned pinned buffer as a slice of `T`, validating `dtype` and byte length.
    pub(crate) fn as_slice<T: bytemuck::Pod>(&self, expected: DType) -> Result<&'a [T]> {
        if self.dtype != expected {
            return Err(Error::Invariant(format!(
                "expected readback output of {:?}, got {:?}",
                expected, self.dtype
            )));
        }
        if self.bytes.is_empty() {
            return Ok(&[]);
        }
        bytemuck::try_cast_slice(self.bytes).map_err(|error| {
            Error::Invariant(format!(
                "readback output bytes ({}) do not match {:?}: {error}",
                self.bytes.len(),
                expected
            ))
        })
    }
}

/// One step's outputs in flight to the host: the turn that receives them, and the element type,
/// dimensions, offset and bytes of each output, in the step's order.
pub(crate) struct Pending {
    turn: usize,
    outputs: Vec<(DType, Vec<usize>, usize, usize)>,
}

impl Readback {
    /// No turn yet: the first step allocates one.
    pub(crate) fn new(device: DeviceId) -> Self {
        Self {
            device,
            turns: Vec::new(),
            retired: Vec::new(),
        }
    }

    /// Whether any superseded page-locked turn buffers are retained awaiting quiescent boundary
    /// reclamation.
    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Drops superseded page-locked turn buffers retained from earlier growths, returning the
    /// number of buffers released.
    ///
    /// Call only inside a quiescent batch boundary (zero NCCL collectives in flight), followed by
    /// `platform::reclaim::flush()`.
    pub(crate) fn drain_retired(&mut self) -> usize {
        let count = self.retired.len();
        self.retired.clear();
        count
    }

    /// Issues the copy of `outputs`, device tensors in contiguous memory, to a free turn on
    /// `stream`, behind everything the stream holds, and records the turn's event behind it.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for an output that is not a contiguous device tensor; the driver's
    /// refusal of the allocation, the copy or the event. A turn is taken only once its copy and
    /// event were issued.
    pub(crate) fn issue(&mut self, outputs: &[Tensor], stream: &Stream) -> Result<Pending> {
        // Where each output lies in the turn.
        let mut layout = Vec::with_capacity(outputs.len());
        let mut sources = Vec::with_capacity(outputs.len());
        let mut bytes = 0;
        for (index, output) in outputs.iter().enumerate() {
            if !output.is_contiguous() {
                return Err(Error::Invariant(format!(
                    "output {index} of the step is not contiguous, and is read back as stored"
                )));
            }
            let size = output
                .dtype()
                .storage_bytes(output.elem_count())
                .ok_or_else(|| {
                    Error::Invariant(format!(
                        "output {index} of the step holds more bytes than the address space"
                    ))
                })?;
            let source = ops::operand(output)?.ptr().address();

            layout.push((output.dtype(), output.dims().to_vec(), bytes, size));
            sources.push(source);
            // Each output starts at the allocator's alignment, which covers the widest element
            // type and is a copy's preferred one.
            bytes += size.next_multiple_of(ALIGNMENT as usize);
        }

        let turn = self.free_turn(bytes)?;
        let Turn { memory, event, .. } = &self.turns[turn];
        let base = memory.as_ref().map_or(0, PinnedBuffer::address);

        // The destinations are disjoint ranges of the turn, which no copy in flight writes: the
        // turn is free.
        let mut copies = CopyBatch::new(SourceOrder::Stream);
        for (&(_, _, offset, size), &source) in layout.iter().zip(&sources) {
            if size > 0 {
                copies.push(base + offset as u64, source, size);
            }
        }
        if !copies.is_empty() {
            // SAFETY: each source is an output of the step on the stream's device, read in stream
            // order behind the step; each destination lies inside the turn's page-locked memory,
            // sized above, which is not read before the event recorded behind the copy completed
            // (`Readback::read`) nor written by another copy while the turn is taken.
            unsafe { copies.submit(stream) }?;
        }
        event.record(stream)?;

        self.turns[turn].taken = true;
        Ok(Pending {
            turn,
            outputs: layout,
        })
    }

    /// The event recorded behind the copy of `pending`: complete once the step and the copy of
    /// its outputs have completed on the device.
    pub(crate) fn event(&self, pending: &Pending) -> Arc<Event> {
        Arc::clone(&self.turns[pending.turn].event)
    }

    /// Waits for the copy of `pending` and passes zero-copy borrowed slices over the turn's
    /// 256-byte-aligned page-locked memory to `consume`, returning both the completion instant and
    /// `consume`'s result. The turn is always released before returning.
    pub(crate) fn read_with<R>(
        &mut self,
        pending: Pending,
        consume: impl FnOnce(&[HostSlice<'_>]) -> Result<R>,
    ) -> Result<(std::time::Instant, R)> {
        let turn = &mut self.turns[pending.turn];
        let waited = turn.event.synchronize();
        let landed = std::time::Instant::now();
        if let Err(error) = waited {
            turn.taken = false;
            return Err(error.into());
        }

        let base = turn
            .memory
            .as_ref()
            .map_or(std::ptr::null(), |memory| memory.as_ptr());
        let mut slices = Vec::with_capacity(pending.outputs.len());
        for (dtype, _, offset, size) in &pending.outputs {
            let bytes: &[u8] = if *size == 0 {
                &[]
            } else {
                // SAFETY: the range lies inside the turn's page-locked memory (`Readback::issue`),
                // aligned to `ALIGNMENT`, and the event recorded behind the D2H copy completed
                // above; `turn.taken` stays true until `consume` returns.
                unsafe { std::slice::from_raw_parts(base.add(*offset), *size) }
            };
            slices.push(HostSlice {
                dtype: *dtype,
                bytes,
            });
        }
        let result = consume(&slices);
        turn.taken = false;
        Ok((landed, result?))
    }

    /// A turn no step holds, with at least `bytes` of memory: the first free one, its memory grown
    /// when it is too small, or a new one.
    fn free_turn(&mut self, bytes: usize) -> Result<usize> {
        let turn = match self.turns.iter().position(|turn| !turn.taken) {
            Some(turn) => turn,
            None => {
                self.turns.push(Turn {
                    memory: None,
                    event: Arc::new(Event::new(EventFlags::default())),
                    taken: false,
                });
                self.turns.len() - 1
            }
        };

        let held = self.turns[turn]
            .memory
            .as_ref()
            .map_or(0, PinnedBuffer::len);
        if bytes > held {
            // Retain the old page-locked buffer until the next quiescent generation boundary
            // (`drain_retired` + `platform::reclaim::flush()`): `cuMemFreeHost` synchronizes the
            // device under the CUDA driver lock and AB-BA deadlocks with TP ranks executing NCCL
            // collectives and another rank calling `cuMemHostAlloc`. Geometric power-of-two sizing
            // bounds total retained memory below the final buffer's size between boundaries.
            let grown = PinnedBuffer::new(self.device, bytes.next_power_of_two())?;
            if let Some(old) = self.turns[turn].memory.replace(grown) {
                self.retired.push(old);
            }
        }
        Ok(turn)
    }
}
