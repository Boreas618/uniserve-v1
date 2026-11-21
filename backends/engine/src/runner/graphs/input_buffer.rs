//! The input buffer of one runner: where a replay's host bytes wait for their copy to the device.
//!
//! A replay reads two kinds of host bytes: the batch's columns, which fill the runner's input
//! tensors, and the host values its forward computes, which the graph's input copies read. Both
//! are copied to the device asynchronously, so their source must stay unchanged until the stream
//! has passed the copies. The buffer is therefore a pool of slots of page-locked memory, as the
//! runner's readback and slot staging keep their turns: a replay takes a slot no copy in flight
//! reads, writes it, issues its copies and records the slot's event behind them; the slot is free
//! again once that event has completed. A replay that finds every slot still read takes a new
//! one, so the worker thread never waits here for the steps in flight: the pool holds as many
//! slots as replays were ever in flight at once, which the scheduler's queue depth and the
//! graphs each step replays bound, and none is allocated on the step path once it has.
//!
//! One slot is `[columns | values]`: the bytes of the runner's input tensors in the layout of
//! their device block, then the area the forward's host-to-device copies write at the offsets the
//! bucket's capture recorded.

use platform::{CopyBatch, DeviceId, Event, EventFlags, PinnedBuffer, SourceOrder, Stream};

use crate::error::{Error, Result};
use ops::allocator::ALIGNMENT;

/// The memory behind one slot.
enum Memory {
    /// Page-locked memory of a device's context, which copies on a stream read.
    Pinned(PinnedBuffer),
    /// Ordinary host memory, for graphs that hold no device or capture beside a runner's:
    /// nothing is ever copied from it.
    Host(Vec<u8>),
}

/// One slot: its memory, and the event recorded on the stream behind the copies that read it.
/// A slot whose event was never recorded, or has completed, is free.
struct Slot {
    memory: Memory,
    event: Event,
}

/// A pool of slots of host memory, each holding one replay's columns and host values.
pub(crate) struct InputBuffer {
    /// The device a slot of page-locked memory is allocated on; `None` for slots of ordinary
    /// host memory.
    device: Option<DeviceId>,
    /// The bytes of the columns area of a slot, a multiple of [`ALIGNMENT`].
    columns: u64,
    /// The bytes of the values area of a slot, a multiple of [`ALIGNMENT`].
    values: u64,
    slots: Vec<Slot>,
}

impl InputBuffer {
    /// A pool of `slots` slots of page-locked memory on `device` to start with, each of
    /// `columns` bytes of input tensors and `values` bytes of host values.
    ///
    /// # Errors
    ///
    /// When `slots` is zero or the page-locked allocation fails.
    pub(crate) fn pinned(
        device: DeviceId,
        columns: u64,
        values: u64,
        slots: usize,
    ) -> Result<Self> {
        Self::over(Some(device), columns, values, slots)
    }

    /// A pool of the same layout over ordinary host memory, for graphs that hold no device.
    ///
    /// # Errors
    ///
    /// When `slots` is zero.
    pub(crate) fn host(columns: u64, values: u64, slots: usize) -> Result<Self> {
        Self::over(None, columns, values, slots)
    }

    fn over(device: Option<DeviceId>, columns: u64, values: u64, slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err(Error::Invalid(
                "an input buffer holds at least one slot".to_owned(),
            ));
        }

        let mut buffer = Self {
            device,
            columns: aligned(columns),
            values: aligned(values),
            slots: Vec::with_capacity(slots),
        };
        for _ in 0..slots {
            buffer.grow()?;
        }
        Ok(buffer)
    }

    /// Adds a slot, of page-locked memory for a pool on a device, and returns its index.
    fn grow(&mut self) -> Result<usize> {
        // At least one alignment unit: an allocation of no byte is refused by the driver.
        let bytes = ((self.columns + self.values) as usize).max(ALIGNMENT as usize);
        let memory = match self.device {
            Some(device) => Memory::Pinned(PinnedBuffer::new(device, bytes)?),
            None => Memory::Host(vec![0; bytes]),
        };

        self.slots.push(Slot {
            memory,
            event: Event::new(EventFlags::default()),
        });
        Ok(self.slots.len() - 1)
    }

    /// The bytes of the values area of a slot.
    pub(crate) fn values_bytes(&self) -> u64 {
        self.values
    }

    /// Whether the pool is over ordinary host memory, from which nothing is copied.
    pub(crate) fn is_host(&self) -> bool {
        self.device.is_none()
    }

    /// Takes a slot for one replay and returns it: the first whose copies the stream has passed,
    /// or a new one when every slot is still read. It never waits for the stream.
    ///
    /// # Errors
    ///
    /// When an event cannot be queried, or a new slot cannot be allocated.
    pub(crate) fn acquire(&mut self) -> Result<usize> {
        for (index, slot) in self.slots.iter().enumerate() {
            if slot.event.query()? {
                return Ok(index);
            }
        }
        self.grow()
    }

    /// The columns area of `slot`, which the runner fills with the bytes of its input tensors.
    pub(crate) fn columns_mut(&mut self, slot: usize) -> &mut [u8] {
        let columns = self.columns as usize;
        &mut self.bytes_mut(slot)[..columns]
    }

    /// The values area of `slot`: its first byte and its length, as a context's input buffer.
    pub(crate) fn values_ptr(&mut self, slot: usize) -> (*mut u8, u64) {
        let (columns, values) = (self.columns as usize, self.values);
        (self.bytes_mut(slot)[columns..].as_mut_ptr(), values)
    }

    /// Issues the copies of the replay that filled `slot` on `stream` as one batched copy. The
    /// caller releases the slot behind everything that reads it ([`InputBuffer::release`]).
    ///
    /// `inputs` is the device address of the runner's input tensors, which receive the first
    /// `column_bytes` bytes of the slot's columns area; `copies` are the graph's input copies as
    /// `(offset in the values area, device address, bytes)`.
    ///
    /// # Errors
    ///
    /// When the slot holds no page-locked memory, a copy lies outside its area, or the driver
    /// refuses the copy or the event.
    pub(crate) fn issue(
        &mut self,
        slot: usize,
        stream: &Stream,
        inputs: u64,
        column_bytes: u64,
        copies: &[(u64, u64, u64)],
    ) -> Result<()> {
        let Memory::Pinned(memory) = &self.slots[slot].memory else {
            return Err(Error::State(
                "an input buffer over ordinary host memory issues no copy",
            ));
        };
        if column_bytes > self.columns {
            return Err(Error::Invariant(format!(
                "{column_bytes} bytes of input tensors exceed the {} bytes of a slot's columns",
                self.columns
            )));
        }

        let base = memory.address();
        let values = base + self.columns;

        // The destinations are disjoint: the input tensors' block, and one block per input copy
        // that the capture's allocator gave to no other tensor of the forward.
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        if column_bytes > 0 {
            batch.push(inputs, base, column_bytes as usize);
        }
        for &(offset, address, bytes) in copies {
            if offset + bytes > self.values {
                return Err(Error::Invariant(format!(
                    "an input copy of {bytes} bytes at offset {offset} lies outside the {} bytes \
                     of a slot's values",
                    self.values
                )));
            }
            batch.push(address, values + offset, bytes as usize);
        }

        if !batch.is_empty() {
            // SAFETY: the sources are this slot's page-locked bytes, which nothing writes until
            // the event the caller records behind them has completed (`acquire`); the
            // destinations are the runner's input tensors and blocks of its region, which its
            // `Graphs` keeps mapped.
            unsafe { batch.submit(stream) }?;
        }
        Ok(())
    }

    /// Records the event of `slot` on `stream`, behind every copy issued so far that reads the
    /// slot: the slot is taken again once the stream has passed it.
    ///
    /// # Errors
    ///
    /// When the driver refuses the event.
    pub(crate) fn release(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        Ok(self.slots[slot].event.record(stream)?)
    }

    fn bytes_mut(&mut self, slot: usize) -> &mut [u8] {
        match &mut self.slots[slot].memory {
            // SAFETY: the buffer is this pool's own, borrowed mutably with it; a slot is written
            // only after `acquire` found the copies that read it completed.
            Memory::Pinned(memory) => unsafe { memory.as_mut_slice() },
            Memory::Host(memory) => memory,
        }
    }
}

/// `bytes` rounded up to the alignment of a slot's areas.
fn aligned(bytes: u64) -> u64 {
    bytes.next_multiple_of(ALIGNMENT)
}
