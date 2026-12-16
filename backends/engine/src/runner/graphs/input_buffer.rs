//! The input buffer of one runner: where a replay's host bytes wait for their copy to the device.
//!
//! A replay reads two kinds of host bytes: the batch's columns, which fill the runner's input
//! tensors, and the host values its forward computes, which the graph's input copies read. Both
//! are copied to the device asynchronously, so their source must stay unchanged until the stream
//! has passed the copies. The buffer is therefore a pool of slots of page-locked memory, as the
//! runner's readback and slot staging keep their turns: a replay takes a slot no copy in flight
//! reads, writes it, issues its copies and records the slot's event behind them; the slot is free
//! again once that event has completed. The pool starts with the slots its owner states, made
//! by the background work that builds the graphs; a replay that finds every slot still read
//! takes a new one carved from the page-locked memory the rank reserved for its steps
//! ([`platform::PinnedBuffer::carve`]), which calls no driver, so the worker thread never waits
//! here for the steps in flight and never allocates.
//!
//! One slot is `[columns | values]`: the bytes of the runner's input tensors in the layout of
//! their device block, then the area the forward's host-to-device copies write at the offsets the
//! bucket's capture recorded.

use std::sync::Arc;

use ops::InputCopy;
use platform::{
    CopyBatch, CudaEvent, DeviceId, Event, EventFlags, Lease, PinnedBuffer, Recording, Stream,
};

use crate::error::{Error, Result};
use ops::allocator::ALIGNMENT;

/// The memory behind one slot.
enum Memory {
    /// Page-locked memory of a device's context, which copies on a stream read through its lease.
    Pinned(Arc<PinnedBuffer>),
    /// Ordinary host memory, for graphs that hold no device or capture beside a runner's:
    /// nothing is ever copied from it.
    Host(Vec<u8>),
}

/// One slot: its memory, whether it was carved from the serving staging reservation on a burst,
/// and the event recorded on the stream behind the copies that read it. A slot whose event was
/// never recorded, or has completed, is free.
struct Slot {
    memory: Memory,
    carved: bool,
    event: CudaEvent,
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
    /// `columns` bytes of input tensors and `values` bytes of host values: background work
    /// (`background`), which allocates the slots.
    ///
    /// # Errors
    ///
    /// When `slots` is zero or the page-locked allocation fails.
    pub(crate) fn pinned(
        background: &platform::Background,
        device: DeviceId,
        columns: u64,
        values: u64,
        slots: usize,
    ) -> Result<Self> {
        let mut buffer = Self::over(Some(device), columns, values, slots)?;
        for _ in 0..slots {
            let memory = PinnedBuffer::read_only(background, device, buffer.slot_bytes())?;
            buffer.push(Memory::Pinned(Arc::new(memory)), false);
        }
        Ok(buffer)
    }

    /// A pool of the same layout over ordinary host memory, for graphs that hold no device.
    ///
    /// # Errors
    ///
    /// When `slots` is zero.
    pub(crate) fn host(columns: u64, values: u64, slots: usize) -> Result<Self> {
        let mut buffer = Self::over(None, columns, values, slots)?;
        for _ in 0..slots {
            let memory = Memory::Host(vec![0; buffer.slot_bytes()]);
            buffer.push(memory, false);
        }
        Ok(buffer)
    }

    /// An empty pool of the layout, for `slots` slots to start with.
    fn over(device: Option<DeviceId>, columns: u64, values: u64, slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err(Error::Invalid(
                "an input buffer holds at least one slot".to_owned(),
            ));
        }
        Ok(Self {
            device,
            columns: aligned(columns),
            values: aligned(values),
            slots: Vec::with_capacity(slots),
        })
    }

    /// The bytes of one slot: at least one alignment unit, since an allocation of no byte is
    /// refused.
    fn slot_bytes(&self) -> usize {
        ((self.columns + self.values) as usize).max(ALIGNMENT as usize)
    }

    /// Adds a slot over `memory` and returns its index.
    fn push(&mut self, memory: Memory, carved: bool) -> usize {
        self.slots.push(Slot {
            memory,
            carved,
            event: CudaEvent::new(EventFlags::default()),
        });
        self.slots.len() - 1
    }

    /// Adds a slot while every slot is still read: of page-locked memory carved from the current
    /// thread's active staging reservation for a pool on a device, which calls no driver.
    ///
    /// # Errors
    ///
    /// [`platform::Error::PinnedReserve`] when no reservation is active or it holds no room for
    /// the slot.
    fn grow(&mut self) -> Result<usize> {
        let bytes = self.slot_bytes();
        let (memory, carved) = match self.device {
            Some(device) => (
                Memory::Pinned(Arc::new(PinnedBuffer::carve_read_only(device, bytes)?)),
                true,
            ),
            None => (Memory::Host(vec![0; bytes]), false),
        };
        Ok(self.push(memory, carved))
    }

    /// Adds a slot from a background thread holding `&Background`, drawing from the NUMA domain's
    /// general pinned slab pool (`PinnedBuffer::new`) rather than any reserved serving staging.
    fn grow_background(&mut self, background: &platform::Background) -> Result<usize> {
        let bytes = self.slot_bytes();
        let memory = match self.device {
            Some(device) => Memory::Pinned(Arc::new(PinnedBuffer::read_only(
                background, device, bytes,
            )?)),
            None => Memory::Host(vec![0; bytes]),
        };
        Ok(self.push(memory, false))
    }

    /// The page-locked bytes one slot takes, which a replay carves from the rank's reservation
    /// when every slot is still read: zero for a pool over ordinary host memory.
    pub(crate) fn staging_bytes(&self) -> u64 {
        match self.device {
            Some(_) => self.slot_bytes() as u64,
            None => 0,
        }
    }

    /// The bytes of the values area of a slot.
    pub(crate) fn values_bytes(&self) -> u64 {
        self.values
    }

    /// Whether the pool is over ordinary host memory, from which nothing is copied.
    pub(crate) fn is_host(&self) -> bool {
        self.device.is_none()
    }

    /// Scans for a reusable free slot while returning any excess completed burst-carved slots
    /// directly back to the serving staging reservation (calling no driver), preventing transient
    /// bursts from permanently pinning reserved staging memory.
    fn acquire_existing(&mut self) -> Result<Option<usize>> {
        let mut chosen: Option<usize> = None;
        let mut idx = 0;
        while idx < self.slots.len() {
            if self.slots[idx].event.query()? {
                if !self.slots[idx].carved {
                    // Prefer a pre-allocated base slot; if we previously picked a carved slot as
                    // tentative fallback, reclaim it now that a base slot is free.
                    if let Some(prev) = chosen.filter(|&prev| self.slots[prev].carved) {
                        self.slots.remove(prev);
                        idx -= 1;
                        chosen = Some(idx);
                    } else if chosen.is_none() {
                        chosen = Some(idx);
                    }
                    idx += 1;
                } else if chosen.is_none() {
                    // Keep at most one completed carved slot in case all base slots are busy.
                    chosen = Some(idx);
                    idx += 1;
                } else {
                    // Excess completed carved slot: drop immediately to return its slice to the
                    // serving staging reservation.
                    self.slots.remove(idx);
                }
            } else {
                idx += 1;
            }
        }
        Ok(chosen)
    }

    /// Takes a slot for one replay and returns it: the first whose copies the stream has passed,
    /// or a new one carved from the current thread's active staging reservation when every slot is
    /// still read. Excess completed burst-carved slots are reclaimed back to the reservation on
    /// every acquire. It never waits for the stream.
    ///
    /// # Errors
    ///
    /// When an event cannot be queried, or a new slot cannot be allocated.
    pub(crate) fn acquire(&mut self) -> Result<usize> {
        if let Some(index) = self.acquire_existing()? {
            return Ok(index);
        }
        self.grow()
    }

    /// Background counterpart of [`Self::acquire`] for planning and capture paths that hold
    /// `&Background`: grows from the general pinned pool (`PinnedBuffer::new`) rather than from
    /// any live serving/sanitizer staging reservation.
    pub(crate) fn acquire_background(
        &mut self,
        background: &platform::Background,
    ) -> Result<usize> {
        if let Some(index) = self.acquire_existing()? {
            return Ok(index);
        }
        self.grow_background(background)
    }

    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// The columns area of `slot`, which the runner fills with the bytes of its input tensors.
    pub(crate) fn columns_mut(&mut self, slot: usize) -> &mut [u8] {
        let columns = self.columns as usize;
        &mut self.bytes_mut(slot)[..columns]
    }

    /// The values area of `slot`, as a context's input buffer: its first byte, its length, and
    /// its lease for a slot of page-locked memory, which copies read it by.
    ///
    /// # Errors
    ///
    /// When the area lies outside the slot's lease.
    pub(crate) fn values_ptr(&mut self, slot: usize) -> Result<(*mut u8, u64, Option<Lease>)> {
        let (columns, values) = (self.columns as usize, self.values);
        let lease = match &self.slots[slot].memory {
            Memory::Pinned(memory) => Some(memory.lease().slice(columns as u64, values)?),
            Memory::Host(_) => None,
        };
        Ok((self.bytes_mut(slot)[columns..].as_mut_ptr(), values, lease))
    }

    /// Validates `slot`, column/value bounds, and copy destinations and builds the [`CopyBatch`]
    /// without issuing any copy onto a CUDA stream, so all fallible preparation completes before
    /// any collective launch barrier rendezvous.
    ///
    /// # Errors
    ///
    /// When the slot holds no page-locked memory, a copy lies outside its area or has no
    /// destination's lease, or lease slicing fails.
    pub(crate) fn prepare_copies(
        &self,
        slot: usize,
        inputs: Option<&Lease>,
        column_bytes: u64,
        copies: &[InputCopy],
    ) -> Result<CopyBatch> {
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

        let slot_lease = memory.lease();

        // The destinations are disjoint: the input tensors' block, and one block per input copy
        // that the capture's allocator gave to no other tensor of the forward. The sources are
        // this slot's page-locked bytes, which nothing writes until the event the caller records
        // behind them has completed (`acquire`).
        let mut batch = CopyBatch::new();
        if column_bytes > 0 {
            let inputs = inputs.ok_or(Error::State(
                "the graphs hold no input tensors to copy the columns to",
            ))?;
            batch.push(
                inputs.slice(0, column_bytes)?,
                slot_lease.slice(0, column_bytes)?,
            )?;
        }
        for copy in copies {
            let (offset, bytes) = (copy.offset(), copy.bytes());
            if offset + bytes > self.values {
                return Err(Error::Invariant(format!(
                    "an input copy of {bytes} bytes at offset {offset} lies outside the {} bytes \
                     of a slot's values",
                    self.values
                )));
            }
            let destination = copy.destination().ok_or(Error::State(
                "an input copy of a meta forward has no destination to copy to",
            ))?;
            batch.push(
                destination.clone(),
                slot_lease.slice(self.columns + offset, bytes)?,
            )?;
        }
        Ok(batch)
    }

    /// Issues the copies of the replay that filled `slot` on `stream` as one batch, and returns
    /// them, holding the leases of the slot and of every destination until the device passed
    /// them. The caller releases the slot behind everything that reads it
    /// ([`InputBuffer::release`]).
    ///
    /// `inputs` is the lease of the runner's input tensors, which receive the first
    /// `column_bytes` bytes of the slot's columns area; `copies` are the graph's input copies,
    /// each from its offset in the values area to its destination.
    ///
    /// # Errors
    ///
    /// When the slot holds no page-locked memory, a copy lies outside its area or has no
    /// destination's lease, or the driver refuses the copies.
    pub(crate) fn issue(
        &mut self,
        slot: usize,
        stream: &Stream,
        inputs: Option<&Lease>,
        column_bytes: u64,
        copies: &[InputCopy],
    ) -> Result<Event<Recording>> {
        Ok(self
            .prepare_copies(slot, inputs, column_bytes, copies)?
            .submit(stream)?)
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
            // SAFETY: the buffer is this pool's own, borrowed mutably with it: the leases copies
            // hold of it keep it allocated and never write it. A slot is written only after
            // `acquire` found the copies that read it completed.
            Memory::Pinned(memory) => unsafe {
                std::slice::from_raw_parts_mut(memory.as_ptr(), memory.len())
            },
            Memory::Host(memory) => memory,
        }
    }
}

/// `bytes` rounded up to the alignment of a slot's areas.
fn aligned(bytes: u64) -> u64 {
    bytes.next_multiple_of(ALIGNMENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_reclaims_excess_completed_carved_slots_and_prefers_base_slot() {
        let mut buf = InputBuffer::host(256, 256, 2).unwrap();
        assert_eq!(buf.slot_count(), 2);

        // Simulate two transient burst-carved slots appended after the 2 pre-allocated base slots.
        let bytes = buf.slot_bytes();
        buf.push(Memory::Host(vec![0; bytes]), true);
        buf.push(Memory::Host(vec![0; bytes]), true);
        assert_eq!(buf.slot_count(), 4);

        // All events are unrecorded (completed): acquire selects base slot 0 and reclaims both
        // excess carved slots immediately back to the pool.
        let chosen = buf.acquire().unwrap();
        assert_eq!(chosen, 0);
        assert_eq!(buf.slot_count(), 2);
        assert!(!buf.slots[chosen].carved);

        // Even if carved slots precede a free base slot, acquire reclaims all carved slots and
        // returns the shifted index of the free base slot.
        let mut reordered = InputBuffer::over(None, 256, 256, 1).unwrap();
        let sz = reordered.slot_bytes();
        reordered.push(Memory::Host(vec![0; sz]), true);
        reordered.push(Memory::Host(vec![0; sz]), false);
        reordered.push(Memory::Host(vec![0; sz]), true);
        let idx = reordered.acquire().unwrap();
        assert_eq!(idx, 0);
        assert_eq!(reordered.slot_count(), 1);
        assert!(!reordered.slots[idx].carved);
    }
}
