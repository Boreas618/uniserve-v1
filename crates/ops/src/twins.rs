//! Twins: the tensors an update's candidate writes instead of the real ones.
//!
//! While an update prepares, each call of a function it changed is computed by both sides on the
//! same inputs ([`crate::comparison`]): the candidate writes twins of the tensors the call writes,
//! each holding its real tensor's bytes before the call, and the reference then writes the real
//! tensors, which the forward goes on with. Nothing reads a twin but the comparison, so the
//! difference of one function does not accumulate through the next.
//!
//! A [`Twins`] is one region of device memory the twins of one call are carved from
//! ([`Twins::in_place`]). It comes from the worker's scratch pool, so twins never touch the
//! resident memory of the serving model and never enter the graph pool. The region holds one
//! call's twins at a time: the caller compares a call's pairs before the next call carves the
//! region again ([`Twins::reset`]), while the real tensors are still where the reference wrote
//! them. A carving that does not fit records the failure in the region ([`Twins::failure`]) and
//! hands back the real tensor, so a region that is too small never turns into a comparison of a
//! tensor against itself.
//!
//! ## Counting
//!
//! A region made by [`Twins::counting`] holds no memory: it carves addresses from zero and states
//! how many bytes a call's twins take ([`Twins::used`]). A profile run counts every call this way
//! (`crate::call`), which is what sizes the region a compared call is carved from.

use platform::{Allocator, Buffer, DevicePtr, PoolKind, Stream};

use crate::abi;
use crate::allocator::ALIGNMENT;
use crate::operand::Operand;
use crate::{Error, Result};

/// One twin and the real tensor it stands for.
#[derive(Clone, Debug)]
pub struct Twin {
    /// Where the candidate writes.
    pub shadow: Operand,
    /// Where the reference writes, and what the comparison reads as the reference.
    pub real: Operand,
}

/// The twins of one compared call.
///
/// The region is the worker's scratch pool, never the graph pool: a compared call's candidate writes
/// resident memory not at all, and `Twins` only carves views of the bytes the worker gave it.
pub struct Twins {
    /// The region's memory; `None` for a region that only counts ([`Twins::counting`]).
    buffer: Option<Buffer>,
    /// The bytes the region holds.
    capacity: u64,
    /// The first byte not handed out in this call.
    cursor: u64,
    pairs: Vec<Twin>,
    /// `(twin, real, bytes)` of each tensor the call writes, whose current bytes are copied into
    /// its twin before the candidate runs ([`Twins::copy_in`]).
    copies: Vec<(DevicePtr, DevicePtr, u64)>,
    failure: Option<Error>,
}

impl Twins {
    /// A twin region of `bytes` from `allocator`'s scratch pool.
    ///
    /// The size is the most one call of the runner's forwards carves; a call whose twins need
    /// more records the failure in the region rather than allocating during a step. The
    /// allocation is the worker's, made once per runner and owned by the `Twins`.
    pub fn new(allocator: &mut Allocator, bytes: u64) -> Result<Self> {
        let bytes = usize::try_from(bytes.max(ALIGNMENT))
            .map_err(|_| Error::Shape("a twin region larger than usize::MAX".to_owned()))?;
        let buffer = allocator.allocate(PoolKind::Scratch, bytes)?;
        Ok(Self {
            capacity: buffer.len() as u64,
            buffer: Some(buffer),
            cursor: 0,
            pairs: Vec::new(),
            copies: Vec::new(),
            failure: None,
        })
    }

    /// A region that holds no memory and every carving: what a call's twins take is read from
    /// [`Twins::used`]. Its views address nothing and are never launched.
    pub fn counting() -> Self {
        Self {
            buffer: None,
            capacity: u64::MAX,
            cursor: 0,
            pairs: Vec::new(),
            copies: Vec::new(),
            failure: None,
        }
    }

    /// The address of the region's first byte; zero for a counting region.
    fn base(&self) -> u64 {
        self.buffer.as_ref().map_or(0, Buffer::address)
    }

    /// The number of bytes this region holds.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// The bytes not yet handed out in this call.
    pub fn available(&self) -> u64 {
        self.capacity.saturating_sub(self.cursor)
    }

    /// The bytes handed out in this call, each twin from an [`ALIGNMENT`] boundary.
    pub fn used(&self) -> u64 {
        self.cursor
    }

    /// A twin of `real`, a tensor one call writes, recorded as its pair: the call's candidate
    /// writes the twin instead. The tensor's current bytes are copied into it by
    /// [`Twins::copy_in`], after every launch before the call, so a tensor the call updates in
    /// place is read alike by both sides.
    pub fn in_place(&mut self, real: Operand) -> Operand {
        let copied = real
            .byte_len()
            .and_then(|bytes| Ok((self.carve(&real)?, bytes)));

        match copied {
            Ok((address, bytes)) => {
                self.copies.push((address, real.ptr, bytes));
                let shadow = real.at(address);
                self.pairs.push(Twin {
                    shadow: shadow.clone(),
                    real,
                });
                shadow
            }
            Err(error) => {
                self.fail(error);
                real
            }
        }
    }

    /// Issues on `stream` the copies of the in-place operands carved since the last call into
    /// their twins, so the candidate reads the bytes the reference will.
    ///
    /// # Errors
    ///
    /// For a counting region, which has no memory to copy into, or when the driver refuses a
    /// copy.
    pub fn copy_in(&mut self, stream: &Stream) -> Result<()> {
        if self.buffer.is_none() && !self.copies.is_empty() {
            return Err(Error::Shape(
                "a counting twin region holds no memory to copy an operand into".to_owned(),
            ));
        }

        for (twin, real, bytes) in std::mem::take(&mut self.copies) {
            copy_bytes(stream, twin, real, bytes)?;
        }
        Ok(())
    }

    /// The pairs of this call, for the comparison.
    pub fn pairs(&self) -> &[Twin] {
        &self.pairs
    }

    /// The first carving that did not fit, if any; the harness reports the call with it.
    pub fn failure(&self) -> Option<&Error> {
        self.failure.as_ref()
    }

    /// Start the next call, handing every buffer out again.
    ///
    /// The caller resets once the device has read the pairs of the call before: the next call's
    /// launches, issued behind those reads on one stream, write the same bytes.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.pairs.clear();
        self.copies.clear();
        self.failure = None;
    }

    /// A buffer of as many elements as `real` names, of its element type, from the region.
    fn carve(&mut self, real: &Operand) -> Result<DevicePtr> {
        let bytes = abi::bytes(real.dtype).ok_or_else(|| {
            Error::Shape(format!(
                "{} elements have no whole-byte size; a twin cannot address them",
                abi::name(real.dtype)
            ))
        })?;
        let bytes = real.numel() * bytes;
        let start = self.cursor.div_ceil(ALIGNMENT) * ALIGNMENT;
        let end = start.checked_add(bytes).ok_or_else(|| Error::Twins {
            operator: "twins",
            needed: bytes,
            available: self.available(),
        })?;
        if end > self.capacity {
            return Err(Error::Twins {
                operator: "twins",
                needed: end - self.cursor.min(end),
                available: self.available(),
            });
        }
        self.cursor = end;
        Ok(DevicePtr::from_address(self.base() + start))
    }

    fn fail(&mut self, error: Error) {
        if self.failure.is_none() {
            self.failure = Some(error);
        }
    }
}

/// Copies `bytes` device bytes from `source` to `destination` on `stream`.
fn copy_bytes(
    stream: &Stream,
    destination: DevicePtr,
    source: DevicePtr,
    bytes: u64,
) -> Result<()> {
    let bytes = usize::try_from(bytes)
        .map_err(|_| Error::Shape(format!("a {bytes}-byte copy is larger than usize::MAX")))?;
    // SAFETY: both ranges address device memory the caller keeps alive until the copy completes
    // and until the stream work after it finishes.
    unsafe { platform::memcpy_async(destination.address(), source.address(), bytes, stream) }?;
    Ok(())
}

impl std::fmt::Debug for Twins {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Twins")
            .field("capacity", &self.capacity())
            .field("used", &self.cursor)
            .field("pairs", &self.pairs.len())
            .field("failure", &self.failure)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::{ALIGNMENT, Twins};
    use crate::Operand;

    /// A counting region states the bytes a call's twins take: each twin from a 256-byte
    /// boundary.
    #[test]
    fn a_counting_region_states_the_aligned_bytes_of_a_calls_twins() {
        let mut twins = Twins::counting();
        let output = Operand::new(DevicePtr::from_address(0x1000), DType::BF16, &[3, 50]);
        let state = Operand::new(DevicePtr::from_address(0x8000), DType::I32, &[129]);

        twins.in_place(output);
        assert_eq!(twins.used(), 300);
        twins.in_place(state);
        assert_eq!(twins.used(), ALIGNMENT * 2 + 129 * 4);
        assert_eq!(twins.pairs().len(), 2);
        assert!(twins.failure().is_none());

        // The next call carves from the start again.
        twins.reset();
        assert_eq!(twins.used(), 0);
        assert!(twins.pairs().is_empty());
    }
}
