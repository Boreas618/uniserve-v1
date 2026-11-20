//! The comparison of an update's two sides on the same inputs (`specs/design.md` §5.4): shadow.
//!
//! While an update prepares, the base runs a forward of the side being prepared on a batch the
//! serving side already computed (a paired forward), and each call of a function the update
//! changed is computed by both sides: the candidate first, the prepared side's kernel, writing
//! shadow outputs in place of the tensors the call writes, each holding its tensor's bytes before
//! the call; and then the reference, the kernel the serving side computes the call with, writing
//! the tensors themselves, which the forward goes on with. The difference of one function
//! therefore never accumulates through the next, and every call's pair is compared as soon as both
//! sides ran it.
//!
//! A [`Comparison`] owns one region of the worker's scratch memory the shadow outputs of a call are
//! carved from, so they never touch the serving model's memory or the graph pool, and the
//! page-locked memory a call's pairs are copied to. The region holds one call's outputs at a time:
//! a call is compared before the next compared call carves the region again, and a call made
//! inside a compared call is computed by its own side alone. A profile run states what one call's
//! outputs take ([`bytes`]), which sizes the region.
//!
//! Execution installs the comparison on the context of a paired forward
//! ([`crate::Context::set_comparison`]); whoever calls a function it names lends the candidate the
//! shadow outputs ([`Comparison::lend`]) and, once the reference ran, compares them with what the
//! reference wrote ([`Comparison::compare`]).

use std::sync::{Arc, Mutex, PoisonError};

use half::{bf16, f16};
use platform::{Buffer, DevicePtr, Event, EventFlags, PinnedBuffer, Stream};
use tensor::DType;

use crate::abi;
use crate::allocator::ALIGNMENT;
use crate::operand::Operand;
use crate::{Error, Result, context};

/// The comparison of a runner's paired forwards: the region a compared call's shadow outputs are
/// carved from, and the functions, the tolerance and the results of the paired forward in
/// progress.
pub struct Comparison {
    /// The region's memory, of the worker's scratch pool.
    region: Buffer,
    /// The first byte of the region not carved for the call in progress.
    cursor: u64,
    /// Each tensor the call in progress writes and the shadow output the candidate writes in its
    /// place, in the call's order.
    outputs: Vec<(Operand, Operand)>,
    /// The page-locked copies of a call's reference tensors and of its shadow outputs, back to
    /// back per pair; grown to the largest call compared so far.
    host: Option<(PinnedBuffer, PinnedBuffer)>,
    /// Superseded page-locked buffers retained until the comparison drops so paired forwards
    /// never invoke `cuMemFreeHost` while TP ranks execute NCCL collectives.
    retired: Vec<PinnedBuffer>,
    /// The paths of the functions the update changed: a call at a path or below one is compared.
    changed: Vec<String>,
    /// The largest difference a call may show (`worker_config.compare_tolerance`).
    tolerance: f32,
    /// Whether a call is being compared: between its [`Comparison::lend`] and its
    /// [`Comparison::compare`].
    comparing: bool,
    /// The calls the paired forward in progress compared, and the largest difference among them.
    calls: usize,
    largest: f32,
}

impl Comparison {
    /// A comparison over `region`, device memory of the worker's scratch pool sized by the most
    /// one call of the runner's forwards writes ([`bytes`]), comparing nothing until a paired
    /// forward begins ([`Comparison::begin`]).
    pub fn new(region: Buffer) -> Self {
        Self {
            region,
            cursor: 0,
            outputs: Vec::new(),
            host: None,
            retired: Vec::new(),
            changed: Vec::new(),
            tolerance: 0.0,
            comparing: false,
            calls: 0,
            largest: 0.0,
        }
    }

    /// The number of bytes the region holds.
    pub fn capacity(&self) -> u64 {
        self.region.len() as u64
    }

    /// Begins a paired forward that compares every call at the paths `changed` or below them,
    /// within `tolerance`.
    pub fn begin(&mut self, changed: Vec<String>, tolerance: f32) {
        self.changed = changed;
        self.tolerance = tolerance;
        self.comparing = false;
        self.calls = 0;
        self.largest = 0.0;
    }

    /// The calls the paired forward compared since it began, and the largest difference among
    /// them.
    pub fn compared(&self) -> (usize, f32) {
        (self.calls, self.largest)
    }

    /// Whether the call at `key` is computed by both sides: a call of a changed function, and not
    /// one made inside a call being compared, which its own side computes alone.
    pub fn compares(&self, key: &str) -> bool {
        !self.comparing
            && self.changed.iter().any(|path| {
                key == path
                    || key
                        .strip_prefix(path.as_str())
                        .is_some_and(|below| below.starts_with('/'))
            })
    }

    /// The shadow outputs of `written`, the tensors one call of a compared function writes, each
    /// holding its tensor's bytes once `stream` reaches the copies, so a tensor the call updates
    /// in place is read alike by both sides: what the candidate writes instead.
    ///
    /// # Errors
    ///
    /// [`Error::Shadow`] when the region cannot hold the outputs, a tensor of elements of no
    /// whole-byte size, or a copy the driver refuses.
    pub fn lend(&mut self, written: &[Operand], stream: &Stream) -> Result<Vec<Operand>> {
        self.cursor = 0;
        self.outputs.clear();

        let mut copies = Vec::with_capacity(written.len());
        for real in written {
            let (start, bytes) = self.carve(real)?;
            let address = DevicePtr::from_address(self.region.address() + start);
            copies.push((address, real.ptr, bytes));
            self.outputs.push((real.clone(), real.at(address)));
        }
        for (output, real, bytes) in copies {
            copy(stream, output, real, bytes)?;
        }

        self.comparing = true;
        Ok(self
            .outputs
            .iter()
            .map(|(_, output)| output.clone())
            .collect())
    }

    /// Takes `written`, the tensors the candidate left at the call's written handles once it ran
    /// on `stream`, in the order [`Comparison::lend`] was given them, as the candidate's outputs:
    /// a kernel that binds a tensor of its own to a handle rather than writing the shadow output
    /// lent there (a kernel of the base computes its outputs as new tensors) has that tensor's
    /// bytes copied into the shadow output, so the comparison reads what the candidate computed.
    ///
    /// # Errors
    ///
    /// Tensors other than the outputs in number, size or element type, or a copy the driver
    /// refuses.
    pub fn candidate(&mut self, written: &[Operand], stream: &Stream) -> Result<()> {
        if written.len() != self.outputs.len() {
            return Err(refused(format!(
                "the candidate left {} tensors where it was lent {}",
                written.len(),
                self.outputs.len()
            )));
        }
        for (left, (_, output)) in written.iter().zip(&self.outputs) {
            if left.ptr == output.ptr {
                continue;
            }
            let bytes = output.byte_len()?;
            if !left.is_row_major() || left.byte_len()? != bytes || left.dtype != output.dtype {
                return Err(refused(
                    "the candidate's output is not row-major, or differs from its shadow output in \
                     size or element type"
                        .to_owned(),
                ));
            }
            copy(stream, output.ptr, left.ptr, bytes)?;
        }
        Ok(())
    }

    /// Compares the shadow outputs the last [`Comparison::lend`] gave with `written`, the tensors
    /// the reference wrote on `stream` in the same order, and records the call at `key`, whose
    /// reference ran in `reference` (the serving module, or the base). The reference may have
    /// written tensors of its own rather than the ones lent, so each pair is a shadow output and
    /// what the reference left in its tensor's place.
    ///
    /// Each call is logged with its tensors, their elements and its difference: the largest
    /// `max |candidate − reference| / max |reference|` among its written tensors.
    ///
    /// # Errors
    ///
    /// A difference beyond the tolerance or not a number, tensors other than the outputs in
    /// number, size or element type, or a copy or wait the driver refuses.
    pub fn compare(
        &mut self,
        key: &str,
        reference: &str,
        written: &[Operand],
        stream: &Stream,
    ) -> Result<()> {
        self.comparing = false;
        if written.len() != self.outputs.len() {
            return Err(refused(format!(
                "`{key}` wrote {} tensors where its candidate was lent {}",
                written.len(),
                self.outputs.len()
            )));
        }
        let pairs: Vec<(Operand, Operand)> = written
            .iter()
            .zip(&self.outputs)
            .map(|(real, (_, output))| (real.clone(), output.clone()))
            .collect();
        let elements = pairs.iter().map(|(real, _)| real.numel()).sum::<u64>();
        let difference = self.difference(&pairs, stream)?;

        tracing::info!(
            function = key,
            reference,
            tensors = pairs.len(),
            elements,
            difference,
            tolerance = self.tolerance,
            "a changed function was computed by both sides on the same inputs"
        );
        self.calls += 1;
        self.largest = if difference.is_nan() {
            f32::NAN
        } else {
            self.largest.max(difference)
        };

        if difference.is_nan() || difference > self.tolerance {
            return Err(refused(format!(
                "`{key}` differs from the function it replaces by {difference} relative to the \
                 reference's largest magnitude, beyond the update's tolerance {}",
                self.tolerance
            )));
        }
        Ok(())
    }

    /// Where in the region a shadow output of `real` lies, from an [`ALIGNMENT`] boundary, and its
    /// bytes.
    fn carve(&mut self, real: &Operand) -> Result<(u64, u64)> {
        let bytes = whole_bytes(real)?;
        let start = self.cursor.next_multiple_of(ALIGNMENT);
        let end = start.saturating_add(bytes);
        if end > self.capacity() {
            return Err(Error::Shadow {
                needed: end - self.cursor,
                available: self.capacity().saturating_sub(self.cursor),
            });
        }
        self.cursor = end;
        Ok((start, bytes))
    }

    /// The largest `max |output − real| / max |real|` among `pairs` of the call just launched on
    /// `stream`, NaN when a pair differs in where it is not finite. Waits for nothing but the
    /// call's copies, which run right behind the reference, before any later launch can write
    /// over the real tensors.
    fn difference(&mut self, pairs: &[(Operand, Operand)], stream: &Stream) -> Result<f32> {
        let mut total = 0_usize;
        let mut placed = Vec::with_capacity(pairs.len());
        for (real, output) in pairs {
            let bytes = real.byte_len()? as usize;
            if bytes != output.byte_len()? as usize || real.dtype != output.dtype {
                return Err(refused(
                    "a written tensor and its shadow output differ in size or element type"
                        .to_owned(),
                ));
            }
            placed.push((total, bytes));
            total += bytes;
        }
        if total == 0 {
            return Ok(0.0);
        }

        let held = self.host.as_ref().map_or(0, |(real, _)| real.len());
        if held < total {
            let bytes = total.next_power_of_two();
            let grown = (
                PinnedBuffer::new(stream.device(), bytes)?,
                PinnedBuffer::new(stream.device(), bytes)?,
            );
            if let Some((old_real, old_output)) = self.host.replace(grown) {
                self.retired.push(old_real);
                self.retired.push(old_output);
            }
        }
        let Some((reals, outputs)) = &self.host else {
            return Ok(0.0);
        };
        for ((real, output), (offset, bytes)) in pairs.iter().zip(&placed) {
            // SAFETY: both host buffers hold at least `total` page-locked bytes, of which
            // `offset..offset + bytes` is this pair's alone; the sources are the call's tensors
            // and their shadow outputs, which no launch writes before these copies on the same
            // stream.
            unsafe {
                platform::memcpy_async(
                    reals.address() + *offset as u64,
                    real.ptr.address(),
                    *bytes,
                    stream,
                )?;
                platform::memcpy_async(
                    outputs.address() + *offset as u64,
                    output.ptr.address(),
                    *bytes,
                    stream,
                )?;
            }
        }
        let copied = Event::new(EventFlags::default());
        copied.record(stream)?;
        copied.synchronize()?;

        // SAFETY: the buffers are this comparison's own page-locked memory, read once the copies
        // into them have completed.
        let (reals, outputs) = unsafe { (reals.as_slice(), outputs.as_slice()) };
        let mut widest = 0.0_f32;
        for ((real, _), (offset, bytes)) in pairs.iter().zip(placed) {
            let reference = values(real.dtype, &reals[offset..offset + bytes])?;
            let candidate = values(real.dtype, &outputs[offset..offset + bytes])?;
            let peak = reference
                .iter()
                .filter(|value| value.is_finite())
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            let mut largest = 0.0_f32;
            for (reference, candidate) in reference.iter().zip(&candidate) {
                let agree = (reference.is_nan() && candidate.is_nan()) || reference == candidate;
                if !agree {
                    largest = largest.max((reference - candidate).abs());
                }
            }
            let relative = if peak > 0.0 { largest / peak } else { largest };
            widest = if relative.is_nan() {
                f32::NAN
            } else {
                widest.max(relative)
            };
        }
        Ok(widest)
    }
}

impl std::fmt::Debug for Comparison {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Comparison")
            .field("capacity", &self.capacity())
            .field("changed", &self.changed)
            .field("tolerance", &self.tolerance)
            .field("calls", &self.calls)
            .finish()
    }
}

/// The bytes the shadow outputs of `written`, the tensors one call writes, take in a comparison's
/// region, each from an [`ALIGNMENT`] boundary: what a profile run records of every call, which
/// sizes the region. A tensor of elements of no whole-byte size is never lent and takes none.
pub fn bytes<'o>(written: impl IntoIterator<Item = &'o Operand>) -> u64 {
    written
        .into_iter()
        .filter_map(|real| whole_bytes(real).ok())
        .fold(0, |end, bytes| end.next_multiple_of(ALIGNMENT) + bytes)
}

impl context::Context {
    /// The comparison of an update's two sides the forwards under this context compute, or
    /// `None` outside a paired forward ([`crate::comparison`]).
    pub fn set_comparison(&self, comparison: Option<Arc<Mutex<Comparison>>>) {
        self.state().comparison =
            comparison.map(|comparison| comparison as Arc<dyn std::any::Any + Send + Sync>);
    }
}

/// The comparison installed on this thread's context, with the stream its forward launches on;
/// `None` outside a paired forward.
pub fn current() -> Option<(Arc<Mutex<Comparison>>, Stream)> {
    let context = context::installed()?;
    let comparison = context.state().comparison.clone()?;
    let comparison = Arc::downcast::<Mutex<Comparison>>(comparison).ok()?;
    let stream = context.stream()?.clone();
    Some((comparison, stream))
}

/// The comparison `comparison` held, whatever a panic elsewhere left it as: its state is
/// rewritten by each paired forward's [`Comparison::begin`] and each call's
/// [`Comparison::lend`].
pub fn lock(comparison: &Mutex<Comparison>) -> std::sync::MutexGuard<'_, Comparison> {
    comparison.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The bytes of `real`'s elements.
fn whole_bytes(real: &Operand) -> Result<u64> {
    let width = abi::bytes(real.dtype).ok_or_else(|| {
        Error::Shape(format!(
            "{} elements have no whole-byte size; a shadow output cannot address them",
            abi::name(real.dtype)
        ))
    })?;
    Ok(real.numel() * width)
}

/// A comparison's refusal of a call.
fn refused(reason: String) -> Error {
    Error::Unsupported {
        operation: "a comparison",
        reason,
    }
}

/// Copies `bytes` device bytes from `source` to `destination` on `stream`.
fn copy(stream: &Stream, destination: DevicePtr, source: DevicePtr, bytes: u64) -> Result<()> {
    let bytes = usize::try_from(bytes)
        .map_err(|_| Error::Shape(format!("a {bytes}-byte copy is larger than usize::MAX")))?;
    // SAFETY: both ranges address device memory the caller keeps alive until the copy completes
    // and until the stream work after it finishes.
    unsafe { platform::memcpy_async(destination.address(), source.address(), bytes, stream) }?;
    Ok(())
}

/// The elements of `bytes`, each the number an element of `dtype` denotes.
fn values(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>> {
    let width = abi::bytes(dtype).unwrap_or(0) as usize;
    let refused_type = || refused(format!("{dtype:?} elements are not compared"));
    if width == 0 {
        return Err(refused_type());
    }

    bytes
        .chunks_exact(width)
        .map(|element| {
            Ok(match dtype {
                DType::F32 => f32::from_ne_bytes(array(element)),
                DType::BF16 => bf16::from_ne_bytes(array(element)).to_f32(),
                DType::F16 => f16::from_ne_bytes(array(element)).to_f32(),
                DType::I32 => i32::from_ne_bytes(array(element)) as f32,
                DType::U32 => u32::from_ne_bytes(array(element)) as f32,
                DType::I64 => i64::from_ne_bytes(array(element)) as f32,
                DType::U8 => f32::from(element[0]),
                _ => return Err(refused_type()),
            })
        })
        .collect()
}

/// The `N` bytes of one element; `element` is a chunk of exactly the element type's width.
fn array<const N: usize>(element: &[u8]) -> [u8; N] {
    let mut bytes = [0; N];
    bytes.copy_from_slice(&element[..N]);
    bytes
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::{ALIGNMENT, bytes};
    use crate::Operand;

    /// A call's shadow outputs take each written tensor's bytes from an alignment boundary.
    #[test]
    fn a_calls_outputs_take_each_tensor_from_an_alignment_boundary() {
        let output = Operand::new(DevicePtr::from_address(0x1000), DType::BF16, &[3, 50]);
        let state = Operand::new(DevicePtr::from_address(0x8000), DType::I32, &[129]);

        assert_eq!(bytes([&output]), 300);
        assert_eq!(bytes([&output, &state]), ALIGNMENT * 2 + 129 * 4);
    }
}
