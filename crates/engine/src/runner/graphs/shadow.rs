//! Shadow: a changed operator's new kernel beside the one it replaces, on one paired forward.
//!
//! Before a generation is switched to, each operator whose kernel changed runs one paired
//! forward: an eager forward of a bucket under the generation being prepared whose route
//! ([`Pairing`]) launches every call of that operator twice over the same inputs. The new kernel
//! writes shadow outputs (`ops::Op::shadow`) and the serving kernel then writes the real
//! outputs, which the forward continues on. The difference of one operator therefore does not
//! accumulate through the next: nothing reads a shadow output but the comparison.
//!
//! Each paired call is compared as soon as both kernels ran it: its pairs are copied to
//! page-locked host memory on the forward's stream right behind the serving kernel, before any
//! later launch can write over the real outputs, and compared element by element in the element
//! type's own values, within the tolerance of the call (`ops::Op::tolerance`). The shadow region
//! thus holds one call's twins at a time, and the next paired call carves it again
//! (`Graphs::shadow_peak` sizes it).

use std::sync::{Arc, Mutex};

use half::{bf16, f16};
use ops::{Generation, Tolerance, Twins};
use platform::{DeviceId, Event, EventFlags, PinnedBuffer, Stream};
use tensor::DType;

use crate::worker::{Error, Result};

use service::lock;

/// The route of one paired forward: the calls of one operator, launched with the kernels of two
/// generations and compared one call at a time.
pub(crate) struct Pairing {
    /// The operator whose kernels are compared, by `ops::Op::NAME`.
    operator: &'static str,
    /// The generation that serves: its kernel writes the real outputs.
    serving: Arc<Generation>,
    /// The shadow region and the host copies the calls are compared in.
    region: Arc<Mutex<Region>>,
    /// What the forward's paired calls compared so far.
    outcome: Mutex<Outcome>,
}

/// The device region a paired call's twins are carved from, and the page-locked memory its
/// pairs are copied to.
struct Region {
    twins: Twins,
    device: DeviceId,
    /// The host copies of the real and of the shadow outputs, back to back per pair; grown to
    /// the largest call compared so far.
    host: Option<(PinnedBuffer, PinnedBuffer)>,
}

/// What the paired calls of one forward compared.
#[derive(Default)]
struct Outcome {
    /// The calls both kernels ran.
    calls: usize,
    /// The pairs compared, and their elements.
    pairs: usize,
    elements: u64,
    /// The pairs that could not be compared, each with the reason.
    uncompared: Vec<String>,
    /// The first call whose twins exceeded the region: no call after it is paired.
    overflow: Option<String>,
    /// The first difference beyond a call's tolerance, or the first failure to shadow a call
    /// for another reason than the region's size: no call after it is paired.
    failure: Option<String>,
}

impl ops::Route for Pairing {
    fn launch(
        &self,
        call: &dyn ops::Call,
        current: &Generation,
        stream: &Stream,
    ) -> ops::Result<bool> {
        if call.operator() != self.operator {
            return Ok(false);
        }

        // A call is paired when both generations hold a kernel for its key and the two differ:
        // a kernel is compared with the one it replaces, never with another compilation.
        let key = call.key();
        let (Ok(serving), Ok(new)) = (
            self.serving.kernel(self.operator, &key),
            current.kernel(self.operator, &key),
        ) else {
            return Ok(false);
        };
        if Arc::ptr_eq(serving, new) {
            return Ok(false);
        }

        // Once a call has differed or found no room, the rest of the forward launches the
        // serving kernel alone: the outcome is decided.
        let mut outcome = lock(&self.outcome);
        if outcome.overflow.is_some() || outcome.failure.is_some() {
            call.launch(serving, stream)?;
            return Ok(true);
        }

        // The new kernel writes the shadow outputs; the serving kernel then writes the real
        // ones. A call whose twins do not fit launches the serving kernel alone.
        let mut region = lock(&self.region);
        region.twins.reset();
        call.launch_redirected(new, &mut region.twins, stream)?;
        call.launch(serving, stream)?;
        outcome.calls += 1;

        match region.twins.failure() {
            Some(failure @ ops::Error::Twins { .. }) => {
                outcome.overflow = Some(format!(
                    "a call of key {key} needs more than the shadow region of {} bytes: \
                     {failure}",
                    region.twins.capacity()
                ));
            }
            Some(failure) => {
                outcome.failure =
                    Some(format!("a call's outputs could not be shadowed: {failure}"));
            }
            None => {
                if let Err(error) = region.compare(stream, call.tolerance(), &mut outcome) {
                    outcome.failure.get_or_insert(error.to_string());
                }
            }
        }
        Ok(true)
    }
}

impl Region {
    /// Compares the pairs of the call just launched on `stream` within `tolerance`, adding what
    /// it compared to `outcome`, and waits for nothing but the call's copies.
    ///
    /// # Errors
    ///
    /// When a pair differs beyond `tolerance` (the error names how many elements, the widest
    /// and the bound), or when the driver refuses a copy, the page-locked memory or the wait.
    fn compare(
        &mut self,
        stream: &Stream,
        tolerance: Tolerance,
        outcome: &mut Outcome,
    ) -> Result<()> {
        // Each comparable pair: its element type, its element count, its offset in the host
        // copies and its bytes.
        let mut pairs = Vec::new();
        let mut total = 0_usize;
        for pair in self.twins.pairs() {
            let bytes = pair.real.byte_len()?;
            if bytes != pair.shadow.byte_len()? {
                outcome.uncompared.push(format!(
                    "the real output holds {bytes} bytes of {} and the shadow output {} of {}",
                    ops::abi::name(pair.real.dtype),
                    pair.shadow.byte_len()?,
                    ops::abi::name(pair.shadow.dtype),
                ));
                continue;
            }

            pairs.push((pair.clone(), total, bytes as usize));
            total += bytes as usize;
        }
        // Pairs of no bytes hold no element to compare, and agree.
        if total == 0 {
            outcome.pairs += pairs.len();
            return Ok(());
        }

        let held = self.host.as_ref().map_or(0, |(real, _)| real.len());
        if held < total {
            self.host = Some((
                PinnedBuffer::new(self.device, total)?,
                PinnedBuffer::new(self.device, total)?,
            ));
        }
        let Some((real, shadow)) = &self.host else {
            return Ok(());
        };

        for (pair, offset, bytes) in &pairs {
            // SAFETY: both host buffers hold at least `total` page-locked bytes, of which
            // `offset..offset + bytes` is this pair's alone; the sources are the call's real
            // outputs and their twins, which no launch writes before the copies, issued right
            // behind the serving kernel on its stream, have read them.
            unsafe {
                platform::memcpy_async(
                    real.address() + *offset as u64,
                    pair.real.ptr.address(),
                    *bytes,
                    stream,
                )?;
                platform::memcpy_async(
                    shadow.address() + *offset as u64,
                    pair.shadow.ptr.address(),
                    *bytes,
                    stream,
                )?;
            }
        }

        let copied = Event::new(EventFlags::default());
        copied.record(stream)?;
        copied.synchronize()?;

        // SAFETY: the buffers are this region's own page-locked memory, read once the copies
        // into them have completed.
        let (real, shadow) = unsafe { (real.as_slice(), shadow.as_slice()) };
        for (pair, offset, bytes) in pairs {
            outcome.elements += compare_elements(
                pair.real.dtype,
                pair.real.numel(),
                &real[offset..offset + bytes],
                &shadow[offset..offset + bytes],
                tolerance,
            )?;
            outcome.pairs += 1;
        }
        Ok(())
    }
}

/// One call of a changed function, compared: the function, its pairs' elements and the largest
/// difference of a written tensor relative to that tensor's largest magnitude.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Compared {
    /// The call's key.
    pub(crate) function: String,
    /// The tensors the call wrote, and their elements.
    pub(crate) tensors: usize,
    pub(crate) elements: u64,
    /// `max |candidate - reference| / max |reference|` over the call's written tensors.
    pub(crate) difference: f32,
}

/// The comparison of a package generation's paired forward (`specs/design.md` §5.4): every call
/// of a function the generation changed, the module's kernel the candidate and the base's the
/// reference, compared as both ran it, and refused beyond `tolerance`.
pub(crate) struct Functions {
    /// The paths of the functions the generation changed: a call at a path or below compares.
    changed: Vec<String>,
    /// The largest relative difference a call may show (`update_config.tolerance`).
    tolerance: f32,
    region: Arc<Mutex<Region>>,
    /// The calls compared so far.
    compared: Mutex<Vec<Compared>>,
}

impl Functions {
    /// What the forward's compared calls showed, in call order.
    pub(crate) fn take(&self) -> Vec<Compared> {
        std::mem::take(&mut *lock(&self.compared))
    }
}

impl ops::comparison::Comparison for Functions {
    fn compares(&self, key: &str) -> bool {
        self.changed.iter().any(|path| {
            key == path
                || key
                    .strip_prefix(path.as_str())
                    .is_some_and(|below| below.starts_with('/'))
        })
    }

    fn lend(&self, written: &[ops::Operand], stream: &Stream) -> ops::Result<Vec<ops::Operand>> {
        let mut region = lock(&self.region);
        region.twins.reset();
        // Every written tensor's twin holds its bytes before the candidate runs, so a tensor the
        // call updates in place is read alike by both sides.
        let twins: Vec<ops::Operand> = written
            .iter()
            .map(|operand| region.twins.in_place(operand.clone()))
            .collect();
        if let Some(failure) = region.twins.failure() {
            return Err(ops::Error::Unsupported {
                operation: "a comparison",
                reason: format!("the call's twins: {failure}"),
            });
        }
        region.twins.copy_in(stream)?;
        Ok(twins)
    }

    fn compare(&self, key: &str, written: &[ops::Operand], stream: &Stream) -> ops::Result<()> {
        let mut region = lock(&self.region);
        let pairs: Vec<ops::Twin> = region
            .twins
            .pairs()
            .iter()
            .zip(written)
            .map(|(twin, reference)| ops::Twin {
                shadow: twin.shadow.clone(),
                real: reference.clone(),
            })
            .collect();
        if pairs.len() != written.len() || pairs.len() != region.twins.pairs().len() {
            return Err(ops::Error::Unsupported {
                operation: "a comparison",
                reason: format!(
                    "`{key}` wrote {} tensors where its candidate was lent {}",
                    written.len(),
                    region.twins.pairs().len()
                ),
            });
        }
        let (tensors, elements, difference) =
            region
                .difference(&pairs, stream)
                .map_err(|error| ops::Error::Unsupported {
                    operation: "a comparison",
                    reason: error.to_string(),
                })?;

        tracing::info!(
            function = key,
            tensors,
            elements,
            difference,
            tolerance = self.tolerance,
            "a changed function was computed by both sides on the same inputs"
        );
        lock(&self.compared).push(Compared {
            function: key.to_owned(),
            tensors,
            elements,
            difference,
        });
        if difference.is_nan() || difference > self.tolerance {
            return Err(ops::Error::Unsupported {
                operation: "a comparison",
                reason: format!(
                    "`{key}` differs from the function it replaces by {difference} relative to the \
                     reference's largest magnitude, beyond the update's tolerance {}",
                    self.tolerance
                ),
            });
        }
        Ok(())
    }
}

impl Region {
    /// The `pairs` of the call just launched on `stream`: how many, their elements, and the
    /// largest `max |shadow - real| / max |real|` among them (NaN when a pair differs in where it
    /// is not finite). Waits for nothing but the call's copies.
    ///
    /// # Errors
    ///
    /// When a pair's two tensors differ in size or in element type, or the driver refuses a copy,
    /// the page-locked memory or the wait.
    fn difference(&mut self, pairs: &[ops::Twin], stream: &Stream) -> Result<(usize, u64, f32)> {
        let mut total = 0_usize;
        let mut placed = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let bytes = pair.real.byte_len()? as usize;
            if bytes != pair.shadow.byte_len()? as usize || pair.real.dtype != pair.shadow.dtype {
                return Err(Error::Invariant(
                    "a written tensor and its twin differ in size or element type".to_owned(),
                ));
            }
            placed.push((total, bytes));
            total += bytes;
        }
        if total == 0 {
            return Ok((pairs.len(), 0, 0.0));
        }

        let held = self.host.as_ref().map_or(0, |(real, _)| real.len());
        if held < total {
            self.host = Some((
                PinnedBuffer::new(self.device, total)?,
                PinnedBuffer::new(self.device, total)?,
            ));
        }
        let Some((real, shadow)) = &self.host else {
            return Ok((pairs.len(), 0, 0.0));
        };
        for (pair, (offset, bytes)) in pairs.iter().zip(&placed) {
            // SAFETY: both host buffers hold at least `total` page-locked bytes, of which
            // `offset..offset + bytes` is this pair's alone; the sources are the call's tensors
            // and their twins, which no launch writes before these copies on the same stream.
            unsafe {
                platform::memcpy_async(
                    real.address() + *offset as u64,
                    pair.real.ptr.address(),
                    *bytes,
                    stream,
                )?;
                platform::memcpy_async(
                    shadow.address() + *offset as u64,
                    pair.shadow.ptr.address(),
                    *bytes,
                    stream,
                )?;
            }
        }
        let copied = Event::new(EventFlags::default());
        copied.record(stream)?;
        copied.synchronize()?;

        // SAFETY: the buffers are this region's own page-locked memory, read once the copies
        // into them have completed.
        let (real, shadow) = unsafe { (real.as_slice(), shadow.as_slice()) };
        let mut elements = 0_u64;
        let mut widest = 0.0_f32;
        for (pair, (offset, bytes)) in pairs.iter().zip(placed) {
            let reference = values(pair.real.dtype, &real[offset..offset + bytes])?;
            let candidate = values(pair.real.dtype, &shadow[offset..offset + bytes])?;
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
            elements += reference.len() as u64;
        }
        Ok((pairs.len(), elements, widest))
    }
}

/// The elements of `bytes`, each the number an element of `dtype` denotes.
fn values(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>> {
    let width = ops::abi::bytes(dtype).unwrap_or(0) as usize;
    if width == 0 {
        return Err(Error::Invariant(format!(
            "{dtype:?} elements are not compared"
        )));
    }
    (0..bytes.len() / width)
        .map(|index| {
            let at = index * width;
            Ok(match dtype {
                DType::F32 => f32::from_ne_bytes(element(bytes, at)?),
                DType::BF16 => bf16::from_ne_bytes(element(bytes, at)?).to_f32(),
                DType::F16 => f16::from_ne_bytes(element(bytes, at)?).to_f32(),
                DType::I32 => i32::from_ne_bytes(element(bytes, at)?) as f32,
                DType::U32 => u32::from_ne_bytes(element(bytes, at)?) as f32,
                DType::I64 => i64::from_ne_bytes(element(bytes, at)?) as f32,
                DType::U8 => f32::from(u8::from_ne_bytes(element(bytes, at)?)),
                other => {
                    return Err(Error::Invariant(format!(
                        "{other:?} elements are not compared"
                    )));
                }
            })
        })
        .collect()
}

/// What a runner's graphs compare paired forwards with: the region shadow outputs are written
/// in, and the page-locked memory the pairs are copied to.
pub(crate) struct Shadow {
    region: Arc<Mutex<Region>>,
}

impl Shadow {
    /// A shadow over `twins`, device memory of the scratch pool of `device`.
    pub(crate) fn new(device: DeviceId, twins: Twins) -> Self {
        Self {
            region: Arc::new(Mutex::new(Region {
                twins,
                device,
                host: None,
            })),
        }
    }

    /// The route of one paired forward of `operator` against the kernels `serving` holds.
    pub(crate) fn pairing(&self, operator: &'static str, serving: Arc<Generation>) -> Arc<Pairing> {
        Arc::new(Pairing {
            operator,
            serving,
            region: Arc::clone(&self.region),
            outcome: Mutex::new(Outcome::default()),
        })
    }

    /// The comparison of a package generation's paired forward of the functions `changed`
    /// within `tolerance`.
    pub(crate) fn functions(&self, changed: Vec<String>, tolerance: f32) -> Arc<Functions> {
        Arc::new(Functions {
            changed,
            tolerance,
            region: Arc::clone(&self.region),
            compared: Mutex::new(Vec::new()),
        })
    }

    /// What the paired forward `pairing` routed compared: the elements, or `None` when it
    /// compared no pair, the reason being named in `uncompared`. A pair whose two outputs have
    /// other sizes cannot be compared: it is named in `uncompared` and skipped. A forward one of
    /// whose calls needed more than the region compares nothing: the operator is named in
    /// `uncompared`, and the batch has no evidence for it. A forward that made no call of the
    /// operator is named too.
    ///
    /// # Errors
    ///
    /// When a call's outputs could not be shadowed for another reason than the region's size,
    /// or a pair differed beyond its call's tolerance (the error names how many elements, the
    /// widest and the bound).
    pub(crate) fn finish(pairing: &Pairing, uncompared: &mut Vec<String>) -> Result<Option<u64>> {
        let operator = pairing.operator;
        let outcome = std::mem::take(&mut *lock(&pairing.outcome));

        if let Some(failure) = outcome.failure {
            return Err(Error::Invariant(format!(
                "shadow of `{operator}`: {failure}"
            )));
        }
        uncompared.extend(
            outcome
                .uncompared
                .into_iter()
                .map(|reason| format!("`{operator}`: {reason}")),
        );
        if let Some(overflow) = outcome.overflow {
            uncompared.push(format!("`{operator}`: {overflow}"));
            return Ok(None);
        }
        if outcome.calls == 0 {
            uncompared.push(format!(
                "`{operator}`: the paired forward made no call of it"
            ));
        }
        Ok((outcome.pairs > 0).then_some(outcome.elements))
    }
}

/// Compares the host copies of one pair within `tolerance` and returns the elements compared.
///
/// `real` and `shadow` are the bytes of the serving kernel's output and of the new kernel's
/// shadow output, `elements` elements of `dtype` each. Elements are compared as the numbers
/// they denote; two NaNs agree and a NaN against a number does not.
///
/// # Errors
///
/// When the copies do not hold `elements` elements, the element type has no comparison, or
/// elements differ beyond the bound: the error states how many, the widest one's reference,
/// candidate and difference, and the bound.
pub(crate) fn compare_elements(
    dtype: DType,
    elements: u64,
    real: &[u8],
    shadow: &[u8],
    tolerance: Tolerance,
) -> Result<u64> {
    let width = ops::abi::bytes(dtype).unwrap_or(0) as usize;
    if width == 0 {
        return Err(Error::Invariant(format!(
            "{dtype:?} elements are narrower than a byte and are not compared"
        )));
    }

    let expected = usize::try_from(elements)
        .ok()
        .and_then(|count| count.checked_mul(width));
    if expected != Some(real.len()) || expected != Some(shadow.len()) {
        return Err(Error::Invariant(format!(
            "the copies of a pair of {elements} {dtype:?} elements hold {} and {} bytes",
            real.len(),
            shadow.len()
        )));
    }

    let read = |bytes: &[u8], index: usize| -> Result<f32> {
        let at = index * width;
        let value = match dtype {
            DType::F32 => f32::from_ne_bytes(element(bytes, at)?),
            DType::BF16 => bf16::from_ne_bytes(element(bytes, at)?).to_f32(),
            DType::F16 => f16::from_ne_bytes(element(bytes, at)?).to_f32(),
            DType::I32 => i32::from_ne_bytes(element(bytes, at)?) as f32,
            DType::U32 => u32::from_ne_bytes(element(bytes, at)?) as f32,
            DType::I64 => i64::from_ne_bytes(element(bytes, at)?) as f32,
            DType::U8 => f32::from(u8::from_ne_bytes(element(bytes, at)?)),
            other => {
                return Err(Error::Invariant(format!(
                    "{other:?} elements have no shadow comparison"
                )));
            }
        };
        Ok(value)
    };

    // A bound that cancels is relative to the output's largest magnitude, so that comes first.
    let mut peak = 0.0_f32;
    for index in 0..elements as usize {
        let reference = read(real, index)?;
        if reference.is_finite() {
            peak = peak.max(reference.abs());
        }
    }

    // Every element is compared, not only up to the first difference: how many differ and by
    // how much is what tells a wrong kernel from a rounding.
    let mut differing = 0_u64;
    let mut widest: Option<(usize, f32, f32, f32)> = None;
    for index in 0..elements as usize {
        let (reference, candidate) = (read(real, index)?, read(shadow, index)?);

        // Two NaNs agree, and so do two infinities of one sign, whose difference no bound holds.
        let agree = (reference.is_nan() && candidate.is_nan())
            || reference == candidate
            || tolerance.allows_within(peak, reference, candidate);
        if agree {
            continue;
        }

        differing += 1;
        let difference = (reference - candidate).abs();
        if widest.is_none_or(|(_, _, _, held)| difference.total_cmp(&held).is_gt()) {
            widest = Some((index, reference, candidate, difference));
        }
    }

    match widest {
        Some((index, reference, candidate, difference)) => Err(Error::Invariant(format!(
            "{differing} of {elements} elements differ beyond tolerance: the widest is element \
             {index}: reference {reference}, candidate {candidate}, |difference| {difference}, \
             tolerance atol {} rtol {}",
            tolerance.atol, tolerance.rtol
        ))),
        None => Ok(elements),
    }
}

/// The `N` bytes of one element at byte `at` of a pair's copy.
fn element<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    bytes
        .get(at..at + N)
        .and_then(|slice| slice.try_into().ok())
        .ok_or_else(|| {
            Error::Invariant(format!(
                "a pair's copy holds no element of {N} bytes at byte {at}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use ops::Tolerance;
    use tensor::DType;

    use super::compare_elements;

    fn f32s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    }

    #[test]
    fn identical_outputs_agree_and_the_count_is_elements() {
        let real = f32s(&[1.0, -2.5, 0.0, 3.0]);

        let compared =
            compare_elements(DType::F32, 4, &real, &real, Tolerance::new(0.0, 0.0)).unwrap();
        assert_eq!(compared, 4);
    }

    #[test]
    fn the_tolerance_decides_whether_a_difference_agrees() {
        let real = f32s(&[1.0, 2.0]);
        let close = f32s(&[1.0 + 1e-4, 2.0 - 1e-4]);

        compare_elements(DType::F32, 2, &real, &close, Tolerance::new(1e-3, 1e-3)).unwrap();

        // Beyond the bound, the failure names how many elements differ and the widest.
        let refused = compare_elements(DType::F32, 2, &real, &close, Tolerance::new(0.0, 0.0))
            .unwrap_err()
            .to_string();
        assert!(refused.contains("2 of 2 elements"), "{refused}");
        assert!(refused.contains("element 0"), "{refused}");
    }

    #[test]
    fn a_nan_agrees_only_with_a_nan() {
        let nans = f32s(&[f32::NAN, f32::NAN]);
        compare_elements(DType::F32, 2, &nans, &nans, Tolerance::new(0.0, 0.0)).unwrap();

        // A kernel that produced NaN everywhere must not pass against numbers, whatever the
        // bound.
        let numbers = f32s(&[1.0, 1.0]);
        let bound = Tolerance::new(f32::INFINITY, 1.0);
        assert!(compare_elements(DType::F32, 2, &nans, &numbers, bound).is_err());
    }

    #[test]
    fn elements_are_compared_as_the_numbers_of_their_element_type() {
        // 0x3f80 is 1.0 in BF16 and 0x3f81 the next value above it, 2^-7 further.
        let one = 0x3f80_u16.to_ne_bytes().to_vec();
        let next = 0x3f81_u16.to_ne_bytes().to_vec();

        compare_elements(DType::BF16, 1, &one, &one, Tolerance::new(0.0, 0.0)).unwrap();
        assert!(compare_elements(DType::BF16, 1, &one, &next, Tolerance::new(1e-3, 1e-3)).is_err());
        compare_elements(DType::BF16, 1, &one, &next, Tolerance::new(0.01, 0.01)).unwrap();
    }

    #[test]
    fn copies_of_another_size_than_the_pair_are_refused() {
        let real = f32s(&[1.0, 2.0]);
        let short = f32s(&[1.0]);

        assert!(compare_elements(DType::F32, 2, &real, &short, Tolerance::new(0.0, 0.0)).is_err());
    }
}
