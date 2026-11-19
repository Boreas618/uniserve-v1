//! Shadow: an update's changed functions computed by both sides on one paired forward
//! (`specs/design.md` §5.4).
//!
//! Before a generation that changes functions is switched to, a paired forward computes a batch
//! the serving side already computed with the prepared model, and each call of a changed function
//! is computed by both sides ([`Functions`], `ops::comparison`): the candidate writes twins of the
//! tensors the call writes, each holding the real tensor's bytes, and the reference then writes
//! the real tensors, which the forward continues on. The difference of one function therefore
//! does not accumulate through the next: nothing reads a twin but the comparison.
//!
//! Each call is compared as soon as both sides ran it: its pairs are copied to page-locked host
//! memory on the forward's stream right behind the reference, before any later launch can write
//! over the real tensors. The shadow region thus holds one call's twins at a time, and the next
//! compared call carves it again (`Graphs::shadow_peak` sizes it).

use std::sync::{Arc, Mutex};

use half::{bf16, f16};
use ops::Twins;
use platform::{DeviceId, Event, EventFlags, PinnedBuffer, Stream};
use tensor::DType;

use crate::worker::{Error, Result};

use service::lock;

/// The device region a compared call's twins are carved from, and the page-locked memory its
/// pairs are copied to.
struct Region {
    twins: Twins,
    device: DeviceId,
    /// The host copies of the real tensors and of their twins, back to back per pair; grown to
    /// the largest call compared so far.
    host: Option<(PinnedBuffer, PinnedBuffer)>,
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
