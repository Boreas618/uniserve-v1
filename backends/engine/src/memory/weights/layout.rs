//! Pure allocation sizing, packed-weight offset, byte-length, and naming helpers for
//! [`super::WeightStore`].

use std::collections::BTreeSet;
use std::ops::Range;

use nn::{Shape, WeightKey};
use storage::Key;

use crate::error::{Error, Result, report};

/// The allocation a weight of `length` bytes takes when it has one of its own: its length
/// rounded up to `granularity`, in which the Storage Server imports a retained allocation.
/// `None` when the rounded length overflows.
///
/// A weight's length is its shape's, so it is a whole multiple of the granularity only by
/// accident: an embedding of 622329856 bytes against a granularity of 2097152 is refused by
/// the import unless its allocation is rounded.
pub(super) fn allocation_bytes(length: usize, granularity: usize) -> Option<usize> {
    length.div_ceil(granularity).checked_mul(granularity)
}

/// Where a weight of `length` bytes goes in a shared allocation of `allocation` bytes that
/// holds weights at `taken`: at `at` when that range is free, else at the aligned end of what
/// the allocation holds; `None` when it does not fit there.
pub(super) fn packed_offset(
    taken: &[Range<usize>],
    length: usize,
    at: Option<usize>,
    allocation: usize,
) -> Option<usize> {
    let offset = match at {
        Some(at) => at,
        None => taken
            .iter()
            .map(|range| range.end)
            .max()
            .unwrap_or(0)
            // A packed weight's first byte is aligned as a device allocation of its own is, so a
            // kernel reads a packed weight as it reads any other.
            .next_multiple_of(ops::allocator::ALIGNMENT as usize),
    };
    let range = offset..offset.checked_add(length)?;

    let free = taken
        .iter()
        .all(|taken| taken.end <= range.start || range.end <= taken.start);
    (range.end <= allocation && free).then_some(offset)
}

/// The bytes `shape` elements of `key`'s element type take.
pub(super) fn byte_length(key: &WeightKey, shape: &Shape) -> Result<u64> {
    let element = ops::abi::bytes(key.dtype).ok_or_else(|| {
        Error::Unsupported(format!(
            "a weight of {} has no whole-byte element",
            ops::abi::name(key.dtype)
        ))
    })?;

    (shape.elem_count() as u64)
        .checked_mul(element)
        .ok_or_else(|| Error::Invalid(format!("{:?} elements overflow a length", shape.dims())))
}

/// A store's failure as a loader reports it for the weight `key`. A driver failure keeps its
/// type, so it is classified by its result code wherever the load's failure arrives; any other
/// failure is stated with the weight it met.
pub(crate) fn refusal(key: &WeightKey, error: Error) -> nn::Error {
    match error {
        Error::Nn(error) => error,
        Error::Cuda(error) => nn::Error::Ops(ops::Error::Platform(error)),
        other => nn::Error::Weight {
            tensor: key.to_string(),
            problem: report(&other),
        },
    }
}

/// The weights of a load of `weights` (`(key, writable, length)` in its order) that it publishes
/// or allocates beside what the Storage Server retains: those whose copy on the device, keyed by
/// `device`, is not in `retained`, each key once, and every table the model writes, which is
/// device storage of the loading process.
pub(super) fn unretained(
    weights: &[(WeightKey, bool, u64)],
    retained: &BTreeSet<Key>,
    device: impl Fn(&WeightKey) -> Key,
) -> Vec<(WeightKey, bool, u64)> {
    let mut seen = BTreeSet::new();
    weights
        .iter()
        .filter(|(key, writable, _)| {
            let copy = device(key);
            *writable || (!retained.contains(&copy) && seen.insert(copy))
        })
        .cloned()
        .collect()
}

/// The name a weight's record is listed under at the Storage Server.
pub(super) fn weight_name(key: &Key) -> String {
    format!("weight-{}", key.hex())
}
