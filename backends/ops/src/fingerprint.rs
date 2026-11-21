//! The fingerprint of a launch-table entry: one word per recorded call that folds everything the
//! call's launches put on the device, so two forwards whose tables hold the same entries with the
//! same fingerprints capture the same graph.
//!
//! An entry's key names the modules a call reached, not how it launched them. A module's host
//! code chooses the grid, the scalar arguments and the tensors a launch reads, and a capture bakes
//! all of them into the graph's kernel nodes. While a context records a launch table
//! ([`crate::Context::record_launches`]), every kernel operand a call makes ([`crate::operand`])
//! and every launch it issues ([`crate::compute::launch`]: the module's place among those the call
//! reached, the grid and each argument) are folded into the fingerprint of the call's entry. The
//! entry names the keys of the modules the call reached, so an entry and its fingerprint state
//! together what a capture of the call bakes in, and a forward whose calls reach modules compiled
//! from other sources with the same launches differs from it in the keys its entries name alone.
//!
//! ## Addresses of equal tables
//!
//! An address is folded as it stands, except one inside a range stated equal to an earlier one
//! ([`equate`]): such an address folds as the address at the same offset of the earliest range
//! of the same contents. A model loaded again computes its writable tables (rotary frequencies,
//! routing maps) at addresses of its own; where a table's bytes equal the serving model's, a
//! launch reading it fingerprints as the serving model's launch does, and a graph captured over
//! the serving table keeps computing what the new model computes. Such a graph holds the owner of
//! every range its launches read ([`crate::Context::take_referenced`]), so the serving table
//! outlives the model that loaded it for as long as a graph addresses it.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

/// What a fingerprint word starts from: a word no fold reaches from zero inputs.
pub(crate) const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// `word` folded into `print`: a multiplicative mix of 64-bit words, whose result depends on every
/// word and on their order.
pub(crate) fn fold(print: u64, word: u64) -> u64 {
    (print.rotate_left(23) ^ word)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_right(17)
}

/// The words of `text`, folded into `print`.
pub(crate) fn fold_text(print: u64, text: &str) -> u64 {
    let mut print = fold(print, text.len() as u64);
    for chunk in text.as_bytes().chunks(8) {
        let mut word = [0_u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        print = fold(print, u64::from_le_bytes(word));
    }
    print
}

/// What keeps a range's memory alive.
pub type Owner = Arc<dyn Any + Send + Sync>;

/// A range stated equal to an earlier one.
struct Range {
    /// One past the range's last byte.
    end: u64,
    /// The address its first byte folds as.
    canonical: u64,
    /// What keeps the range's memory: once it is gone, the addresses may hold anything else.
    owner: Weak<dyn Any + Send + Sync>,
}

/// Every range stated, by its first address.
static RANGES: LazyLock<Mutex<BTreeMap<u64, Range>>> = LazyLock::new(Mutex::default);

/// States the `bytes` bytes at `base`, which `owner` keeps, as folding like the range at
/// `canonical` (`base` itself for a range equal to no earlier one), for as long as `owner` lives.
/// A range stated over addresses an earlier range whose owner is gone held replaces it.
pub fn equate(base: u64, bytes: u64, canonical: u64, owner: &Owner) {
    let mut ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
    let end = base.saturating_add(bytes);

    // Ranges whose memory was released no longer name any table.
    ranges.retain(|_, range| range.owner.strong_count() > 0);
    ranges.insert(
        base,
        Range {
            end,
            canonical,
            owner: Arc::downgrade(owner),
        },
    );
}

/// The address `address` folds as: the same offset of the earliest equal range when it lies in a
/// range [`equate`] stated, with that range's owner; `address` itself and no owner otherwise.
pub fn canonical(address: u64) -> (u64, Option<Owner>) {
    let ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((base, range)) = ranges.range(..=address).next_back() else {
        return (address, None);
    };
    if address >= range.end {
        return (address, None);
    }
    match range.owner.upgrade() {
        Some(owner) => (range.canonical + (address - base), Some(owner)),
        None => (address, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An address inside a range stated equal to an earlier one folds as the earlier range's
    /// address at the same offset while the range's owner lives, and as itself once it is gone.
    #[test]
    fn an_equal_range_folds_as_the_earlier_one_while_its_owner_lives() {
        let owner: Owner = Arc::new(());
        equate(0x7000_0000, 256, 0x5000_0000, &owner);

        assert_eq!(canonical(0x7000_0010).0, 0x5000_0010);
        assert!(canonical(0x7000_0010).1.is_some());
        // One past the range's end is no table's.
        assert_eq!(canonical(0x7000_0100).0, 0x7000_0100);
        assert!(canonical(0x7000_0100).1.is_none());

        drop(owner);
        assert_eq!(canonical(0x7000_0010).0, 0x7000_0010);
        assert!(canonical(0x7000_0010).1.is_none());
    }

    /// The fold depends on the order of its words.
    #[test]
    fn the_fold_depends_on_the_order_of_its_words() {
        let one = fold(fold(SEED, 1), 2);
        let other = fold(fold(SEED, 2), 1);
        assert_ne!(one, other);
        assert_eq!(fold_text(SEED, "gemm"), fold_text(SEED, "gemm"));
        assert_ne!(fold_text(SEED, "gemm"), fold_text(SEED, "gemn"));
    }
}
