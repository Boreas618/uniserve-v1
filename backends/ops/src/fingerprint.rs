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
//! the serving table keeps computing what the new model computes. Such a graph holds the lease of
//! every range its launches read (`platform::Lease`, `crate::context::hold`), so the serving
//! table outlives the model that loaded it for as long as a graph addresses it.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex, PoisonError};

use platform::{Lease, WeakLease};

/// What a fingerprint word starts from: a word no fold reaches from zero inputs.
pub(crate) const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// `word` folded into `print` via XXH3 seeded with `print`, depending on every word and their
/// order.
pub(crate) fn fold(print: u64, word: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(&word.to_le_bytes(), print)
}

/// The bytes of `text` (length-prefixed) folded into `print`.
pub(crate) fn fold_text(print: u64, text: &str) -> u64 {
    let print = fold(print, text.len() as u64);
    xxhash_rust::xxh3::xxh3_64_with_seed(text.as_bytes(), print)
}

/// A range stated equal to an earlier one.
struct Range {
    /// One past the range's last byte.
    end: u64,
    /// The address its first byte folds as.
    canonical: u64,
    /// The owner of the range's memory, not kept: once it is gone, the addresses may hold
    /// anything else.
    owner: WeakLease,
}

/// Every range stated, by its first address.
static RANGES: LazyLock<Mutex<BTreeMap<u64, Range>>> = LazyLock::new(Mutex::default);

/// States the range `lease` lends as folding like the range at `canonical` (its own address for
/// a range equal to no earlier one), for as long as the lease's owner lives. A range stated over
/// addresses an earlier range whose owner is gone held replaces it.
pub fn equate(lease: &Lease, canonical: u64) {
    let mut ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
    let end = lease.address().saturating_add(lease.bytes());

    // Ranges whose memory was released no longer name any table.
    ranges.retain(|_, range| range.owner.alive());
    ranges.insert(
        lease.address(),
        Range {
            end,
            canonical,
            owner: lease.downgrade(),
        },
    );
}

/// The address `address` folds as: the same offset of the innermost live equal range containing
/// `address`, or `address` itself when no live range covers it.
pub fn canonical(address: u64) -> u64 {
    let ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
    // Walk backwards from the highest base <= `address` so an expired or narrower inner sub-range
    // does not shadow a still-live enclosing range.
    for (&base, range) in ranges.range(..=address).rev() {
        if address < range.end && range.owner.alive() {
            return range.canonical + (address - base);
        }
    }
    address
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An address inside a range stated equal to an earlier one folds as the earlier range's
    /// address at the same offset while the range's owner lives, and as itself once it is gone.
    #[test]
    fn an_equal_range_folds_as_the_earlier_one_while_its_owner_lives() {
        let owner = platform::Lender::new();
        // SAFETY: nothing reads the range; the test folds its addresses alone.
        let lease = unsafe { owner.lease_foreign(0x7000_0000 as *mut std::ffi::c_void, 256) };
        equate(&lease, 0x5000_0000);

        assert_eq!(canonical(0x7000_0010), 0x5000_0010);
        // One past the range's end is no table's.
        assert_eq!(canonical(0x7000_0100), 0x7000_0100);

        drop((owner, lease));
        assert_eq!(canonical(0x7000_0010), 0x7000_0010);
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

    /// A narrower or expired inner range must never shadow an enclosing live range.
    #[test]
    fn inner_or_expired_range_does_not_shadow_enclosing_live_range() {
        let outer_owner = platform::Lender::new();
        let inner_owner = platform::Lender::new();
        // SAFETY: addresses are synthetic; nothing dereferences them.
        let outer =
            unsafe { outer_owner.lease_foreign(0x8000_0000 as *mut std::ffi::c_void, 0x200) };
        // SAFETY: as above.
        let inner =
            unsafe { inner_owner.lease_foreign(0x8000_0040 as *mut std::ffi::c_void, 0x40) };
        equate(&outer, 0x6000_0000);
        equate(&inner, 0x6100_0000);

        // Inside inner hits inner; past inner's end still hits enclosing outer.
        assert_eq!(canonical(0x8000_0050), 0x6100_0010);
        assert_eq!(canonical(0x8000_0100), 0x6000_0100);

        // Once inner expires, addresses in its former span fall back to the live enclosing outer.
        drop((inner_owner, inner));
        assert_eq!(canonical(0x8000_0050), 0x6000_0050);

        drop((outer_owner, outer));
        assert_eq!(canonical(0x8000_0050), 0x8000_0050);
    }
}
