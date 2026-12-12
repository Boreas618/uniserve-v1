//! The bytes a serving epoch released at the Storage Server's command that stay booked to the
//! epoch that succeeds it.
//!
//! A credit changes allocation rights only. Neither the device's usage nor the room the device
//! ledger reports includes it: the bytes are free in the deployment's quota, and the credit says
//! how many of them the predecessor may not take back.
//!
//! Conservation: every byte the predecessor released is either still booked ([`Credit::reserved`])
//! or drawn by the successor ([`Credit::drawn`]), `reserved + drawn == total` at all times. A
//! release adds to `total` and `reserved` alike and leaves `drawn` as it was; the successor's
//! occupancy moves bytes between `reserved` and `drawn` and leaves `total` as it was.

use vstd::prelude::*;

verus! {

/// The credit of one deployment, GPU and pair of epochs for the duration of an update's
/// preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Credit {
    /// Released bytes the successor has not drawn.
    available: u64,
    /// Every byte the predecessor released into this credit.
    recovered: u64,
}

impl Credit {
    /// The well-formedness every operation keeps: no more is booked than was released.
    pub closed spec fn wf(self) -> bool {
        self.available <= self.recovered
    }

    /// The bytes still booked to the successor.
    pub closed spec fn reserved(self) -> nat {
        self.available as nat
    }

    /// Every byte the predecessor released into the credit.
    pub closed spec fn total(self) -> nat {
        self.recovered as nat
    }

    /// The released bytes the successor occupies.
    pub open spec fn drawn(self) -> int {
        self.total() - self.reserved()
    }

    /// The bytes other allocations of the predecessor must leave free for the successor.
    pub fn remaining(&self) -> (bytes: u64)
        ensures
            bytes as nat == self.reserved(),
    {
        self.available
    }

    /// Every byte the predecessor released into the credit.
    pub fn recovered(&self) -> (bytes: u64)
        ensures
            bytes as nat == self.total(),
    {
        self.recovered
    }

    /// Books `bytes` the predecessor's charged bytes decreased by to the successor. What the
    /// successor drew stays as it was.
    pub fn released(&mut self, bytes: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).total() == if old(self).total() + bytes <= u64::MAX {
                old(self).total() + bytes
            } else {
                u64::MAX as int
            },
            final(self).drawn() == old(self).drawn(),
    {
        let room = u64::MAX - self.recovered;
        let added = if bytes > room { room } else { bytes };
        self.available += added;
        self.recovered += added;
    }

    /// Settles a change of the successor's occupancy from `before` to `after` bytes: an increase
    /// draws on the credit, and a decrease (a failed or withdrawn allocation) returns to it no
    /// more than was drawn. The bytes released stay as they were, and what the successor drew
    /// moves by exactly its change of occupancy within `0..=total`.
    pub fn settle(&mut self, before: u64, after: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).total() == old(self).total(),
            final(self).drawn() == {
                let drawn = old(self).drawn() + after as int - before as int;
                if drawn < 0 {
                    0
                } else if drawn > old(self).total() {
                    old(self).total() as int
                } else {
                    drawn
                }
            },
    {
        if after >= before {
            self.available = self.available.saturating_sub(after - before);
        } else {
            let returned = self.available.saturating_add(before - after);
            self.available = if returned > self.recovered { self.recovered } else { returned };
        }
    }
}

} // verus!
