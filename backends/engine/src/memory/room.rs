//! Room in a GPU's quota: what a starting rank lacks and asks for, and what a generation update
//! takes.
//!
//! An epoch update's target starts beside the serving epoch, and both divide one quota per GPU
//! (`docs/admin.md`, "The KV cache's storage and the weights"). For the update the leader raises
//! the deployment's limit of each GPU by what the device holds outside the quota, so the target
//! loads and warms up beside the serving epoch, whose KV cache fills its own share; the target
//! instantiates its graphs and creates its KV cache only once its predecessor exited, in its own
//! share again (`crate::process::epoch::settle`). Where a start takes quota it measures exactly
//! what it lacks: a weight publication the quota refuses, the division's fewest bytes
//! ([`fewest`]), and the warm process its segments do not cover. There it asks through
//! [`RoomAsk`], which the leader decides: a recovery's start is given the room from the closed
//! epochs it retained, and every other ask is refused, since no serving epoch gives back its KV
//! cache for an update. A generation's load asks the same way, and its engine answers it: what
//! the quota lacks is lent out of the process's reservation, within the standing update room's
//! published part ([`Room::lend`]).
//!
//! The bytes of an ask are absolute, as `ResizeCache { MakeRoom }` states them: what the quota
//! must have room for, not what it lacks. A rank turns what it lacks into that figure with
//! [`wanted`].

use serde::{Deserialize, Serialize};

use super::division;

/// One GPU's room an ask names: the GPU's identity (its UUID's bytes) and the bytes its quota
/// must hold beside everything it reserves.
pub(crate) type DeviceRoom = ([u8; 16], u64);

/// The room one device has beside what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Room {
    /// Bytes the deployment's quota of the GPU leaves, the Transfer Server's headroom counted:
    /// its context whether the server holds it now or not, and the stagings it may still keep
    /// for the deployment's other hosts (`division::transfer_headroom`).
    pub quota: u64,
    /// Bytes by which `quota.usage()` and the Transfer Server's headroom currently exceed
    /// `quota.limit` (zero when they are within the limit). Preserved so [`Self::holds`] requires
    /// `given_back` to cover both this overhang and the requested `bytes` rather than losing the
    /// deficit to saturation.
    #[serde(default)]
    pub quota_deficit: u64,
    /// Bytes the device has free.
    pub free: u64,
    /// Bytes of the quota that other epochs of the deployment hold and the rank's does not
    /// (`division::held_elsewhere`), which return to the quota and the device as those epochs
    /// drain: what the rank's epoch holds beside the rest as if it served the GPU alone.
    pub elsewhere: u64,
}

/// What a generation update that replaces kernels asks of one rank's device until its commit
/// (`crate::process::generation::update_room`): the bytes its graphs and storage take beside
/// what serves, and the room the device has for them, which the rank's standing update room
/// gives (`Rank::update_reserve`, `Rank::growth_reserve`) with what the quota leaves beside it.
/// An update the room does not hold is refused: the KV cache never gives a generation room, so
/// no graph is instantiated while any of its tail segments is given back.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UpdateRoom {
    /// The identity of the rank's GPU.
    pub gpu: [u8; 16],
    /// The device bytes the update takes beside what serves: the instantiations of the graphs
    /// it captures again (`Graphs::update_bytes`), and for a runner the generation reshapes,
    /// what its shape measured.
    pub extra: u64,
    /// What the device holds of them now: the quota's room with the standing update rooms of the
    /// device's ranks, within what the device has free beside the graphs part, which the driver
    /// holds for the update's instantiations.
    pub room: u64,
}

impl UpdateRoom {
    /// What an update that takes `extra` bytes beside what serves asks of the device of GPU
    /// `gpu`, whose room is `room` and whose ranks reserved a standing update room of `graphs`
    /// bytes of graph instantiations and `growth` bytes of modules and shape storage in its
    /// quota beside their processes (`Rank::update_reserve`, `Rank::growth_reserve`).
    ///
    /// Both parts are the quota's for the update. The graphs part is memory the driver keeps
    /// for instantiations, which the device's free bytes do not count; the growth part is free
    /// device memory the quota holds from the KV cache. The room is therefore the quota's room
    /// with both, within the device's free bytes with the graphs part.
    pub(crate) fn of(gpu: [u8; 16], extra: u64, room: &Room, (graphs, growth): (u64, u64)) -> Self {
        let quota = room.quota.saturating_add(graphs).saturating_add(growth);
        let device = room.free.saturating_add(graphs);

        Self {
            gpu,
            extra,
            room: quota.min(device),
        }
    }

    /// The bytes the update takes past the room: zero when the room holds it.
    pub(crate) fn lacking(&self) -> u64 {
        self.extra.saturating_sub(self.room)
    }
}

/// What one process holds on one GPU beside its pools and the Storage Server's storages, beside
/// what its `StorageTag::Process` reservation charges for it in the GPU's quota now
/// (`crate::process::binding::WeightBinding::process_use`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ProcessUse {
    /// The identity of the GPU.
    pub gpu: [u8; 16],
    /// The process's bytes on the GPU as NVML states them, its pools and the Storage Server's
    /// storages taken out (`crate::process::binding::measure`).
    pub measured: u64,
    /// The bytes the process's reservation charges in the GPU's quota now.
    pub charged: u64,
    /// The growth part of the standing update rooms of the process's ranks on the GPU
    /// (`Rank::growth_reserve`), which the reservation holds beside what the process measures
    /// once an update ended.
    pub standing: u64,
}

impl ProcessUse {
    /// The bytes the process holds past what its reservation charges: the room the GPU's quota
    /// must make before the reservation is raised to the measured figure. Zero within it.
    pub(crate) fn growth(&self) -> u64 {
        self.measured.saturating_sub(self.charged)
    }

    /// What the process's reservation charges once an update ended: what it measures with the
    /// growth part of its standing update room, which the next update takes.
    pub(crate) fn settled(&self) -> u64 {
        self.measured.saturating_add(self.standing)
    }

    /// The bytes by which the settled figure passes what the reservation charges now: the room
    /// the GPU's quota must make before the reservation is raised to it, once an update ended.
    /// Zero when the reservation falls or stays.
    pub(crate) fn settle_raise(&self) -> u64 {
        self.settled().saturating_sub(self.charged)
    }
}

impl Room {
    /// The room of a device whose deployment's quota is `quota` and which has `free` bytes free,
    /// for a rank of `epoch`: what the quota leaves, what the device has free, and what other
    /// epochs of the deployment hold of the quota. A quota of no limit leaves what the device has.
    pub(crate) fn of(quota: &storage::Quota, free: u64, epoch: u64) -> Self {
        // The Transfer Server's context is counted whether it holds it now or not, and so are the
        // stagings it may still keep for other hosts: a storage that took their room would have
        // the quota refuse them, and the task that needs them.
        let reserved = quota
            .usage()
            .saturating_add(division::transfer_headroom(quota));

        Self {
            quota: quota
                .limit
                .map_or(free, |limit| limit.saturating_sub(reserved)),
            quota_deficit: quota
                .limit
                .map_or(0, |limit| reserved.saturating_sub(limit)),
            free,
            elsewhere: division::held_elsewhere(quota, epoch),
        }
    }

    /// Whether a load of `bytes` fits here once `given_back` bytes of the device leave. The graph
    /// pools a process gives back free the device and the quota alike, because a rank that serves
    /// reserves them in the quota and a suspension takes them out of it.
    pub(crate) fn holds(self, bytes: u64, given_back: u64) -> bool {
        let quota = self
            .quota
            .saturating_add(given_back)
            .saturating_sub(self.quota_deficit);
        let free = self.free.saturating_add(given_back);
        bytes <= quota.min(free)
    }

    /// This room without `lent` bytes of the quota's limit: the room of what an epoch update
    /// lends the quota beside the deployment's share is none of the KV cache's. Usage past the
    /// share then shows as `quota_deficit`, which a give-back covers before the lend returns.
    #[must_use]
    pub(crate) fn lending(self, lent: u64) -> Self {
        Self {
            quota: self.quota.saturating_sub(lent),
            quota_deficit: self
                .quota_deficit
                .saturating_add(lent.saturating_sub(self.quota)),
            ..self
        }
    }

    /// The bytes a generation's load is lent out of its process's reservation for an ask of
    /// `asked` bytes, absolute as a [`RoomAsk`] states them, where this is the quota's room and
    /// `unspent` the part of the standing update room's published part not lent yet: what the
    /// quota lacks for the ask, zero when it holds it.
    ///
    /// # Errors
    ///
    /// The bytes the quota lacks, when they pass `unspent`: the generation publishes more than
    /// the standing update room holds, and no room is lent.
    pub(crate) fn lend(self, asked: u64, unspent: u64) -> Result<u64, u64> {
        let lacking = asked
            .saturating_add(self.quota_deficit)
            .saturating_sub(self.quota);
        if lacking > unspent {
            return Err(lacking);
        }
        Ok(lacking)
    }
}

/// What a rank responds of an expert commit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WeightsUpdated {
    /// The rank's worker group and rank; `None` from a worker of no
    /// storage scope.
    #[serde(default)]
    pub(crate) group: Option<String>,
    #[serde(default)]
    pub(crate) rank: Option<u32>,
    /// The weights the commit mapped at the addresses of the ones they replace.
    #[serde(default)]
    pub(crate) moved: usize,
}

/// The asks of a start for room in its GPUs' quotas.
///
/// The leader decides each ask of a start (`crate::process::room::Relay`): a recovery's start is
/// given the room from the storage of the closed epochs the recovery retained, and every other
/// ask is refused. No serving epoch gives back any of its KV cache for a start or a generation:
/// an update's target loads beside the serving epoch in the device memory the leader lends the
/// deployment's quota for the update, so a target that lacks room fails with the refusal, naming
/// the GPUs and bytes it lacked, and the update is abandoned while the serving epoch serves on.
/// The ask of a generation's load is answered by its own engine, out of the processes'
/// reservations (`WeightBinding::lend_published`), and refused past what they hold for it.
pub(crate) trait RoomAsk: Send + Sync {
    /// Asks for `devices`'s room and waits until it is made.
    ///
    /// # Errors
    ///
    /// Why the room was not made: the leader refused it, or the process ends first. The start
    /// fails with it, as it fails for want of room otherwise.
    fn ask(&self, devices: &[DeviceRoom]) -> Result<(), String>;
}

/// No room is asked of anyone: a start of a test with no leader to decide its asks, whose want
/// of room fails it.
#[cfg(test)]
pub(crate) struct NoRoom;

#[cfg(test)]
impl RoomAsk for NoRoom {
    fn ask(&self, _: &[DeviceRoom]) -> Result<(), String> {
        Err("no leader is asked to make room for this start".to_owned())
    }
}

/// The room to ask of a GPU whose quota leaves `room` bytes now (the lesser of the quota's room
/// and the device's free bytes, as the serving engines measure it) for a start that lacks
/// `lacking` bytes: the quota must then hold both.
pub(crate) fn wanted(room: u64, lacking: u64) -> u64 {
    room.saturating_add(lacking)
}

/// The fewest bytes a starting text rank's division takes of what its GPU's quota leaves now
/// (`ModelRunner::divide_unreserved`), the rank's process aside: the fixed `regions`, the
/// `slots` request slots' storages (`slot_bytes`), and the larger of the cache's fewest units
/// (`least` units of `unit_bytes`) and what its first segment takes beside the planes made for
/// every one of the `units` it numbers (`unsplit_bytes` a unit, `segment_bytes` a segment).
///
/// The units are what the rank numbers alone, before its host group agrees on the fewest of its
/// ranks', so the figure bounds the agreed division from above.
pub(crate) fn fewest(
    regions: &[(&str, u64)],
    slot_bytes: u64,
    (least, unit_bytes): (u32, u64),
    (units, unsplit_bytes, segment_bytes): (u32, u64, u64),
) -> u64 {
    let fixed = regions
        .iter()
        .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
        .saturating_add(slot_bytes);
    let first = u64::from(units)
        .saturating_mul(unsplit_bytes)
        .saturating_add(segment_bytes);
    let least = u64::from(least).saturating_mul(unit_bytes);
    fixed.saturating_add(first.max(least))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A division needs its fixed regions and slots, then whichever of its fewest units and its
    /// first segment with the planes of every numbered unit is larger.
    #[test]
    fn the_fewest_bytes_hold_the_fixed_regions_and_the_larger_cache_floor() {
        let regions = [("graph pool", 3_000), ("resident pool", 500)];

        // The planes of 100 units at 10 bytes and a segment of 2,000 pass 16 units of 100.
        assert_eq!(
            fewest(&regions, 700, (16, 100), (100, 10, 2_000)),
            3_000 + 500 + 700 + 100 * 10 + 2_000
        );
        // The fewest units pass a first segment over few units.
        assert_eq!(
            fewest(&regions, 700, (64, 100), (10, 1, 1_000)),
            3_000 + 500 + 700 + 64 * 100
        );
    }

    /// Once an update ended, a process charges what it measures with its standing growth part:
    /// a process that holds more than it charges asks its GPU's quota for the rise alone, and
    /// one that holds less asks nothing, its reservation falling at the boundary.
    #[test]
    fn a_process_past_its_reservation_after_an_update_asks_for_the_rise() {
        let grown = ProcessUse {
            gpu: [0; 16],
            measured: 8_539_602_944,
            charged: 8_569_147_872,
            standing: 31_642_080,
        };
        assert_eq!(grown.settled(), 8_571_245_024);
        assert_eq!(grown.settle_raise(), 2_097_152);

        let released = ProcessUse {
            measured: 8_400_000_000,
            ..grown
        };
        assert_eq!(released.settle_raise(), 0);
    }

    /// A generation's load is lent what the quota lacks for its ask, out of the standing update
    /// room's published part, whatever the quota leaves beside the KV cache: the figures of a
    /// 2 MiB pack of a package's constants where the cache's whole segments left the quota
    /// 339,488 bytes beside the Transfer Server's headroom.
    #[test]
    fn a_generation_s_load_is_lent_what_the_quota_lacks_within_the_published_part() {
        const PACK: u64 = 2 << 20;
        let room = Room {
            quota: 339_488,
            quota_deficit: 0,
            free: 26_042_236_928,
            elsewhere: 0,
        };

        // The quota lacks 1,757,664 bytes of the pack; a published part of one pack lends them.
        assert_eq!(room.lend(PACK, PACK), Ok(PACK - 339_488));
        // A quota that holds the pack is lent nothing.
        let ample = Room {
            quota: PACK,
            ..room
        };
        assert_eq!(ample.lend(PACK, PACK), Ok(0));
        // What the quota already owes counts with the ask.
        let owing = Room {
            quota: 0,
            quota_deficit: 1_000,
            ..room
        };
        assert_eq!(owing.lend(PACK, 2 * PACK), Ok(PACK + 1_000));
        // A load past the published part not lent yet is refused with what the quota lacks.
        assert_eq!(room.lend(PACK, PACK - 339_488 - 1), Err(PACK - 339_488));
    }

    /// The KV cache never takes what an epoch update lends the quota: a quota whose room is
    /// all lend holds no segment, and a cache that holds part of the lend owes it back before
    /// any segment fits again.
    #[test]
    fn the_cache_holds_nothing_of_a_lend() {
        let room = Room {
            quota: 3_000,
            quota_deficit: 0,
            free: 10_000,
            elsewhere: 0,
        };

        // A lend of 2,000 leaves the cache 1,000 of the quota's 3,000.
        let lent = room.lending(2_000);
        assert!(lent.holds(1_000, 0));
        assert!(!lent.holds(1_001, 0));

        // A lend of 5,000 past the quota's room of 3,000: the cache holds 2,000 of it, which a
        // give-back of 2,000 returns before even one more byte fits.
        let owed = room.lending(5_000);
        assert_eq!((owed.quota, owed.quota_deficit), (0, 2_000));
        assert!(owed.holds(0, 2_000));
        assert!(!owed.holds(1, 2_000));
    }

    /// The ask is the room the quota holds now and what the start lacks, together.
    #[test]
    fn a_start_asks_for_the_room_it_has_and_the_room_it_lacks() {
        assert_eq!(wanted(1_000, 4_000), 5_000);
    }
}
