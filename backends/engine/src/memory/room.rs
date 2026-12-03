//! Room in a GPU's quota that a starting rank asks the epoch that serves beside it to give.
//!
//! An epoch update's target starts beside the serving epoch, and both divide one quota per GPU
//! (`docs/admin.md`, "The KV cache's storage and the weights"). Where the target's start takes
//! quota it measured exactly what it lacks: a weight publication the quota refuses, the
//! division's fewest bytes ([`fewest`]), and the warm process its own segments do not cover. There
//! it asks through [`RoomAsk`]: the daemon has the serving engines give back the tail of their KV
//! caches until each named GPU's quota holds the stated bytes beside everything it reserves,
//! and the ask returns once they did, or with why they could not.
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
/// (`crate::process::generation::update_room`): the bytes its graphs take beside the serving
/// graphs, the room the device has for them (the standing update room the rank reserved and what
/// the quota leaves beside it), and the KV units the rank's cache gives up while the update holds
/// both generations' graphs when the room does not hold them: none for a generation that keeps
/// the runners' shapes, whose graphs the standing room holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UpdateRoom {
    /// The identity of the rank's GPU.
    pub gpu: [u8; 16],
    /// The device bytes the update takes beside what serves: the instantiations of the graphs
    /// it captures again (`Graphs::update_bytes`), and for a runner the generation reshapes,
    /// what its shape measured.
    pub extra: u64,
    /// What the device holds of them now: the lesser of the device's free bytes and the
    /// quota's room with the standing update rooms of the device's ranks
    /// (`Rank::update_reserve`).
    pub room: u64,
    /// The KV units whose device memory covers what the room lacks, rounded up: what the rank's
    /// cache demotes and gives back by its segments before the update captures, and creates
    /// again once it committed. Zero when the room holds the update.
    pub kv_units: u64,
}

impl UpdateRoom {
    /// What an update that takes `extra` bytes beside what serves asks of the device of GPU
    /// `gpu`, whose room is `room` and whose ranks reserved `reserve` bytes of standing update
    /// room in its quota beside their processes (`Rank::update_reserve`), from a cache of
    /// `unit_bytes` a unit: the reserve is the quota's for the update, so the room is the
    /// quota's room with it, within what the device has free, and the cache gives up the fewest
    /// units that cover what the room lacks. A cache of no unit gives up none.
    pub(crate) fn of(
        gpu: [u8; 16],
        extra: u64,
        (room, reserve): (&Room, u64),
        unit_bytes: u64,
    ) -> Self {
        let room = room.quota.saturating_add(reserve).min(room.free);
        let lacking = extra.saturating_sub(room);
        let kv_units = match unit_bytes {
            0 => 0,
            unit_bytes => lacking.div_ceil(unit_bytes),
        };

        Self {
            gpu,
            extra,
            room,
            kv_units,
        }
    }
}

/// What one process holds on one GPU beside its pools and the Storage Server's storages, beside
/// what its `Item::Process` reservation charges for it in the GPU's quota now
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
}

impl ProcessUse {
    /// The bytes the process holds past what its reservation charges: the room the GPU's quota
    /// must make before the reservation is raised to the measured figure. Zero within it.
    pub(crate) fn growth(&self) -> u64 {
        self.measured.saturating_sub(self.charged)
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
pub(crate) trait RoomAsk: Send + Sync {
    /// Asks for `devices`'s room and waits until it is made.
    ///
    /// # Errors
    ///
    /// Why the room was not made: the serving engines could not give it back, or the process ends
    /// first. The start fails with it, as it fails for want of room otherwise.
    fn ask(&self, devices: &[DeviceRoom]) -> Result<(), String>;
}

/// No room is asked of anyone: a start of a test with no serving epoch beside it to give any,
/// whose want of room fails it.
#[cfg(test)]
pub(crate) struct NoRoom;

#[cfg(test)]
impl RoomAsk for NoRoom {
    fn ask(&self, _: &[DeviceRoom]) -> Result<(), String> {
        Err("no serving epoch is asked to make room for this start".to_owned())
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

/// The bytes by which a rank's warm process passes what its GPU's quota holds once its own
/// segments past its fewest are given back: `excess` (`division::excess`) less `own`, those
/// segments' bytes. Zero when they cover it.
pub(crate) fn warm_lacking(excess: u64, own: u64) -> u64 {
    excess.saturating_sub(own)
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

    /// The ask is the room the quota holds now and what the start lacks, together.
    #[test]
    fn a_start_asks_for_the_room_it_has_and_the_room_it_lacks() {
        assert_eq!(wanted(1_000, 4_000), 5_000);
        assert_eq!(warm_lacking(5_000, 3_000), 2_000);
        assert_eq!(warm_lacking(2_000, 3_000), 0);
    }
}
