//! Device capacity planning: quota division at rank startup, runtime room checks, joint
//! multi-state feasibility, and disaggregated prefill/decode (PD) transfer reservations.
//!
//! A deployment may use `mem_fraction_static` of a GPU: its quota, which the host's Storage
//! Server keeps and which every epoch that maps the GPU's storage shares. [`CapacityPlanner`]
//! unifies startup quota division and runtime room accounting into one owner:
//!
//! | Region | Bytes |
//! | --- | --- |
//! | Weights | The checkpoint's, less what the server retains of them already |
//! | Graph pool: one region per runner | Each runner's profile-run peak (`Graphs::peak`) |
//! | Request slots | What one request holds on the rank (a causal runner's slot state with its page-table rows, a denoising rank's trajectory row and the products a request takes in its buffer), times the request slots |
//! | Shared storage pool | What remains, in whole units, shared dynamically across all model state classes (full-attention KV, sliding-window KV, recurrent state, draft KV, media buffers) and disaggregated PD transfer headroom |
//!
//! No step uses a fixed per-class split or an estimated allowance: every figure comes from a
//! profile run, an owner, the checkpoint, the Storage Server ledger, or an NVML measurement.
//! Driver-owned process storage (CUDA contexts, eager modules, library handles, and instantiated
//! graphs) is measured through per-GPU serial windows (`MeasuredWindow`) via NVML process deltas
//! and reserved as [`storage::StorageTag::Process`] before cache segments are sized and created.

use platform::{DeviceId, Nvml};
use serde::{Deserialize, Serialize};
use storage::{Quota, Scope};

use crate::error::{Error, Result};
use crate::parallel::HostGroup;

/// The room one device has beside what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Room {
    /// Bytes the deployment's quota of the GPU leaves beside its current reservations.
    pub quota: u64,
    /// Bytes by which `quota.usage()` currently exceeds `quota.limit` (zero when within limit).
    /// Preserved so [`Self::holds`] requires `given_back` to cover both this overhang and the
    /// requested `bytes` rather than losing the deficit to saturation.
    #[serde(default)]
    pub quota_deficit: u64,
    /// Bytes the device has free.
    pub free: u64,
    /// Bytes of the quota that other epochs of the deployment hold and the rank's does not
    /// ([`CapacityPlanner::held_elsewhere`]), which return to the quota and the device as those
    /// epochs drain: what the rank's epoch holds beside the rest as if it served the GPU alone.
    pub elsewhere: u64,
}

impl Room {
    /// The room of a device whose deployment's quota is `quota` and which has `free` bytes free,
    /// for a rank of `epoch`: what the quota leaves, what the device has free, and what other
    /// epochs of the deployment hold of the quota. A quota of no limit leaves what the device has.
    pub(crate) fn of(quota: &Quota, free: u64, epoch: u64) -> Self {
        let reserved = quota.usage();

        Self {
            quota: quota
                .limit
                .map_or(free, |limit| limit.saturating_sub(reserved)),
            quota_deficit: quota
                .limit
                .map_or(0, |limit| reserved.saturating_sub(limit)),
            free,
            elsewhere: CapacityPlanner::held_elsewhere(quota, epoch),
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

    /// Returns this room after setting aside `pd_bytes` for disaggregated prefill/decode (PD)
    /// transfer staging or receiver pre-allocation. Any portion of `pd_bytes` beyond `self.quota`
    /// is recorded in `quota_deficit` so subsequent [`Self::holds`] checks require reclaim to
    /// cover both the reservation and the new allocation.
    #[must_use]
    pub(crate) fn with_pd_reserve(self, pd_bytes: u64) -> Self {
        Self {
            quota: self.quota.saturating_sub(pd_bytes),
            quota_deficit: self
                .quota_deficit
                .saturating_add(pd_bytes.saturating_sub(self.quota)),
            free: self.free.saturating_sub(pd_bytes),
            ..self
        }
    }
}

/// One heterogeneous state demand (full-attention KV, sliding-window KV, recurrent state, draft
/// KV, media buffer, or PD transfer pre-allocation) evaluated jointly against a single shared
/// device storage pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateDemand<'a> {
    /// Human-readable name of the state class or reservation.
    pub name: &'a str,
    /// Bytes required from the shared pool.
    pub bytes: u64,
}

/// Result of a joint multi-state capacity feasibility check on one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityFit {
    /// Total bytes requested across all state demands and PD reservations.
    pub demanded: u64,
    /// Whether all demands fit immediately in currently unreserved capacity.
    pub fits_now: bool,
    /// Whether all demands fit once reclaimable storage and draining peer epochs return.
    pub fits_after_reclaim: bool,
    /// Remaining immediate bytes after satisfying all demands (0 when `shortfall_now > 0`).
    pub remaining_now: u64,
    /// Bytes short of fitting immediately (0 when `fits_now`).
    pub shortfall_now: u64,
    /// Bytes short even after reclaimable storage returns (0 when `fits_after_reclaim`).
    pub shortfall_after_reclaim: u64,
}

/// Joint device capacity planner unifying startup quota division, runtime room checks,
/// full-state feasibility across heterogeneous contexts, and disaggregated PD reservations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityPlanner {
    room: Room,
    unreserved_now: u64,
    unreserved_alone: u64,
    pd_reserved: u64,
}

impl CapacityPlanner {
    /// Builds a planner from the Storage Server's `quota` for `(scope, epoch)` alongside `kept`
    /// predecessor exclusive bytes, measured `process` bytes (`process_bytes + private`), and the
    /// device's `free` bytes.
    ///
    /// Computes both immediate (`now`) and post-drain (`alone`) unreserved budgets in one pass.
    ///
    /// # Errors
    ///
    /// [`Error::State`] when no epoch stated the GPU's limit.
    pub(crate) fn from_quota(
        quota: &Quota,
        scope: &Scope,
        epoch: u64,
        kept: u64,
        process: u64,
        free: u64,
    ) -> Result<Self> {
        let room = Room::of(quota, free, epoch);
        let unreserved_now = Self::unreserved(quota, scope, epoch, kept, process, free)?;
        let unreserved_alone = Self::unreserved(
            quota,
            scope,
            epoch,
            kept.saturating_add(room.elsewhere),
            process,
            free,
        )?;

        Ok(Self {
            room,
            unreserved_now,
            unreserved_alone,
            pd_reserved: 0,
        })
    }

    /// Reserves `bytes` of device headroom for disaggregated prefill/decode (PD) KV transfer
    /// staging or receiver pre-allocation.
    #[must_use]
    pub const fn with_pd_reserve(mut self, bytes: u64) -> Self {
        self.pd_reserved = bytes;
        self
    }

    /// Underlying quota/free [`Room`], after applying any PD reservation.
    pub(crate) fn room(&self) -> Room {
        self.room.with_pd_reserve(self.pd_reserved)
    }

    /// Bytes available to divide immediately after accounting for PD transfer headroom.
    pub const fn unreserved_now(&self) -> u64 {
        self.unreserved_now.saturating_sub(self.pd_reserved)
    }

    /// Bytes available to divide once peer epochs on this GPU drain, after PD headroom.
    pub const fn unreserved_alone(&self) -> u64 {
        self.unreserved_alone.saturating_sub(self.pd_reserved)
    }

    /// Bytes set aside for disaggregated PD transfer staging and pre-allocation.
    pub const fn pd_reserved(&self) -> u64 {
        self.pd_reserved
    }

    /// Whether `bytes` fit on this device once `given_back` bytes leave, respecting PD headroom.
    pub fn holds(&self, bytes: u64, given_back: u64) -> bool {
        self.room().holds(bytes, given_back)
    }

    /// Evaluates joint feasibility across all heterogeneous `demands` (full-attention KV,
    /// sliding-window KV, recurrent states, draft KV, media buffers, and PD pre-allocations)
    /// competing for this device's single shared storage pool.
    ///
    /// `reclaimable` states additional bytes that eviction or compaction can free immediately on
    /// top of peer epochs' draining storage (`room.elsewhere`).
    pub fn check_joint(&self, demands: &[StateDemand<'_>], reclaimable: u64) -> CapacityFit {
        let demanded = demands
            .iter()
            .fold(0_u64, |sum, demand| sum.saturating_add(demand.bytes));
        let now = self.unreserved_now();
        let after_reclaim = now
            .saturating_add(reclaimable)
            .max(self.unreserved_alone().saturating_add(reclaimable));

        CapacityFit {
            demanded,
            fits_now: demanded <= now,
            fits_after_reclaim: demanded <= after_reclaim,
            remaining_now: now.saturating_sub(demanded),
            shortfall_now: demanded.saturating_sub(now),
            shortfall_after_reclaim: demanded.saturating_sub(after_reclaim),
        }
    }

    /// `bytes` as a device pool maps them: multiples of the allocation granularity `granularity`,
    /// and at least one, since a mapping of no bytes still takes one allocation granularity.
    pub(crate) fn allocation_bytes(bytes: u64, granularity: u64) -> u64 {
        bytes.max(1).next_multiple_of(granularity.max(1))
    }

    /// The device bytes this process holds on `device` beside its pools, its private VMM
    /// allocations, and the storages the Storage Server retains: its CUDA context, its loaded
    /// modules, its instantiated CUDA graphs, and its NCCL communicators.
    ///
    /// The figure is NVML's usage of the process, less the segments the process created for the
    /// server and keeps the creating handles of (`platform::created_bytes`), less the `pools`
    /// bytes the graph pools of every rank of the process on the device map
    /// ([`GraphPool::mapped`](super::graph_pool::GraphPool::mapped)), and less the live physical
    /// pages booked in the private VMM ledger (`platform::private::nvml_counted_bytes`). The
    /// figure is the process's whole on the device, however many ranks it holds there.
    ///
    /// The caller measures after everything the process maps outside its pools exists, and waits
    /// for its streams first, so the figure counts the work it issued.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when NVML attributes no usage on the device to this process, as
    /// inside a PID namespace NVML does not report; the driver's error otherwise.
    pub(crate) fn process_bytes(nvml: &Nvml, device: DeviceId, pools: u64) -> Result<u64> {
        let process = nvml.process_storage(device).map_err(|error| match error {
            platform::Error::ProcessNotFound { .. } => Error::Unsupported(format!(
                "NVML reports no device storage for this process on {device}"
            )),
            error => Error::Cuda(error),
        })?;

        let retained = platform::created_bytes(device);
        let private = platform::private::nvml_counted_bytes(device);
        Ok(process
            .saturating_sub(retained)
            .saturating_sub(pools)
            .saturating_sub(private))
    }

    /// The bytes of a GPU's quota a starting rank of `scope` and `epoch` may divide.
    ///
    /// `quota` is the deployment's quota of the GPU as the Storage Server states it
    /// ([`StorageClient::usage`](super::client::StorageClient::usage)) after the epoch stated its
    /// limit. Its usage counts every epoch that maps the GPU: weights and cache segments once
    /// however many epochs map them, each epoch's pools, private allocations, and process, and any
    /// currently held Transfer Server items. Two kinds of reservation are the rank's to take again
    /// and count as free:
    ///
    /// - what a lost process of the same scope and epoch reserved for its pools, private
    ///   allocations, and itself, which the server keeps for the process that replaces it;
    /// - `kept`, the bytes of the exclusive storages a predecessor left that the rank's owners
    ///   take again or release
    ///   ([`StorageClient::scope_bytes`](super::client::StorageClient::scope_bytes)).
    ///
    /// `process` is this process's live process + private bytes
    /// (`process_bytes + private::reserved_bytes`), and `free` the bytes the device has free now:
    /// the rank divides no more than the device can map, whatever the quota allows.
    ///
    /// # Errors
    ///
    /// [`Error::State`] when no epoch stated the GPU's limit.
    pub(crate) fn unreserved(
        quota: &Quota,
        scope: &Scope,
        epoch: u64,
        kept: u64,
        process: u64,
        free: u64,
    ) -> Result<u64> {
        let limit = quota.limit.ok_or(Error::State(
            "the GPU's quota states no limit: the epoch states its fraction first",
        ))?;

        let own = Self::reserved_by(quota, scope, epoch);

        let reserved = quota
            .usage()
            .saturating_sub(own)
            .saturating_sub(kept)
            .saturating_add(process);

        // The storages the rank takes again are mapped already, so the device's free bytes do not
        // count them.
        Ok(limit
            .saturating_sub(reserved)
            .min(free.saturating_add(kept)))
    }

    /// The bytes the processes of `scope` reserved themselves in `epoch` on the GPU of `quota`:
    /// their graph pools, process storage, private allocations, and staging
    /// ([`storage::StorageTag::of_process`]).
    pub(crate) fn reserved_by(quota: &Quota, scope: &Scope, epoch: u64) -> u64 {
        quota.bytes(|reservation| {
            reservation.tag.of_process()
                && reservation.scope.as_ref() == Some(scope)
                && reservation.epochs == [epoch]
        })
    }

    /// The bytes of `quota` that other epochs of the deployment hold and `epoch` does not: the
    /// storages, pools and processes of an epoch that serves beside it, which return to the quota
    /// and to the device once that epoch ends.
    ///
    /// What `epoch` shares with them (weights both map) is not among them, nor are the Transfer
    /// Server's items, which no epoch holds. Passed to [`Self::unreserved`] as storage the rank
    /// counts as free, it gives what the rank may divide as if its epoch served the GPU alone:
    /// the size a device KV region of a layout new to the quota grows to as the serving epoch
    /// drains.
    pub(crate) fn held_elsewhere(quota: &Quota, epoch: u64) -> u64 {
        quota.bytes(|reservation| {
            !reservation.epochs.is_empty() && !reservation.epochs.contains(&epoch)
        })
    }

    /// The bytes of the quota whose reservations `epoch` takes part in: what it holds alone and
    /// what it holds with other epochs (the KV segments two epochs of one layout share). Zero
    /// once the claim that retires the epoch released its storage.
    pub(crate) fn held_by(quota: &Quota, epoch: u64) -> u64 {
        quota.bytes(|reservation| reservation.epochs.contains(&epoch))
    }

    /// The bytes the graph pool of a device maps for its runners.
    ///
    /// `regions` are the runners' profile-run peaks, each mapped as a region of its own, in
    /// multiples of the allocation granularity `granularity`.
    pub(crate) fn pool_bytes(granularity: u64, regions: &[u64]) -> u64 {
        regions
            .iter()
            .map(|bytes| Self::allocation_bytes(*bytes, granularity))
            .sum()
    }

    /// Takes the rank's regions out of the `unreserved` bytes of its GPU's quota and returns what
    /// remains for the cache planes.
    ///
    /// `regions` are `(name, bytes)` of the storages that do not grow with the request slots: the
    /// weights the load retains, the graph pool, and what any other owner states. `slot_regions`
    /// are `(name, bytes per request slot)` of the storages that do, such as the encoder cache
    /// and the latent buffers, each taken `slots` times.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] naming the first region the quota cannot hold, with the bytes it
    /// needs, the bytes left for it and the shortfall.
    pub(crate) fn remainder(
        unreserved: u64,
        regions: &[(&str, u64)],
        slots: u64,
        slot_regions: &[(&str, u64)],
    ) -> Result<u64> {
        let fixed = regions.iter().map(|(name, bytes)| (*name, Some(*bytes)));
        let by_slot = slot_regions
            .iter()
            .map(|(name, bytes)| (*name, bytes.checked_mul(slots)));

        let mut left = unreserved;
        for (name, bytes) in fixed.chain(by_slot) {
            left = bytes
                .and_then(|bytes| left.checked_sub(bytes))
                .ok_or_else(|| {
                    // A slot region whose bytes over every slot overflow has no figure to name.
                    let (needed, shortfall) = bytes.map_or_else(
                        || ("more than 2^64".to_owned(), "more than 2^64".to_owned()),
                        |bytes| (bytes.to_string(), (bytes - left).to_string()),
                    );

                    Error::Unsupported(format!(
                        "the GPU's quota cannot hold the rank's {name}: it needs {needed} bytes \
                         and {left} of the {unreserved} unreserved bytes are left for it, \
                         {shortfall} short"
                    ))
                })?;
        }

        Ok(left)
    }

    /// The request slots a rank holds: the most, up to `stated` (the deployment's
    /// `max_running_requests`), whose storages fit in `left`, the bytes the rank's share of its
    /// GPU leaves once its weights, its graph pool and the fewest units of its cache are taken
    /// out. `storage(slots)` is the bytes the storages the rank keeps per request slot take for
    /// `slots` slots, which grows with them; a rank of no slot runs no request, so one slot is
    /// the least it starts with.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `left` holds no slot, naming the bytes one slot needs; what
    /// `storage` fails with.
    pub(crate) fn request_slots<E: From<Error>>(
        stated: u32,
        left: u64,
        storage: impl Fn(u32) -> std::result::Result<u64, E>,
    ) -> std::result::Result<u32, E> {
        let one = storage(1)?;
        if one > left {
            return Err(E::from(Error::Unsupported(format!(
                "the rank's share of its GPU holds no request slot: one slot needs {one} bytes, \
                 and {left} are left once its weights, its graph pool and the fewest units \
                 of its cache are taken out, {} short",
                one - left
            ))));
        }

        // The storages grow with the slots, so the slots that fit are `1..=held`: a bisection over
        // `held` in `low..=high`, of which `low` fits.
        let (mut low, mut high) = (1, stated.max(1));
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if storage(middle)? <= left {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        Ok(low)
    }

    /// The units of the rank's cache planes: what `remainder` holds in whole units of
    /// `unit_bytes`, agreed over `group` as the smallest count any of its ranks holds.
    ///
    /// `least` is the fewest units a cache serves with: the padding unit and one page of every
    /// cache group. `capacity` is the units of a configured token capacity
    /// (`kv_cache_config.max_tokens`), which sizes the planes instead of the remainder and is
    /// refused, not trimmed, when the remainder cannot hold it.
    ///
    /// A rank that maps the planes of a region another epoch created divides nothing for them:
    /// the quota reserves them already, and its count is the region's segment table's.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a unit of no bytes, a cache of no units, or a count past the unit
    /// index range; [`Error::Unsupported`] with the shortfall when the remainder holds fewer than
    /// the units required; what the group's reduction fails with.
    pub(crate) fn cache_units(
        remainder: u64,
        unit_bytes: u64,
        least: u64,
        capacity: Option<u64>,
        group: &HostGroup,
    ) -> Result<u32> {
        if unit_bytes == 0 || least == 0 {
            return Err(Error::Invalid(
                "a cache's unit bytes and its fewest units must be positive".into(),
            ));
        }

        let held = remainder / unit_bytes;
        let required = capacity.map_or(least, |units| units.max(least));
        if held < required {
            let shortfall = required
                .saturating_mul(unit_bytes)
                .saturating_sub(remainder);

            return Err(Error::Unsupported(format!(
                "the GPU's quota cannot hold the rank's cache planes: {required} units of \
                 {unit_bytes} bytes are required and {remainder} bytes remain, {shortfall} short"
            )));
        }

        let own = if capacity.is_some() { required } else { held };
        let own = i64::try_from(own)
            .map_err(|_| Error::Invalid("the cache exceeds the unit index range".into()))?;

        let agreed = group.all_reduce_min(&[own])?[0];
        u32::try_from(agreed)
            .map_err(|_| Error::Invalid("the cache exceeds the unit index range".into()))
    }

    /// The calls of one request a rank holds unresolved at once: `depth` submitted batches of up
    /// to `calls` calls each, and never fewer than a producer and its consumer when one batch can
    /// hold both. What a rank reports as `crate::batch::Capacity::call_window`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when either bound is zero.
    pub fn call_window(depth: usize, calls: usize) -> Result<usize> {
        if depth == 0 || calls == 0 {
            return Err(Error::Invalid(
                "the window of unresolved calls requires positive bounds".into(),
            ));
        }

        Ok((depth * calls).min(depth.max(2)))
    }
}

#[cfg(test)]
mod tests {
    use storage::{Reservation, StorageTag};

    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    /// The allocation granularity of the devices the tests divide.
    const GRANULARITY: u64 = 2 * MIB;

    fn scope(rank: u32) -> Scope {
        Scope {
            deployment: "model".into(),
            group: "text".into(),
            rank,
        }
    }

    fn reservation(
        tag: StorageTag,
        scope: Option<Scope>,
        epochs: &[u64],
        bytes: u64,
    ) -> Reservation {
        Reservation {
            tag,
            scope,
            epochs: epochs.to_vec(),
            segment: None,
            bytes,
        }
    }

    /// The deployment's quota of a GPU with `limit` bytes and `reservations`.
    fn quota(limit: u64, reservations: Vec<Reservation>) -> Quota {
        Quota {
            gpu: [0; 16],
            deployment: Some("model".into()),
            total: 2 * limit,
            limit: Some(limit),
            reservations,
            host_link_bytes_per_second: None,
        }
    }

    /// Runs `body` on every member of a group of `size` ranks of this process, one thread each.
    fn group<T: Send>(size: usize, body: impl Fn(HostGroup) -> T + Sync) -> Vec<T> {
        std::thread::scope(|threads| {
            let handles: Vec<_> = HostGroup::local(size)
                .unwrap()
                .into_iter()
                .map(|member| {
                    let body = &body;
                    threads.spawn(move || body(member))
                })
                .collect();

            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }

    /// Slots of 3 MiB each beside 1 MiB that does not grow with them, such as the padding row
    /// of a page table.
    fn storage(slots: u32) -> Result<u64> {
        Ok(MIB + u64::from(slots) * 3 * MIB)
    }

    #[test]
    fn a_rank_holds_the_stated_slots_or_as_many_as_its_share_leaves_room_for() {
        assert_eq!(CapacityPlanner::request_slots(8, GIB, storage).unwrap(), 8);
        let five = storage(5).unwrap();
        assert_eq!(
            CapacityPlanner::request_slots(8, five + 2 * MIB, storage).unwrap(),
            5
        );
        assert_eq!(
            CapacityPlanner::request_slots(128, five, storage).unwrap(),
            5
        );
        assert_eq!(
            CapacityPlanner::request_slots(8, 4 * MIB, storage).unwrap(),
            1
        );
    }

    #[test]
    fn a_share_that_holds_no_slot_names_what_one_slot_needs() {
        let error: Error = CapacityPlanner::request_slots(8, 4 * MIB - 1, storage).unwrap_err();
        let message = error.to_string();

        assert!(matches!(error, Error::Unsupported(_)), "{message}");
        assert!(
            message.contains(&format!("one slot needs {}", 4 * MIB)),
            "{message}"
        );
        assert!(message.contains("1 short"), "{message}");
    }

    #[test]
    fn a_pool_maps_every_region_in_multiples_of_the_granularity() {
        let graph = CapacityPlanner::pool_bytes(GRANULARITY, &[GRANULARITY + 1, 3 * GRANULARITY]);

        assert_eq!(graph, 2 * GRANULARITY + 3 * GRANULARITY);
    }

    #[test]
    fn a_first_epoch_divides_its_limit_less_what_it_holds_already() {
        let weights = reservation(StorageTag::Weights, None, &[1], 20 * GIB);
        let quota = quota(70 * GIB, vec![weights]);

        let unreserved =
            CapacityPlanner::unreserved(&quota, &scope(0), 1, 0, GIB, 100 * GIB).unwrap();
        assert_eq!(unreserved, 70 * GIB - 20 * GIB - GIB);
    }

    #[test]
    fn a_second_epoch_divides_what_the_first_left_of_the_shared_quota() {
        let first = scope(0);
        let quota = quota(
            70 * GIB,
            vec![
                reservation(StorageTag::Weights, None, &[1, 2], 20 * GIB),
                reservation(
                    StorageTag::CacheSegment,
                    Some(first.clone()),
                    &[1],
                    30 * GIB,
                ),
                reservation(StorageTag::GraphPool, Some(first.clone()), &[1], 4 * GIB),
                reservation(StorageTag::Process, Some(first), &[1], GIB),
            ],
        );

        let unreserved =
            CapacityPlanner::unreserved(&quota, &scope(0), 2, 0, GIB, 100 * GIB).unwrap();
        assert_eq!(unreserved, 70 * GIB - (20 + 30 + 4 + 1) * GIB - GIB);

        let graph = CapacityPlanner::pool_bytes(GRANULARITY, &[4 * GIB]);
        let rest = CapacityPlanner::remainder(
            unreserved,
            &[("weights", 0), ("graph pool", graph)],
            0,
            &[],
        )
        .unwrap();
        assert_eq!(rest, 14 * GIB - 4 * GIB);
    }

    #[test]
    fn an_epoch_of_another_layout_divides_as_if_it_served_alone_once_the_first_ends() {
        let first = scope(0);
        let quota = quota(
            70 * GIB,
            vec![
                reservation(StorageTag::Weights, None, &[1, 2], 20 * GIB),
                reservation(
                    StorageTag::CacheSegment,
                    Some(first.clone()),
                    &[1],
                    30 * GIB,
                ),
                reservation(StorageTag::GraphPool, Some(first.clone()), &[1], 4 * GIB),
                reservation(StorageTag::Process, Some(first), &[1], GIB),
                reservation(StorageTag::TransferContext, None, &[], GIB),
            ],
        );

        let elsewhere = CapacityPlanner::held_elsewhere(&quota, 2);
        assert_eq!(elsewhere, (30 + 4 + 1) * GIB);

        let planner = CapacityPlanner::from_quota(&quota, &scope(0), 2, 0, GIB, 16 * GIB).unwrap();
        assert_eq!(
            planner.unreserved_now(),
            70 * GIB - (20 + 35 + 1) * GIB - GIB
        );
        assert_eq!(planner.unreserved_alone(), 70 * GIB - (20 + 1) * GIB - GIB);
        assert_eq!(planner.room().elsewhere, elsewhere);

        assert_eq!(CapacityPlanner::held_elsewhere(&quota, 1), 0);
    }

    #[test]
    fn a_restarted_rank_takes_its_lost_process_s_reservations_and_storages_again() {
        let own = scope(0);
        let quota = quota(
            70 * GIB,
            vec![
                reservation(StorageTag::Weights, None, &[1], 20 * GIB),
                reservation(StorageTag::Exclusive, Some(own.clone()), &[1], 6 * GIB),
                reservation(StorageTag::GraphPool, Some(own.clone()), &[1], 4 * GIB),
                reservation(StorageTag::Process, Some(own), &[1], 2 * GIB),
                reservation(StorageTag::Process, Some(scope(1)), &[1], 2 * GIB),
            ],
        );

        let unreserved =
            CapacityPlanner::unreserved(&quota, &scope(0), 1, 6 * GIB, GIB, 100 * GIB).unwrap();
        assert_eq!(unreserved, 70 * GIB - 20 * GIB - 2 * GIB - GIB);

        assert_eq!(CapacityPlanner::reserved_by(&quota, &scope(0), 1), 6 * GIB);
        assert_eq!(CapacityPlanner::reserved_by(&quota, &scope(1), 1), 2 * GIB);
        assert_eq!(CapacityPlanner::reserved_by(&quota, &scope(2), 1), 0);
        assert_eq!(CapacityPlanner::reserved_by(&quota, &scope(0), 2), 0);
    }

    #[test]
    fn a_rank_divides_no_more_than_the_device_has_free() {
        let quota = quota(70 * GIB, Vec::new());

        assert_eq!(
            CapacityPlanner::unreserved(&quota, &scope(0), 1, 0, 0, 10 * GIB).unwrap(),
            10 * GIB
        );
        assert_eq!(
            CapacityPlanner::unreserved(&quota, &scope(0), 1, 2 * GIB, 0, 10 * GIB).unwrap(),
            12 * GIB
        );
    }

    #[test]
    fn a_quota_without_a_limit_divides_nothing() {
        let mut quota = quota(70 * GIB, Vec::new());
        quota.limit = None;

        assert!(matches!(
            CapacityPlanner::unreserved(&quota, &scope(0), 1, 0, 0, GIB),
            Err(Error::State(_))
        ));
    }

    #[test]
    fn the_regions_are_taken_in_order_and_the_slot_regions_once_per_slot() {
        let rest = CapacityPlanner::remainder(
            40 * GIB,
            &[("weights", 20 * GIB), ("graph pool", 5 * GIB)],
            8,
            &[("encoder cache", 64 * MIB), ("latent buffers", 192 * MIB)],
        )
        .unwrap();

        assert_eq!(rest, 40 * GIB - 25 * GIB - 8 * 256 * MIB);
    }

    #[test]
    fn a_quota_too_small_for_a_region_is_refused_by_name_with_the_shortfall() {
        let error = CapacityPlanner::remainder(
            22 * GIB,
            &[("weights", 20 * GIB), ("graph pool", 3 * GIB)],
            0,
            &[],
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(matches!(error, Error::Unsupported(_)), "{message}");
        assert!(message.contains("graph pool"), "{message}");
        assert!(message.contains(&format!("needs {}", 3 * GIB)), "{message}");
        assert!(message.contains(&format!("{GIB} short")), "{message}");

        let error =
            CapacityPlanner::remainder(GIB, &[], 8, &[("latent buffers", 256 * MIB)]).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("latent buffers"), "{message}");
        assert!(message.contains(&format!("{GIB} short")), "{message}");
    }

    #[test]
    fn the_cache_takes_the_remainder_in_whole_units() {
        let group = HostGroup::local(1).unwrap().remove(0);

        let units = CapacityPlanner::cache_units(10 * MIB + MIB - 1, MIB, 3, None, &group).unwrap();
        assert_eq!(units, 10);

        assert_eq!(
            CapacityPlanner::cache_units(3 * MIB, MIB, 3, None, &group).unwrap(),
            3
        );
    }

    #[test]
    fn a_remainder_below_the_fewest_units_is_refused_with_the_shortfall() {
        let error = CapacityPlanner::cache_units(
            2 * MIB + 1,
            MIB,
            3,
            None,
            &HostGroup::local(1).unwrap().remove(0),
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(matches!(error, Error::Unsupported(_)), "{message}");
        assert!(message.contains("cache planes"), "{message}");
        assert!(message.contains(&format!("{} short", MIB - 1)), "{message}");
    }

    #[test]
    fn a_configured_capacity_sizes_the_cache_and_is_refused_when_it_does_not_fit() {
        let group = HostGroup::local(1).unwrap().remove(0);

        assert_eq!(
            CapacityPlanner::cache_units(100 * MIB, MIB, 3, Some(40), &group).unwrap(),
            40
        );
        assert_eq!(
            CapacityPlanner::cache_units(100 * MIB, MIB, 3, Some(1), &group).unwrap(),
            3
        );

        let error = CapacityPlanner::cache_units(100 * MIB, MIB, 3, Some(120), &group).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("120 units"), "{message}");
        assert!(
            message.contains(&format!("{} short", 20 * MIB)),
            "{message}"
        );
    }

    #[test]
    fn a_cache_without_units_or_unit_bytes_is_refused() {
        let group = HostGroup::local(1).unwrap().remove(0);

        assert!(matches!(
            CapacityPlanner::cache_units(GIB, 0, 3, None, &group),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            CapacityPlanner::cache_units(GIB, MIB, 0, None, &group),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn the_ranks_of_a_group_agree_the_smallest_count_any_of_them_holds() {
        let remainders = [40 * MIB, 25 * MIB + 7, 32 * MIB];

        let counts = group(3, |group| {
            CapacityPlanner::cache_units(remainders[group.rank()], MIB, 3, None, &group).unwrap()
        });

        assert_eq!(counts, [25, 25, 25]);
    }

    #[test]
    fn the_window_of_unresolved_calls_holds_a_producer_and_its_consumer() {
        assert_eq!(CapacityPlanner::call_window(1, 16).unwrap(), 2);
        assert_eq!(CapacityPlanner::call_window(4, 1).unwrap(), 4);
        assert_eq!(CapacityPlanner::call_window(4, 16).unwrap(), 4);

        assert!(CapacityPlanner::call_window(0, 16).is_err());
        assert!(CapacityPlanner::call_window(1, 0).is_err());
    }

    #[test]
    fn joint_feasibility_evaluates_all_state_classes_and_pd_disagg_headroom() {
        let first = scope(0);
        let quota = quota(
            70 * GIB,
            vec![
                reservation(StorageTag::Weights, None, &[1, 2], 40 * GIB),
                reservation(StorageTag::CacheSegment, Some(first), &[1], 18 * GIB),
            ],
        );

        // Immediate unreserved = 12 GiB; alone after epoch 1 drains = 30 GiB.
        // Setting aside 2 GiB for disaggregated PD transfer staging leaves 10 GiB now / 28 GiB
        // alone.
        let planner = CapacityPlanner::from_quota(&quota, &scope(0), 2, 0, 0, 30 * GIB)
            .unwrap()
            .with_pd_reserve(2 * GIB);
        assert_eq!(planner.unreserved_now(), 10 * GIB);
        assert_eq!(planner.unreserved_alone(), 28 * GIB);
        assert!(planner.holds(10 * GIB, 0));
        assert!(!planner.holds(10 * GIB + 1, 0));

        // Joint demands across attention KV, recurrent state, draft KV, and PD receiver blocks.
        let demands = [
            StateDemand {
                name: "full-attention kv",
                bytes: 8 * GIB,
            },
            StateDemand {
                name: "recurrent state",
                bytes: 3 * GIB,
            },
            StateDemand {
                name: "draft kv",
                bytes: 2 * GIB,
            },
            StateDemand {
                name: "pd receiver prealloc",
                bytes: GIB,
            },
        ];
        // Total = 14 GiB: does not fit immediately (4 GiB short), fits after reclaim/drain.
        let fit = planner.check_joint(&demands, 5 * GIB);
        assert_eq!(fit.demanded, 14 * GIB);
        assert!(!fit.fits_now);
        assert!(fit.fits_after_reclaim);
        assert_eq!(fit.remaining_now, 0);
        assert_eq!(fit.shortfall_now, 4 * GIB);
        assert_eq!(fit.shortfall_after_reclaim, 0);

        // Over-budget even after draining peer epoch + reclaimable storage.
        let huge = [StateDemand {
            name: "long context kv",
            bytes: 40 * GIB,
        }];
        let over = planner.check_joint(&huge, 5 * GIB);
        assert!(!over.fits_now);
        assert!(!over.fits_after_reclaim);
        assert_eq!(over.shortfall_after_reclaim, 7 * GIB);
    }
}
