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

/// What admits a load of storage on a device: the deployment's quota beside the device's free
/// bytes, or the device's free bytes alone, which bound storage booked outside every quota
/// (`QuotaClass::DeviceRoomOnly`, the sanitizer's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    Quota,
    Device,
}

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
        self.shortfall_after(bytes, given_back) == 0
    }

    /// The bytes of a load of `bytes` that do not fit here now: zero when it fits.
    pub(crate) fn shortfall(self, bytes: u64) -> u64 {
        self.shortfall_after(bytes, 0)
    }

    /// The bytes of a load of `bytes` admitted under `bound` that do not fit here now: past the
    /// quota or the device's free bytes ([`Self::shortfall`]), or past the device's free bytes
    /// alone for storage outside every quota.
    pub(crate) fn shortfall_under(self, bytes: u64, bound: Bound) -> u64 {
        match bound {
            Bound::Quota => self.shortfall(bytes),
            Bound::Device => bytes.saturating_sub(self.free),
        }
    }

    /// The bytes of a load of `bytes` that do not fit here once `given_back` bytes of the device
    /// leave: past what the quota leaves less its deficit, or past what the device has free.
    fn shortfall_after(self, bytes: u64, given_back: u64) -> u64 {
        let quota = self
            .quota
            .saturating_add(given_back)
            .saturating_sub(self.quota_deficit);
        let free = self.free.saturating_add(given_back);
        bytes.saturating_sub(quota.min(free))
    }
}

/// Live driver-owned process bytes belonging to an older co-resident epoch sharing this OS process
/// on the same GPU.
///
/// When two epochs coexist inside one resident `hlse engine` OS process, `DeviceAccounting` moves
/// ownership of `StorageTag::Process` to the newer epoch so the shared OS process is never
/// double-counted in the GPU quota. Consequently `CapacityPlanner::held_elsewhere` does not see the
/// retiring predecessor's driver footprint; supplying the exact bytes snapshotted at handoff lets
/// `alone` sizing exclude what returns when the predecessor retires while `now` sizing continues to
/// count the full live process. The predecessor's private storage needs no snapshot: it stays
/// booked under the predecessor's own epoch, which `held_elsewhere` counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CoResidentPredecessor {
    /// Retiring predecessor's driver-owned process bytes above the shared CUDA primary context.
    pub(crate) process: u64,
}

/// Live driver-owned process bytes and the epoch's own private VMM bytes on one GPU, together with
/// any co-resident retiring predecessor driver bytes snapshotted at epoch handoff.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProcessFootprint {
    /// Whole-process driver-owned bytes (`CapacityPlanner::process_bytes`).
    pub(crate) process: u64,
    /// The private VMM bytes booked under the epoch (`platform::private::reserved_bytes` in the
    /// epoch's serving private scope).
    pub(crate) private: u64,
    /// Retiring same-process predecessor bytes excluded from `alone` sizing.
    pub(crate) predecessor: CoResidentPredecessor,
}

impl ProcessFootprint {
    /// Total live process + private bytes currently occupying the GPU (`now`).
    const fn now_bytes(self) -> u64 {
        self.process.saturating_add(self.private)
    }

    /// Retiring same-process predecessor driver bytes clamped to live usage so `alone` never
    /// underflows.
    const fn predecessor_released(self) -> u64 {
        if self.predecessor.process < self.process {
            self.predecessor.process
        } else {
            self.process
        }
    }

    /// Process + private bytes remaining once co-resident older epochs in this PID retire (`alone`).
    const fn alone_bytes(self) -> u64 {
        self.process
            .saturating_sub(self.predecessor_released())
            .saturating_add(self.private)
    }
}

/// Device capacity planner unifying startup quota division and runtime room checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityPlanner {
    unreserved_now: u64,
    unreserved_alone: u64,
}

impl CapacityPlanner {
    /// Builds a planner from the Storage Server's `quota` for `(scope, epoch)` alongside `kept`
    /// predecessor exclusive bytes, this OS process's measured `local` footprint (including any
    /// same-process co-resident predecessor bytes that return when older epochs in this PID
    /// retire), and the device's `free` bytes.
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
        local: ProcessFootprint,
        free: u64,
    ) -> Result<Self> {
        let pred_released = local.predecessor_released();

        let elsewhere = Self::held_elsewhere(quota, epoch);
        let unreserved_now = Self::unreserved(quota, scope, epoch, kept, local.now_bytes(), free)?;
        let unreserved_alone = Self::unreserved(
            quota,
            scope,
            epoch,
            kept.saturating_add(elsewhere),
            local.alone_bytes(),
            free.saturating_add(pred_released),
        )?;

        Ok(Self {
            unreserved_now,
            unreserved_alone,
        })
    }

    /// Bytes available to divide immediately.
    pub const fn unreserved_now(&self) -> u64 {
        self.unreserved_now
    }

    /// Bytes available to divide once peer epochs on this GPU drain.
    pub const fn unreserved_alone(&self) -> u64 {
        self.unreserved_alone
    }

    /// `bytes` as a non-empty device pool maps them: multiples of the allocation granularity
    /// `granularity`, and at least one granularity, since a mapping of no bytes still takes one
    /// allocation granularity.
    pub(crate) fn allocation_bytes(bytes: u64, granularity: u64) -> u64 {
        bytes.max(1).next_multiple_of(granularity.max(1))
    }

    /// The device bytes live serving holds on `device` beside its VMM pools, its private VMM
    /// allocations, and the storages the Storage Server retains: its CUDA context, its loaded
    /// modules, its instantiated CUDA graphs, and its NCCL communicators.
    ///
    /// The figure is NVML's usage of the process less every `cuMemCreate` physical allocation the
    /// process holds (`platform::created_bytes`, including Storage Server segments, slab pools,
    /// device allocations, and every rank's `VirtualPool`/`GraphPool`), the live physical pages
    /// booked in the private VMM ledger (`platform::private::nvml_counted_bytes`), and the driver
    /// bytes a colocated sanitizer settled in its isolated scope, which it books under
    /// `StorageTag::Sanitizer` outside the quota (`platform::private::serving_driver_bytes`). The
    /// figure is serving's whole on the device, however many ranks it holds there.
    ///
    /// The caller measures after everything the process maps outside its pools exists, and waits
    /// for its streams first, so the figure counts the work it issued.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when NVML attributes no usage on the device to this process, as
    /// inside a PID namespace NVML does not report; the driver's error otherwise.
    pub(crate) fn process_bytes(nvml: &Nvml, device: DeviceId) -> Result<u64> {
        let process = nvml.process_storage(device).map_err(|error| match error {
            platform::Error::ProcessNotFound { .. } => Error::Unsupported(format!(
                "NVML reports no device storage for this process on {device}"
            )),
            error => Error::Cuda(error),
        })?;

        Ok(platform::private::serving_driver_bytes(device, process))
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

        let planner = CapacityPlanner::from_quota(
            &quota,
            &scope(0),
            2,
            0,
            ProcessFootprint {
                process: GIB,
                ..Default::default()
            },
            16 * GIB,
        )
        .unwrap();
        assert_eq!(
            planner.unreserved_now(),
            70 * GIB - (20 + 35 + 1) * GIB - GIB
        );
        assert_eq!(planner.unreserved_alone(), 70 * GIB - (20 + 1) * GIB - GIB);
        assert_eq!(Room::of(&quota, 16 * GIB, 2).elsewhere, elsewhere);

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
    fn planner_from_quota_computes_immediate_and_alone_budgets() {
        let first = scope(0);
        let quota = quota(
            70 * GIB,
            vec![
                reservation(StorageTag::Weights, None, &[1, 2], 40 * GIB),
                reservation(StorageTag::CacheSegment, Some(first), &[1], 18 * GIB),
            ],
        );

        let planner = CapacityPlanner::from_quota(
            &quota,
            &scope(0),
            2,
            0,
            ProcessFootprint::default(),
            30 * GIB,
        )
        .unwrap();
        assert_eq!(planner.unreserved_now(), 12 * GIB);
        assert_eq!(planner.unreserved_alone(), 30 * GIB);
        let room = Room::of(&quota, 30 * GIB, 2);
        assert!(room.holds(12 * GIB, 0));
        assert!(!room.holds(12 * GIB + 1, 0));

        // Storage outside every quota (the sanitizer's) is bounded by the device's free bytes
        // alone: past the quota's 12 GiB it still fits the 30 GiB free, and lacks only what
        // goes past them.
        assert_eq!(room.shortfall_under(20 * GIB, Bound::Quota), 8 * GIB);
        assert_eq!(room.shortfall_under(20 * GIB, Bound::Device), 0);
        assert_eq!(room.shortfall_under(31 * GIB, Bound::Device), GIB);
    }

    #[test]
    fn co_resident_same_pid_epoch_excludes_retiring_predecessor_from_alone_but_keeps_now() {
        // Reproduces the `test_replicas_over_two_hosts` shared-PID overlap:
        // - Epoch 1 holds 100 GiB KV segments, 240 MiB GraphPool and its own Private (1.62 GiB)
        //   in the quota, while its Process (2.35 GiB = 520 MiB primary context + 1.83 GiB Epoch 1
        //   driver state) was transferred to Epoch 2 by `DeviceAccounting`.
        // - Epoch 2 adds its own NCCL/module process (+1.04 GiB -> 3.39 GiB total) and its own
        //   private (0.49 GiB) before sizing its virtual KV arena.
        let limit = 138 * GIB;
        let weights = 30 * GIB;
        let kv1 = 100 * GIB;
        let gp1 = 240 * MIB;
        let base_ctx = 520 * MIB;
        let e1_proc = 1830 * MIB;
        let e1_priv = 1620 * MIB;
        let e2_proc = 1040 * MIB;
        let e2_priv = 490 * MIB;

        let live_proc = base_ctx + e1_proc + e2_proc;
        let s1 = scope(0);
        let s2 = scope(0);
        let quota = quota(
            limit,
            vec![
                reservation(StorageTag::Weights, None, &[1, 2], weights),
                reservation(StorageTag::CacheSegment, Some(s1.clone()), &[1], kv1),
                reservation(StorageTag::GraphPool, Some(s1.clone()), &[1], gp1),
                reservation(StorageTag::Private, Some(s1), &[1], e1_priv),
                reservation(StorageTag::Process, Some(s2.clone()), &[2], live_proc),
                reservation(StorageTag::Private, Some(s2.clone()), &[2], e2_priv),
            ],
        );

        let pred = CoResidentPredecessor { process: e1_proc };
        let free_now = 60 * GIB;
        let planner = CapacityPlanner::from_quota(
            &quota,
            &s2,
            2,
            0,
            ProcessFootprint {
                process: live_proc,
                private: e2_priv,
                predecessor: pred,
            },
            free_now,
        )
        .unwrap();

        // Immediate `now` budget remains strictly conservative while Epoch 1 is still resident.
        let expected_now = limit - weights - kv1 - gp1 - e1_priv - live_proc - e2_priv;
        assert_eq!(planner.unreserved_now(), expected_now);

        // Post-drain `alone` budget excludes Epoch 1's KV, GraphPool, Process, AND Private,
        // retaining only shared weights, shared CUDA primary context, and Epoch 2's own bytes.
        let expected_alone = limit - weights - (base_ctx + e2_proc) - e2_priv;
        assert_eq!(planner.unreserved_alone(), expected_alone);

        // When physical HBM `free` is tighter than quota, `alone` credits Epoch 1's returning
        // `held_elsewhere + pred.process` back into `free`, and clamps an oversized predecessor
        // figure cleanly without underflow.
        let tight_free = 2 * GIB;
        let tight = CapacityPlanner::from_quota(
            &quota,
            &s2,
            2,
            0,
            ProcessFootprint {
                process: live_proc,
                private: e2_priv,
                predecessor: CoResidentPredecessor {
                    process: live_proc + GIB,
                },
            },
            tight_free,
        )
        .unwrap();
        assert_eq!(tight.unreserved_now(), expected_now.min(tight_free));
        assert_eq!(
            tight.unreserved_alone(),
            (limit - weights - e2_priv).min(tight_free + kv1 + gp1 + e1_priv + live_proc)
        );
    }
}
