//! A rank's device memory: its arena's layout and capacity, and the division of the GPU's quota
//! among its storages.
//!
//! A rank divides what its GPU's quota leaves it once its weights are mapped, from figures that
//! are stated or measured by then (`crate::storage::capacity::CapacityPlanner`): the process's own bytes, the
//! graph regions the runners' profile runs state, the expert transport of a union member, on a
//! rank that encodes images its runner's content staging, and the storages its request slots and
//! its arena's tables and step pages take, within its own share of the GPU (its worker group's
//! `mem_fraction_static`). The request slots are the deployment's running requests, or as many
//! as the share holds beside the rest and the arena's fewest units when fewer fit
//! (`CapacityPlanner::request_slots`).
//!
//! The arena takes `kv_cache_config.arena_bytes`, or what remains when it is unset, in whole
//! units agreed over the rank's host group. A unit is one allocation of the device's granularity
//! ([`ModelRunner::segment_granularity`]), each the arena's segment: the memory of the buffer
//! pool's region is the segments the ranks map or create once the session is open. A unit costs
//! its bytes and the per-page state of its pages (`CacheLayout::per_page_bytes`). Every page of
//! every context a request keeps lies in the arena, a running request's recurrent state among
//! them: the division counts one state of every request slot beside the arena's fewest units.
//!
//! The region is numbered for what the quota holds as if the rank's epoch served the GPU alone,
//! and the division counts the process as it is before the warm-up, whose instantiated graphs and
//! library state the warm process adds (the architecture documentation, "The process a
//! division counts"). The start creates, before the warm-up, the whole segments of that numbering
//! the quota holds free now ([`first_units`]): the step reads its arena from storage mapped before
//! the warm-up. Once warm, the rank gives back the tail segments that no longer fit beside its
//! warm process, reserves it, and an epoch beside a draining predecessor of another layout grows
//! into that epoch's memory by `Grow` as it drains.

use std::sync::Arc;

use crate::parallel::HostGroup;
use crate::runner::step::{self, StepConfig};
use crate::storage::allocation::Storage;
use crate::storage::capacity::{CapacityPlanner, ProcessFootprint};
use crate::storage::client::{StorageClient, quota_limit};
use crate::storage::context::ContextLayout;
use crate::storage::pool::segments::{self, PlaneSegment};
use crate::storage::pool::{CacheLayout, KvCacheConfig, StepCounts};
use anyhow::{Context as _, Result, bail};
use platform::DeviceId;
use proto::config::{WorkerGroupConfig, WriteProtection};
use storage::runtime::Segments;

use super::model::ModelRunner;
use platform::Background;

/// What a profile run states of a rank's runner, which the division sizes the rank's pools by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Peaks {
    /// The runner's region of the graph pool: its input tensors and its forwards' peak
    /// (`Graphs::peak`), at least `widest`; for a media runner, one call's activations and its
    /// captured state, the region every request slot's `buffers` are added to. A served text
    /// rank's load replaces the profiled peaks of its captured buckets by what their planning
    /// walks reached (`Profiles::plan_peaks`) before the division sizes the pool by it.
    pub(crate) graph: u64,
    /// The region the profiled forwards of the widest buckets the deployment's options allow
    /// take, when the runner's own buckets are not those (`model::ModelRunner::widest`): the
    /// least `graph` holds, so a generation of other buckets within those options computes in
    /// the region it serves in. Zero when the runner's buckets are the widest, and for a media
    /// runner.
    pub(crate) widest: u64,
    /// The bytes of host values one replay copies (`Graphs::input_peak`); for a media runner,
    /// the host values one call copies to the device.
    pub(crate) inputs: u64,
    /// The bytes one request slot's buffers take, at the start of a media runner's region
    /// (`crate::runner::media`): every slot's lie before the region its calls compute in. They
    /// are not in `graph`: the division counts them per slot ([`ModelRunner::slot_storage`]) and
    /// the region is made for the slots it chose (`super::media::media_region`). Zero for a
    /// runner of no media call.
    pub(crate) buffers: u64,
    /// The bytes of a media runner's captured state (`crate::runner::media::Captures`), which
    /// lies before every slot's buffers. Zero for a runner of no media call.
    pub(crate) state: u64,
}

impl ModelRunner {
    /// Request slots the rank's runner and cache hold: the deployment's running requests, or the
    /// fewer the division of the rank's share of its GPU decided ([`ModelRunner::with_slots`]).
    pub(crate) fn slots(&self) -> u32 {
        self.slots
    }

    /// Tokens one page of a causal language model's paged cache holds: the deployment's KV block
    /// size (`proto::config::KvCacheConfig::block_tokens`). The model reads it from the cache it is
    /// passed (`weights::KvGroup::page_size`), and a block of the buffer pool's KV classes is one page.
    pub(crate) fn page_tokens(&self) -> u32 {
        self.engine_config().kv_cache.block_tokens()
    }

    /// The other devices of this process that address the storage the rank maps on `device`
    /// (its KV cache, its graph pools, its product buffer): among the CUDA
    /// devices the process serves (`EngineArgs::devices`), those that can access `device`'s
    /// storage (`Storage::peers`). A device the process can see but does not serve is granted
    /// nothing.
    ///
    /// # Errors
    ///
    /// When the driver cannot tell a device's peer access.
    pub(crate) fn peers(&self, device: DeviceId) -> Result<Vec<DeviceId>> {
        let served: Vec<DeviceId> = self
            .launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok())
            .map(DeviceId)
            .collect();

        Storage::peers(device, &served).context("reading which served devices reach the rank's")
    }

    /// Other devices served by this process that may copy KV cache pages directly from or into
    /// `device` during in-process layout switches (`tp4 <-> dp4 / dep4 / tep4`), matching the
    /// peer-access set the Transfer Server grants on retained device allocations.
    ///
    /// Unions this rank's `launch.devices` with all devices hosted by the resident `runtime` so
    /// single-GPU data-parallel replicas (`dp4`, where each replica's `launch.devices` names only
    /// its own GPU) still grant peer VMM access to sibling GPUs in the same resident process.
    /// Granting all served peer GPUs in the same `cuMemSetAccess` call lets
    /// [`platform::runtime::CopyEngine`] submit cross-GPU `LocalCopy` spans through batched SM
    /// copy kernels rather than falling back to serial unbatched `cuMemcpyPeerAsync` loops.
    pub(crate) fn kv_peers(
        &self,
        device: DeviceId,
        runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    ) -> Result<Vec<DeviceId>> {
        let mut served: Vec<DeviceId> = self
            .launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok())
            .map(DeviceId)
            .collect();
        if let Some(runtime) = runtime {
            for &dev in runtime.devices() {
                if !served.contains(&dev) {
                    served.push(dev);
                }
            }
        }
        Storage::peers(device, &served).context("reading which served devices reach the rank's")
    }

    /// The bytes of each allocation of the rank's cache planes on `device`, matching the resident
    /// runtime's configured slab size (`SlabPool::slab_bytes(device)`) or the device's hardware
    /// VMM allocation granularity when no resident runtime is installed.
    ///
    /// A segment (`storage::pool::segments`) is the fewest units whose part of each column fills
    /// one such slab, so every KV plane segment matches a pooled physical slab 1:1 with zero
    /// `cuMemCreate` / `cuMemRelease` on epoch handoff.
    ///
    /// # Errors
    ///
    /// When the driver cannot state the device's VMM allocation granularity.
    pub(crate) fn segment_granularity(
        &self,
        background: &Background,
        device: DeviceId,
        runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    ) -> Result<u64> {
        if let Some(runtime) = runtime
            && let Ok(bytes) = runtime.slab_pool().slab_bytes(background, device)
        {
            return Ok(bytes as u64);
        }
        granularity(background, device)
    }

    /// The layout of the rank's arena for `model` (step 5): the pages of every context the model
    /// declares, in blocks of the deployment's block size, a field kept at every position stored
    /// in the deployment's cache element type (`crate::storage::pool::layout`).
    ///
    /// # Errors
    ///
    /// A layout the model's declarations cannot state, a cache element type the model's
    /// activations have none of or a context's own encoding cannot be stored in
    /// ([`stored_types`]), or a first appended context that depends on the input after its
    /// positions: its blocks' keys are those every other context's chain follows.
    pub(crate) fn cache_layout(&self, model: &crate::package::PackageModel) -> Result<CacheLayout> {
        let contexts = model.contexts();
        let kv = &self.engine_config().kv_cache;
        let stored = stored_types(&contexts, model.dtype(), kv)?;

        if let Some(first) = contexts.iter().find(|context| context.is_paged())
            && first.after > 0
        {
            bail!(
                "the model's context `{}` of every layer's keys and values depends on the input \
                 after its positions",
                first.name
            );
        }
        CacheLayout::new(
            &contexts,
            block_positions(&contexts, self.page_tokens()),
            stored,
        )
        .context("laying the model's contexts out in the arena")
    }

    /// The arena of `layout` with `units` units of `unit_bytes`, made of `segments` on a device
    /// (`None` for an arena that does not split), with the step pages `step`: the rank's request
    /// slots, and rows of the blocks a request of the model's length holds (step 6).
    pub(crate) fn cache_config(
        &self,
        layout: Arc<CacheLayout>,
        (units, unit_bytes): (u32, u64),
        segments: Option<Vec<PlaneSegment>>,
        step: StepCounts,
    ) -> KvCacheConfig {
        let width = self
            .engine_config()
            .model
            .max_model_len
            .div_ceil(layout.positions.max(1));
        let kv = &self.engine_config().kv_cache;
        let write_protection = arena_write_protection(&layout, kv.write_protection);
        KvCacheConfig {
            layout,
            units,
            unit_bytes,
            slots: self.slots(),
            width,
            segments,
            step,
            queue_depth: self.queue_depth().unwrap_or(2),
            write_protection,
        }
    }

    /// The bytes the graph pool of `device` maps for runners of `peaks` (step 13): each runner's
    /// region, in the whole extents the device's pools map.
    ///
    /// # Errors
    ///
    /// When the device states no pool granularity.
    pub(crate) fn pools(&self, device: DeviceId, peaks: &[Peaks]) -> Result<u64> {
        let granularity = pool_granularity(device)?;
        let regions: Vec<u64> = peaks.iter().map(|peaks| peaks.graph).collect();

        Ok(CapacityPlanner::pool_bytes(granularity, &regions))
    }

    /// The device bytes the storages of `slots` request slots take on this rank, serving `model`
    /// over an arena of `layout` in units of `unit` bytes, as a runner of that many slots states
    /// them (steps 6-7): each slot's state and the outputs a speculating runner keeps
    /// (`step::ModelRunner::slot_bytes`, `step::ModelRunner::kept_bytes`), and the arena's tables, step pages
    /// and the rest it keeps beside its region (`KvCacheConfig::fixed_bytes`). The state a slot's
    /// request holds in the arena is not in it ([`Self::divide_unreserved`]).
    ///
    /// # Errors
    ///
    /// A runner config the model refuses.
    pub(crate) fn slot_storage(
        &self,
        model: &crate::package::PackageModel,
        (layout, unit): (&Arc<CacheLayout>, u64),
        slots: u32,
    ) -> Result<u64> {
        let runner = self.with_slots(slots);
        // A media runner keeps no slot state of its own: a slot's request holds its buffers at
        // the start of the media region, before what its calls compute in, so every slot adds
        // them to the region the graph pool makes (`super::media::media_region`).
        if !super::model::computes_tokens(model) {
            let fixed = runner
                .cache_config(
                    Arc::clone(layout),
                    (fewest_units(layout, unit), unit),
                    None,
                    StepCounts::default(),
                )
                .fixed_bytes();
            return Ok(fixed.saturating_add(u64::from(slots).saturating_mul(self.request_buffers)));
        }
        let config = runner.token_config(model);
        let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());

        let state = step::ModelRunner::slot_bytes(&config, model)?;
        let fixed = runner
            .cache_config(
                Arc::clone(layout),
                (fewest_units(layout, unit), unit),
                None,
                step,
            )
            .fixed_bytes();
        Ok(state + fixed)
    }

    /// The request slots and the units of the cache planes on `device` (steps 11-12 and 14-15)
    /// with the units of them the rank's start creates: `(slots, (units, first))`. The division
    /// takes the quota of `device` that `client`, the rank's Storage Server client, states.
    ///
    /// `regions` are the `(name, bytes)` of the rank's regions that do not grow with the request
    /// slots, made at its start: its graph pool ([`Self::pools`]) and, on a rank that encodes
    /// images, its runner's content staging, and the expert transport of a union member
    /// ([`ModelRunner::transport_bytes`]).
    ///
    /// The request slots are the deployment's running requests, or as many as what the GPU's
    /// quota holds now leaves once the weights are mapped and those regions and the cache's
    /// fewest units are taken out, when fewer fit ([`CapacityPlanner::request_slots`]), each slot's
    /// storages as [`Self::slot_storage`] states them and, for a model that keeps a recurrent
    /// state, its state blocks in the pool ([`slot_states`]); agreed over `host` as
    /// the fewest any of its ranks holds, since the ranks of a group serve the same requests. The
    /// pool's fewest units hold every slot's state blocks beside the cache's.
    ///
    /// The units are the region's numbering: what the GPU's quota leaves once the weights are
    /// mapped as if the epoch served the GPU alone, less those regions and the storages of the
    /// agreed slots, agreed over `host` as the smallest count of its ranks, and rounded down to
    /// whole segments of multiples of the allocation granularity. The first units are the segments the start creates
    /// before the warm-up: every whole segment of the numbering the quota holds free now, beside
    /// the process measured before the warm-up ([`first_units`]), agreed over `host` alike; a
    /// stated capacity is created whole when the quota holds it now. Once warm, the rank gives
    /// back the tail segments its quota no longer holds beside its warm process, and an epoch that
    /// starts beside the epoch it succeeds gains what that epoch holds by `Grow` as it drains.
    ///
    /// # Errors
    ///
    /// The Storage Server's or the driver's refusal, a share that holds no request slot (naming
    /// the bytes one needs), the region the quota cannot hold now, or a cache too small for one
    /// segment of multiples of the allocation granularity: the memory of a device KV region is the segments its ranks
    /// create, and planes that do not split are none.
    pub(crate) fn divide(
        &self,
        background: &Background,
        (client, device): (&StorageClient, DeviceId),
        host: &HostGroup,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
    ) -> Result<(u32, (u32, u32))> {
        let granularity =
            self.segment_granularity(background, device, client.runtime().map(|r| r.as_ref()))?;
        let (share, _) = self.fractions()?;
        let (_, alone) = unreserved(client, device, share)?;

        self.divide_unreserved(alone, granularity, host, model, layout, regions)
    }

    /// The units of `unit` bytes the deployment's stated arena holds
    /// (`kv_cache_config.arena_bytes`); `None` when it states none, and the arena takes what
    /// remains.
    pub(crate) fn arena_capacity(&self, unit: u64) -> Option<u32> {
        let bytes = self.engine_config().kv_cache.arena_bytes?.get();
        Some(u32::try_from(bytes / unit.max(1)).unwrap_or(u32::MAX))
    }

    /// [`Self::divide`] over the bytes the GPU's quota leaves the rank, `(now, alone)` as
    /// [`unreserved`] states them, for a device of multiples of the allocation granularity `granularity`:
    /// the fixed `regions` (the graph pool, the expert transport, and on a rank that
    /// encodes images its encoder outputs and image features) are taken out, then the request
    /// slots', and the cache's planes take the rest.
    ///
    /// # Errors
    ///
    /// As [`Self::divide`], but for the measurements.
    pub(crate) fn divide_unreserved(
        &self,
        alone: u64,
        granularity: u64,
        host: &HostGroup,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
    ) -> Result<(u32, (u32, u32))> {
        // The division sizes request slots, arena numbering, and initial fewest segments against
        // `alone` (the epoch's own GPU quota once any predecessor reclaims or drains). On a cold
        // start `now == alone`; on a same-GPU epoch switch where a predecessor fills the quota,
        // sizing from `alone` lets startup reach `Allocate`, where the Storage Server's reclaim
        // queue coordinates temporary host offload and tail withdrawal from the predecessor.
        let (unit, cost) = arena_unit(
            layout,
            granularity,
            self.engine_config().kv_cache.write_protection,
        );
        let least = fewest_units(layout, unit);
        let left_alone = CapacityPlanner::remainder(
            alone,
            regions,
            u64::from(least),
            &[("arena's fewest units", cost)],
        )?;
        // A slot of a model that keeps a recurrent or overwritten state costs the whole arena
        // units required beyond `least` (matching `CapacityPlanner::cache_units` below, including
        // per-page metadata inside `cost` and overwritten-only `slot_states` slab-cell overhead)
        // beside its fixed startup storages.
        let slots = CapacityPlanner::request_slots(self.slots(), left_alone, |slots| {
            let (_, _, required) = arena_required_units(layout, unit, least, slots);
            let extra_arena = required
                .saturating_sub(u64::from(least))
                .saturating_mul(cost);
            Ok::<u64, anyhow::Error>(
                self.slot_storage(model, (layout, unit), slots)?
                    .saturating_add(extra_arena),
            )
        })?;
        let slots = host
            .all_reduce_min(&[i64::from(slots)])
            .context("agreeing the request slots of the ranks")?[0];
        let slots = u32::try_from(slots).context("a negative count of request slots was agreed")?;

        let storage = self.slot_storage(model, (layout, unit), slots)?;
        let regions: Vec<(&str, u64)> = regions
            .iter()
            .copied()
            .chain([("request slots", storage)])
            .collect();
        let whole = CapacityPlanner::remainder(alone, &regions, 0, &[])?;

        // The arena holds the fewest units and every slot's state; a stated arena is its units.
        let (states, auto_capacity, _) = arena_required_units(layout, unit, least, slots);
        let capacity = self.arena_capacity(unit).or(auto_capacity);
        let units = CapacityPlanner::cache_units(
            whole,
            cost,
            u64::from(least).saturating_add(states),
            capacity.map(u64::from),
            host,
        )?;

        // Whole segments: what a start, a grow and a wake create and a release gives back.
        let units = segments::segmented_units(units, unit, granularity);
        if segments::segment_layout(units, unit, granularity).is_none() {
            bail!(
                "an arena of {units} units of {unit} bytes holds no segment of whole multiples of \
                 the {granularity}-byte allocation granularity, and a device region's memory is \
                 the segments its ranks create"
            );
        }

        // Every rank of a region creates the same segments of it before its warm-up: the fewest
        // whole segments that hold the cache's fewest units and every slot's state. Same-layout
        // epoch switches map their predecessor's existing segment table without creating any new
        // segments; cross-layout switches create `first` segments through the reclaim queue. The
        // warm-up and graph instantiation grow the process in the quota the cache has not taken,
        // and the rest of the cache is created once the graphs are instantiated
        // (`epoch::create_fitting`).
        let fewest = fewest_segments(
            units,
            u64::from(least).saturating_add(states),
            unit,
            granularity,
        );
        let first = first_units(units, (unit, cost), granularity, whole).min(fewest);
        let agreed = host
            .all_reduce_min(&[i64::from(first)])
            .context("agreeing the units the ranks create at their start")?;
        let first = u32::try_from(agreed[0]).context("a negative count of units was agreed")?;
        Ok((slots, (units, first)))
    }

    /// This rank's share of its GPU's storage, and the fraction of the GPU its epoch's quota of
    /// the GPU is limited to (`WorkerGroupConfig::fraction`, `WorkerGroupConfig::device_fraction`):
    /// its worker group's `mem_fraction_static`, or the deployment's, and the shares of every
    /// rank the deployment places on the GPU.
    ///
    /// # Errors
    ///
    /// A rank the deployment's worker groups do not place.
    pub(crate) fn fractions(&self) -> Result<(f64, f64)> {
        let config = self.engine_config();
        let groups = &config.parallel.worker_groups;
        let rank = self.rank();
        let (group, position) = WorkerGroupConfig::member_rank(groups, rank as usize)
            .with_context(|| format!("the deployment's worker groups place no rank {rank}"))?;
        let group = &groups[group];

        let deployment = config.mem_fraction_static;
        let device = WorkerGroupConfig::device_fraction(groups, &group.ranks[position], deployment);
        Ok((group.fraction(deployment), device.min(1.0)))
    }
}

/// Exact automatic cache-arena unit requirement for `slots` concurrent requests under `layout`,
/// shared by `divide_unreserved`'s `request_slots` pricing and `CapacityPlanner::cache_units`:
/// returns `(state_units, auto_capacity, required_units)` where `required_units` is at least
/// `least + state_units` and, for overwritten-only layouts, at least [`slot_states`].
fn arena_required_units(
    layout: &CacheLayout,
    unit: u64,
    least: u32,
    slots: u32,
) -> (u64, Option<u32>, u64) {
    let states = u64::from(slots)
        .saturating_mul(layout.state_bytes())
        .div_ceil(unit.max(1));
    let floor = u64::from(least).saturating_add(states);
    let capacity = slot_states(
        layout,
        unit,
        least,
        u32::try_from(states).unwrap_or(u32::MAX),
        slots,
    );
    let required = capacity.map_or(floor, |units| u64::from(units).max(floor));
    (states, capacity, required)
}

/// The units an arena of `layout` holds when no capacity is stated: for an arena of no appended
/// class, at least its fewest units `least` plus its request slots' live states `states`, and
/// enough whole slab cells across every distinct overwritten page size to hold `slots + 1`
/// concurrent requests (covering active slots plus a draining/incoming handoff overlap while the
/// predecessor's asynchronous `Detach` completes); an arena of keys and values takes what remains
/// of the rank's share (`None`).
///
/// Uses [`hlse::allocator::slab::index::cell_of`] directly so startup sizing matches the runtime
/// slab allocator's exact cell size at every physical granularity (including coarse 256 MiB
/// VMM segments where `granularity > largest_page`).
///
/// Every page of an appended context a request may still hit as a cached prefix is worth the
/// memory it takes, so such an arena grows into the rest. An arena of overwritten classes alone
/// holds a live state a slot and nothing a later request reuses: a media request maps no snapshot
/// (`crate::scheduler::media`), and the rest of its memory is its buffers in the rank's media
/// region (`super::media`).
fn slot_states(
    layout: &CacheLayout,
    unit: u64,
    least: u32,
    states: u32,
    slots: u32,
) -> Option<u32> {
    if layout.appended().next().is_some() {
        return None;
    }

    let baseline = least.saturating_add(states);
    // Group overwritten contexts by aligned slot size because the slab allocator dedicates
    // whole cells to one slot size at a time: summing raw `state_bytes` across heterogeneous
    // sizes (e.g. a 41.4 MB video latent and a 154 KB audio latent) under-allocates cells.
    let mut pages = Vec::new();
    let mut counts_by_size = std::collections::BTreeMap::<u64, u64>::new();
    for (_, overwritten) in layout.overwritten() {
        if overwritten.bytes == 0 {
            continue;
        }
        let align = overwritten.align.max(1);
        let size = overwritten.bytes.div_ceil(align).saturating_mul(align);
        pages.push((overwritten.bytes, align));
        *counts_by_size.entry(size).or_default() += 1;
    }
    if counts_by_size.is_empty() {
        return Some(baseline);
    }

    let cell = hlse::allocator::slab::index::cell_of(&pages, unit, 0).max(1);
    let concurrent = u64::from(slots).saturating_add(1);
    let total_cells: u64 = counts_by_size
        .iter()
        .map(|(&size, &per_request)| {
            let needed_slots = concurrent.saturating_mul(per_request);
            let slots_per_cell = (cell / size).max(1);
            needed_slots.div_ceil(slots_per_cell)
        })
        .sum();
    let slab_units =
        u32::try_from(total_cells.saturating_mul(cell).div_ceil(unit.max(1))).unwrap_or(u32::MAX);
    Some(baseline.max(slab_units))
}

/// The effective write-protection mode for an arena of `layout`: an arena of overwritten classes
/// alone (such as a media model's latent state) publishes no shared read-only prefix blocks and is
/// sized tightly to live per-slot state ([`slot_states`]), so it stays a single writable arena
/// even when the deployment configures `WriteProtection::Always`.
pub(crate) fn arena_write_protection(
    layout: &CacheLayout,
    configured: proto::config::WriteProtection,
) -> proto::config::WriteProtection {
    if layout.appended().next().is_some() {
        configured
    } else {
        proto::config::WriteProtection::Off
    }
}

/// The bytes of one unit of an arena of `layout` on a device of `granularity`-byte segments, and
/// what a unit costs: its bytes and the per-page state of its pages. Under
/// [`WriteProtection::Always`], the dual arena reserves both an immutable and a mutable virtual
/// region of `units * unit` bytes (plus the guard page accounted in [`KvCacheConfig::fixed_bytes`]),
/// so each unit adds two regions' worth of per-page metadata.
pub(crate) fn arena_unit(
    layout: &CacheLayout,
    granularity: u64,
    write_protection: WriteProtection,
) -> (u64, u64) {
    let unit = granularity.max(1);
    let per_page_regions = match arena_write_protection(layout, write_protection) {
        WriteProtection::Always => 2,
        WriteProtection::Off => 1,
    };
    (unit, unit + per_page_regions * layout.per_page_bytes(unit))
}

/// The bytes of the initial segments needed at startup for an arena of `units` units of `unit`
/// bytes to cover `start_units` (one block of every appended context and one running request's
/// state): at least one segment, and enough whole segments to hold `start_units`, capped at the
/// arena's segment count.
#[cfg(test)]
fn startup_segment_bytes(units: u32, start_units: u32, unit: u64, granularity: u64) -> u64 {
    segments::segment_layout(units, unit, granularity).map_or(0, |(count, per_segment)| {
        let needed = start_units
            .div_ceil(per_segment.max(1))
            .clamp(1, count.max(1));
        u64::from(needed)
            .saturating_mul(u64::from(per_segment))
            .saturating_mul(unit)
    })
}

/// The units of the fewest whole segments of an arena of `units` units of `unit` bytes, split into
/// segments of whole `granularity`-byte multiples of the allocation granularity, that hold
/// `needed` units: what a start creates before its warm-up. Zero when the arena does not split.
fn fewest_segments(units: u32, needed: u64, unit: u64, granularity: u64) -> u32 {
    let Some((count, per_segment)) = segments::segment_layout(units, unit, granularity) else {
        return 0;
    };
    let segments = needed
        .div_ceil(u64::from(per_segment).max(1))
        .clamp(1, u64::from(count.max(1)));
    u32::try_from(segments)
        .unwrap_or(u32::MAX)
        .saturating_mul(per_segment)
}

/// The units of an arena of `units` units of `unit` bytes costing `cost` each, split into
/// segments of whole `granularity`-byte multiples of the allocation granularity, that `remainder`
/// bytes hold now: the per-page state is made for every unit at once, and of the region's
/// memory the segments from the first on, as many whole ones as the rest holds. Zero when the
/// per-page state does not fit, or the arena does not split.
pub(crate) fn first_units(
    units: u32,
    (unit, cost): (u64, u64),
    granularity: u64,
    remainder: u64,
) -> u32 {
    let Some((count, per_segment)) = segments::segment_layout(units, unit, granularity) else {
        return 0;
    };

    let unsplit = u64::from(units) * cost.saturating_sub(unit);
    let segment = (u64::from(per_segment) * unit).max(1);

    let fitting = remainder
        .checked_sub(unsplit)
        .map_or(0, |left| left / segment);
    u32::try_from(fitting).unwrap_or(u32::MAX).min(count) * per_segment
}

/// The bytes of `device`'s quota a starting rank of `client`'s scope may divide (steps 11-12),
/// `(now, alone)`: what the GPU's quota leaves once the process's own bytes, the epoch's
/// reservations and what the scope keeps are taken out; and the same as if the rank's epoch
/// served the GPU alone, the storages other epochs of the deployment hold apart from it being
/// given back (`CapacityPlanner::held_elsewhere`). Both are at most the rank's own `share` of the GPU
/// less the storages its scope holds there.
///
/// # Errors
///
/// The Storage Server's, NVML's or the driver's refusal, or a quota that states no limit.
/// Applies the rank's own `share` ceiling to `planner`'s immediate (`now`) and post-drain
/// (`alone`) budgets. `private` is the private storage booked under the epoch on the device,
/// which stays the epoch's whether or not older epochs of the process drain, so it counts against
/// both.
fn rank_unreserved_budget(
    planner: CapacityPlanner,
    total: u64,
    share: f64,
    held: u64,
    private: u64,
) -> (u64, u64) {
    let share_limit = quota_limit(total, share);
    let own = share_limit.saturating_sub(held.saturating_add(private));
    (
        planner.unreserved_now().min(own),
        planner.unreserved_alone().min(own),
    )
}

pub(crate) fn unreserved(
    client: &StorageClient,
    device: DeviceId,
    share: f64,
) -> Result<(u64, u64)> {
    // Exact driver/context/module bytes plus the private VMM bytes booked under this epoch
    // (`Item::Private`, read in its serving private scope, which also books the storage of the
    // process's threads that run in no scope while the epoch is the newest), along with any
    // co-resident retiring predecessor driver footprint in this same OS process.
    let nvml = platform::Nvml::init().context("opening NVML")?;
    let process = CapacityPlanner::process_bytes(&nvml, device)?;
    let private = platform::private::reserved_bytes(device);
    let predecessor = client.co_resident_predecessor_bytes(device);

    let (quota, _) = client.usage(device)?;
    let (held, kept) = client.scope_bytes(device)?;
    let memory = device.memory_info()?;
    // Resident free slabs parked in this host's `SlabPool` are unmapped physical memory owned by
    // this process and immediately reusable without driver allocation, so add their exact byte
    // count to `cuMemGetInfo::free`.
    let slab_free = client
        .runtime()
        .map_or(0, |runtime| runtime.slab_pool().stats(device).free_bytes);
    let effective_free = memory.free.saturating_add(slab_free);

    let local = ProcessFootprint {
        process,
        private,
        predecessor,
    };
    let planner = client.capacity_planner(&quota, kept, local, effective_free)?;
    let (now, alone) = rank_unreserved_budget(planner, memory.total, share, held, private);
    tracing::info!(
        device = device.0,
        process,
        private,
        predecessor_process = predecessor.process,
        held,
        now,
        alone,
        "the bytes of the GPU's quota the rank divides"
    );
    Ok((now, alone))
}

/// The segments of a region of `units` units whose memory is allocated in multiples of
/// `granularity` bytes, a column of a unit taking `part_bytes` (a plane of the KV planes)
/// (step 16), given the region's segment table `table`
/// (`storage::runtime::Opened::segments`): the segments the table states, which the rank maps
/// where their epoch created them (`segments::of_table`), then the segments `epoch` creates for
/// the units past them up to `held`, the units the GPU's quota holds now
/// ([`ModelRunner::divide`]), and past those the segments left given back, which a grow creates
/// once the quota holds them; and the created segments alone, as a segment table states them
/// (the segment, its first unit and its units), which the session's head grants. `held` is zero
/// on a standby, and on a rank that replaces a process of its scope and epoch ([`replaces`]) and
/// finds the region's table holding segments: those are the memory its predecessor left, which
/// it maps whole, and what its quota holds past them it creates once warm.
///
/// The segments past the table are the ones `segments::own` splits the whole cache into, from
/// the end of the table on: a region of one layout is split alike by every epoch that names it,
/// so a table that ends inside one of them is not this layout's.
///
/// # Errors
///
/// A table whose segments do not lie back to back from unit 0, that covers more than `units` or
/// ends inside a segment of the split; a cache that does not split; or a region that would hold
/// no segment, neither in its table nor one the quota holds now.
pub(crate) fn plane_segments(
    epoch: u64,
    (units, held): (u32, u32),
    part_bytes: u64,
    granularity: u64,
    table: &[(storage::Segment, u32, u32)],
) -> Result<(Vec<PlaneSegment>, Segments)> {
    let mapped = segments::of_table(table)?;
    let covered = segments::units(&mapped);
    if covered > units {
        bail!("the region's segment table covers {covered} units of a cache of {units}");
    }
    let split = segments::own(epoch, units, part_bytes, granularity).with_context(|| {
        format!(
            "a region of {units} units of {part_bytes} bytes a column holds no segment of whole \
             multiples of the {granularity}-byte allocation granularity"
        )
    })?;

    // On same-epoch rollback/relaunch, `mapped` (`ro_table`) may already retain `epoch` segments
    // with non-monotonic ordinals (e.g. `ordinal >= covered` after predecessor `DualPool`
    // `MapFree`/`Rehome`). Reserve those ordinals so freshly planned `past` segments never
    // duplicate an already-retained `(epoch, ordinal)` key.
    let mut used_own: std::collections::HashSet<u32> = mapped
        .iter()
        .filter(|part| part.segment.epoch == epoch)
        .map(|part| part.segment.ordinal)
        .collect();
    let mut next_overflow = u32::try_from(split.len())
        .map_err(|_| anyhow::anyhow!("segment split length {} exceeds u32", split.len()))?;

    let mut first = 0;
    let mut past = Vec::new();
    let mut stated = Vec::new();
    for mut part in split {
        if first >= covered {
            if !used_own.insert(part.segment.ordinal) {
                while used_own.contains(&next_overflow) {
                    next_overflow = next_overflow
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("own-epoch segment ordinals exhausted"))?;
                }
                used_own.insert(next_overflow);
                part.segment.ordinal = next_overflow;
                next_overflow = next_overflow.saturating_add(1);
            }
            // A segment the quota does not hold yet is left given back: unmapped, and created
            // by a grow.
            part.create = first + part.segment.units <= held;
            if part.create {
                let segment = storage::Segment {
                    epoch: part.segment.epoch,
                    ordinal: part.segment.ordinal,
                };
                stated.push((segment, first, part.segment.units));
            }
            past.push(part);
        } else if first + part.segment.units > covered {
            bail!(
                "the region's segment table ends at unit {covered}, inside segment {} of units \
                 {first}..{} this layout splits the cache into",
                part.segment.ordinal,
                first + part.segment.units
            );
        }
        first += part.segment.units;
    }

    // The padding unit lies in the first segment, which every table holds.
    if covered == 0 && stated.is_empty() {
        bail!(
            "the GPU's quota holds none of the {units} units of the region's cache now, not one \
             segment of {} units: the device has too little free beside the epoch that serves",
            past.first().map_or(0, |part| part.segment.units)
        );
    }

    let segments = mapped.into_iter().chain(past).collect();
    Ok((segments, stated))
}

/// The extent in which the pools of `device`'s allocator map their storage, which every
/// allocation of the graph pool takes whole (`platform::Allocator::granularity`).
pub(crate) fn pool_granularity(device: DeviceId) -> Result<u64> {
    let granularity = platform::Allocator::granularity(device)
        .with_context(|| format!("reading device {}'s pool granularity", device.0))?;
    Ok(granularity as u64)
}

/// The size and alignment unit of the exportable allocations of `device`, which a pool's mapping
/// and a segment's every part take whole.
pub(crate) fn granularity(background: &Background, device: DeviceId) -> Result<u64> {
    let granularity = platform::DeviceAllocation::granularity(background, device)
        .with_context(|| format!("reading device {}'s allocation granularity", device.0))?;
    Ok(granularity as u64)
}

/// The fewest units of `unit` bytes an arena of `layout` serves with: one block of every appended
/// context and one request's state ([`CacheLayout::fewest_bytes`]).
pub(crate) fn fewest_units(layout: &CacheLayout, unit: u64) -> u32 {
    u32::try_from(layout.fewest_bytes().div_ceil(unit.max(1)).max(1)).unwrap_or(u32::MAX)
}

/// The element type the cache pool stores, from the deployment when it states one.
///
use crate::storage::pool::layout::stored_types;

impl ModelRunner {
    /// The config of the rank's token-step runner of `model` (step 7): the phases its buckets
    /// serve (`step::ModelRunner::served_phases`), the rank's request slots, pages and longest sequence,
    /// and the candidates a scored row reports.
    pub(super) fn token_config(&self, model: &crate::package::PackageModel) -> StepConfig {
        StepConfig {
            functions: step::ModelRunner::served_functions(&self.buckets, model),
            buckets: self.buckets.clone(),
            slots: self.slots(),
            page_size: self.page_tokens(),
            max_kv_len: self.engine_config().model.max_model_len,
            candidates: self.engine_config().max_logprobs,
            eager_large_prefill: self
                .engine_config()
                .cuda_graph
                .prefill_token_sizes
                .is_none(),
        }
    }
}

/// The positions one block of the arena holds for a model of `contexts`: the deployment's block
/// size `block` (`kv_cache_config.block_tokens`) when the model declares an appended context the
/// arena keeps in pages, whose blocks are pages of that many positions; one otherwise.
///
/// A model whose arena holds overwritten contexts alone (a diffusion model's latents, whose
/// positions are its calls) has no appended class to set a block size, and the scheduler counts
/// its positions in blocks of one (`crate::scheduler`'s declarations): a checkpoint of its
/// overwritten contexts lies after every position, and the state table holds a column for each
/// position of the model's length.
pub(crate) fn block_positions(contexts: &[ContextLayout], block: u32) -> u32 {
    if contexts.iter().any(ContextLayout::is_paged) {
        block
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use crate::storage::context::{ContextLayout, StateField};
    use storage::Segment;
    use tensor::DType;

    use super::*;

    /// The allocation granularity of the devices the tests split arenas for: one unit each.
    const GRANULARITY: u64 = 2 << 20;

    /// A region whose units take 32 KiB of a part, so 64 units fill one allocation granularity.
    const PART: u64 = 32 << 10;

    fn field(name: &str, dtype: DType, dims: &[usize]) -> StateField {
        StateField {
            name: name.to_owned(),
            dtype,
            dims: dims.to_vec(),
        }
    }

    /// An arena of four attention layers of two heads of 128 in blocks of 64 positions, a 64 KiB
    /// page a layer, and with `state` the overwritten context of those layers.
    fn layout(state: Option<Vec<Vec<StateField>>>) -> CacheLayout {
        let keys = vec![
            field("keys", DType::BF16, &[2, 128]),
            field("values", DType::BF16, &[2, 128]),
        ];
        let mut contexts = vec![ContextLayout::appended_planes("kv", (0, 0), 4, keys)];
        if let Some(state) = state {
            contexts.push(ContextLayout::overwritten("state", 0, state));
        }
        CacheLayout::new(&contexts, 64, DType::BF16).unwrap()
    }

    /// `SlabPool` derives unconfigured slab sizes from VMM granularity and device capacity under
    /// the effective handle bound `min(RLIMIT_NOFILE, POSIX FD_SETSIZE)`, and accepts explicit
    /// granularity-aligned overrides.
    #[test]
    fn segment_granularity_aligns_explicit_and_default_slab_bytes() {
        let gib = 1u64 << 30;
        let gran = GRANULARITY as usize;
        assert_eq!(
            platform::runtime::align_slab_bytes(gran, gib, None).unwrap(),
            gran
        );
        assert_eq!(
            platform::runtime::align_slab_bytes(gran, 180 * gib, None).unwrap(),
            256 << 20
        );
        assert_eq!(
            platform::runtime::align_slab_bytes(gran, 192 * gib, None).unwrap(),
            256 << 20
        );
        assert_eq!(
            platform::runtime::align_slab_bytes(gran, 192 * gib, Some(32 << 20)).unwrap(),
            32 << 20
        );
        assert!(platform::runtime::align_slab_bytes(gran, 192 * gib, Some(3 << 20)).is_err());
    }

    /// A unit of the arena costs its bytes and the written flags of its pages; the start makes
    /// those flags for every unit and creates the whole segments the rest holds.
    #[test]
    fn the_start_creates_the_whole_segments_the_quota_holds_beside_the_per_page_state() {
        let layout = layout(None);
        let (unit, cost) = arena_unit(&layout, GRANULARITY, WriteProtection::Off);
        // A 2 MiB unit holds 32 pages of 64 KiB, a written flag each in single-arena mode.
        assert_eq!((unit, cost), (GRANULARITY, GRANULARITY + 32));
        // In dual-arena write-protected mode, each unit spans both immutable and mutable regions.
        let (dual_unit, dual_cost) = arena_unit(&layout, GRANULARITY, WriteProtection::Always);
        assert_eq!((dual_unit, dual_cost), (GRANULARITY, GRANULARITY + 64));
        let unsplit = 16 * (cost - unit);

        assert_eq!(
            first_units(16, (unit, cost), GRANULARITY, unsplit + 4 * unit - 1),
            3
        );
        assert_eq!(
            first_units(16, (unit, cost), GRANULARITY, unsplit + 20 * unit),
            16
        );
        assert_eq!(first_units(16, (unit, cost), GRANULARITY, unsplit - 1), 0);
    }

    /// The fewest units an arena serves with hold one block of every appended context and one
    /// request's state, and the start asks for enough whole segments to admit that request.
    #[test]
    fn the_fewest_units_hold_a_block_and_a_request_s_state() {
        // Four recurrent layers of a 3 MiB field each beside the attention's four 64 KiB pages.
        let state = vec![vec![field("state", DType::BF16, &[3 << 19])]; 4];
        let layout = layout(Some(state));
        assert_eq!(layout.block_bytes(), 4 << 16);
        assert_eq!(layout.state_bytes(), 4 * (3 << 20));
        assert_eq!(fewest_units(&layout, GRANULARITY), 7);

        let initial = startup_segment_bytes(16, 7, GRANULARITY, GRANULARITY);
        assert_eq!(initial, 7 * GRANULARITY);
    }

    #[test]
    fn a_region_new_to_the_quota_creates_what_it_holds_and_leaves_the_rest_given_back() {
        let (segments, stated) = plane_segments(2, (1024, 192), PART, GRANULARITY, &[]).unwrap();

        // Every segment of the split is the cache's; the first three are created and granted,
        // the other thirteen left given back for a grow to create.
        assert_eq!(segments.len(), 16);
        let created: Vec<bool> = segments.iter().map(|part| part.create).collect();
        assert_eq!(created[..4], [true, true, true, false]);
        assert!(created[3..].iter().all(|create| !create));
        let segment = |ordinal| Segment { epoch: 2, ordinal };
        assert_eq!(
            stated,
            [
                (segment(0), 0, 64),
                (segment(1), 64, 64),
                (segment(2), 128, 64)
            ]
        );

        // The quota's figure is rounded down to whole segments, never up: 191 units hold two.
        let (_, stated) = plane_segments(2, (1024, 191), PART, GRANULARITY, &[]).unwrap();
        assert_eq!(stated.len(), 2);

        // A region with no segment, which the quota holds none of, cannot open.
        let error = plane_segments(2, (1024, 0), PART, GRANULARITY, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("holds none"), "{error:#}");
    }

    /// The deployment's cache options `dtype` and per-kind `dtypes`.
    fn kv(
        dtype: Option<proto::request::PrefixCacheDtype>,
        dtypes: &[(proto::config::ContextKind, proto::request::PrefixCacheDtype)],
    ) -> proto::config::KvCacheConfig {
        proto::config::KvCacheConfig {
            dtype,
            dtypes: dtypes.iter().copied().collect(),
            ..proto::config::KvCacheConfig::default()
        }
    }

    /// The element type of each part of each appended class of `contexts` laid out under `kv`.
    fn part_types(
        contexts: &[ContextLayout],
        activations: DType,
        kv: &proto::config::KvCacheConfig,
    ) -> Vec<Vec<DType>> {
        let stored = stored_types(contexts, activations, kv).unwrap();
        let layout = CacheLayout::new(contexts, 64, stored).unwrap();
        layout
            .appended()
            .map(|(_, appended)| appended.parts.iter().map(|part| part.dtype).collect())
            .collect()
    }

    /// A context that holds the model's own encoding (DeepSeek-V4.1's marks and planes in BF16
    /// containers) keeps its declared types whatever cache type the arena stores the other
    /// contexts in, and a deployment that states another type for its cache is refused, naming
    /// the option; one that states the encoding's own type, or none, is laid out.
    #[test]
    fn a_stated_cache_type_an_encoded_context_cannot_take_refuses_the_deployment() {
        use proto::request::PrefixCacheDtype;

        let planes = vec![
            field("key", DType::BF16, &[1, 16]),
            field("value", DType::BF16, &[1, 16]),
            field("plane0", DType::BF16, &[1216]),
        ];
        let keys = vec![
            field("key", DType::BF16, &[2, 128]),
            field("value", DType::BF16, &[2, 128]),
        ];
        let encoded = ContextLayout::appended_planes("rows", (0, 0), 1, planes).encoded(true);
        let contexts = [
            encoded.clone(),
            ContextLayout::appended_planes("kv", (0, 0), 4, keys),
        ];

        // An FP8 cache stores the plain keys and values in E4M3, and is refused over the encoding.
        let fp8 = kv(Some(PrefixCacheDtype::Float8E4m3Fn), &[]);
        assert_eq!(
            part_types(&contexts[1..], DType::BF16, &fp8),
            [vec![DType::F8E4M3; 2]]
        );
        let refusal = stored_types(&contexts, DType::BF16, &fp8)
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("kv_cache_config.dtype") && refusal.contains("`rows`"),
            "{refusal}"
        );

        // Stated as the encoding's own type, or unstated over activations of another type, the
        // encoding keeps its declared width beside keys and values in the cache's type.
        let bf16 = kv(Some(PrefixCacheDtype::BFloat16), &[]);
        assert_eq!(
            part_types(&contexts, DType::BF16, &bf16),
            [vec![DType::BF16; 3], vec![DType::BF16; 2]]
        );
        assert_eq!(
            part_types(&contexts, DType::F16, &kv(None, &[])),
            [vec![DType::BF16; 3], vec![DType::F16; 2]]
        );
    }

    /// A deployment that states a type for a kind of context (vLLM's
    /// `--kv-cache-dtype-skip-layers sliding_window`) stores every context of that kind in it and
    /// every other context in `kv_cache_config.dtype`: Ergo's sliding-window layers in BF16
    /// beside its global layers and its draft cache in E4M3. A page's bytes follow its own type.
    #[test]
    fn a_kind_s_stated_cache_type_stores_its_contexts_beside_the_others_in_the_default() {
        use proto::config::ContextKind;
        use proto::request::PrefixCacheDtype;

        let keys = || {
            vec![
                field("key", DType::BF16, &[2, 128]),
                field("value", DType::BF16, &[2, 128]),
            ]
        };
        let contexts = [
            ContextLayout::appended_planes("local", (512, 0), 48, keys()),
            ContextLayout::appended_planes("global", (0, 0), 16, keys()),
            ContextLayout::appended_planes("drafter", (32768, 0), 5, keys()).draft(true),
        ];
        assert_eq!(
            contexts.each_ref().map(ContextLayout::kind),
            [
                ContextKind::SlidingWindow,
                ContextKind::FullAttention,
                ContextKind::Draft
            ]
        );

        let recipe = kv(
            Some(PrefixCacheDtype::Float8E4m3Fn),
            &[(ContextKind::SlidingWindow, PrefixCacheDtype::BFloat16)],
        );
        assert_eq!(
            part_types(&contexts, DType::BF16, &recipe),
            [
                vec![DType::BF16; 2],
                vec![DType::F8E4M3; 2],
                vec![DType::F8E4M3; 2]
            ]
        );
        let stored = stored_types(&contexts, DType::BF16, &recipe).unwrap();
        let layout = CacheLayout::new(&contexts, 64, stored).unwrap();
        let bytes: Vec<u64> = layout.appended().map(|(_, page)| page.bytes).collect();
        assert_eq!(bytes, [64 << 10, 32 << 10, 32 << 10]);

        // A kind stated without `dtype` overrides the model's compute type for that kind alone.
        let draft_only = kv(
            None,
            &[(ContextKind::Draft, PrefixCacheDtype::Float8E4m3Fn)],
        );
        assert_eq!(
            part_types(&contexts, DType::BF16, &draft_only),
            [
                vec![DType::BF16; 2],
                vec![DType::BF16; 2],
                vec![DType::F8E4M3; 2]
            ]
        );
    }

    /// A type stated for the kind of an encoded context is held to the encoding as `dtype` is,
    /// and the refusal names the kind's option.
    #[test]
    fn a_kind_s_stated_type_an_encoded_context_cannot_take_names_the_kind() {
        use proto::config::ContextKind;
        use proto::request::PrefixCacheDtype;

        let planes = vec![field("plane0", DType::BF16, &[1216])];
        let contexts = [ContextLayout::appended_planes("rows", (128, 0), 1, planes).encoded(true)];
        let stated = kv(
            None,
            &[(ContextKind::SlidingWindow, PrefixCacheDtype::Float8E4m3Fn)],
        );

        let refusal = stored_types(&contexts, DType::BF16, &stated)
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("kv_cache_config.dtypes.sliding_window"),
            "{refusal}"
        );
    }

    #[test]
    fn a_region_another_epoch_named_maps_its_table_and_creates_what_the_quota_holds_past_it() {
        let first = |ordinal| Segment { epoch: 1, ordinal };
        let table = [(first(0), 0, 64), (first(1), 64, 64)];

        // The two segments of the table are mapped; the third, which the quota holds, is created.
        let (segments, stated) = plane_segments(2, (1024, 192), PART, GRANULARITY, &table).unwrap();
        assert_eq!(segments.len(), 16);
        assert_eq!(segments[0].segment.epoch, 1);
        assert_eq!(
            stated,
            [(
                Segment {
                    epoch: 2,
                    ordinal: 2
                },
                128,
                64
            )]
        );
        assert!(segments[2].create && !segments[3].create);

        // A table that covers the whole cache needs nothing of the quota.
        let whole: Vec<_> = (0..16)
            .map(|ordinal| (first(ordinal), ordinal * 64, 64))
            .collect();
        let (segments, stated) = plane_segments(2, (1024, 0), PART, GRANULARITY, &whole).unwrap();
        assert_eq!(segments.len(), 16);
        assert!(stated.is_empty());
    }

    /// On same-epoch rollback/relaunch, `table` may carry non-monotonic own-epoch ordinals past
    /// `covered` (e.g. `ordinal = 4` at slot `2` after predecessor `DualPool` `MapFree`/`Rehome`).
    /// `plane_segments` must assign fresh overflow ordinals to `past` slots instead of duplicating
    /// an already-present `(epoch, ordinal)`.
    #[test]
    fn plane_segments_avoids_duplicate_own_epoch_ordinals_from_non_monotonic_table() {
        let same = |ordinal| Segment { epoch: 2, ordinal };
        let table = [(same(0), 0, 64), (same(1), 64, 64), (same(4), 128, 64)];

        let (segments, stated) = plane_segments(2, (1024, 384), PART, GRANULARITY, &table).unwrap();
        assert_eq!(segments.len(), 16);
        let ordinals: Vec<u32> = segments.iter().map(|p| p.segment.ordinal).collect();
        let unique: std::collections::HashSet<u32> = ordinals.iter().copied().collect();
        assert_eq!(
            unique.len(),
            ordinals.len(),
            "every own-epoch segment ordinal must be unique: {ordinals:?}"
        );
        // Slot 2 keeps imported ordinal 4; slot 4 shifts to overflow ordinal 16 rather than
        // colliding with slot 2.
        assert_eq!(segments[2].segment.ordinal, 4);
        assert_eq!(segments[3].segment.ordinal, 3);
        assert_eq!(segments[4].segment.ordinal, 16);
        assert_eq!(segments[5].segment.ordinal, 5);
        assert_eq!(
            stated,
            vec![(same(3), 192, 64), (same(16), 256, 64), (same(5), 320, 64),]
        );
    }

    /// Overwritten-only media arenas stay single writable arenas under `WriteProtection::Always`,
    /// while arenas with appended KV classes preserve the configured write-protection mode.
    #[test]
    fn arena_write_protection_disables_dual_arena_without_appended_classes() {
        use proto::config::WriteProtection;

        let overwritten = CacheLayout::new(
            &[
                ContextLayout::overwritten(
                    "video",
                    0,
                    vec![vec![field("latents", DType::F32, &[24, 1024])]],
                ),
                ContextLayout::overwritten(
                    "audio",
                    0,
                    vec![vec![field("latents", DType::F32, &[64, 603])]],
                ),
            ],
            1,
            DType::F32,
        )
        .unwrap();
        assert_eq!(
            arena_write_protection(&overwritten, WriteProtection::Always),
            WriteProtection::Off
        );
        assert_eq!(
            arena_write_protection(&overwritten, WriteProtection::Off),
            WriteProtection::Off
        );

        let hybrid = CacheLayout::new(
            &[
                ContextLayout::appended_planes(
                    "kv",
                    (0, 0),
                    2,
                    vec![
                        field("key", DType::BF16, &[2, 64]),
                        field("value", DType::BF16, &[2, 64]),
                    ],
                ),
                ContextLayout::overwritten(
                    "state",
                    0,
                    vec![vec![field("conv", DType::BF16, &[128])]; 2],
                ),
            ],
            64,
            DType::BF16,
        )
        .unwrap();
        assert_eq!(
            arena_write_protection(&hybrid, WriteProtection::Always),
            WriteProtection::Always
        );
        assert_eq!(
            arena_write_protection(&hybrid, WriteProtection::Off),
            WriteProtection::Off
        );
    }

    /// Overwritten-only media arenas with heterogeneous page sizes (such as MiniMax-H3's 41.4 MB
    /// video latent beside its 154 KB audio latent) reserve enough whole slab cells across each
    /// distinct size class to hold `slots + 1` concurrent requests, leaving room for handoff
    /// overlap while a draining predecessor's asynchronous `Detach` completes.
    #[test]
    fn slot_states_reserves_per_class_slab_cells_for_handoff_overlap() {
        const UNIT: u64 = 4 << 20;

        let media = CacheLayout::new(
            &[
                ContextLayout::overwritten(
                    "video",
                    0,
                    vec![vec![field("latents", DType::F32, &[10_354_176])]],
                ),
                ContextLayout::overwritten(
                    "audio",
                    0,
                    vec![vec![field("latents", DType::F32, &[38_592])]],
                ),
            ],
            1,
            DType::F32,
        )
        .unwrap();
        assert_eq!(media.state_bytes(), 41_416_704 + 154_368);

        let least = fewest_units(&media, UNIT);
        assert_eq!(least, 10);

        // `slots = 1`: 2 concurrent requests require 2 video cells (40 MiB each) + 1 audio cell
        // (40 MiB) = 3 cells = 120 MiB = 30 units of 4 MiB (up from the under-sized 20 units /
        // 2 cells that left zero free video cells during same-layout handoff).
        let states_1 = u32::try_from(media.state_bytes().div_ceil(UNIT)).unwrap();
        assert_eq!(slot_states(&media, UNIT, least, states_1, 1), Some(30));

        // `slots = 2`: 3 concurrent requests require 3 video cells + 1 audio cell = 4 cells =
        // 160 MiB = 40 units.
        let states_2 = u32::try_from((2 * media.state_bytes()).div_ceil(UNIT)).unwrap();
        assert_eq!(slot_states(&media, UNIT, least, states_2, 2), Some(40));

        // Hybrid appended + overwritten layouts continue to return `None` (unbounded prefix pool).
        let hybrid = CacheLayout::new(
            &[
                ContextLayout::appended_planes(
                    "kv",
                    (0, 0),
                    2,
                    vec![
                        field("key", DType::BF16, &[2, 64]),
                        field("value", DType::BF16, &[2, 64]),
                    ],
                ),
                ContextLayout::overwritten(
                    "state",
                    0,
                    vec![vec![field("conv", DType::BF16, &[128])]; 2],
                ),
            ],
            64,
            DType::BF16,
        )
        .unwrap();
        assert_eq!(slot_states(&hybrid, UNIT, 1, 1, 1), None);
    }

    #[test]
    fn rank_unreserved_budget_counts_predecessor_private_only_while_it_serves() {
        use storage::{Quota, Reservation, Scope, StorageTag};

        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let total = 100 * GIB;
        let share = 0.8;
        let limit = quota_limit(total, share);
        let held = 20 * GIB;
        let base_ctx = 500 * MIB;
        let e1_proc = 1500 * MIB;
        let e1_priv = 2 * GIB;
        let e2_proc = GIB;
        let e2_priv = 500 * MIB;
        let live_proc = base_ctx + e1_proc + e2_proc;

        let scope = Scope {
            deployment: "dep".into(),
            group: "model".into(),
            rank: 0,
        };
        let quota = Quota {
            gpu: [0; 16],
            deployment: Some("dep".into()),
            total,
            limit: Some(limit),
            host_link_bytes_per_second: None,
            reservations: vec![
                Reservation {
                    tag: StorageTag::Weights,
                    scope: None,
                    epochs: vec![1, 2],
                    segment: None,
                    bytes: held,
                },
                Reservation {
                    tag: StorageTag::CacheSegment,
                    scope: Some(scope.clone()),
                    epochs: vec![1],
                    segment: None,
                    bytes: 50 * GIB,
                },
                Reservation {
                    tag: StorageTag::Private,
                    scope: Some(scope.clone()),
                    epochs: vec![1],
                    segment: None,
                    bytes: e1_priv,
                },
                Reservation {
                    tag: StorageTag::Process,
                    scope: Some(scope.clone()),
                    epochs: vec![2],
                    segment: None,
                    bytes: live_proc,
                },
                Reservation {
                    tag: StorageTag::Private,
                    scope: Some(scope.clone()),
                    epochs: vec![2],
                    segment: None,
                    bytes: e2_priv,
                },
            ],
        };
        let pred = crate::storage::capacity::CoResidentPredecessor { process: e1_proc };
        let planner = CapacityPlanner::from_quota(
            &quota,
            &scope,
            2,
            0,
            ProcessFootprint {
                process: live_proc,
                private: e2_priv,
                predecessor: pred,
            },
            30 * GIB,
        )
        .unwrap();
        let (now, alone) = rank_unreserved_budget(planner, total, share, held, e2_priv);

        // `now` deducts the full live process, both epochs' private storage and Epoch 1's 50 GiB KV.
        assert_eq!(now, limit - held - 50 * GIB - live_proc - e1_priv - e2_priv);
        // `alone` sees the solo room: Epoch 1's private storage returns with Epoch 1.
        assert_eq!(alone, limit - held - (base_ctx + e2_proc) - e2_priv);
    }

    /// At coarse GPU VMM granularity (`256 MiB > largest_page`), `slot_states` must match
    /// `hlse::allocator::slab::index::cell_of` (bounding the logical slab quantum by the largest
    /// aligned page size instead of multiplying 256 MiB into multi-GiB cells).
    #[test]
    fn slot_states_matches_slab_cell_of_at_256mib_granularity() {
        const UNIT_256M: u64 = 256 << 20;

        let media = CacheLayout::new(
            &[
                ContextLayout::overwritten(
                    "video",
                    0,
                    vec![vec![field("latents", DType::F32, &[24, 431_424])]],
                ),
                ContextLayout::overwritten(
                    "audio",
                    0,
                    vec![vec![field("latents", DType::F32, &[64, 603])]],
                ),
            ],
            1,
            DType::F32,
        )
        .unwrap();
        assert_eq!(media.state_bytes(), 41_416_704 + 154_368);

        let least = fewest_units(&media, UNIT_256M);
        assert_eq!(least, 1);

        // `cell_of` bounds the slab quantum at `41,416,704 B` (39.5 MiB), so:
        // - `slots = 1`: 2 video + 1 audio = 3 cells = 124.25 MB (1 unit) -> baseline `1 + 1 = 2`
        // - `slots = 2`: 3 video + 1 audio = 4 cells = 165.67 MB (1 unit) -> baseline `1 + 1 = 2`
        // - `slots = 8`: 9 video + 1 audio = 10 cells = 414.17 MB -> `2` units (`2` units = 512 MiB,
        //   fitting comfortably inside 3.96 GiB instead of the stale 20-unit / 5.37 GiB bloat).
        let (states_1, cap_1, req_1) = arena_required_units(&media, UNIT_256M, least, 1);
        assert_eq!((states_1, cap_1, req_1), (1, Some(2), 2));

        let (states_2, cap_2, req_2) = arena_required_units(&media, UNIT_256M, least, 2);
        assert_eq!((states_2, cap_2, req_2), (1, Some(2), 2));

        let (states_8, cap_8, req_8) = arena_required_units(&media, UNIT_256M, least, 8);
        assert_eq!((states_8, cap_8, req_8), (2, Some(3), 3));
    }

    /// `CapacityPlanner::request_slots` priced with `arena_required_units` must select the exact
    /// largest slot count whose whole-unit arena requirement fits in `alone`, so
    /// `CapacityPlanner::cache_units` never rejects the agreed `slots` under tight quota.
    #[test]
    fn request_slots_and_cache_units_agree_under_tight_overwritten_quota() {
        const UNIT: u64 = 4 << 20;

        let media = CacheLayout::new(
            &[
                ContextLayout::overwritten(
                    "video",
                    0,
                    vec![vec![field("latents", DType::F32, &[10_354_176])]],
                ),
                ContextLayout::overwritten(
                    "audio",
                    0,
                    vec![vec![field("latents", DType::F32, &[38_592])]],
                ),
            ],
            1,
            DType::F32,
        )
        .unwrap();
        let (unit, cost) = arena_unit(&media, UNIT, WriteProtection::Always);
        let least = fewest_units(&media, unit);
        assert_eq!(least, 10);

        // Give `alone` room for 35 units (enough for `slots = 1` -> 30 units, NOT enough for
        // `slots = 2` -> 40 units; raw `2 * state_bytes = 83 MB < 35 * 4 MiB = 140 MiB` would
        // previously have picked `slots = 2` and then failed `cache_units` requiring 40 units).
        let alone = 35u64 * cost;
        let left_alone = CapacityPlanner::remainder(
            alone,
            &[],
            u64::from(least),
            &[("arena's fewest units", cost)],
        )
        .unwrap();
        let slots = CapacityPlanner::request_slots(4, left_alone, |slots| {
            let (_, _, required) = arena_required_units(&media, unit, least, slots);
            Ok::<u64, anyhow::Error>(
                required
                    .saturating_sub(u64::from(least))
                    .saturating_mul(cost),
            )
        })
        .unwrap();
        assert_eq!(
            slots, 1,
            "tight 35-unit quota holds 1 slot (30 units), not 2 (40 units)"
        );

        let (states, capacity, required) = arena_required_units(&media, unit, least, slots);
        assert_eq!(capacity, Some(30));
        assert_eq!(required, 30);
        let host = HostGroup::local(1).unwrap().remove(0);
        let units = CapacityPlanner::cache_units(
            alone,
            cost,
            u64::from(least).saturating_add(states),
            capacity.map(u64::from),
            &host,
        )
        .expect("cache_units must always accept the slot count agreed by request_slots");
        assert_eq!(units, 30);
    }
}
