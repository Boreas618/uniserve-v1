//! A rank's device memory: its arena's layout and capacity, and the division of the GPU's quota
//! among its storages (the architecture documentation, steps 5-6 and 11-16).
//!
//! A rank divides what its GPU's quota leaves it once its weights are mapped, from figures that
//! are stated or measured by then (`crate::memory::division`): the process's own bytes, the
//! graph regions the runners' profile runs state, the expert transport of a union member, on a
//! rank that encodes images its runner's content staging, and the storages its request slots and
//! its arena's tables and step pages take, within its own share of the GPU (its worker group's
//! `mem_fraction_static`). The request slots are the deployment's running requests, or as many
//! as the share holds beside the rest and the arena's fewest units when fewer fit
//! (`division::request_slots`).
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

use crate::memory::allocation::Storage;
use crate::memory::client::{StorageClient, quota_limit};
use crate::memory::context::ContextLayout;
use crate::memory::division;
use crate::memory::pool::segments::{self, PlaneSegment};
use crate::memory::pool::{
    ATTENTION_WORKSPACE_BYTES, CacheLayout, KvCacheConfig, StepCounts, Stored,
};
use crate::memory::room;
use crate::parallel::HostGroup;
use crate::runner::step::{StepConfig, StepRunner};
use anyhow::{Context as _, Result, bail};
use platform::DeviceId;
use proto::config::WorkerGroupConfig;
use storage::runtime::Segments;
use tensor::DType;

use super::model::ModelRunner;

/// What a profile run states of a rank's runner, which the division sizes the rank's pools by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Peaks {
    /// The runner's region of the graph pool: its input tensors and its forwards' peak
    /// (`Graphs::peak`); for a media runner, one call's activations and its captured state, the
    /// region every request slot's `buffers` are added to.
    pub(crate) graph: u64,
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
    /// passed (`nn::KvGroup::page_size`), and a block of the buffer pool's KV classes is one page.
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

    /// Other devices served by this process that belong to a different worker group than this
    /// rank's, and therefore may copy KV cache pages directly from or into `device`.
    ///
    /// Within a single worker group, each rank addresses only its own KV cache shard, so omitting
    /// same-group devices avoids granting unneeded P2P GPU page-table mappings across thousands of
    /// KV cache segments.
    pub(crate) fn kv_peers(&self, device: DeviceId) -> Result<Vec<DeviceId>> {
        let groups = &self.engine_config().parallel.worker_groups;
        let mut other_group_devices = Vec::new();
        for group in groups {
            if group.id.0 == self.group {
                continue;
            }
            for rank in &group.ranks {
                if rank.host != self.launch.host {
                    continue;
                }
                if let Some(ordinal) = rank.device.cuda_ordinal()
                    && self.launch.devices.contains(&ordinal)
                    && let Ok(ordinal) = i32::try_from(ordinal)
                {
                    let peer = DeviceId(ordinal);
                    if peer != device && !other_group_devices.contains(&peer) {
                        other_group_devices.push(peer);
                    }
                }
            }
        }
        if other_group_devices.is_empty() {
            return Ok(Vec::new());
        }
        Storage::peers(device, &other_group_devices)
            .context("reading which cross-group served devices reach the rank's KV cache")
    }

    /// The bytes of each allocation of the rank's cache planes on `device`, a segment's part of
    /// one column: the device's allocation granularity, times the fewest power of two that keeps
    /// the caches of every device the process serves within their share of the driver's mappings
    /// ([`CACHE_MAPPINGS`]).
    ///
    /// Each allocation is mapped for `device` and every peer that reaches it
    /// ([`Self::peers`]), and every device the process serves maps a cache of its own, so a
    /// process of `d` devices that reach each other takes `d²` mappings for each allocation size
    /// of cache: one granularity is the allocation of a process of one device, and four devices
    /// of 186 GB each take allocations of eight granularities. A segment (`memory::pool::
    /// segments`) is the fewest units whose part of each column fills one such allocation.
    ///
    /// # Errors
    ///
    /// When the driver cannot state the device's granularity, its bytes or its peers.
    pub(crate) fn segment_granularity(&self, device: DeviceId) -> Result<u64> {
        let granularity = granularity(device)?;
        let served = self.launch.devices.len().max(1) as u64;
        let reach = 1 + self.peers(device)?.len() as u64;
        let total = device
            .total_memory()
            .with_context(|| format!("reading device {}'s bytes", device.0))?;

        Ok(segment_bytes(granularity, total, (served, reach)))
    }

    /// The layout of the rank's arena for `model` (step 5): the pages of every context the model
    /// declares, in blocks of the deployment's block size, a field kept at every position stored
    /// in the deployment's cache element type (`crate::memory::pool::layout`).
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
        // Only attention reads the workspace: an arena of no appended class is lent none.
        let workspace_bytes = if layout.appended().next().is_some() {
            ATTENTION_WORKSPACE_BYTES
        } else {
            0
        };

        KvCacheConfig {
            layout,
            units,
            unit_bytes,
            slots: self.slots(),
            width,
            segments,
            workspace_bytes,
            step,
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

        Ok(division::pool_bytes(granularity, &regions))
    }

    /// The device bytes the storages of `slots` request slots take on this rank, serving `model`
    /// over an arena of `layout` in units of `unit` bytes, as a runner of that many slots states
    /// them (steps 6-7): each slot's state and the outputs a speculating runner keeps
    /// (`StepRunner::slot_bytes`, `StepRunner::kept_bytes`), and the arena's tables, step pages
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
        if !super::media::computes_tokens(model) {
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
        let config = runner.causal_config(model)?;
        let step = StepRunner::step_counts(&config, !layout.fields.is_empty());

        let state = StepRunner::slot_bytes(&config, model)?;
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
    /// with the units of them the rank's start creates: `(slots, (units, first))`.
    ///
    /// `regions` are the `(name, bytes)` of the rank's regions that do not grow with the request
    /// slots, made at its start: its graph pool ([`Self::pools`]) and, on a rank that encodes
    /// images, its runner's content staging, and the expert transport of a union member
    /// ([`ModelRunner::transport_bytes`]).
    ///
    /// The request slots are the deployment's running requests, or as many as what the GPU's
    /// quota holds now leaves once the weights are mapped and those regions and the cache's
    /// fewest units are taken out, when fewer fit ([`division::request_slots`]), each slot's
    /// storages as [`Self::slot_storage`] states them and, for a model that keeps a recurrent
    /// state, its state blocks in the pool ([`Self::slot_state_units`]); agreed over `host` as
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
    #[expect(
        clippy::too_many_arguments,
        reason = "quota division takes each owner's figure explicitly without bundling unrelated state"
    )]
    pub(crate) fn divide(
        &self,
        client: &StorageClient,
        device: DeviceId,
        host: &HostGroup,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
        tables: u64,
    ) -> Result<(u32, (u32, u32))> {
        let granularity = self.segment_granularity(device)?;
        let (share, _) = self.fractions()?;
        let unreserved = unreserved(client, device, share, tables)?;

        self.divide_unreserved(unreserved, granularity, host, model, layout, regions)
    }

    /// Computes whether the rank's GPU quota holds less than its division requires at the fewest
    /// ([`room::fewest`]), returning `Some((gpu_uuid, wanted_bytes))` when the serving epoch must
    /// make room and `None` when the quota already holds enough.
    ///
    /// # Errors
    ///
    /// The quota, the device or NVML that cannot be read.
    pub(crate) fn division_room_needed(
        &self,
        client: &StorageClient,
        device: DeviceId,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
        tables: u64,
    ) -> Result<Option<([u8; 16], u64)>> {
        let granularity = self.segment_granularity(device)?;
        let (share, _) = self.fractions()?;
        let nvml = platform::Nvml::init().context("opening NVML")?;
        let process = division::process_bytes(&nvml, device, 0, 0)?.saturating_add(tables);
        let (quota, _) = client.usage(device)?;
        let (held, kept) = client.scope_bytes(device)?;
        let memory = device.memory_info()?;
        let epoch = client.epoch();

        let own = quota_limit(memory.total, share).saturating_sub(held.saturating_add(tables));
        let now = client
            .unreserved(&quota, kept, process, memory.free)?
            .min(own);
        let elsewhere = division::held_elsewhere(&quota, epoch);
        let alone = client
            .unreserved(&quota, kept.saturating_add(elsewhere), process, memory.free)?
            .min(own);
        let fewest = self.fewest_bytes(alone, granularity, model, layout, regions)?;
        if now >= fewest || now >= alone {
            return Ok(None);
        }

        // Compute the absolute room the serving epoch must leave so `division::unreserved` reaches
        // `fewest`, accounting for `process` even when `now` saturated at 0.
        let wanted = client.room_needed(&quota, kept, process, fewest)?;
        let measured = crate::process::binding::Room::of(&quota, memory.free, epoch);
        let lacking = wanted.saturating_sub(measured.quota.min(measured.free));
        let gpu = device.uuid()?.0;
        tracing::info!(
            device = device.0,
            now,
            fewest,
            process,
            wanted,
            lacking,
            "the GPU's quota holds less than the rank's division takes: it asks for room"
        );
        Ok(Some((gpu, wanted)))
    }

    /// The fewest bytes the rank's division takes of what the quota leaves now
    /// ([`room::fewest`]), for a quota that would leave `alone` to the rank's epoch alone, on a
    /// device of `granularity`-byte multiples of the allocation granularity.
    ///
    /// Request slots are bounded by what `alone` holds beside `regions` and the cache's fewest
    /// units (`division::request_slots`), matching [`Self::divide_unreserved`]: a deployment whose
    /// `max_running_requests` exceeds its own quota alone asks only for the slots its quota can
    /// hold. A slot's fixed storages (`slot_storage`) are allocated at startup (`now`), whereas
    /// its recurrent state blocks live in the cache planes numbered for `alone` and grown by
    /// `Grow` as a predecessor drains; startup therefore only requires room in `now` for the
    /// fixed `regions`, the slots' fixed storages, the unsplit planes, and enough initial segments
    /// to serve at least one active request (`least + slot_units`).
    ///
    /// # Errors
    ///
    /// The slots' storages that cannot be sized.
    pub(crate) fn fewest_bytes(
        &self,
        alone: u64,
        granularity: u64,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
    ) -> Result<u64> {
        // Bound the request slots to what `alone` holds beside the fixed regions and the arena's
        // fewest units, counting each slot's state in the arena, just as `divide_unreserved`
        // does; fall back to 1 slot when `alone` cannot hold even one.
        let (unit, cost) = arena_unit(layout, granularity);
        let least = fewest_units(layout, unit);
        let state_bytes = layout.state_bytes();
        let slots = division::remainder(
            alone,
            regions,
            u64::from(least),
            &[("arena's fewest units", cost)],
        )
        .ok()
        .and_then(|left| {
            division::request_slots(self.slots(), left, |slots| {
                let states = u64::from(slots).saturating_mul(state_bytes);
                Ok::<u64, anyhow::Error>(
                    self.slot_storage(model, (layout, unit), slots)?
                        .saturating_add(states),
                )
            })
            .ok()
        })
        .unwrap_or(1);

        let storage = self.slot_storage(model, (layout, unit), slots)?;
        let states = u64::from(slots).saturating_mul(state_bytes);

        // The units the rank numbers from what the quota leaves its epoch alone, before its host
        // group agrees on its ranks' fewest, at most the stated arena's.
        let fixed = regions
            .iter()
            .fold(storage, |sum, (_, bytes)| sum.saturating_add(*bytes));
        let mut units =
            u32::try_from(alone.saturating_sub(fixed) / cost.max(1)).unwrap_or(u32::MAX);
        let state_units = u32::try_from(states.div_ceil(unit.max(1))).unwrap_or(u32::MAX);
        if let Some(capacity) = self
            .arena_capacity(unit)
            .or_else(|| slot_states(layout, least, state_units))
        {
            units = units.min(capacity);
        }
        let units = segments::segmented_units(units, unit, granularity);
        let start_units = least.saturating_add(state_units);
        let initial_segments = startup_segment_bytes(units, start_units, unit, granularity);
        Ok(room::fewest(
            regions,
            storage,
            (start_units, cost),
            (units, cost.saturating_sub(unit), initial_segments),
        ))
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
        (now, alone): (u64, u64),
        granularity: u64,
        host: &HostGroup,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
    ) -> Result<(u32, (u32, u32))> {
        // The pools, the slots' fixed storages, and one active request's floor of the arena are
        // made at the start, so they fit what the quota holds now; the arena, every slot's state
        // among its pages, is numbered for what the quota holds the epoch alone and grown by
        // `Grow` as a predecessor drains.
        let (unit, cost) = arena_unit(layout, granularity);
        let least = fewest_units(layout, unit);
        let state_bytes = layout.state_bytes();
        let state_units = u32::try_from(state_bytes.div_ceil(unit.max(1))).unwrap_or(u32::MAX);
        let start_units = least.saturating_add(state_units);
        let left_now = division::remainder(
            now,
            regions,
            u64::from(start_units),
            &[("arena's fewest units", cost)],
        )?;
        let slots_now = division::request_slots(self.slots(), left_now, |slots| {
            self.slot_storage(model, (layout, unit), slots)
        })?;
        let left_alone = division::remainder(
            alone,
            regions,
            u64::from(least),
            &[("arena's fewest units", cost)],
        )?;
        // A slot of a model that keeps a recurrent state costs its state in the arena (`alone`)
        // beside its fixed startup storages (`now`).
        let slots = division::request_slots(slots_now, left_alone, |slots| {
            let states = u64::from(slots).saturating_mul(state_bytes);
            Ok::<u64, anyhow::Error>(
                self.slot_storage(model, (layout, unit), slots)?
                    .saturating_add(states),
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
        let remainder = division::remainder(now, &regions, 0, &[])?;
        let whole = division::remainder(alone, &regions, 0, &[])?;

        // The arena holds the fewest units and every slot's state; a stated arena is its units.
        let states = u64::from(slots)
            .saturating_mul(state_bytes)
            .div_ceil(unit.max(1));
        let capacity = self
            .arena_capacity(unit)
            .or_else(|| slot_states(layout, least, u32::try_from(states).unwrap_or(u32::MAX)));
        let units = division::cache_units(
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

        // Every rank of a region creates the same segments of it before its warm-up: every whole
        // segment the quota holds now beside the process measured before the warm-up. The
        // warm-up then grows the process outside the quota, and once warm the rank gives back the
        // tail segments that no longer fit beside it (`epoch::keep_warm_segments`).
        let first = first_units(units, (unit, cost), granularity, remainder);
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
        Ok((
            group.fraction(deployment),
            WorkerGroupConfig::device_fraction(groups, &group.ranks[position], deployment),
        ))
    }
}

/// The units an arena of `layout` holds when no capacity is stated: for an arena of no appended
/// class, its fewest units `least` and its request slots' live states `states`, and no more; an
/// arena of keys and values takes what remains of the rank's share (`None`).
///
/// Every page of an appended context a request may still hit as a cached prefix is worth the
/// memory it takes, so such an arena grows into the rest. An arena of overwritten classes alone
/// holds a live state a slot and nothing a later request reuses: a media request maps no snapshot
/// (`crate::scheduler::media`), and the rest of its memory is its buffers in the rank's media
/// region (`super::media`).
fn slot_states(layout: &CacheLayout, least: u32, states: u32) -> Option<u32> {
    layout
        .appended()
        .next()
        .is_none()
        .then(|| least.saturating_add(states))
}

/// The bytes of one unit of an arena of `layout` on a device of `granularity`-byte segments, and
/// what a unit costs: its bytes and the per-page state of its pages.
pub(crate) fn arena_unit(layout: &CacheLayout, granularity: u64) -> (u64, u64) {
    let unit = granularity.max(1);
    (unit, unit + layout.per_page_bytes(unit))
}

/// The bytes of the initial segments needed at startup for an arena of `units` units of `unit`
/// bytes to cover `start_units` (one block of every appended context and one running request's
/// state): at least one segment, and enough whole segments to hold `start_units`, capped at the
/// arena's segment count.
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
/// given back (`division::held_elsewhere`). Both are at most the rank's own `share` of the GPU
/// less the storages its scope holds there.
///
/// # Errors
///
/// The Storage Server's, NVML's or the driver's refusal, or a quota that states no limit.
pub(crate) fn unreserved(
    client: &StorageClient,
    device: DeviceId,
    share: f64,
    tables: u64,
) -> Result<(u64, u64)> {
    // What the process holds beside its pools and the server's storages. The weight store waits
    // for each copy of the load before it returns, so the figure counts the load's work. A
    // communicator states no bytes NVML attributes to no process (`ops::Group`), so NVML's
    // figure is taken whole; process-owned VMM tables (`tables`, e.g. `load/dummy` weights) may
    // not appear in NVML's compute-process figure and are added explicitly.
    let nvml = platform::Nvml::init().context("opening NVML")?;
    let process = division::process_bytes(&nvml, device, 0, 0)?.saturating_add(tables);

    let (quota, _) = client.usage(device)?;
    let (held, kept) = client.scope_bytes(device)?;
    let memory = device.memory_info()?;
    let epoch = client.epoch();

    let now = client.unreserved(&quota, kept, process, memory.free)?;
    let elsewhere = division::held_elsewhere(&quota, epoch);
    let alone = client.unreserved(&quota, kept.saturating_add(elsewhere), process, memory.free)?;

    // A rank of a group that states its own share holds no more of the GPU than it, whatever
    // the deployment's quota of the GPU holds for the other ranks placed there. The process's own
    // bytes are not the rank's alone (ranks of one process on one device share its context, and
    // NVML states the process whole), so the quota above counts them, and the share does not.
    let own = quota_limit(memory.total, share).saturating_sub(held.saturating_add(tables));
    tracing::info!(
        device = device.0,
        process,
        held,
        now = now.min(own),
        alone = alone.min(own),
        "the bytes of the GPU's quota the rank divides"
    );
    Ok((now.min(own), alone.min(own)))
}

/// Whether a starting rank of `client`'s scope replaces another process of its scope and epoch on
/// `device`, as a lost rank's relaunch does: the GPU's quota holds reservations of that scope and
/// epoch the rank has not made ([`division::reserved_by`]), which the Storage Server keeps for
/// the process that replaces the lost one. Such a rank takes the memory of its regions as its
/// predecessor left it and creates none past it at its start ([`plane_segments`]).
///
/// Agreed over `host`, whose ranks create the same segments of their regions: when one of them
/// replaces a process, they all start as replacements.
///
/// # Errors
///
/// The Storage Server's refusal, or a host group that cannot agree.
pub(crate) fn replaces(client: &StorageClient, device: DeviceId, host: &HostGroup) -> Result<bool> {
    let (quota, _) = client.usage(device)?;
    let replaces = client.replaces(&quota)?;

    // The fewest over the group of 0 for a rank that replaces a process and 1 for one that does
    // not: 0 when any of them does.
    let agreed = host
        .all_reduce_min(&[i64::from(!replaces)])
        .context("agreeing whether the ranks replace processes of their epoch")?;
    Ok(agreed[0] == 0)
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

    let mut first = 0;
    let mut past = Vec::new();
    let mut stated = Vec::new();
    for mut part in split {
        if first >= covered {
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

/// The mappings of device storage the CUDA driver grants one process, an allocation mapped for
/// `n` devices taking `n` of them: the mapping past the last is refused as out of memory
/// (`cuMemSetAccess`) whatever the devices hold. Measured on GB200: a process mapped 130,703
/// allocations of 2 MiB, each for four devices, and was refused the next.
const PROCESS_MAPPINGS: u64 = 1 << 19;

/// The share of [`PROCESS_MAPPINGS`] the KV caches of a process's devices take: the rest maps
/// their weights, graph pools, buffers and the libraries' own storage.
const CACHE_MAPPINGS: u64 = PROCESS_MAPPINGS / 2;

/// The bytes of each allocation of a cache plane on a device of `total` bytes and an allocation
/// granularity of `granularity` bytes, in a process whose `served` devices each map a cache whose
/// every allocation is mapped for `reach` devices: the granularity times the fewest power of two
/// whose allocations of every device's cache, a device's bytes each at the most, take at most
/// [`CACHE_MAPPINGS`] mappings.
fn segment_bytes(granularity: u64, total: u64, (served, reach): (u64, u64)) -> u64 {
    let granularity = granularity.max(1);
    let allocations = (CACHE_MAPPINGS / (served.max(1) * reach.max(1))).max(1);
    let multiple = total
        .div_ceil(allocations)
        .div_ceil(granularity)
        .next_power_of_two();

    granularity * multiple
}

/// The size and alignment unit of the exportable allocations of `device`, which a pool's mapping
/// and a segment's every part take whole.
pub(crate) fn granularity(device: DeviceId) -> Result<u64> {
    let granularity = platform::DeviceAllocation::granularity(device)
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
/// An unstated cache dtype is the model's own activation dtype, which is what its layers compute
/// in until the deployment asks for a narrower cache. A model whose activations have no cache
/// element type cannot have its pool laid out, and says so rather than taking the nearest.
pub(super) fn cache_dtype(
    activations: DType,
    stated: Option<proto::request::PrefixCacheDtype>,
) -> Result<proto::request::PrefixCacheDtype> {
    if let Some(dtype) = stated {
        return Ok(dtype);
    }
    match activations {
        DType::BF16 => Ok(proto::request::PrefixCacheDtype::BFloat16),
        DType::F16 => Ok(proto::request::PrefixCacheDtype::Float16),
        DType::F32 => Ok(proto::request::PrefixCacheDtype::Float32),
        DType::F8E4M3 => Ok(proto::request::PrefixCacheDtype::Float8E4m3Fn),
        other => {
            bail!("this build lays out no KV cache in a model whose activations are {other:?}")
        }
    }
}

/// The element types the arena stores the fields of `contexts` kept at every position in, per
/// context kind ([`Stored`]): the type the deployment states for the kind
/// (`kv_cache_config.dtypes`), else its cache element type (`kv_cache_config.dtype`), else the
/// model's `activations`' ([`cache_dtype`]).
///
/// A context that holds the model's own encoding (`evoserve::context::Context::encoded`, such as
/// DeepSeek-V4.1's compact MXFP8/NVFP4 planes in BF16 containers) keeps its declared types,
/// which its kernels address its pages by, whatever the deployment states
/// (`crate::memory::pool::layout`). A deployment that states another type for its kind states
/// a representation those fields cannot take, so it is refused here, before the arena is laid
/// out, naming the option, rather than served in a cache that ignores it.
///
/// # Errors
///
/// As [`cache_dtype`]; and a type stated for an encoded context's kind other than the declared
/// type of a field it keeps at every position.
pub(crate) fn stored_types(
    contexts: &[ContextLayout],
    activations: DType,
    kv: &proto::config::KvCacheConfig,
) -> Result<Stored> {
    let wire = |dtype: proto::request::PrefixCacheDtype| ops::abi::from_wire(dtype.dtype());
    let stored = Stored {
        default: wire(cache_dtype(activations, kv.dtype)?),
        kinds: kv
            .dtypes
            .iter()
            .map(|(kind, dtype)| (*kind, wire(*dtype)))
            .collect(),
    };

    for context in contexts.iter().filter(|context| context.encoded) {
        let kind = context.kind();
        let Some(stated) = kv.dtype_of(kind) else {
            continue;
        };
        let option = match kv.dtypes.contains_key(&kind) {
            true => format!("kv_cache_config.dtypes.{}", kind.name()),
            false => "kv_cache_config.dtype".to_owned(),
        };
        let required = wire(stated);

        // The fields of the context's first layer: every layer keeps the same ones.
        let fields = context.fields.first().into_iter().flatten();
        let mut every_position = fields
            .zip(&context.strides)
            .filter(|&(_, &every)| every <= 1)
            .map(|(field, _)| field);
        if let Some(field) = every_position.find(|field| field.dtype != required) {
            bail!(
                "{option} `{stated}` cannot store the model's context `{}`: its field `{}` holds \
                 the model's own encoding in {} elements, which its kernels address it by; state \
                 no {option} for this model, or that type",
                context.name,
                field.name,
                ops::abi::name(field.dtype)
            );
        }
    }

    Ok(stored)
}

impl ModelRunner {
    /// The config of the rank's runner of `model` (step 7): the phases its buckets serve
    /// (`StepRunner::served_phases`), the rank's request slots, pages and longest sequence, and
    /// the candidates a scored row reports.
    ///
    /// # Errors
    ///
    /// None at present: the config follows from the rank's buckets and the deployment.
    pub(crate) fn causal_config(&self, model: &crate::package::PackageModel) -> Result<StepConfig> {
        // A model of no token step is served by a media runner, whose config states its calls.
        if !super::media::computes_tokens(model) {
            return self.media_config();
        }
        Ok(StepConfig {
            functions: StepRunner::served_functions(&self.buckets, model),
            buckets: self.buckets.clone(),
            slots: self.slots(),
            page_size: self.page_tokens(),
            max_kv_len: self.engine_config().model.max_model_len,
            candidates: self.engine_config().max_logprobs,
        })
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
    use crate::memory::context::{ContextLayout, StateField};
    use storage::Segment;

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

    /// A process of one device maps each arena allocation once and takes one granularity a
    /// segment; a process of four GB200s that reach each other maps each four times on each of
    /// four arenas, and takes the fewest power of two of granularities whose mappings of four
    /// whole devices stay within the arenas' share of the driver's: eight, where one granularity
    /// would take 1.5 million of the driver's 524,288.
    #[test]
    fn a_cache_allocation_keeps_the_process_s_caches_within_the_driver_s_mappings() {
        const GB200: u64 = 197_897_748_480;
        let mappings = |bytes: u64, devices: u64| devices * devices * GB200.div_ceil(bytes);

        assert_eq!(segment_bytes(GRANULARITY, GB200, (1, 1)), GRANULARITY);
        assert!(mappings(GRANULARITY, 4) > PROCESS_MAPPINGS);

        let four = segment_bytes(GRANULARITY, GB200, (4, 4));
        assert_eq!(four, 8 * GRANULARITY);
        assert!(mappings(four, 4) <= CACHE_MAPPINGS);
        assert!(mappings(four / 2, 4) > CACHE_MAPPINGS);
    }

    /// A unit of the arena costs its bytes and the written flags of its pages; the start makes
    /// those flags for every unit and creates the whole segments the rest holds.
    #[test]
    fn the_start_creates_the_whole_segments_the_quota_holds_beside_the_per_page_state() {
        let layout = layout(None);
        let (unit, cost) = arena_unit(&layout, GRANULARITY);
        // A 2 MiB unit holds 32 pages of 64 KiB, a written flag each.
        assert_eq!((unit, cost), (GRANULARITY, GRANULARITY + 32));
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
}
