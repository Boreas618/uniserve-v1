//! A rank's device memory: its cache's layout and capacity, and the division
//! of the GPU's quota among its storages (the architecture documentation, steps 5-6 and
//! 11-16).
//!
//! A rank divides what its GPU's quota leaves it once its weights are mapped, from figures that
//! are stated or measured by then (`crate::memory::division`): the process's own bytes, the
//! graph regions and shadow regions the runners' profile runs state, the expert transport of a
//! union member, on a rank that encodes images its region of encoder outputs and its causal
//! runner's feature buffer, and the storages its request slots and its cache's tables take,
//! within its own share of the GPU (its worker group's `mem_fraction_static`). The request slots
//! are the deployment's running requests, or as many as the share holds beside the rest and the
//! cache's fewest units when fewer fit (`division::request_slots`). The cache's planes take what
//! remains, in whole units agreed over the rank's host group and rounded to whole segments: the
//! memory of the buffer pool's region is the segments the ranks map or create once the session is
//! open.
//!
//! A model that keeps a recurrent state per request keeps it in the same pool: a block of the
//! state group is units of the planes (`CacheLayout::state_units`), and a running request holds
//! its live block and, in a deployment that speculates, the blocks of a verification
//! (`crate::batch::cache::state_blocks`). The division counts those blocks of every request slot
//! as part of a slot's cost, and the pool's fewest units hold them beside the cache's.
//!
//! The region is numbered for what the quota holds as if the rank's epoch served the GPU alone,
//! and the division counts the process as it is before the warm-up, whose instantiated graphs and
//! library state the warm process adds (the architecture documentation, "The process a
//! division counts"). The start creates, before the warm-up, the whole segments of that numbering
//! the quota holds free now ([`first_units`]): the step reads its cache from storage mapped before
//! the warm-up, which keeps the decode step at its device time (a step that reads planes mapped
//! after the warm-up was measured about 6 % slower on a GB200, for a reason not established:
//! the architecture documentation). The warm-up's growth lies outside the quota meanwhile; once
//! warm, the rank gives back the tail segments that no longer fit beside its warm process,
//! reserves it, and an epoch beside a draining predecessor of another layout grows into that
//! epoch's memory by `Grow` as it drains.

use std::sync::Arc;

use crate::memory::allocation::Storage;
use crate::memory::client::{StorageClient, quota_limit};
use crate::memory::context;
use crate::memory::division;
use crate::memory::pool::segments::{self, PlaneSegment};
use crate::memory::pool::{ATTENTION_WORKSPACE_BYTES, CacheLayout, KvCacheConfig};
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
    /// (`Graphs::peak`).
    pub(crate) graph: u64,
    /// The runner's shadow region (`Graphs::shadow_peak`). The scratch pages of its paired
    /// forwards lie beside it in the scratch pool, in the extents of the device's pools
    /// ([`ModelRunner::pools`]).
    pub(crate) shadow: u64,
    /// The bytes of host values one replay copies (`Graphs::input_peak`).
    pub(crate) inputs: u64,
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
    /// Each KV cache allocation is mapped for `device` and every cross-group peer that reaches its
    /// KV cache ([`Self::kv_peers`]), and every device the process serves maps a cache of its own,
    /// so a process of `d` devices takes `d · reach` mappings for each allocation size of cache:
    /// one granularity is the allocation of a single-group process of one device, and four
    /// same-group devices of 186 GB each (`reach = 1`) take 4 MiB rather than 16 MiB. A segment
    /// (`memory::pool::segments`) is the fewest units whose part of each column fills one such
    /// allocation across both value planes and (when present) index keys.
    ///
    /// # Errors
    ///
    /// When the driver cannot state the device's granularity, its bytes or its KV peers.
    pub(crate) fn segment_granularity(&self, device: DeviceId) -> Result<u64> {
        let granularity = granularity(device)?;
        let served = self.launch.devices.len().max(1) as u64;
        let reach = 1 + self.kv_peers(device)?.len() as u64;
        let total = device
            .total_memory()
            .with_context(|| format!("reading device {}'s bytes", device.0))?;

        Ok(segment_bytes(granularity, total, (served, reach)))
    }

    /// The buffer-pool device region name for this rank's KV cache units, matching
    /// [`super::layout::units_region`]. Returns `None` for dedicated expert groups that belong to
    /// no scheduler.
    fn units_region(&self, layout: &CacheLayout) -> Result<Option<String>> {
        let config = self.engine_config();
        let groups = &config.parallel.worker_groups;
        let (numbers, schedulers) =
            super::layout::group_numbers(groups, config.parallel.data_parallel_size.get())?;
        let Some(index) = groups.iter().position(|group| group.id.0 == self.group) else {
            return Ok(None);
        };
        let group_id = numbers[index];
        let Some(scheduler) = schedulers
            .iter()
            .position(|listed| listed.contains(&group_id))
        else {
            return Ok(None);
        };
        Ok(Some(super::layout::units_region(
            scheduler, layout, config,
        )?))
    }

    /// The layout of the rank's cache for `model` (step 5): one attention group of the model's
    /// layers, the state group of a model that keeps a recurrent state, the index keys its
    /// attention reads when it states them, and the draft group of the drafter the checkpoint
    /// carries and the rank's split loads ([`ModelRunner::drafter_cache`]).
    ///
    /// # Errors
    ///
    /// A cache the model's shape cannot lay out, or a cache element type the model's activations
    /// have none of.
    pub(crate) fn cache_layout(&self, model: &crate::package::PackageModel) -> Result<CacheLayout> {
        let contexts = model.contexts();
        let (layers, kv_heads, head_dim, index_keys) = context::pages(&contexts)
            .context("the model declares no context of its attention layers' keys and values")?;
        let kv = &self.engine_config().kv_cache;
        let dtype = cache_dtype(model.dtype(), kv.dtype)?;

        // A model that declares an overwritten context adds the state group its checkpoints
        // fill, laid out over every layer of its overwritten contexts.
        let state = context::state_layers(&contexts);
        let layout = if state.is_empty() {
            CacheLayout::dense(self.page_tokens(), layers, kv_heads, head_dim, dtype)
        } else {
            CacheLayout::hybrid(
                self.page_tokens(),
                layers,
                kv_heads,
                head_dim,
                dtype,
                &state,
            )
            .context("describing the model's KV cache and recurrent state")?
        };

        // A model whose attention reads the tokens an indexer selects keeps their index keys
        // beside its keys and values.
        let layout = match index_keys {
            Some(keys) => layout
                .with_index_keys(keys)
                .context("describing the model's index keys")?,
            None => layout,
        };

        // Secondary appended contexts (such as embedded MTP/DSpark KV layers) share the same
        // unit pool as spanned attention groups with their own pooled page tables.
        let mut layout = layout;
        for (name, (layers, kv_heads, head_dim, _)) in
            context::all_pages(&contexts).into_iter().skip(1)
        {
            layout = layout
                .with_appended(name, layers, kv_heads, head_dim)
                .with_context(|| format!("describing the model's appended context `{name}`"))?;
        }

        layout.validated().context("checking the KV cache's layout")
    }

    /// The cache of `layout` with `units` units, the padding unit included, made of `segments` on a
    /// device (`None` for planes that are not split): the rank's request slots, and rows of the
    /// pages a request of the model's length holds (step 6).
    pub(crate) fn cache_config(
        &self,
        layout: Arc<CacheLayout>,
        units: u32,
        segments: Option<Vec<PlaneSegment>>,
    ) -> KvCacheConfig {
        let width = self
            .engine_config()
            .model
            .max_model_len
            .div_ceil(self.page_tokens());

        KvCacheConfig {
            layout,
            units,
            slots: self.slots(),
            width,
            segments,
            workspace_bytes: ATTENTION_WORKSPACE_BYTES,
        }
    }

    /// The units of the pool one running request's state blocks take on a cache of `layout`:
    /// its live block and a verification's blocks in a deployment that speculates
    /// (`crate::batch::cache::state_blocks`), each of the layout's state units; zero for a
    /// model that keeps no recurrent state.
    pub(crate) fn slot_state_units(&self, layout: &CacheLayout) -> u32 {
        let drafts = self.engine_config().speculative.num_draft_tokens;

        layout.state_units() * crate::batch::cache::state_blocks(drafts)
    }

    /// The bytes the graph pool and the scratch pool of `device` map for runners of `peaks` over
    /// a cache of `layout` (step 13): each runner's region and shadow region (the causal runner's,
    /// the first, beside the scratch page set of `config` over `cache`, and a vision runner's), in
    /// the whole extents the device's pools map.
    ///
    /// # Errors
    ///
    /// When the device states no pool granularity.
    pub(crate) fn pools(
        &self,
        device: DeviceId,
        (_config, _layout, _width): (&StepConfig, &CacheLayout, u32),
        peaks: &[Peaks],
    ) -> Result<(u64, u64)> {
        let granularity = pool_granularity(device)?;
        let regions: Vec<u64> = peaks.iter().map(|peaks| peaks.graph).collect();
        Ok(division::pool_bytes(granularity, &regions, &[]))
    }

    /// The device bytes the storages of `slots` request slots take on this rank, serving `model`
    /// over a cache of `layout`, as a runner of that many slots states them (steps 6-7): each
    /// slot's state and the outputs a speculating runner keeps (`StepRunner::slot_bytes`,
    /// `StepRunner::kept_bytes`), and the cache's pooled page tables and the rest it keeps
    /// beside its planes (`KvCacheConfig::fixed_bytes`). The state blocks a slot's request holds
    /// in the pool are not in it ([`Self::divide_unreserved`]).
    ///
    /// # Errors
    ///
    /// A runner config the model refuses.
    pub(crate) fn slot_storage(
        &self,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        slots: u32,
    ) -> Result<u64> {
        let runner = self.with_slots(slots);
        let least = fewest_units(layout);
        let config = runner.causal_config(model, layout, least)?;

        let state = StepRunner::slot_bytes(&config, model)?;
        let tables = runner
            .cache_config(Arc::clone(layout), least, None)
            .fixed_bytes();
        Ok(state + tables)
    }

    /// The request slots and the units of the cache planes on `device` (steps 11-12 and 14-15)
    /// with the units of them the rank's start creates: `(slots, (units, first))`.
    ///
    /// `regions` are the `(name, bytes)` of the rank's regions that do not grow with the request
    /// slots, made at its start: its graph and scratch pools ([`Self::pools`]) and, on a rank that
    /// encodes images, its region of encoder outputs (which the resident pool holds) and its
    /// causal runner's feature buffer, and the expert transport of a union member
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
        let (unreserved, quota, listing) = unreserved_with_listing(client, device, share, tables)?;
        let region_name = self.units_region(layout)?;
        let shared = shares_existing_region(
            &listing,
            &quota,
            client.deployment(),
            client.epoch(),
            region_name.as_deref(),
        );

        self.divide_unreserved(
            unreserved,
            granularity,
            host,
            model,
            layout,
            regions,
            shared,
        )
    }

    /// Computes whether the rank's GPU quota holds less than its division requires at the fewest
    /// ([`room::fewest`]), returning `Some((gpu_uuid, wanted_bytes))` when the serving epoch must
    /// make room and `None` when the quota already holds enough.
    ///
    /// When the host's buffer pool already holds live blocks in this rank's exact KV region and
    /// another epoch retains KV segments on this GPU, startup will map those shared segments
    /// rather than creating a new KV segment, so redundant KV-plane bytes are omitted from the
    /// startup floor. Whenever a serving predecessor's warm process reservation exceeds this
    /// rank's cold process and the predecessor's tail KV segments can cover the delta, the room
    /// ask includes that warm-process headroom upfront so `MakeRoom` runs once before `open_ranks`
    /// while the predecessor is still the sole retainer.
    ///
    /// # Errors
    ///
    /// The quota, the device or NVML that cannot be read.
    #[expect(
        clippy::too_many_arguments,
        reason = "division room check takes each owner's figure explicitly without bundling unrelated state"
    )]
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
        let ((held, kept), listing) = client.scope_bytes_and_listing(device)?;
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

        let region_name = self.units_region(layout)?;
        let shared = shares_existing_region(
            &listing,
            &quota,
            client.deployment(),
            epoch,
            region_name.as_deref(),
        );
        let fewest = if shared {
            let slots = self.bounded_slots(alone, model, layout, regions);
            let storage = self.slot_storage(model, layout, slots)?;
            regions
                .iter()
                .fold(storage, |sum, (_, bytes)| sum.saturating_add(*bytes))
        } else {
            self.fewest_bytes(alone, granularity, model, layout, regions)?
        };

        let pred_process = predecessor_process_bytes(&quota, epoch);
        let warm_growth = pred_process.saturating_sub(process);
        let measured = crate::process::binding::Room::of(&quota, memory.free, epoch);
        let measured_room = measured.quota.min(measured.free);
        let releasable = releasable_other_segments(&quota, epoch);
        let warm_target = fewest.saturating_add(warm_growth).min(alone.max(fewest));
        let target = if warm_target > fewest {
            let wanted_warm = client.room_needed(&quota, kept, process, warm_target)?;
            if measured_room.saturating_add(releasable) >= wanted_warm {
                warm_target
            } else {
                fewest
            }
        } else {
            fewest
        };
        if now >= target || now >= alone {
            return Ok(None);
        }

        // Compute the absolute room the serving epoch must leave so `division::unreserved` reaches
        // `target`, accounting for `process` even when `now` saturated at 0.
        let wanted = client.room_needed(&quota, kept, process, target)?;
        let lacking = wanted.saturating_sub(measured_room);
        let gpu = device.uuid()?.0;
        tracing::info!(
            device = device.0,
            now,
            fewest,
            target,
            shared,
            process,
            pred_process,
            warm_growth,
            wanted,
            lacking,
            "the GPU's quota holds less than the rank's division takes: it asks for room"
        );
        Ok(Some((gpu, wanted)))
    }

    /// Bounds the deployment's request slots to what `alone` holds beside `regions` and the
    /// cache's fewest units, counting each slot's recurrent state blocks in the pool; falls back
    /// to 1 slot when `alone` cannot hold even one.
    fn bounded_slots(
        &self,
        alone: u64,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
    ) -> u32 {
        let least = fewest_units(layout);
        let slot_units = self.slot_state_units(layout);
        let state_bytes = u64::from(slot_units).saturating_mul(layout.unit_bytes);
        division::remainder(
            alone,
            regions,
            u64::from(least),
            &[("cache's fewest units", layout.unit_bytes)],
        )
        .ok()
        .and_then(|left| {
            division::request_slots(self.slots(), left, |slots| {
                let blocks = u64::from(slots).saturating_mul(state_bytes);
                Ok::<u64, anyhow::Error>(
                    self.slot_storage(model, layout, slots)?
                        .saturating_add(blocks),
                )
            })
            .ok()
        })
        .unwrap_or(1)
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
        let least = fewest_units(layout);
        let slot_units = self.slot_state_units(layout);
        let slots = self.bounded_slots(alone, model, layout, regions);

        let storage = self.slot_storage(model, layout, slots)?;
        let blocks = slots.saturating_mul(slot_units);

        // The units the rank numbers from what the quota leaves its epoch alone, before its host
        // group agrees on its ranks' fewest: at least the agreed units, so the planes made for
        // every unit are bounded from above.
        let fixed = regions
            .iter()
            .fold(storage, |sum, (_, bytes)| sum.saturating_add(*bytes));
        let mut units = u32::try_from(alone.saturating_sub(fixed) / layout.unit_bytes.max(1))
            .unwrap_or(u32::MAX);
        if let Some(tokens) = self.engine_config().kv_cache.max_tokens {
            let capacity = u32::try_from(
                layout
                    .token_units(tokens.get())
                    .saturating_add(u64::from(blocks)),
            )
            .unwrap_or(u32::MAX);
            units = units.min(capacity);
        }
        let units =
            segments::segmented_units(units, layout.plane_bytes, layout.index_bytes(), granularity);
        let split = layout.split_bytes();
        let start_units = least.saturating_add(slot_units);
        let initial_segments = startup_segment_bytes(units, start_units, layout, granularity);
        Ok(room::fewest(
            regions,
            storage,
            (start_units, layout.unit_bytes),
            (
                units,
                layout.unit_bytes.saturating_sub(split),
                initial_segments,
            ),
        ))
    }

    /// [`Self::divide`] over the bytes the GPU's quota leaves the rank, `(now, alone)` as
    /// [`unreserved`] states them, for a device of multiples of the allocation granularity `granularity`:
    /// the fixed `regions` (the graph and scratch pools, the expert transport, and on a rank that
    /// encodes images its encoder outputs and image features) are taken out, then the request
    /// slots', and the cache's planes take the rest.
    ///
    /// When `shared_region` is true, another epoch already holds live blocks in this rank's exact
    /// KV region on the host, so startup maps existing shared segments rather than requiring
    /// `start_units` of newly allocated KV memory out of `now`.
    ///
    /// # Errors
    ///
    /// As [`Self::divide`], but for the measurements.
    #[expect(
        clippy::too_many_arguments,
        reason = "quota division takes each owner's figure explicitly without bundling unrelated state"
    )]
    pub(crate) fn divide_unreserved(
        &self,
        (now, alone): (u64, u64),
        granularity: u64,
        host: &HostGroup,
        model: &crate::package::PackageModel,
        layout: &Arc<CacheLayout>,
        regions: &[(&'static str, u64)],
        shared_region: bool,
    ) -> Result<(u32, (u32, u32))> {
        // The pools, the slots' fixed storages, and (for a fresh region) one active request's
        // cache floor are made at the start, so they fit what the quota holds now; the cache
        // planes—including every slot's recurrent state blocks—are numbered for what the quota
        // holds the epoch alone and grown by `Grow` as a predecessor drains.
        let least = fewest_units(layout);
        let slot_units = self.slot_state_units(layout);
        let state_bytes = u64::from(slot_units).saturating_mul(layout.unit_bytes);
        let start_units = if shared_region {
            0
        } else {
            least.saturating_add(slot_units)
        };
        let left_now = division::remainder(
            now,
            regions,
            u64::from(start_units),
            &[("cache's fewest units", layout.unit_bytes)],
        )?;
        let slots_now = division::request_slots(self.slots(), left_now, |slots| {
            self.slot_storage(model, layout, slots)
        })?;
        let left_alone = division::remainder(
            alone,
            regions,
            u64::from(least),
            &[("cache's fewest units", layout.unit_bytes)],
        )?;
        // A slot of a model that keeps a recurrent state costs its state blocks in the cache pool
        // (`alone`) beside its fixed startup storages (`now`).
        let slots = division::request_slots(slots_now, left_alone, |slots| {
            let blocks = u64::from(slots).saturating_mul(state_bytes);
            Ok::<u64, anyhow::Error>(
                self.slot_storage(model, layout, slots)?
                    .saturating_add(blocks),
            )
        })?;
        let slots = host
            .all_reduce_min(&[i64::from(slots)])
            .context("agreeing the request slots of the ranks")?[0];
        let slots = u32::try_from(slots).context("a negative count of request slots was agreed")?;

        let storage = self.slot_storage(model, layout, slots)?;
        let regions: Vec<(&str, u64)> = regions
            .iter()
            .copied()
            .chain([("request slots", storage)])
            .collect();
        let remainder = division::remainder(now, &regions, 0, &[])?;
        let whole = division::remainder(alone, &regions, 0, &[])?;

        // A stated token capacity is the attention pages' units; the slots' state blocks lie in
        // the pool beside them, and so do they among the pool's fewest units.
        let blocks = slots.saturating_mul(slot_units);
        let capacity = self
            .engine_config()
            .kv_cache
            .max_tokens
            .map(|tokens| layout.token_units(tokens.get()))
            .map(|units| units.saturating_add(u64::from(blocks)));
        let units = division::cache_units(
            whole,
            layout.unit_bytes,
            u64::from(least).saturating_add(u64::from(blocks)),
            capacity,
            host,
        )?;

        // Whole segments, each the fewest units that fill multiples of the allocation granularity of every column's
        // allocation across both value planes and (when present) index keys: what a start, a grow
        // and a wake create and a release gives back, so the region numbers what the quota holds
        // less under one segment.
        let units =
            segments::segmented_units(units, layout.plane_bytes, layout.index_bytes(), granularity);
        if segments::segment_layout(units, layout.plane_bytes, layout.index_bytes(), granularity)
            .is_none()
        {
            bail!(
                "a cache of {units} units of {} plane bytes and {} index bytes holds no segment \
                 of whole multiples of the {granularity}-byte allocation granularity, and a \
                 device KV region's memory is the segments its ranks create",
                layout.plane_bytes,
                layout.index_bytes()
            );
        }

        // Every rank of a region creates the same segments of it before its warm-up: every whole
        // segment the quota holds now beside the process measured before the warm-up. The
        // warm-up then grows the process outside the quota, and once warm the rank gives back the
        // tail segments that no longer fit beside it (`epoch::keep_warm_segments`).
        let first = first_units(units, layout, granularity, remainder);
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

/// Returns whether another epoch already holds live blocks in `region_name` on this host and
/// retains at least one KV cache segment on this GPU.
///
/// Checking `listing.buffer_pools` for live blocks under the exact `units_region` digest guarantees
/// zero false positives across layout changes (which produce a distinct region name). When the
/// predecessor is completely idle with zero cached blocks, `BufferPoolListing.blocks` is empty and
/// this conservatively returns `false`.
fn shares_existing_region(
    listing: &storage::Listing,
    quota: &storage::Quota,
    deployment: &str,
    epoch: u64,
    region_name: Option<&str>,
) -> bool {
    let Some(region_name) = region_name else {
        return false;
    };
    let region_live = listing.buffer_pools.iter().any(|pool| {
        pool.deployment == deployment
            && pool
                .blocks
                .iter()
                .any(|block| block.region == region_name && block.blocks > 0)
    });
    if !region_live {
        return false;
    }
    quota.reservations.iter().any(|reservation| {
        reservation.item == storage::Item::CacheSegment
            && reservation.epochs.iter().any(|&holder| holder != epoch)
    })
}

/// Largest `Item::Process` reservation held by another epoch on this GPU (the serving predecessor's
/// warm process size), or `0` on a fresh start or single-epoch relaunch.
fn predecessor_process_bytes(quota: &storage::Quota, epoch: u64) -> u64 {
    quota
        .reservations
        .iter()
        .filter(|reservation| {
            reservation.item == storage::Item::Process && !reservation.epochs.contains(&epoch)
        })
        .map(|reservation| reservation.bytes)
        .max()
        .unwrap_or(0)
}

/// Total device bytes of tail KV cache segments (`ordinal > 0`) held solely by other epochs on
/// this GPU that `MakeRoom` can release without disturbing segment 0.
fn releasable_other_segments(quota: &storage::Quota, epoch: u64) -> u64 {
    quota
        .reservations
        .iter()
        .filter(|reservation| {
            reservation.item == storage::Item::CacheSegment
                && reservation
                    .segment
                    .is_some_and(|segment| segment.ordinal > 0)
                && !reservation.epochs.contains(&epoch)
        })
        .map(|reservation| reservation.bytes)
        .sum()
}

/// The bytes of the initial split-plane segments (value planes and, when present, index keys)
/// needed at startup for a cache of `units` units to cover `start_units` (the padding unit, one
/// page per group, and one running request's working state blocks): at least one segment, and
/// enough whole segments to hold `start_units`, capped at the cache's segment count.
fn startup_segment_bytes(
    units: u32,
    start_units: u32,
    layout: &CacheLayout,
    granularity: u64,
) -> u64 {
    let split = layout.split_bytes();
    segments::segment_layout(units, layout.plane_bytes, layout.index_bytes(), granularity).map_or(
        0,
        |(count, per_segment)| {
            let needed = start_units
                .div_ceil(per_segment.max(1))
                .clamp(1, count.max(1));
            u64::from(needed)
                .saturating_mul(u64::from(per_segment))
                .saturating_mul(split)
        },
    )
}

/// The units of a cache of `units` units laid out in `layout`, split into segments of whole
/// `granularity`-byte multiples of the allocation granularity, that `remainder` bytes hold now: the
/// planes that are not split (flags and FP8 scales) are made for every unit at once, and of the
/// split planes (values and, when present, index keys) the segments from the first on, as many
/// whole ones as the rest holds. Zero when the unsplit planes do not fit, or the cache does not
/// split.
pub(crate) fn first_units(
    units: u32,
    layout: &CacheLayout,
    granularity: u64,
    remainder: u64,
) -> u32 {
    let Some((count, per_segment)) =
        segments::segment_layout(units, layout.plane_bytes, layout.index_bytes(), granularity)
    else {
        return 0;
    };

    // One unit of the split planes over every column, which its segment holds; the rest of a
    // unit's bytes is in planes that are not split.
    let split = layout.split_bytes();
    let unsplit = u64::from(units) * layout.unit_bytes.saturating_sub(split);
    let segment = (u64::from(per_segment) * split).max(1);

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
    Ok(unreserved_with_listing(client, device, share, tables)?.0)
}

/// [`unreserved`] returning the fetched [`storage::Quota`] and [`storage::Listing`] alongside the
/// `(now, alone)` bounds so [`ModelRunner::divide`] avoids a second `list()` RPC.
fn unreserved_with_listing(
    client: &StorageClient,
    device: DeviceId,
    share: f64,
    tables: u64,
) -> Result<((u64, u64), storage::Quota, storage::Listing)> {
    // What the process holds beside its pools and the server's storages. The weight store waits
    // for each copy of the load before it returns, so the figure counts the load's work. A
    // communicator states no bytes NVML attributes to no process (`ops::Group`), so NVML's
    // figure is taken whole; process-owned VMM tables (`tables`, e.g. `load/dummy` weights) may
    // not appear in NVML's compute-process figure and are added explicitly.
    let nvml = platform::Nvml::init().context("opening NVML")?;
    let process = division::process_bytes(&nvml, device, 0, 0)?.saturating_add(tables);

    let (quota, _) = client.usage(device)?;
    let ((held, kept), listing) = client.scope_bytes_and_listing(device)?;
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
    Ok(((now.min(own), alone.min(own)), quota, listing))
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
    (plane_bytes, index_bytes): (u64, u64),
    granularity: u64,
    table: &[(storage::Segment, u32, u32)],
) -> Result<(Vec<PlaneSegment>, Segments)> {
    let mapped = segments::of_table(table)?;
    let covered = segments::units(&mapped);
    if covered > units {
        bail!("the region's segment table covers {covered} units of a cache of {units}");
    }
    let split = segments::own(epoch, units, plane_bytes, index_bytes, granularity).with_context(
        || {
            format!(
                "a region of {units} units of {plane_bytes} plane bytes and {index_bytes} index \
                 bytes a column holds no segment of whole multiples of the {granularity}-byte \
                 allocation granularity"
            )
        },
    )?;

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
/// allocation of the graph and scratch pools takes whole (`platform::Allocator::granularity`).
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

/// The fewest units a cache of `layout` serves with: the padding unit and one page of every cache
/// group, the state group's page being one state block.
pub(crate) fn fewest_units(layout: &CacheLayout) -> u32 {
    layout.fewest_units()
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

impl ModelRunner {
    /// The config of the rank's runner of `model` over a cache of `layout` with `units` units
    /// (step 7): the phases its buckets serve (`StepRunner::served_phases`), the rank's
    /// request slots, pages and longest sequence, the candidates a scored row reports, the
    /// scratch page set of its paired forwards, a speculating deployment's drafts, and the draft
    /// pool of a cache that lays the draft cache out, which a kernel generation of other drafts
    /// verifies over whether or not the epoch speculates.
    ///
    /// The scratch page set is one set the rows of a paired forward share,
    /// `ceil(T / page) + R` pages for the `T` tokens and `R` rows of the largest bucket
    /// and for a model that keeps a recurrent state a state block for each of the `R` rows
    /// (`StepRunner::scratch_pages`); a batch whose rows' contexts need more is not
    /// compared.
    ///
    /// # Errors
    ///
    /// A speculating deployment whose cache keeps no draft group.
    pub(crate) fn causal_config(
        &self,
        model: &crate::package::PackageModel,
        layout: &CacheLayout,
        _units: u32,
    ) -> Result<StepConfig> {
        let drafts = self.engine_config().speculative.num_draft_tokens;
        // A state field's frames are the cells its bytes fill (`CacheLayout::state`).
        let state_class = layout
            .state_group()
            .map(|group| u8::try_from(group).context("more cache groups than a session numbers"))
            .transpose()?;
        let state_frames = layout.state_frames();
        let state_units = layout.state_units();

        Ok(StepConfig {
            functions: StepRunner::served_functions(&self.buckets, model),
            buckets: self.buckets.clone(),
            slots: self.slots(),
            page_size: self.page_tokens(),
            max_kv_len: self.engine_config().model.max_model_len,
            candidates: self.engine_config().max_logprobs,
            drafts,
            state_class,
            state_frames,
            state_units,
        })
    }
}

/// The units of a product buffer of `slots` request slots whose slots' parts take `slot_units`
/// each: one unit for a rank that backs no product kind, whose slots take none.
pub(super) fn buffer_units(slot_units: u64, slots: u32) -> Result<u32> {
    let units = match slot_units {
        0 => 1,
        units => units.saturating_mul(u64::from(slots)),
    };
    u32::try_from(units).context("a product buffer of more units than u32")
}

#[cfg(test)]
mod tests {
    use crate::memory::context::StateField;
    use proto::request::PrefixCacheDtype;
    use storage::Segment;

    use super::*;

    /// The allocation granularity of the devices the tests split caches for.
    const GRANULARITY: u64 = 2 << 20;

    /// A dense cache of four layers whose planes take 32 KiB a unit, so 64 units fill one allocation granularity:
    /// 1024 units split into sixteen segments of 64.
    fn layout() -> CacheLayout {
        CacheLayout::dense(64, 4, 2, 128, PrefixCacheDtype::BFloat16)
    }

    /// The bytes one unit of the value planes takes, which its segment holds.
    fn values(layout: &CacheLayout) -> u64 {
        2 * u64::from(layout.columns) * layout.plane_bytes
    }

    /// A process of one device maps each cache allocation once and takes one granularity a
    /// segment's column; a process of four GB200s that reach each other maps each four times on
    /// each of four caches, and takes the fewest power of two of granularities whose mappings of
    /// four whole devices stay within the caches' share of the driver's: eight, where one
    /// granularity would take 1.5 million of the driver's 524,288.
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

    #[test]
    fn the_start_creates_the_whole_segments_the_quota_holds_beside_the_unsplit_planes() {
        let layout = layout();
        let unsplit = 1024 * (layout.unit_bytes - values(&layout));
        let segment = 64 * values(&layout);

        // Three segments and most of a fourth fit beside the planes that are made whole: what is
        // left is less than one segment, one allocation granularity of each column's allocation.
        assert_eq!(
            first_units(1024, &layout, GRANULARITY, unsplit + 4 * segment - 1),
            192
        );
        // A quota that holds every segment holds the whole cache, and never more.
        assert_eq!(
            first_units(1024, &layout, GRANULARITY, unsplit + 20 * segment),
            1024
        );
        // The unsplit planes are made for every unit, or the start holds no segment at all.
        assert_eq!(first_units(1024, &layout, GRANULARITY, unsplit - 1), 0);
    }

    /// A hybrid cache keeps its recurrent state in blocks of the pool's own units: a block holds
    /// every recurrent layer's field across the planes of its units, and the fewest units the
    /// cache serves with count one such block beside the padding unit and an attention page.
    #[test]
    fn a_hybrid_cache_keeps_its_state_blocks_in_the_pool_units() {
        // Four attention layers and four recurrent ones, each of whose fields fills three
        // 32 KiB planes: the eight plane runs of a unit (four layers' keys and values) take one
        // field each, so a block is three units.
        let state = vec![
            vec![StateField {
                name: "state".to_owned(),
                dtype: DType::BF16,
                dims: vec![3 * (16 << 10)],
            }];
            4
        ];
        let layout =
            CacheLayout::hybrid(64, 4, 2, 128, PrefixCacheDtype::BFloat16, &state).unwrap();
        assert_eq!(layout.state_units(), 3);
        assert_eq!(layout.split_bytes(), values(&layout));
        assert_eq!(fewest_units(&layout), 1 + 1 + 3);

        // Dense startup asks for one segment; a hybrid cache whose single-request working state
        // spans multiple segments asks for enough whole segments to admit that request immediately
        // before `Grow`, rather than every slot's state blocks up front.
        let dense = tests::layout();
        let dense_segment = 64 * values(&dense);
        assert_eq!(
            startup_segment_bytes(1024, fewest_units(&dense), &dense, GRANULARITY),
            dense_segment
        );

        let start_units = fewest_units(&layout) + 3 * 5 * 16; // e.g., 5 state blocks across >1 segment
        let unsplit = 1024 * (layout.unit_bytes - layout.split_bytes());
        let initial = startup_segment_bytes(1024, start_units, &layout, GRANULARITY);
        assert!(
            first_units(1024, &layout, GRANULARITY, unsplit + initial) >= start_units,
            "initial startup segments must cover at least one running request's state blocks"
        );
    }

    #[test]
    fn a_region_new_to_the_quota_creates_what_it_holds_and_leaves_the_rest_given_back() {
        let layout = layout();
        let bytes = (layout.plane_bytes, layout.index_bytes());
        let (segments, stated) = plane_segments(2, (1024, 192), bytes, GRANULARITY, &[]).unwrap();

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
        let (_, stated) = plane_segments(2, (1024, 191), bytes, GRANULARITY, &[]).unwrap();
        assert_eq!(stated.len(), 2);

        // A region with no segment, which the quota holds none of, cannot open.
        let error = plane_segments(2, (1024, 0), bytes, GRANULARITY, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("holds none"), "{error:#}");
    }

    #[test]
    fn a_region_another_epoch_named_maps_its_table_and_creates_what_the_quota_holds_past_it() {
        let layout = layout();
        let bytes = (layout.plane_bytes, layout.index_bytes());
        let first = |ordinal| Segment { epoch: 1, ordinal };
        let table = [(first(0), 0, 64), (first(1), 64, 64)];

        // The two segments of the table are mapped; the third, which the quota holds, is created.
        let (segments, stated) =
            plane_segments(2, (1024, 192), bytes, GRANULARITY, &table).unwrap();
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
        let (segments, stated) = plane_segments(2, (1024, 0), bytes, GRANULARITY, &whole).unwrap();
        assert_eq!(segments.len(), 16);
        assert!(stated.is_empty());
    }

    /// Four same-group GB200 devices (`reach = 1` with `kv_peers`) take 4 MiB allocations instead
    /// of 16 MiB, letting a 1M DeepSeek-V4.1 indexed cache split into 8 segments of 2048 units.
    #[test]
    fn kv_peers_granularity_and_indexed_cache_segmentation_split_1m_cache_into_eight_segments() {
        use crate::memory::context::IndexKeys;

        let g = 2 * 1024 * 1024;
        let gb200 = 186 * 1024 * 1024 * 1024;
        let granularity = segment_bytes(g, gb200, (4, 1));
        assert_eq!(granularity, 4 * 1024 * 1024);

        // DeepSeek-V4.1-like indexed plane sizing: plane_bytes = 2048, index_bytes = 19 * 8192.
        let layout = CacheLayout::dense(64, 16, 1, 16, PrefixCacheDtype::BFloat16)
            .with_index_keys(IndexKeys {
                width: 19 * 64,
                ratio: 1,
            })
            .unwrap();
        assert_eq!(layout.plane_bytes, 2048);
        assert_eq!(layout.index_bytes(), 19 * 8192);
        assert_eq!(
            layout.split_bytes(),
            16 * (2 * layout.plane_bytes + layout.index_bytes())
        );

        let (segments, stated) = plane_segments(
            1,
            (16_384, 2048),
            (layout.plane_bytes, layout.index_bytes()),
            granularity,
            &[],
        )
        .unwrap();
        assert_eq!(segments.len(), 8);
        assert_eq!(stated.len(), 1);
        assert_eq!(stated[0].2, 2048);

        let unsplit = 16_384 * (layout.unit_bytes - layout.split_bytes());
        let one_segment = startup_segment_bytes(16_384, fewest_units(&layout), &layout, granularity);
        assert_eq!(one_segment, 2048 * layout.split_bytes());
        assert_eq!(first_units(16_384, &layout, granularity, unsplit + one_segment), 2048);
    }

    /// Shared-region detection requires both live buffer-pool blocks under the exact region name
    /// and a KV segment reservation held by another epoch; predecessor process and releasable
    /// tail-segment helpers ignore this epoch's own entries and segment 0.
    #[test]
    fn shared_region_and_predecessor_headroom_helpers_read_listing_and_quota() {
        use storage::{Item, Listing, Quota, Reservation};
        use uniserve_core::storage::{BlockCount, BlockState, BufferPoolListing};

        let seg = |epoch, ordinal, epochs: Vec<u64>, bytes| Reservation {
            item: Item::CacheSegment,
            segment: Some(Segment { epoch, ordinal }),
            scope: None,
            epochs,
            bytes,
        };
        let proc_res = |epoch, bytes| Reservation {
            item: Item::Process,
            segment: None,
            scope: None,
            epochs: vec![epoch],
            bytes,
        };
        let quota = Quota {
            gpu: [1; 16],
            deployment: Some("dep".into()),
            total: 100,
            limit: Some(90),
            reservations: vec![
                seg(1, 0, vec![1], 10),
                seg(1, 1, vec![1], 10),
                seg(1, 2, vec![1, 2], 10),
                proc_res(1, 14),
                proc_res(2, 4),
            ],
            host_link_bytes_per_second: None,
            transfer_context: 0,
        };
        let empty_listing = Listing {
            tensors: Vec::new(),
            device_bytes: Vec::new(),
            host_bytes: Vec::new(),
            deployments: Vec::new(),
            connector: false,
            children: Vec::new(),
            transfer: None,
            quotas: Vec::new(),
            buffer_pools: vec![BufferPoolListing {
                deployment: "dep".into(),
                blocks: Vec::new(),
                groups: Vec::new(),
                copies: Vec::new(),
            }],
        };

        // Idle server with zero live blocks conservatively reports `false`.
        assert!(!shares_existing_region(
            &empty_listing,
            &quota,
            "dep",
            2,
            Some("kv 0 abc")
        ));

        let mut live_listing = empty_listing.clone();
        live_listing.buffer_pools[0].blocks.push(BlockCount {
            region: "kv 0 abc".into(),
            class: Some(0),
            state: BlockState::Shared,
            blocks: 12,
        });
        assert!(shares_existing_region(
            &live_listing,
            &quota,
            "dep",
            2,
            Some("kv 0 abc")
        ));
        // A different region digest (layout change) never matches.
        assert!(!shares_existing_region(
            &live_listing,
            &quota,
            "dep",
            2,
            Some("kv 0 def")
        ));
        assert!(!shares_existing_region(
            &live_listing,
            &quota,
            "dep",
            2,
            None
        ));

        assert_eq!(predecessor_process_bytes(&quota, 2), 14);
        assert_eq!(predecessor_process_bytes(&quota, 1), 4);
        // Only segment (1, 1) is an ordinal > 0 tail segment not retained by epoch 2.
        assert_eq!(releasable_other_segments(&quota, 2), 10);
    }
}
