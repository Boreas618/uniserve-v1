//! Authoritative NVML accounting (`Item::Sanitizer`) and exact GPU memory sizing for the
//! sanitizer worker.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, bail};
use platform::DeviceId;

use crate::process::topology::ranks::{Loaded, LoadedRank, ModelRunner};
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step;
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::pool::CacheLayout;

/// One unit of a sanitizer rank's `PoisonPool` arena: the largest page alignment, so every class's
/// blocks align cleanly without excess padding.
pub(super) const SANITIZER_UNIT: u64 = crate::storage::pool::layout::MAX_ALIGN;

/// Queries hardware VMM allocation granularity on `device` from the device driver.
pub(super) fn vmm_granularity(device: DeviceId) -> Result<usize> {
    platform::DeviceAllocation::granularity(device)
        .with_context(|| format!("reading device {}'s VMM allocation granularity", device.0))
}

/// Snapshot of one visible host GPU evaluated for automatic idle-GPU sanitizer offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostGpuCandidate {
    /// CUDA device ordinal on this host.
    pub(crate) index: u32,
    /// Currently free HBM bytes on this GPU.
    pub(crate) free_bytes: u64,
    /// Number of active CUDA compute processes currently occupying this GPU.
    pub(crate) active_processes: usize,
}

/// Resolved placement for an in-process sanitizer session on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlacementPlan {
    /// Target CUDA device ordinals for each local sanitizer rank (1:1 with `serving_devices`).
    pub(crate) devices: Vec<u32>,
    /// `true` when every sanitizer rank was offloaded onto disjoint idle GPUs outside the serving
    /// deployment; `false` when colocated in-process on `serving_devices` using least-priority
    /// full-SM `PrimaryContext` streams.
    pub(crate) offloaded: bool,
}

/// Dynamically chooses whether to offload sanitizer ranks onto idle GPUs not occupied by the
/// current deployment or run colocated in-process on `serving_devices` (zero hardcoding).
///
/// Offloads only when at least `serving_devices.len()` distinct GPUs outside `serving_devices`
/// have zero active compute processes and at least `required_free_bytes` free HBM each.
pub(crate) fn choose_sanitizer_devices(
    serving_devices: &[u32],
    host_gpus: &[HostGpuCandidate],
    required_free_bytes: u64,
) -> PlacementPlan {
    if serving_devices.is_empty() {
        return PlacementPlan {
            devices: Vec::new(),
            offloaded: false,
        };
    }
    let occupied: BTreeSet<u32> = serving_devices.iter().copied().collect();
    let mut idle: Vec<u32> = host_gpus
        .iter()
        .filter(|gpu| {
            !occupied.contains(&gpu.index)
                && gpu.active_processes == 0
                && gpu.free_bytes >= required_free_bytes
        })
        .map(|gpu| gpu.index)
        .collect();
    idle.sort_unstable();
    idle.dedup();
    if idle.len() >= serving_devices.len() {
        idle.truncate(serving_devices.len());
        PlacementPlan {
            devices: idle,
            offloaded: true,
        }
    } else {
        PlacementPlan {
            devices: serving_devices.to_vec(),
            offloaded: false,
        }
    }
}

/// Probes visible host GPUs via NVML to offload sanitizer onto idle GPUs when available, falling
/// back to colocated in-process execution on `serving_devices` when no disjoint idle GPUs exist
/// or NVML is unavailable.
pub(crate) fn discover_sanitizer_placement(
    serving_devices: &[u32],
    memory_limit: u64,
) -> PlacementPlan {
    if serving_devices.is_empty() {
        return PlacementPlan {
            devices: Vec::new(),
            offloaded: false,
        };
    }
    let Ok(nvml) = platform::Nvml::init() else {
        return PlacementPlan {
            devices: serving_devices.to_vec(),
            offloaded: false,
        };
    };
    let Ok(visible_count) = platform::DeviceId::count() else {
        return PlacementPlan {
            devices: serving_devices.to_vec(),
            offloaded: false,
        };
    };
    let serving_devs: Vec<DeviceId> = serving_devices
        .iter()
        .filter_map(|&ord| i32::try_from(ord).ok().map(DeviceId))
        .collect();
    if serving_devs.len() != serving_devices.len() {
        return PlacementPlan {
            devices: serving_devices.to_vec(),
            offloaded: false,
        };
    }
    let occupied: BTreeSet<u32> = serving_devices.iter().copied().collect();
    // An offloaded idle GPU maps serving weights read-only over P2P VMM (zero weight HBM copy),
    // so it only requires P2P reachability to every serving GPU plus `memory_limit` free HBM.
    let visible = usize::try_from(visible_count).unwrap_or(0);
    let mut candidates = Vec::with_capacity(visible);
    for idx in 0..visible {
        let Ok(dev_i32) = i32::try_from(idx) else {
            continue;
        };
        let dev = DeviceId(dev_i32);
        let Ok(mem) = nvml.memory_info(dev) else {
            continue;
        };
        let p2p_ok = occupied.contains(&(idx as u32))
            || serving_devs
                .iter()
                .all(|&src| dev.can_access_peer(src).unwrap_or(false));
        if !p2p_ok {
            continue;
        }
        // Query NVML directly for all running compute and graphics processes on `dev` (own PID
        // and any foreign PID regardless of memory footprint). Fail closed if NVML cannot inspect
        // the device's running process list.
        let Ok(active_processes) = nvml.active_process_count(dev) else {
            continue;
        };
        candidates.push(HostGpuCandidate {
            index: idx as u32,
            free_bytes: mem.free,
            active_processes,
        });
    }
    choose_sanitizer_devices(serving_devices, &candidates, memory_limit)
}

/// Queries this process's exact GPU storage on `device` via NVML.
pub(super) fn measure_nvml(device: DeviceId, phase: &str) -> Result<Option<u64>> {
    let nvml = match platform::Nvml::init() {
        Ok(nvml) => nvml,
        Err(_) => return Ok(None),
    };
    match nvml.process_storage(device) {
        Ok(measured) => Ok(Some(measured)),
        Err(platform::Error::ProcessNotFound { .. }) => Ok(None),
        Err(error) => Err(anyhow!(
            "measuring sanitizer GPU storage on {device} after `{phase}`: {error}"
        )),
    }
}

/// Measures the exact GPU footprint owned by the active in-process sanitizer session on `device`.
///
/// When colocated on a live serving GPU (`offloaded == false`), reads strictly from the isolated
/// [`platform::private::PrivateScope`] (`reserved_bytes + delta_driver_bytes`) so live serving's
/// weights, KV cache, and serving graphs are never attributed to the sanitizer. When offloaded
/// onto a dedicated idle GPU (`offloaded == true`), takes the maximum of scope accounting and
/// NVML process storage on that idle device.
pub(super) fn measure_sanitizer_bytes(
    device: DeviceId,
    offloaded: bool,
    phase: &str,
) -> Result<Option<u64>> {
    let scope_bytes = platform::private::current_scope().map(|scope| scope.total_bytes(device));
    if !offloaded {
        return Ok(scope_bytes);
    }
    let nvml = measure_nvml(device, phase)?;
    Ok(match (scope_bytes, nvml) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    })
}

/// Authoritatively reserves `bytes` of outside-quota `Item::Sanitizer` storage on `device` in
/// Storage Server's `DeviceStorage` (enforcing `sanitizer_config.memory_limit` via `OutsideBound`
/// and whole-GPU room via `DeviceBound`).
///
/// Fails fast immediately when `bytes > limit` instead of sending an unsatisfiable raising
/// reservation into the Storage Server admission queue (`#2036` root fix).
pub(in crate::process::sanitizer) fn reserve_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    bytes: u64,
    limit: u64,
) -> Result<()> {
    if bytes > limit {
        bail!(
            "sanitizer storage on {device} ({bytes} bytes) exceeds configured \
             sanitizer_config.memory_limit ({limit} bytes); failing fast without waiting on \
             Storage Server reclaim"
        );
    }
    if let Some(client) = client {
        client.reserve_sanitizer(device, bytes, limit)?;
    }
    Ok(())
}

/// Measures exact sanitizer GPU storage on `device` (scope-isolated when colocated, NVML-backed
/// when offloaded) and settles it into Storage Server's `DeviceStorage` (`Item::Sanitizer`),
/// failing fast if the measured footprint exceeds `limit`.
pub(super) fn settle_nvml_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    offloaded: bool,
    phase: &str,
    limit: u64,
) -> Result<Option<u64>> {
    let Some(measured) = measure_sanitizer_bytes(device, offloaded, phase)? else {
        return Ok(None);
    };
    if measured > limit {
        let _ = reserve_outside(client, device, 0, limit);
        bail!(
            "sanitizer storage on {device} after `{phase}` ({measured} bytes) exceeds configured \
             sanitizer_config.memory_limit ({limit} bytes); failing fast"
        );
    }
    reserve_outside(client, device, measured, limit)?;
    Ok(Some(measured))
}

/// Settles driver-attributed NVML bytes for `device` into `StorageTag::Sanitizer` when an
/// accounting backend is registered on this device.
///
/// Propagates `OutsideExceeded` (`Error::Quota`) and measurement-window failures directly to the
/// caller instead of swallowing them, so callers never issue follow-up reservations after a
/// failed window settlement.
pub(super) fn settle_sanitizer_device(device: DeviceId) -> Result<()> {
    if !platform::private::is_registered(device) {
        return Ok(());
    }
    platform::private::MeasuredWindow::enter(device, platform::private::StorageTag::Sanitizer, 0)
        .and_then(|window| window.settle_current())
        .with_context(|| {
            format!("settling sanitizer driver storage on {device} into StorageTag::Sanitizer")
        })?;
    Ok(())
}

/// Settles driver-attributed NVML bytes for `device` into `StorageTag::Sanitizer` using the exact
/// conservation delta measured since `before` when an accounting backend is registered on `device`.
pub(super) fn settle_sanitizer_device_since(
    device: DeviceId,
    before: Option<platform::private::DriverSnapshot>,
) -> Result<()> {
    if !platform::private::is_registered(device) {
        return Ok(());
    }
    platform::private::settle_isolated_since(device, before).with_context(|| {
        format!("settling sanitizer driver storage on {device} into StorageTag::Sanitizer")
    })?;
    Ok(())
}

/// Settles per-GPU driver-attributed NVML bytes into `Item::Sanitizer` in parallel across devices
/// so per-GPU measurement windows do not serialize across ranks, propagating the caller's active
/// [`crate::process::control::host::EpochContext`] (and isolated `PrivateScope`) to every worker
/// and returning the first settlement error without swallowing quota or window failures.
pub(super) fn settle_sanitizer_devices(devices: &[DeviceId]) -> Result<()> {
    if devices.len() <= 1 {
        for &device in devices {
            settle_sanitizer_device(device)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(devices.len());
        let mut first_error: Option<anyhow::Error> = None;
        for &device in devices {
            match super::rank::spawn_scoped_with_scope(
                scope,
                format!("sanitizer-settle-{}", device.0),
                move || settle_sanitizer_device(device),
            ) {
                Ok(handle) => handles.push((device, handle)),
                Err(error) => {
                    tracing::debug!(
                        device = %device,
                        %error,
                        "spawning sanitizer settle thread failed; settling inline"
                    );
                    if let Err(err) = settle_sanitizer_device(device)
                        && first_error.is_none()
                    {
                        first_error = Some(err);
                    }
                }
            }
        }
        for (device, handle) in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
                Err(_) => {
                    if first_error.is_none() {
                        first_error = Some(anyhow!("sanitizer settle thread on {device} panicked"));
                    }
                }
            }
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

/// Hardware-derived constants matching `packages/kernels/builtin-kernels/kernels/attention/trtllm/entry.cu`
/// and FlashInfer's 1-wave `GmemReduction` partial-stats + partial-O scratch layout:
///   offset        = 64 KiB (`kPrefillSplitKvScratchOffsetMin`)
///   statsBytes    = sm_count * 128 (`kTrtllmMaxStepQ`) * 8 (`sizeof(float2)`)
///   partialOBytes = sm_count * 128 (`kTrtllmMaxStepQ`) * head_dim * 2 (BF16/FP16 partial elt)
const TRTLLM_PREFILL_SCRATCH_OFFSET_MIN: u64 = 64 << 10;
const TRTLLM_MAX_STEP_Q: u64 = 128;
const TRTLLM_PARTIAL_STATS_BYTES: u64 = 8;
const TRTLLM_PARTIAL_OUTPUT_ELT_BYTES: u64 = 2;

/// Largest attention head dimension declared in `layout`'s appended KV fields (`[heads, head_dim]`).
/// Ignores 1-D non-attention appended fields (such as multimodal image feature rows or indexer keys).
pub(super) fn max_attention_head_dim(layout: &CacheLayout) -> usize {
    layout
        .appended()
        .flat_map(|(_, appended)| appended.parts.iter())
        .filter(|part| part.dims.len() == 2)
        .map(|part| part.dims[1])
        .max()
        .unwrap_or(0)
}

/// Exact sanitizer attention workspace bytes for a rank with `replay_slots` slots on a GPU with
/// `sm_count` multiprocessors and VMM allocation `granularity`.
///
/// Scales `serving_workspace_bytes` proportionally by `replay_slots / serving_slots`, while
/// enforcing the exact hardware-derived 1-wave `trtllm-gen` split-KV `GmemReduction` floor so
/// small-slot replays (`rows = 1, slots = 2`) never under-allocate `multiCtasKvScratchPtr` and
/// trigger `CUDA_ERROR_ILLEGAL_ADDRESS` during split-KV prefill or decode.
pub(super) fn sanitizer_attention_workspace_bytes(
    serving_workspace_bytes: u64,
    serving_slots: u64,
    replay_slots: u64,
    granularity: u64,
    sm_count: u32,
    max_head_dim: usize,
) -> u64 {
    if serving_workspace_bytes == 0 {
        return 0;
    }
    let granularity = granularity.max(1);
    let proportional = serving_workspace_bytes
        .saturating_mul(replay_slots.max(1))
        .div_ceil(serving_slots.max(1));
    let one_wave_floor = if max_head_dim > 0 {
        let per_cta_row = TRTLLM_PARTIAL_STATS_BYTES
            .saturating_add((max_head_dim as u64).saturating_mul(TRTLLM_PARTIAL_OUTPUT_ELT_BYTES));
        let scratch = u64::from(sm_count.max(1))
            .saturating_mul(TRTLLM_MAX_STEP_Q)
            .saturating_mul(per_cta_row);
        TRTLLM_PREFILL_SCRATCH_OFFSET_MIN.saturating_add(scratch)
    } else {
        0
    };
    proportional
        .max(one_wave_floor)
        .max(granularity)
        .next_multiple_of(granularity)
        .min(serving_workspace_bytes)
}

/// Exact [`crate::storage::pool::KvCacheConfig`] for a sanitizer rank with `units` arena units and
/// `slots` request slots: scales serving's attention workspace proportionally to replay slot count
/// relative to `max_running_requests` with the exact 1-wave `trtllm-gen` split-KV scratch floor
/// (aligned to hardware VMM granularity) and sets `queue_depth = 1` (sanitizer steps execute
/// synchronously one at a time).
pub(super) fn sanitizer_cache_config(
    model_runner: &ModelRunner,
    device: DeviceId,
    layout: Arc<CacheLayout>,
    (units, unit_bytes): (u32, u64),
    step: crate::storage::pool::StepCounts,
) -> Result<crate::storage::pool::KvCacheConfig> {
    let max_head_dim = max_attention_head_dim(&layout);
    let mut config = model_runner.cache_config(layout, (units, unit_bytes), None, step);
    if config.workspace_bytes > 0 {
        let granularity = (vmm_granularity(device)? as u64).max(1);
        let sm_count = device
            .multiprocessors()
            .with_context(|| format!("reading device {}'s multiprocessor count", device.0))?;
        let serving_slots = (model_runner.engine_config().max_running_requests.get() as u64).max(1);
        let replay_slots = u64::from(config.slots.max(1));
        config.workspace_bytes = sanitizer_attention_workspace_bytes(
            config.workspace_bytes,
            serving_slots,
            replay_slots,
            granularity,
            sm_count,
            max_head_dim,
        );
    }
    config.queue_depth = 1;
    // The sanitizer runs isolated replays in a local single-arena PoisonPool.
    config.write_protection = proto::config::WriteProtection::Off;
    Ok(config)
}

/// Exact fixed GPU bytes (`StepPages` + `TableRing` + `per_page` + sanitizer attention workspace +
/// `Slots` buffers) required by [`super::rank::open_sanitizer_ranks`] on `rank` for
/// `selected_slots` request slots, beyond the `PoisonPool` arena units and activation region. Zero
/// estimation.
pub(super) fn sanitizer_fixed_bytes(rank: &LoadedRank, selected_slots: u32) -> Result<u64> {
    let device = rank
        .model_runner
        .device()
        .context("a sanitizer rank serves no device")?;
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let layout = Arc::clone(service::lock(&text.cache).layout());
    let config = runner.step_config(text.model.as_ref())?;
    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    let cache_config = sanitizer_cache_config(&runner, device, layout, (1, SANITIZER_UNIT), step)?;
    let slots = step::ModelRunner::slot_bytes(&config, text.model.as_ref())?;
    Ok(cache_config.fixed_bytes().saturating_add(slots))
}

/// Exact VMM-rounded device activation region bytes required by
/// [`super::rank::open_sanitizer_ranks`] on `rank` for `selected_slots` and `selected_buckets`
/// (excluding unselected `ReplayBuffer` batches). Zero estimation or headroom.
pub(super) fn sanitizer_region_bytes(
    rank: &LoadedRank,
    selected_slots: u32,
    selected_buckets: &[Bucket],
) -> Result<u64> {
    let device = rank
        .model_runner
        .device()
        .context("a sanitizer rank serves no device")?;
    let granularity = vmm_granularity(device)?;
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let config = runner.step_config(text.model.as_ref())?;
    let inputs = step::ModelRunner::input_bytes(&config, text.model.as_ref())?;
    let peak = text.profiles.region_bytes_for(inputs, selected_buckets);
    Ok((peak as usize).max(1).next_multiple_of(granularity) as u64)
}

/// Exact VMM-rounded offline per-operator diagnostic comparison region bytes required by
/// [`sanitizer_comparison`] on `rank` for `selected_buckets` (zero floor, zero headroom).
pub(super) fn sanitizer_diagnostic_bytes(
    rank: &LoadedRank,
    selected_buckets: &[Bucket],
) -> Result<u64> {
    let Loaded::Text(text) = &rank.loaded;
    let peak = text.profiles.diagnostic_bytes_for(selected_buckets);
    if peak == 0 {
        return Ok(0);
    }
    let device = rank
        .model_runner
        .device()
        .context("a sanitizer rank serves no device")?;
    let granularity = vmm_granularity(device)? as u64;
    Ok(peak.next_multiple_of(granularity))
}

/// Exact non-arena device bytes required by `loaded` for `selected_slots` and `selected_buckets`:
/// fixed KV structures (`StepPages`, tables, workspace, `Slots`), exact VMM-rounded activation
/// region, and exact VMM-rounded offline per-operator diagnostic scratch (`shadow_peak`).
/// Zero estimation or headroom.
pub(super) fn sanitizer_non_arena_bytes(
    loaded: &[LoadedRank],
    selected_slots: u32,
    selected_buckets: &[Bucket],
) -> u64 {
    loaded
        .iter()
        .map(|rank| {
            let fixed = sanitizer_fixed_bytes(rank, selected_slots).unwrap_or(u64::MAX);
            let region =
                sanitizer_region_bytes(rank, selected_slots, selected_buckets).unwrap_or(u64::MAX);
            let diagnostic = sanitizer_diagnostic_bytes(rank, selected_buckets).unwrap_or(u64::MAX);
            fixed.saturating_add(region).saturating_add(diagnostic)
        })
        .max()
        .unwrap_or(0)
}

/// Exact extra non-arena GPU bytes observed via NVML during `open_sanitizer_ranks` + `golden_full`
/// (such as per-page structures, VMM alignment rounding, or runner/stream allocations freed on
/// reclaim) beyond `post_reclaim_nvml + fixed_plus_region_bytes`. Zero estimation.
pub(in crate::process::sanitizer) fn observed_open_overhead(
    measured_nvml: u64,
    prev_arena_bytes: u64,
    post_reclaim_nvml: u64,
    fixed_plus_region_bytes: u64,
) -> u64 {
    let observed_non_arena = measured_nvml.saturating_sub(prev_arena_bytes);
    let predicted_non_arena = post_reclaim_nvml.saturating_add(fixed_plus_region_bytes);
    observed_non_arena.saturating_sub(predicted_non_arena)
}

/// Allocates an exact-sized offline diagnostic comparison region for post-rejection
/// `compare_operators` on `device` (zero floor, zero headroom), booked directly through Storage
/// Server `DeviceStorage` against `sanitizer_config.memory_limit`. Returns `Ok(None)` when
/// `graphs.shadow_peak(buckets) == 0`; otherwise returns `(storage, bytes, prior_outside_bytes)`
/// so the caller restores `prior_outside_bytes` after releasing the region.
pub(super) fn sanitizer_comparison(
    device: DeviceId,
    client: Option<&StorageClient>,
    graphs: &Graphs,
    buckets: &[Bucket],
    memory_limit: u64,
) -> Result<Option<(Arc<Storage>, usize, u64)>> {
    let peak = usize::try_from(graphs.shadow_peak(buckets))
        .context("a sanitizer rank's diagnostic comparison region exceeds the address space")?;
    if peak == 0 {
        return Ok(None);
    }
    let granularity = vmm_granularity(device)?;
    let bytes = peak.next_multiple_of(granularity);
    let base = match client {
        Some(client) => client.sanitizer_usage(device)?,
        None => 0,
    };
    let next = base
        .checked_add(bytes as u64)
        .ok_or_else(|| anyhow!("sanitizer diagnostic reservation overflow on {device}"))?;
    reserve_outside(client, device, next, memory_limit)?;
    let region = Storage::linear(device, bytes).with_context(|| {
        let _ = reserve_outside(client, device, base, memory_limit);
        format!("allocating the sanitizer rank's offline diagnostic region of {bytes} bytes")
    })?;
    Ok(Some((region, bytes, base)))
}
