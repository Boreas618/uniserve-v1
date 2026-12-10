//! Authoritative NVML accounting (`Item::Sanitizer`) and exact GPU memory sizing for the
//! sanitizer worker.

use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow};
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

/// Authoritatively reserves `bytes` of outside-quota `Item::Sanitizer` storage on `device` in
/// Storage Server's `DeviceStorage` (enforcing `sanitizer_config.memory_limit` via `OutsideBound`
/// and whole-GPU room via `DeviceBound`).
pub(super) fn reserve_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    bytes: u64,
    limit: u64,
) -> Result<()> {
    if let Some(client) = client {
        client.reserve_sanitizer(device, bytes, limit)?;
    }
    Ok(())
}

/// Measures exact NVML process storage on `device` (if NVML reports this process) and settles it
/// into Storage Server's `DeviceStorage` (`Item::Sanitizer`).
pub(super) fn settle_nvml_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    phase: &str,
    limit: u64,
) -> Result<Option<u64>> {
    let Some(measured) = measure_nvml(device, phase)? else {
        return Ok(None);
    };
    reserve_outside(client, device, measured, limit)?;
    Ok(Some(measured))
}

/// Settles driver-attributed NVML bytes for `device` into `StorageTag::Sanitizer` when an
/// accounting backend is registered on this device.
pub(super) fn settle_sanitizer_device(device: DeviceId) {
    if !platform::private::is_registered(device) {
        return;
    }
    let result = platform::private::MeasuredWindow::enter(
        device,
        platform::private::StorageTag::Sanitizer,
        0,
    )
    .and_then(|window| window.settle_current());
    if let Err(error) = result {
        tracing::debug!(
            device = %device,
            %error,
            "settling sanitizer process NVML bytes after replay forward failed"
        );
    }
}

/// Settles per-GPU driver-attributed NVML bytes into `Item::Sanitizer` in parallel across devices
/// so per-GPU measurement windows do not serialize across ranks.
pub(super) fn settle_sanitizer_devices(devices: &[DeviceId]) {
    if devices.len() <= 1 {
        for &device in devices {
            settle_sanitizer_device(device);
        }
        return;
    }
    std::thread::scope(|scope| {
        for &device in devices {
            let _ = std::thread::Builder::new()
                .name(format!("sanitizer-settle-{}", device.0))
                .spawn_scoped(scope, move || settle_sanitizer_device(device));
        }
    });
}

/// Exact [`crate::storage::pool::KvCacheConfig`] for a sanitizer rank with `units` arena units and
/// `slots` request slots: scales serving's attention workspace proportionally to replay slot count
/// relative to `max_running_requests` (aligned to hardware VMM granularity) and sets
/// `queue_depth = 1` (sanitizer steps execute synchronously one at a time).
pub(super) fn sanitizer_cache_config(
    model_runner: &ModelRunner,
    device: DeviceId,
    layout: Arc<CacheLayout>,
    (units, unit_bytes): (u32, u64),
    step: crate::storage::pool::StepCounts,
) -> Result<crate::storage::pool::KvCacheConfig> {
    let mut config = model_runner.cache_config(layout, (units, unit_bytes), None, step);
    if config.workspace_bytes > 0 {
        let granularity = (vmm_granularity(device)? as u64).max(1);
        let serving_slots = (model_runner.engine_config().max_running_requests.get() as u64).max(1);
        let replay_slots = u64::from(config.slots.max(1));
        config.workspace_bytes = config
            .workspace_bytes
            .saturating_mul(replay_slots)
            .div_ceil(serving_slots)
            .max(granularity)
            .next_multiple_of(granularity)
            .min(config.workspace_bytes);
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
