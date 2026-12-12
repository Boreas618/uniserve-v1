//! Authoritative NVML accounting (`Item::Sanitizer`) and exact GPU memory sizing for the
//! sanitizer worker.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow};
use platform::{Background, DeviceId};

use crate::process::topology::ranks::ModelRunner;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::pool::CacheLayout;

/// One unit of a sanitizer rank's `PoisonPool` arena: the largest page alignment, so every class's
/// blocks align cleanly without excess padding.
pub(super) const SANITIZER_UNIT: u64 = crate::storage::pool::layout::MAX_ALIGN;

/// Queries hardware VMM allocation granularity on `device` from the device driver.
pub(super) fn vmm_granularity(background: &Background, device: DeviceId) -> Result<usize> {
    platform::DeviceAllocation::granularity(background, device)
        .with_context(|| format!("reading device {}'s VMM allocation granularity", device.0))
}

/// Snapshot of one visible host GPU evaluated for automatic idle-GPU sanitizer offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostGpuCandidate {
    /// CUDA device ordinal on this host.
    pub(crate) index: u32,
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

impl PlacementPlan {
    /// Places the ranks `launch` holds on this host on the plan's devices: the process serves
    /// those devices, and the rank the deployment places on the `i`-th device the process
    /// served is placed on the plan's `i`-th device. The deployment's rank numbers, groups and
    /// positions are kept, so a rank computes what it computes in the serving engine, on the
    /// device the sanitizer serves it from. Ranks of other hosts keep their devices.
    pub(crate) fn place(&self, launch: &mut proto::config::EngineArgs) {
        let served = std::mem::replace(&mut launch.devices, self.devices.clone());

        for group in &mut launch.engine_config.parallel.worker_groups {
            for rank in &mut group.ranks {
                if rank.host != launch.host {
                    continue;
                }
                let position = rank
                    .device
                    .cuda_ordinal()
                    .and_then(|ordinal| served.iter().position(|&device| device == ordinal));
                if let Some(&device) = position.and_then(|position| self.devices.get(position)) {
                    rank.device = proto::config::RankDevice::cuda(device);
                }
            }
        }
    }
}

/// Dynamically chooses whether to offload sanitizer ranks onto idle GPUs not occupied by the
/// current deployment or run colocated in-process on `serving_devices` (zero hardcoding).
///
/// Offloads only when at least `serving_devices.len()` distinct GPUs outside `serving_devices`
/// have zero active compute processes: an idle GPU's whole memory is free, and whether it holds
/// the session is decided by the session's exact reservations there.
pub(crate) fn choose_sanitizer_devices(
    serving_devices: &[u32],
    host_gpus: &[HostGpuCandidate],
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
        .filter(|gpu| !occupied.contains(&gpu.index) && gpu.active_processes == 0)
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
pub(crate) fn discover_sanitizer_placement(serving_devices: &[u32]) -> PlacementPlan {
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
    // so it only requires P2P reachability to every serving GPU.
    let visible = usize::try_from(visible_count).unwrap_or(0);
    let mut candidates = Vec::with_capacity(visible);
    for idx in 0..visible {
        let Ok(dev_i32) = i32::try_from(idx) else {
            continue;
        };
        let dev = DeviceId(dev_i32);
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
            active_processes,
        });
    }
    choose_sanitizer_devices(serving_devices, &candidates)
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

/// Authoritatively reserves `bytes`, the sanitizer's whole storage on `device` once the
/// allocation or measured growth it books is made, as outside-quota `Item::Sanitizer` storage in
/// Storage Server's `DeviceStorage`. The Storage Server admits it against the GPU's room
/// (`DeviceBound`), reclaiming from older epochs of the deployment when the room is short, and
/// refuses with what the GPU lacks when nothing it holds can give the bytes back.
pub(in crate::process::sanitizer) fn reserve_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    bytes: u64,
) -> Result<()> {
    if let Some(client) = client {
        client.reserve_sanitizer(device, bytes)?;
    }
    Ok(())
}

/// Measures exact sanitizer GPU storage on `device` (scope-isolated when colocated, NVML-backed
/// when offloaded) and settles it into Storage Server's `DeviceStorage` (`Item::Sanitizer`).
pub(super) fn settle_nvml_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    offloaded: bool,
    phase: &str,
) -> Result<Option<u64>> {
    let Some(measured) = measure_sanitizer_bytes(device, offloaded, phase)? else {
        return Ok(None);
    };
    reserve_outside(client, device, measured)
        .with_context(|| format!("booking the sanitizer's storage measured after `{phase}`"))?;
    Ok(Some(measured))
}

/// Settles driver-attributed NVML bytes for `device` into `StorageTag::Sanitizer` when an
/// accounting backend is registered on this device.
///
/// Propagates `OutsideExceeded` (`Error::Quota`) and measurement-window failures directly to the
/// caller instead of swallowing them, so callers never issue follow-up reservations after a
/// failed window settlement.
pub(super) fn settle_sanitizer_device(background: &Background, device: DeviceId) -> Result<()> {
    if !platform::private::is_registered(device) {
        return Ok(());
    }
    platform::private::MeasuredWindow::enter(
        background,
        device,
        platform::private::StorageTag::Sanitizer,
        0,
    )
    .and_then(|window| window.settle_current())
    .with_context(|| {
        format!("settling sanitizer driver storage on {device} into StorageTag::Sanitizer")
    })?;
    Ok(())
}

/// Settles per-GPU driver-attributed NVML bytes into `Item::Sanitizer` in parallel across devices
/// so per-GPU measurement windows do not serialize across ranks, propagating the caller's active
/// [`crate::process::control::host::EpochContext`] (and isolated `PrivateScope`) to every worker
/// and returning the first settlement error without swallowing quota or window failures.
pub(super) fn settle_sanitizer_devices(
    background: &Background,
    devices: &[DeviceId],
) -> Result<()> {
    if devices.len() <= 1 {
        for &device in devices {
            settle_sanitizer_device(background, device)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(devices.len());
        let mut first_error: Option<anyhow::Error> = None;
        for &device in devices {
            match super::rank::spawn_scoped_with_scope(
                background,
                scope,
                format!("sanitizer-settle-{}", device.0),
                move |background| settle_sanitizer_device(background, device),
            ) {
                Ok(handle) => handles.push((device, handle)),
                Err(error) => {
                    tracing::debug!(
                        device = %device,
                        %error,
                        "spawning sanitizer settle thread failed; settling inline"
                    );
                    if let Err(err) = settle_sanitizer_device(background, device)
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

/// Exact [`crate::storage::pool::KvCacheConfig`] for a sanitizer rank with `units` arena units and
/// `slots` request slots: sets `queue_depth = 1` (sanitizer steps execute synchronously one at a
/// time) and single-arena `WriteProtection::Off`. Transient attention workspace is sized per call
/// by the kernel plan entry inside the replay activation region.
pub(super) fn sanitizer_cache_config(
    model_runner: &ModelRunner,
    layout: Arc<CacheLayout>,
    (units, unit_bytes): (u32, u64),
    step: crate::storage::pool::StepCounts,
) -> crate::storage::pool::KvCacheConfig {
    let mut config = model_runner.cache_config(layout, (units, unit_bytes), None, step);
    config.queue_depth = 1;
    // The sanitizer runs isolated replays in a local single-arena PoisonPool.
    config.write_protection = proto::config::WriteProtection::Off;
    config
}

/// Allocates an exact-sized offline diagnostic comparison region for post-rejection
/// `compare_operators` on `device` (zero floor, zero headroom), booked directly through Storage
/// Server `DeviceStorage` at its exact size. Returns `Ok(None)` when
/// `graphs.shadow_peak(buckets) == 0`; otherwise returns `(storage, bytes, prior_outside_bytes)`
/// so the caller restores `prior_outside_bytes` after releasing the region.
pub(super) fn sanitizer_comparison(
    background: &Background,
    device: DeviceId,
    client: Option<&StorageClient>,
    graphs: &Graphs,
    buckets: &[Bucket],
) -> Result<Option<(Arc<Storage>, usize, u64)>> {
    let peak = usize::try_from(graphs.shadow_peak(buckets))
        .context("a sanitizer rank's diagnostic comparison region exceeds the address space")?;
    if peak == 0 {
        return Ok(None);
    }
    let granularity = vmm_granularity(background, device)?;
    let bytes = peak.next_multiple_of(granularity);
    let base = match client {
        Some(client) => client.sanitizer_usage(device)?,
        None => 0,
    };
    let next = base
        .checked_add(bytes as u64)
        .ok_or_else(|| anyhow!("sanitizer diagnostic reservation overflow on {device}"))?;
    reserve_outside(client, device, next)?;
    let region = Storage::linear(background, device, bytes).with_context(|| {
        let _ = reserve_outside(client, device, base);
        format!("allocating the sanitizer rank's offline diagnostic region of {bytes} bytes")
    })?;
    Ok(Some((region, bytes, base)))
}
