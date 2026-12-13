//! Authoritative isolated-scope accounting (`Item::Sanitizer`) and exact GPU memory sizing for the
//! sanitizer worker.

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

/// Measures the exact GPU footprint owned by the active in-process sanitizer session on `device`.
///
/// Reads strictly from the isolated [`platform::private::PrivateScope`]
/// (`reserved_bytes + delta_driver_bytes`) so live serving's weights, KV cache, and serving
/// graphs are never attributed to the sanitizer.
pub(super) fn measure_sanitizer_bytes(device: DeviceId) -> Option<u64> {
    platform::private::current_scope().map(|scope| scope.total_bytes(device))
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

/// Reads exact scope-isolated sanitizer GPU storage on `device` and settles it into Storage
/// Server's `DeviceStorage` (`Item::Sanitizer`).
pub(super) fn settle_sanitizer_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    phase: &str,
) -> Result<Option<u64>> {
    let Some(measured) = measure_sanitizer_bytes(device) else {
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
