//! Authoritative NVML accounting (`Item::Sanitizer`), exact GPU memory sizing, staggered device
//! settling, and background cuBLASLt handle warmup/teardown for the sanitizer worker.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use platform::DeviceId;

use crate::process::topology::ranks::{Loaded, LoadedRank, ModelRunner};
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step;
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::pool::CacheLayout;

use super::super::replay::{BatchLimits, ReplayBatch, ReplayShape, select_fitting_batch};
use super::pacing::{effective_intra_step_pace, sanitizer_module_pacer};

/// Hardware VMM granularity for sanitizer device allocations (2 MiB).
pub(super) const SANITIZER_VMM_GRANULARITY: usize = 2 * 1024 * 1024;

/// One unit of a sanitizer rank's `PoisonPool` arena: the largest page alignment, so every class's
/// blocks align cleanly without excess padding.
pub(super) const SANITIZER_UNIT: u64 = crate::storage::pool::layout::MAX_ALIGN;

/// Exact attention workspace bytes lent to the sanitizer's bounded replay batches (`32 MiB`,
/// replacing the serving engine's `512 MiB` workspace sized for 128 concurrent 131K-token
/// requests; `trtllm-gen` adapts dynamically to `workspace_bytes - counter`).
const SANITIZER_ATTENTION_WORKSPACE_BYTES: u64 = 32 << 20;

/// Headroom reserved on the first `PoisonPool` sizing attempt when `CUDA_MODULE_LOADING=LAZY` is
/// active so step 1's lazy cuBLASLt/NCCL cubin loads (`~16–48 MiB`) fit without triggering a
/// reclaim-and-retry pass. Never shrinks the selected row count below what fits in the full
/// post-warmup budget, and drops to zero after first-forward NVML is measured.
pub(in crate::process::sanitizer) const LAZY_CUBIN_FIRST_FORWARD_HEADROOM: u64 = 64 << 20;

type CublasLtCreateFn = unsafe extern "C" fn(*mut *mut std::ffi::c_void) -> i32;
type CublasLtDestroyFn = unsafe extern "C" fn(*mut std::ffi::c_void) -> i32;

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

/// Returns whether this process is running with `CUDA_MODULE_LOADING=LAZY`.
pub(super) fn cuda_module_loading_is_lazy() -> bool {
    std::env::var("CUDA_MODULE_LOADING").is_ok_and(|value| value.eq_ignore_ascii_case("LAZY"))
}

/// Applies `lazy_headroom` to `agreed_avail` when selecting a batch without needlessly shrinking
/// the row count below what fits in `agreed_avail` alone.
pub(in crate::process::sanitizer) fn select_batch_with_lazy_headroom<F>(
    batches: &[ReplayBatch],
    layout: &CacheLayout,
    shape: &ReplayShape,
    limits: BatchLimits,
    lazy_headroom: u64,
    non_arena_for_plan: F,
) -> Option<(ReplayBatch, u64)>
where
    F: Fn(u32, &[Bucket]) -> u64,
{
    if lazy_headroom == 0 {
        let batch = select_fitting_batch(batches, layout, shape, limits, &non_arena_for_plan)?;
        return Some((batch, limits.avail_bytes));
    }

    let padded_avail = limits.avail_bytes.saturating_sub(lazy_headroom);
    let padded_limits = BatchLimits {
        avail_bytes: padded_avail,
        ..limits
    };
    let padded = select_fitting_batch(batches, layout, shape, padded_limits, &non_arena_for_plan);
    let unpadded = select_fitting_batch(batches, layout, shape, limits, &non_arena_for_plan)?;

    match padded {
        Some(batch) if batch.rows.len() >= unpadded.rows.len() => Some((batch, padded_avail)),
        _ => Some((unpadded, limits.avail_bytes)),
    }
}

/// Exact [`crate::storage::pool::KvCacheConfig`] for a sanitizer rank with `units` arena units and
/// `slots` request slots: uses [`SANITIZER_ATTENTION_WORKSPACE_BYTES`] when the layout holds
/// appended KV classes and `queue_depth = 1` (sanitizer steps execute synchronously one at a time).
pub(super) fn sanitizer_cache_config(
    model_runner: &ModelRunner,
    layout: Arc<CacheLayout>,
    (units, unit_bytes): (u32, u64),
    step: crate::storage::pool::StepCounts,
) -> crate::storage::pool::KvCacheConfig {
    let mut config = model_runner.cache_config(layout, (units, unit_bytes), None, step);
    if config.workspace_bytes > 0 {
        config.workspace_bytes = SANITIZER_ATTENTION_WORKSPACE_BYTES;
    }
    config.queue_depth = 1;
    // The sanitizer runs isolated replays in a local single-arena PoisonPool.
    config.write_protection = proto::config::WriteProtection::Off;
    config
}

/// Exact fixed GPU bytes (`StepPages` + `TableRing` + `per_page` + sanitizer attention workspace +
/// `Slots` buffers) required by [`super::rank::open_sanitizer_ranks`] on `rank` for
/// `selected_slots` request slots, beyond the `PoisonPool` arena units and activation region. Zero
/// estimation.
pub(super) fn sanitizer_fixed_bytes(rank: &LoadedRank, selected_slots: u32) -> Result<u64> {
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let layout = Arc::clone(service::lock(&text.cache).layout());
    let config = runner.step_config(text.model.as_ref())?;
    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    let cache_config = sanitizer_cache_config(&runner, layout, (1, SANITIZER_UNIT), step);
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
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let config = runner.step_config(text.model.as_ref())?;
    let inputs = step::ModelRunner::input_bytes(&config, text.model.as_ref())?;
    let peak = text.profiles.region_bytes_for(inputs, selected_buckets);
    Ok((peak as usize)
        .max(1)
        .next_multiple_of(SANITIZER_VMM_GRANULARITY) as u64)
}

/// Exact VMM-rounded offline per-operator diagnostic comparison region bytes required by
/// [`sanitizer_comparison`] on `rank` for `selected_buckets` (zero floor, zero headroom).
pub(super) fn sanitizer_diagnostic_bytes(rank: &LoadedRank, selected_buckets: &[Bucket]) -> u64 {
    let Loaded::Text(text) = &rank.loaded;
    let peak = text.profiles.diagnostic_bytes_for(selected_buckets);
    if peak == 0 {
        0
    } else {
        peak.next_multiple_of(SANITIZER_VMM_GRANULARITY as u64)
    }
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
            let diagnostic = sanitizer_diagnostic_bytes(rank, selected_buckets);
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
    let bytes = peak.next_multiple_of(SANITIZER_VMM_GRANULARITY);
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

/// Keeps per-device cuBLASLt handles initialized before `PoisonPool` sizing so
/// `settle_nvml_outside` observes the exact post-cuBLASLt NVML baseline (eliminating first-run
/// `PoisonPool` overshoot and reclaim-and-retry) and native GEMM kernels hit an already-loaded
/// cuBLASLt context on step 1.
pub(super) struct CublasLtWarmup {
    lib: usize,
    destroy: Option<CublasLtDestroyFn>,
    handles: Vec<(DeviceId, usize)>,
}

impl CublasLtWarmup {
    /// Dynamically opens `libcublasLt` and initializes one handle per `device` sequentially with
    /// closed-loop pacing (overlapped with `load_ranks` on a background thread). Non-fatal if
    /// `libcublasLt` is absent (CPU-only tests) or if a device fails to initialize (the hard-limit
    /// reclaim-and-retry loop remains active as safety net).
    fn spawn(devices: Vec<DeviceId>) -> Option<std::thread::JoinHandle<Option<Self>>> {
        if devices.is_empty() {
            return None;
        }
        std::thread::Builder::new()
            .name("sanitizer-cublaslt-warmup".to_owned())
            .spawn(move || Self::init(&devices))
            .ok()
    }

    fn init(devices: &[DeviceId]) -> Option<Self> {
        let began = Instant::now();
        let mut lib: *mut std::ffi::c_void = std::ptr::null_mut();
        for soname in [
            c"libcublasLt.so.13",
            c"libcublasLt.so.12",
            c"libcublasLt.so",
        ] {
            // SAFETY: `soname` is a static NUL-terminated C string; `RTLD_LAZY | RTLD_LOCAL`
            // opens the vendor shared library without polluting global symbol resolution.
            lib = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        // SAFETY: `lib` is a valid `dlopen` handle and the symbol name is a static C string.
        let create_ptr = unsafe { libc::dlsym(lib, c"cublasLtCreate".as_ptr()) };
        // SAFETY: `lib` is a valid `dlopen` handle and the symbol name is a static C string.
        let destroy_ptr = unsafe { libc::dlsym(lib, c"cublasLtDestroy".as_ptr()) };
        if create_ptr.is_null() {
            // SAFETY: `lib` was returned by `dlopen` above and no handles were created.
            unsafe { libc::dlclose(lib) };
            return None;
        }
        // SAFETY: `cublasLtCreate` has C signature `int (*)(void**)`.
        let create =
            unsafe { std::mem::transmute::<*mut std::ffi::c_void, CublasLtCreateFn>(create_ptr) };
        let destroy = (!destroy_ptr.is_null()).then(|| {
            // SAFETY: `cublasLtDestroy` has C signature `int (*)(void*)`.
            unsafe { std::mem::transmute::<*mut std::ffi::c_void, CublasLtDestroyFn>(destroy_ptr) }
        });

        // Initialize cuBLASLt handles one device at a time through `sanitizer_module_pacer` with
        // closed-loop duty-cycle yielding so background warmup overlaps with host profiling without
        // colliding on the CUDA RM lock with staggered module loads or other colocated devices.
        let pace = effective_intra_step_pace(Duration::ZERO);
        let mut handles = Vec::with_capacity(devices.len());
        for (idx, &device) in devices.iter().enumerate() {
            let dev_began = Instant::now();
            let created = sanitizer_module_pacer().run(|| -> Option<(DeviceId, usize)> {
                let _guard = platform::DeviceGuard::new(device).ok()?;
                let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
                // SAFETY: `_guard` binds `device`'s primary CUDA context on this thread;
                // `cublasLtCreate` writes the created handle to `handle`.
                let status = unsafe { create(&mut handle) };
                if status == 0 && !handle.is_null() {
                    Some((device, handle as usize))
                } else {
                    tracing::info!(
                        device = device.0,
                        status,
                        "sanitizer cuBLASLt pre-init returned non-zero status; \
                         deferring to first forward"
                    );
                    None
                }
            });
            if let Some(pair) = created {
                handles.push(pair);
            }
            if idx + 1 < devices.len() {
                std::thread::sleep(pace.yield_for(dev_began.elapsed()));
            }
        }

        tracing::info!(
            devices = handles.len(),
            elapsed_ms = began.elapsed().as_millis() as u64,
            "sanitizer pre-initialized cuBLASLt handles with closed-loop pacing across devices"
        );
        Some(Self {
            lib: lib as usize,
            destroy,
            handles,
        })
    }

    /// Destroys all pre-initialized cuBLASLt handles in userspace before `PrimaryContext::reset_all`,
    /// pacing consecutive devices so orderly teardown does not stack driver locks across GPUs.
    pub(super) fn shutdown(mut self, poisoned: bool) {
        self.destroy_all(poisoned);
    }

    fn destroy_all(&mut self, poisoned: bool) {
        if !poisoned && let Some(destroy) = self.destroy {
            let pace = effective_intra_step_pace(Duration::ZERO);
            let total = self.handles.len();
            for (idx, (device, raw)) in self.handles.drain(..).enumerate() {
                let began = Instant::now();
                if let Ok(_guard) = platform::DeviceGuard::new(device) {
                    // SAFETY: `raw` is a live `cublasLtHandle_t` created on `device` while its
                    // primary context is still active.
                    let _ = unsafe { destroy(raw as *mut std::ffi::c_void) };
                }
                if idx + 1 < total {
                    std::thread::sleep(pace.yield_for(began.elapsed()));
                }
            }
        } else {
            self.handles.clear();
        }
        if !poisoned && self.lib != 0 {
            // SAFETY: `self.lib` was opened by `dlopen` in `Self::init` and all handles from it
            // have been destroyed above.
            unsafe { libc::dlclose(self.lib as *mut std::ffi::c_void) };
            self.lib = 0;
        }
    }
}

impl Drop for CublasLtWarmup {
    fn drop(&mut self) {
        // Ensure any handle/dlopen refcount created before an early error return is released
        // even if `shutdown` was never called explicitly.
        self.destroy_all(false);
    }
}

/// RAII guard for the background cuBLASLt warmup thread so any early `Err` return in
/// `Session::load` joins the thread and drops its [`CublasLtWarmup`] cleanly instead of
/// leaking an orphan background thread concurrently invoking `cublasLtCreate`.
pub(super) struct CublasLtWarmupGuard(Option<std::thread::JoinHandle<Option<CublasLtWarmup>>>);

impl CublasLtWarmupGuard {
    pub(super) fn spawn(devices: Vec<DeviceId>) -> Self {
        Self(CublasLtWarmup::spawn(devices))
    }

    #[cfg(test)]
    pub(super) fn from_handle(handle: std::thread::JoinHandle<Option<CublasLtWarmup>>) -> Self {
        Self(Some(handle))
    }

    pub(super) fn finish(mut self) -> Option<CublasLtWarmup> {
        self.join_inner()
    }

    fn join_inner(&mut self) -> Option<CublasLtWarmup> {
        match self.0.take() {
            Some(handle) => handle.join().unwrap_or_else(|_| {
                tracing::warn!(
                    "sanitizer cuBLASLt warmup thread panicked; continuing with lazy init"
                );
                None
            }),
            None => None,
        }
    }
}

impl Drop for CublasLtWarmupGuard {
    fn drop(&mut self) {
        // Joining drops any returned `CublasLtWarmup`, which orderly destroys handles and closes
        // `libcublasLt`.
        let _ = self.join_inner();
    }
}
