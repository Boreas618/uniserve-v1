//! Staggered GPU kernel discovery, compilation, and module loading for the sanitizer worker.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result};
use platform::DeviceId;

use crate::process::topology::ranks::{
    Backing, FIRST_GENERATION, Keys, LoadedRank, Meeting, ModelRunner, load_ranks,
};

use super::ipc::Failure;
use super::memory::settle_sanitizer_devices;
use super::pacing::{
    SANITIZER_MODULE_SETTLE_STRIDE, sanitizer_module_pacer, staggered_load_schedule,
};

/// Probes on pure CPU (`MetaWeights`) whether opening any local rank's weights launches GPU
/// kernels (`open_keys`).
///
/// Deduplicates runners with identical placed block sets so symmetric TP ranks probe only once.
/// Returns `Some(empty)` when `load_model_weights` launches no kernels (the universal fast path
/// for safetensors models, allowing `load_ranks` to run with `compiler: None` and defer 100% of
/// exact `rank.keys` module loading to [`load_golden_modules_staggered`]).
pub(super) fn discover_open_keys(model_runners: &[ModelRunner]) -> Option<BTreeSet<builder::Key>> {
    let mut seen_blocks: HashSet<Vec<String>> = HashSet::new();
    let mut open_keys = Keys::default();
    for runner in model_runners {
        let blocks: Vec<String> = runner.placed_blocks().keys().cloned().collect();
        if !seen_blocks.insert(blocks) {
            continue;
        }
        let opening = ops::Context::meta(None);
        opening.set_kernels(Arc::new(crate::modules::kernels::generation(
            FIRST_GENERATION,
        )));
        opening.record_launches();
        let meta = {
            let _guard = opening.enter();
            runner.load_text(&weights::MetaWeights::new(), &runner.experts())
        }
        .ok()?;
        open_keys.extend(meta.open_keys().iter().cloned());
        open_keys.extend(
            opening
                .take_launches()
                .into_iter()
                .map(|(operator, key, ..)| (operator, key)),
        );
    }
    crate::modules::kernels::module_keys(&open_keys).ok()
}

/// Loads every golden module recorded in `loaded`'s exact `rank.keys` (discovered by
/// `load_ranks(..., Backing::Sanitizer { compiler: None })` over the real NCCL/symmetric
/// communicators) one `(module, device)` pair at a time under [`sanitizer_module_pacer`].
///
/// Host-stages all missing cubins/native libraries once before entering GPU loading, interleaves
/// consecutive loads round-robin across devices via [`staggered_load_schedule`], settles NVML
/// storage accounting periodically outside the pacer window, and binds each rank's `rank.kernels`.
pub(super) fn load_golden_modules_staggered(
    compiler: &crate::modules::kernels::Compiler,
    loaded: &mut [LoadedRank],
) -> Result<()> {
    if loaded.is_empty() {
        return Ok(());
    }
    let began = Instant::now();
    let mut devices = Vec::with_capacity(loaded.len());
    let mut per_rank_keys = Vec::with_capacity(loaded.len());
    let mut all_keys = BTreeSet::new();
    for rank in loaded.iter() {
        let device = rank
            .model_runner
            .device()
            .context("a sanitizer rank serves no device")?;
        let keys = crate::modules::kernels::module_keys(&rank.keys)
            .context("reading the sanitizer rank's profiled module keys")?;
        all_keys.extend(keys.iter().cloned());
        devices.push(device);
        per_rank_keys.push(keys);
    }
    if all_keys.is_empty() {
        return Ok(());
    }

    // Compile and host-stage all missing cubins/native libraries once on CPU (coalesced across
    // ranks by `StageCache`) before touching any CUDA driver lock.
    compiler
        .prepare_load(devices[0], &all_keys)
        .context("staging the sanitizer ranks' golden kernels on host")?;

    let schedule = staggered_load_schedule(&per_rank_keys);
    let mut per_rank_modules: Vec<Vec<_>> = per_rank_keys
        .iter()
        .map(|keys| Vec::with_capacity(keys.len()))
        .collect();
    let mut gpu_loads = 0_usize;

    for (rank_idx, key) in schedule {
        let device = devices[rank_idx];
        let single = BTreeSet::from([key.clone()]);
        let prepared = compiler
            .prepare_load(device, &single)
            .with_context(|| format!("preparing sanitizer golden module {key}"))?;
        let modules = if prepared.needs_load() {
            gpu_loads += 1;
            let modules = sanitizer_module_pacer().run(|| -> Result<_> {
                compiler
                    .finish_load(prepared)
                    .with_context(|| format!("staggered loading sanitizer golden module {key}"))
            })?;
            if gpu_loads.is_multiple_of(SANITIZER_MODULE_SETTLE_STRIDE) {
                settle_sanitizer_devices(&devices);
            }
            modules
        } else {
            compiler
                .finish_load(prepared)
                .with_context(|| format!("reusing cached sanitizer golden module {key}"))?
        };
        per_rank_modules[rank_idx].extend(modules);
    }

    if gpu_loads > 0 {
        settle_sanitizer_devices(&devices);
    }

    for (rank, modules) in loaded.iter_mut().zip(per_rank_modules) {
        rank.kernels =
            Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    }

    tracing::info!(
        ranks = loaded.len(),
        unique_keys = all_keys.len(),
        gpu_loads,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer loaded golden modules with single-module staggered pacing"
    );
    Ok(())
}

/// Fallback pre-loader for models whose weight opening (`load_text`) launches GPU kernels
/// (`!open_keys.is_empty()`), so `load_ranks` must run with `compiler: Some(&compiler)`.
///
/// Stages and pre-loads `open_keys` (plus single-host `Backing::Meta` keys when all deployment
/// ranks live on this host) into `compiler`'s image cache one `(module, device)` pair at a time
/// under [`sanitizer_module_pacer`] so `load_ranks` hits cached images instead of firing parallel
/// bulk `cuModuleLoadData` calls across all GPUs.
pub(super) fn preload_open_key_modules_staggered(
    compiler: &crate::modules::kernels::Compiler,
    model_runners: &[ModelRunner],
    launch: &proto::config::EngineArgs,
    devices: &[DeviceId],
    open_keys: Option<BTreeSet<builder::Key>>,
) {
    if devices.is_empty() {
        return;
    }
    let began = Instant::now();
    let mut module_keys = open_keys.unwrap_or_default();
    if model_runners.len() == launch.world_size as usize
        && let Ok(meta_ranks) = load_ranks(
            model_runners.to_vec(),
            Backing::Meta {
                multiprocessors: platform::DeviceId::multiprocessors,
            },
            launch,
            Meeting::Local,
        )
    {
        for rank in &meta_ranks {
            if let Ok(keys) = crate::modules::kernels::module_keys(&rank.keys) {
                module_keys.extend(keys);
            }
        }
    }
    if module_keys.is_empty() {
        return;
    }
    if let Err(error) = compiler.prepare_load(devices[0], &module_keys) {
        tracing::info!(
            %error,
            "sanitizer staggered open-key host staging fell back to rank-local loading"
        );
        return;
    }

    let mut loaded_count = 0_usize;
    let mut hit_oom = false;
    'outer: for key in &module_keys {
        let single = BTreeSet::from([key.clone()]);
        for &device in devices {
            let Ok(prepared) = compiler.prepare_load(device, &single) else {
                break 'outer;
            };
            if !prepared.needs_load() {
                continue;
            }
            let load_result = sanitizer_module_pacer().run(|| -> Result<()> {
                let _ = compiler
                    .finish_load(prepared)
                    .with_context(|| format!("staggered pre-loading sanitizer module {key}"))?;
                Ok(())
            });
            match load_result {
                Ok(()) => {
                    loaded_count += 1;
                    if loaded_count.is_multiple_of(SANITIZER_MODULE_SETTLE_STRIDE) {
                        settle_sanitizer_devices(devices);
                    }
                }
                Err(error) => {
                    if error
                        .downcast_ref::<platform::Error>()
                        .is_some_and(platform::Error::is_out_of_memory)
                    {
                        hit_oom = true;
                    }
                    tracing::info!(
                        device = device.0,
                        %key,
                        hit_oom,
                        %error,
                        "sanitizer staggered pre-load stopped; deferring remainder to load_ranks"
                    );
                    break 'outer;
                }
            }
        }
    }

    if loaded_count > 0 {
        settle_sanitizer_devices(devices);
    }

    tracing::info!(
        devices = devices.len(),
        module_keys = module_keys.len(),
        loaded = loaded_count,
        hit_oom,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer pre-loaded open-key golden modules with single-module staggered pacing"
    );
}

pub(super) fn compile_and_load(
    compiler: &crate::modules::kernels::Compiler,
    device: DeviceId,
    missing: &BTreeSet<builder::Key>,
) -> std::result::Result<Vec<(builder::Key, Arc<ops::Image>)>, Failure> {
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    // Compile and host-stage all missing modules first (pure CPU, coalesced across ranks by
    // `StageCache`), then load onto `device` one module at a time through `sanitizer_module_pacer`
    // so concurrent ranks never saturate the CUDA driver lock with bulk `cuModuleLoadData`.
    let _staged = compiler
        .prepare_load(device, missing)
        .map_err(|error| Failure::clean(format!("compiling candidate kernels: {error:#}")))?;

    let mut loaded = Vec::with_capacity(missing.len());
    for key in missing {
        let single = BTreeSet::from([key.clone()]);
        let prepared = compiler.prepare_load(device, &single).map_err(|error| {
            Failure::clean(format!("staging candidate kernel {key}: {error:#}"))
        })?;
        let images = if prepared.needs_load() {
            sanitizer_module_pacer().run(|| compiler.finish_load(prepared))
        } else {
            compiler.finish_load(prepared)
        }
        .map_err(|error| Failure::poisoned(format!("loading candidate kernel {key}: {error:#}")))?;
        loaded.extend(images);
    }
    Ok(loaded)
}
