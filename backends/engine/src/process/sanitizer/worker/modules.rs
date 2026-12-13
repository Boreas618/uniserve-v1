//! GPU kernel discovery, compilation, and direct module loading for the sanitizer worker.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result};
use hlse_core::updater::FIRST_GENERATION;
use platform::{Background, DeviceId};

use crate::process::topology::ranks::{Backing, LoadedRank, Meeting, ModelRunner, load_ranks};

use super::Failure;
use super::memory::settle_sanitizer_devices;
use super::rank::spawn_scoped_with_scope;

/// Probes on pure CPU (`MetaWeights`) whether opening any local rank's weights launches GPU
/// kernels (`open_keys`).
///
/// Deduplicates runners with identical placed block sets so symmetric TP ranks probe only once.
/// Returns `Some(empty)` when `load_model_weights` launches no kernels (allowing `load_ranks` to
/// run with `compiler: None` and load exact `rank.keys` modules once in [`load_golden_modules`]).
pub(super) fn discover_open_keys(
    background: &Background,
    model_runners: &[ModelRunner],
) -> Option<BTreeSet<builder::Key>> {
    let mut seen_blocks: HashSet<Vec<String>> = HashSet::new();
    let mut open_keys = BTreeSet::new();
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
            runner.load_text(background, &weights::MetaWeights::new(), &runner.experts())
        }
        .ok()?;
        open_keys.extend(meta.open_keys().iter().cloned());
        open_keys.extend(
            opening
                .take_launches()
                .into_iter()
                .map(|record| record.key_only()),
        );
    }
    crate::modules::kernels::module_keys(&open_keys).ok()
}

/// Loads every golden module recorded in `loaded`'s exact `rank.keys` (discovered by
/// `load_ranks(..., Backing::Sanitizer { compiler: None })`), settles NVML storage accounting
/// across devices, binds each rank's `rank.kernels`, and then sizes each rank's replay
/// workspaces under those kernels ([`LoadedRank::size_replay_workspaces`]), which a load with no
/// compiler could not: the session sizes each rank's activation region from the result.
pub(super) fn load_golden_modules(
    background: &Background,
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
    // ranks by `StageCache`) before loading onto devices.
    compiler
        .prepare_load(devices[0], &all_keys, None)
        .context("staging the sanitizer ranks' golden kernels on host")?;

    let mut gpu_loads = 0_usize;
    let mut cached_hits = 0_usize;
    for ((rank, &device), keys) in loaded.iter_mut().zip(&devices).zip(&per_rank_keys) {
        let prepared = compiler
            .prepare_load(device, keys, None)
            .with_context(|| format!("preparing sanitizer golden modules on {device}"))?;
        gpu_loads += prepared.staged_len();
        cached_hits += prepared.cached_len();
        let modules = finish_load_measured(background, compiler, device, prepared)
            .with_context(|| format!("loading sanitizer golden modules on {device}"))?;
        rank.kernels =
            Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    }

    // The plan entries that state each kernel's temporary workspace are the modules' own, so the
    // peaks the activation region is sized from are exact only from here on.
    size_replay_workspaces(background, loaded)?;

    if gpu_loads > 0 {
        settle_sanitizer_devices(background, &devices)?;
    }

    tracing::info!(
        ranks = loaded.len(),
        unique_keys = all_keys.len(),
        gpu_loads,
        cached_hits,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer loaded golden modules"
    );
    Ok(())
}

/// Sizes every rank's replay workspaces under the kernels it now holds
/// ([`LoadedRank::size_replay_workspaces`]), each rank on a thread of its own as the ranks load:
/// a rank of an expert union forms and releases its member of the union with its sibling ranks.
fn size_replay_workspaces(background: &Background, loaded: &mut [LoadedRank]) -> Result<()> {
    let outcomes: Vec<Result<()>> = std::thread::scope(|scope| {
        let spawned: Vec<_> = loaded
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                spawn_scoped_with_scope(
                    background,
                    scope,
                    format!("sanitizer-size-{index}"),
                    move |background| rank.size_replay_workspaces(background),
                )
            })
            .collect();
        spawned
            .into_iter()
            .map(|spawn| {
                let handle = spawn.context("starting a sanitizer rank's workspace sizing")?;
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a sanitizer rank's workspace sizing panicked"))?
            })
            .collect()
    });
    outcomes
        .into_iter()
        .collect::<Result<Vec<()>>>()
        .context("sizing the sanitizer ranks' replay workspaces")?;
    Ok(())
}

/// Pre-loads `open_keys` (plus single-host `Backing::Meta` keys when all deployment ranks live on
/// this host) into `compiler`'s image cache for models whose weight opening launches GPU kernels.
pub(super) fn preload_open_key_modules(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    model_runners: &[ModelRunner],
    launch: &proto::config::EngineArgs,
    devices: &[DeviceId],
    open_keys: Option<BTreeSet<builder::Key>>,
) -> Result<()> {
    if devices.is_empty() {
        return Ok(());
    }
    let began = Instant::now();
    let mut module_keys = open_keys.unwrap_or_default();
    if model_runners.len() == launch.world_size as usize
        && let Ok(meta_ranks) = load_ranks(
            background,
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
        return Ok(());
    }
    if let Err(error) = compiler.prepare_load(devices[0], &module_keys, None) {
        tracing::info!(
            %error,
            "sanitizer open-key host staging fell back to rank-local loading"
        );
        return Ok(());
    }

    let mut loaded_count = 0_usize;
    let mut hit_oom = false;
    for &device in devices {
        let Ok(prepared) = compiler.prepare_load(device, &module_keys, None) else {
            break;
        };
        if !prepared.needs_load() {
            continue;
        }
        match finish_load_measured(background, compiler, device, prepared) {
            Ok(images) => loaded_count += images.len(),
            Err(error) => {
                if error
                    .downcast_ref::<platform::Error>()
                    .is_some_and(|e| e.is_out_of_memory() || e.is_quota())
                {
                    hit_oom = true;
                }
                tracing::info!(
                    device = device.0,
                    hit_oom,
                    %error,
                    "sanitizer open-key pre-load stopped; deferring remainder to load_ranks"
                );
                break;
            }
        }
    }

    if loaded_count > 0 {
        settle_sanitizer_devices(background, devices)?;
    }

    tracing::info!(
        devices = devices.len(),
        module_keys = module_keys.len(),
        loaded = loaded_count,
        hit_oom,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer pre-loaded open-key golden modules"
    );
    Ok(())
}

/// Loads staged modules onto `device` inside an exclusive `StorageTag::Sanitizer`
/// [`platform::private::MeasuredWindow`] whenever new driver modules are loaded, directly
/// attributing module-load driver memory growth into the active isolated `PrivateScope`.
fn finish_load_measured(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    device: DeviceId,
    prepared: crate::modules::kernels::PreparedModules,
) -> Result<Vec<(builder::Key, Arc<ops::Image>)>> {
    if !prepared.needs_load() {
        return compiler.finish_load(background, &prepared);
    }
    let window = platform::private::MeasuredWindow::enter(
        background,
        device,
        platform::private::StorageTag::Sanitizer,
        0,
    )
    .with_context(|| format!("entering sanitizer measurement window on {device}"))?;
    let loaded = compiler.finish_load(background, &prepared)?;
    window
        .settle()
        .with_context(|| format!("settling sanitizer module load bytes on {device}"))?;
    Ok(loaded)
}

pub(super) fn compile_and_load(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    device: DeviceId,
    missing: &BTreeSet<builder::Key>,
) -> std::result::Result<Vec<(builder::Key, Arc<ops::Image>)>, Failure> {
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    let prepared = compiler
        .prepare_load(device, missing, None)
        .map_err(|error| Failure::clean(format!("compiling candidate kernels: {error:#}")))?;
    if !prepared.needs_load() {
        return compiler
            .finish_load(background, &prepared)
            .map_err(|error| Failure::poisoned(format!("loading candidate kernels: {error:#}")));
    }
    let window = platform::private::MeasuredWindow::enter(
        background,
        device,
        platform::private::StorageTag::Sanitizer,
        0,
    )
    .map_err(|error| Failure::clean(format!("entering sanitizer measurement window: {error:#}")))?;
    let loaded = compiler
        .finish_load(background, &prepared)
        .map_err(|error| Failure::poisoned(format!("loading candidate kernels: {error:#}")))?;
    window.settle().map_err(|error| {
        Failure::clean(format!("settling sanitizer module load bytes: {error:#}"))
    })?;
    Ok(loaded)
}
