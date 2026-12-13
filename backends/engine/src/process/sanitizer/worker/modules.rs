//! GPU kernel discovery, compilation, and direct module loading for the sanitizer worker.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow};
use hlse_core::updater::FIRST_GENERATION;
use platform::{Background, DeviceId};

use crate::process::topology::ranks::{Backing, LoadedRank, Meeting, ModelRunner, load_ranks};

use super::Failure;
use super::rank::spawn_scoped_with_scope;
use super::replay::with_quiescent_serving_devices;
use crate::process::sanitizer::group::Peers;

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
/// `load_ranks(..., Backing::Sanitizer { compiler: None })`) inside a cluster-wide quiescent
/// serving window (`with_quiescent_serving_devices`), settles NVML storage accounting across
/// devices via `snapshot_driver` / `MeasuredWindow::settle_observed_since`, binds each rank's
/// `rank.kernels`, and then sizes each rank's replay workspaces under those kernels
/// ([`LoadedRank::size_replay_workspaces`]), which a load with no compiler could not: the session
/// sizes each rank's activation region from the result.
pub(super) fn load_golden_modules(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    loaded: &mut [LoadedRank],
    peers: &Peers,
) -> Result<()> {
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

    let (loaded_per_rank, gpu_loads, cached_hits) = stage_and_load_quiescent(
        background,
        compiler,
        &devices,
        &per_rank_keys,
        peers,
        "sanitizer golden modules",
    )?;
    for (rank, modules) in loaded.iter_mut().zip(loaded_per_rank) {
        if !modules.is_empty() {
            rank.kernels = Arc::new(
                crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules),
            );
        }
    }

    // The plan entries that state each kernel's temporary workspace are the modules' own, so the
    // peaks the activation region is sized from are exact only from here on.
    if !loaded.is_empty() {
        size_replay_workspaces(background, loaded)?;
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
/// this host) into `compiler`'s image cache for models whose weight opening launches GPU kernels,
/// routing all uncached `cuLibraryLoadData` calls through a cluster-wide quiescent serving window.
pub(super) fn preload_open_key_modules(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    model_runners: &[ModelRunner],
    launch: &proto::config::EngineArgs,
    devices: &[DeviceId],
    open_keys: Option<BTreeSet<builder::Key>>,
    peers: &Peers,
) -> Result<()> {
    let began = Instant::now();
    let mut module_keys = open_keys.unwrap_or_default();
    if !devices.is_empty()
        && model_runners.len() == launch.world_size as usize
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

    let per_device_keys: Vec<BTreeSet<builder::Key>> = vec![module_keys.clone(); devices.len()];
    let (loaded_count, hit_oom) = match stage_and_load_quiescent(
        background,
        compiler,
        devices,
        &per_device_keys,
        peers,
        "sanitizer open-key modules",
    ) {
        Ok((loaded_per_device, _gpu_loads, _cached_hits)) => {
            let count = loaded_per_device.iter().map(Vec::len).sum();
            (count, false)
        }
        Err(error) => {
            let hit_oom = error
                .downcast_ref::<platform::Error>()
                .is_some_and(|e| e.is_out_of_memory() || e.is_quota());
            tracing::info!(
                hit_oom,
                %error,
                "sanitizer open-key pre-load stopped; deferring remainder to load_ranks"
            );
            (0, hit_oom)
        }
    };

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

/// Loaded GPU kernel images for a single sanitizer rank.
pub(super) type LoadedRankModules = Vec<(builder::Key, Arc<ops::Image>)>;

/// Host-stages `per_rank_keys` onto CPU outside any serving pause, agrees across all sanitizer
/// hosts on whether any uncached CUDA driver module loads (`cuLibraryLoadData`) are needed, loads
/// all uncached modules inside a single cluster-wide quiescent serving window
/// ([`with_quiescent_serving_devices`]), and settles the exact isolated driver-memory delta via
/// `snapshot_driver` -> `MeasuredWindow::settle_observed_since` immediately after serving resumes.
pub(super) fn stage_and_load_quiescent(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    devices: &[DeviceId],
    per_rank_keys: &[BTreeSet<builder::Key>],
    peers: &Peers,
    label: &str,
) -> Result<(Vec<LoadedRankModules>, usize, usize)> {
    debug_assert_eq!(devices.len(), per_rank_keys.len());
    let mut all_keys = BTreeSet::new();
    for keys in per_rank_keys {
        all_keys.extend(keys.iter().cloned());
    }

    // Stage all missing cubins/native libraries on host CPU once before coordinating across hosts
    // or pausing any live serving worker.
    let local_stage: Result<Vec<Option<crate::modules::kernels::PreparedModules>>> = (|| {
        if !all_keys.is_empty()
            && let Some(&first_device) = devices.first()
        {
            compiler
                .prepare_load(first_device, &all_keys, None)
                .with_context(|| format!("staging {label} on host"))?;
        }
        let mut prepared = Vec::with_capacity(devices.len());
        for (&device, keys) in devices.iter().zip(per_rank_keys) {
            if keys.is_empty() {
                prepared.push(None);
                continue;
            }
            let staged = compiler
                .prepare_load(device, keys, None)
                .with_context(|| format!("preparing {label} on {device}"))?;
            prepared.push(Some(staged));
        }
        Ok(prepared)
    })();

    let stage_status: std::result::Result<bool, String> = match &local_stage {
        Ok(prepared) => Ok(prepared
            .iter()
            .flatten()
            .any(crate::modules::kernels::PreparedModules::needs_load)),
        Err(error) => Err(format!("{error:#}")),
    };
    let agreed: std::result::Result<bool, String> = peers
        .agree(stage_status, |parts| {
            let mut any_needs_load = false;
            for part in parts {
                any_needs_load |= part?;
            }
            Ok(any_needs_load)
        })
        .map_err(|failure| anyhow!(failure.reason))?;
    let prepared = local_stage?;
    let any_needs_load = match agreed {
        Ok(flag) => flag,
        Err(reason) => anyhow::bail!("peer host failed staging {label}: {reason}"),
    };

    let mut gpu_loads = 0_usize;
    let mut cached_hits = 0_usize;
    for staged in prepared.iter().flatten() {
        gpu_loads += staged.staged_len();
        cached_hits += staged.cached_len();
    }

    if !any_needs_load {
        let mut loaded = Vec::with_capacity(prepared.len());
        for (device, staged) in devices.iter().zip(&prepared) {
            match staged {
                Some(staged) => loaded.push(
                    compiler
                        .finish_load(background, staged)
                        .with_context(|| format!("reading cached {label} on {device}"))?,
                ),
                None => loaded.push(Vec::new()),
            }
        }
        return Ok((loaded, gpu_loads, cached_hits));
    }

    // Snapshot raw driver bytes per loaded device BEFORE parking serving workers so we never open
    // a `MeasuredWindow` (Storage Server `WindowBegin`) while overlapping serving workers are
    // parked inside the quiescent slot.
    let mut snapshots: Vec<(DeviceId, Option<platform::private::DriverSnapshot>)> = Vec::new();
    for (&device, staged) in devices.iter().zip(&prepared) {
        if staged
            .as_ref()
            .is_some_and(crate::modules::kernels::PreparedModules::needs_load)
            && !snapshots.iter().any(|(seen, _)| *seen == device)
        {
            snapshots.push((device, platform::private::snapshot_driver(device)));
        }
    }

    let loaded = with_quiescent_serving_devices(devices, peers, || {
        let mut out = Vec::with_capacity(prepared.len());
        for (&device, staged) in devices.iter().zip(&prepared) {
            match staged {
                Some(staged) => out.push(
                    compiler
                        .finish_load(background, staged)
                        .with_context(|| format!("loading {label} on {device}"))?,
                ),
                None => out.push(Vec::new()),
            }
        }
        Ok(out)
    })?;

    // Immediately after serving workers resume, settle each loaded device's exact isolated driver
    // byte delta into `StorageTag::Sanitizer`.
    for (device, before) in snapshots {
        if !platform::private::is_registered(device) {
            continue;
        }
        let window = platform::private::MeasuredWindow::enter(
            background,
            device,
            platform::private::StorageTag::Sanitizer,
            0,
        )
        .with_context(|| format!("entering sanitizer measurement window on {device}"))?;
        window
            .settle_observed_since(before)
            .with_context(|| format!("settling {label} driver bytes on {device}"))?;
    }

    Ok((loaded, gpu_loads, cached_hits))
}

/// Maps [`stage_and_load_quiescent`] errors to [`Failure`] for candidate build and diagnostic
/// paths, preserving cancellation vs clean failure classification.
pub(super) fn compile_and_load_quiescent(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
    devices: &[DeviceId],
    per_rank_missing: &[BTreeSet<builder::Key>],
    peers: &Peers,
    label: &str,
) -> std::result::Result<Vec<LoadedRankModules>, Failure> {
    let cancel = peers.cancel_signal();
    let (loaded, _, _) = stage_and_load_quiescent(
        background,
        compiler,
        devices,
        per_rank_missing,
        peers,
        label,
    )
    .map_err(|error| {
        if cancel.is_cancelled() {
            Failure::cancelled(format!("{error:#}"))
        } else {
            Failure::clean(format!("loading {label}: {error:#}"))
        }
    })?;
    Ok(loaded)
}
