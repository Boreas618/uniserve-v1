//! Candidate generation building, kernel replacement, model remodeling, safe release
//! (drop-before-forget), and post-rejection offline per-operator diagnostics.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use platform::driver_gate::GroupMode;
use platform::{Background, DeviceId};
use proto::config::GraphOptions;

use crate::package::PackageModel;
use crate::process::control::host::CancelSignal;
use crate::process::topology::binding::Target;
use crate::process::topology::ranks::{ModelRunner, fewest_units, load_model_weights};
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step;
use crate::runner::{Forward, Runner as _};
use crate::storage::allocation::Storage;
use crate::storage::pool::{CacheRegions, KvStorage, PageTable, PendingEntry};

use super::super::group::Peers;
use super::super::numeric_gate::OperatorCheck;
use super::super::poison::{POISON_WORD, PoisonLayout, build_poison_layout, poison_tables};
use super::super::replay::{ReplayPlan, SuiteOutputs};
use super::Failure;
use super::memory::{
    SANITIZER_UNIT, reserve_outside, sanitizer_cache_config, sanitizer_comparison,
    settle_sanitizer_outside, vmm_granularity,
};
use super::modules::compile_and_load_quiescent;
use super::rank::{GoldenRank, collect_rank_results, reserve_staging, reset_region, spawn_rank};
use super::replay::{StepSync, StepSyncGuard};

struct Opened {
    model: Arc<PackageModel>,
    keys: BTreeSet<ops::LaunchRecord>,
    modules: Vec<(builder::Key, Arc<ops::Image>)>,
    opens: u64,
}

pub(super) type Replacement = (
    Arc<PackageModel>,
    Arc<Mutex<step::ModelRunner>>,
    Option<(Arc<Storage>, usize)>,
    Vec<(weights::WeightKey, bool)>,
);

/// Temporary `PoisonPool` tables/layout (and optional dedicated [`KvStorage`] when the replay
/// plan needs more arena bytes than `GoldenRank::cache` holds) owned by a remodeled candidate
/// whose replay plan requires more pages per slot than `GoldenRank::tables`.
pub(super) struct CandidatePool {
    /// Dedicated `KvStorage` opened when `poison_layout.total_bytes > rank.cache.arena_held_bytes()`;
    /// `None` when `tables` and `poison_layout` fit inside `rank.cache` and were synced in-place.
    pub(super) cache: Option<Arc<Mutex<KvStorage>>>,
    pub(super) tables: PageTable,
    pub(super) poison_layout: PoisonLayout,
    /// Extra `(slot, class, position)` entries synced into `rank.cache` beyond `rank.tables` that
    /// must be cleared when restoring `rank.tables` in-place (`cache.is_none()`).
    pub(super) extra_positions: Vec<(u32, u8, u32)>,
}

/// Returns `true` when `required` demands more slots or more pages on any slot than `held`.
pub(super) fn needs_wider_pages(required: &[u32], held: &[u32]) -> bool {
    required.len() > held.len() || required.iter().zip(held).any(|(need, have)| need > have)
}

/// Returns every `(slot, class, position)` active block present in `next` that is absent from
/// `held`, in deterministic order so restoring `held` in-place clears all extra device table slots.
pub(super) fn extra_block_positions(
    next: &PoisonLayout,
    held: &PoisonLayout,
) -> Vec<(u32, u8, u32)> {
    let existing: BTreeSet<(u32, u8, u32)> = held
        .active_blocks
        .iter()
        .map(|&(slot, class, position, _)| (slot, class, position))
        .collect();
    next.active_blocks
        .iter()
        .map(|&(slot, class, position, _)| (slot, class, position))
        .filter(|key| !existing.contains(key))
        .collect()
}

pub(super) struct Candidate {
    pub(super) kernels: Arc<ops::Generation>,
    pub(super) changed: Vec<String>,
    pub(super) kernel_entries: BTreeSet<String>,
    pub(super) replacement: Option<Replacement>,
    pub(super) pool: Option<CandidatePool>,
    pub(super) opens: u64,
    /// The page-locked staging one step of the replacement runner carves, reserved for as long
    /// as the candidate lives ([`super::rank::reserve_staging`]) and entered around each step;
    /// `None` for a candidate that steps on its rank's own runner, whose staging the rank holds.
    pub(super) staging: Option<Arc<platform::PinnedReservation>>,
}

/// Collects canonical sorted kernel descriptor entries (`operator|entry` plus `module:<key>`)
/// from a rank's profiled launch records and loaded [`ops::Generation`] for cryptographic
/// isomorphic fingerprinting ([`super::super::published::kernel_digest_of`]).
pub(super) fn kernel_entries_of(
    keys: &BTreeSet<ops::LaunchRecord>,
    kernels: &ops::Generation,
    replaced: Option<&BTreeMap<builder::Key, builder::Key>>,
) -> BTreeSet<String> {
    let mut entries = BTreeSet::new();
    for record in keys {
        let op = record.operator.as_ref();
        let resolved = match replaced {
            Some(map) if !map.is_empty() => record.key.retargeted(map).to_string(),
            _ => record.key.to_string(),
        };
        entries.insert(format!("launch:{op}:{resolved}"));
    }
    for key in kernels.module_keys() {
        entries.insert(format!("module:{key}"));
    }
    entries
}

/// Collects canonical sorted kernel descriptor entries across all local [`GoldenRank`]s.
pub(super) fn golden_kernel_entries(ranks: &[GoldenRank]) -> BTreeSet<String> {
    let mut entries = BTreeSet::new();
    for rank in ranks {
        entries.extend(kernel_entries_of(&rank.keys, &rank.kernels, None));
    }
    entries
}

pub(super) struct StagedCandidate {
    pub(super) generation: u64,
    pub(super) candidates: Vec<Candidate>,
    pub(super) outputs: Vec<Option<SuiteOutputs>>,
    pub(super) worst: Option<(usize, f64)>,
}

pub(super) struct Build {
    pub(super) candidates: Vec<Candidate>,
    /// `true` when the candidate has the exact same numerical model options (`same_model_options`)
    /// and compiled Wasm module sections (`same_modules`) as pinned Gen 0 `GoldenRef`, even if
    /// non-semantic manifest formatting (such as `[package.metadata.evoserve]` in `Cargo.toml`)
    /// changed the raw `Package::digest`.
    pub(super) same_golden_modules: bool,
}

type RankCompared = std::result::Result<(usize, f64, Option<String>), String>;

type CandidateReplacement<M, R, G> = (M, R, Option<G>, Vec<(weights::WeightKey, bool)>);

/// Compiles and loads replaced kernel modules across all ranks when model options and module graph
/// structure did not change, routing uncached `cuLibraryLoadData` through a single cluster-wide
/// quiescent serving window.
pub(super) fn build_replaced_candidates(
    background: &Background,
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    generation: u64,
    sources: &Arc<ops::compute::Sources>,
    peers: &Peers,
) -> std::result::Result<Vec<Candidate>, Failure> {
    let cancel = peers.cancel_signal();
    if cancel.is_cancelled() {
        return Err(Failure::cancelled(
            "sanitizer cancelled before building candidate",
        ));
    }

    let mut golden_keys_per_rank = Vec::with_capacity(ranks.len());
    let mut next_per_rank = Vec::with_capacity(ranks.len());
    let mut replaced_per_rank = Vec::with_capacity(ranks.len());
    let mut missing_per_rank = Vec::with_capacity(ranks.len());
    let mut devices = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        rank.watch.phase("compiling and loading replaced modules");
        let golden_keys = crate::modules::kernels::module_keys(&rank.keys)
            .map_err(|error| Failure::clean(format!("reading GoldenRef keys: {error:#}")))?;
        let next = rank
            .kernels
            .next(generation)
            .with_sources(Arc::clone(sources));
        let replaced = next
            .replaced(&golden_keys)
            .map_err(|error| Failure::clean(format!("keying candidate modules: {error}")))?;
        let missing: BTreeSet<builder::Key> = replaced
            .values()
            .filter(|key| rank.kernels.module(key).is_none())
            .cloned()
            .collect();
        golden_keys_per_rank.push(golden_keys);
        next_per_rank.push(next);
        replaced_per_rank.push(replaced);
        missing_per_rank.push(missing);
        devices.push(rank.device);
    }

    let loaded_per_rank = compile_and_load_quiescent(
        background,
        compiler,
        &devices,
        &missing_per_rank,
        peers,
        "replaced candidate modules",
    )?;
    if cancel.is_cancelled() {
        return Err(Failure::cancelled(
            "sanitizer cancelled after compiling candidate modules",
        ));
    }

    let mut candidates = Vec::with_capacity(ranks.len());
    for ((((rank, golden_keys), next), replaced), loaded) in ranks
        .iter()
        .zip(golden_keys_per_rank)
        .zip(next_per_rank)
        .zip(replaced_per_rank)
        .zip(loaded_per_rank)
    {
        let _ =
            settle_sanitizer_outside(rank.client.as_deref(), rank.device, "load_replaced_modules")
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
        let launched =
            crate::process::updates::generation::sourced_modules(&golden_keys, &replaced);
        let superseded: Vec<&builder::Key> = golden_keys.difference(&launched).collect();
        let kernels = Arc::new(
            next.without_modules(superseded.iter().copied())
                .with_modules(loaded),
        );
        let kernel_entries = kernel_entries_of(&rank.keys, &kernels, Some(&replaced));
        candidates.push(Candidate {
            kernels,
            changed: replaced_paths(&rank.keys, &replaced),
            kernel_entries,
            replacement: None,
            pool: None,
            opens: 0,
            staging: None,
        });
    }
    Ok(candidates)
}

/// Opens, profiles, compiles, and remodels candidate runners across all ranks in parallel, rolling
/// back any partial allocations or ephemeral weights if any rank fails. All uncached CUDA module
/// loads (`cuLibraryLoadData`) run inside cluster-wide quiescent serving windows.
pub(super) fn build_remodeled_candidates(
    background: &Background,
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    (buckets, required_pages): (&[Bucket], Option<&[u32]>),
    (generation, sources, stated): (u64, &Arc<ops::compute::Sources>, &GraphOptions),
    peers: &Peers,
) -> std::result::Result<Vec<Candidate>, Failure> {
    let cancel = peers.cancel_signal();
    if cancel.is_cancelled() {
        return Err(Failure::cancelled(
            "sanitizer cancelled before remodeling candidate",
        ));
    }
    let cleanup_partial_weights = |ranks: &[GoldenRank]| -> std::result::Result<(), Failure> {
        let mut released_devices = Vec::new();
        for rank in ranks {
            let partial = rank.store.abandon();
            if !partial.is_empty() {
                forget_weights(
                    background,
                    rank,
                    weights_beside(&partial, &rank.golden_weights),
                )?;
                released_devices.push((rank.client.as_deref(), rank.device));
            }
            rank.store.release_tables();
        }
        let _ = platform::reclaim::flush(background);
        for (client, device) in released_devices {
            let _ = settle_sanitizer_outside(client, device, "abort_remodel_activation_region");
        }
        Ok(())
    };

    let devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();

    // Stage 1: aim each rank and attempt fast model open reusing `rank.kernels`. If any rank
    // encounters a missing open-time kernel, discover meta open-keys, load them in a single
    // cluster-wide quiescent window, and finish opening those ranks.
    let stage1: Vec<std::result::Result<Stage1Open, Failure>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter()
            .enumerate()
            .map(|(index, rank)| {
                spawn_rank(background, scope, index, move |background| {
                    open_rank_stage1(background, rank, (generation, sources, stated), cancel)
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle.join().unwrap_or_else(|_| {
                    Err(Failure::poisoned(format!(
                        "opening candidate model on sanitizer rank {index} panicked"
                    )))
                }),
                Err(error) => Err(Failure::poisoned(format!(
                    "starting sanitizer rank {index}'s thread: {error}"
                ))),
            })
            .collect()
    });
    let mut stage1 = match collect_rank_results(stage1) {
        Ok(opened) => opened,
        Err(failure) => {
            cleanup_partial_weights(ranks)?;
            return Err(failure);
        }
    };

    let local_needs_open_load = stage1
        .iter()
        .any(|entry| matches!(entry.state, OpenState::NeedsMeta { .. }));
    let any_needs_open_load = match peers.agree(local_needs_open_load, |parts| {
        parts.into_iter().any(|need| need)
    }) {
        Ok(flag) => flag,
        Err(failure) => {
            cleanup_partial_weights(ranks)?;
            return Err(failure);
        }
    };
    if any_needs_open_load {
        let open_missing: Vec<BTreeSet<builder::Key>> = stage1
            .iter()
            .map(|entry| match &entry.state {
                OpenState::NeedsMeta { missing, .. } => missing.clone(),
                OpenState::Ready(_) => BTreeSet::new(),
            })
            .collect();
        let open_loaded = match compile_and_load_quiescent(
            background,
            compiler,
            &devices,
            &open_missing,
            peers,
            "candidate open-key modules",
        ) {
            Ok(loaded) => loaded,
            Err(failure) => {
                cleanup_partial_weights(ranks)?;
                return Err(failure);
            }
        };
        let reopened: Vec<std::result::Result<Opened, Failure>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .iter()
                .zip(stage1.iter_mut())
                .zip(open_loaded)
                .enumerate()
                .map(|(index, ((rank, entry), modules))| {
                    spawn_rank(background, scope, index, move |background| {
                        finish_meta_open(background, rank, entry, modules, generation)
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, spawned)| match spawned {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "reopening candidate model on sanitizer rank {index} panicked"
                        )))
                    }),
                    Err(error) => Err(Failure::poisoned(format!(
                        "starting sanitizer rank {index}'s thread: {error}"
                    ))),
                })
                .collect()
        });
        let reopened = match collect_rank_results(reopened) {
            Ok(opened) => opened,
            Err(failure) => {
                cleanup_partial_weights(ranks)?;
                return Err(failure);
            }
        };
        for (entry, opened) in stage1.iter_mut().zip(reopened) {
            entry.state = OpenState::Ready(opened);
        }
    }

    // Stage 2: finish recording candidate weights and profile each rank's shadow model to collect
    // all missing candidate module keys, then load them across all hosts inside ONE quiescent
    // serving window.
    let profiled: Vec<std::result::Result<ProfiledRank, Failure>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter()
            .zip(stage1)
            .enumerate()
            .map(|(index, (rank, entry))| {
                spawn_rank(background, scope, index, move |background| {
                    profile_opened_rank(
                        background,
                        rank,
                        entry,
                        buckets,
                        (generation, sources, stated),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle.join().unwrap_or_else(|_| {
                    Err(Failure::poisoned(format!(
                        "profiling candidate model on sanitizer rank {index} panicked"
                    )))
                }),
                Err(error) => Err(Failure::poisoned(format!(
                    "starting sanitizer rank {index}'s thread: {error}"
                ))),
            })
            .collect()
    });
    let profiled = match collect_rank_results(profiled) {
        Ok(items) => items,
        Err(failure) => {
            cleanup_partial_weights(ranks)?;
            return Err(failure);
        }
    };

    let missing_per_rank: Vec<BTreeSet<builder::Key>> =
        profiled.iter().map(|item| item.missing.clone()).collect();
    let loaded_per_rank = match compile_and_load_quiescent(
        background,
        compiler,
        &devices,
        &missing_per_rank,
        peers,
        "remodeled candidate modules",
    ) {
        Ok(loaded) => loaded,
        Err(failure) => {
            // Release recorded candidate weights on every rank before returning.
            for (rank, item) in ranks.iter().zip(profiled) {
                drop(item.opened);
                let _ = forget_weights(
                    background,
                    rank,
                    weights_beside(&item.order, &rank.golden_weights),
                );
                rank.store.release_tables();
            }
            let _ = platform::reclaim::flush(background);
            for rank in ranks.iter() {
                let _ = settle_sanitizer_outside(
                    rank.client.as_deref(),
                    rank.device,
                    "abort_remodel_activation_region",
                );
            }
            return Err(failure);
        }
    };

    // Stage 3: size workspaces, allocate candidate activation regions/pools, and construct
    // shadow runners in parallel across ranks.
    let mut outcomes: Vec<std::result::Result<Candidate, Failure>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(profiled)
            .zip(loaded_per_rank)
            .enumerate()
            .map(|(index, ((rank, item), loaded))| {
                spawn_rank(background, scope, index, move |background| {
                    finish_remodel_rank(
                        background,
                        (buckets, required_pages),
                        (&*rank, index),
                        item,
                        loaded,
                        (generation, sources, stated),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle.join().unwrap_or_else(|_| {
                    Err(Failure::poisoned(format!(
                        "remodeling sanitizer rank {index} panicked"
                    )))
                }),
                Err(error) => Err(Failure::poisoned(format!(
                    "starting sanitizer rank {index}'s thread: {error}"
                ))),
            })
            .collect()
    });
    if outcomes.iter().any(Result::is_err) {
        let mut released_devices = Vec::new();
        for (rank, outcome) in ranks.iter().zip(&mut outcomes) {
            match outcome {
                Ok(candidate) => {
                    let had_replacement = candidate.replacement.is_some();
                    let had_pool = candidate.pool.is_some();
                    let _ = release_candidate_replacement(candidate.replacement.take(), |order| {
                        forget_weights(
                            background,
                            rank,
                            weights_beside(&order, &rank.golden_weights),
                        )
                    })?;
                    restore_candidate_pool(rank, candidate.pool.take())?;
                    if had_replacement || had_pool {
                        released_devices.push((rank.client.as_deref(), rank.device));
                    }
                }
                Err(_) => {
                    let partial = rank.store.abandon();
                    if !partial.is_empty() {
                        forget_weights(
                            background,
                            rank,
                            weights_beside(&partial, &rank.golden_weights),
                        )?;
                    }
                }
            }
        }
        let failure = collect_rank_results(outcomes)
            .err()
            .unwrap_or_else(|| Failure::clean("remodeling failed"));
        let _ = platform::reclaim::flush(background);
        for (client, device) in released_devices {
            let _ = settle_sanitizer_outside(client, device, "abort_remodel_activation_region");
        }
        for rank in ranks.iter() {
            rank.store.abandon();
            rank.store.release_tables();
        }
        return Err(failure);
    }
    collect_rank_results(outcomes)
}

enum OpenState {
    Ready(Opened),
    NeedsMeta {
        keyed: Arc<ops::Generation>,
        open_keys: BTreeSet<ops::LaunchRecord>,
        missing: BTreeSet<builder::Key>,
    },
}

struct Stage1Open {
    began: Instant,
    aimed: ModelRunner,
    experts: ops::family::ExpertOrder,
    state: OpenState,
}

struct ProfiledRank {
    began: Instant,
    opened_at: Duration,
    profiled_at: Duration,
    opened: Opened,
    order: Vec<(weights::WeightKey, bool)>,
    profile: step::ShadowProfile,
    keys: BTreeSet<ops::LaunchRecord>,
    wanted: BTreeSet<builder::Key>,
    missing: BTreeSet<builder::Key>,
}

fn open_rank_stage1(
    background: &Background,
    rank: &GoldenRank,
    (generation, sources, stated): (u64, &Arc<ops::compute::Sources>, &GraphOptions),
    cancel: &CancelSignal,
) -> std::result::Result<Stage1Open, Failure> {
    if cancel.is_cancelled() {
        return Err(Failure::cancelled(
            "sanitizer cancelled before opening candidate model",
        ));
    }
    let began = Instant::now();
    let target = target(&rank.model_runner, stated);
    let aimed = rank
        .model_runner
        .aimed(&target)
        .map_err(|error| Failure::clean(format!("aiming the sanitizer rank: {error:#}")))?;
    let experts = aimed.experts();

    rank.watch.phase("opening candidate model");
    let keyed = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources)),
    );
    let opened = load_model_weights(
        background,
        &aimed,
        &rank.store.bound(background),
        &experts,
        (rank.device, &keyed),
    );
    let state = match opened {
        Ok((model, keys)) => OpenState::Ready(Opened {
            model,
            keys,
            modules: Vec::new(),
            opens: 1,
        }),
        Err(error) if crate::modules::kernels::missing_module(&error) => {
            tracing::info!(
                generation,
                %error,
                "candidate open launches a kernel absent from GoldenRef: reading keys over meta \
                 weights"
            );
            rank.store.abandon();
            let opening = ops::Context::meta(None);
            opening.set_kernels(Arc::new(
                crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)),
            ));
            opening.record_launches();
            {
                let _guard = opening.enter();
                aimed.load_text(background, &weights::MetaWeights::new(), &experts)
            }
            .map_err(|error| Failure::clean(format!("loading candidate meta model: {error:#}")))?;
            let open_keys: BTreeSet<ops::LaunchRecord> = opening
                .take_launches()
                .into_iter()
                .map(|record| record.key_only())
                .collect();
            let missing: BTreeSet<builder::Key> = crate::modules::kernels::module_keys(&open_keys)
                .map_err(|error| Failure::clean(format!("reading candidate open keys: {error:#}")))?
                .into_iter()
                .filter(|key| keyed.module(key).is_none())
                .collect();
            OpenState::NeedsMeta {
                keyed,
                open_keys,
                missing,
            }
        }
        Err(error) => {
            return Err(Failure::poisoned(format!(
                "opening candidate model: {error:#}"
            )));
        }
    };
    Ok(Stage1Open {
        began,
        aimed,
        experts,
        state,
    })
}

fn finish_meta_open(
    background: &Background,
    rank: &GoldenRank,
    entry: &mut Stage1Open,
    modules: Vec<(builder::Key, Arc<ops::Image>)>,
    generation: u64,
) -> std::result::Result<Opened, Failure> {
    let state = std::mem::replace(
        &mut entry.state,
        OpenState::NeedsMeta {
            keyed: Arc::clone(&rank.kernels),
            open_keys: BTreeSet::new(),
            missing: BTreeSet::new(),
        },
    );
    match state {
        OpenState::Ready(opened) => Ok(opened),
        OpenState::NeedsMeta {
            keyed, open_keys, ..
        } => {
            let keyed = Arc::new(keyed.next(generation).with_modules(modules.clone()));
            let (model, keys) = load_model_weights(
                background,
                &entry.aimed,
                &rank.store.bound(background),
                &entry.experts,
                (rank.device, &keyed),
            )
            .map_err(|error| Failure::poisoned(format!("opening candidate model: {error:#}")))?;
            Ok(Opened {
                model,
                keys: keys.into_iter().chain(open_keys).collect(),
                modules,
                opens: 3,
            })
        }
    }
}

fn profile_opened_rank(
    background: &Background,
    rank: &GoldenRank,
    entry: Stage1Open,
    buckets: &[Bucket],
    (generation, sources, stated): (u64, &Arc<ops::compute::Sources>, &GraphOptions),
) -> std::result::Result<ProfiledRank, Failure> {
    let Stage1Open { began, state, .. } = entry;
    let OpenState::Ready(opened) = state else {
        return Err(Failure::clean(
            "candidate model did not complete open before profiling",
        ));
    };
    let order = rank
        .store
        .finish(background)
        .map_err(|error| Failure::poisoned(format!("recording candidate weights: {error}")))?;
    let opened_at = began.elapsed();

    let unserved =
        Arc::new(crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)));
    let width = stated.num_speculative_tokens.saturating_add(1);
    rank.watch.phase("profiling candidate model");
    let profile = service::lock(&rank.runner)
        .profile_shadow_model(background, &opened.model, &unserved, buckets, width)
        .map_err(|error| Failure::clean(format!("profiling candidate model: {error}")))?;
    let mut keys = profile.keys.clone();
    keys.extend(opened.keys.iter().cloned());
    let profiled_at = began.elapsed();

    let wanted = crate::modules::kernels::module_keys(&keys)
        .map_err(|error| Failure::clean(format!("reading candidate keys: {error:#}")))?;
    let missing: BTreeSet<builder::Key> = wanted
        .iter()
        .filter(|key| rank.kernels.module(key).is_none())
        .filter(|key| !opened.modules.iter().any(|(loaded, _)| loaded == *key))
        .cloned()
        .collect();
    rank.watch.phase("compiling and loading candidate modules");

    Ok(ProfiledRank {
        began,
        opened_at,
        profiled_at,
        opened,
        order,
        profile,
        keys,
        wanted,
        missing,
    })
}

/// Finishes remodeling one rank after cluster-wide quiescent candidate module loading, booking
/// exact activation memory in Storage Server `DeviceStorage` (`Item::Sanitizer`).
fn finish_remodel_rank(
    background: &Background,
    (buckets, required_pages): (&[Bucket], Option<&[u32]>),
    (rank, index): (&GoldenRank, usize),
    item: ProfiledRank,
    mut loaded: Vec<(builder::Key, Arc<ops::Image>)>,
    (generation, sources, stated): (u64, &Arc<ops::compute::Sources>, &GraphOptions),
) -> std::result::Result<Candidate, Failure> {
    let ProfiledRank {
        began,
        opened_at,
        profiled_at,
        opened,
        order,
        profile,
        keys,
        wanted,
        ..
    } = item;
    let width = stated.num_speculative_tokens.saturating_add(1);
    loaded.extend(opened.modules);
    let compiled_at = began.elapsed();

    let unreached: Vec<builder::Key> = rank
        .kernels
        .module_keys()
        .filter(|key| !wanted.contains(*key))
        .cloned()
        .collect();
    let kernels = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources))
            .without_modules(&unreached)
            .with_modules(loaded),
    );

    // Query exact plan-sized temporary workspaces (such as trtllm multi-CTA attention scratch) now
    // that candidate modules are loaded, without allocating GPU scratch or launching kernels.
    let ((planned_peaks, planned_state), rank_inputs_bytes, held_state) = {
        let runner = service::lock(&rank.runner);
        let planned = runner
            .size_shadow_workspaces(background, &opened.model, &kernels, buckets, width)
            .map_err(|error| Failure::clean(format!("sizing candidate workspaces: {error}")))?;
        (
            planned,
            runner.graphs().inputs_bytes(),
            runner.graphs().state_bytes(),
        )
    };
    let mut profiles = profile.profiles;
    profiles.plan_peaks(&planned_peaks, planned_state);
    let planned_region = profiles
        .region_bytes(profile.inputs_bytes)
        .max(profile.peak);

    // When replaying a predecessor's wider speculative steps demands more blocks per slot than
    // `rank.tables` holds, prepare a `PoisonLayout` + `PageTable` covering `required_pages`:
    // reuse `rank.cache`'s existing arena in-place whenever it fits (zero extra HBM), or open a
    // temporary exact-sized `KvStorage` when `pred_poison.total_bytes` exceeds `arena_held`.
    enum PlannedPool {
        None,
        InPlace {
            tables: PageTable,
            poison: PoisonLayout,
            extra_positions: Vec<(u32, u8, u32)>,
        },
        Dedicated {
            tables: PageTable,
            poison: PoisonLayout,
            config: crate::storage::pool::KvCacheConfig,
            bytes: u64,
        },
    }
    let planned_pool = match required_pages {
        Some(pages) => {
            let (rank_layout, arena_held) = {
                let cache = service::lock(&rank.cache);
                (Arc::clone(cache.layout()), cache.arena_held_bytes())
            };
            let pred_poison = build_poison_layout(&rank_layout, pages);
            let pred_tables =
                poison_tables(&rank_layout, pages, &pred_poison).map_err(|error| {
                    Failure::clean(format!(
                        "building predecessor-step PoisonPool tables: {error:#}"
                    ))
                })?;
            if pred_poison.total_bytes <= arena_held {
                let extra_positions = extra_block_positions(&pred_poison, &rank.poison_layout);
                PlannedPool::InPlace {
                    tables: pred_tables,
                    poison: pred_poison,
                    extra_positions,
                }
            } else {
                let units = u32::try_from(pred_poison.total_bytes.div_ceil(SANITIZER_UNIT))
                    .map_err(|_| {
                        Failure::clean("predecessor-step PoisonPool exceeds arena unit limit")
                    })?
                    .max(fewest_units(&rank_layout, SANITIZER_UNIT));
                let mut pred_config = rank
                    .model_runner
                    .step_config(opened.model.as_ref())
                    .map_err(|error| {
                        Failure::clean(format!("sizing predecessor-step config: {error:#}"))
                    })?;
                pred_config.buckets = Buckets::new(buckets.to_vec());
                let step =
                    step::ModelRunner::step_counts(&pred_config, !rank_layout.fields.is_empty());
                let cache_config = sanitizer_cache_config(
                    &rank.model_runner,
                    Arc::clone(&rank_layout),
                    (units, SANITIZER_UNIT),
                    step,
                );
                let bytes = u64::from(units)
                    .saturating_mul(SANITIZER_UNIT)
                    .saturating_add(cache_config.fixed_bytes());
                PlannedPool::Dedicated {
                    tables: pred_tables,
                    poison: pred_poison,
                    config: cache_config,
                    bytes,
                }
            }
        }
        None => PlannedPool::None,
    };

    // Exact activation region + shape-extra + optional dedicated pool allocation (zero headroom):
    // reuse `GoldenRank`'s region when the candidate's planned peak, input block, and call state
    // all fit; otherwise book exact VMM-rounded peak plus any shape-extra bytes (excluding spare
    // step pages when a dedicated pool supplies its own natively-sized step pages) in
    // `DeviceStorage`.
    let peak = (planned_region as usize).max(1);
    let client = rank.client.as_deref();
    let mut prior_outside: Option<u64> = None;
    let fits = peak <= rank.region_bytes
        && profiles.state() <= held_state
        && profile.inputs_bytes <= rank_inputs_bytes;
    let region_bytes = if fits {
        0
    } else {
        let granularity = vmm_granularity(background, rank.device)
            .map_err(|error| Failure::clean(format!("{error:#}")))?;
        peak.next_multiple_of(granularity)
    };
    let (shape_extra, pool_bytes) = match &planned_pool {
        PlannedPool::Dedicated { bytes, .. } => (
            profile.shape_bytes.saturating_sub(profile.shape_pages),
            *bytes,
        ),
        PlannedPool::None | PlannedPool::InPlace { .. } => (profile.shape_bytes, 0),
    };
    let extra_bytes = (region_bytes as u64)
        .checked_add(shape_extra)
        .and_then(|total| total.checked_add(pool_bytes))
        .ok_or_else(|| Failure::clean("sanitizer candidate reservation overflow"))?;
    if extra_bytes > 0 {
        let base = match client {
            Some(client) => client
                .sanitizer_usage(rank.device)
                .map_err(|error| Failure::clean(format!("{error:#}")))?,
            None => 0,
        };
        let next = base
            .checked_add(extra_bytes)
            .ok_or_else(|| Failure::clean("sanitizer activation reservation overflow"))?;
        reserve_outside(client, rank.device, next)
            .map_err(|error| Failure::clean(format!("{error:#}")))?;
        prior_outside = Some(base);
    }
    let (range, region) = match fits {
        true => (None, None),
        false => {
            let region =
                Storage::linear(background, rank.device, region_bytes).map_err(|error| {
                    if let Some(base) = prior_outside {
                        let _ = reserve_outside(client, rank.device, base);
                    }
                    Failure::poisoned(format!("allocating candidate activation region: {error}"))
                })?;
            (Some(region.lease()), Some((region, region_bytes)))
        }
    };
    let pool = match planned_pool {
        PlannedPool::None => None,
        PlannedPool::InPlace {
            tables,
            poison,
            extra_positions,
        } => {
            service::lock(&rank.cache)
                .sync_tables(&tables, Some(&rank.stream))
                .and_then(|()| Ok(rank.stream.synchronize()?))
                .map_err(|error| {
                    if let Some(base) = prior_outside {
                        let _ = reserve_outside(client, rank.device, base);
                    }
                    Failure::poisoned(format!(
                        "syncing predecessor-step PoisonPool tables: {error}"
                    ))
                })?;
            Some(CandidatePool {
                cache: None,
                tables,
                poison_layout: poison,
                extra_positions,
            })
        }
        PlannedPool::Dedicated {
            tables,
            poison,
            config,
            ..
        } => {
            let local_storage = crate::storage::exclusive::LocalStorage::with_cancel(
                client.and_then(|c| c.cancel().cloned()),
            );
            let classes = config.layout.classes.len();
            let mut pred_cache = KvStorage::open(
                background,
                config,
                (rank.device, &[], super::super::SANITIZER_ENGINE_ID),
                &local_storage,
                &rank.stream,
            )
            .map_err(|error| {
                if let Some(base) = prior_outside {
                    let _ = reserve_outside(client, rank.device, base);
                }
                Failure::poisoned(format!(
                    "opening predecessor-step PoisonPool arena: {error}"
                ))
            })?;
            pred_cache
                .set_regions(CacheRegions {
                    arena: 0,
                    arena_ro: None,
                    host: vec![None; classes],
                })
                .and_then(|()| pred_cache.sync_tables(&tables, Some(&rank.stream)))
                .and_then(|()| Ok(rank.stream.synchronize()?))
                .map_err(|error| {
                    if let Some(base) = prior_outside {
                        let _ = reserve_outside(client, rank.device, base);
                    }
                    Failure::poisoned(format!(
                        "initializing predecessor-step PoisonPool arena: {error}"
                    ))
                })?;
            Some(CandidatePool {
                cache: Some(Arc::new(Mutex::new(pred_cache))),
                tables,
                poison_layout: poison,
                extra_positions: Vec::new(),
            })
        }
    };
    rank.watch.phase("opening candidate runner");
    let remodeled = {
        let dedicated_guard = pool
            .as_ref()
            .and_then(|pool| pool.cache.as_ref())
            .map(|cache| service::lock(cache));
        service::lock(&rank.runner).remodel_shadow(
            background,
            (&opened.model, Arc::clone(&kernels)),
            (buckets, dedicated_guard.as_deref()),
            (range, profile.inputs.max(1)),
            &profiles,
            width,
        )
    };
    let runner = match remodeled {
        Ok(runner) => runner,
        Err(error) => {
            let _ = restore_candidate_pool(rank, pool);
            if let Some(base) = prior_outside {
                let _ = reserve_outside(client, rank.device, base);
            }
            return Err(Failure::poisoned(format!(
                "opening candidate runner: {error}"
            )));
        }
    };
    let staging = match reserve_staging(background, rank.device, runner.host_staging()) {
        Ok(staging) => staging,
        Err(error) => {
            let _ = restore_candidate_pool(rank, pool);
            if let Some(base) = prior_outside {
                let _ = reserve_outside(client, rank.device, base);
            }
            return Err(Failure::poisoned(format!(
                "reserving the candidate runner's staging: {error:#}"
            )));
        }
    };
    let _ = settle_sanitizer_outside(client, rank.device, "remodel_candidate")
        .map_err(|error| Failure::clean(format!("{error:#}")))?;

    tracing::info!(
        generation,
        rank = index,
        opens = opened.opens,
        profiled_buckets = buckets.len(),
        open_ms = opened_at.as_millis() as u64,
        profile_ms = (profiled_at - opened_at).as_millis() as u64,
        compile_ms = (compiled_at - profiled_at).as_millis() as u64,
        runner_ms = (began.elapsed() - compiled_at).as_millis() as u64,
        "sanitizer rank opened, profiled, and compiled candidate"
    );

    let changed = changed_paths(&rank.keys, &keys);
    let kernel_entries = kernel_entries_of(&keys, &kernels, None);
    Ok(Candidate {
        kernels,
        changed,
        kernel_entries,
        replacement: Some((opened.model, Arc::new(Mutex::new(*runner)), region, order)),
        pool,
        opens: opened.opens,
        staging,
    })
}

/// Releases a batch of candidate replacements on every rank in the mandatory drop-before-forget
/// order: candidate `(runner, model, region)` are dropped first so every tensor lease over
/// ephemeral candidate weight storage is gone before `forget_weights` triggers VMM flush/free.
pub(super) fn release_candidates(
    background: &Background,
    ranks: &[GoldenRank],
    compiler: &crate::modules::kernels::Compiler,
    candidates: Vec<Candidate>,
    abandon: bool,
    phase: &str,
) -> std::result::Result<(), Failure> {
    let mut released_devices = Vec::new();
    for (rank, candidate) in ranks.iter().zip(candidates) {
        let gen_number = candidate.kernels.number();
        if candidate.replacement.is_none() {
            Forward::graphs(&*service::lock(&rank.runner)).evict_shadow_generation(gen_number);
        }
        let had_replacement = candidate.replacement.is_some();
        let had_pool = candidate.pool.is_some();
        let _ = release_candidate_replacement(candidate.replacement, |order| {
            forget_weights(
                background,
                rank,
                weights_beside(&order, &rank.golden_weights),
            )
        })?;
        restore_candidate_pool(rank, candidate.pool)?;
        if had_replacement || had_pool {
            released_devices.push((rank.client.as_deref(), rank.device));
        }
        if abandon {
            rank.store.abandon();
        }
        rank.store.release_tables();
    }
    release_unused_modules(background, compiler);
    for (client, device) in released_devices {
        let _ = settle_sanitizer_outside(client, device, phase);
    }
    Ok(())
}

pub(super) fn release_unused_modules(
    background: &Background,
    compiler: &crate::modules::kernels::Compiler,
) {
    let unloaded = compiler.release_unused_images();
    let released_modules = crate::modules::release_unused_modules();
    if let Err(error) = platform::reclaim::flush(background) {
        tracing::warn!(%error, "sanitizer released modules were not reclaimed");
    }
    tracing::info!(
        unloaded,
        released_modules,
        "sanitizer released unused intermediate modules"
    );
}

/// Restores `rank`'s `PoisonPool` device tables after a candidate's runner has been dropped:
/// drops any dedicated temporary [`KvStorage`], or clears extra block positions and re-syncs
/// `rank.tables` into `rank.cache` when the wider layout ran in-place.
fn restore_candidate_pool(
    rank: &GoldenRank,
    pool: Option<CandidatePool>,
) -> std::result::Result<(), Failure> {
    let Some(pool) = pool else {
        return Ok(());
    };
    if let Some(cache) = pool.cache {
        drop(cache);
        return Ok(());
    }
    let clears = pool
        .extra_positions
        .iter()
        .map(|&(slot, class, position)| PendingEntry {
            slot,
            class,
            position,
            pages: &[],
            writable: false,
            reset: false,
            imported: false,
        });
    let entries = clears.chain(rank.tables.pending());
    service::lock(&rank.cache)
        .sync_entries(entries, Some(&rank.stream))
        .and_then(|()| Ok(rank.stream.synchronize()?))
        .map_err(|error| {
            Failure::poisoned(format!(
                "restoring sanitizer rank PoisonPool tables: {error}"
            ))
        })?;
    Ok(())
}

/// Enforces the mandatory drop-before-forget order for candidate replacements: `(runner, model,
/// region)` are dropped completely before `forget` receives the weight list so every tensor lease
/// over ephemeral candidate weight storage is gone before VMM flush and free. Returns whether the
/// replacement held a dedicated activation region.
pub(super) fn release_candidate_replacement<M, R, G>(
    replacement: Option<CandidateReplacement<M, R, G>>,
    forget: impl FnOnce(Vec<(weights::WeightKey, bool)>) -> std::result::Result<(), Failure>,
) -> std::result::Result<bool, Failure> {
    let Some((model, runner, region, order)) = replacement else {
        return Ok(false);
    };
    let had_region = region.is_some();
    drop((runner, model, region));
    forget(order)?;
    Ok(had_region)
}

fn weights_beside(
    order: &[(weights::WeightKey, bool)],
    kept: &[(weights::WeightKey, bool)],
) -> Vec<weights::WeightKey> {
    let mut seen: HashSet<&weights::WeightKey> = kept
        .iter()
        .filter(|(_, writable)| !*writable)
        .map(|(key, _)| key)
        .collect();
    order
        .iter()
        .filter(|(key, writable)| !*writable && seen.insert(key))
        .map(|(key, _)| key.clone())
        .collect()
}

fn forget_weights(
    background: &Background,
    rank: &GoldenRank,
    weights: Vec<weights::WeightKey>,
) -> std::result::Result<(), Failure> {
    if weights.is_empty() {
        return Ok(());
    }
    let count = weights.len();
    rank.store.forget(background, &weights).map_err(|error| {
        Failure::poisoned(format!(
            "giving back {count} weights on {}: {error}",
            rank.device
        ))
    })?;
    Ok(())
}

/// Post-rejection offline per-operator diagnostic: called ONLY after `evaluate_gate` returned
/// `Verdict::Refused`. Allocates exact diagnostic memory through Storage Server `DeviceStorage` on
/// demand and releases it immediately after the diagnostic finishes.
pub(super) fn compare_operators_offline(
    background: &Background,
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    plan: &ReplayPlan,
    staged: &mut StagedCandidate,
    peers: &Peers,
) -> std::result::Result<Option<OperatorCheck>, Failure> {
    peers.check_cancelled()?;
    let Some((step, _)) = staged.worst else {
        return Ok(None);
    };
    let changed: BTreeSet<String> = staged
        .candidates
        .iter()
        .flat_map(|candidate| candidate.changed.iter().cloned())
        .collect();
    let changed = peers.agree(changed, |parts| {
        parts.into_iter().flatten().collect::<BTreeSet<String>>()
    })?;
    if changed.is_empty() {
        return Ok(None);
    }
    let mut check = OperatorCheck {
        step: plan
            .steps
            .get(step)
            .map_or_else(String::new, |step| step.label.clone()),
        changed: changed.into_iter().collect(),
        ..OperatorCheck::default()
    };

    let mut missing_per_rank = Vec::with_capacity(ranks.len());
    let mut devices = Vec::with_capacity(ranks.len());
    let mut discover_err: Option<String> = None;
    for rank in ranks.iter() {
        devices.push(rank.device);
        if rank.differences || discover_err.is_some() {
            missing_per_rank.push(BTreeSet::new());
            continue;
        }
        rank.watch.phase("loading offline diagnostic kernels");
        let layouts = Forward::graphs(&*service::lock(&rank.runner)).written_layouts();
        let keys: BTreeSet<ops::LaunchRecord> = ops::comparison::profile_difference(
            Arc::clone(&rank.kernels),
            rank.model.packages(),
            &layouts,
        )
        .into_iter()
        .map(|record| record.key_only())
        .collect();
        match crate::modules::kernels::module_keys(&keys) {
            Ok(wanted) => {
                let missing: BTreeSet<builder::Key> = wanted
                    .into_iter()
                    .filter(|key| rank.kernels.module(key).is_none())
                    .collect();
                missing_per_rank.push(missing);
            }
            Err(error) => {
                discover_err = Some(format!("{error:#}"));
                missing_per_rank.push(BTreeSet::new());
            }
        }
    }
    let refused = peers.agree(discover_err, |parts| parts.into_iter().flatten().next())?;
    if let Some(reason) = refused {
        check.refused = Some(reason);
        return Ok(Some(check));
    }

    let load_result = compile_and_load_quiescent(
        background,
        compiler,
        &devices,
        &missing_per_rank,
        peers,
        "offline diagnostic kernels",
    );
    let load_err = load_result
        .as_ref()
        .err()
        .map(|failure| failure.reason.clone());
    let refused = peers.agree(load_err, |parts| parts.into_iter().flatten().next())?;
    if let Some(reason) = refused {
        check.refused = Some(reason);
        return Ok(Some(check));
    }
    for (rank, loaded) in ranks.iter_mut().zip(load_result.unwrap_or_default()) {
        if !loaded.is_empty() {
            rank.kernels = Arc::new(
                rank.kernels
                    .next(rank.kernels.number())
                    .with_modules(loaded),
            );
        }
        rank.differences = true;
    }

    let target_bucket = &plan.buckets[plan.steps[step].bucket];
    let local_has_comparison =
        ranks
            .iter()
            .zip(staged.candidates.iter())
            .any(|(rank, candidate)| {
                let runner = match candidate.replacement.as_ref() {
                    Some((_, runner, _, _)) => service::lock(runner),
                    None => service::lock(&rank.runner),
                };
                Forward::graphs(&*runner).shadow_peak(std::slice::from_ref(target_bucket)) > 0
            });
    let any_has_comparison =
        peers.agree(local_has_comparison, |parts| parts.into_iter().any(|v| v))?;
    if !any_has_comparison {
        return Ok(Some(check));
    }

    let slots = &plan.active_slots;
    let cancel = peers.cancel_signal();
    let sync = StepSync::new(ranks.len(), Arc::clone(cancel));
    let results: Vec<Result<ops::Compared>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(staged.candidates.iter_mut())
            .enumerate()
            .map(|(index, (rank, candidate))| {
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(cancel);
                spawn_rank(background, scope, index, move |background| {
                    compare_rank_offline(
                        background,
                        rank,
                        candidate,
                        plan,
                        (step, slots),
                        (&sync, &cancel, peers),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow!("offline operator diagnostic panicked"))),
                Err(error) => Err(anyhow!("starting sanitizer rank {index}'s thread: {error}")),
            })
            .collect()
    });
    let local: Vec<RankCompared> = results
        .into_iter()
        .map(|result| {
            result
                .map(|compared| (compared.calls, f64::from(compared.largest), compared.worst))
                .map_err(|error| format!("{error:#}"))
        })
        .collect();
    let (calls, largest, worst, refused) = peers.agree(local, |parts| {
        let mut merged = OperatorCheck::default();
        for result in parts.into_iter().flatten() {
            match result {
                Ok((calls, largest, worst)) => {
                    merged.calls += calls;
                    let worse =
                        largest.is_nan() || largest > merged.largest || merged.worst.is_none();
                    if !merged.largest.is_nan() && worse && worst.is_some() {
                        merged.largest = largest;
                        merged.worst = worst;
                    }
                }
                Err(reason) => {
                    merged.refused = Some(reason);
                    break;
                }
            }
        }
        (merged.calls, merged.largest, merged.worst, merged.refused)
    })?;
    check.calls = calls;
    check.largest = largest;
    check.worst = worst;
    check.refused = refused;
    Ok(Some(check))
}

/// Runs one rank's offline diagnostic step sequence (`0..prefix_steps` followed by the target
/// step) under [`StepSyncGuard`] so every rank—including asymmetric ranks whose `comparison` is
/// `None` (`shadow_peak == 0`)—participates in every [`StepSync`] barrier and collective step
/// without deadlocking sibling ranks, and any early failure aborts [`StepSync`] immediately.
pub(super) fn run_offline_step_sequence<S, C, T>(
    state: &mut S,
    prefix_steps: usize,
    comparison: Option<C>,
    (sync, cancel): (&StepSync, &CancelSignal),
    mut run_prefix: impl FnMut(&mut S, usize) -> Result<()>,
    run_target_diagnostic: impl FnOnce(&mut S, C) -> Result<T>,
    run_target_participate: impl FnOnce(&mut S) -> Result<T>,
) -> Result<T> {
    if cancel.is_cancelled() {
        bail!("sanitizer offline diagnostic cancelled");
    }
    let sync_guard = StepSyncGuard::new(sync, "sanitizer rank exited offline diagnostic early");
    for index in 0..prefix_steps {
        if cancel.is_cancelled() {
            bail!("sanitizer offline diagnostic cancelled");
        }
        run_prefix(state, index)?;
    }
    if cancel.is_cancelled() {
        bail!("sanitizer offline diagnostic cancelled");
    }
    let result = match comparison {
        Some(ctx) => run_target_diagnostic(state, ctx)?,
        None => run_target_participate(state)?,
    };
    sync_guard.finish();
    Ok(result)
}

/// Offline post-rejection per-operator diagnostic on one rank. Allocates an exact-sized comparison
/// region through Storage Server `DeviceStorage` only for the duration of this diagnostic and
/// restores the outside-quota reservation immediately afterward.
///
/// Ranks with `shadow_peak == 0` (`sanitizer_comparison == Ok(None)`, e.g. asymmetric PP/EP
/// stages) still participate in every prefix step and the target step's [`StepSync`] + NCCL
/// collectives via `run_shadow_eager`, returning zero operator comparisons instead of dropping out
/// of `StepSync` and deadlocking sibling ranks.
fn compare_rank_offline(
    background: &Background,
    rank: &mut GoldenRank,
    candidate: &mut Candidate,
    plan: &ReplayPlan,
    (step, slots): (usize, &[u32]),
    (sync, cancel, peers): (&StepSync, &CancelSignal, &Peers),
) -> Result<ops::Compared> {
    if cancel.is_cancelled() {
        bail!("sanitizer offline diagnostic cancelled");
    }
    // Install `StepSyncGuard` before `sanitizer_comparison` so any allocation error on this rank
    // immediately aborts `StepSync` for sibling ranks instead of leaving them waiting.
    let alloc_guard =
        StepSyncGuard::new(sync, "sanitizer rank failed preparing offline diagnostic");
    let target_bucket = &plan.buckets[plan.steps[step].bucket];
    let (comparison_staging, comparison_region) = {
        let runner = match candidate.replacement.as_ref() {
            Some((_, runner, _, _)) => service::lock(runner),
            None => service::lock(&rank.runner),
        };
        // The comparison's host readbacks run inside the diagnostic step, on a serving worker's
        // thread when the step shares a serving GPU, and carve from the process's page-locked
        // reservation. This thread reserves what one comparison of the bucket carves at once
        // before the step is dispatched, and holds it until the comparison is dropped.
        let staging = reserve_staging(
            background,
            rank.device,
            Forward::graphs(&*runner).comparison_staging(std::slice::from_ref(target_bucket)),
        )?;
        let region = sanitizer_comparison(
            background,
            rank.device,
            rank.client.as_deref(),
            Forward::graphs(&*runner),
            std::slice::from_ref(target_bucket),
        )?;
        (staging, region)
    };

    let (comparison_storage, prior_outside) = match comparison_region {
        Some((storage, _, prior)) => (Some(storage), Some(prior)),
        None => (None, None),
    };
    let comparison = comparison_storage
        .as_ref()
        .map(|storage| Arc::new(Mutex::new(ops::Comparison::new(storage.lease()))));

    let outcome = (|| -> Result<ops::Compared> {
        rank.watch.phase("offline per-operator diagnostic");
        let active_runs: Vec<(u64, u64)> = rank
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        service::lock(&rank.cache).poison_arena(&rank.stream, POISON_WORD, &active_runs)?;
        reset_region(&rank.region, &rank.stream)?;
        {
            let _staging = rank
                .staging
                .as_deref()
                .map(platform::PinnedReservation::enter);
            service::lock(&rank.runner).start_probe_slots(&plan.steps[0].columns, slots)?;
        }

        // Transfer guard responsibility to `run_offline_step_sequence` right after setup succeeds.
        alloc_guard.finish();
        let mut pair = (&mut *rank, &mut *candidate);
        run_offline_step_sequence(
            &mut pair,
            step,
            comparison,
            (sync, cancel),
            |(rank, _), index| {
                let earlier = &plan.steps[index];
                rank.watch.step(format!(
                    "diagnostic prefix step {index} ({})",
                    earlier.label
                ));
                let bucket = &plan.buckets[earlier.bucket];
                let step_staging = rank.staging.clone();
                let _staging = step_staging
                    .as_deref()
                    .map(platform::PinnedReservation::enter);
                let prep = {
                    let mut runner = service::lock(&rank.runner);
                    if !earlier.force_before.is_empty() {
                        let updates: Vec<(u32, &[u32])> = earlier
                            .force_before
                            .iter()
                            .map(|(slot, futures)| (*slot, futures.as_slice()))
                            .collect();
                        runner.set_probe_futures_batch(&updates)?;
                    }
                    runner.prepare_shadow_exchange(bucket)?;
                    Forward::graphs(&*runner).begin_shadow_step(
                        &*runner,
                        bucket,
                        Arc::clone(&rank.kernels),
                        |block| runner.probe_inputs(bucket, &earlier.columns, &rank.tables, block),
                    )?
                };
                let launch_stream = prep.stream().clone();
                let runner_arc = Arc::clone(&rank.runner);
                let watch = Arc::clone(&rank.watch);
                let bucket_owned = bucket.clone();
                let launch_staging = step_staging.clone();
                let launch_result = sync
                    .dispatch_step(
                        rank.device,
                        Some(launch_stream),
                        GroupMode::Eager,
                        peers,
                        move || {
                            let _staging = launch_staging
                                .as_deref()
                                .map(platform::PinnedReservation::enter);
                            let runner = service::lock(&runner_arc);
                            Forward::graphs(&*runner).execute_shadow_eager_body(
                                &*runner,
                                watch as _,
                                |_| runner.shadow_forward(&bucket_owned).map(drop),
                            )
                        },
                    )
                    .map_err(|error| crate::error::Error::Invariant(format!("{error:#}")));
                let runner = service::lock(&rank.runner);
                Forward::graphs(&*runner).finish_shadow_step(
                    &*runner,
                    prep,
                    launch_result,
                    |_| Ok(()),
                )?;
                Ok(())
            },
            |(rank, candidate), comparison| {
                let target = &plan.steps[step];
                let bucket = &plan.buckets[target.bucket];
                if let Some((model, _, _, _)) = candidate.replacement.as_mut() {
                    model.replaces(&rank.model);
                }
                rank.watch
                    .step(format!("diagnostic step {step} ({})", target.label));
                service::lock(&rank.runner).prepare_shadow_exchange(bucket)?;
                let (runner_arc, step_staging) = match candidate.replacement.as_ref() {
                    Some((_, runner, region, _)) => {
                        if let Some((region, _)) = region {
                            reset_region(region, &rank.stream)?;
                        }
                        (
                            Arc::clone(runner),
                            candidate.staging.clone().or_else(|| rank.staging.clone()),
                        )
                    }
                    None => (Arc::clone(&rank.runner), rank.staging.clone()),
                };
                let _step_staging = step_staging
                    .as_deref()
                    .map(platform::PinnedReservation::enter);
                let _cmp_staging = comparison_staging
                    .as_deref()
                    .map(platform::PinnedReservation::enter);
                ops::comparison::lock(&comparison).begin(
                    candidate.changed.clone(),
                    Arc::clone(&rank.kernels),
                    rank.model.packages(),
                );
                let prep = {
                    let runner = service::lock(&runner_arc);
                    if !target.force_before.is_empty() {
                        let updates: Vec<(u32, &[u32])> = target
                            .force_before
                            .iter()
                            .map(|(slot, futures)| (*slot, futures.as_slice()))
                            .collect();
                        runner.set_probe_futures_batch(&updates)?;
                    }
                    Forward::graphs(&*runner).begin_shadow_step(
                        &*runner,
                        bucket,
                        Arc::clone(&candidate.kernels),
                        |block| runner.probe_inputs(bucket, &target.columns, &rank.tables, block),
                    )?
                };
                let launch_stream = prep.stream().clone();
                let runner_launch = Arc::clone(&runner_arc);
                let bucket_owned = bucket.clone();
                let comparison_launch = Arc::clone(&comparison);
                let launch_step_staging = step_staging.clone();
                let launch_cmp_staging = comparison_staging.clone();
                let launch_result = sync
                    .dispatch_step(
                        rank.device,
                        Some(launch_stream),
                        GroupMode::Eager,
                        peers,
                        move || {
                            let _step_staging = launch_step_staging
                                .as_deref()
                                .map(platform::PinnedReservation::enter);
                            let _cmp_staging = launch_cmp_staging
                                .as_deref()
                                .map(platform::PinnedReservation::enter);
                            let runner = service::lock(&runner_launch);
                            Forward::graphs(&*runner).execute_shadow_diagnostic_body(
                                &*runner,
                                &bucket_owned,
                                comparison_launch,
                            )
                        },
                    )
                    .map_err(|error| crate::error::Error::Invariant(format!("{error:#}")));
                let runner = service::lock(&runner_arc);
                let compared = Forward::graphs(&*runner).finish_shadow_step(
                    &*runner,
                    prep,
                    launch_result,
                    |stream| Ok(ops::comparison::lock(&comparison).finish(stream)?),
                )?;
                Ok(compared)
            },
            |(rank, candidate)| {
                let target = &plan.steps[step];
                let bucket = &plan.buckets[target.bucket];
                if let Some((model, _, _, _)) = candidate.replacement.as_mut() {
                    model.replaces(&rank.model);
                }
                rank.watch
                    .step(format!("diagnostic step {step} ({})", target.label));
                service::lock(&rank.runner).prepare_shadow_exchange(bucket)?;
                let (runner_arc, step_staging) = match candidate.replacement.as_ref() {
                    Some((_, runner, region, _)) => {
                        if let Some((region, _)) = region {
                            reset_region(region, &rank.stream)?;
                        }
                        (
                            Arc::clone(runner),
                            candidate.staging.clone().or_else(|| rank.staging.clone()),
                        )
                    }
                    None => (Arc::clone(&rank.runner), rank.staging.clone()),
                };
                let _step_staging = step_staging
                    .as_deref()
                    .map(platform::PinnedReservation::enter);
                let prep = {
                    let runner = service::lock(&runner_arc);
                    if !target.force_before.is_empty() {
                        let updates: Vec<(u32, &[u32])> = target
                            .force_before
                            .iter()
                            .map(|(slot, futures)| (*slot, futures.as_slice()))
                            .collect();
                        runner.set_probe_futures_batch(&updates)?;
                    }
                    Forward::graphs(&*runner).begin_shadow_step(
                        &*runner,
                        bucket,
                        Arc::clone(&candidate.kernels),
                        |block| runner.probe_inputs(bucket, &target.columns, &rank.tables, block),
                    )?
                };
                let launch_stream = prep.stream().clone();
                let runner_launch = Arc::clone(&runner_arc);
                let watch = Arc::clone(&rank.watch);
                let bucket_owned = bucket.clone();
                let launch_step_staging = step_staging.clone();
                let launch_result = sync
                    .dispatch_step(
                        rank.device,
                        Some(launch_stream),
                        GroupMode::Eager,
                        peers,
                        move || {
                            let _step_staging = launch_step_staging
                                .as_deref()
                                .map(platform::PinnedReservation::enter);
                            let runner = service::lock(&runner_launch);
                            Forward::graphs(&*runner).execute_shadow_eager_body(
                                &*runner,
                                watch as _,
                                |_| runner.shadow_forward(&bucket_owned).map(drop),
                            )
                        },
                    )
                    .map_err(|error| crate::error::Error::Invariant(format!("{error:#}")));
                let runner = service::lock(&runner_arc);
                Forward::graphs(&*runner).finish_shadow_step(
                    &*runner,
                    prep,
                    launch_result,
                    |_| Ok(()),
                )?;
                Ok(ops::Compared {
                    calls: 0,
                    largest: 0.0,
                    worst: None,
                })
            },
        )
    })();

    // Release temporary diagnostic comparison storage immediately and restore outside-quota bytes.
    if let Some(storage) = comparison_storage {
        drop(storage);
        let _ = platform::reclaim::flush(background);
    }
    if let Some(prior) = prior_outside {
        let _ = reserve_outside(rank.client.as_deref(), rank.device, prior);
    }
    // Every handle to the comparison, the launch's included, was dropped with the step: nothing
    // carves its readbacks any more.
    drop(comparison_staging);
    outcome
}

fn replaced_paths(
    keys: &BTreeSet<ops::LaunchRecord>,
    replaced: &BTreeMap<builder::Key, builder::Key>,
) -> Vec<String> {
    keys.iter()
        .filter(|record| {
            record
                .key
                .module_keys
                .iter()
                .any(|key| replaced.contains_key(key))
        })
        .map(|record| record.key.kernel_path.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn changed_paths(
    golden: &BTreeSet<ops::LaunchRecord>,
    candidate: &BTreeSet<ops::LaunchRecord>,
) -> Vec<String> {
    let served: BTreeSet<&ops::LaunchKey> = golden.iter().map(|record| &record.key).collect();
    candidate
        .iter()
        .filter(|record| !served.contains(&record.key))
        .map(|record| record.key.kernel_path.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(in crate::process::sanitizer) fn judged(options: &GraphOptions) -> GraphOptions {
    let mut judged = options.clone();
    if judged.rejection_sample_method == hlse::progress::Rule::Synthetic {
        judged.rejection_sample_method = hlse::progress::Rule::Standard;
        judged.synthetic_acceptance_length = None;
    }
    judged
}

pub(super) fn same_model_options(stated: &GraphOptions, golden: &GraphOptions) -> bool {
    stated.num_speculative_tokens == golden.num_speculative_tokens
        && stated.rejection_sample_method == golden.rejection_sample_method
        && stated.draft_sample_method == golden.draft_sample_method
        && stated.synthetic_acceptance_length == golden.synthetic_acceptance_length
        && stated.drafter == golden.drafter
}

fn target(model_runner: &ModelRunner, options: &GraphOptions) -> Target {
    let mut target = Target::of(model_runner.engine_config(), model_runner.experts());
    target.drafts = options.num_speculative_tokens;
    target.rejection_sampling = (
        options.rejection_sample_method,
        options.draft_sample_method,
        options.synthetic_acceptance_length,
    );
    target.drafter = options.drafter.as_ref().map(PathBuf::from);
    target.package.clone_from(&options.package);
    target.builtins.clone_from(&options.builtins);
    target
}
