//! Candidate generation building, kernel replacement, model remodeling, safe release
//! (drop-before-forget), and post-rejection offline per-operator diagnostics.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use proto::config::GraphOptions;

use crate::package::PackageModel;
use crate::process::topology::binding::Target;
use crate::process::topology::ranks::{ModelRunner, load_model_weights};
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::step;
use crate::storage::allocation::Storage;

use super::super::group::Peers;
use super::super::numeric_gate::OperatorCheck;
use super::super::poison::POISON_WORD;
use super::super::replay::{ReplayPlan, SuiteOutputs};
use super::super::turnstile::{RankGang, TurnstileClient};
use super::ipc::Failure;
use super::memory::{reserve_outside, sanitizer_comparison, settle_nvml_outside, vmm_granularity};
use super::modules::compile_and_load;
use super::rank::{GoldenRank, collect_rank_results, reset_region, spawn_rank};

struct Opened {
    model: Arc<PackageModel>,
    keys: BTreeSet<ops::LaunchRecord>,
    modules: Vec<(builder::Key, Arc<ops::Image>)>,
    opens: u64,
}

pub(super) type Replacement = (
    Arc<PackageModel>,
    step::ModelRunner,
    Option<(Arc<Storage>, usize)>,
    Vec<(weights::WeightKey, bool)>,
);

pub(super) struct Candidate {
    pub(super) kernels: Arc<ops::Generation>,
    pub(super) changed: Vec<String>,
    pub(super) replacement: Option<Replacement>,
    pub(super) opens: u64,
}

pub(super) struct StagedCandidate {
    pub(super) generation: u64,
    pub(super) candidates: Vec<Candidate>,
    pub(super) outputs: Vec<Option<SuiteOutputs>>,
    pub(super) worst: Option<(usize, f64)>,
}

pub(super) struct Build {
    pub(super) candidates: Vec<Candidate>,
}

type RankCompared = std::result::Result<(usize, f64, Option<String>), String>;

type CandidateReplacement<M, R, G> = (M, R, Option<G>, Vec<(weights::WeightKey, bool)>);

/// Compiles and loads replaced kernel modules across all ranks when model options and module graph
/// structure did not change.
pub(super) fn build_replaced_candidates(
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    generation: u64,
    sources: &Arc<ops::compute::Sources>,
    memory_limit: u64,
) -> std::result::Result<Vec<Candidate>, Failure> {
    let outcomes = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                let compiler = Arc::clone(compiler);
                let sources = Arc::clone(sources);
                spawn_rank(
                    scope,
                    index,
                    move || -> std::result::Result<Candidate, Failure> {
                        rank.watch.phase("compiling and loading replaced modules");
                        let golden_keys = crate::modules::kernels::module_keys(&rank.keys)
                            .map_err(|error| {
                                Failure::clean(format!("reading GoldenRef keys: {error:#}"))
                            })?;
                        let next = rank.kernels.next(generation).with_sources(sources);
                        let replaced = next.replaced(&golden_keys).map_err(|error| {
                            Failure::clean(format!("keying candidate modules: {error}"))
                        })?;
                        let missing: BTreeSet<builder::Key> = replaced
                            .values()
                            .filter(|key| rank.kernels.module(key).is_none())
                            .cloned()
                            .collect();
                        let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                        let _ = settle_nvml_outside(
                            rank.client.as_deref(),
                            rank.device,
                            "load_replaced_modules",
                            memory_limit,
                        )
                        .map_err(|error| Failure::clean(format!("{error:#}")))?;
                        let launched = crate::process::updates::generation::sourced_modules(
                            &golden_keys,
                            &replaced,
                        );
                        let superseded: Vec<&builder::Key> =
                            golden_keys.difference(&launched).collect();
                        Ok(Candidate {
                            kernels: Arc::new(
                                next.without_modules(superseded.iter().copied())
                                    .with_modules(loaded),
                            ),
                            changed: replaced_paths(&rank.keys, &replaced),
                            replacement: None,
                            opens: 0,
                        })
                    },
                )
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle.join().unwrap_or_else(|_| {
                    Err(Failure::poisoned(format!(
                        "replacing kernels on sanitizer rank {index} panicked"
                    )))
                }),
                Err(error) => Err(Failure::poisoned(format!(
                    "starting sanitizer rank {index}'s thread: {error}"
                ))),
            })
            .collect()
    });
    collect_rank_results(outcomes)
}

/// Opens, profiles, compiles, and remodels candidate runners across all ranks in parallel, rolling
/// back any partial allocations or ephemeral weights if any rank fails.
pub(super) fn build_remodeled_candidates(
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    buckets: &[Bucket],
    generation: u64,
    (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    memory_limit: u64,
) -> std::result::Result<Vec<Candidate>, Failure> {
    let given_back = |ranks: &[GoldenRank]| {
        for rank in ranks {
            rank.store.abandon();
            rank.store.release_tables();
        }
    };

    let mut outcomes: Vec<std::result::Result<Candidate, Failure>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                let compiler = Arc::clone(compiler);
                spawn_rank(scope, index, move || {
                    remodel_rank(
                        &compiler,
                        buckets,
                        (&*rank, index),
                        generation,
                        (sources, stated),
                        memory_limit,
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
                    let had_region =
                        release_candidate_replacement(candidate.replacement.take(), |order| {
                            forget_weights(rank, weights_beside(&order, &rank.golden_weights))
                        })?;
                    if had_region {
                        released_devices.push((rank.client.as_deref(), rank.device));
                    }
                }
                Err(_) => {
                    let partial = rank.store.abandon();
                    if !partial.is_empty() {
                        forget_weights(rank, weights_beside(&partial, &rank.golden_weights))?;
                    }
                }
            }
        }
        let failure = collect_rank_results(outcomes)
            .err()
            .unwrap_or_else(|| Failure::clean("remodeling failed"));
        let _ = platform::reclaim::flush();
        for (client, device) in released_devices {
            let _ = settle_nvml_outside(
                client,
                device,
                "abort_remodel_activation_region",
                memory_limit,
            );
        }
        given_back(ranks);
        return Err(failure);
    }
    collect_rank_results(outcomes)
}

/// Opens, profiles, compiles, and loads a candidate of another model on one rank against pinned
/// Gen 0 `GoldenRef`, booking exact activation memory in Storage Server `DeviceStorage`
/// (`Item::Sanitizer`, zero headroom, zero pre-allocated diagnostic comparison region).
fn remodel_rank(
    compiler: &crate::modules::kernels::Compiler,
    buckets: &[Bucket],
    (rank, index): (&GoldenRank, usize),
    generation: u64,
    (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    memory_limit: u64,
) -> std::result::Result<Candidate, Failure> {
    let began = Instant::now();
    let target = target(&rank.model_runner, stated);
    let aimed = rank
        .model_runner
        .aimed(&target)
        .map_err(|error| Failure::clean(format!("aiming the sanitizer rank: {error:#}")))?;
    let experts = aimed.experts();

    rank.watch.phase("opening candidate model");
    let opened = open_candidate(compiler, rank, (&aimed, &experts), generation, sources)?;
    let order = rank
        .store
        .finish()
        .map_err(|error| Failure::poisoned(format!("recording candidate weights: {error}")))?;
    let opened_at = began.elapsed();

    let unserved =
        Arc::new(crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)));
    let width = stated.num_draft_tokens.saturating_add(1);
    rank.watch.phase("profiling candidate model");
    let profile = rank
        .runner
        .profile_shadow_model(&opened.model, &unserved, buckets, width)
        .map_err(|error| Failure::clean(format!("profiling candidate model: {error}")))?;
    let mut keys = profile.keys.clone();
    keys.extend(opened.keys);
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
    let mut loaded = compile_and_load(compiler, rank.device, &missing)?;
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

    // Exact activation region allocation (zero headroom): reuse `GoldenRank`'s region when the
    // candidate's profiled peak fits; otherwise book exact VMM-rounded peak in `DeviceStorage`.
    let peak = (profile.peak as usize).max(1);
    let client = rank.client.as_deref();
    let mut prior_outside: Option<u64> = None;
    let (range, region) = match peak <= rank.region_bytes {
        true => (None, None),
        false => {
            let granularity = vmm_granularity(rank.device)
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
            let bytes = peak.next_multiple_of(granularity);
            let base = match client {
                Some(client) => client
                    .sanitizer_usage(rank.device)
                    .map_err(|error| Failure::clean(format!("{error:#}")))?,
                None => 0,
            };
            let next = base
                .checked_add(bytes as u64)
                .ok_or_else(|| Failure::clean("sanitizer activation reservation overflow"))?;
            reserve_outside(client, rank.device, next, memory_limit)
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
            prior_outside = Some(base);
            let region = Storage::linear(rank.device, bytes).map_err(|error| {
                let _ = reserve_outside(client, rank.device, base, memory_limit);
                Failure::poisoned(format!("allocating candidate activation region: {error}"))
            })?;
            (Some(region.lease()), Some((region, bytes)))
        }
    };
    rank.watch.phase("opening candidate runner");
    let runner = rank
        .runner
        .remodel_shadow(
            &opened.model,
            Arc::clone(&kernels),
            (range, profile.inputs.max(1)),
            &profile.profiles,
            width,
        )
        .map_err(|error| {
            if let Some(base) = prior_outside {
                let _ = reserve_outside(client, rank.device, base, memory_limit);
            }
            Failure::poisoned(format!("opening candidate runner: {error}"))
        })?;
    let _ = settle_nvml_outside(client, rank.device, "remodel_candidate", memory_limit)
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
    Ok(Candidate {
        kernels,
        changed,
        replacement: Some((opened.model, *runner, region, order)),
        opens: opened.opens,
    })
}

fn open_candidate(
    compiler: &crate::modules::kernels::Compiler,
    rank: &GoldenRank,
    (aimed, experts): (&ModelRunner, &ops::family::ExpertOrder),
    generation: u64,
    sources: &Arc<ops::compute::Sources>,
) -> std::result::Result<Opened, Failure> {
    let keyed = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources)),
    );
    let opened = load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed));
    let error = match opened {
        Ok((model, keys)) => {
            return Ok(Opened {
                model,
                keys,
                modules: Vec::new(),
                opens: 1,
            });
        }
        Err(error) if crate::modules::kernels::missing_module(&error) => error,
        Err(error) => {
            return Err(Failure::poisoned(format!(
                "opening candidate model: {error:#}"
            )));
        }
    };
    tracing::info!(
        generation,
        %error,
        "candidate open launches a kernel absent from GoldenRef: reading keys over meta weights"
    );
    rank.store.abandon();

    let opening = ops::Context::meta(None);
    opening.set_kernels(Arc::new(
        crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)),
    ));
    opening.record_launches();
    {
        let _guard = opening.enter();
        aimed.load_text(&weights::MetaWeights::new(), experts)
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
    let modules = compile_and_load(compiler, rank.device, &missing)?;
    let keyed = Arc::new(keyed.next(generation).with_modules(modules.clone()));
    let (model, keys) =
        load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed))
            .map_err(|error| Failure::poisoned(format!("opening candidate model: {error:#}")))?;
    Ok(Opened {
        model,
        keys: keys.into_iter().chain(open_keys).collect(),
        modules,
        opens: 3,
    })
}

/// Releases a batch of candidate replacements on every rank in the mandatory drop-before-forget
/// order: candidate `(runner, model, region)` are dropped first so every tensor lease over
/// ephemeral candidate weight storage is gone before `forget_weights` triggers VMM flush/free.
pub(super) fn release_candidates(
    ranks: &[GoldenRank],
    compiler: &crate::modules::kernels::Compiler,
    candidates: Vec<Candidate>,
    abandon: bool,
    phase: &str,
    memory_limit: u64,
) -> std::result::Result<(), Failure> {
    let mut released_devices = Vec::new();
    for (rank, candidate) in ranks.iter().zip(candidates) {
        let had_region = release_candidate_replacement(candidate.replacement, |order| {
            forget_weights(rank, weights_beside(&order, &rank.golden_weights))
        })?;
        if had_region {
            released_devices.push((rank.client.as_deref(), rank.device));
        }
        if abandon {
            rank.store.abandon();
        }
        rank.store.release_tables();
    }
    release_unused_modules(compiler);
    for (client, device) in released_devices {
        let _ = settle_nvml_outside(client, device, phase, memory_limit);
    }
    Ok(())
}

pub(super) fn release_unused_modules(compiler: &crate::modules::kernels::Compiler) {
    let unloaded = compiler.release_unused_images();
    let released_modules = crate::modules::release_unused_modules();
    if let Err(error) = platform::reclaim::flush() {
        tracing::warn!(%error, "sanitizer released modules were not reclaimed");
    }
    tracing::info!(
        unloaded,
        released_modules,
        "sanitizer released unused intermediate modules"
    );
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
    rank: &GoldenRank,
    weights: Vec<weights::WeightKey>,
) -> std::result::Result<(), Failure> {
    if weights.is_empty() {
        return Ok(());
    }
    let count = weights.len();
    rank.store.forget(&weights).map_err(|error| {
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
    ranks: &mut [GoldenRank],
    compiler: &Arc<crate::modules::kernels::Compiler>,
    plan: &ReplayPlan,
    staged: &mut StagedCandidate,
    memory_limit: u64,
    peers: &Peers,
    turnstile: Option<(&TurnstileClient, Duration)>,
) -> std::result::Result<Option<OperatorCheck>, Failure> {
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

    let load_outcomes = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                let compiler = Arc::clone(compiler);
                spawn_rank(scope, index, move || -> std::result::Result<(), Failure> {
                    if rank.differences {
                        return Ok(());
                    }
                    rank.watch.phase("loading offline diagnostic kernels");
                    let layouts = Forward::graphs(&rank.runner).written_layouts();
                    let keys: BTreeSet<ops::LaunchRecord> = ops::comparison::profile_difference(
                        Arc::clone(&rank.kernels),
                        rank.model.packages(),
                        &layouts,
                    )
                    .into_iter()
                    .map(|record| record.key_only())
                    .collect();
                    let wanted = crate::modules::kernels::module_keys(&keys)
                        .map_err(|error| Failure::clean(format!("{error:#}")))?;
                    let missing: BTreeSet<builder::Key> = wanted
                        .into_iter()
                        .filter(|key| rank.kernels.module(key).is_none())
                        .collect();
                    if !missing.is_empty() {
                        let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                        rank.kernels = Arc::new(
                            rank.kernels
                                .next(rank.kernels.number())
                                .with_modules(loaded),
                        );
                    }
                    rank.differences = true;
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => handle.join().unwrap_or_else(|_| {
                    Err(Failure::poisoned(format!(
                        "loading offline diagnostic kernels on rank {index} panicked"
                    )))
                }),
                Err(error) => Err(Failure::poisoned(format!(
                    "starting sanitizer rank {index}'s thread: {error}"
                ))),
            })
            .collect()
    });
    let loaded = collect_rank_results(load_outcomes)
        .err()
        .map(|failure| failure.reason);
    let refused = peers.agree(loaded, |parts| parts.into_iter().flatten().next())?;
    if let Some(reason) = refused {
        check.refused = Some(reason);
        return Ok(Some(check));
    }

    let slots = &plan.active_slots;
    let gang = (turnstile.is_some() || peers.spans_hosts()).then(|| {
        let (client, timeout) = match turnstile {
            Some((client, timeout)) => (Some(client), timeout),
            None => (None, Duration::ZERO),
        };
        RankGang::new(ranks.len(), client, Some(peers), timeout)
    });
    let results: Vec<Result<ops::Compared>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(staged.candidates.iter_mut())
            .enumerate()
            .map(|(index, (rank, candidate))| {
                let gang_ref = gang.as_ref();
                spawn_rank(scope, index, move || {
                    compare_rank_offline(
                        rank,
                        candidate,
                        plan,
                        (step, slots),
                        memory_limit,
                        (index, gang_ref),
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

/// Offline post-rejection per-operator diagnostic on one rank. Allocates an exact-sized comparison
/// region through Storage Server `DeviceStorage` only for the duration of this diagnostic and
/// restores the outside-quota reservation immediately afterward.
fn compare_rank_offline(
    rank: &mut GoldenRank,
    candidate: &mut Candidate,
    plan: &ReplayPlan,
    (step, slots): (usize, &[u32]),
    memory_limit: u64,
    (rank_index, gang): (usize, Option<&RankGang<'_>>),
) -> Result<ops::Compared> {
    let gang_guard = gang.map(|g| g.guard("sanitizer rank exited offline diagnostic early"));
    let target_graphs = match candidate.replacement.as_ref() {
        Some((_, runner, _, _)) => Forward::graphs(runner),
        None => Forward::graphs(&rank.runner),
    };
    let target_bucket = &plan.buckets[plan.steps[step].bucket];
    let Some((comparison_storage, _, prior_outside)) = sanitizer_comparison(
        rank.device,
        rank.client.as_deref(),
        target_graphs,
        std::slice::from_ref(target_bucket),
        memory_limit,
    )?
    else {
        return Ok(ops::Compared {
            calls: 0,
            largest: 0.0,
            worst: None,
        });
    };

    let outcome = (|| -> Result<ops::Compared> {
        let comparison = Arc::new(Mutex::new(ops::Comparison::new(comparison_storage.lease())));
        rank.watch.phase("offline per-operator diagnostic");
        let active_runs: Vec<(u64, u64)> = rank
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        let mut init_diag = || -> Result<()> {
            service::lock(&rank.cache).poison_arena(&rank.stream, POISON_WORD, &active_runs)?;
            reset_region(&rank.region, &rank.stream)?;
            rank.runner
                .start_probe_slots(&plan.steps[0].columns, slots)?;
            Ok(())
        };
        match gang {
            Some(gang) => gang.run_step(rank_index, init_diag)?,
            None => init_diag()?,
        }
        for (index, earlier) in plan.steps[..step].iter().enumerate() {
            rank.watch.step(format!(
                "diagnostic prefix step {index} ({})",
                earlier.label
            ));
            let bucket = &plan.buckets[earlier.bucket];
            let mut run_prefix = || -> Result<()> {
                if !earlier.force_before.is_empty() {
                    let updates: Vec<(u32, &[u32])> = earlier
                        .force_before
                        .iter()
                        .map(|(slot, futures)| (*slot, futures.as_slice()))
                        .collect();
                    rank.runner.set_probe_futures_batch(&updates)?;
                }
                rank.runner.prepare_shadow_exchange(bucket)?;
                let graphs = Forward::graphs(&rank.runner);
                graphs.run_shadow_eager(
                    &rank.runner,
                    bucket,
                    (Arc::clone(&rank.kernels), Arc::clone(&rank.watch) as _),
                    |block| {
                        rank.runner
                            .probe_inputs(bucket, &earlier.columns, &rank.tables, block)
                    },
                    |_| rank.runner.shadow_forward(bucket).map(drop),
                )?;
                Ok(())
            };
            match gang {
                Some(gang) => gang.run_step(rank_index, run_prefix)?,
                None => run_prefix()?,
            }
        }

        let target = &plan.steps[step];
        let bucket = &plan.buckets[target.bucket];
        // Complete pure-CPU preparation (`model.replaces`, `watch.step`) outside the idle-GPU step
        // while keeping all GPU operations (`reset_region`, `set_probe_futures_batch`, forward,
        // diagnostic comparison) strictly gated behind `RankGang::run_step` / `wait_idle`.
        if let Some((model, _, _, _)) = candidate.replacement.as_mut() {
            model.replaces(&rank.model);
        }
        rank.watch
            .step(format!("diagnostic step {step} ({})", target.label));
        let mut run_diag = || -> Result<ops::Compared> {
            rank.runner.prepare_shadow_exchange(bucket)?;
            let runner = match candidate.replacement.as_mut() {
                Some((_, runner, region, _)) => {
                    if let Some((region, _)) = region {
                        reset_region(region, &rank.stream)?;
                    }
                    runner
                }
                None => &mut rank.runner,
            };
            if !target.force_before.is_empty() {
                let updates: Vec<(u32, &[u32])> = target
                    .force_before
                    .iter()
                    .map(|(slot, futures)| (*slot, futures.as_slice()))
                    .collect();
                runner.set_probe_futures_batch(&updates)?;
            }
            let graphs = Forward::graphs(runner);
            Ok(graphs.run_shadow_diagnostic(
                runner,
                bucket,
                (Arc::clone(&rank.kernels), Arc::clone(&candidate.kernels)),
                rank.model.packages(),
                &candidate.changed,
                &comparison,
                |block| runner.probe_inputs(bucket, &target.columns, &rank.tables, block),
            )?)
        };
        let compared = match gang {
            Some(gang) => gang.run_step(rank_index, run_diag)?,
            None => run_diag()?,
        };
        if let Some(guard) = gang_guard {
            guard.finish();
        }
        Ok(compared)
    })();

    // Release temporary diagnostic comparison storage immediately and restore outside-quota bytes.
    drop(comparison_storage);
    let _ = platform::reclaim::flush();
    let _ = reserve_outside(
        rank.client.as_deref(),
        rank.device,
        prior_outside,
        memory_limit,
    );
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
                .split(' ')
                .skip(2)
                .any(|word| builder::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key)))
        })
        .filter_map(|record| record.key.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn changed_paths(
    golden: &BTreeSet<ops::LaunchRecord>,
    candidate: &BTreeSet<ops::LaunchRecord>,
) -> Vec<String> {
    let served: BTreeSet<&str> = golden.iter().map(|record| record.key.as_str()).collect();
    candidate
        .iter()
        .filter(|record| !served.contains(record.key.as_str()))
        .filter_map(|record| record.key.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn judged(options: &GraphOptions) -> GraphOptions {
    let mut judged = options.clone();
    if judged.rejection_sample_method == hlse::progress::Rule::Synthetic {
        judged.rejection_sample_method = hlse::progress::Rule::Standard;
        judged.synthetic_acceptance_length = None;
    }
    judged
}

pub(super) fn same_model_options(stated: &GraphOptions, golden: &GraphOptions) -> bool {
    stated.num_draft_tokens == golden.num_draft_tokens
        && stated.rejection_sample_method == golden.rejection_sample_method
        && stated.draft_sample_method == golden.draft_sample_method
        && stated.synthetic_acceptance_length == golden.synthetic_acceptance_length
        && stated.drafter == golden.drafter
}

fn target(model_runner: &ModelRunner, options: &GraphOptions) -> Target {
    let mut target = Target::of(model_runner.engine_config(), model_runner.experts());
    target.drafts = options.num_draft_tokens;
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
