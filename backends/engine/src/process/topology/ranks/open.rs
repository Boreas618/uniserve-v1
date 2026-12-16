//! Opening ranks over an opened session, binding, worker spawning, and capacities.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, bail};
use platform::Stream;
use proto::config::WorkerGroupConfig;
use storage::QueuePair;
use storage::runtime::{Group, GroupId, Open, Opened, Segments};

use super::SIBLING_ABORT_MSG;
use super::layout::group_numbers;
use super::load::{Loaded, LoadedRank, TextRank, join_hook};
use super::memory::{fewest_units, plane_segments};
use super::model::ModelRunner;
use crate::batch::Capacity;
#[cfg(test)]
use crate::executor::Route;
use crate::executor::peers::Remote;
use crate::process::topology::binding::{self, Served};
use crate::runner::graphs::{Graphs, LaunchBarrier};
use crate::runner::media::{Captures, MediaRunner};
use crate::runner::step;
use crate::runner::{Runner, RunnerId};
use crate::storage::client::unit_runs;
use crate::storage::graph_pool::GraphPool;
use crate::storage::pool::host_pages::HostParts;
use crate::storage::pool::{CacheRegions, KvStorage, PageTable, Placement};
use crate::worker::{Watermark, Worker};
use hlse_core::dual_pool::Subregion;
use platform::Background;

/// Opens every rank of `ranks` over the session `layout` opened and `opened` responded, whose
/// response states each region's segment table (`Opened::segments`), each rank on a thread of its
/// own (steps 16-22):
///
/// - the segments of the rank's KV region: the table's, which the rank maps where their epoch
///   created them, then those its epoch creates before the warm-up, the whole segments of the
///   region's units the quota held free at the division ([`plane_segments`],
///   `ModelRunner::divide`), none on a standby, which commits nothing at its start; the rest stay
///   given back until a grow creates them;
/// - the graph pool with the resident pool, the cache over those segments (a recurrent state's
///   blocks among its units), and the serving runner in its region of the graph pool, which
///   takes the launch tables of the rank's one profile pass (`TextRank::profiles`) and profiles
///   nothing again;
/// - on a rank that encodes images, its runner's content staging, into which a prefill encodes
///   the images it writes.
///
/// A rank of a dedicated expert group maps no region: its group serves no request, so the
/// session states it nowhere, and each forward of its runner is the expert layers of a step of
/// the union, which reads no cache. Its cache is the fewest units a runner is built over, its
/// planes whole and its own (no segment), and it creates nothing the head grants.
///
/// On the meta device the owners hold no device and the segments no memory, so the cache and the
/// runner are made over the region's units again, as the profile run's were.
///
/// Returns, per device region by name, the segments its ranks created, as
/// `(segment, first unit, units)`: the head grants each once every rank that maps the region
/// holds it.
///
/// # Errors
///
/// A rank of a serving group the session does not state, ranks of one region that created
/// different segments, or the first rank's failure.
#[cfg(test)]
pub(crate) fn open_ranks(
    background: &Background,
    ranks: &mut [LoadedRank],
    layout: &Open,
    opened: &Opened,
) -> Result<Vec<(String, Segments)>> {
    let store = Arc::new(crate::stats::Store::new());
    open_ranks_with(background, ranks, layout, opened, None, &store)
}

/// [`open_ranks`] with explicit epoch-owned range `markers` and metric `store`.
pub(crate) fn open_ranks_with(
    background: &Background,
    ranks: &mut [LoadedRank],
    layout: &Open,
    opened: &Opened,
    markers: Option<&Arc<crate::profiling::markers::Markers>>,
    store: &Arc<crate::stats::Store>,
) -> Result<Vec<(String, Segments)>> {
    let tables = &opened.segments;
    // A region's name, its numbering and its table.
    let region_of = |index: u8| -> Result<(String, (u32, &Segments))> {
        let table = tables
            .get(usize::from(index))
            .with_context(|| format!("the response states no segment table of region {index}"))?;
        let region = &layout.regions[usize::from(index)];
        Ok((region.name.clone(), (region.limit, table)))
    };

    // Each rank's KV region(s) (`kv_rw` and optional `kv_ro` in `"always"` dual-arena mode),
    // read before the ranks go to their threads; none for a rank of a group the session does not
    // state.
    let mut regions = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let Some((_, kv, kv_ro, _)) = stated_regions(rank, layout)? else {
            regions.push(None);
            continue;
        };
        let rw = region_of(kv)?;
        let ro = kv_ro.map(region_of).transpose()?;
        regions.push(Some((rw, ro)));
    }

    let union_groups: Vec<Arc<crate::parallel::HostGroup>> = ranks
        .iter()
        .filter_map(|rank| {
            let Loaded::Text(text) = &rank.loaded;
            text.union.as_ref().map(|(group, ..)| Arc::clone(group))
        })
        .collect();
    let union_lease = if !union_groups.is_empty()
        && let Some(client) = crate::process::control::host::current_collective_lease()
    {
        let mut union_gpus: std::collections::BTreeSet<(String, u32)> =
            std::collections::BTreeSet::new();
        for rank in ranks.iter() {
            let Loaded::Text(text) = &rank.loaded;
            if text.union.is_some()
                && let Some(device) = rank.model_runner.device()
                && let Ok(ordinal) = u32::try_from(device.0)
            {
                let host = rank
                    .model_runner
                    .engine_config()
                    .parallel
                    .engine_host
                    .clone();
                union_gpus.insert((host, ordinal));
            }
        }
        if union_gpus.len() >= 2 {
            let gpus: Vec<(String, u32)> = union_gpus.into_iter().collect();
            let holder = client.holder(gpus);
            if let Some(first_union) = ranks.iter_mut().find(|rank| {
                let Loaded::Text(text) = &rank.loaded;
                text.union.is_some()
            }) {
                first_union.union_lease = Some(Arc::clone(&holder));
            }
            Some(crate::runner::step::plan::experts::UnionLease::new(
                holder,
                crate::process::control::host::current_cancel(),
            ))
        } else {
            None
        }
    } else {
        None
    };
    let specs: Vec<_> = regions
        .iter()
        .map(|region| {
            region
                .as_ref()
                .map(|((_, rw), ro)| (*rw, ro.as_ref().map(|(_, ro)| *ro)))
        })
        .collect();
    let opened = match run_rank_opens(
        background,
        ranks.iter_mut().zip(specs),
        &union_groups,
        |rank| rank.model_runner.rank(),
        |background, rank, spec, open_abort| {
            open_rank(
                background,
                rank,
                spec,
                markers,
                store,
                union_lease.as_ref(),
                open_abort,
            )
        },
    ) {
        Ok(opened) => opened,
        Err(error) => {
            cleanup_failed_open(background, ranks);
            return Err(error);
        }
    };

    // Every rank that maps a region creates the same segments of it, which the head grants once.
    let mut created: Vec<(String, Segments)> = Vec::new();
    let mut record = |name: String, segments: Segments| -> Result<()> {
        match created.iter().find(|(region, _)| *region == name) {
            Some((_, first)) if *first != segments => bail!(
                "the ranks of region {name} created different segments: {first:?} and \
                 {segments:?}"
            ),
            Some(_) => {}
            None => created.push((name, segments)),
        }
        Ok(())
    };
    for (region, (rw_segs, ro_segs)) in regions.into_iter().zip(opened) {
        let Some(((rw_name, _), ro)) = region else {
            continue;
        };
        record(rw_name, rw_segs)?;
        if let (Some((ro_name, _)), Some(ro_segs)) = (ro, ro_segs) {
            record(ro_name, ro_segs)?;
        }
    }
    Ok(created)
}

/// Region limit and existing segment table for a KV region (`kv_rw` and optional `kv_ro`).
type RegionTable<'a> = (u32, &'a Segments);
type RankRegionConfig<'a> = (RegionTable<'a>, Option<RegionTable<'a>>);

/// RAII guard that aborts all local expert-union [`crate::parallel::HostGroup`]s and sets
/// `open_abort` if a `rank-open-*` thread returns `Err` or unwinds from a panic, waking any
/// sibling rank blocked inside `all_gather_bytes` / `barrier` within milliseconds.
struct OpenAbortGuard<'a> {
    abort: &'a AtomicBool,
    groups: &'a [Arc<crate::parallel::HostGroup>],
    armed: bool,
}

impl Drop for OpenAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.abort.store(true, Ordering::Release);
            for group in self.groups {
                group.abort();
            }
        }
    }
}

/// Runs `work` on one scoped `rank-open-{index}` thread per item, inheriting the current
/// [`crate::process::control::host::EpochContext`]. Any rank failure, panic, or thread-spawn
/// error immediately aborts `union_groups` and sets the shared `open_abort` flag so sibling ranks
/// blocked in `HostGroup` collectives unwind immediately, joins every spawned thread, and reports
/// the root-cause failure(s) before secondary abort consequences.
fn run_rank_opens<R, S, T>(
    background: &Background,
    items: impl ExactSizeIterator<Item = (R, S)>,
    union_groups: &[Arc<crate::parallel::HostGroup>],
    rank_id: impl Fn(&R) -> u32,
    work: impl Fn(&Background, R, S, &AtomicBool) -> Result<T> + Sync,
) -> Result<Vec<T>>
where
    R: Send,
    S: Send,
    T: Send,
{
    let open_ctx = crate::process::control::host::EpochContext::current();
    let open_abort = AtomicBool::new(false);
    let count = items.len();
    let outcomes: Vec<(u32, Result<T>)> = std::thread::scope(|scope| {
        let mut spawned = Vec::with_capacity(count);
        for (index, (item, spec)) in items.enumerate() {
            let rank = rank_id(&item);
            let ctx = open_ctx.clone();
            let open_abort = &open_abort;
            let work = &work;
            // Each rank opens on a thread of its own with a capability of its own, admitted as
            // the opening thread's is: an open maps, registers and captures.
            let handle = background.spawn_scoped(
                std::thread::Builder::new().name(format!("rank-open-{index}")),
                scope,
                move |background| {
                    let mut guard = OpenAbortGuard {
                        abort: open_abort,
                        groups: union_groups,
                        armed: true,
                    };
                    let _ctx = ctx.enter();
                    let result = work(background, item, spec, open_abort);
                    if result.is_ok() {
                        guard.armed = false;
                    }
                    result
                },
            );
            if handle.is_err() {
                open_abort.store(true, Ordering::Release);
                for group in union_groups {
                    group.abort();
                }
            }
            spawned.push((rank, handle));
        }

        spawned
            .into_iter()
            .map(|(rank, handle)| {
                let outcome = match handle {
                    Ok(handle) => handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("a rank's opening panicked"))),
                    Err(error) => {
                        Err(anyhow::Error::new(error).context("starting a rank's opening"))
                    }
                };
                (rank, outcome)
            })
            .collect()
    });

    let mut values = Vec::with_capacity(outcomes.len());
    let mut failures = Vec::new();
    for (rank, outcome) in outcomes {
        match outcome {
            Ok(value) => values.push(value),
            Err(error) => failures.push((rank, format!("{error:#}"))),
        }
    }
    if let Some(summary) = super::summarize_rank_failures("opening the ranks failed", &failures) {
        bail!("{summary}");
    }
    Ok(values)
}

/// Releases partially opened runners, pools, streams, and expert-exchange transports in parallel
/// across all ranks when [`open_ranks_with`] aborts on a partial failure.
fn cleanup_failed_open(background: &Background, ranks: &mut [LoadedRank]) {
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                background.spawn_scoped(
                    std::thread::Builder::new().name(format!("rank-open-cleanup-{index}")),
                    scope,
                    move |background| {
                        let Loaded::Text(text) = &mut rank.loaded;
                        let member = text.runner.as_mut().and_then(Runner::leave_union);
                        drop(text.runner.take());
                        drop(text.media.take());
                        drop(text.planning.take());
                        drop(text.media_planned.take());
                        drop(rank.pool.take());
                        rank.streams.clear();
                        if let Some(member) = member {
                            let _ = member.release(background);
                        }
                    },
                )
            })
            .collect();
        for handle in handles.into_iter().flatten() {
            let _ = handle.join();
        }
    });
    let _ = platform::reclaim::flush(background);
}

/// Minimum whole-segment KV units needed at `open_rank` when a fresh region (`table.is_empty()`)
/// opens beside a live predecessor epoch (`coexisting`).
///
/// Cold starts pre-allocate `first` units (`fewest_units + slots * state_bytes` rounded to whole
/// segments — e.g. 63 segments / 8.46 GiB for 128 slots of Qwen3.6 GDN state). During a
/// cross-layout switch while a live predecessor still occupies the same physical GPU, warm-up and
/// CUDA graph capture address only the padding unit (`unit 0`) plus one request's minimum layout
/// (`least`). Seeding just the minimum whole segments (`1 ro + least rw` in dual-arena mode, or
/// `least` in single-arena mode) prevents pre-cutover quota overshoot before `epoch::settle_warm`
/// (`create_fitting`) and post-cutover `epoch::grow` expand the pool into available room.
fn cross_layout_seed_units(units: u32, least: u32, first: u32, unit_bytes: u64, dual: bool) -> u32 {
    let per_segment = crate::storage::pool::segments::segment_units(unit_bytes, unit_bytes)
        .unwrap_or(1)
        .max(1);
    let min_rw = least
        .div_ceil(per_segment)
        .max(1)
        .saturating_mul(per_segment);
    // In dual-arena mode only 1 segment (`per_segment` units) is reserved for `ImmutableArena`'s
    // padding unit 0 alongside `min_rw` writable units (no hardcoded 50% split cap).
    let seed = if dual {
        min_rw.saturating_add(per_segment)
    } else {
        min_rw
    };
    seed.min(first).min(units)
}

/// Computes initial `(target_ro, target_rw)` unit counts for a dual-arena (`ro_spec.is_some()`)
/// rank in [`open_rank`], using the layout-derived working-set `warm_rw` units for
/// `MutableArena` (`kv_rw`), bounded only by the physical 1-segment `ImmutableArena` padding
/// reservation (`max_dual_rw_segments`, zero fixed-ratio split cap).
fn initial_dual_targets(
    units: u32,
    least: u32,
    first: u32,
    warm_rw: u32,
    unit_bytes: u64,
    existing_ro: u32,
    (standing_by, replaces, coexisting): (bool, bool, bool),
) -> (u32, u32) {
    let per_segment = crate::storage::pool::segments::segment_units(unit_bytes, unit_bytes)
        .unwrap_or(1)
        .max(1);
    let min_rw_segs = least.div_ceil(per_segment).max(1);
    let warm_rw_segs = warm_rw / per_segment;
    let ro_empty = existing_ro == 0;
    let creates = !standing_by && (!replaces || ro_empty);
    if ro_empty {
        let target_total = if !creates {
            0
        } else if coexisting || replaces {
            cross_layout_seed_units(units, least, first, unit_bytes, true)
        } else {
            first.min(units)
        };
        if target_total == 0 {
            return (0, 0);
        }
        let target_segs = target_total / per_segment;
        if target_segs == 0 {
            return (0, target_total);
        }
        let (_, rw_segs) =
            crate::storage::pool::dual_segment_budget(target_segs, 0, min_rw_segs, warm_rw_segs);
        let rw = rw_segs.saturating_mul(per_segment).min(target_total);
        (target_total.saturating_sub(rw), rw)
    } else {
        // `ImmutableArena` (`ro_table`) is shared across same-layout epochs via
        // `BufferPool::segments`; `MutableArena` (`kv_rw`, `column = 3`) is always epoch-private
        // and never enters `BufferPool::segments`. Delegate directly to the single authoritative
        // `dual_segment_budget` law so `open_rank`, `Arena::open`, and `DualShell::table_targets`
        // preserve the exact same shared `existing_ro` prefix alongside `min_rw` and leave exact
        // `DualPool` room for `settle_warm::import_shared_segments` to zero-copy import
        // `1..existing_ro`.
        if !creates {
            return (existing_ro.min(units), 0);
        }
        let total_segs = units / per_segment;
        if total_segs == 0 {
            return (0, units);
        }
        let existing_ro_segs = existing_ro / per_segment;
        let (_, seed_rw_segs) = crate::storage::pool::dual_segment_budget(
            total_segs,
            existing_ro_segs,
            min_rw_segs,
            warm_rw_segs,
        );
        let seed_rw = seed_rw_segs.saturating_mul(per_segment).min(units);
        let ro_full = units.saturating_sub(seed_rw);
        let reserved_ro = existing_ro.min(ro_full);
        let ideal_ro = first.min(units).saturating_sub(seed_rw);
        let target_ro = ideal_ro.max(reserved_ro).min(ro_full);
        (target_ro, seed_rw)
    }
}

/// Initial leading step-page VMM chunks to back during `Arena::open`: `Some(1)` (one
/// VMM-aligned step-page chunk) whenever a rank opens beside a live predecessor, replaces a
/// predecessor, or starts on standby, and `None` (all chunks) on a cold start.
fn initial_step_chunks(standing_by: bool, replaces: bool, coexisting: bool) -> Option<usize> {
    (standing_by || replaces || coexisting).then_some(1)
}

/// Effective arena write-protection mode for [`open_rank`]: only ranks whose session layout
/// declares a dual `kv_ro` region open a split `[ImmutableArena | GuardPage | MutableArena]`
/// arena. Ranks that map no session KV region (dedicated expert groups, `region == None`) keep
/// whole contiguous local planes mapped from VA base 0 rather than synthesizing a single-segment
/// dual arena whose `ImmutableArena` has `ro_held = 0` (leaving `VA_ARENA_BASE + 0` unmapped).
fn rank_write_protection(
    region: Option<&RankRegionConfig<'_>>,
    configured: proto::config::WriteProtection,
) -> proto::config::WriteProtection {
    if region.is_some_and(|(_, ro)| ro.is_some()) {
        configured
    } else {
        proto::config::WriteProtection::Off
    }
}

/// Computes initial `held` units for a single-arena (`ro_spec.is_none()`) rank in [`open_rank`].
fn initial_single_held(
    units: u32,
    least: u32,
    first: u32,
    unit_bytes: u64,
    table_empty: bool,
    (standing_by, replaces, coexisting): (bool, bool, bool),
) -> u32 {
    let creates = !standing_by && (!replaces || table_empty);
    if !creates {
        0
    } else if table_empty && (coexisting || replaces) {
        cross_layout_seed_units(units, least, first, unit_bytes, false)
    } else {
        first
    }
}

/// Opens one rank over `region`, its KV region(s) of `units` units, the padding unit included, as
/// the session numbers it, and the region's segment table `table` (steps 16-22, [`open_ranks`]).
fn open_rank(
    background: &Background,
    rank: &mut LoadedRank,
    region: Option<RankRegionConfig<'_>>,
    markers: Option<&Arc<crate::profiling::markers::Markers>>,
    store: &Arc<crate::stats::Store>,
    union_lease: Option<&Arc<crate::runner::step::plan::experts::UnionLease>>,
    open_abort: &AtomicBool,
) -> Result<(Segments, Option<Segments>)> {
    let check_open_alive = || -> Result<()> {
        if crate::process::control::host::epoch_shutting_down() {
            bail!("epoch slot shutting down");
        }
        if open_abort.load(Ordering::Acquire) {
            bail!("{SIBLING_ABORT_MSG}");
        }
        Ok(())
    };
    check_open_alive()?;
    let device = rank.device()?;
    let began = std::time::Instant::now();
    let LoadedRank {
        model_runner,
        client,
        pool: rank_pool,
        streams,
        kernels,
        loaded,
        ..
    } = rank;
    let Loaded::Text(rank) = loaded;
    let layout = Arc::clone(service::lock(&rank.cache).layout());
    // In dual-arena mode, shared `kv_ro` carries the authoritative layout numbering across epochs.
    let units = match region {
        Some((_, Some((ro_units, _)))) => ro_units,
        Some(((units, _), None)) => units,
        None => fewest_units(&layout, rank.unit),
    };
    if region.is_some() && units != rank.units {
        tracing::info!(
            rank = model_runner.rank(),
            divided = rank.units,
            numbered = units,
            "the rank takes the numbering an earlier epoch gave its region"
        );
    }
    rank.units = units;
    let config = model_runner.step_config(rank.model.as_ref())?;
    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    // A model of no token step is served by a media runner, which stages no input tensors.
    let media = !super::model::computes_tokens(rank.model.as_ref());
    let inputs = match media {
        true => 0,
        false => step::ModelRunner::input_bytes(&config, rank.model.as_ref())?,
    };
    // The request slots of the rank's group, whose buffers a media rank's region holds.
    let slots = model_runner.slots();
    // The batches the rank's worker group keeps in flight, each of which may still be reading
    // its replay's input slot when the next replays: the runner's input buffer starts with a
    // slot for each, so a replay takes one without carving it from the rank's page-locked
    // reservation (`Graphs::new_with_markers`).
    let in_flight = model_runner.queue_depth()?;
    let mut member = match &rank.union {
        Some((group, targets, place, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            rank.model.as_ref(),
            Arc::clone(group),
            join_hook(Arc::clone(group), Arc::clone(targets), *place),
        )?,
        None => None,
    };
    if let (Some(member), Some(lease)) = (member.as_mut(), union_lease) {
        member.set_collective_lease(Arc::clone(lease));
    }

    let epoch = model_runner.epoch();
    let standing_by = model_runner.is_standby();
    let coexisting = super::model::beside(&model_runner.launch).is_some();
    let least = fewest_units(&layout, rank.unit);
    let (segments, created_rw, created_ro, initial_rw_segments, defer_shared_prefix) = match region
    {
        Some(((_, rw_table), ro_spec)) => {
            // In dual-arena mode (`ro_spec.is_some()`), `ImmutableArena` (`ro_table`) retains the
            // StorageServer-backed segments while `MutableArena` (`rw_table`) holds the remaining
            // physical budget (`ro + rw == total`, 0 extra HBM).
            if let Some((_, ro_table)) = ro_spec {
                let existing_ro: u32 = ro_table.iter().map(|&(_, _, u)| u).sum();
                let per_segment =
                    crate::storage::pool::segments::segment_units(rank.unit, rank.unit)
                        .unwrap_or(1)
                        .max(1);
                let total_segs = units / per_segment;
                let seg_bytes = u64::from(per_segment).saturating_mul(rank.unit);
                let queue_depth = model_runner.queue_depth().unwrap_or(2);
                let warm_rw_units = crate::storage::pool::dual_rw_working_segments(
                    &layout,
                    slots,
                    queue_depth,
                    seg_bytes,
                    total_segs,
                )
                .saturating_mul(per_segment);
                let (target_ro, target_rw) = initial_dual_targets(
                    units,
                    least,
                    rank.first,
                    warm_rw_units,
                    rank.unit,
                    existing_ro,
                    (standing_by, rank.replaces, coexisting),
                );
                if ro_table.is_empty() && (coexisting || rank.replaces) && !standing_by {
                    tracing::info!(
                        rank = model_runner.rank(),
                        units,
                        first = rank.first,
                        target_ro,
                        target_rw,
                        "seeding coexisting cross-layout dual arena with minimal pre-cutover segments"
                    );
                }

                let (ro_segs, ro_new) = if target_ro == 0
                    && ro_table.is_empty()
                    && (target_rw > 0 || standing_by || rank.replaces)
                {
                    // With `target_total == 1` (all physical segments in `MutableArena`) or a
                    // standby/relaunch opening beside a 1-unit serving epoch whose `ro_table` is
                    // empty, `ImmutableArena` reserves its VA layout with all segments initially
                    // unmapped.
                    let mut segs =
                        crate::storage::pool::segments::own(epoch, units, rank.unit, rank.unit)
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "the dual arena's {units} units do not split into segments"
                                )
                            })?;
                    for seg in &mut segs {
                        seg.create = false;
                    }
                    (segs, Segments::new())
                } else {
                    plane_segments(epoch, (units, target_ro), rank.unit, rank.unit, ro_table)?
                };
                // `MutableArena` segments are epoch-private (`column = 3`, own `epoch`): compute
                // how many local segments `Arena::open` maps (`0` when `target_rw == 0`, e.g. on
                // standby or relaunch before `settle_warm`), and return `Segments::new()` so
                // `head.grant` never inserts private `kv_rw` segments into `BufferPool::segments`.
                let rw_held_segs = if target_rw == 0 {
                    0
                } else {
                    let (rw_segs, _) =
                        plane_segments(epoch, (units, target_rw), rank.unit, rank.unit, &[])?;
                    rw_segs.iter().filter(|p| p.create).count() as u32
                };
                // On a same-layout switch beside a live predecessor (`!standing_by && !replaces`),
                // map only segment 0 of `ImmutableArena` before warm-up/graph instantiation so the
                // predecessor keeps `1..` unshared and reclaimable while `Slots` and graphs settle;
                // `epoch::settle_warm` zero-copy imports the remaining shared segments afterward.
                let defer_shared = (!standing_by
                    && !rank.replaces
                    && ro_table.len() > 1
                    && ro_table.iter().any(|(seg, ..)| seg.epoch != epoch))
                .then_some(1);
                (
                    Some(ro_segs),
                    Segments::new(),
                    Some(ro_new),
                    Some(rw_held_segs),
                    defer_shared,
                )
            } else {
                let held = initial_single_held(
                    units,
                    least,
                    rank.first,
                    rank.unit,
                    rw_table.is_empty(),
                    (standing_by, rank.replaces, coexisting),
                );
                let (segs, created) =
                    plane_segments(epoch, (units, held), rank.unit, rank.unit, rw_table)?;
                // On a same-layout switch in single-arena mode (`Off`/`Trial`), map only the fewest
                // leading predecessor segments covering `rank.first` units before warm-up so the
                // rest of the predecessor's KV segments remain unshared and reclaimable while
                // `step_pages`, `Slots`, warm-up, and CUDA graph instantiation settle.
                let defer_shared = if !standing_by
                    && !rank.replaces
                    && rw_table.iter().any(|(seg, ..)| seg.epoch != epoch)
                {
                    let mut covered = 0u32;
                    let mut keep = 0u32;
                    for &(_, _, u) in rw_table {
                        keep += 1;
                        covered = covered.saturating_add(u);
                        if covered >= rank.first.max(1) {
                            break;
                        }
                    }
                    (usize::try_from(keep).unwrap_or(usize::MAX) < rw_table.len())
                        .then_some(keep.max(1))
                } else {
                    None
                };
                (Some(segs), created, None, None, defer_shared)
            }
        }
        None => (None, Segments::new(), None, None, None),
    };
    let created = (created_rw, created_ro);
    let mut cache_config =
        model_runner.cache_config(Arc::clone(&layout), (units, rank.unit), segments, step);
    cache_config.write_protection =
        rank_write_protection(region.as_ref(), cache_config.write_protection);
    let meta_cache = KvStorage::meta(cache_config.clone())?;

    let Some(client) = client.clone() else {
        // Steps 18 and 21-22 over owners that hold no device.
        let cache = Arc::new(Mutex::new(meta_cache));
        if media {
            let runner = media_runner(
                model_runner,
                rank,
                (Graphs::meta(Arc::clone(kernels), 0), None),
                None,
                &cache,
            )?;
            rank.config = config;
            rank.cache = cache;
            rank.media = Some(runner);
            return Ok(created);
        }
        let experts_group = ModelRunner::union_experts_group(&rank.block_axes);
        let mut runner = model_runner.runner(
            background,
            Arc::clone(&rank.model),
            config.clone(),
            Graphs::meta(Arc::clone(kernels), inputs),
            None,
            &cache,
            (None, experts_group),
            member,
            kernels,
        )?;
        runner.set_store(Arc::clone(store));
        if rank.has_content {
            runner.set_content(background)?;
        }
        runner.set_partitionings(model_runner.partitionings(&rank.block_axes));
        crate::runner::Forward::graphs(&runner).adopt_profiles(&rank.profiles);

        rank.config = config;
        rank.cache = cache;
        rank.runner = Some(runner);
        return Ok(created);
    };

    // Step 17: the graph pool, with a region for the runner and the resident pool it reserves; a
    // text rank keeps nothing in the resident pool.
    let peaks = [rank.peaks];
    let resident = 0;
    // A media runner's region holds every request slot's buffers the division chose beside one
    // call's activations and the captured state.
    let regions: Vec<(RunnerId, u64)> = (0..)
        .zip(&peaks)
        .map(|(id, peaks)| {
            let bytes = match media {
                true => super::media::media_region(peaks, slots),
                false => peaks.graph,
            };
            (RunnerId(id), bytes)
        })
        .collect();
    let (_, fraction) = model_runner.fractions()?;
    let peers = model_runner.peers(device)?;
    let kv_peers = model_runner.kv_peers(device, client.runtime().map(|r| r.as_ref()))?;
    check_open_alive()?;
    let pool = GraphPool::open(
        background,
        Arc::clone(&client),
        (device, &peers),
        fraction,
        &regions,
        resident,
    )?;

    // Step 18: the cache, whose segments the rank maps or creates at the Storage Server.
    // Serving compute runs on a dedicated high-priority stream (`serving_priority`, e.g. `-4` on
    // GB200) strictly above background `least`-priority (`0`) capture, weight derivation, KV
    // offload, and sanitizer work while leaving `greatest` (`-5`) for collective side streams.
    check_open_alive()?;
    let stream = Stream::with_serving_priority(device)
        .with_context(|| format!("creating device {}'s serving stream", device.0))?;
    // The arena's step pages lie after its region's memory in the same view. Coexisting,
    // replacement, and standby opens reserve full step-page VA while mapping only the first chunk
    // up front, freeing tens of GiB per GPU for open and pre-cutover KV growth.
    let initial_steps = initial_step_chunks(standing_by, rank.replaces, coexisting);
    let cache = KvStorage::open_with_rw(
        background,
        cache_config,
        (initial_rw_segments, defer_shared_prefix, initial_steps),
        (device, &kv_peers, epoch),
        &*client,
        &stream,
    )
    .context("opening the rank's arena")?;
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        "the rank mapped its arena's segments"
    );
    let cache = Arc::new(Mutex::new(cache));

    // A media rank's runner computes in its media region, the graph pool's region of its one
    // runner, on the rank's stream.
    if media {
        // The region's start holds the captured state and every slot's request buffers, which
        // outlive a call; the calls compute in the rest, whose allocator each call starts empty.
        let region = pool.region(RunnerId(0))?;
        let held = u64::from(slots)
            .saturating_mul(rank.peaks.buffers)
            .saturating_add(rank.peaks.state);
        let held = Some(held)
            .filter(|held| *held <= region.bytes())
            .context("the media region holds fewer bytes than its slots' buffers")?;
        let start = region.address();
        let buffers = ops::Context::new(
            device.0 as usize,
            stream.clone(),
            Arc::clone(kernels),
            region.narrow(start, held)?,
        );
        let calls = region.narrow(start + held, region.bytes() - held)?;
        // A media call keeps no call state: its runner's region holds none.
        let graphs = Graphs::new_with_markers(
            background,
            stream.clone(),
            Arc::clone(kernels),
            calls,
            (0, 0),
            (rank.peaks.inputs, in_flight),
            markers.cloned(),
        )?;
        let mut runner = media_runner(
            model_runner,
            rank,
            (graphs, Some(buffers)),
            Some(stream.clone()),
            &cache,
        )?;
        // The first uses and uncapturable buckets the rank's load found are the runner's, so its
        // warm-up only captures the buckets that run over captured state.
        if let Some(plan) = rank.media_planned.take() {
            runner.hold_planned(plan);
        }
        streams.push(("device", stream));
        tracing::info!(
            rank = model_runner.rank(),
            elapsed_ms = began.elapsed().as_millis() as u64,
            group = model_runner.group(),
            units,
            created = created.0.len() + created.1.as_ref().map_or(0, Vec::len),
            "the media rank opened its memory over the session's regions"
        );
        rank.config = config;
        rank.cache = cache;
        *rank_pool = Some(Arc::new(Mutex::new(pool)));
        rank.media = Some(runner);
        return Ok(created);
    }

    // Steps 21-22: the serving runner in its region of the graph pool, with the launch tables of
    // the rank's one profile pass, which its captures are checked against.
    // The region's start holds the device state the runner's native calls keep, as large as
    // the rank's load planning walks stated (`Profiles::state`); `peaks.graph` counted it.
    let graphs = Graphs::new_with_markers(
        background,
        stream.clone(),
        Arc::clone(kernels),
        pool.region(RunnerId(0))?,
        (rank.profiles.state(), inputs),
        (rank.peaks.inputs, in_flight),
        markers.cloned(),
    )?;
    // The planning region the rank's load planning pass grew is the runner's from here on, and
    // what the pass planned seeds its worker's capture thread, so the warm-up only captures.
    if let Some(plan) = rank.planning.take() {
        graphs.hold_planning(plan);
    }
    check_open_alive()?;
    let experts_group = ModelRunner::union_experts_group(&rank.block_axes);
    let runner = model_runner.runner(
        background,
        Arc::clone(&rank.model),
        config.clone(),
        graphs,
        Some(stream.clone()),
        &cache,
        (rank.group.clone(), experts_group),
        member,
        kernels,
    )?;
    // Publish `runner`, `pool`, `cache`, and `stream` immediately so any later failure unwinds
    // through `open_ranks_with`'s parallel teardown rather than dropping a single rank's
    // expert-exchange transport inline on one thread.
    rank.config = config;
    rank.cache = cache;
    *rank_pool = Some(Arc::new(Mutex::new(pool)));
    streams.push(("device", stream));
    let runner = rank.runner.insert(runner);
    runner.set_store(Arc::clone(store));
    if rank.has_content {
        runner.set_content(background)?;
    }
    // A model of blocks computes each function over the groups of the block that computes it.
    runner.set_partitionings(model_runner.partitionings(&rank.block_axes));
    crate::runner::Forward::graphs(runner).adopt_profiles(&rank.profiles);

    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        group = model_runner.group(),
        units,
        created = created.0.len() + created.1.as_ref().map_or(0, Vec::len),
        initial_rw = initial_rw_segments.unwrap_or(0),
        "the rank opened its memory over the session's regions"
    );
    Ok(created)
}

/// The media runner of `rank`, a rank of a model of no token step, computing in `graphs` on
/// `stream` with its requests' buffers in `buffers`, over its arena `cache`: the functions of the
/// blocks that place it, each partitioned along its block's groups, muxing through the model's
/// processors.
///
/// # Errors
///
/// A model that is not placed by blocks of its own, or a member of an expert union, which
/// exchanges experts no media call routes.
fn media_runner(
    model_runner: &ModelRunner,
    rank: &TextRank,
    (graphs, buffers): (Graphs, Option<ops::Context>),
    stream: Option<Stream>,
    cache: &Arc<Mutex<KvStorage>>,
) -> Result<MediaRunner> {
    if rank.union.is_some() {
        bail!("a model of no token step routes no expert, so its ranks join no expert union");
    }
    let (functions, computes) = model_runner.media_functions()?;
    let (processors, modules) = model_runner.processors()?;
    // The runner captures over the same records its profile run computed over, so the state it
    // allocates is the one the profile sized the region for.
    let records = model_runner
        .media_records(&processors, &modules)
        .context("lowering the deployment's requests the rank captures its calls for")?;
    let captures = Captures::of(rank.model.as_ref(), &computes, &records)
        .context("stating the media calls the rank captures")?;
    Ok(MediaRunner::new(
        Arc::clone(&rank.model),
        (functions, captures),
        (graphs, buffers, (rank.peaks.inputs, rank.peaks.buffers)),
        stream,
        Arc::clone(cache),
        model_runner.partitionings(&rank.block_axes),
        (processors, modules),
        (
            rank.group.clone(),
            model_runner.member.position as usize,
            model_runner.media_placements()?,
        ),
    )?)
}

pub(crate) use crate::executor::messages::Place;

/// Who states where a process's ranks keep their units at a Storage Server.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Placing<'a> {
    /// Each rank places its units at its own host's Storage Server (`Place`): the scheduler
    /// node's ranks.
    Here,
    /// The scheduler node states them at its own host's server for the ranks (`PlaceRemote`), the
    /// ranks' host's server listening at the endpoint: a peer's ranks.
    Head(&'a str),
}

/// Binds each rank of `ranks` to the session `layout` opened and `opened` responded, mapping host
/// KV regions through the shared `mapped` registry so startup and live host-tier attachments reuse
/// one page-locked mapping per `(region, part)`. Under [`Placing::Here`] each rank places where
/// its units lie at its Storage Server.
pub(crate) fn bind(
    background: &Background,
    ranks: &mut [LoadedRank],
    layout: &Open,
    opened: &Opened,
    placing: Placing<'_>,
    mapped: &HostParts,
) -> Result<Vec<Place>> {
    let place = matches!(placing, Placing::Here);
    let mut places = Vec::new();
    // Two-phase host-tier binding prevents a partial multi-rank admission from faulting and
    // page-locking hundreds of GiB of host RAM when a sibling rank is refused:
    //
    // - Phase 1 (zero-fault atomic local admission): acquire every distinct local `(region, part)`
    //   memfd from the Storage Server (`Request::HostPart`) and map its sparse address range with
    //   `active_units = 0` and `retain = false` (ZERO pages faulted, ZERO `cuMemHostRegister_v2`
    //   calls). If ANY local rank's part exceeds host memory admission, Phase 1 fails in <1 ms,
    //   drops every uncommitted mapping without leaking `slot.retained`, and never perturbs a
    //   co-resident live serving epoch.
    // - Phase 2 (cancellable, sibling-aborting, headroom-guarded registration): only after EVERY
    //   local part is admitted, register each distinct `(region, part)` in parallel while checking
    //   `abort || cancel` and the Storage Server's configured `host_reserve` before every segment.
    //   Any failure or cancellation flips `abort` so all sibling threads halt at the next 2 MiB
    //   chunk / 32 MiB segment boundary, and uncommitted parts drop cleanly.
    // - Commit: only after Phase 1 and Phase 2 succeed for all local parts, promote them into
    //   `HostParts` cross-epoch retention and install each rank's `HostCache` under
    //   `Mutex<KvStorage>` without holding that mutex across IPC or `cuMemHostRegister_v2`.
    let mut host_tasks = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let task = (|| -> Result<Option<_>> {
            let Some(client) = rank.client.clone() else {
                return Ok(None);
            };
            let Loaded::Text(text) = &rank.loaded;
            let Some((_, _, _, host_regions)) = stated_regions(rank, layout)? else {
                return Ok(None);
            };
            if !host_regions.iter().any(Option::is_some) {
                return Ok(None);
            }
            let host = rank_host(rank)?;
            let part = rank.model_runner.part();
            let names: Vec<Option<(String, u64, u32)>> = host_regions
                .iter()
                .map(|region| {
                    region.map(|index| {
                        let idx = usize::from(index);
                        let held = &layout.regions[idx];
                        // When reopening a pre-existing permanent host region whose authoritative
                        // `BufferPool` limit exceeds this epoch's requested units (e.g. same-layout
                        // succession after auto-sizing), register up to the authoritative limit so
                        // every active unit the pool can hand out lies in a registered segment.
                        let active = opened
                            .limits
                            .get(idx)
                            .copied()
                            .filter(|&limit| limit > 0)
                            .unwrap_or(held.units)
                            .max(held.units);
                        (held.name.clone(), held.part_bytes, active)
                    })
                })
                .collect();
            let device = rank.device()?;
            Ok(Some((
                client,
                Arc::clone(&text.cache),
                device,
                host,
                part,
                names,
            )))
        })()?;
        host_tasks.push(task);
    }

    let host_reserve = host_tasks
        .iter()
        .flatten()
        .next()
        .and_then(|(client, ..)| client.host_storage().ok())
        .map_or(0, |host| host.reserve);

    // Phase 1: acquire and sparse-map every distinct local `(deployment, region, part)` before
    // faulting or registering a single page.
    let mut distinct_parts: std::collections::BTreeMap<
        (String, String, u32),
        (Arc<crate::storage::pool::host_pages::HostPart>, u32),
    > = std::collections::BTreeMap::new();
    let mut phase1_ranks = Vec::with_capacity(host_tasks.len());
    let phase1_result: Result<()> = (|| {
        for task in host_tasks {
            let Some((client, cache, device, host, part, names)) = task else {
                phase1_ranks.push(None);
                continue;
            };
            let deployment = client.deployment().to_owned();
            let numa_node = crate::storage::pool::host_pages::numa_node(device);
            let mut rank_parts: std::collections::BTreeMap<
                String,
                Arc<crate::storage::pool::host_pages::HostPart>,
            > = std::collections::BTreeMap::new();
            for (name, part_bytes, active_units) in names.iter().flatten() {
                let key = (deployment.clone(), name.clone(), part);
                let held = if let Some((existing, units)) = distinct_parts.get_mut(&key) {
                    *units = (*units).max(*active_units);
                    Arc::clone(existing)
                } else {
                    let mapped_part = mapped
                        .map_unregistered(
                            background,
                            &client,
                            device,
                            (name.as_str(), part),
                            *part_bytes,
                            numa_node,
                        )
                        .context("admitting and mapping the rank's parts of the host KV regions")?;
                    distinct_parts.insert(key, (Arc::clone(&mapped_part), *active_units));
                    mapped_part
                };
                rank_parts.entry(name.clone()).or_insert(held);
            }
            phase1_ranks.push(Some((cache, device, host, part, names, rank_parts)));
        }
        Ok(())
    })();

    let prune_uncommitted = |distinct: std::collections::BTreeMap<
        (String, String, u32),
        (Arc<crate::storage::pool::host_pages::HostPart>, u32),
    >| {
        let keys: Vec<(String, String, u32)> = distinct.keys().cloned().collect();
        drop(distinct);
        for (deployment, region, part) in keys {
            mapped.prune(Some(&deployment), &region, part);
        }
    };

    if let Err(err) = phase1_result {
        drop(phase1_ranks);
        prune_uncommitted(distinct_parts);
        return Err(err);
    }

    // Phase 2: register all distinct local parts in parallel with sibling abort + epoch cancel +
    // per-segment host reserve enforcement.
    if !distinct_parts.is_empty() {
        let host_ctx = crate::process::control::host::EpochContext::current();
        let epoch_cancel = crate::process::control::host::current_cancel();
        let sibling_abort = AtomicBool::new(false);
        let reg_results: Vec<std::result::Result<(), crate::error::Error>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = distinct_parts
                    .values()
                    .map(|(held, active_units)| {
                        let host_ctx = host_ctx.clone();
                        let epoch_cancel = epoch_cancel.clone();
                        let held = Arc::clone(held);
                        let active_units = *active_units;
                        let sibling_abort = &sibling_abort;
                        background.spawn_in(scope, move |background| {
                            let _ctx = host_ctx.enter();
                            let should_abort = || {
                                sibling_abort.load(Ordering::Acquire)
                                    || epoch_cancel.as_deref().is_some_and(|c| c.is_cancelled())
                            };
                            let result = held.ensure_registered_units_guarded(
                                background,
                                active_units,
                                host_reserve,
                                &should_abort,
                            );
                            if result.is_err() {
                                sibling_abort.store(true, Ordering::Release);
                            }
                            result
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle.join().unwrap_or_else(|_| {
                            Err(crate::error::Error::State(
                                "host KV registration thread panicked",
                            ))
                        })
                    })
                    .collect()
            });

        // Prefer the first non-Cancelled primary error over secondary sibling cancellations.
        let mut primary_err: Option<crate::error::Error> = None;
        let mut cancel_err: Option<crate::error::Error> = None;
        for res in reg_results {
            if let Err(err) = res {
                if matches!(
                    err,
                    crate::error::Error::Cuda(platform::Error::Cancelled(_))
                ) {
                    if cancel_err.is_none() {
                        cancel_err = Some(err);
                    }
                } else if primary_err.is_none() {
                    primary_err = Some(err);
                }
            }
        }
        if let Some(err) = primary_err.or(cancel_err) {
            drop(phase1_ranks);
            prune_uncommitted(distinct_parts);
            return Err(anyhow::Error::from(err)
                .context("registering the rank's parts of the host KV regions"));
        }
    }

    // Commit: promote all admitted & registered parts into cross-epoch retention and install
    // each rank's `HostCache`.
    let mut host_places: Vec<Vec<Place>> = Vec::with_capacity(phase1_ranks.len());
    let mut installed_caches: Vec<
        Option<(Arc<Mutex<KvStorage>>, crate::storage::pool::host::HostCache)>,
    > = Vec::with_capacity(phase1_ranks.len());
    let stream_result: Result<()> = (|| {
        for entry in phase1_ranks {
            let Some((cache, device, host, part, names, rank_parts)) = entry else {
                installed_caches.push(None);
                host_places.push(Vec::new());
                continue;
            };
            let stream = Stream::with_transfer_priority(device)
                .with_context(|| format!("creating device {}'s copy stream", device.0))?;
            let class_names: Vec<Option<String>> = names
                .iter()
                .map(|named| named.as_ref().map(|(name, _, _)| name.clone()))
                .collect();
            let host_cache =
                crate::storage::pool::host::HostCache::from_parts(rank_parts, class_names, stream);
            installed_caches.push(Some((cache, host_cache)));
            let mut placed: Vec<Place> = Vec::new();
            for (name, _, _) in names.into_iter().flatten() {
                if !placed.iter().any(|held| held.region == name) {
                    placed.push(Place {
                        region: name,
                        memory: host.clone(),
                        part,
                        runs: Vec::new(),
                        layout: None,
                    });
                }
            }
            host_places.push(placed);
        }
        Ok(())
    })();
    if let Err(err) = stream_result {
        drop(installed_caches);
        prune_uncommitted(distinct_parts);
        return Err(err);
    }

    for ((deployment, region, part), (held, _)) in &distinct_parts {
        mapped.retain(Some(deployment), region, *part, held);
    }
    for (cache, host_cache) in installed_caches.into_iter().flatten() {
        service::lock(&cache).install_host_cache(host_cache);
    }

    for (rank, mapped_host) in ranks.iter_mut().zip(host_places) {
        let Some(client) = rank.client.clone() else {
            if let Some((_, kv, kv_ro, host)) = stated_regions(rank, layout)? {
                set_regions(rank, (kv, kv_ro, host), opened)?;
            }
            continue;
        };
        let mut stated = |stated: Place| -> Result<()> {
            if place {
                client
                    .place(
                        &stated.region,
                        &stated.memory,
                        stated.part,
                        &stated.runs,
                        stated.layout.clone(),
                    )
                    .with_context(|| {
                        format!("placing the rank's units of region {}", stated.region)
                    })?;
            }
            places.push(stated);
            Ok(())
        };

        let Loaded::Text(text) = &rank.loaded;
        let Some((group, kv, kv_ro, host_regions)) = stated_regions(rank, layout)? else {
            continue;
        };

        // The rank's part of its scheduler's arena(s) in its group's memory. In dual-arena mode,
        // place BOTH `ImmutableArena` (`kv_ro`) and `MutableArena` (`kv`) so TransferServer
        // handoff imports can read and write both committed blocks (`kv_ro`) and live tail/state
        // blocks (`kv_rw`).
        let part = rank.model_runner.part();
        let remote = match placing {
            Placing::Here => None,
            Placing::Head(endpoint) => Some(endpoint.to_owned()),
        };
        let subregions: Vec<(Option<Subregion>, u8)> = match kv_ro {
            Some(ro_idx) => vec![
                (Some(Subregion::Immutable), ro_idx),
                (Some(Subregion::Mutable), kv),
            ],
            None => vec![(None, kv)],
        };
        for (subregion, region_idx) in subregions {
            let region = layout.regions[usize::from(region_idx)].name.clone();
            let (runs, pages) = {
                let cache = service::lock(&text.cache);
                (
                    unit_runs(cache.plane_runs_of(subregion)),
                    cache.unit_layout_of(subregion),
                )
            };
            stated(Place {
                region: region.clone(),
                memory: group.memory.clone(),
                part,
                runs,
                layout: pages,
            })?;
            service::lock(&text.cache).add_placement(
                subregion,
                Placement {
                    region,
                    memory: group.memory.clone(),
                    part,
                    remote: remote.clone(),
                },
            );
        }

        for entry in mapped_host {
            stated(entry)?;
        }
        set_regions(rank, (kv, kv_ro, host_regions), opened)?;
    }
    Ok(places)
}

/// Tells the cache of text rank `rank` the numbers of the regions its copies name, its KV region(s)
/// (`kv`, optional `kv_ro`) and per cache group its host region, by the session's response
/// `opened`.
fn set_regions(
    rank: &mut LoadedRank,
    (kv, kv_ro, host): (u8, Option<u8>, HostRegions),
    opened: &Opened,
) -> Result<()> {
    let number = |index: u8| -> Result<u8> {
        opened
            .regions
            .get(usize::from(index))
            .map(|(number, _)| *number)
            .with_context(|| format!("the response numbers no region {index}"))
    };
    let numbered = |regions: Vec<Option<u8>>| {
        regions
            .into_iter()
            .map(|region| region.map(number).transpose())
            .collect::<Result<Vec<_>>>()
    };
    let mut cache = service::lock(&rank.text()?.cache);
    cache.set_regions(CacheRegions {
        arena: number(kv)?,
        arena_ro: kv_ro.map(number).transpose()?,
        host: numbered(host)?,
    })?;
    drop(cache);
    Ok(())
}

/// The host the deployment places `rank` on, as its worker groups name it: the name the layout's
/// host parts (`storage::runtime::Group::parts`) and media memories give it.
///
/// # Errors
///
/// A rank the deployment's worker groups do not place.
pub(super) fn rank_host(rank: &LoadedRank) -> Result<String> {
    let groups = &rank.model_runner.engine_config().parallel.worker_groups;
    let number = rank.model_runner.rank() as usize;
    let (index, position) = WorkerGroupConfig::member_rank(groups, number)
        .with_context(|| format!("the deployment's worker groups place no rank {number}"))?;
    Ok(groups[index].ranks[position].host.clone())
}

/// The session's statement of `rank`'s group, the index of its KV region, and per cache group
/// the index of its host region; `None` for a rank of a group the session does not state, a
/// dedicated expert group's, which serves no request and maps no region ([`session_group`]).
/// Regions stated by a session layout for a rank's group: `(group, kv_rw, kv_ro, host)`.
type StatedRegions<'a> = (&'a Group, u8, Option<u8>, HostRegions);

fn stated_regions<'a>(rank: &LoadedRank, layout: &'a Open) -> Result<Option<StatedRegions<'a>>> {
    let id = session_group(rank, layout)?;
    let Some(group) = layout.groups.iter().find(|group| group.id == id) else {
        return Ok(None);
    };
    let first_class = group
        .regions
        .first()
        .context("the session states no KV region of the rank's group")?;
    let kv = *first_class
        .first()
        .context("the session states no KV region of the rank's group")?;
    let kv_ro = first_class.get(1).copied();
    let held = service::lock(&rank.text()?.cache).layout().classes.len();
    let classes = layout.classes.iter().take(held);
    let host = classes
        .map(|class| class.host.map(|(region, _)| region))
        .collect();
    Ok(Some((group, kv, kv_ro, host)))
}

/// Per class of the arena, the index of its host region in a session's layout, `None` where it
/// has none.
type HostRegions = Vec<Option<u8>>;

/// The session's number of `rank`'s worker group.
/// Restricts each group's buckets in `capacities` to the shapes its ranks' runners serve, the
/// shapes the deployment's runner returned from its warm-up (`hlse::runner::Runner::warm_up`):
/// a batch is formed against those alone, and a schedule reads them in its budget. `workers` are
/// the workers of `ranks`, in their order, warmed up.
///
/// # Errors
///
/// A rank whose group the session does not state, or a worker whose queue closed.
pub(crate) fn served(
    capacities: &mut [(GroupId, Capacity)],
    (ranks, workers): (&[LoadedRank], &[Arc<Worker>]),
    layout: &Open,
) -> Result<()> {
    for (rank, worker) in ranks.iter().zip(workers) {
        let id = session_group(rank, layout)?;
        let Some((_, capacity)) = capacities.iter_mut().find(|(group, _)| *group == id) else {
            continue;
        };

        capacity.buckets = worker
            .served(std::mem::take(&mut capacity.buckets).into_inner())?
            .into();
    }
    Ok(())
}

fn session_group(rank: &LoadedRank, layout: &Open) -> Result<GroupId> {
    let config = &rank.model_runner.engine_config().parallel;
    let (numbers, _) = group_numbers(&config.worker_groups, config.data_parallel_size.get())?;
    let index = config
        .worker_groups
        .iter()
        .position(|group| group.id.0 == rank.model_runner.group())
        .with_context(|| {
            format!(
                "the deployment places no group {}",
                rank.model_runner.group()
            )
        })?;
    let id = numbers[index];
    if !layout.groups.iter().any(|group| group.id == id)
        && config.worker_groups[index].role.serves_requests()
    {
        bail!("the session states no group {}", id.0);
    }
    Ok(id)
}

/// Spawns one worker per rank of `ranks` over its runners (step 23), each a rank of its worker
/// group with the group's device block tables over the regions of the session `layout` opened
/// and `opened` responded, and the copy budget, stating its ended sequence to the group's
/// `completed` word where `registers` puts it; sets the expert union's join targets (step 24);
/// and routes the node's workers and `remotes`, the peer links with the groups each holds ranks
/// of, by worker group (step 27).
///
/// `registers` gives, for a group the session's schedulers list, where its `completed` word lies
/// in their queue pairs (`StorageClient::completed_registers`): the session's head maps them, and
/// a peer, which holds no queue pair, states its ended sequences to the head over its link
/// instead and maps none.
///
/// A group's ranks report to its sequences in the order `Route` states: this process's
/// workers of the group, then its peer links. Every rank of a group states the same pages of a
/// copy, whose bytes the tables count, so every rank of a group starts the same copies with a
/// batch.
///
/// # Errors
///
/// A rank whose runner was taken, registers that cannot be mapped, or a worker that cannot
/// start.
#[cfg(test)]
pub(crate) fn spawn(
    background: &Background,
    ranks: &mut [LoadedRank],
    (layout, opened): (&Open, &Opened),
    registers: &dyn Fn(GroupId) -> Result<Vec<(QueuePair, usize)>>,
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
) -> Result<(Arc<Route>, Vec<Arc<Worker>>)> {
    let SpawnedWorkers {
        watermarks,
        workers,
        coupled_groups,
        union_leases: _,
    } = spawn_workers(
        background,
        ranks,
        (layout, opened),
        registers,
        &remotes,
        None,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    )?;
    let mut route = Route::new(watermarks, workers.clone(), remotes)?;
    for coupled in coupled_groups {
        route.add_coupled_groups(coupled);
    }
    Ok((Arc::new(route), workers))
}

/// Watermarks, local rank workers, and coupled expert-union group sets produced by
/// [`spawn_workers`] before constructing [`Route`].
pub(crate) struct SpawnedWorkers {
    pub(crate) watermarks: Vec<Arc<Watermark>>,
    pub(crate) workers: Vec<Arc<Worker>>,
    pub(crate) coupled_groups: Vec<std::collections::BTreeSet<GroupId>>,
    pub(crate) union_leases:
        Vec<Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>>,
}

/// Spawns this process's workers and constructs each group's [`Watermark`] without issuing any
/// peer-link RPCs.
///
/// Constructing [`Route`] (which sends `MainProcessRequest::StageColdInstall` to remote peers and
/// awaits their `Upstream::serve` acknowledgments) is intentionally deferred until after
/// `warm_up` and `placed_all`, because peers only enter `Upstream::serve` after their own
/// `warm_up` and `Placed` reply while `warm_up` itself may perform cross-host collectives.
pub(crate) fn spawn_workers(
    background: &Background,
    ranks: &mut [LoadedRank],
    (layout, opened): (&Open, &Opened),
    registers: &dyn Fn(GroupId) -> Result<Vec<(QueuePair, usize)>>,
    remotes: &[(Vec<GroupId>, Arc<Remote>)],
    markers: Option<Arc<crate::profiling::markers::Markers>>,
    nvtx_ranges: Arc<std::sync::atomic::AtomicBool>,
) -> Result<SpawnedWorkers> {
    // The pages of one block of each class: a context class's shapes, and none stated for a
    // class of units, whose block is a page on each rank that backs it.
    let shapes: Vec<usize> = layout
        .classes
        .iter()
        .map(|class| class.pages.len())
        .collect();

    // Each rank's group, and its place among the group's ranks of this process.
    let mut placed: Vec<(GroupId, usize)> = Vec::with_capacity(ranks.len());
    for rank in ranks.iter() {
        let id = session_group(rank, layout)?;
        let place = placed.iter().filter(|(group, _)| *group == id).count();
        placed.push((id, place));
    }

    // One watermark per group: this process's ranks of it and the peer links that hold others,
    // writing the group's word in the registers of the scheduler that lists it. A group whose
    // ranks all lie on peers, such as a replica on another host, is routed over its links alone.
    let held_by_peers = remotes.iter().flat_map(|(held, _)| held.iter());
    let mut watermarks: Vec<Arc<Watermark>> = Vec::new();
    for id in placed.iter().map(|(id, _)| id).chain(held_by_peers) {
        if watermarks.iter().any(|group| group.group() == *id) {
            continue;
        }
        let local = placed.iter().filter(|(group, _)| group == id).count();
        let links = remotes.iter().filter(|(held, _)| held.contains(id)).count();
        let registers = if layout.groups.iter().any(|group| group.id == *id) {
            registers(*id)?
        } else {
            Vec::new()
        };
        watermarks.push(Watermark::new(*id, local + links, registers));
    }

    // One launch barrier per local group with multiple ranks so TP workers enter `cuGraphLaunch`
    // together without Layer-0 collective stagger.
    let mut barriers: std::collections::HashMap<GroupId, Arc<LaunchBarrier>> =
        std::collections::HashMap::new();
    for &(id, _) in &placed {
        if barriers.contains_key(&id) {
            continue;
        }
        let local = placed.iter().filter(|(group, _)| *group == id).count();
        if local > 1 {
            barriers.insert(id, Arc::new(LaunchBarrier::new(local as u32)));
        }
    }

    // One launch barrier spanning every local member of an expert union (even when each member is
    // a 1-rank `GroupId`, such as dedicated attention + expert groups or DP+EP), so every rank
    // finishes lazy `cuGraphInstantiateWithFlags` and enters `cuGraphLaunch` together under
    // `platform::driver_gate` instead of stranding a peer inside a spinning DeepEP/AllToAll kernel.
    let union_local = ranks
        .iter()
        .filter(|rank| {
            let Loaded::Text(text) = &rank.loaded;
            text.union.is_some()
        })
        .count();
    let union_barrier = (union_local > 1).then(|| Arc::new(LaunchBarrier::new(union_local as u32)));

    // One launch barrier per `(GroupId, function)` whose model-parallel `Placement::Every` calls
    // (both captured such as `denoise` and eager-only such as `encode`) run on multiple local
    // media ranks, so every local rank finishes pre-step `driver_gate` work (such as page-locked
    // staging allocation) and unanimously agrees on `GraphLaunch` vs `Eager` via
    // `LaunchBarrier::enter_consensus` before acquiring `GroupHold` and entering collectives.
    let media_barriers =
        media_launch_barriers(ranks.iter().zip(&placed).filter_map(|(rank, &(group, _))| {
            let Loaded::Text(text) = &rank.loaded;
            text.media
                .as_ref()
                .map(|media| (group, media.collective_every_functions()))
        }));

    let mut workers = Vec::with_capacity(ranks.len());
    for (rank, (id, place)) in ranks.iter_mut().zip(&placed) {
        let device = rank.pool.as_ref().and_then(|_| rank.model_runner.device());
        let group = layout.groups.iter().find(|group| group.id == *id);
        let parts = match group {
            Some(group) => host_part_bits(rank, (layout, opened), group)?,
            None => Vec::new(),
        };
        let (tables, runners) = {
            let Loaded::Text(text) = &mut rank.loaded;
            let mapped = text_regions(layout, opened, group);
            let immutable = immutable_regions(opened, group);
            let runners: Vec<Box<dyn Runner>> = match text.media.take() {
                Some(mut media) => {
                    for function in media.collective_every_functions() {
                        if let Some(barrier) = media_barriers.get(&(*id, function.clone())) {
                            media.set_function_launch_barrier(function, Arc::clone(barrier));
                        }
                    }
                    vec![Box::new(media)]
                }
                None => {
                    let runner = text.runner.take().context(
                        "the rank's runner was spawned already, or the rank was never opened",
                    )?;
                    if let Some(barrier) = union_barrier.as_ref().filter(|_| text.union.is_some()) {
                        crate::runner::Forward::graphs(&runner)
                            .set_union_launch_barrier(Arc::clone(barrier));
                    } else if let Some(barrier) = barriers.get(id) {
                        crate::runner::Forward::graphs(&runner)
                            .set_launch_barrier(Arc::clone(barrier));
                    }
                    vec![Box::new(runner)]
                }
            };
            let tables = PageTable::new(*id, &mapped, &shapes)
                .with_parts(&parts)
                .with_immutable_regions(&immutable);
            (tables, runners)
        };
        let group_watermark = watermarks
            .iter()
            .find(|group| group.group() == *id)
            .context("every placed group has a watermark")?;
        let worker = Worker::spawn(
            background,
            device,
            runners,
            Arc::clone(&rank.kernels),
            tables,
            Arc::clone(group_watermark),
            *place,
            crate::worker::WorkerTelemetry::new(markers.clone(), Arc::clone(&nvtx_ranges)),
        )?
        .with_global_rank(rank.model_runner.rank());
        // Ownership of the rank's communicators has moved into the spawned worker thread; drop
        // `TextRank`'s redundant `Arc<ops::Group>` clones immediately so if `warm_up`, `placed`,
        // or `settle_warm` fails later, `Thread::retire()` holds exclusive ownership and runs
        // orderly `Group::destroy()` cleanly instead of leaving extra strong refs on `ranks`.
        let Loaded::Text(text) = &mut rank.loaded;
        text.group = None;
        text.block_axes.clear();
        workers.push(Arc::new(worker));
    }

    // The union's members ask each other to join through their workers.
    let union = ranks.first().and_then(|rank| {
        let Loaded::Text(text) = &rank.loaded;
        text.union.as_ref()
    });
    if let Some((_, targets, ..)) = union {
        targets
            .set(workers.iter().map(Arc::downgrade).collect())
            .map_err(|_| anyhow::anyhow!("the expert union's workers were set already"))?;
    }

    let union_groups: std::collections::BTreeSet<GroupId> = ranks
        .iter()
        .zip(&placed)
        .filter_map(|(rank, &(group_id, _))| {
            let Loaded::Text(text) = &rank.loaded;
            text.union.is_some().then_some(group_id)
        })
        .collect();
    let coupled_groups = if union_groups.len() > 1 {
        vec![union_groups]
    } else {
        Vec::new()
    };
    let union_leases: Vec<_> = ranks
        .iter_mut()
        .filter_map(|rank| rank.union_lease.take())
        .collect();
    Ok(SpawnedWorkers {
        watermarks,
        workers,
        coupled_groups,
        union_leases,
    })
}

/// The place of each host part `rank` copies with among the host parts its session's group
/// `group` states for the class its region holds copies of (`storage::runtime::Group::parts`), in
/// the order of their hosts' names and then their part indices, by
/// the number the response gave the host region: what a copy's response names the parts it writes by
/// (`storage::runtime::Completion::Copy::parts`), `None` where they do not include it. A rank
/// copies a region whose units it holds a share of with the part of its position in its group's
/// member order, and a region of blocks one rank holds whole with part 0, each on its own host.
/// A class whose group states no host part is not named.
///
/// # Errors
///
/// A rank the deployment does not place, or a region the response does not number.
fn host_part_bits(
    rank: &LoadedRank,
    (layout, opened): (&Open, &Opened),
    group: &Group,
) -> Result<Vec<(u8, Option<u32>)>> {
    let host = rank_host(rank)?;
    let share = rank.model_runner.part();

    let mut bits = Vec::new();
    for (class, stated) in layout.classes.iter().enumerate() {
        let (Some((region, _)), Some(parts)) = (stated.host, group.parts.get(class)) else {
            continue;
        };
        if parts.is_empty() {
            continue;
        }
        let held = &layout.regions[usize::from(region)];
        let part = if held.unit_bytes > held.part_bytes {
            share
        } else {
            0
        };
        // A copy's response names the parts in the order of their hosts' names and indices.
        let mut ordered: Vec<(&str, u32)> =
            parts.iter().map(|(on, at)| (on.as_str(), *at)).collect();
        ordered.sort_unstable();
        ordered.dedup();
        let bit = ordered
            .iter()
            .position(|stated| *stated == (host.as_str(), part))
            .map(u32::try_from)
            .transpose()
            .context("more host parts than a copy names")?;
        let number = opened
            .regions
            .get(usize::from(region))
            .map(|(number, _)| *number)
            .with_context(|| format!("the response numbers no region {region}"))?;
        bits.push((number, bit));
    }
    Ok(bits)
}

/// The hardware read-only `ImmutableArena` (`kv_ro`) region numbers a text rank's group maps in
/// dual-arena mode (`group.regions[class][1]`). Empty in single-arena mode.
fn immutable_regions(opened: &Opened, group: Option<&Group>) -> Vec<u8> {
    let Some(group) = group else {
        return Vec::new();
    };
    let mut regions: Vec<u8> = group
        .regions
        .iter()
        .filter_map(|class_regions| class_regions.get(1).copied())
        .filter_map(|index| {
            opened
                .regions
                .get(usize::from(index))
                .map(|(number, _)| *number)
        })
        .collect();
    regions.sort_unstable();
    regions.dedup();
    regions
}

/// The regions a text rank of the session's group `group` maps, by the response's numbers, each
/// with the bytes of one rank's part of a unit of it: the group's slot rows, its regions of every
/// class (its arena among them), and every host region a class copies to.
fn text_regions(layout: &Open, opened: &Opened, group: Option<&Group>) -> Vec<(u8, u64)> {
    let Some(group) = group else {
        return Vec::new();
    };
    std::iter::once(group.slots)
        .chain(group.regions.iter().flatten().copied())
        .chain(
            layout
                .classes
                .iter()
                .filter_map(|class| class.host.map(|(region, _)| region)),
        )
        .filter_map(|index| {
            let part = layout.regions.get(usize::from(index))?.part_bytes;
            opened
                .regions
                .get(usize::from(index))
                .map(|(number, _)| (*number, part))
        })
        .collect()
}

/// What each worker group of `ranks`, this process's, and of the epoch's peers serves
/// (`Capacity`), by the session's number of the group: the statements of its ranks, joined
/// ([`join`]), with `stated_by_peers`, what each peer's ranks state per group, and `peers`, what
/// every peer's rank serves, in rank order. The ranks of a group state alike.
///
/// A cache group's page seed is `storage::key::page_seed` of its page identity
/// (`KvStorage::page_identities`) for the identity of the weights every rank of the deployment
/// serves, in rank order (`crate::process::binding::page_identity`): what the weight binding keys
/// the ranks' pages by, so a block computed by other weights or in another layout is another
/// block.
///
/// A group's encoder identity is, in the same way, the identity of the weights of its ranks that
/// compute encoder outputs (a text encoding's conditioning, a chat image's features), in rank
/// order (`crate::process::binding::encoder_identities`): the encoder's and its vision tower's,
/// with whatever else those ranks hold, which keys the outputs (`storage::key::encoder_output`)
/// so that an output other weights computed is another block. A group none of whose ranks
/// encodes states none.
///
/// # Errors
///
/// A rank whose group the session does not state, or a capacity its config cannot state.
pub(crate) fn capacities(
    ranks: &[LoadedRank],
    layout: &Open,
    (peers, stated_by_peers): (&[Served], Vec<(GroupId, Capacity)>),
) -> Result<Vec<(GroupId, Capacity)>> {
    let mut served: Vec<Served> = Vec::with_capacity(ranks.len() + peers.len());
    for rank in ranks {
        let group = session_group(rank, layout)?;
        served.push(binding::served(group, rank.encodes(), &rank.weights));
    }
    served.extend_from_slice(peers);

    let identity = binding::page_identity(&served);

    let mut stated: Vec<(GroupId, Capacity)> = Vec::new();
    for rank in ranks {
        let id = session_group(rank, layout)?;
        let Loaded::Text(text) = &rank.loaded;
        let capacity = {
            let cache = service::lock(&text.cache);
            let seeds = cache
                .page_identities(&identity)
                .iter()
                .map(storage::key::page_seed)
                .collect();
            let model = text.model.as_ref();
            let images = text
                .has_content
                .then(|| rank.model_runner.image_rows(model));
            rank.model_runner
                .capacity(&text.config, model, cache.layout(), seeds, images)?
        };

        match stated.iter_mut().find(|(group, _)| *group == id) {
            Some((_, group)) => join(group, &capacity),
            None => stated.push((id, capacity)),
        }
    }

    // What the peers' ranks state, joined over every rank of each group. A peer keyed its ranks'
    // pages by its own weights alone: every text rank lays its cache out alike, so a group's page
    // seeds are those this process's ranks computed for the weights of every rank.
    let seeds = stated
        .iter()
        .map(|(_, capacity)| &capacity.seeds)
        .find(|seeds| !seeds.is_empty())
        .cloned();
    // The identities a block's key is rooted at besides the numerics (`Scheduler::key_root`):
    // two epochs find each other's blocks only where both agree, so the start states them.
    tracing::info!(
        weights = %identity,
        page_seeds = ?seeds
            .iter()
            .flatten()
            .map(storage::Key::hex)
            .collect::<Vec<_>>(),
        "the pages' keys are rooted at the weights' identity and each class's page seed"
    );
    for (id, capacity) in stated_by_peers {
        match stated.iter_mut().find(|(group, _)| *group == id) {
            Some((_, group)) => join(group, &capacity),
            None => stated.push((id, capacity)),
        }
    }

    let encoders = binding::encoder_identities(&served);
    for (id, capacity) in &mut stated {
        if let Some(seeds) = &seeds
            && !capacity.seeds.is_empty()
        {
            capacity.seeds.clone_from(seeds);
        }
        if let Some((_, identity)) = encoders.iter().find(|(group, _)| group == id) {
            capacity.encoder_identity.clone_from(identity);
        }
    }
    Ok(stated)
}

/// Joins what another rank of a group states into `group`, the group's statement: the group
/// serves every function a rank serves, its stage of a function holds the most requests a rank's
/// does, and a batch may take every shape a rank captured.
fn join(group: &mut Capacity, rank: &Capacity) {
    for (function, &rows) in &rank.functions {
        group
            .functions
            .entry(function.clone())
            .and_modify(|held| *held = (*held).max(rows))
            .or_insert(rows);
    }
    for shape in &rank.buckets {
        if !group.buckets.contains(shape) {
            group.buckets.push(shape.clone());
        }
    }
    group.call_window = group.call_window.max(rank.call_window);
}

/// Builds one [`LaunchBarrier`] per `(GroupId, function)` served as a model-parallel
/// `Placement::Every` media call (captured or eager-only) on more than one local rank in this
/// process.
fn media_launch_barriers<I>(
    ranks: I,
) -> std::collections::HashMap<(GroupId, String), Arc<LaunchBarrier>>
where
    I: IntoIterator<Item = (GroupId, Vec<String>)>,
{
    let mut counts: std::collections::HashMap<(GroupId, String), u32> =
        std::collections::HashMap::new();
    for (group, functions) in ranks {
        for function in functions {
            *counts.entry((group, function)).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(key, count)| (count > 1).then(|| (key, Arc::new(LaunchBarrier::new(count)))))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_launch_barriers_scope_to_local_collective_every_ranks_per_group_and_function() {
        let barriers = media_launch_barriers([
            // Whole-group 2-rank media group on GroupId(0): both ranks run captured `denoise` and
            // eager-only `encode`.
            (GroupId(0), vec!["denoise".to_owned(), "encode".to_owned()]),
            (GroupId(0), vec!["denoise".to_owned(), "encode".to_owned()]),
            // Split-block 2-rank group on GroupId(1): only rank 1 runs `denoise` (`count == 1`).
            (GroupId(1), Vec::new()),
            (GroupId(1), vec!["denoise".to_owned()]),
            // Two-host partial local subset (4 local ranks of an 8-rank group) on GroupId(2).
            (GroupId(2), vec!["denoise".to_owned(), "encode".to_owned()]),
            (GroupId(2), vec!["denoise".to_owned(), "encode".to_owned()]),
            (GroupId(2), vec!["denoise".to_owned(), "encode".to_owned()]),
            (GroupId(2), vec!["denoise".to_owned(), "encode".to_owned()]),
            // Separate 2-rank replica on GroupId(3): must get its own distinct barrier.
            (GroupId(3), vec!["denoise".to_owned()]),
            (GroupId(3), vec!["denoise".to_owned()]),
        ]);

        // Split-block single-rank function gets no barrier.
        assert!(!barriers.contains_key(&(GroupId(1), "denoise".to_owned())));

        // GroupId(0) gets independent 2-party barriers for both captured `denoise` and eager-only
        // `encode`, distinct from GroupId(3)'s barrier.
        let g0 = barriers
            .get(&(GroupId(0), "denoise".to_owned()))
            .expect("2-rank whole-group denoise gets a barrier");
        let g0_encode = barriers
            .get(&(GroupId(0), "encode".to_owned()))
            .expect("2-rank eager-only encode gets a barrier");
        let g3 = barriers
            .get(&(GroupId(3), "denoise".to_owned()))
            .expect("second 2-rank replica gets its own barrier");
        assert!(!Arc::ptr_eq(g0, g3));
        assert!(!Arc::ptr_eq(g0, g0_encode));

        let g0_peer = Arc::clone(g0);
        let t = std::thread::spawn(move || g0_peer.enter(4).is_ok());
        assert!(g0.enter(4).is_ok());
        assert!(t.join().unwrap());

        // GroupId(2) gets a 4-party barrier matching its 4 local ranks.
        let g2 = barriers
            .get(&(GroupId(2), "denoise".to_owned()))
            .expect("4 local ranks of multi-host group get a 4-party barrier");
        let peers: Vec<_> = (0..3)
            .map(|_| {
                let b = Arc::clone(g2);
                std::thread::spawn(move || b.enter(10).is_ok())
            })
            .collect();
        assert!(g2.enter(10).is_ok());
        for peer in peers {
            assert!(peer.join().unwrap());
        }
    }

    #[test]
    fn run_rank_opens_aborts_blocked_union_siblings_on_error_and_panic_and_surfaces_root_cause() {
        // `run_rank_opens` opens each rank on a thread of its own that holds a capability of its
        // own, admitted as the caller's is.
        platform::background::run(platform::Admission::Immediate, |background| {
            use std::sync::Barrier;
            use std::time::{Duration, Instant};

            // Case 1: Ranks 0 and 1 enter `HostGroup::all_gather_bytes` (matching `alltoall`
            // 72-byte handle exchange) while rank 2 fails with a quota error. Both blocked siblings
            // must unblock within milliseconds and the returned error must report rank 2's root
            // cause.
            let groups: Vec<Arc<crate::parallel::HostGroup>> = crate::parallel::HostGroup::local(4)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let entered = Arc::new(Barrier::new(4));
            let began = Instant::now();
            let err = run_rank_opens(
                background,
                (0u32..4).map(|r| (r, Arc::clone(&groups[r as usize]))),
                &groups,
                |&r| r,
                |_, rank, group, abort| {
                    if rank < 2 {
                        entered.wait();
                        group
                            .all_gather_bytes(&[rank as u8; 72])
                            .map_err(anyhow::Error::from)?;
                        Ok(rank)
                    } else if rank == 2 {
                        entered.wait();
                        bail!("quota deficit 2188902400 bytes")
                    } else {
                        entered.wait();
                        if abort.load(Ordering::Acquire) {
                            bail!("{SIBLING_ABORT_MSG}");
                        }
                        group
                            .all_gather_bytes(&[rank as u8; 72])
                            .map_err(anyhow::Error::from)?;
                        Ok(rank)
                    }
                },
            )
            .expect_err("partial rank failure must fail open");
            assert!(
                began.elapsed() < Duration::from_secs(1),
                "abort took {:?}",
                began.elapsed()
            );
            let msg = format!("{err:#}");
            assert!(
                msg.contains("rank 2: quota deficit 2188902400 bytes"),
                "root cause must not be masked by secondary sibling abort: {msg}"
            );
            assert!(
                !msg.contains("host group aborted"),
                "secondary sibling abort must not clutter root cause: {msg}"
            );

            // Case 2: A panic on one rank must also trigger `OpenAbortGuard` and wake blocked
            // siblings immediately instead of hanging `std::thread::scope`.
            let groups: Vec<Arc<crate::parallel::HostGroup>> = crate::parallel::HostGroup::local(3)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let entered = Arc::new(Barrier::new(3));
            let began = Instant::now();
            let panic_err = run_rank_opens(
                background,
                (0u32..3).map(|r| (r, Arc::clone(&groups[r as usize]))),
                &groups,
                |&r| r,
                |_, rank, group, _| {
                    entered.wait();
                    if rank == 2 {
                        panic!("simulated rank open panic");
                    }
                    group
                        .all_gather_bytes(&[rank as u8; 72])
                        .map_err(anyhow::Error::from)?;
                    Ok(rank)
                },
            )
            .expect_err("rank panic must fail open");
            assert!(
                began.elapsed() < Duration::from_secs(1),
                "panic abort took {:?}",
                began.elapsed()
            );
            assert!(
                format!("{panic_err:#}").contains("panicked"),
                "{panic_err:#}"
            );
        });
    }

    #[test]
    fn cross_layout_initial_seed_shrinks_coexisting_fresh_region_and_preserves_cold_and_same_layout()
     {
        const SLAB_128M: u64 = 128 << 20;
        const SLAB_16M: u64 = 16 << 20;

        // Cold start (`coexisting = false`, `replaces = false`, `existing_ro = 0`): allocates
        // `warm_rw` bounded only by `max_dual_rw_segments(first)` into `rw` and the rest into `ro`
        // (no artificial 50% ceiling: e.g. heavy recurrent `warm_rw = 50` on `first = 63` gets all
        // 50 writable segments beside 13 RO segments).
        assert_eq!(
            initial_dual_targets(805, 1, 63, 31, SLAB_128M, 0, (false, false, false)),
            (32, 31)
        );
        assert_eq!(
            initial_dual_targets(805, 1, 63, 50, SLAB_128M, 0, (false, false, false)),
            (13, 50)
        );
        // Cold start with a lean layout working set (`warm_rw = 17 < first / 2 = 31`): avoids
        // over-allocating idle `kv_rw` segments and routes remaining initial units into `kv_ro`.
        assert_eq!(
            initial_dual_targets(805, 1, 63, 17, SLAB_128M, 0, (false, false, false)),
            (46, 17)
        );

        // Cross-layout switch beside live predecessor (`DP4 -> DEP4`, `coexisting = true`,
        // `existing_ro = 0`): seeds only minimal `1 ro + 1 rw = 2` segments (saving 61 x 128 MiB
        // = 8.19 GiB/GPU before `settle_warm` / `create_fitting` expands into free room).
        assert_eq!(
            initial_dual_targets(805, 1, 63, 17, SLAB_128M, 0, (false, false, true)),
            (1, 1)
        );

        // Smaller slab granularity where `least = 4` units: seeds only `1 ro + 4 rw = 5` segments
        // (reserving 1 RO padding segment without hoarding an equal 50% RO mirror).
        assert_eq!(
            initial_dual_targets(400, 4, 63, 17, SLAB_16M, 0, (false, false, true)),
            (1, 4)
        );

        // Tiny 1-unit arena stays within `units` (`ro = 0, rw = 1`).
        assert_eq!(
            initial_dual_targets(1, 1, 1, 1, SLAB_128M, 0, (false, false, true)),
            (0, 1)
        );

        // Same-layout switch (`existing_ro > 0`, e.g. `TP4 -> TEP4` `W1`): sizes `seed_rw` from
        // `warm_rw` (17) even when `first` (9) is smaller, preventing cutover `arena=3` shortages
        // while preserving all shared `kv_ro` segments that fit beside `seed_rw`.
        assert_eq!(
            initial_dual_targets(533, 1, 9, 17, SLAB_128M, 182, (false, false, true)),
            (182, 17)
        );
        // When predecessor filled `kv_ro` close to `units`, preserve every live shared `kv_ro`
        // segment that fits alongside `min_rw` so `settle_warm` zero-copy imports the entire
        // `ro_table` without destroying cached prefix segments on predecessor retirement, sizing
        // `seed_rw` to the remaining capacity (`533 - 525 = 8`).
        assert_eq!(
            initial_dual_targets(533, 1, 9, 17, SLAB_128M, 525, (false, false, true)),
            (525, 8)
        );
        // Small explicit arena (`3 GiB`, `units = 12`) where `warm_rw` reaches `max_dual_rw = 11`
        // while predecessor grew `kv_ro` to 5 segments: preserve all 5 shared `kv_ro` segments and
        // leave 7 segments for `seed_rw` (instead of crushing `target_ro` to `1`).
        assert_eq!(
            initial_dual_targets(12, 1, 12, 11, SLAB_128M, 5, (false, false, true)),
            (5, 7)
        );
        // Saturated predecessor `kv_ro` (`existing_ro >= units`) still reserves `min_rw` for
        // `MutableArena`.
        assert_eq!(
            initial_dual_targets(12, 1, 12, 11, SLAB_128M, 12, (false, false, true)),
            (11, 1)
        );
        assert_eq!(
            initial_dual_targets(12, 4, 12, 11, SLAB_128M, 10, (false, false, true)),
            (8, 4)
        );
        // Same-layout switch with larger `first` keeps `seed_rw` at layout working set `warm_rw`
        // (`29`) rather than hoarding `first` or 50% of the GPU in idle `kv_rw`, routing excess
        // free room into shareable `kv_ro`.
        assert_eq!(
            initial_dual_targets(494, 1, 63, 29, SLAB_128M, 100, (false, false, true)),
            (100, 29)
        );
        assert_eq!(
            initial_dual_targets(494, 1, 300, 29, SLAB_128M, 100, (false, false, false)),
            (271, 29)
        );
        assert_eq!(
            initial_dual_targets(511, 1, 511, 255, SLAB_128M, 256, (false, false, false)),
            (256, 255)
        );
        // Cold-start -> same-layout successor idempotency: when `first == units`, successor maps
        // the exact same `(ro, rw)` split without minting surplus `kv_ro` segments, even when
        // `least` exceeds `warm_rw`.
        let (cold_ro, cold_rw) =
            initial_dual_targets(16, 4, 16, 2, SLAB_128M, 0, (false, false, false));
        assert_eq!((cold_ro, cold_rw), (12, 4));
        assert_eq!(
            initial_dual_targets(16, 4, 16, 2, SLAB_128M, cold_ro, (false, false, false)),
            (cold_ro, cold_rw)
        );

        // Standby (`standing_by = true`): allocates zero new segments on both fresh and shared
        // regions.
        assert_eq!(
            initial_dual_targets(805, 1, 63, 17, SLAB_128M, 0, (true, false, true)),
            (0, 0)
        );
        assert_eq!(
            initial_dual_targets(494, 1, 63, 17, SLAB_128M, 100, (true, false, false)),
            (100, 0)
        );

        // Single-arena mode (`WriteProtection::Off`): cold start keeps `first = 63`, coexisting
        // cross-layout fresh region shrinks to `least = 1`, same-layout non-empty table keeps
        // `first = 63`, and standby stays `0`.
        assert_eq!(
            initial_single_held(805, 1, 63, SLAB_128M, true, (false, false, false)),
            63
        );
        assert_eq!(
            initial_single_held(805, 1, 63, SLAB_128M, true, (false, false, true)),
            1
        );
        assert_eq!(
            initial_single_held(494, 1, 63, SLAB_128M, false, (false, false, true)),
            63
        );
        assert_eq!(
            initial_single_held(805, 1, 63, SLAB_128M, true, (true, false, true)),
            0
        );

        // Initial step-page chunk cap: full mapping on cold start, single leading chunk whenever
        // coexisting, replacing, or standing by.
        assert_eq!(initial_step_chunks(false, false, false), None);
        assert_eq!(initial_step_chunks(false, false, true), Some(1));
        assert_eq!(initial_step_chunks(false, true, false), Some(1));
        assert_eq!(initial_step_chunks(true, false, false), Some(1));

        // Dedicated expert ranks (`region == None`) and single-arena regions (`ro == None`) stay
        // contiguous writable arenas (`WriteProtection::Off`) even when the deployment enables
        // `WriteProtection::Always`, keeping VA base 0 mapped.
        let empty = Segments::new();
        let single_region: RankRegionConfig<'_> = ((16, &empty), None);
        let dual_region: RankRegionConfig<'_> = ((16, &empty), Some((16, &empty)));
        assert_eq!(
            rank_write_protection(None, proto::config::WriteProtection::Always),
            proto::config::WriteProtection::Off
        );
        assert_eq!(
            rank_write_protection(Some(&single_region), proto::config::WriteProtection::Always),
            proto::config::WriteProtection::Off
        );
        assert_eq!(
            rank_write_protection(Some(&dual_region), proto::config::WriteProtection::Always),
            proto::config::WriteProtection::Always
        );
        assert_eq!(
            rank_write_protection(Some(&dual_region), proto::config::WriteProtection::Off),
            proto::config::WriteProtection::Off
        );
    }

    #[test]
    fn spawn_workers_leaves_remote_peers_uncontacted_until_route_handshake() {
        use std::os::unix::net::UnixStream;

        use crate::executor::messages::{
            FromPeer, MainProcessRequest, MainProcessResponse, ToPeer,
        };
        use crate::executor::peers::Liveness;
        use storage::runtime::VERSIONS;

        let open = Open {
            oldest: VERSIONS.newest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: Vec::new(),
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: Vec::new(),
        };
        let opened = Opened {
            version: Some(VERSIONS.newest()),
            regions: Vec::new(),
            registers: Vec::new(),
            segments: Vec::new(),
            limits: Vec::new(),
            session: 0,
            transports: Vec::new(),
        };

        let make_link = |rank: u32| {
            let (leader_sock, peer_sock) = UnixStream::pair().expect("unix pair");
            let leader_conn = service::Connection::new(leader_sock).expect("leader conn");
            let peer_conn = service::Connection::new(peer_sock).expect("peer conn");
            let remote = Remote::spawn(rank, leader_conn, Liveness::new(Arc::new(|| {})))
                .expect("remote spawns");
            (remote, peer_conn)
        };
        let (remote_a, mut peer_a) = make_link(1);
        let (remote_b, mut peer_b) = make_link(2);
        let group = GroupId(0);
        let remotes = vec![
            (vec![group], Arc::clone(&remote_a)),
            (vec![group], Arc::clone(&remote_b)),
        ];

        // Neither peer has started `Upstream::serve` yet (simulating peers still inside their
        // own `warm_up`). `spawn_workers` must return immediately without sending
        // `StageColdInstall` or blocking on either peer link.
        let SpawnedWorkers {
            watermarks,
            workers,
            coupled_groups,
            union_leases: _,
        } = platform::background::run(platform::Admission::Immediate, |background| {
            spawn_workers(
                background,
                &mut [],
                (&open, &opened),
                &|_| Ok(Vec::new()),
                &remotes,
                None,
                Arc::new(AtomicBool::new(false)),
            )
        })
        .expect("spawn_workers must not block on unserved remote peers");
        assert!(coupled_groups.is_empty());
        assert!(workers.is_empty());
        assert_eq!(watermarks.len(), 1);
        assert_eq!(watermarks[0].group(), group);
        assert_eq!(watermarks[0].ranks(), 2);
        assert!(
            peer_a
                .try_recv::<ToPeer>()
                .expect("peer A channel readable")
                .is_none(),
            "spawn_workers must not send StageColdInstall before peer A finishes warm_up"
        );
        assert!(
            peer_b
                .try_recv::<ToPeer>()
                .expect("peer B channel readable")
                .is_none(),
            "spawn_workers must not send StageColdInstall before peer B finishes warm_up"
        );

        // Once both peers finish warm_up and enter their request loops, `Route::new` sends
        // `StageColdInstall` to both peers and completes cleanly.
        let serve_stage_ack = |mut conn: service::Connection| {
            std::thread::spawn(move || {
                let frame: ToPeer = conn
                    .recv(std::time::Duration::from_secs(5))
                    .expect("peer receives StageColdInstall")
                    .expect("StageColdInstall frame arrives before timeout");
                assert!(matches!(
                    frame.request,
                    MainProcessRequest::StageColdInstall { group: g } if g == group
                ));
                conn.deliver(&FromPeer {
                    id: frame.id,
                    response: MainProcessResponse::result(
                        crate::batch::BatchOutput::default(),
                        &[],
                        0,
                    ),
                })
                .expect("peer acknowledges StageColdInstall");
            })
        };
        let thread_a = serve_stage_ack(peer_a);
        let thread_b = serve_stage_ack(peer_b);

        let route = Route::new(watermarks, workers, remotes)
            .expect("Route::new completes StageColdInstall once peers serve requests");
        thread_a.join().expect("peer A thread");
        thread_b.join().expect("peer B thread");

        drop(route);
        remote_a.close();
        remote_b.close();
    }
}
