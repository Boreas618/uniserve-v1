//! KV-plane segment release, creation, sleep, and quota sizing for [`WeightBinding`].

use std::collections::BTreeSet;

use super::*;
use crate::process::topology::ranks::Place;
use crate::storage::capacity::CapacityPlanner;
use crate::storage::client::unit_runs;
use crate::storage::pool::StepChunks;
use crate::storage::pool::info::{DualLayout, SegmentReach};
use platform::{Background, Stream};

/// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` paired with the
/// exact count of parked segments mapped by one `MapFreeSegments` step.
pub(super) type MappedDualPool = ((u32, u32, u32, u32), u32);

/// Monotonically versioned dual-arena pool unit capacities captured at a VMM transition or
/// authoritative snapshot (`version >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DualPoolSnapshot {
    pub(crate) ro_units: u32,
    pub(crate) rw_units: u32,
    pub(crate) free_units: u32,
    pub(crate) seg_units: u32,
    pub(crate) version: u64,
}

/// Deferred per-rank segment unmap (`cuMemUnmap`), physical release (`cuMemRelease`), and Storage
/// Server retention teardown (`Request::Retain`) returned by
/// [`WeightBinding::release_segments_bounded_deferred`].
///
/// Must be finished via [`Self::finish`] **after** dropping [`Restructuring`] (and outside
/// `Arena::vmm_gate`) and **before** reporting freed/shrunk bytes to the Storage Server or daemon.
#[must_use]
pub(crate) struct PendingSegmentReleases {
    ranks: Vec<Vec<crate::storage::exclusive::PendingKeyRelease>>,
}

impl PendingSegmentReleases {
    /// An empty deferred-release set requiring no out-of-lock work.
    pub(crate) fn empty() -> Self {
        Self { ranks: Vec::new() }
    }

    /// Merges another rank batch of deferred segment releases into `self`.
    pub(crate) fn extend(&mut self, other: Self) {
        self.ranks.extend(other.ranks);
    }

    /// Executes every rank's deferred `cuMemUnmap`, `cuMemRelease`, and Storage Server retention
    /// release in parallel across ranks under `Admission::Slack(StepSlack::new())` and relaxed
    /// reclaim mode, completely outside `Arena::vmm_gate` and `WeightBinding::restructure`.
    pub(crate) fn finish(self) -> Result<()> {
        let pending: Vec<_> = self
            .ranks
            .into_iter()
            .filter(|items| !items.is_empty())
            .collect();
        if pending.is_empty() {
            return Ok(());
        }

        let slot_ctx = crate::process::control::host::EpochContext::current();
        let mut failure = None;
        std::thread::scope(|scope| {
            let handles: Vec<_> = pending
                .into_iter()
                .map(|items| {
                    // Each segment's unmap and release excludes graph launches while it runs:
                    // its driver calls enter in the slack of online steps in flight.
                    let admission = platform::Admission::Slack(
                        platform::step_slack::StepSlack::with_duty_fraction(
                            proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION,
                        ),
                    );
                    slot_ctx.spawn_background_scoped(scope, admission, move |background| {
                        let mut rank_err = None;
                        for item in items {
                            if let Err(error) =
                                platform::reclaim::relaxed(|| item.finish(background))
                            {
                                crate::error::merge_error(&mut rank_err, error);
                            }
                        }
                        match rank_err {
                            Some(error) => Err(error),
                            None => Ok(()),
                        }
                    })
                })
                .collect();

            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant(
                        "a deferred segment release thread panicked".into(),
                    ))
                });
                if let Err(error) = ended {
                    crate::error::merge_error(&mut failure, error);
                }
            }
        });

        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

/// What this process's ranks state of one dual-arena region before a structural operation
/// ([`WeightBinding::dual_view_here`]); every host states the same while the structural lock is
/// held ([`WeightBinding::restructuring`]), so an undo on any host is derived from it.
#[derive(Clone, Copy)]
struct DualView {
    /// The pool's `(ro_units, rw_units, free_units, seg_units)`.
    pool: (u32, u32, u32, u32),
    /// The region number of the opposite subregion.
    peer_region: u8,
    /// Whether the region is the `Mutable` subregion (`kv_rw`).
    mutable: bool,
    /// The live `kv_rw` segment demand floor.
    demand: u32,
}

/// The failure of an undo whose inverse this process cannot derive (`what` names the operation):
/// the hosts where the operation succeeded stay changed, which [`PeerMesh::run_with_undo`] reports
/// as fatal.
fn no_inverse(what: &str) -> Error {
    Error::Invariant(format!(
        "{what} succeeded on some hosts and failed on another, and this process knows no inverse \
         of it"
    ))
}

impl WeightBinding {
    /// The ranks' side of a release from segment `first` on (module documentation): every rank
    /// of the worker groups `groups`, which state the device region `region` (the buffer pool's
    /// number of a KV region), unmaps the segments of its memory of the region
    /// from `first` on and ends its retention of them. The head has withdrawn them, so no
    /// region holds a unit of them and no job addresses them. Segments given back already are
    /// not given back twice. Returns, for this process (`None`) and each peer that holds such
    /// ranks (by its first rank), the CUDA ordinals of the devices of its ranks that gave
    /// segments back; a rank that keeps no cache, whose planes are not split or that holds no
    /// device names none.
    ///
    /// # Errors
    ///
    /// When the Storage Server refuses, here or on a peer's host.
    pub(crate) fn release_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        first: u32,
    ) -> Result<Released> {
        self.release_segments_bounded(background, groups, region, first, first)
    }

    /// Releases tail segments of `region` from `first` on while asserting to [`hlse_core::DualPool`]
    /// that the scheduler has already bounded `region` down to `bounded_mapped` mapped segments.
    ///
    /// A release holds on every host or on none. When a host fails it (a rank's worker job or
    /// device call fails there and its ranks keep their segments), the hosts where it succeeded
    /// create again the segments past those every rank owned before it, which nothing held since
    /// the scheduler bounded the region below them; their dual layout is then checked against the
    /// failed host's. A give-back that fails, or layouts that still differ, are fatal
    /// ([`Error::is_partial_unmap`]): the engine fails rather than serve with hosts that differ.
    pub(crate) fn release_segments_bounded(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Released> {
        let (released, pending) = self.release_segments_bounded_deferred(
            background,
            groups,
            region,
            first,
            bounded_mapped,
        )?;
        pending.finish()?;
        Ok(released)
    }

    /// Like [`Self::release_segments_bounded`], but detaches local ranks' VMM segments in host
    /// memory, commits `DualPoolInput::CommitDetach`, and returns [`PendingSegmentReleases`] so
    /// callers can drop [`Restructuring`] before executing `cuMemUnmap`, `cuMemRelease`, and
    /// Storage Server `Request::Retain`.
    pub(crate) fn release_segments_bounded_deferred(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<(Released, PendingSegmentReleases)> {
        // A rank whose planes are split gave segments back.
        let devices_here = |tables: Vec<Option<CacheTable>>| -> Vec<u32> {
            tables
                .iter()
                .zip(self.devices_of(groups))
                .filter_map(|(table, device)| table.as_ref().and(device))
                .collect()
        };
        if self.mesh.is_empty() {
            let (here, pending) =
                self.release_of_deferred(Some(groups), Some(region), first, bounded_mapped)?;
            return Ok((vec![(None, devices_here(here))], pending));
        }

        let before = self.held_before(groups, region)?;
        let released = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::ReleaseSegments {
                    groups: groups.to_vec(),
                    region,
                    from: first,
                    bounded_mapped: Some(bounded_mapped),
                },
                |reply| match reply {
                    OperatedReply::Devices(devices) => Ok(devices),
                    other => Err(other),
                },
            ),
            || {
                self.release_of_deferred(Some(groups), Some(region), first, bounded_mapped)
                    .map(|(tables, pending)| (devices_here(tables), Mutex::new(Some(pending))))
            },
            |_, _| Ok(()),
            (
                |(_, pending): &(Vec<u32>, Mutex<Option<PendingSegmentReleases>>)| {
                    if let Some(pending) = lock(pending).take() {
                        pending.finish()?;
                    }
                    let Some((owned, _)) = before else {
                        return Ok(());
                    };
                    self.create_of(background, Some(groups), region, Some(owned))
                        .map(drop)
                },
                |_| {
                    Ok(before
                        .map(|(owned, _)| DataOperation::CreateSegments {
                            groups: groups.to_vec(),
                            region,
                            to: Some(owned),
                        })
                        .into_iter()
                        .collect())
                },
            ),
        );
        let ((here, pending), theirs) = match released {
            Ok(released) => released,
            Err(error) if error.is_partial_unmap() => return Err(error),
            Err(error) => {
                // A create gives back owned segments, but where it maps them and where it parks
                // them follows the pool's plan, not the released layout: the hosts must state the
                // same layout again, or they differ for good.
                if let Err(differ) = self.dual_layout(groups, region) {
                    return Err(Error::Fatal(format!(
                        "the hosts' dual arenas differ after giving back a release of region \
                         {region} that failed on a host ({error}): {differ}"
                    )));
                }
                return Err(error);
            }
        };

        let pending = pending
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or_else(PendingSegmentReleases::empty);
        let mut released = vec![(None, here)];
        released.extend(self.mesh.ranks_of(groups).into_iter().map(Some).zip(theirs));
        Ok((released, pending))
    }

    /// [`Self::release_segments_bounded`] of device region `region` on the ranks of `groups`, or on
    /// every rank for `None`, and of every split region of each rank's cache for `None` (a
    /// sleep): each such rank's segment table of the region (of its KV region for every region);
    /// none for a rank that keeps no cache or whose memory of the region is not split, which has
    /// nothing to release.
    fn release_of(
        &self,
        groups: Option<&[GroupId]>,
        region: Option<u8>,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Vec<Option<CacheTable>>> {
        let (tables, pending) = self.release_of_deferred(groups, region, first, bounded_mapped)?;
        pending.finish()?;
        Ok(tables)
    }

    /// Host-phase of [`Self::release_of`]: detaches segments from `DualMapping` and commits
    /// `DualPoolInput::CommitDetach` under `vmm_gates`, then drops `vmm_gates` before returning
    /// the [`PendingSegmentReleases`] batch for out-of-lock `cuMemUnmap` / `cuMemRelease` /
    /// `Request::Retain`.
    fn release_of_deferred(
        &self,
        groups: Option<&[GroupId]>,
        region: Option<u8>,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<(Vec<Option<CacheTable>>, PendingSegmentReleases)> {
        // Acquire per-rank `vmm_gate` guards in ascending rank order outside `Mutex<KvStorage>`
        // and worker closures so concurrent growth, reclaim, and epoch switches serialize cleanly
        // without AB-BA deadlock (`vmm_gate[0] < ... < vmm_gate[N-1] < Worker/Extent/KvStorage`).
        let vmm_gates = self.vmm_gates(groups);
        let vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();

        // Phase 1 (on each rank's worker, non-blocking — zero `cuEventSynchronize`): flush
        // pending page-table writes, record a non-blocking stream fence, read-only pre-check
        // every requested region BEFORE mutating any extent or state, and prepare one RAII-guarded
        // `SplitRelease` carrying the recorded GPU fence so Phase 2 observes completion strictly
        // off the serving worker thread. Dropping an uncommitted `SplitRelease` automatically
        // restores shrunk extents, so a mid-round failure on any rank leaves zero half-detached
        // ranks behind.
        let detached =
            self.each_of_fenced(groups, "detaching the cache's segments", |index, rank| {
                let cache = rank.cache.as_ref().map(Arc::clone);
                let gauge = self.kv_gauge(index);

                Box::new(move |fence, _: &mut [Box<dyn Runner>]| {
                    let Some(cache) = cache else {
                        return Ok((index, None, None));
                    };
                    let (reported_region, released) = {
                        let cache_guard = lock(&cache);
                        let split = cache_guard.split_regions();
                        let Some(&reported) = split.first() else {
                            return Ok((index, None, None));
                        };
                        let mut released: Vec<u8> = match region {
                            Some(region) if split.contains(&region) => vec![region],
                            Some(_) => return Ok((index, None, None)),
                            None => split,
                        };
                        // On full-arena sleep (`region.is_none()`), detach any dual subregion whose
                        // peer borrows none of its handles FIRST so borrowed handles park cleanly into
                        // `free_slots` before the peer detaches (`NoBorrowedPeerDetach`).
                        if region.is_none() && released.len() > 1 {
                            released.sort_by_key(|&r| {
                                cache_guard
                                    .dual_layout(r)
                                    .map_or(0, |info| info.peer_borrowed)
                            });
                        }
                        (region.unwrap_or(reported), released)
                    };

                    let mut work =
                        KvStorage::prepare_releases(&cache, &released, first, bounded_mapped)?;
                    if let Some(release) = work.as_mut() {
                        // Attach the worker's non-blocking GPU fence (covering pending table writes
                        // and every non-capturing stream of this epoch's `StreamScope`) so Phase 2
                        // awaits device completion off-worker before unmapping any tail segment.
                        release.with_pending_work(vec![fence]);
                        // The graphs address the planes, whose tail is being unmapped.
                        crate::profiling::storage_remapped();
                    } else {
                        let cache_guard = lock(&cache);
                        publish(gauge.as_deref(), &cache_guard);
                    }
                    Ok((index, Some(reported_region), work))
                })
            })?;

        let mut tables: Vec<Option<CacheTable>> = vec![None; detached.len()];
        let mut pending = Vec::new();
        for (slot, (index, reported_region, work)) in detached.into_iter().enumerate() {
            let Some(reported_region) = reported_region else {
                continue;
            };
            let rank = &self.ranks[index];
            let Some(cache) = rank.cache.as_ref().map(Arc::clone) else {
                continue;
            };
            if let Some(work) = work {
                let client = Arc::clone(&rank.client);
                let gauge = self.kv_gauge(index);
                pending.push((slot, client, cache, gauge, reported_region, work));
            } else {
                let cache_guard = lock(&cache);
                tables[slot] = segment_table(&cache_guard, reported_region);
            }
        }
        if pending.is_empty() {
            return Ok((tables, PendingSegmentReleases::empty()));
        }

        // Phase 2a (off worker threads and outside cache locks): observe event-driven GPU and
        // launch-lease drains, detach VA slots in host memory, commit `DualPoolInput::Detach`,
        // and update Storage Server run placements in parallel across ranks. Any failure before
        // commit triggers `SplitRelease::drop` automatic RAII rollback. Heavy `cuMemUnmap`,
        // `cuMemRelease`, and `Request::Retain` are returned in `PendingSegmentReleases` and run
        // strictly after `vmm_guards` and `WeightBinding::restructure` are dropped.
        type RankRelease = (
            Option<CacheTable>,
            Vec<crate::storage::exclusive::PendingKeyRelease>,
        );
        let mut results: Vec<(usize, Result<RankRelease>)> = Vec::with_capacity(pending.len());
        let slot_ctx = crate::process::control::host::EpochContext::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = pending
                .into_iter()
                .map(|(slot, client, cache, gauge, reported_region, work)| {
                    let admission = platform::Admission::Slack(
                        platform::step_slack::StepSlack::with_duty_fraction(
                            proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION,
                        ),
                    );
                    let handle = slot_ctx.spawn_background_scoped(
                        scope,
                        admission,
                        move |background| -> Result<RankRelease> {
                            let result = platform::reclaim::relaxed(|| {
                                work.run_deferred(background, &cache, &*client)
                            });
                            // Always drop `work` before locking `cache` so uncommitted RAII rollback
                            // never re-enters `cache`.
                            drop(work);
                            let deferred = match result {
                                Ok(deferred) => deferred,
                                Err(error) => {
                                    if !error.is_partial_unmap() {
                                        let cache_guard = lock(&cache);
                                        publish(gauge.as_deref(), &cache_guard);
                                        drop(cache_guard);
                                        // The runs placed stay those of the segments the arena maps.
                                        let _ = place_units(&client, &cache);
                                    }
                                    return Err(error);
                                }
                            };
                            let table = {
                                let cache_guard = lock(&cache);
                                publish(gauge.as_deref(), &cache_guard);
                                segment_table(&cache_guard, reported_region)
                            };
                            // The segments given back hold no unit a handoff can read: their runs
                            // leave the rank's statement at its Storage Server.
                            if let Err(error) = place_units(&client, &cache) {
                                for item in deferred {
                                    let _ = platform::reclaim::relaxed(|| item.finish(background));
                                }
                                return Err(error);
                            }
                            Ok((table, deferred))
                        },
                    );
                    (slot, handle)
                })
                .collect();

            for (slot, handle) in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("a segment release thread panicked".into()))
                });
                results.push((slot, ended));
            }
        });

        // Atomically update (or invalidate on error) the published multi-rank dual-pool snapshot
        // while `vmm_guards` are still held so concurrent reads see only agreed post-commit state.
        if results.iter().all(|(_, ended)| ended.is_ok()) {
            self.publish_dual_pool_for_ranks(groups, region);
        } else {
            self.invalidate_dual_pool_for_ranks(groups, region);
        }

        // Release every rank's `vmm_gate` BEFORE any deferred `cuMemUnmap` / `cuMemRelease` /
        // `Request::Retain` runs (including error-path teardown below).
        drop(vmm_guards);

        let mut failure = None;
        let mut deferred_ranks = Vec::with_capacity(results.len());
        for (slot, ended) in results {
            match ended {
                Ok((table, deferred)) => {
                    tables[slot] = table;
                    if !deferred.is_empty() {
                        deferred_ranks.push(deferred);
                    }
                }
                Err(error) => {
                    crate::error::merge_error(&mut failure, error);
                }
            }
        }

        let deferred = PendingSegmentReleases {
            ranks: deferred_ranks,
        };
        if let Some(error) = failure {
            let _ = deferred.finish();
            return Err(error);
        }
        Ok((tables, deferred))
    }

    /// The scheduler node's side of a change of the segments of the peers' ranks of `groups`, or
    /// of every peer's rank for `None` (a sleep): asks each peer where its ranks' units lie now
    /// ([`DataOperation::Places`]) and states it for them at `head`'s host (`PlaceRemote`), which
    /// replaces what was stated, so the run index that resolves a lend covers the segments the
    /// peers' ranks hold. A creation's places are stated before the head grants the segments.
    ///
    /// # Errors
    ///
    /// A peer's failure, or the Storage Server's refusal.
    pub(crate) fn place_peers(
        &self,
        head: &StorageClient,
        groups: Option<&[GroupId]>,
    ) -> Result<()> {
        let responses = self.ask_peers(groups, || DataOperation::Places {
            groups: groups.map(<[GroupId]>::to_vec),
        })?;
        let replies = collect_replies(responses, |reply| match reply {
            OperatedReply::Places(places) => Ok(places),
            other => Err(other),
        })?;
        for (endpoint, place) in replies.into_iter().flatten() {
            head.place_remote(
                &place.region,
                &place.memory,
                place.part,
                (&endpoint, place.layout),
                &place.runs,
            )
            .map_err(|error| {
                Error::Invariant(format!(
                    "stating where a peer's rank keeps its units of region {}: \
                     {error:#}",
                    place.region
                ))
            })?;
        }
        Ok(())
    }

    /// A peer's side of [`Self::place_peers`]: where each of this process's ranks of `groups` (of
    /// every group for `None`) whose units the scheduler node states keeps its part of its
    /// arena's units now, with its host's Storage Server endpoint: the runs of the segments its
    /// arena holds.
    pub(crate) fn places_here(&self, groups: Option<&[GroupId]>) -> Vec<(String, Place)> {
        self.ranks
            .iter()
            .filter(|rank| groups.is_none_or(|groups| rank.of(groups)))
            .flat_map(|rank| {
                let Some(cache) = rank.cache.as_ref() else {
                    return Vec::new();
                };
                let cache = lock(cache);
                cache
                    .placements()
                    .iter()
                    .filter_map(|&(subregion, ref placement)| {
                        let endpoint = placement.remote.clone()?;
                        let runs = unit_runs(cache.plane_runs_of(subregion));
                        let place = Place {
                            region: placement.region.clone(),
                            memory: placement.memory.clone(),
                            part: placement.part,
                            runs,
                            layout: cache.unit_layout_of(subregion),
                        };
                        Some((endpoint, place))
                    })
                    .collect()
            })
            .collect()
    }

    /// The CUDA ordinal of the device of each of this process's ranks of `groups`, in the order
    /// [`Self::each_of`] runs them; none for a rank of no device.
    fn devices_of(&self, groups: &[GroupId]) -> Vec<Option<u32>> {
        self.ranks
            .iter()
            .filter(|rank| rank.of(groups))
            .map(|rank| {
                let worker = rank.worker.upgrade()?;
                u32::try_from(worker.device()?.0).ok()
            })
            .collect()
    }

    /// The ranks' side of a grow (module documentation): every rank of the worker groups
    /// `groups`, which state the device region `region`, ends holding the same segments of its
    /// memory of the region, those before one count `to` from the arena's first. `to` is as many
    /// as every rank has room for ([`Self::fitting_segments`]), and no more than `limit` past the
    /// most any rank holds (every one that fits for `None`). A rank that holds fewer creates the
    /// given-back segments before `to` ([`Self::create_segments`]); a rank that holds more first
    /// gives back those from `to` on ([`Self::release_segments`]).
    ///
    /// A refusal before any rank commits leaves every rank as it was, on every host
    /// ([`Self::create_segments`]), so a GPU whose quota refuses a segment leaves the ranks holding
    /// one count. Ranks still come to hold different segments when an operation fails on some
    /// ranks after others committed it: a create whose commit the dual pool refuses on one rank
    /// ([`Self::create_of`], its second phase) and a release whose unmap or Storage Server release
    /// fails on one rank ([`Self::release_of`], its second phase) keep what the other ranks of the
    /// host did. The next grow brings them to one count again here. The head grants a segment only
    /// once every rank holds it (`epoch::grant_held`), so
    /// it granted none past the fewest any rank holds; `to` is never below those (every rank has
    /// room for what it holds), so what a rank gives back here holds no unit.
    ///
    /// Returns each such rank's segment table as `create_segments` does, or `None` when every rank
    /// holds the segments before `to` already or none splits its memory of the region.
    ///
    /// # Errors
    ///
    /// As [`Self::fitting_segments`], [`Self::release_segments`] and [`Self::create_segments`].
    pub(crate) fn grow_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        limit: Option<u32>,
    ) -> Result<Option<Vec<Option<CacheTable>>>> {
        // Another allocation can consume quota between sizing and creation. Change
        // the request only if a fresh measurement proves that a shorter prefix fits.
        // A strictly decreasing prefix bounds this work by the segment table itself.
        let mut refused = None;
        loop {
            let Some(reach) = self.fitting_segments(groups, region)? else {
                return Ok(None);
            };
            let to = limit.map_or(reach.reach, |limit| {
                reach.reach.min(reach.most.saturating_add(limit))
            });
            if let Some((previous, error)) = refused.take()
                && to >= previous
            {
                return Err(error);
            }
            if reach.fewest == to && reach.most == to {
                return Ok(None);
            }

            // Only ranks that diverged hold more than every rank has room for.
            if reach.most > to {
                tracing::warn!(
                    region,
                    fewest = reach.fewest,
                    most = reach.most,
                    to,
                    "the ranks of a region hold different segments; those holding more give back \
                     the segments the others have no room for"
                );
                self.release_segments(background, groups, region, to)?;
            }
            match self.create_segments(background, groups, region, Some(to)) {
                Ok(tables) => return Ok(Some(tables)),
                Err(error) if error.is_quota() => refused = Some((to, error)),
                Err(error) => return Err(error),
            }
        }
    }

    /// The ranks' side of creating given-back segments (module documentation): every rank of the
    /// worker groups `groups`, which state the device region `region`, creates the segments of
    /// its memory of the region it gave back that lie before segment `to`, counted from the
    /// arena's first, or all of them, at their addresses, and resets the KV planes' units; a rank
    /// that holds segment `to` already creates none. Returns each such rank's segment table of
    /// the region, from which the head grants the segments held now; none for a rank that keeps
    /// no cache or whose memory of the region is not split.
    ///
    /// A create holds on every host or on none. Hosts differ in their quotas and free memory, so
    /// a create can succeed on one host and be refused on another; the hosts' arenas must stay
    /// alike ([`Self::dual_layout`] compares them), so when any host refuses, or the hosts' tables
    /// disagree, the hosts where the create succeeded give back the segments past those they held
    /// before it. On each host [`Self::create_of`] already holds on every rank or on none.
    ///
    /// # Errors
    ///
    /// When the Storage Server or the device refuses, here or on a peer's host, every rank's
    /// planes then being as they were; or ranks whose tables disagree, of which the head grants
    /// nothing. A give-back that fails leaves the hosts' arenas different: the error is then fatal
    /// ([`Error::is_partial_unmap`]) and the engine fails.
    pub(crate) fn create_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        to: Option<u32>,
    ) -> Result<Vec<Option<CacheTable>>> {
        // A peer, and a process without peers, creates on its own ranks alone.
        if self.mesh.is_empty() {
            let tables = self.create_of(background, Some(groups), region, to)?;
            agreed(&tables)?;
            return Ok(tables);
        }

        let before = self.held_before(groups, region)?;
        let (mut tables, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::CreateSegments {
                    groups: groups.to_vec(),
                    region,
                    to,
                },
                |reply| match reply {
                    OperatedReply::Tables(tables) => Ok(tables),
                    other => Err(other),
                },
            ),
            || self.create_of(background, Some(groups), region, to),
            |here, peers| {
                let every: Vec<Option<CacheTable>> =
                    here.iter().chain(peers.iter().flatten()).cloned().collect();
                agreed(&every)
            },
            (
                |_| {
                    let Some((owned, mapped)) = before else {
                        return Ok(());
                    };
                    self.release_of(Some(groups), Some(region), owned, mapped)
                        .map(drop)
                },
                |_| {
                    Ok(before
                        .map(|(owned, mapped)| DataOperation::ReleaseSegments {
                            groups: groups.to_vec(),
                            region,
                            from: owned,
                            bounded_mapped: Some(mapped),
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        tables.extend(peers.into_iter().flatten());
        Ok(tables)
    }

    /// The segments of `region` the ranks of `groups` own and map before a create, a release or an
    /// import, as `(owned, mapped)`: what undoing the operation on the hosts where it succeeded,
    /// after it failed on another, returns them to ([`Self::create_segments`],
    /// [`Self::release_segments_bounded`], [`Self::import_segments`]). A dual-arena subregion counts its owned segments apart from
    /// its mapped ones, which every host states alike ([`Self::dual_layout`]). A single arena owns
    /// and maps the segments it holds; its ranks may hold different counts, and the give-back
    /// returns them to the fewest any of them holds, past which the head granted nothing
    /// ([`Self::grow_segments`]).
    ///
    /// Read from this process's ranks when it holds ranks of `groups`, which costs no round trip,
    /// and otherwise from the peers' when more than one peer holds them. `None` when a single host
    /// holds every rank of `groups`, which needs no undo, or when no rank splits its memory of the
    /// region, which none of these operations changes.
    fn held_before(&self, groups: &[GroupId], region: u8) -> Result<Option<(u32, u32)>> {
        if !self.spans_hosts(groups) {
            return Ok(None);
        }
        let local = self
            .ranks
            .iter()
            .any(|rank| rank.of(groups) && rank.cache.is_some());

        let layout = if local {
            self.dual_reclaim_info_here(groups, region)?
        } else {
            self.dual_layout(groups, region)?
        };
        if let Some(layout) = layout {
            return Ok(Some((layout.owned, layout.mapped)));
        }
        let tables = if local {
            self.segment_tables_here(groups, region)
        } else {
            self.segment_tables(groups, region)?
        };
        Ok(tables
            .iter()
            .flatten()
            .map(|table| table.held)
            .min()
            .map(|fewest| (fewest, fewest)))
    }

    /// Whether the ranks of `groups` lie on more than one host: this process's and its peers'. A
    /// structural operation on them can then succeed on one host and fail on another, which its
    /// undo repairs.
    fn spans_hosts(&self, groups: &[GroupId]) -> bool {
        let here = usize::from(self.ranks.iter().any(|rank| rank.of(groups)));
        here + self.mesh.ranks_of(groups).len() > 1
    }

    /// What this process's ranks of `groups` state of dual-arena region `region` before a
    /// structural operation, from which its undo on the hosts where it succeeded is derived
    /// ([`DualView`]); `None` when no rank here maps the region in dual-arena mode.
    fn dual_view_here(&self, groups: &[GroupId], region: u8) -> Option<DualView> {
        self.ranks
            .iter()
            .filter(|rank| rank.of(groups))
            .filter_map(|rank| rank.cache.as_ref())
            .find_map(|cache| {
                let cache = lock(cache);
                let subregion = cache.arena_subregion(region)??;
                Some(DualView {
                    pool: cache.dual_pool_units()?,
                    peer_region: cache.dual_layout(region)?.peer_region,
                    mutable: subregion == hlse_core::dual_pool::Subregion::Mutable,
                    demand: cache.dual_rw_demand()?,
                })
            })
    }

    /// [`Self::create_segments`] on the ranks of `groups`, or on every rank for `None`.
    ///
    /// Restored segments are not yet granted to the buffer pool, so allocation, publication, and
    /// unit resets run on dedicated side threads off each rank's worker and outside the cache
    /// mutex (using the rank's control stream under relaxed capture mode). Serving batches stay
    /// unblocked and never trip the worker stall bound during large cache regrows.
    fn create_of(
        &self,
        background: &Background,
        groups: Option<&[GroupId]>,
        region: u8,
        to: Option<u32>,
    ) -> Result<Vec<Option<CacheTable>>> {
        let vmm_gates = self.vmm_gates(groups);
        let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();

        let mut selected = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            if let Some(groups) = groups
                && !rank.of(groups)
            {
                continue;
            }
            // Refuse ranks whose worker already closed, matching `each_of`.
            let _worker = rank.worker()?;
            selected.push((
                rank.cache.as_ref().map(Arc::clone),
                Arc::clone(&rank.client),
                rank.stream.clone(),
                self.kv_gauge(index),
            ));
        }

        let mut staged = Vec::with_capacity(selected.len());
        let mut failure = None;
        // Phase 1: run Storage Server allocation and CUDA VMM mapping across all ranks without
        // committing `DualPool` state yet, so a mid-round `Quota` deferral on any rank can
        // atomically roll back every peer rank without introducing cross-rank ownership skew.
        let slot_ctx = crate::process::control::host::EpochContext::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = selected
                .into_iter()
                .map(|(cache, client, stream, gauge)| {
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_in(scope, move |background| -> Result<_> {
                        let _ctx = slot_ctx.enter();
                        let Some(cache) = cache else {
                            return Ok(None);
                        };
                        let restore = {
                            let cache = lock(&cache);
                            cache.prepare_wake(region, to)?
                        };
                        if let Some(restore) = restore {
                            platform::reclaim::relaxed(|| {
                                restore.run(background, &*client, &stream)
                            })?;
                            let segment_keys = match restore.segment_keys(&*client) {
                                Ok(keys) => keys,
                                Err(error) => {
                                    let _ = platform::reclaim::relaxed(|| {
                                        restore.rollback(background, &*client)
                                    });
                                    return Err(error);
                                }
                            };
                            return Ok(Some((cache, client, gauge, Some((restore, segment_keys)))));
                        }
                        Ok(Some((cache, client, gauge, None)))
                    })
                })
                .collect();

            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("a segment create thread panicked".into()))
                });
                match ended {
                    Ok(entry) => staged.push(entry),
                    Err(error) => {
                        crate::error::merge_error(&mut failure, error);
                    }
                }
            }
        });

        if let Some(mut primary) = failure {
            std::thread::scope(|scope| {
                let handles: Vec<_> = staged
                    .into_iter()
                    .filter_map(|entry| match entry {
                        Some((_, client, _, Some((restore, _)))) => Some((client, restore)),
                        _ => None,
                    })
                    .map(|(client, restore)| {
                        let slot_ctx = slot_ctx.clone();
                        background.spawn_in(scope, move |background| {
                            let _ctx = slot_ctx.enter();
                            platform::reclaim::relaxed(|| restore.rollback(background, &*client))
                        })
                    })
                    .collect();
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(undo)) => {
                            tracing::warn!(
                                region,
                                error = %format!("{undo:#}"),
                                "rolling back uncommitted segments after sibling rank failure failed"
                            );
                            if undo.is_partial_unmap() && !primary.is_partial_unmap() {
                                primary = undo;
                            }
                        }
                        Err(_) => {
                            tracing::warn!(
                                region,
                                "rolling back uncommitted segments after sibling rank failure panicked"
                            );
                        }
                    }
                }
            });
            self.invalidate_dual_pool_for_ranks(groups, Some(region));
            return Err(primary);
        }

        // Phase 2: every rank succeeded, so commit `DualPool` ownership and publish unit placement
        // symmetrically across all ranks.
        let mut tables = Vec::with_capacity(staged.len());
        let mut commit_failure = None;
        std::thread::scope(|scope| {
            let handles: Vec<_> = staged
                .into_iter()
                .map(|entry| {
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_in(scope, move |background| -> Result<Option<CacheTable>> {
                        let _ctx = slot_ctx.enter();
                        let Some((cache, client, gauge, restore)) = entry else {
                            return Ok(None);
                        };
                        if let Some((restore, segment_keys)) = restore {
                            let held = restore.count();
                            let parked = restore.parked();
                            let part_indices = restore.part_indices().to_vec();
                            let table = {
                                let mut cache = lock(&cache);
                                if let Err(error) = cache.commit_wake(
                                    region,
                                    held,
                                    parked,
                                    Some(&part_indices),
                                    Some(&segment_keys),
                                ) {
                                    drop(cache);
                                    let _ = platform::reclaim::relaxed(|| {
                                        restore.rollback(background, &*client)
                                    });
                                    return Err(error);
                                }
                                publish(gauge.as_deref(), &cache);
                                crate::profiling::storage_remapped();
                                segment_table(&cache, region)
                            };
                            // The created segments' units are stated at the rank's Storage
                            // Server before the head grants them, so a handoff that lends one
                            // finds where it lies.
                            place_units(&client, &cache)?;
                            return Ok(table);
                        }
                        let cache = lock(&cache);
                        publish(gauge.as_deref(), &cache);
                        crate::profiling::storage_remapped();
                        Ok(segment_table(&cache, region))
                    })
                })
                .collect();

            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("a segment commit thread panicked".into()))
                });
                match ended {
                    Ok(table) => tables.push(table),
                    Err(error) => {
                        crate::error::merge_error(&mut commit_failure, error);
                    }
                }
            }
        });

        match commit_failure {
            Some(error) => {
                self.invalidate_dual_pool_for_ranks(groups, Some(region));
                Err(error)
            }
            None => {
                self.publish_dual_pool_for_ranks(groups, Some(region));
                Ok(tables)
            }
        }
    }

    /// Zero-copy imports existing shared predecessor segments of device region `region` up to
    /// segment `to` on every rank of `groups` (here and on peers) without allocating new physical
    /// memory or zeroing live prefix-cache pages.
    ///
    /// An import holds on every host or on none: when a host fails it, the hosts where it
    /// succeeded give back the imported segments past those every rank owned and mapped before
    /// it; a give-back that fails is fatal ([`Error::is_partial_unmap`]).
    pub(crate) fn import_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        to: u32,
    ) -> Result<Vec<Option<CacheTable>>> {
        if self.mesh.is_empty() {
            return self.import_of(background, Some(groups), region, to);
        }

        let before = self.held_before(groups, region)?;
        let (mut tables, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::ImportSegments {
                    groups: groups.to_vec(),
                    region,
                    to,
                },
                |reply| match reply {
                    OperatedReply::Tables(tables) => Ok(tables),
                    other => Err(other),
                },
            ),
            || self.import_of(background, Some(groups), region, to),
            |_, _| Ok(()),
            (
                |_| {
                    let Some((owned, mapped)) = before else {
                        return Ok(());
                    };
                    self.release_of(Some(groups), Some(region), owned, mapped)
                        .map(drop)
                },
                |_| {
                    Ok(before
                        .map(|(owned, mapped)| DataOperation::ReleaseSegments {
                            groups: groups.to_vec(),
                            region,
                            from: owned,
                            bounded_mapped: Some(mapped),
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        tables.extend(peers.into_iter().flatten());
        Ok(tables)
    }

    /// [`Self::import_segments`] on the ranks of `groups` in this process.
    fn import_of(
        &self,
        background: &Background,
        groups: Option<&[GroupId]>,
        region: u8,
        to: u32,
    ) -> Result<Vec<Option<CacheTable>>> {
        let vmm_gates = self.vmm_gates(groups);
        let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();

        let mut selected = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            if let Some(groups) = groups
                && !rank.of(groups)
            {
                continue;
            }
            let _worker = rank.worker()?;
            selected.push((
                rank.cache.as_ref().map(Arc::clone),
                Arc::clone(&rank.client),
                self.kv_gauge(index),
            ));
        }

        let mut tables = Vec::with_capacity(selected.len());
        let mut failure = None;
        let slot_ctx = crate::process::control::host::EpochContext::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = selected
                .into_iter()
                .map(|(cache, client, gauge)| {
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_in(scope, move |background| -> Result<Option<CacheTable>> {
                        let _ctx = slot_ctx.enter();
                        let Some(cache) = cache else {
                            return Ok(None);
                        };
                        let restore = {
                            let cache = lock(&cache);
                            cache.prepare_import(region, to)?
                        };
                        if let Some(restore) = restore {
                            let part_indices = restore.part_indices().to_vec();
                            let held = platform::reclaim::relaxed(|| {
                                restore.run_import(background, &*client)
                            })?;
                            let table = {
                                let mut cache = lock(&cache);
                                let current = cache
                                    .segment_table(region)
                                    .map_or(0, |(table, _)| table.held);
                                if held > current {
                                    let added = (held - current) as usize;
                                    let imported = &part_indices[..added.min(part_indices.len())];
                                    if let Err(error) = cache.commit_import(region, held, imported)
                                    {
                                        drop(cache);
                                        let _ = platform::reclaim::relaxed(|| {
                                            restore.rollback_indices(background, &*client, imported)
                                        });
                                        return Err(error);
                                    }
                                }
                                publish(gauge.as_deref(), &cache);
                                crate::profiling::storage_remapped();
                                segment_table(&cache, region)
                            };
                            place_units(&client, &cache)?;
                            return Ok(table);
                        }
                        let cache = lock(&cache);
                        Ok(segment_table(&cache, region))
                    })
                })
                .collect();

            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("a segment import thread panicked".into()))
                });
                match ended {
                    Ok(table) => tables.push(table),
                    Err(error) => {
                        crate::error::merge_error(&mut failure, error);
                    }
                }
            }
        });

        match failure {
            Some(error) => {
                self.invalidate_dual_pool_for_ranks(groups, Some(region));
                Err(error)
            }
            None => {
                self.publish_dual_pool_for_ranks(groups, Some(region));
                Ok(tables)
            }
        }
    }

    /// The segment table of device region `region` of every rank of the worker groups `groups`,
    /// the peers' included, as the rank holds it now, in rank order; none for a rank that keeps no
    /// cache or whose memory of the region is not split. What the head grants after a wake, which
    /// creates every rank's segments at once.
    ///
    /// # Errors
    ///
    /// A peer's failure.
    pub(crate) fn segment_tables(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Vec<Option<CacheTable>>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::SegmentTables {
            groups: groups.to_vec(),
            region,
        })?;
        joined_tables(Ok(self.segment_tables_here(groups, region)), responses)
    }

    /// [`Self::segment_tables`] of this process's ranks.
    ///
    /// Acquires per-rank `vmm_gates` in ascending rank order so multi-rank table snapshots never
    /// observe a half-committed `create_of`, `release_of_deferred`, or dual-pool mutation.
    pub(super) fn segment_tables_here(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Vec<Option<CacheTable>> {
        let vmm_gates = self.vmm_gates(Some(groups));
        let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();
        self.ranks
            .iter()
            .filter(|rank| rank.of(groups))
            .map(|rank| {
                let cache = rank.cache.as_ref()?;
                segment_table(&lock(cache), region)
            })
            .collect()
    }

    /// What the ranks of the worker groups `groups`, the peers' included, hold of device region
    /// `region` and how many segments, counted from the first, each has room to hold in its
    /// GPU's quota and on its device, its given-back segments created again in order
    /// ([`SegmentReach`]): what a grow brings every rank to ([`Self::grow_segments`]). None when
    /// no rank of the groups splits its memory of the region.
    ///
    /// # Errors
    ///
    /// When a rank's quota or device cannot be read, here or on a peer's host.
    pub(crate) fn fitting_segments(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<SegmentReach>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::FittingSegments {
            groups: groups.to_vec(),
            region,
        })?;
        let here = self.fitting_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::Reach(reach) => Ok(reach),
            other => Err(other),
        });
        let (here, peers) = both(here, peers)?;
        Ok(peers
            .into_iter()
            .chain([here])
            .flatten()
            .reduce(SegmentReach::join))
    }

    /// [`Self::fitting_segments`] over this process's ranks of `groups`; none when none of them
    /// splits its planes.
    ///
    /// # Errors
    ///
    /// When a rank's quota or device cannot be read.
    pub(super) fn fitting_here(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<SegmentReach>> {
        let mut fitting: Option<SegmentReach> = None;
        for (gpu, room, table, unit_bytes) in self.segment_facts(groups, region)? {
            // The bytes the next given-back segments take on this rank, the first of them first.
            let given_back = table.segments.iter().skip(table.held as usize);
            let mut bytes: u64 = 0;
            let mut fits: u32 = 0;
            for segment in given_back.clone() {
                bytes = bytes.saturating_add(u64::from(segment.units).saturating_mul(unit_bytes));
                if !room.holds(bytes, 0) {
                    break;
                }
                fits += 1;
            }

            // A rank that creates fewer than it gave back states what bounded it: its quota's
            // room, or the device's free memory, which storage outside the quota takes.
            let count = given_back.count();
            if (fits as usize) < count {
                tracing::info!(
                    gpu = %platform::DeviceUuid(gpu),
                    region,
                    given_back = count,
                    fits,
                    quota = room.quota,
                    quota_deficit = room.quota_deficit,
                    free = room.free,
                    elsewhere = room.elsewhere,
                    "the rank's room holds fewer of the segments it gave back"
                );
            }
            let rank = SegmentReach::of(table.held, fits);
            fitting = Some(fitting.map_or(rank, |fitting| fitting.join(rank)));
        }
        Ok(fitting)
    }

    /// Whether epoch `epoch` still takes part in any reservation of the quota of a GPU of this
    /// process's ranks (`CapacityPlanner::held_by`): until the claim that retires it, the KV segments it
    /// shares with its successor count in the quota however few of them the successor maps. The
    /// claim retires an epoch on every host at once, so a scheduler node reads its own GPUs.
    ///
    /// # Errors
    ///
    /// When a rank's quota cannot be read.
    pub(crate) fn holds_storage_of(&self, epoch: u64) -> Result<bool> {
        let mut devices: BTreeMap<DeviceId, Arc<StorageClient>> = BTreeMap::new();
        for rank in &self.ranks {
            devices
                .entry(rank.device)
                .or_insert_with(|| Arc::clone(&rank.client));
        }
        for (device, client) in devices {
            let (quota, _) = client.usage(device)?;
            if CapacityPlanner::held_by(&quota, epoch) > 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The room of the device of every rank of the worker groups `groups` whose memory of device
    /// region `region` is split, the peers' after this process's: its GPU's identity, its room,
    /// and the device bytes one unit of that memory takes, which a release of a unit gives back to
    /// the quota and the device alike. What a release to make room for other storage decides from; a GPU's
    /// identity names it on whichever host it is.
    ///
    /// # Errors
    ///
    /// When a rank's quota, device or identity cannot be read, here or on a peer's host.
    pub(crate) fn device_rooms(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Vec<([u8; 16], Room, u64)>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::DeviceRooms {
            groups: groups.to_vec(),
            region,
        })?;
        let peer_ranks: Vec<u32> = responses.iter().map(|(rank, _)| *rank).collect();
        let here = self.device_rooms_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::DeviceRooms(rooms) => Ok(rooms),
            other => Err(other),
        });
        let (mut rooms, peers) = both(here, peers)?;
        for (peer_rank, peer_rooms) in peer_ranks.into_iter().zip(peers) {
            for &(gpu, _, _) in &peer_rooms {
                self.record_peer_gpu(peer_rank, gpu);
            }
            rooms.extend(peer_rooms);
        }
        Ok(rooms)
    }

    /// Records that `gpu` belongs to the remote peer process whose first rank is `remote_rank`.
    pub(crate) fn record_peer_gpu(&self, remote_rank: u32, gpu: [u8; 16]) {
        self.mesh.record_peer_gpu(remote_rank, gpu);
    }

    /// Whether `gpu` belongs to this process's local host (always true on single-host epochs and
    /// rankless CPU harnesses; on multi-host epochs, true iff a local rank owns `gpu`).
    fn owns_gpu_locally(&self, gpu: [u8; 16]) -> bool {
        if self.mesh.is_empty() {
            return true;
        }
        self.ranks
            .iter()
            .any(|rank| rank.device_uuid().is_ok_and(|uuid| uuid == gpu))
    }

    /// Whether this engine's ranks (local or known peers) touch `gpu`, or `true` in rankless CPU
    /// test harnesses that bind no ranks or remotes.
    pub(crate) fn serves_gpu_or_rankless(&self, gpu: [u8; 16]) -> bool {
        if self.ranks.is_empty() && self.mesh.is_empty() {
            return true;
        }
        self.ranks
            .iter()
            .any(|rank| rank.device_uuid().is_ok_and(|uuid| uuid == gpu))
            || self.mesh.knows_peer_gpu(gpu)
    }

    /// Resolves the peer [`Remote`] owning `gpu`, if `gpu` is not local to this process.
    fn remote_for_gpu(&self, gpu: [u8; 16]) -> Option<Arc<Remote>> {
        if self.owns_gpu_locally(gpu) {
            return None;
        }
        self.mesh
            .remote_for_non_local_gpu(gpu, !self.ranks.is_empty())
    }

    /// Queries reclaim context for `gpu` from its owning peer's local Storage Server; returns
    /// `Ok(None)` when `gpu` belongs to this process's local Storage Server.
    pub(crate) fn peer_reclaim_info(&self, gpu: [u8; 16]) -> Result<Option<ReclaimGpuInfo>> {
        let Some(remote) = self.remote_for_gpu(gpu) else {
            return Ok(None);
        };
        let pending = remote.operate(DataOperation::ReclaimGpuInfo { gpu })?;
        match operated(remote.rank(), &pending)? {
            OperatedReply::ReclaimGpuInfo(info) => Ok(Some(info)),
            other => Err(Error::transport(format!(
                "rank {}'s engine process responded to reclaim_gpu_info with {}",
                remote.rank(),
                other.kind_name()
            ))),
        }
    }

    /// Reports a failed switch reclaim pass (`Request::ReclaimFailed`) for `gpu` to its owning
    /// peer's local Storage Server; returns `Ok(false)` when `gpu` belongs to this process's
    /// local Storage Server.
    pub(crate) fn report_peer_reclaim_failed(&self, gpu: [u8; 16], reason: &str) -> Result<bool> {
        let Some(remote) = self.remote_for_gpu(gpu) else {
            return Ok(false);
        };
        let pending = remote.operate(DataOperation::ReportReclaimFailed {
            gpu,
            reason: reason.to_owned(),
        })?;
        match operated(remote.rank(), &pending)? {
            OperatedReply::Unit => Ok(true),
            other => Err(Error::transport(format!(
                "rank {}'s engine process responded to report_reclaim_failed with {}",
                remote.rank(),
                other.kind_name()
            ))),
        }
    }

    /// States the epoch's release plan of `gpu` (`Request::ReleasePlan`) to its owning peer's local
    /// Storage Server; returns `Ok(false)` when `gpu` belongs to this process's local Storage
    /// Server.
    pub(crate) fn report_peer_release_plan(
        &self,
        gpu: [u8; 16],
        steps: &[storage::protocol::ReleaseStep],
        complete: bool,
        lends: &[storage::protocol::RequestKey],
    ) -> Result<bool> {
        let Some(remote) = self.remote_for_gpu(gpu) else {
            return Ok(false);
        };
        let pending = remote.operate(DataOperation::ReportReleasePlan {
            gpu,
            steps: steps.to_vec(),
            complete,
            lends: lends.to_vec(),
        })?;
        match operated(remote.rank(), &pending)? {
            OperatedReply::Unit => Ok(true),
            other => Err(Error::transport(format!(
                "rank {}'s engine process responded to report_release_plan with {}",
                remote.rank(),
                other.kind_name()
            ))),
        }
    }

    /// Reports the Storage Server's command `command` on `gpu` done (`Request::CommandDone`) to its
    /// owning peer's local Storage Server; returns `Ok(false)` when `gpu` belongs to this
    /// process's local Storage Server.
    pub(crate) fn report_peer_command_done(&self, gpu: [u8; 16], command: u64) -> Result<bool> {
        let Some(remote) = self.remote_for_gpu(gpu) else {
            return Ok(false);
        };
        let pending = remote.operate(DataOperation::ReportCommandDone { gpu, command })?;
        match operated(remote.rank(), &pending)? {
            OperatedReply::Unit => Ok(true),
            other => Err(Error::transport(format!(
                "rank {}'s engine process responded to report_command_done with {}",
                remote.rank(),
                other.kind_name()
            ))),
        }
    }

    /// Reports switch reclaim outcome (`Request::Reclaimed`) for `gpu` to its owning peer's local
    /// Storage Server; returns `Ok(false)` when `gpu` belongs to this process's local Storage
    /// Server.
    pub(crate) fn report_peer_reclaimed(&self, gpu: [u8; 16], exhausted: bool) -> Result<bool> {
        let Some(remote) = self.remote_for_gpu(gpu) else {
            return Ok(false);
        };
        let pending = remote.operate(DataOperation::ReportReclaimed { gpu, exhausted })?;
        match operated(remote.rank(), &pending)? {
            OperatedReply::Unit => Ok(true),
            other => Err(Error::transport(format!(
                "rank {}'s engine process responded to report_reclaimed with {}",
                remote.rank(),
                other.kind_name()
            ))),
        }
    }

    /// [`Self::device_rooms`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// When a rank's quota, device or identity cannot be read.
    pub(super) fn device_rooms_here(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Vec<([u8; 16], Room, u64)>> {
        Ok(self
            .segment_facts(groups, region)?
            .into_iter()
            .map(|(gpu, room, _, unit_bytes)| (gpu, room, unit_bytes))
            .collect())
    }

    /// What a segment decision reads of each rank of the worker groups `groups` whose memory of
    /// device region `region` is split, in rank order.
    ///
    /// Reads rank handles lock-free, snapshots each rank's segment table under a brief cache
    /// mutex, and drops that mutex BEFORE querying Storage Server quota (`client.usage`) and CUDA
    /// free memory (`cuMemGetInfo_v2`), coalescing duplicate queries for ranks on the same device.
    fn segment_facts(&self, groups: &[GroupId], region: u8) -> Result<Vec<SegmentFacts>> {
        collect_segment_facts(
            &self.ranks,
            |rank| rank.device,
            |rank| {
                if !rank.of(groups) {
                    return None;
                }
                let cache = rank.cache.as_ref()?;
                lock(cache).segment_table(region)
            },
            |rank| Ok((rank.device_uuid()?, cache_room(rank)?)),
        )
    }

    /// The ranks' side of a sleep (module documentation): the graph pools are suspended and every
    /// segment of every rank's KV planes is released. Returns each rank's segment
    /// table of its KV region.
    ///
    /// A sleep holds on every host or on none. When a host fails it, the hosts where it succeeded
    /// wake again as they were: their graph pools are restored and their ranks create again, for
    /// each worker group and region, the segments every rank owned before the sleep; the hosts'
    /// dual layouts are then compared again. A wake-back that fails, layouts that still differ, or
    /// a split sleep this process cannot read the prior state of (a peer holds ranks of a group
    /// this process holds none of) are fatal ([`Error::is_partial_unmap`]).
    ///
    /// # Errors
    ///
    /// As [`Self::suspend_graphs`] and [`Self::release_segments`]; a wake undoes what was done.
    pub(crate) fn sleep(&self, background: &Background) -> Result<Vec<Option<CacheTable>>> {
        let tables = if self.mesh.is_empty() {
            self.sleep_here()?
        } else {
            let before = self.slept_from();
            let entries = || before.clone().ok_or_else(|| no_inverse("a sleep"));
            let slept = self.mesh.run_with_undo(
                None,
                (
                    || DataOperation::Sleep,
                    |reply| match reply {
                        OperatedReply::Tables(tables) => Ok(tables),
                        other => Err(other),
                    },
                ),
                || self.sleep_here(),
                |_, _| Ok(()),
                (
                    |_| {
                        self.restore_here()?;
                        for (group, region, owned) in entries()? {
                            self.create_of(background, Some(&[group]), region, Some(owned))?;
                        }
                        Ok(())
                    },
                    |_| {
                        let mut undo = vec![DataOperation::RestoreGraphs];
                        undo.extend(entries()?.into_iter().map(|(group, region, owned)| {
                            DataOperation::CreateSegments {
                                groups: vec![group],
                                region,
                                to: Some(owned),
                            }
                        }));
                        Ok(undo)
                    },
                ),
            );
            match slept {
                Ok((mut tables, peers)) => {
                    tables.extend(peers.into_iter().flatten());
                    tables
                }
                Err(error) if error.is_partial_unmap() => return Err(error),
                Err(error) => {
                    // The wake-back maps and parks by the pool's plan: the hosts must state the
                    // same layout of every region again, or they differ for good.
                    for (group, region, _) in before.unwrap_or_default() {
                        if let Err(differ) = self.dual_layout(&[group], region) {
                            return Err(Error::Fatal(format!(
                                "the hosts' dual arenas differ after waking back a sleep that \
                                 failed on a host ({error}): {differ}"
                            )));
                        }
                    }
                    return Err(error);
                }
            }
        };

        tracing::info!("the ranks sleep: their graph storage and KV planes are given back");
        Ok(tables)
    }

    /// [`Self::sleep`] on this process's ranks: a failed release restores the graph pools the
    /// sleep suspended.
    fn sleep_here(&self) -> Result<Vec<Option<CacheTable>>> {
        let did_suspend = self.suspend_here()?;
        let released = self.release_of(None, None, 0, 0);
        if released.is_err() && did_suspend {
            let _ = self.restore_here();
        }
        released
    }

    /// What a wake-back after a sleep that failed on another host creates again: for each worker
    /// group and split region of this process's ranks, the segments the ranks own before the
    /// sleep (a dual-arena subregion's owned segments, a single arena's fewest held), as
    /// `(group, region, owned)`. Empty when one host holds every rank, which needs no undo;
    /// `None` when a peer holds ranks of a group this process holds none of, whose state it cannot
    /// read.
    fn slept_from(&self) -> Option<Vec<(GroupId, u8, u32)>> {
        let mut owned: BTreeMap<(GroupId, u8), u32> = BTreeMap::new();
        let mut local = BTreeSet::new();
        for rank in &self.ranks {
            let Some(worker) = rank.worker.upgrade() else {
                continue;
            };
            let group = worker.group();
            local.insert(group);
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let cache = lock(cache);
            for region in cache.split_regions() {
                let held = match cache.dual_layout(region) {
                    Some(layout) => layout.owned,
                    None => match cache.segment_table(region) {
                        Some((table, _)) => table.held,
                        None => continue,
                    },
                };
                owned
                    .entry((group, region))
                    .and_modify(|fewest| *fewest = (*fewest).min(held))
                    .or_insert(held);
            }
        }

        let remote = self.mesh.groups();
        if local.is_empty() && self.mesh.links() <= 1 {
            return Some(Vec::new());
        }
        if !remote.is_subset(&local) {
            return None;
        }
        Some(
            owned
                .into_iter()
                .map(|((group, region), held)| (group, region, held))
                .collect(),
        )
    }

    /// Serializes a dual-pool observation or VMM transition against other dual-pool mirror
    /// snapshots and stamps the resulting pool unit snapshot with a strictly increasing version.
    fn with_dual_mirror_version(
        &self,
        op: impl FnOnce() -> Result<Option<(u32, u32, u32, u32)>>,
    ) -> Result<Option<DualPoolSnapshot>> {
        let mut seq = lock(&self.dual_mirror_seq);
        let Some((ro_units, rw_units, free_units, seg_units)) = op()? else {
            return Ok(None);
        };
        *seq = seq.saturating_add(1);
        Ok(Some(DualPoolSnapshot {
            ro_units,
            rw_units,
            free_units,
            seg_units,
            version: *seq,
        }))
    }

    /// Dual-arena pool unit capacities paired with a strictly monotonic mirror version (`>= 1`)
    /// for out-of-order-safe scheduler sync.
    pub(crate) fn dual_pool_units_versioned(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<DualPoolSnapshot>> {
        self.with_dual_mirror_version(|| self.dual_pool_units(groups, region))
    }

    /// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` across every
    /// rank of `groups` (here and on peers), or `None` outside `"always"` dual-arena mode.
    pub(crate) fn dual_pool_units(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::DualPoolUnits {
            groups: groups.to_vec(),
            region,
        })?;
        let here = self.dual_pool_units_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::DualPool(pool) => Ok(pool),
            other => Err(other),
        });
        let (here, peers) = both(here, peers)?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    /// Publishes the agreed local multi-rank dual-pool unit and layout snapshots for every
    /// dual-arena `(GroupId, region)` matching `groups` and `region`.
    ///
    /// Callers MUST invoke this either during [`WeightBinding::new`] (before publication to other
    /// threads) or while holding the affected ranks' `vmm_gates` so concurrent VMM writers never
    /// race out-of-order updates into `self.published_dual_pool`.
    pub(super) fn publish_dual_pool_for_ranks(
        &self,
        groups: Option<&[GroupId]>,
        region: Option<u8>,
    ) {
        type PairSnapshot = (DualPoolUnits, DualLayout, DualLayout);
        let mut per_group_pair: BTreeMap<(GroupId, u8, u8), Option<PairSnapshot>> = BTreeMap::new();
        let mut disagreed: BTreeSet<(GroupId, u8, u8)> = BTreeSet::new();
        for rank in &self.ranks {
            let Some(group) = rank.group() else {
                continue;
            };
            if let Some(filter) = groups
                && !filter.contains(&group)
            {
                continue;
            }
            let Some((ro, rw)) = rank.dual_regions else {
                continue;
            };
            if let Some(target) = region
                && target != ro
                && target != rw
            {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let key = (group, ro, rw);
            if disagreed.contains(&key) {
                continue;
            }
            let snapshot = {
                let guard = lock(cache);
                match (
                    guard.dual_pool_units(),
                    guard.dual_layout(ro),
                    guard.dual_layout(rw),
                ) {
                    (Some(units), Some(ro_layout), Some(rw_layout)) => {
                        Some((units, ro_layout, rw_layout))
                    }
                    _ => None,
                }
            };
            match (per_group_pair.get(&key), snapshot) {
                (_, None) => {
                    disagreed.insert(key);
                }
                (None, Some(snap)) => {
                    per_group_pair.insert(key, Some(snap));
                }
                (Some(Some(prev)), Some(snap)) if *prev == snap => {}
                (Some(_), Some(_)) => {
                    disagreed.insert(key);
                }
            }
        }
        if per_group_pair.is_empty() && disagreed.is_empty() {
            return;
        }
        let mut published = lock(&self.published_dual_pool);
        for (group, ro, rw) in disagreed {
            published.remove(&(group, ro));
            published.remove(&(group, rw));
            per_group_pair.remove(&(group, ro, rw));
        }
        for ((group, ro, rw), snapshot) in per_group_pair {
            if let Some((units, ro_layout, rw_layout)) = snapshot {
                published.insert(
                    (group, ro),
                    PublishedDualEntry {
                        units,
                        layout: ro_layout,
                    },
                );
                published.insert(
                    (group, rw),
                    PublishedDualEntry {
                        units,
                        layout: rw_layout,
                    },
                );
            } else {
                published.remove(&(group, ro));
                published.remove(&(group, rw));
            }
        }
    }

    /// Invalidates cached dual-pool snapshots for affected local ranks after a failed or
    /// potentially asymmetric VMM write so the next reader falls back to the `vmm_gates`-protected
    /// live verification scan and surfaces any real `Error::Invariant` divergence.
    fn invalidate_dual_pool_for_ranks(&self, groups: Option<&[GroupId]>, region: Option<u8>) {
        let mut keys = Vec::new();
        for rank in &self.ranks {
            let Some(group) = rank.group() else {
                continue;
            };
            if let Some(filter) = groups
                && !filter.contains(&group)
            {
                continue;
            }
            let Some((ro, rw)) = rank.dual_regions else {
                continue;
            };
            if let Some(target) = region
                && target != ro
                && target != rw
            {
                continue;
            }
            keys.push((group, ro));
            keys.push((group, rw));
        }
        if keys.is_empty() {
            return;
        }
        let mut published = lock(&self.published_dual_pool);
        for key in keys {
            published.remove(&key);
        }
    }

    fn dual_pool_units_here(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        // Lock-free ownership check: collect the local worker groups owning dual-arena `region`.
        let mut matching_groups = BTreeSet::new();
        for rank in &self.ranks {
            if let Some(group) = rank.group()
                && groups.contains(&group)
                && rank.owns_dual_region(region)
            {
                matching_groups.insert(group);
            }
        }
        if matching_groups.is_empty() {
            return Ok(None);
        }

        // Fast path: read the last agreed multi-rank snapshot under the leaf `published_dual_pool`
        // lock (~50ns) without acquiring heavy per-rank `vmm_gates` or `Mutex<KvStorage>`.
        if let Some(pool) =
            read_published_dual_pool(&self.published_dual_pool, &matching_groups, region)?
        {
            return Ok(Some(pool));
        }

        // Slow fallback (only after an invalidated failed VMM write or unseeded disagreement):
        // acquire `vmm_gates`, verify exact multi-rank agreement live, and re-seed on agreement.
        let vmm_gates = self.vmm_gates(Some(groups));
        let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();
        let mut expected: Option<(u32, u32, u32, u32)> = None;
        for rank in &self.ranks {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let cache = lock(cache);
            if cache.arena_subregion(region).is_none() {
                continue;
            }
            let Some(pool) = cache.dual_pool_units() else {
                continue;
            };
            if let Some(prev) = expected
                && prev != pool
            {
                return Err(Error::Invariant(format!(
                    "ranks of dual-arena region {region} disagree on pool units: {prev:?} vs {pool:?}"
                )));
            }
            expected = Some(pool);
        }
        if expected.is_some() {
            self.publish_dual_pool_for_ranks(Some(groups), Some(region));
        }
        Ok(expected)
    }

    /// Cold-start working-buffer pre-mapping for any parked free-pool handles across every rank of
    /// `groups` (here and on peers).
    ///
    /// The pre-mapping holds on every host or on none: when a host fails it or the hosts' pools
    /// disagree after it, the hosts where it succeeded park again the segments it mapped into each
    /// subregion, counted from the pool before and after it.
    pub(crate) fn premap_dual_buffers(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if self.mesh.is_empty() {
            return self.premap_dual_buffers_here(background, groups, region);
        }

        let spans = self.spans_hosts(groups);
        let view = self.dual_view_here(groups, region);
        // The parks that undo a pre-mapping that left the pool at `after`: one per subregion it
        // mapped segments into, by the subregion's region number.
        let undo = |after: &Option<(u32, u32, u32, u32)>| -> Result<Vec<(u8, u32)>> {
            let Some(after) = after else {
                return Ok(Vec::new());
            };
            if !spans {
                return Ok(Vec::new());
            }
            let view = view.ok_or_else(|| no_inverse("a dual-arena pre-mapping"))?;
            let (ro_region, rw_region) = if view.mutable {
                (view.peer_region, region)
            } else {
                (region, view.peer_region)
            };
            let seg_units = after.3.max(1);
            let mapped = |now: u32, then: u32| now.saturating_sub(then) / seg_units;
            Ok([
                (rw_region, mapped(after.1, view.pool.1)),
                (ro_region, mapped(after.0, view.pool.0)),
            ]
            .into_iter()
            .filter(|&(_, count)| count > 0)
            .collect())
        };
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::PremapDualBuffers {
                    groups: groups.to_vec(),
                    region,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.premap_dual_buffers_here(background, groups, region),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (
                |here| {
                    for (park_region, count) in undo(here)? {
                        self.park_dual_segments_here(background, groups, park_region, count)?;
                    }
                    Ok(())
                },
                |peer| {
                    Ok(undo(peer)?
                        .into_iter()
                        .map(|(park_region, count)| DataOperation::ParkDualSegments {
                            groups: groups.to_vec(),
                            region: park_region,
                            count,
                        })
                        .collect())
                },
            ),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    fn premap_dual_buffers_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        use hlse_core::dual_pool::Subregion;

        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |background, rank| {
            let mut changed = false;
            for target in [Subregion::Mutable, Subregion::Immutable] {
                let mapped = run_two_phase_dual_vmm(
                    &rank.cache,
                    |guard| {
                        if guard.arena_subregion(region).is_none() {
                            return Ok(None);
                        }
                        let (want_rw, want_ro) = guard.plan_premap_initial_buffers();
                        let want = match target {
                            Subregion::Mutable => want_rw,
                            Subregion::Immutable => want_ro,
                        };
                        if want == 0 {
                            return Ok(None);
                        }
                        guard.prepare_map_free(target, want)
                    },
                    |(storage, _, _, output)| {
                        platform::reclaim::relaxed(|| {
                            storage.apply_dual_map_free(background, output, &rank.stream)
                        })?;
                        Ok(())
                    },
                    |guard, (_, target, requested, output)| {
                        let mapped = guard.commit_map_free(target, requested, &output)?;
                        publish(rank.gauge.as_deref(), guard);
                        crate::profiling::storage_remapped();
                        Ok(mapped)
                    },
                    |_guard, _error| {},
                )?;
                if mapped.is_some_and(|n| n > 0) {
                    changed = true;
                }
            }
            let pool = {
                let guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() {
                    return Ok(None);
                }
                guard.dual_pool_units()
            };
            if changed {
                place_units(&rank.client, &rank.cache)?;
            }
            Ok(pool)
        })
    }

    /// Versioned variant of [`Self::map_free_segments`], returning the resulting pool capacities
    /// together with the strictly monotonic mirror version captured at the VMM transition.
    pub(crate) fn map_free_segments_versioned(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<DualPoolSnapshot>> {
        self.with_dual_mirror_version(|| self.map_free_segments(background, groups, region, count))
    }

    /// Maps `count` physical segments from the dual-arena free pool into `region`'s subregion
    /// across every rank of `groups` (here and on peers) in one batched VMM call per rank,
    /// returning the resulting `(ro_units, rw_units, free_units, seg_units)`.
    ///
    /// On split failure or cross-host disagreement, rolls back each succeeded host by ONLY the
    /// exact count of parked segments it actually mapped (`0` when `free_held == 0`), so active
    /// in-use segments are never parked.
    pub(crate) fn map_free_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::MapFreeSegments {
                    groups: groups.to_vec(),
                    region,
                    count,
                },
                |reply| match reply {
                    OperatedReply::MappedFree { pool, mapped } => Ok(pool.map(|p| (p, mapped))),
                    other => Err(other),
                },
            ),
            || self.map_free_segments_here(background, groups, region, count),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (
                |here: &Option<MappedDualPool>| {
                    if let Some((_, mapped)) = *here
                        && mapped > 0
                    {
                        self.park_dual_segments_here(background, groups, region, mapped)
                            .map(drop)
                    } else {
                        Ok(())
                    }
                },
                |peer: &Option<MappedDualPool>| {
                    Ok(peer
                        .and_then(|(_, mapped)| {
                            (mapped > 0).then(|| DataOperation::ParkDualSegments {
                                groups: groups.to_vec(),
                                region,
                                count: mapped,
                            })
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        Ok(mesh::agree_on("dual-arena pool state", here, peers)?.map(|(pool, _)| pool))
    }

    pub(super) fn map_free_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<MappedDualPool>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op_with(background, groups, region, selected, |background, rank| {
            let mapped = run_two_phase_dual_vmm(
                &rank.cache,
                |guard| {
                    let Some(Some(subregion)) = guard.arena_subregion(region) else {
                        return Ok(None);
                    };
                    if guard.dual_pool_units().is_none() {
                        return Ok(None);
                    }
                    guard.prepare_map_free(subregion, count)
                },
                |(storage, _, _, output)| {
                    platform::reclaim::relaxed(|| {
                        storage.apply_dual_map_free(background, output, &rank.stream)
                    })?;
                    Ok(())
                },
                |guard, (_, target, requested, output)| {
                    let n = guard.commit_map_free(target, requested, &output)?;
                    publish(rank.gauge.as_deref(), guard);
                    crate::profiling::storage_remapped();
                    Ok(n)
                },
                |_guard, _error| {},
            )?;
            let pool = {
                let guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() {
                    return Ok(None);
                }
                guard.dual_pool_units()
            };
            let actual_mapped = mapped.unwrap_or(0);
            if actual_mapped > 0 {
                place_units(&rank.client, &rank.cache)?;
            }
            Ok(pool.map(|p| (p, actual_mapped)))
        })
    }

    /// Versioned variant of [`Self::migrate_dual_segments`], returning the resulting pool
    /// capacities together with the strictly monotonic mirror version captured at the VMM
    /// transition.
    pub(crate) fn migrate_dual_segments_versioned(
        &self,
        background: &Background,
        groups: &[GroupId],
        target_region: u8,
        count: u32,
    ) -> Result<Option<DualPoolSnapshot>> {
        self.with_dual_mirror_version(|| {
            self.migrate_dual_segments(background, groups, target_region, count)
        })
    }

    /// Migrates `count` physical segments across the dual-arena frontier into `target_region`
    /// across every rank of `groups` (here and on peers) completely off the worker step loop:
    /// shrinks retiring extent -> awaits GPU events and [`Extent`] lease condvar outside the cache
    /// lock -> executes one batched `move_segments_range` -> updates `Place`.
    ///
    /// A migration holds on every host or on none: when a host fails it or the hosts' pools
    /// disagree after it, the hosts where it succeeded migrate the segments it moved back into the
    /// other subregion, counted from the `Immutable` units before and after it.
    pub(crate) fn migrate_dual_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        target_region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if self.mesh.is_empty() {
            return self.migrate_dual_segments_here(background, groups, target_region, count);
        }

        let spans = self.spans_hosts(groups);
        let view = self.dual_view_here(groups, target_region);
        // The migration back that undoes one that left the pool at `after`: into the donor
        // region, of the segments the `Immutable` subregion gained or lost.
        let undo = |after: &Option<(u32, u32, u32, u32)>| -> Result<Option<(u8, u32)>> {
            let Some(after) = after else {
                return Ok(None);
            };
            if !spans {
                return Ok(None);
            }
            let view = view.ok_or_else(|| no_inverse("a dual-arena migration"))?;
            let moved = after.0.abs_diff(view.pool.0) / after.3.max(1);
            Ok((moved > 0).then_some((view.peer_region, moved)))
        };
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::MigrateDualSegments {
                    groups: groups.to_vec(),
                    target_region,
                    count,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.migrate_dual_segments_here(background, groups, target_region, count),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (
                |here| {
                    if let Some((donor, moved)) = undo(here)? {
                        self.migrate_dual_segments_here(background, groups, donor, moved)?;
                    }
                    Ok(())
                },
                |peer| {
                    Ok(undo(peer)?
                        .map(|(donor, moved)| DataOperation::MigrateDualSegments {
                            groups: groups.to_vec(),
                            target_region: donor,
                            count: moved,
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    fn migrate_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        target_region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        use hlse_core::dual_pool::{MigrateDir, Subregion};

        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(
            background,
            groups,
            target_region,
            selected,
            |background, rank| {
                let direction = {
                    let mut guard = lock(&rank.cache);
                    let Some(Some(target)) = guard.arena_subregion(target_region) else {
                        return Ok(None);
                    };
                    if guard.dual_pool_units().is_none() {
                        return Ok(None);
                    }
                    let direction = match target {
                        Subregion::Immutable => MigrateDir::RwToRo,
                        Subregion::Mutable => MigrateDir::RoToRw,
                    };
                    guard.begin_migrate_segments(direction, count)?;
                    direction
                };
                finish_dual_retire(
                    background,
                    rank,
                    &format!("{direction:?} migration of {count} segments"),
                )
            },
        )
    }

    /// Authoritative dual-arena ownership/mapping snapshot for `region` across every rank of
    /// `groups` (here and on peers), or `None` outside `"always"` dual-arena mode.
    pub(crate) fn dual_layout(&self, groups: &[GroupId], region: u8) -> Result<Option<DualLayout>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::DualLayout {
            groups: groups.to_vec(),
            region,
        })?;
        let here = self.dual_reclaim_info_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::DualLayout(info) => Ok(info),
            other => Err(other),
        });
        let (here, peers) = both(here, peers)?;
        mesh::agree_on("dual-arena reclaim state", here, peers)
    }

    fn dual_reclaim_info_here(&self, groups: &[GroupId], region: u8) -> Result<Option<DualLayout>> {
        // Lock-free ownership check: collect the local worker groups owning dual-arena `region`.
        let mut matching_groups = BTreeSet::new();
        for rank in &self.ranks {
            if let Some(group) = rank.group()
                && groups.contains(&group)
                && rank.owns_dual_region(region)
            {
                matching_groups.insert(group);
            }
        }
        if matching_groups.is_empty() {
            return Ok(None);
        }

        // Fast path: read the last agreed multi-rank layout under the leaf `published_dual_pool`
        // lock (~50ns) without acquiring heavy per-rank `vmm_gates` or `Mutex<KvStorage>`.
        if let Some(layout) =
            read_published_dual_layout(&self.published_dual_pool, &matching_groups, region)?
        {
            return Ok(Some(layout));
        }

        // Slow fallback (only after an invalidated failed VMM write or unseeded disagreement):
        // acquire `vmm_gates`, verify exact multi-rank agreement live, and re-seed on agreement.
        let vmm_gates = self.vmm_gates(Some(groups));
        let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();
        let mut expected: Option<DualLayout> = None;
        for rank in &self.ranks {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let cache = lock(cache);
            let Some(info) = cache.dual_layout(region) else {
                continue;
            };
            if let Some(ref prev) = expected {
                if *prev != info {
                    return Err(Error::Invariant(format!(
                        "ranks disagree on dual-arena reclaim state for region {region}: \
                         {prev:?} vs {info:?}"
                    )));
                }
            } else {
                expected = Some(info);
            }
        }
        if expected.is_some() {
            self.publish_dual_pool_for_ranks(Some(groups), Some(region));
        }
        Ok(expected)
    }

    /// Parks `count` tail physical segments of `region` into the dual-arena free pool across every
    /// rank of `groups` (here and on peers) completely off the worker step loop: shrinks retiring
    /// extent -> awaits GPU events and [`Extent`] lease condvar outside the cache lock -> executes
    /// one batched `park_range` -> updates `Place`.
    pub(crate) fn park_dual_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if count == 0 {
            return self.dual_pool_units(groups, region);
        }
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::ParkDualSegments {
                    groups: groups.to_vec(),
                    region,
                    count,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.park_dual_segments_here(background, groups, region, count),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (
                |here: &Option<(u32, u32, u32, u32)>| {
                    if here.is_some() {
                        self.unpark_dual_segments_here(background, groups, region, count)
                            .map(drop)
                    } else {
                        Ok(())
                    }
                },
                |peer| {
                    Ok(peer
                        .is_some()
                        .then(|| DataOperation::UnparkDualSegments {
                            groups: groups.to_vec(),
                            region,
                            count,
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    /// Exact rollback inverse of [`Self::park_dual_segments_here`]: maps the `count` just-parked
    /// tail handles back into `region`'s subregion in exact pre-park order without owner-first
    /// reselection, preserving bit-for-bit `DualPool` handle ownership and `peer_borrowed`.
    pub(super) fn unpark_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |background, rank| {
            let unparked = run_two_phase_dual_vmm(
                &rank.cache,
                |guard| {
                    let Some(Some(subregion)) = guard.arena_subregion(region) else {
                        return Ok(None);
                    };
                    if guard.dual_pool_units().is_none() {
                        return Ok(None);
                    }
                    guard.prepare_unpark(subregion, count)
                },
                |(storage, _, _, output)| {
                    platform::reclaim::relaxed(|| {
                        storage.apply_dual_map_free(background, output, &rank.stream)
                    })?;
                    Ok(())
                },
                |guard, (_, target, indices, _)| {
                    let n = guard.commit_unpark(target, &indices)?;
                    publish(rank.gauge.as_deref(), guard);
                    crate::profiling::storage_remapped();
                    Ok(n)
                },
                |_guard, _error| {},
            )?;
            let pool = {
                let guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() {
                    return Ok(None);
                }
                guard.dual_pool_units()
            };
            if unparked.is_some() {
                place_units(&rank.client, &rank.cache)?;
            }
            Ok(pool)
        })
    }

    fn park_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        count: u32,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |background, rank| {
            {
                let mut guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() || guard.dual_pool_units().is_none() {
                    return Ok(None);
                }
                guard.begin_park_segments(region, count)?;
            }
            finish_dual_retire(
                background,
                rank,
                &format!("parking {count} segments of region {region}"),
            )
        })
    }

    /// Phase 1 of page relocation (`DualPoolInput::Relocate`): parks every borrowed handle
    /// currently mapped in `region` and maps each relocating own handle a second time at its
    /// paired hole across every rank of `groups` (here and on peers).
    pub(crate) fn relocate_dual_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if self.mesh.is_empty() {
            return self.relocate_dual_segments_here(background, groups, region);
        }
        let spans = self.spans_hosts(groups);
        let undo = |after: &Option<(u32, u32, u32, u32)>| -> Result<()> {
            match after {
                Some(_) if spans => Err(no_inverse("a dual-arena page relocation")),
                _ => Ok(()),
            }
        };
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::RelocateDualSegments {
                    groups: groups.to_vec(),
                    region,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.relocate_dual_segments_here(background, groups, region),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (|here| undo(here), |peer| undo(peer).map(|()| Vec::new())),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    fn relocate_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |background, rank| {
            let relocated = run_two_phase_dual_vmm(
                &rank.cache,
                |guard| {
                    if guard.arena_subregion(region).is_none() || guard.dual_pool_units().is_none()
                    {
                        return Ok(None);
                    }
                    Ok(Some(guard.prepare_relocate(region)?))
                },
                |(storage, _, output)| {
                    let device = storage.device().ok_or(Error::State(
                        "dual-arena relocate storage holds no CUDA device",
                    ))?;
                    let fence = platform::StreamFence::fence_device(background, device)?;
                    platform::reclaim::relaxed(|| {
                        storage.apply_dual_retire_output(background, output, &fence, &rank.stream)
                    })?;
                    Ok(())
                },
                |guard, (_, subregion, output)| {
                    let has_aliases = guard.commit_relocate(subregion, &output)?;
                    publish(rank.gauge.as_deref(), guard);
                    crate::profiling::storage_remapped();
                    Ok(has_aliases)
                },
                |_guard, _error| {},
            )?;
            let pool = {
                let guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() {
                    return Ok(None);
                }
                guard.dual_pool_units()
            };
            if relocated.is_some() {
                place_units(&rank.client, &rank.cache)?;
            }
            Ok(pool)
        })
    }

    /// Phase 3 of page relocation: shrinks the relocating subregion's extent to `L'` (after phase 2
    /// drained all pages above `L'`), awaits non-blocking lease drain (`Extent::is_returned`), and
    /// unmaps the old alias VA slots (`DualPoolOutput::Unaliased`) across every rank of `groups`.
    pub(crate) fn finish_relocate_dual_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if self.mesh.is_empty() {
            return self.finish_relocate_dual_segments_here(background, groups, region);
        }
        let spans = self.spans_hosts(groups);
        let undo = |after: &Option<(u32, u32, u32, u32)>| -> Result<()> {
            match after {
                Some(_) if spans => Err(no_inverse("a dual-arena unalias")),
                _ => Ok(()),
            }
        };
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::FinishRelocateDualSegments {
                    groups: groups.to_vec(),
                    region,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.finish_relocate_dual_segments_here(background, groups, region),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (|here| undo(here), |peer| undo(peer).map(|()| Vec::new())),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    fn finish_relocate_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |background, rank| {
            {
                let mut guard = lock(&rank.cache);
                if guard.arena_subregion(region).is_none() || guard.dual_pool_units().is_none() {
                    return Ok(None);
                }
                guard.shrink_relocate_extent()?;
            }
            finish_dual_retire(
                background,
                rank,
                &format!("unaliasing relocated segments of region {region}"),
            )
        })
    }

    /// Atomically transfers ownership of all peer-owned handles mapped inside `region` to
    /// `region`'s subregion across every rank of `groups` (here and on peers) via
    /// [`hlse_core::DualPoolInput::Rehome`], driving `peer_borrowed(peer)` to `0` without moving
    /// any slot or VMM mapping.
    ///
    /// The dual pool has no inverse of a rehome, so a rehome that succeeds on some hosts and
    /// fails on another cannot be undone: the failure is then fatal ([`Error::is_partial_unmap`]).
    /// The pool accepts or refuses a rehome from the state the hosts agree on, so such a split
    /// comes only from a host that cannot be reached.
    pub(crate) fn rehome_dual_segments(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        if self.mesh.is_empty() {
            return self.rehome_dual_segments_here(background, groups, region);
        }

        let spans = self.spans_hosts(groups);
        let undo = |after: &Option<(u32, u32, u32, u32)>| -> Result<()> {
            match after {
                Some(_) if spans => Err(no_inverse("a dual-arena rehome")),
                _ => Ok(()),
            }
        };
        let (here, peers) = self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::RehomeDualSegments {
                    groups: groups.to_vec(),
                    region,
                },
                |reply| match reply {
                    OperatedReply::DualPool(pool) => Ok(pool),
                    other => Err(other),
                },
            ),
            || self.rehome_dual_segments_here(background, groups, region),
            |here, peers| mesh::agree_on("dual-arena pool state", *here, peers.to_vec()).map(drop),
            (|here| undo(here), |peer| undo(peer).map(|()| Vec::new())),
        )?;
        mesh::agree_on("dual-arena pool state", here, peers)
    }

    fn rehome_dual_segments_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
    ) -> Result<Option<(u32, u32, u32, u32)>> {
        let selected = self.select_dual_ranks(groups)?;
        self.run_dual_pool_op(background, groups, region, selected, |_, rank| {
            let mut guard = lock(&rank.cache);
            if guard.arena_subregion(region).is_none() || guard.dual_pool_units().is_none() {
                return Ok(None);
            }
            let _ = guard.rehome_dual(region)?;
            Ok(guard.dual_pool_units())
        })
    }

    /// Updates the scheduler-observed live `MutableArena` (`kv_rw`) segment demand floor across
    /// every rank of `groups` (here and on peers) so demand-driven `epoch::grow` allocates
    /// directly into `kv_rw` before filling `kv_ro`.
    ///
    /// The floor holds on every host or on none: when a host cannot be told it, the hosts that
    /// were told return to the floor this process's ranks held before.
    pub(crate) fn set_dual_rw_demand(
        &self,
        groups: &[GroupId],
        region: u8,
        demand_segments: u32,
    ) -> Result<()> {
        if self.mesh.is_empty() {
            return self.set_dual_rw_demand_here(groups, region, demand_segments);
        }

        // `None` when one host holds every rank, which needs no undo; `Some(None)` when this
        // process holds no rank to read the floor from.
        let before = self
            .spans_hosts(groups)
            .then(|| self.dual_view_here(groups, region).map(|view| view.demand));
        let previous = || -> Result<Option<u32>> {
            match before {
                None => Ok(None),
                Some(None) => Err(no_inverse("a dual-arena demand floor")),
                Some(Some(previous)) => Ok(Some(previous)),
            }
        };
        self.mesh.run_with_undo(
            Some(groups),
            (
                || DataOperation::SetDualRwDemand {
                    groups: groups.to_vec(),
                    region,
                    demand_segments,
                },
                |reply| match reply {
                    OperatedReply::Unit => Ok(()),
                    other => Err(other),
                },
            ),
            || self.set_dual_rw_demand_here(groups, region, demand_segments),
            |_, _| Ok(()),
            (
                |_| match previous()? {
                    Some(previous) => self.set_dual_rw_demand_here(groups, region, previous),
                    None => Ok(()),
                },
                |_| {
                    Ok(previous()?
                        .map(|previous| DataOperation::SetDualRwDemand {
                            groups: groups.to_vec(),
                            region,
                            demand_segments: previous,
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        Ok(())
    }

    fn set_dual_rw_demand_here(
        &self,
        groups: &[GroupId],
        region: u8,
        demand_segments: u32,
    ) -> Result<()> {
        for rank in &self.ranks {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let mut guard = lock(cache);
            if guard.arena_subregion(region).is_some() {
                guard.set_dual_rw_demand(demand_segments);
            }
        }
        Ok(())
    }

    /// Maps the lowest unmapped step-page chunks (`column = 1`) that fit in the live GPU room
    /// across every local and peer rank, off the worker threads: the capacity a serving epoch
    /// grows into once memory frees. Returns the total number of chunks newly mapped.
    pub(crate) fn grow_step_pages(&self, background: &Background) -> Result<u32> {
        self.grow_step_pages_bounded(background, None)
    }

    /// Like [`Self::grow_step_pages`], bounding each local and peer rank to at most `max_chunks`
    /// newly mapped leading chunks when `Some` so incremental live grow rounds ramp step pages
    /// symmetrically across hosts alongside `round` instead of flooding peer ranks with all
    /// remaining chunks during the post-promotion switch window.
    pub(crate) fn grow_step_pages_bounded(
        &self,
        background: &Background,
        max_chunks: Option<usize>,
    ) -> Result<u32> {
        let peer_limit = max_chunks.map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let responses = self.ask_peers(None, || DataOperation::GrowStepPages {
            max_chunks: peer_limit,
        })?;
        let here = self.grow_step_pages_here_bounded(background, max_chunks);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::Count(mapped) => Ok(mapped),
            other => Err(other),
        });
        let (here, peers) = both(here, peers)?;
        Ok(peers.into_iter().fold(here, |acc, n| acc.saturating_add(n)))
    }

    /// Bounded local implementation of [`Self::grow_step_pages`]: queries each device's room
    /// outside all cache mutexes (once per device), picks up to `max_chunks` lowest unmapped
    /// chunks that fit in it, and maps them in parallel off the worker threads without blocking on
    /// chunks currently being mapped by an in-flight `map_step_chunks` job.
    pub(super) fn grow_step_pages_here_bounded(
        &self,
        background: &Background,
        max_chunks: Option<usize>,
    ) -> Result<u32> {
        if max_chunks == Some(0) {
            return Ok(0);
        }
        let mut rooms_by_device: BTreeMap<DeviceId, Room> = BTreeMap::new();
        let mut tasks = Vec::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some(handle) = lock(cache).step_grow_handle() else {
                continue;
            };
            let mut unmapped: Vec<usize> = (0..handle.total_chunks())
                .filter(|&chunk| !handle.is_mapped(chunk))
                .collect();
            if let Some(limit) = max_chunks {
                unmapped.truncate(limit);
            }
            if unmapped.is_empty() {
                continue;
            }
            // Refuse ranks whose worker already closed, matching `create_of`.
            let _worker = rank.worker()?;
            let room = match rooms_by_device.get(&rank.device) {
                Some(&room) => room,
                None => {
                    let room = cache_room(rank)?;
                    rooms_by_device.insert(rank.device, room);
                    room
                }
            };
            let (chunks, planned) = fitting_step_chunks(&unmapped, handle.chunk_lengths(), room);
            if chunks.is_empty() {
                continue;
            }
            if let Some(entry) = rooms_by_device.get_mut(&rank.device) {
                entry.quota = entry.quota.saturating_sub(planned);
                entry.free = entry.free.saturating_sub(planned);
            }
            tasks.push((index, handle, chunks));
        }
        self.map_step_tasks_with_quota(background, tasks, true, true)
            .map(|(mapped, _)| mapped)
    }

    /// Maps step-page chunks `chunks` of the ranks of `groups`, here and on every peer, off the
    /// worker threads. Each chunk a rank lacks is an exact private reservation of its bytes,
    /// which the Storage Server answers as any demand of the epoch: from the free quota or,
    /// during an update, from what the leaving epoch releases; it waits for that answer. Called
    /// from a background thread only.
    ///
    /// # Errors
    ///
    /// A refusal of a reservation, a driver failure, or a peer that does not respond.
    pub(crate) fn map_step_chunks(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunks: &[u32],
    ) -> Result<()> {
        let responses = self.ask_peers(Some(groups), || DataOperation::MapStepChunks {
            groups: groups.to_vec(),
            chunks: chunks.to_vec(),
        })?;
        let here = self.map_step_chunks_here(background, groups, chunks);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::Unit => Ok(()),
            other => Err(other),
        });
        both(here, peers).map(|_| ())
    }

    /// Local ranks' side of [`Self::map_step_chunks`].
    pub(crate) fn map_step_chunks_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunks: &[u32],
    ) -> Result<()> {
        let chunks: Vec<usize> = chunks.iter().map(|&chunk| chunk as usize).collect();
        let mut tasks = Vec::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some(handle) = lock(cache).step_grow_handle() else {
                continue;
            };
            let _worker = rank.worker()?;
            tasks.push((index, handle, chunks.clone()));
        }
        self.map_step_tasks(background, tasks, false).map(|_| ())
    }

    /// Reports every local GPU of `groups` whose live unreclaimed room (`cache_room`) does not
    /// currently hold unmapped step-page chunk `chunk`, mapped to the total chunk bytes required
    /// on that GPU. An empty map means every local rank of `groups` either already maps `chunk` or
    /// fits it in live unreclaimed quota and free device memory without entering Storage Server
    /// reclaim.
    pub(crate) fn step_chunk_shortfalls_here(
        &self,
        groups: &[GroupId],
        chunk: u32,
    ) -> Result<BTreeMap<[u8; 16], u64>> {
        let chunk_idx = chunk as usize;
        let mut needed_by_device: BTreeMap<DeviceId, ([u8; 16], Room, u64)> = BTreeMap::new();
        for rank in &self.ranks {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some(handle) = lock(cache).step_grow_handle() else {
                continue;
            };
            if chunk_idx >= handle.total_chunks() || handle.is_mapped(chunk_idx) {
                continue;
            }
            let _worker = rank.worker()?;
            let length = handle.chunk_lengths()[chunk_idx];
            match needed_by_device.entry(rank.device) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    entry.get_mut().2 = entry.get().2.saturating_add(length);
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let gpu = rank.device_uuid()?;
                    let room = cache_room(rank)?;
                    entry.insert((gpu, room, length));
                }
            }
        }
        let mut shortfalls = BTreeMap::new();
        for (gpu, room, needed) in needed_by_device.into_values() {
            if room.shortfall(needed) > 0 {
                shortfalls
                    .entry(gpu)
                    .and_modify(|existing: &mut u64| *existing = existing.saturating_add(needed))
                    .or_insert(needed);
            }
        }
        Ok(shortfalls)
    }

    /// Reports every local and peer GPU of `groups` whose live unreclaimed room (`cache_room`)
    /// does not currently hold unmapped step-page chunk `chunk`, mapped to the total chunk bytes
    /// required on that GPU.
    pub(crate) fn step_chunk_shortfalls(
        &self,
        groups: &[GroupId],
        chunk: u32,
    ) -> Result<BTreeMap<[u8; 16], u64>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::StepChunkShortfalls {
            groups: groups.to_vec(),
            chunk,
        })?;
        let here = self.step_chunk_shortfalls_here(groups, chunk);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::Room(room) => Ok(room),
            other => Err(other),
        });
        let (mut shortfalls, peers) = both(here, peers)?;
        for peer_shortfalls in peers {
            for (gpu, needed) in peer_shortfalls {
                shortfalls
                    .entry(gpu)
                    .and_modify(|existing| *existing = existing.saturating_add(needed))
                    .or_insert(needed);
            }
        }
        Ok(shortfalls)
    }

    /// Asks peer hosts of `groups` to voluntarily trim strictly-unheld predecessor KV tail
    /// segments covering `needed_by_gpu` (used when multi-host predecessors such as 2-host `DP8`
    /// host independent serving engines on peer nodes).
    fn trim_peer_predecessors_idle_tail(
        &self,
        groups: &[GroupId],
        needed_by_gpu: &BTreeMap<[u8; 16], u64>,
    ) -> Result<crate::process::control::host::IdleTrimResult> {
        use crate::process::control::host::IdleTrimResult;

        if self.mesh.is_empty() || needed_by_gpu.is_empty() {
            return Ok(IdleTrimResult::default());
        }
        let responses =
            self.ask_peers(Some(groups), || DataOperation::TrimPredecessorIdleTail {
                needed_by_gpu: needed_by_gpu.clone(),
            })?;
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::IdleTrim {
                freed_bytes,
                already_satisfied,
            } => Ok(IdleTrimResult {
                freed_bytes,
                already_satisfied,
            }),
            other => Err(other),
        })?;
        let mut total_freed = 0u64;
        let mut any_satisfied = false;
        for outcome in peers {
            total_freed = total_freed.saturating_add(outcome.freed_bytes);
            any_satisfied |= outcome.already_satisfied;
        }
        Ok(IdleTrimResult {
            freed_bytes: total_freed,
            already_satisfied: any_satisfied,
        })
    }

    /// Non-disruptive pre-mapping of the exact leading step-page chunks `chunks` for `groups`,
    /// here and on every peer, off the worker threads before parking (`ready_promotion`).
    ///
    /// Before mapping each chunk, verifies that EVERY local and peer rank of `groups` fits the
    /// chunk in its live unreclaimed `cache_room` (`step_chunk_shortfalls`). When any GPU has a
    /// shortfall, invokes `try_make_room` once locally (and, if shortfalls remain on peer hosts,
    /// `DataOperation::TrimPredecessorIdleTail` on peers of `groups`) so in-process serving
    /// predecessors on every host can voluntarily release strictly-unheld
    /// (`past_running == 0 && past_unowned == 0`) KV tail segments, then re-checks
    /// `step_chunk_shortfalls`. If any rank still lacks room, stops cleanly without ever calling
    /// `handle.map` — guaranteeing zero Storage Server `ReclaimQueue` / `HandoverBook` /
    /// `Event::Hand` disruption to a serving predecessor before `Promote` and zero asymmetric
    /// partial-rank mappings.
    pub(crate) fn premap_step_chunks_if_room(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunks: &[u32],
        mut try_make_room: impl FnMut(
            &BTreeMap<[u8; 16], u64>,
        )
            -> anyhow::Result<crate::process::control::host::IdleTrimResult>,
    ) -> Result<u32> {
        let mut total_mapped = 0u32;
        for &chunk in chunks {
            let mut shortfalls = self.step_chunk_shortfalls(groups, chunk)?;
            if !shortfalls.is_empty() {
                let trim = match try_make_room(&shortfalls) {
                    Ok(outcome) => outcome,
                    Err(error) if crate::error::has_partial_unmap(&error) => {
                        return Err(Error::Fatal(format!("{error:#}")));
                    }
                    Err(error) => {
                        tracing::warn!(
                            ?groups,
                            chunk,
                            error = %format!("{error:#}"),
                            "voluntary predecessor idle-tail trim did not complete; deferring \
                             step-chunk pre-mapping"
                        );
                        crate::process::control::host::IdleTrimResult::default()
                    }
                };
                if trim.freed_bytes > 0 || trim.already_satisfied {
                    shortfalls = self.step_chunk_shortfalls(groups, chunk)?;
                }
                if !shortfalls.is_empty() && !self.mesh.is_empty() {
                    let peer_trim = match self.trim_peer_predecessors_idle_tail(groups, &shortfalls)
                    {
                        Ok(outcome) => outcome,
                        Err(error) if error.is_partial_unmap() => return Err(error),
                        Err(error) => {
                            tracing::warn!(
                                ?groups,
                                chunk,
                                error = %error,
                                "peer voluntary predecessor idle-tail trim did not complete; \
                                 deferring step-chunk pre-mapping"
                            );
                            crate::process::control::host::IdleTrimResult::default()
                        }
                    };
                    if peer_trim.freed_bytes > 0 || peer_trim.already_satisfied {
                        shortfalls = self.step_chunk_shortfalls(groups, chunk)?;
                    }
                }
                if !shortfalls.is_empty() {
                    let max_needed_bytes = shortfalls.values().copied().max().unwrap_or(0);
                    tracing::info!(
                        ?groups,
                        chunk,
                        shortfall_gpus = shortfalls.len(),
                        max_needed_bytes,
                        "deferring pre-mapping of leading step-page chunk because unreclaimed \
                         GPU room does not hold it yet"
                    );
                    break;
                }
            }

            let responses =
                self.ask_peers(Some(groups), || DataOperation::PreMapStepChunkIfRoom {
                    groups: groups.to_vec(),
                    chunk,
                })?;
            let here = self.premap_step_chunk_here_if_room(background, groups, chunk);
            let peers = collect_replies(responses, |reply| match reply {
                OperatedReply::Count(mapped) => Ok(mapped),
                other => Err(other),
            });
            let here_quota = match here {
                Ok(mapped) => {
                    total_mapped = total_mapped.saturating_add(mapped);
                    false
                }
                Err(error) if error.is_quota() => {
                    tracing::info!(
                        ?groups,
                        chunk,
                        error = %error,
                        "deferring pre-mapping of leading step-page chunk locally after live \
                         room changed"
                    );
                    true
                }
                Err(error) => return Err(error),
            };
            let peer_quota = match peers {
                Ok(counts) => {
                    for mapped in counts {
                        total_mapped = total_mapped.saturating_add(mapped);
                    }
                    false
                }
                Err(error) if error.is_quota() => {
                    tracing::info!(
                        ?groups,
                        chunk,
                        error = %error,
                        "deferring pre-mapping of leading step-page chunk on peer because live \
                         GPU room does not hold it yet"
                    );
                    true
                }
                Err(error) => return Err(error),
            };
            if here_quota || peer_quota {
                break;
            }
        }
        Ok(total_mapped)
    }

    /// Local ranks' side of [`Self::premap_step_chunks_if_room`] for one leading chunk: re-checks
    /// live unreclaimed `cache_room` across all local ranks of `groups` BEFORE calling
    /// `handle.map`, returning `Error::Quota` immediately without entering Storage Server reclaim
    /// if room tightened concurrently.
    pub(crate) fn premap_step_chunk_here_if_room(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunk: u32,
    ) -> Result<u32> {
        let shortfalls = self.step_chunk_shortfalls_here(groups, chunk)?;
        if !shortfalls.is_empty() {
            return Err(Error::Quota(format!(
                "unreclaimed GPU room does not hold step-page chunk {chunk} on {} device(s)",
                shortfalls.len()
            )));
        }
        let chunk_idx = chunk as usize;
        let mut tasks = Vec::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some(handle) = lock(cache).step_grow_handle() else {
                continue;
            };
            if chunk_idx >= handle.total_chunks() || handle.is_mapped(chunk_idx) {
                continue;
            }
            let _worker = rank.worker()?;
            tasks.push((index, handle, vec![chunk_idx]));
        }
        let (mapped, hit_quota) = self.map_step_tasks_with_quota(background, tasks, true, false)?;
        if hit_quota {
            return Err(Error::Quota(format!(
                "step-page chunk {chunk} deferred on local quota during mapping"
            )));
        }
        Ok(mapped)
    }

    /// Maps the chunks of each `(rank index, handle, chunks)` task on a thread of its own. With
    /// `best_effort`, a rank whose quota runs out keeps the chunks it mapped and reports them;
    /// otherwise the refusal is the error.
    fn map_step_tasks(
        &self,
        background: &Background,
        tasks: Vec<(usize, crate::storage::pool::StepGrowHandle, Vec<usize>)>,
        best_effort: bool,
    ) -> Result<u32> {
        self.map_step_tasks_with_quota(background, tasks, best_effort, false)
            .map(|(mapped, _)| mapped)
    }

    /// Like [`Self::map_step_tasks`], also reporting whether any rank hit a best-effort quota
    /// deferral. When `skip_contended` is `true` (background `grow_step_pages`), skips any chunk
    /// whose per-chunk mutex is already held by an in-flight `map_step_chunks` call.
    fn map_step_tasks_with_quota(
        &self,
        background: &Background,
        tasks: Vec<(usize, crate::storage::pool::StepGrowHandle, Vec<usize>)>,
        best_effort: bool,
        skip_contended: bool,
    ) -> Result<(u32, bool)> {
        if tasks.is_empty() {
            return Ok((0, false));
        }
        let mut total_mapped = 0u32;
        let mut hit_quota = false;
        let mut failure = None;
        let slot_ctx = crate::process::control::host::EpochContext::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = tasks
                .into_iter()
                .map(|(index, handle, chunks)| {
                    let rank = &self.ranks[index];
                    let cache = rank.cache.as_ref().map(Arc::clone);
                    let stream = rank.stream.clone();
                    let gauge = self.kv_gauge(index);
                    let slot_ctx = slot_ctx.clone();
                    let rank_id = rank.rank;
                    background.spawn_in(scope, move |background| -> Result<(u32, bool)> {
                        let _ctx = slot_ctx.enter();
                        let mut mapped = 0u32;
                        let mut rank_quota = false;
                        for chunk in chunks {
                            let done = platform::reclaim::relaxed(|| {
                                if skip_contended {
                                    handle.map_try_skip(background, &[chunk], Some(&stream))
                                } else {
                                    handle.map(background, &[chunk], Some(&stream))
                                }
                            });
                            match done {
                                Ok(count) => mapped += count as u32,
                                Err(error) if best_effort && error.is_quota() => {
                                    tracing::info!(
                                        rank = rank_id,
                                        chunk,
                                        error = %error,
                                        "deferring the step-page chunks the GPU quota does not \
                                         hold yet"
                                    );
                                    rank_quota = true;
                                    break;
                                }
                                Err(error) => return Err(error),
                            }
                        }
                        if mapped > 0
                            && let Some(cache) = &cache
                        {
                            publish(gauge.as_deref(), &lock(cache));
                        }
                        Ok((mapped, rank_quota))
                    })
                })
                .collect();
            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant(
                        "a step-page mapping thread panicked".into(),
                    ))
                });
                match ended {
                    Ok((n, rank_quota)) => {
                        total_mapped = total_mapped.saturating_add(n);
                        hit_quota |= rank_quota;
                    }
                    Err(error) => crate::error::merge_error(&mut failure, error),
                }
            }
        });
        match failure {
            Some(error) => Err(error),
            None => Ok((total_mapped, hit_quota)),
        }
    }

    /// Unmaps and releases step-page chunks `chunks` of the ranks of `groups`, here and on every
    /// peer, off the worker threads: the chunks no request of the epoch holds a slot row in any
    /// more. Returns the devices whose memory the release freed, by process, and the most bytes
    /// it freed on one device. Called from a background thread only.
    ///
    /// # Errors
    ///
    /// A driver failure, a cancelled epoch, or a peer that does not respond.
    pub(crate) fn release_step_chunks(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunks: &[u32],
    ) -> Result<(Released, u64)> {
        let responses = self.ask_peers(Some(groups), || DataOperation::ReleaseStepChunks {
            groups: groups.to_vec(),
            chunks: chunks.to_vec(),
        })?;
        let peers: Vec<u32> = responses.iter().map(|(rank, _)| *rank).collect();
        let here = self.release_step_chunks_here(background, groups, chunks);
        let theirs = collect_replies(responses, |reply| match reply {
            OperatedReply::StepReleased { devices, bytes } => Ok((devices, bytes)),
            other => Err(other),
        });
        let ((here_devices, here_bytes), theirs) = both(here, theirs)?;
        let mut released = Vec::new();
        let mut max_bytes = here_bytes;
        if !here_devices.is_empty() {
            released.push((None, here_devices));
        }
        for (peer, (devices, bytes)) in peers.into_iter().zip(theirs) {
            max_bytes = max_bytes.max(bytes);
            if !devices.is_empty() {
                released.push((Some(peer), devices));
            }
        }
        Ok((released, max_bytes))
    }

    /// Local ranks' side of [`Self::release_step_chunks`]: releases the chunks on each rank of
    /// `groups` in parallel off the worker threads, each waiting for the launches its rank issued
    /// before the release, then settles the process storage so the Storage Server's quota holds
    /// the freed bytes at once. Returns the devices it freed memory on and the most bytes it freed
    /// on one of them.
    pub(crate) fn release_step_chunks_here(
        &self,
        background: &Background,
        groups: &[GroupId],
        chunks: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        let chunks: Vec<usize> = chunks.iter().map(|&chunk| chunk as usize).collect();
        let mut tasks = Vec::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some(handle) = lock(cache).step_grow_handle() else {
                continue;
            };
            tasks.push((index, handle));
        }
        if tasks.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let mut by_device: BTreeMap<u32, u64> = BTreeMap::new();
        let mut failure = None;
        let slot_ctx = crate::process::control::host::EpochContext::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = tasks
                .into_iter()
                .map(|(index, handle)| {
                    let rank = &self.ranks[index];
                    let device = rank.device;
                    let cache = rank.cache.as_ref().map(Arc::clone);
                    let gauge = self.kv_gauge(index);
                    let slot_ctx = slot_ctx.clone();
                    let chunks = chunks.clone();
                    background.spawn_scoped(
                        std::thread::Builder::new(),
                        scope,
                        move |background| -> Result<(u32, u64)> {
                            let _ctx = slot_ctx.enter();
                            let (released, bytes) =
                                platform::reclaim::relaxed(|| handle.release(background, &chunks))?;
                            if released > 0 {
                                if let Some(cache) = &cache {
                                    publish(gauge.as_deref(), &lock(cache));
                                }
                                crate::profiling::storage_remapped();
                            }
                            Ok((device.0 as u32, bytes))
                        },
                    )
                })
                .collect();
            for handle in handles {
                let ended = match handle {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Error::Invariant(
                            "a step-page release thread panicked".into(),
                        ))
                    }),
                    Err(error) => Err(Error::transport_source(
                        "starting a step-page release thread",
                        error,
                    )),
                };
                match ended {
                    Ok((device, bytes)) if bytes > 0 => {
                        *by_device.entry(device).or_insert(0) += bytes;
                    }
                    Ok(_) => {}
                    Err(error) => crate::error::merge_error(&mut failure, error),
                }
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
        if by_device.is_empty() {
            return Ok((Vec::new(), 0));
        }

        // Flush any deferred reclaim entries and settle exact `Item::Process` alongside the
        // synchronous `Item::Private` drop so Storage Server quota reflects all freed bytes now.
        let _ = platform::reclaim::flush(background);
        if let Err(error) = self.ledger.settle_process(background, &self.ranks) {
            tracing::warn!(
                error = %format!("{error:#}"),
                "settling exact process storage after releasing step-page chunks failed"
            );
        }
        let devices: Vec<u32> = by_device.keys().copied().collect();
        let max_bytes = by_device.values().copied().max().unwrap_or(0);
        Ok((devices, max_bytes))
    }

    /// The step-page chunks every local rank of `groups` maps (unchunked when none of those ranks
    /// chunks its step pages).
    pub(crate) fn step_chunks_here(&self, groups: &[GroupId]) -> StepChunks {
        self.ranks
            .iter()
            .filter(|rank| rank.of(groups))
            .filter_map(|rank| rank.cache.as_ref())
            .map(|cache| lock(cache).step_chunks())
            .fold(None, |met: Option<StepChunks>, chunks| {
                Some(match met {
                    Some(met) => met.meet(&chunks),
                    None => chunks,
                })
            })
            .unwrap_or_else(StepChunks::unchunked)
    }

    /// The step-page chunks every local and peer rank of `groups` maps.
    ///
    /// # Errors
    ///
    /// When a peer holding a rank of `groups` fails to respond.
    pub(crate) fn step_chunks(&self, groups: &[GroupId]) -> Result<StepChunks> {
        let responses = self.ask_peers(Some(groups), || DataOperation::StepChunks {
            groups: groups.to_vec(),
        })?;
        let local = self.step_chunks_here(groups);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::StepChunks(chunks) => Ok(chunks),
            other => Err(other),
        })?;
        Ok(peers
            .into_iter()
            .fold(local, |met, chunks| met.meet(&chunks)))
    }

    /// The step-page chunk lengths of the first local rank of `groups` on GPU `gpu`, in chunk
    /// order (empty when it keeps no chunked step pages): the exact bytes a chunk frees there.
    pub(crate) fn step_chunk_lengths(&self, groups: &[GroupId], gpu: [u8; 16]) -> Vec<u64> {
        self.ranks
            .iter()
            .filter(|rank| rank.of(groups))
            .filter(|rank| rank.device_uuid().is_ok_and(|uuid| uuid == gpu))
            .filter_map(|rank| rank.cache.as_ref())
            .find_map(|cache| lock(cache).step_grow_handle())
            .map_or_else(Vec::new, |handle| handle.chunk_lengths().to_vec())
    }

    /// Returns the first local rank's [`crate::storage::pool::CacheLayout`], if any rank holds a
    /// KV cache (`None` on rankless CPU test harnesses).
    pub(crate) fn cache_layout(&self) -> Option<Arc<crate::storage::pool::CacheLayout>> {
        self.ranks
            .iter()
            .filter_map(|rank| rank.cache.as_ref())
            .next()
            .map(|cache| Arc::clone(lock(cache).layout()))
    }

    /// Maps temporary switch-time host region parts (`(class, region_name, part_bytes,
    /// region_number)`) on every local rank, relays `attachments` + `entries` to peers, and
    /// registers every peer's temporary host `Place` at `head` (`PlaceRemote`) so switch-time host
    /// offload works identically across single-host and multi-host deployments.
    ///
    /// On partial failure (local rank error, peer error, or `place_remote` error), only
    /// `rollback_names` (regions newly attached in this wave) are detached from local ranks and
    /// peers so previously live regions grown in the same wave stay intact.
    pub(crate) fn attach_temporary_host_parts(
        &self,
        background: &Background,
        head: &StorageClient,
        attachments: &[storage::runtime::HostAttachment],
        entries: &[(u8, String, u64, u8)],
        rollback_names: &[String],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let rollback: Vec<String> = rollback_names.to_vec();
        let (_, peer_places) = self.mesh.run_with_undo(
            None,
            (
                || DataOperation::AttachHost {
                    attachments: attachments.to_vec(),
                    entries: entries.to_vec(),
                    rollback_names: rollback.clone(),
                },
                |reply| match reply {
                    OperatedReply::Places(places) => Ok(places),
                    other => Err(other),
                },
            ),
            || self.attach_temporary_host_parts_here(background, attachments, entries, &rollback),
            |_, _| Ok(()),
            (
                |_| {
                    if !rollback.is_empty() {
                        self.detach_temporary_host_parts_here(&rollback);
                    }
                    Ok(())
                },
                |_| {
                    Ok((!rollback.is_empty())
                        .then(|| DataOperation::DetachHost {
                            names: rollback.clone(),
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        for (endpoint, place) in peer_places.into_iter().flatten() {
            if let Err(error) = head.place_remote(
                &place.region,
                &place.memory,
                place.part,
                (&endpoint, place.layout),
                &place.runs,
            ) {
                if !rollback.is_empty() {
                    self.detach_temporary_host_parts(&rollback);
                }
                return Err(Error::Invariant(format!(
                    "stating where a peer's rank keeps its temporary host part of region {}: \
                     {error:#}",
                    place.region
                )));
            }
        }
        Ok(())
    }

    /// Local ranks' side of [`Self::attach_temporary_host_parts`]. Maps and CUDA-registers
    /// temporary switch-time host parts in parallel strictly outside `Mutex<KvStorage>`, installs
    /// them into each rank's [`HostCache`] and [`CacheRegions::host`], registers the new host
    /// region numbers and copy part bits on each rank's [`PageTable`] via
    /// [`Worker::attach_host_regions`], advertises local head parts to Storage Server, and returns
    /// deduplicated `(endpoint, Place)` records for peer ranks so the scheduler node states them
    /// via `PlaceRemote`.
    /// Registers, in this process's mapped parts of the host region `region` of `deployment`, the
    /// segments of units `0..units`: what a grow of the region to `units` makes active, so the
    /// step path's host page leases land in registered segments only
    /// ([`crate::storage::pool::host_pages::HostParts::register_ahead`]). Called before the
    /// Storage Server is asked to grow the region. Returns how many mapped parts it registered in;
    /// a region of no mapped part registers nothing.
    ///
    /// # Errors
    ///
    /// When the driver refuses a registration.
    pub(crate) fn register_host_ahead(
        &self,
        background: &Background,
        deployment: Option<&str>,
        region: &str,
        units: u32,
    ) -> Result<usize> {
        self.switch_host_parts
            .register_ahead(background, deployment, region, units)
    }

    pub(crate) fn attach_temporary_host_parts_here(
        &self,
        background: &Background,
        attachments: &[storage::runtime::HostAttachment],
        entries: &[(u8, String, u64, u8)],
        rollback_names: &[String],
    ) -> Result<Vec<(String, Place)>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut selected = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let Some(cache) = rank.cache.as_ref().map(Arc::clone) else {
                continue;
            };
            let worker = rank.worker.upgrade();
            let client = Arc::clone(&rank.client);
            let host = rank.host.clone();
            let (info, placement, all_installed) = {
                let guard = lock(&cache);
                let info = guard.temporary_host_attach_info();
                let placement = guard.primary_placement();
                let all_installed = info.is_some_and(|(_, _, needs_stream)| !needs_stream)
                    && entries.iter().all(|&(_, _, _, region_number)| {
                        guard.has_temporary_host_region(region_number)
                    });
                (info, placement, all_installed)
            };
            if let Some((device, part, needs_stream)) = info {
                selected.push((
                    device,
                    client,
                    cache,
                    worker,
                    host,
                    part,
                    placement,
                    needs_stream,
                    all_installed,
                ));
            }
        }
        if selected.is_empty() {
            return Ok(Vec::new());
        }

        let host_parts = self.switch_host_parts.as_ref();
        let map_entries: Vec<(u8, String, u64, u8, Option<u32>)> = entries
            .iter()
            .map(|(class, name, part_bytes, region_number)| {
                let active_units = attachments
                    .iter()
                    .find(|attach| attach.region.name == *name)
                    .map(|attach| attach.region.units);
                (
                    *class,
                    name.clone(),
                    *part_bytes,
                    *region_number,
                    active_units,
                )
            })
            .collect();
        let epoch_ctx = crate::process::control::host::EpochContext::current();
        let results: Vec<Result<Vec<(String, Place)>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = selected
                .into_iter()
                .map(
                    |(
                        device,
                        client,
                        cache,
                        worker,
                        host,
                        part,
                        placement,
                        needs_stream,
                        all_installed,
                    )| {
                        let epoch_ctx = epoch_ctx.clone();
                        let map_entries = &map_entries;
                        background.spawn_in(
                            scope,
                            move |background| -> Result<Vec<(String, Place)>> {
                                let _ctx = epoch_ctx.enter();
                                // Always resolve through the process-wide `HostParts` registry so
                                // already-installed regions growing `active_units` incrementally
                                // register only newly active segments outside `Mutex<KvStorage>`,
                                // while co-resident epochs reuse live portable registrations in O(1).
                                let mapped = crate::storage::pool::host::HostCache::map_temporary(
                                    background,
                                    (host_parts, &client),
                                    device,
                                    map_entries,
                                    part,
                                )?;
                                if !all_installed {
                                    let host_stream = if needs_stream {
                                        Some(platform::Stream::with_least_priority(device)?)
                                    } else {
                                        None
                                    };
                                    lock(&cache).attach_temporary_host(host_stream, mapped)?;
                                    if let Some(worker) = worker {
                                        let (table_regions, table_parts) =
                                            compute_temporary_host_table_parts(
                                                worker.group(),
                                                &host,
                                                part,
                                                attachments,
                                                entries,
                                            );
                                        let sub = worker
                                            .attach_host_regions(table_regions, table_parts)?;
                                        match sub.wait() {
                                            crate::error::Status::Success(_) => {}
                                            crate::error::Status::Failed(fault) => {
                                                return Err(Error::Shared(fault));
                                            }
                                            crate::error::Status::Cancelled => {
                                                return Err(Error::State(
                                                    "the rank's worker closed before registering \
                                                 temporary host regions",
                                                ));
                                            }
                                        }
                                    }
                                    if let Some(placement) = placement.as_ref()
                                        && placement.remote.is_none()
                                    {
                                        for (_, name, _, _) in entries {
                                            client.place(name, &host, part, &[], None).map_err(
                                                |error| {
                                                    Error::transport_source(
                                                        "advertising temporary host part",
                                                        error,
                                                    )
                                                },
                                            )?;
                                        }
                                    }
                                }

                                let mut remote_places = Vec::new();
                                if let Some(endpoint) =
                                    placement.as_ref().and_then(|p| p.remote.as_ref())
                                {
                                    for (_, name, _, _) in entries {
                                        remote_places.push((
                                            endpoint.clone(),
                                            Place {
                                                region: name.clone(),
                                                memory: host.clone(),
                                                part,
                                                runs: Vec::new(),
                                                layout: None,
                                            },
                                        ));
                                    }
                                }
                                Ok(remote_places)
                            },
                        )
                    },
                )
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(Error::Invariant(
                            "temporary host-part attach worker thread panicked".into(),
                        ))
                    })
                })
                .collect()
        });
        let mut remote_places: Vec<(String, Place)> = Vec::new();
        let mut first_error = None;
        for result in results {
            match result {
                Ok(places) => {
                    for (endpoint, place) in places {
                        let duplicate = remote_places.iter().any(|(ep, held)| {
                            ep == &endpoint
                                && held.region == place.region
                                && held.memory == place.memory
                                && held.part == place.part
                        });
                        if !duplicate {
                            remote_places.push((endpoint, place));
                        }
                    }
                }
                Err(error) => {
                    crate::error::merge_error(&mut first_error, error);
                }
            }
        }
        if let Some(error) = first_error {
            // If any rank on this host failed, roll back newly attached regions from every
            // sibling rank that succeeded on this host before returning Err (leaving already-live
            // regions grown in the same wave untouched).
            if !rollback_names.is_empty() {
                self.detach_temporary_host_parts_here(rollback_names);
            }
            return Err(error);
        }
        Ok(remote_places)
    }

    /// Detaches only the temporary switch-time host regions named in `names` from every local rank
    /// and peer, removing them from each rank's [`PageTable`] and `self.switch_host_parts` so the
    /// last `Arc<HostPart>` unregisters and unmaps strictly outside `Mutex<KvStorage>` without
    /// disturbing any other live temporary host class.
    pub(crate) fn detach_temporary_host_parts(&self, names: &[String]) {
        if names.is_empty() {
            return;
        }
        let responses = self.ask_peers(None, || DataOperation::DetachHost {
            names: names.to_vec(),
        });
        self.detach_temporary_host_parts_here(names);
        if let Ok(responses) = responses
            && let Err(error) = expect_unit(responses)
        {
            tracing::warn!(
                %error,
                "detaching temporary switch-time host parts on peer failed"
            );
        }
    }

    /// Local ranks' side of [`Self::detach_temporary_host_parts`], detaching strictly `names`.
    pub(crate) fn detach_temporary_host_parts_here(&self, names: &[String]) {
        if names.is_empty() {
            return;
        }
        let mut evicted = Vec::new();
        let mut dropped_parts = Vec::new();
        let mut worker_subs = Vec::new();
        for rank in &self.ranks {
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let detached = lock(cache).detach_temporary_host(names);
            evicted.extend(detached.evicted);
            dropped_parts.extend(detached.dropped_parts);
            if !detached.regions.is_empty()
                && let Some(worker) = rank.worker.upgrade()
                && let Ok(sub) = worker.detach_host_regions(detached.regions)
            {
                worker_subs.push(sub);
            }
        }
        for sub in worker_subs {
            let _ = sub.wait();
        }
        // Drop this epoch's `Arc<HostPart>` handles first so the last epoch's strong count hits
        // zero (unregistering and unmapping cleanly outside `Mutex<KvStorage>`), then prune dead
        // weak slots without disturbing any sibling co-resident epoch that still shares a part.
        drop(dropped_parts);
        let deployment = self.ranks.first().map(|rank| rank.client.deployment());
        for (name, part) in evicted {
            self.switch_host_parts.prune(deployment, &name, part);
        }
        for name in names {
            self.switch_host_parts.prune_region(deployment, name);
        }
    }

    /// Returns parked free physical slabs held in this process's resident [`SlabPool`] on the
    /// local GPU matching `gpu` back to the CUDA driver (`cuMemRelease`) up to `target_bytes`
    /// (`u64::MAX` releases all free slabs on `gpu`), flushing deferred reclaim entries and
    /// settling `Item::Process` when bytes were freed.
    pub(crate) fn release_free_slabs_for_gpu(
        &self,
        background: &Background,
        gpu: [u8; 16],
        target_bytes: u64,
    ) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        let devices: Vec<DeviceId> = self
            .ranks
            .iter()
            .filter(|rank| rank.device_uuid().is_ok_and(|uuid| uuid == gpu))
            .map(|rank| rank.device)
            .collect();
        self.release_free_slabs_for_device_ids(background, &devices, target_bytes)
    }

    /// Returns parked free physical slabs held in this process's resident [`SlabPool`] across
    /// local CUDA ordinals `devices` up to `target_bytes` (`u64::MAX` releases all free slabs),
    /// flushing deferred reclaim entries and settling `Item::Process` when bytes were freed.
    pub(super) fn release_free_slabs_for_devices(
        &self,
        background: &Background,
        devices: &[u32],
        target_bytes: u64,
    ) -> u64 {
        let device_ids: Vec<DeviceId> = devices
            .iter()
            .copied()
            .filter_map(|ord| i32::try_from(ord).ok().map(DeviceId))
            .collect();
        self.release_free_slabs_for_device_ids(background, &device_ids, target_bytes)
    }

    fn release_free_slabs_for_device_ids(
        &self,
        background: &Background,
        device_ids: &[DeviceId],
        target_bytes: u64,
    ) -> u64 {
        if target_bytes == 0 || device_ids.is_empty() {
            return 0;
        }
        let Some(runtime) = self.ranks.iter().find_map(|rank| rank.client.runtime()) else {
            return 0;
        };
        // The slabs' handles go back to the driver on the release thread, whose driver calls enter
        // in the slack of the online steps in flight ([`platform::reclaim`]).
        let released = release_free_slabs_on_runtime(runtime.as_ref(), device_ids, target_bytes);
        if released > 0 {
            let _ = platform::reclaim::flush(background);
            if let Err(error) = self.ledger.settle_process(background, &self.ranks) {
                tracing::warn!(
                    ?device_ids,
                    released_bytes = released,
                    error = %format!("{error:#}"),
                    "settling exact process storage after releasing SlabPool free slabs failed"
                );
            }
            tracing::info!(
                ?device_ids,
                released_bytes = released,
                target_bytes,
                "released parked SlabPool free slabs back to CUDA during Event::Reclaim"
            );
        }
        released
    }

    /// Collects per-rank [`KvStorage::vmm_gate`] handles in strictly ascending rank-index order
    /// lock-free (from the immutable `Arc` cached on [`BoundRank`]) so multi-rank VMM callers
    /// (`release_of`, `create_of`, `import_of`) acquire them outside `Mutex<KvStorage>` without
    /// AB-BA deadlocks or cache-mutex contention.
    fn vmm_gates(&self, groups: Option<&[GroupId]>) -> Vec<Arc<Mutex<()>>> {
        self.ranks
            .iter()
            .filter(|rank| groups.is_none_or(|groups| rank.of(groups)))
            .filter_map(|rank| rank.vmm_gate.as_ref().map(Arc::clone))
            .collect()
    }

    fn select_dual_ranks(&self, groups: &[GroupId]) -> Result<Vec<DualRankTarget>> {
        let mut selected = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            if !rank.of(groups) {
                continue;
            }
            let _worker = rank.worker()?;
            if let (Some(cache), Some(vmm_gate)) = (rank.cache.as_ref(), rank.vmm_gate.as_ref()) {
                selected.push(DualRankTarget {
                    cache: Arc::clone(cache),
                    vmm_gate: Arc::clone(vmm_gate),
                    client: Arc::clone(&rank.client),
                    stream: rank.stream.clone(),
                    gauge: self.kv_gauge(index),
                });
            }
        }
        Ok(selected)
    }

    fn run_dual_pool_op<F>(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        selected: Vec<DualRankTarget>,
        op: F,
    ) -> Result<Option<(u32, u32, u32, u32)>>
    where
        F: Fn(&Background, &DualRankTarget) -> Result<Option<(u32, u32, u32, u32)>> + Sync,
    {
        self.run_dual_pool_op_with(background, groups, region, selected, op)
    }

    fn run_dual_pool_op_with<T, F>(
        &self,
        background: &Background,
        groups: &[GroupId],
        region: u8,
        selected: Vec<DualRankTarget>,
        op: F,
    ) -> Result<Option<T>>
    where
        T: Copy + PartialEq + std::fmt::Debug + Send,
        F: Fn(&Background, &DualRankTarget) -> Result<Option<T>> + Sync,
    {
        run_serialized_rank_ops_settled(
            background,
            selected,
            |rank| Arc::clone(&rank.vmm_gate),
            |background, rank| op(background, &rank),
            |outcome| match outcome {
                Ok(results) => {
                    let first = results.iter().flatten().copied().next();
                    if let Some(expected) = first
                        && results.iter().flatten().any(|&got| got != expected)
                    {
                        self.invalidate_dual_pool_for_ranks(Some(groups), Some(region));
                        return Err(Error::Invariant(format!(
                            "ranks disagree on dual-arena pool state: {results:?}"
                        )));
                    }
                    self.publish_dual_pool_for_ranks(Some(groups), Some(region));
                    Ok(first)
                }
                Err(error) => {
                    self.invalidate_dual_pool_for_ranks(Some(groups), Some(region));
                    Err(error)
                }
            },
        )
    }
}

/// Acquires every selected rank's `vmm_gate` in strictly ascending rank order BEFORE spawning
/// per-rank threads (matching `release_of`, `create_of`, and `import_of`:
/// `vmm_gate[0] < ... < vmm_gate[N-1] < Worker/Extent/KvStorage`), executes `op` in parallel across
/// all ranks inside `std::thread::scope`, and merges failures with fatal partial-unmap priority
/// ([`crate::error::merge_error`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run_serialized_rank_ops<T, R, F>(
    background: &Background,
    selected: Vec<T>,
    gate_of: impl Fn(&T) -> Arc<Mutex<()>>,
    op: F,
) -> Result<Vec<R>>
where
    T: Send,
    R: Send,
    F: Fn(&Background, T) -> Result<R> + Sync,
{
    run_serialized_rank_ops_settled(background, selected, gate_of, op, |outcome| outcome)
}

/// Reads the last agreed multi-rank dual-pool snapshot for `(matching_groups, region)` under the
/// leaf `published_dual_pool` mutex without acquiring heavy per-rank `vmm_gates`.
///
/// Returns `Ok(Some(pool))` when every group in `matching_groups` has a published entry and they
/// all agree, `Ok(None)` when any matching group is unseeded/invalidated (triggering the live
/// `vmm_gates` fallback scan), or `Err(Error::Invariant)` when two matching groups disagree.
pub(super) fn read_published_dual_pool(
    published: &Mutex<PublishedDualPools>,
    matching_groups: &BTreeSet<GroupId>,
    region: u8,
) -> Result<Option<DualPoolUnits>> {
    let published = lock(published);
    let mut expected: Option<DualPoolUnits> = None;
    for &group in matching_groups {
        let Some(entry) = published.get(&(group, region)) else {
            return Ok(None);
        };
        if let Some(prev) = expected
            && prev != entry.units
        {
            return Err(Error::Invariant(format!(
                "ranks of dual-arena region {region} disagree on pool units: {prev:?} vs {:?}",
                entry.units
            )));
        }
        expected = Some(entry.units);
    }
    Ok(expected)
}

/// Reads the last agreed multi-rank [`DualLayout`] snapshot for `(matching_groups, region)` under
/// the leaf `published_dual_pool` mutex without acquiring heavy per-rank `vmm_gates` or
/// `Mutex<KvStorage>`.
///
/// Returns `Ok(Some(layout))` when every group in `matching_groups` has a published entry and they
/// all agree, `Ok(None)` when any matching group is unseeded/invalidated (triggering the live
/// `vmm_gates` fallback scan), or `Err(Error::Invariant)` when two matching groups disagree.
pub(super) fn read_published_dual_layout(
    published: &Mutex<PublishedDualPools>,
    matching_groups: &BTreeSet<GroupId>,
    region: u8,
) -> Result<Option<DualLayout>> {
    let published = lock(published);
    let mut expected: Option<DualLayout> = None;
    for &group in matching_groups {
        let Some(entry) = published.get(&(group, region)) else {
            return Ok(None);
        };
        if let Some(ref prev) = expected {
            if *prev != entry.layout {
                return Err(Error::Invariant(format!(
                    "ranks disagree on dual-arena reclaim state for region {region}: \
                     {prev:?} vs {:?}",
                    entry.layout
                )));
            }
        } else {
            expected = Some(entry.layout.clone());
        }
    }
    Ok(expected)
}

/// Like [`run_serialized_rank_ops`], running `settle` while every selected rank's `vmm_gate` is
/// still held so callers can atomically publish or invalidate cross-rank snapshots before another
/// VMM writer can enter.
pub(super) fn run_serialized_rank_ops_settled<T, R, U, F>(
    background: &Background,
    selected: Vec<T>,
    gate_of: impl Fn(&T) -> Arc<Mutex<()>>,
    op: F,
    settle: impl FnOnce(Result<Vec<R>>) -> Result<U>,
) -> Result<U>
where
    T: Send,
    R: Send,
    F: Fn(&Background, T) -> Result<R> + Sync,
{
    let vmm_gates: Vec<_> = selected.iter().map(gate_of).collect();
    let _vmm_guards: Vec<_> = vmm_gates.iter().map(|gate| lock(gate)).collect();

    let mut results = Vec::with_capacity(selected.len());
    let mut failure = None;
    let slot_ctx = crate::process::control::host::EpochContext::current();
    std::thread::scope(|scope| {
        let handles: Vec<_> = selected
            .into_iter()
            .map(|item| {
                let op = &op;
                let slot_ctx = slot_ctx.clone();
                // Each rank's operation maps or unmaps its pools with a capability of its own.
                background.spawn_in(scope, move |background| {
                    let _ctx = slot_ctx.enter();
                    op(background, item)
                })
            })
            .collect();
        for handle in handles {
            let ended = handle.join().unwrap_or_else(|_| {
                Err(Error::Invariant(
                    "a dual-arena pool worker thread panicked".into(),
                ))
            });
            match ended {
                Ok(val) => results.push(val),
                Err(error) => {
                    crate::error::merge_error(&mut failure, error);
                }
            }
        }
    });
    let outcome = match failure {
        Some(error) => Err(error),
        None => Ok(results),
    };
    settle(outcome)
}

/// Releases parked free slabs across `devices` on `runtime`'s [`platform::runtime::SlabPool`]
/// until `target_bytes` have been returned to the driver (or all free slabs on `devices` when
/// `target_bytes == u64::MAX`), returning exact physical bytes released.
pub(super) fn release_free_slabs_on_runtime(
    runtime: &dyn platform::runtime::DeviceRuntime,
    devices: &[DeviceId],
    target_bytes: u64,
) -> u64 {
    if target_bytes == 0 {
        return 0;
    }
    let pool = runtime.slab_pool();
    let mut remaining = target_bytes;
    let mut total = 0u64;
    let mut seen = BTreeSet::new();
    for &device in devices {
        if !seen.insert(device) {
            continue;
        }
        if remaining == 0 {
            break;
        }
        let released = if target_bytes == u64::MAX {
            pool.release_all_free(device)
        } else {
            pool.release_free(device, remaining)
        };
        total = total.saturating_add(released);
        remaining = remaining.saturating_sub(released);
    }
    total
}

/// The chunks of `unmapped` (ascending) that fit together in `room`, lowest first, and their
/// bytes (`WeightBinding::grow_step_pages`).
pub(super) fn fitting_step_chunks(
    unmapped: &[usize],
    lengths: &[u64],
    room: Room,
) -> (Vec<usize>, u64) {
    let mut chunks = Vec::new();
    let mut planned = 0u64;
    for &chunk in unmapped {
        let next = planned.saturating_add(lengths[chunk]);
        if !room.holds(next, 0) {
            break;
        }
        planned = next;
        chunks.push(chunk);
    }
    (chunks, planned)
}

/// Collects `(gpu_uuid, room, table, unit_bytes)` for every split rank returned by
/// `snapshot_table`, guaranteeing any cache lock acquired by `snapshot_table` has dropped BEFORE
/// `query_room` runs (Storage Server `usage` RPC and CUDA `cuMemGetInfo_v2`), and coalescing
/// duplicate `query_room` calls for ranks sharing the same `DeviceId` within one sweep.
pub(super) fn collect_segment_facts<T>(
    items: &[T],
    device_of: impl Fn(&T) -> DeviceId,
    snapshot_table: impl Fn(&T) -> Option<(CacheTable, u64)>,
    query_room: impl Fn(&T) -> Result<([u8; 16], Room)>,
) -> Result<Vec<SegmentFacts>> {
    let mut facts = Vec::new();
    let mut rooms_by_device: BTreeMap<DeviceId, ([u8; 16], Room)> = BTreeMap::new();
    for item in items {
        let Some((table, unit_bytes)) = snapshot_table(item) else {
            continue;
        };
        let device = device_of(item);
        let (gpu, room) = if let Some(&cached) = rooms_by_device.get(&device) {
            cached
        } else {
            let queried = query_room(item)?;
            rooms_by_device.insert(device, queried);
            queried
        };
        facts.push((gpu, room, table, unit_bytes));
    }
    Ok(facts)
}

/// Executes a two-phase dual-arena VMM transition without holding `cache`'s mutex across blocking
/// CUDA driver calls (`cuMemMap` / `cuMemUnmap` / `cuMemSetAccess`):
/// 1. Locks `cache` briefly to build a detached work packet (`prepare`), then drops the lock;
/// 2. Runs `run_vmm` completely outside `cache`'s mutex so foreground serving `page_work` never
///    blocks on VMM driver latency;
/// 3. Locks `cache` briefly to commit (`commit`) or roll back (`on_error`) on VMM failure.
pub(super) fn run_two_phase_dual_vmm<S, W, R>(
    cache: &Mutex<S>,
    prepare: impl FnOnce(&mut S) -> Result<Option<W>>,
    run_vmm: impl FnOnce(&W) -> Result<()>,
    commit: impl FnOnce(&mut S, W) -> Result<R>,
    on_error: impl FnOnce(&mut S, &Error),
) -> Result<Option<R>> {
    let work = {
        let mut guard = lock(cache);
        prepare(&mut guard)?
    };
    let Some(work) = work else {
        return Ok(None);
    };
    if let Err(error) = run_vmm(&work) {
        let mut guard = lock(cache);
        on_error(&mut guard, &error);
        return Err(error);
    }
    let mut guard = lock(cache);
    commit(&mut guard, work).map(Some)
}

/// Shared event-driven drain + retire completion helper for dual-arena segment migration and
/// parking. Awaits pending GPU events (`Event::wait`) and [`Extent`]'s lease-return condvar
/// (`wait_ro_returned` / `wait_returned`) completely outside `Mutex<KvStorage>` with zero polling
/// or `thread::sleep`, then executes one batched VMM remap outside `Mutex<KvStorage>`, commits
/// under a brief lock, publishes the KV gauge, and refreshes Storage Server `Place`.
fn finish_dual_retire(
    background: &Background,
    rank: &DualRankTarget,
    what: &str,
) -> Result<Option<(u32, u32, u32, u32)>> {
    let cache = &rank.cache;
    loop {
        if crate::process::control::host::epoch_shutting_down() {
            lock(cache).cancel_dual_retire();
            return Err(Error::State(
                "epoch cancelled while draining dual-arena retire",
            ));
        }
        let (in_flight_work, extent, target_bytes, wait_ro, _) = {
            let mut guard = lock(cache);
            match guard.take_dual_retire_drain() {
                Ok(drain) => drain,
                Err(error) => {
                    guard.cancel_dual_retire();
                    return Err(error);
                }
            }
        };
        if let Err(error) = in_flight_work.wait_empty(extent.cancel()) {
            lock(cache).cancel_dual_retire();
            return Err(Error::Invalid(format!(
                "in-flight async KV work drain aborted before {what}: {error}"
            )));
        }
        let lease_wait = if wait_ro {
            extent.wait_ro_returned(target_bytes)
        } else {
            extent.wait_returned(target_bytes)
        };
        if let Err(error) = lease_wait {
            lock(cache).cancel_dual_retire();
            return Err(Error::Invalid(format!(
                "in-flight launch drain aborted before {what}: {error}"
            )));
        }
        let drained = {
            let mut guard = lock(cache);
            match guard.observe_dual_retire_drained() {
                Ok(done) => done,
                Err(error) => {
                    guard.cancel_dual_retire();
                    return Err(error);
                }
            }
        };
        if drained {
            break;
        }
    }

    let pool = run_two_phase_dual_vmm(
        cache,
        |guard| match guard.prepare_complete_dual_retire() {
            Ok(work) => Ok(Some(work)),
            Err(error) => {
                guard.cancel_dual_retire();
                Err(error)
            }
        },
        |(storage, output)| {
            let device = storage.device().ok_or(Error::State(
                "dual-arena retire storage holds no CUDA device",
            ))?;
            // Fence every non-capturing stream of `device` in the active `StreamScope` off the
            // serving worker thread before issuing `move_segments_range` / `park_range`.
            let fence = platform::StreamFence::fence_device(background, device)?;
            platform::reclaim::relaxed(|| {
                storage.apply_dual_retire_output(background, output, &fence, &rank.stream)
            })?;
            Ok(())
        },
        |guard, _work| {
            if let Err(error) = guard.commit_dual_retire() {
                guard.cancel_dual_retire();
                return Err(error);
            }
            publish(rank.gauge.as_deref(), guard);
            crate::profiling::storage_remapped();
            Ok(guard.dual_pool_units())
        },
        |guard, error| {
            // Never expand `DualPool` / `Extent` back over partially unmapped slots: leave
            // `Extent` shrunk and `DualPool::pending()` active so the engine fails safely.
            if !error.is_partial_unmap() {
                guard.cancel_dual_retire();
            }
        },
    )?
    .flatten();
    place_units(&rank.client, cache)?;
    Ok(pool)
}

struct DualRankTarget {
    cache: Arc<Mutex<KvStorage>>,
    vmm_gate: Arc<Mutex<()>>,
    client: Arc<StorageClient>,
    stream: Stream,
    gauge: Option<Arc<AtomicU64>>,
}

/// States again, at the rank's Storage Server, where its part of the units of `cache`'s arena
/// lies: the runs of the segments the arena holds now, with its pages' layout
/// (`KvStorage::unit_layout`), under the placement the rank's open made
/// (`KvStorage::placement`). The server resolves a lent unit through the runs a rank placed,
/// so they follow every release and creation of segments. A peer's rank, whose units the
/// scheduler node states, or a rank whose arena is not retained at a Storage Server, places
/// nothing here.
///
/// # Errors
///
/// The server's refusal or the connection's failure.
fn place_units(client: &StorageClient, cache: &Mutex<KvStorage>) -> Result<()> {
    let entries: Vec<_> = {
        let cache = lock(cache);
        // A peer's rank's units are stated by the scheduler node ([`WeightBinding::place_peers`]).
        cache
            .placements()
            .iter()
            .filter(|(_, placement)| placement.remote.is_none())
            .map(|&(subregion, ref placement)| {
                (
                    placement.clone(),
                    unit_runs(cache.plane_runs_of(subregion)),
                    cache.unit_layout_of(subregion),
                )
            })
            .collect()
    };
    for (placement, runs, layout) in entries {
        client
            .place(
                &placement.region,
                &placement.memory,
                placement.part,
                &runs,
                layout,
            )
            .map_err(|error| {
                Error::Invariant(format!(
                    "placing the units of region {} again: {error:#}",
                    placement.region
                ))
            })?;
    }
    Ok(())
}

/// Per-rank `(table_regions, table_parts)` passed to [`Worker::attach_host_regions`] when
/// dynamically attaching temporary switch-time host regions.
pub(crate) type TemporaryHostTableParts = (Vec<(u8, u64)>, Vec<(u8, Option<u32>)>);

/// Computes `(table_regions, table_parts)` for dynamically attached switch-time host regions on a
/// single rank of `group` located on `host` with member share `part`, matching
/// `ranks::open::host_part_bits` bit-for-bit so multi-host peer ranks resolve their true host copy
/// bit from their own deployment host rather than the group-wide `placement.memory` string.
pub(crate) fn compute_temporary_host_table_parts(
    group: GroupId,
    host: &str,
    part: u32,
    attachments: &[storage::runtime::HostAttachment],
    entries: &[(u8, String, u64, u8)],
) -> TemporaryHostTableParts {
    let mut table_regions = Vec::with_capacity(entries.len());
    let mut table_parts = Vec::with_capacity(entries.len());
    for (idx, &(class, _, part_bytes, region_number)) in entries.iter().enumerate() {
        table_regions.push((region_number, part_bytes));
        if let Some(attach) = attachments.get(idx)
            && let Some((_, class_parts)) = attach.parts.iter().find(|(g, _)| *g == group)
            && let Some((_, ranks)) = class_parts.iter().find(|(c, _)| *c == class)
            && !ranks.is_empty()
        {
            let eff_part = if attach.region.unit_bytes > attach.region.part_bytes {
                part
            } else {
                0
            };
            let mut ordered: Vec<(&str, u32)> =
                ranks.iter().map(|(on, at)| (on.as_str(), *at)).collect();
            ordered.sort_unstable();
            ordered.dedup();
            let bit = ordered
                .iter()
                .position(|stated| *stated == (host, eff_part))
                .and_then(|pos| u32::try_from(pos).ok());
            table_parts.push((region_number, bit));
        }
    }
    (table_regions, table_parts)
}
