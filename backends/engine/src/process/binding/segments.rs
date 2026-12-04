//! KV-plane segment release, creation, sleep, and quota sizing for [`WeightBinding`].

use super::*;
use crate::memory::client::unit_runs;
use crate::memory::pool::info::SegmentReach;
use crate::process::ranks::Place;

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
        groups: &[GroupId],
        region: u8,
        first: u32,
    ) -> Result<Released> {
        let responses = self.ask_peers(Some(groups), || DataOperation::ReleaseSegments {
            groups: groups.to_vec(),
            region,
            from: first,
        })?;
        let peers: Vec<u32> = responses.iter().map(|(rank, _)| *rank).collect();
        let here = self
            .release_of(Some(groups), Some(region), first)
            .map(|tables| {
                // A rank whose planes are split gave segments back.
                tables
                    .iter()
                    .zip(self.devices_of(groups))
                    .filter_map(|(table, device)| table.as_ref().and(device))
                    .collect::<Vec<u32>>()
            });
        let peers_devices = collect_replies(responses, |reply| match reply {
            OperatedReply::Devices(devices) => Ok(devices),
            other => Err(other),
        });
        let (here, theirs) = both(here, peers_devices)?;

        let mut released = vec![(None, here)];
        released.extend(peers.into_iter().map(Some).zip(theirs));
        Ok(released)
    }

    /// [`Self::release_segments`] of device region `region` on the ranks of `groups`, or on
    /// every rank for `None`, and of every split region of each rank's cache for `None` (a
    /// sleep): each such rank's segment table of the region (of its KV region for every region);
    /// none for a rank that keeps no cache or whose memory of the region is not split, which has
    /// nothing to release.
    fn release_of(
        &self,
        groups: Option<&[GroupId]>,
        region: Option<u8>,
        first: u32,
    ) -> Result<Vec<Option<CacheTable>>> {
        // Phase 1 (on each rank's worker): settle active work and mark the tail segments
        // withdrawn under the cache lock (< 1 ms), releasing the worker immediately so serving
        // batches do not stall behind CUDA VMM unmaps and Storage Server retention updates.
        let detached = self.each_of(groups, "detaching the cache's segments", |index, rank| {
            let cache = rank.cache.as_ref().map(Arc::clone);
            let gauge = self.kv_gauge(index);

            Box::new(move |_: &mut [Box<dyn Runner>]| {
                let Some(cache) = cache else {
                    return Ok((index, None, Vec::new()));
                };
                let mut cache = lock(&cache);
                let split = cache.split_regions();
                let Some(&reported) = split.first() else {
                    return Ok((index, None, Vec::new()));
                };
                let released: Vec<u8> = match region {
                    Some(region) if split.contains(&region) => vec![region],
                    Some(_) => return Ok((index, None, Vec::new())),
                    None => split,
                };

                let mut works = Vec::with_capacity(released.len());
                for region in &released {
                    if let Some(work) = cache.detach_release(*region, first)? {
                        works.push(work);
                    }
                    publish(gauge.as_deref(), &cache);
                }
                // The graphs address the planes, whose tail is being unmapped.
                crate::profiling::storage_remapped();
                Ok((
                    index,
                    segment_table(&cache, region.unwrap_or(reported)),
                    works,
                ))
            })
        })?;

        let mut tables = Vec::with_capacity(detached.len());
        let mut pending = Vec::new();
        for (index, table, works) in detached {
            tables.push(table);
            if !works.is_empty() {
                let rank = lock(&self.ranks[index]);
                let client = Arc::clone(&rank.client);
                let cache = rank.cache.as_ref().map(Arc::clone);
                let gauge = self.kv_gauge(index);
                pending.push((client, cache, gauge, works));
            }
        }
        if pending.is_empty() {
            return Ok(tables);
        }

        // Phase 2 (off worker threads and outside cache locks): unmap segments and drop keys at
        // the Storage Server in parallel across ranks under relaxed capture mode so concurrent
        // graph capture on worker threads is unaffected.
        let mut failure = None;
        std::thread::scope(|scope| {
            let handles: Vec<_> = pending
                .into_iter()
                .map(|(client, cache, gauge, works)| {
                    scope.spawn(move || {
                        let result = platform::reclaim::relaxed(|| {
                            for work in &works {
                                work.run(&*client)?;
                            }
                            Ok(())
                        });
                        if let Err(error) = result {
                            if let Some(cache) = &cache {
                                let mut cache = lock(cache);
                                let _ = cache.reconcile_released();
                                publish(gauge.as_deref(), &cache);
                            }
                            // The runs placed stay those of the segments the arena maps.
                            if let Some(cache) = &cache {
                                let _ = place_units(&client, cache);
                            }
                            return Err(error);
                        }
                        // The segments given back hold no unit a handoff can read: their runs
                        // leave the rank's statement at its Storage Server.
                        match &cache {
                            Some(cache) => place_units(&client, cache),
                            None => Ok(()),
                        }
                    })
                })
                .collect();

            for handle in handles {
                let ended = handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("a segment release thread panicked".into()))
                });
                if let Err(error) = ended {
                    failure.get_or_insert(error);
                }
            }
        });

        match failure {
            Some(error) => Err(error),
            None => Ok(tables),
        }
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
        head: &mut StorageClient,
        groups: Option<&[GroupId]>,
    ) -> Result<()> {
        let responses = self.ask_peers(groups, || DataOperation::Places {
            groups: groups.map(<[GroupId]>::to_vec),
        })?;
        let replies = collect_replies(responses, |reply| match reply {
            OperatedReply::Places(places) => Ok(places),
            other => Err(other),
        })?;
        for (endpoint, (region, memory, part, runs, layout)) in replies.into_iter().flatten() {
            head.place_remote(&region, &memory, part, (&endpoint, layout), &runs)
                .map_err(|error| {
                    Error::Invariant(format!(
                        "stating where a peer's rank keeps its units of region {region}: \
                         {error:#}"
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
            .map(|rank| lock(rank))
            .filter(|rank| groups.is_none_or(|groups| rank.of(groups)))
            .filter_map(|rank| {
                let cache = lock(rank.cache.as_ref()?);
                let placement = cache.placement()?;
                let endpoint = placement.remote.clone()?;
                let runs = unit_runs(cache.plane_runs());
                let place = (
                    placement.region.clone(),
                    placement.memory.clone(),
                    placement.part,
                    runs,
                    cache.unit_layout(),
                );
                Some((endpoint, place))
            })
            .collect()
    }

    /// The CUDA ordinal of the device of each of this process's ranks of `groups`, in the order
    /// [`Self::each_of`] runs them; none for a rank of no device.
    fn devices_of(&self, groups: &[GroupId]) -> Vec<Option<u32>> {
        self.ranks
            .iter()
            .map(|rank| lock(rank))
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
    /// Ranks hold different segments once a create succeeded on some of them and failed on the
    /// others, as when one GPU's quota refuses a segment; the next grow brings them to one count
    /// again. The head grants a segment only once every rank holds it (`epoch::grant_held`), so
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
        groups: &[GroupId],
        region: u8,
        limit: Option<u32>,
    ) -> Result<Option<Vec<Option<CacheTable>>>> {
        let Some(reach) = self.fitting_segments(groups, region)? else {
            return Ok(None);
        };
        let to = limit.map_or(reach.reach, |limit| {
            reach.reach.min(reach.most.saturating_add(limit))
        });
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
            self.release_segments(groups, region, to)?;
        }
        self.create_segments(groups, region, Some(to)).map(Some)
    }

    /// The ranks' side of creating given-back segments (module documentation): every rank of the
    /// worker groups `groups`, which state the device region `region`, creates the segments of
    /// its memory of the region it gave back that lie before segment `to`, counted from the
    /// arena's first, or all of them, at their addresses, and resets the KV planes' units; a rank
    /// that holds segment `to` already creates none. Returns each such rank's segment table of
    /// the region, from which the head grants the segments held now; none for a rank that keeps
    /// no cache or whose memory of the region is not split.
    ///
    /// # Errors
    ///
    /// When the Storage Server or the device refuses, here or on a peer's host, a rank's planes
    /// then being as they were; or ranks whose tables disagree, of which the head grants nothing.
    pub(crate) fn create_segments(
        &self,
        groups: &[GroupId],
        region: u8,
        to: Option<u32>,
    ) -> Result<Vec<Option<CacheTable>>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::CreateSegments {
            groups: groups.to_vec(),
            region,
            to,
        })?;
        let here = self.create_of(Some(groups), region, to);
        let tables = joined_tables(here, responses)?;
        agreed(&tables)?;
        Ok(tables)
    }

    /// [`Self::create_segments`] on the ranks of `groups`, or on every rank for `None`.
    ///
    /// Restored segments are not yet granted to the buffer pool, so allocation, publication, and
    /// unit resets run on dedicated side threads off each rank's worker and outside the cache
    /// mutex (using the rank's control stream under relaxed capture mode). Serving batches stay
    /// unblocked and never trip the worker stall bound during large cache regrows.
    fn create_of(
        &self,
        groups: Option<&[GroupId]>,
        region: u8,
        to: Option<u32>,
    ) -> Result<Vec<Option<CacheTable>>> {
        let mut selected = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            let rank = lock(rank);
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

        let mut tables = Vec::with_capacity(selected.len());
        let mut failure = None;
        std::thread::scope(|scope| {
            let handles: Vec<_> = selected
                .into_iter()
                .map(|(cache, client, stream, gauge)| {
                    scope.spawn(move || -> Result<Option<CacheTable>> {
                        let Some(cache) = cache else {
                            return Ok(None);
                        };
                        let restore = {
                            let cache = lock(&cache);
                            cache.prepare_wake(region, to)?
                        };
                        if let Some(restore) = restore {
                            let held = restore.count();
                            platform::reclaim::relaxed(|| restore.run(&*client, &stream))?;
                            let table = {
                                let mut cache = lock(&cache);
                                cache.commit_wake(region, held);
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
                    Err(Error::Invariant("a segment create thread panicked".into()))
                });
                match ended {
                    Ok(table) => tables.push(table),
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
        });

        match failure {
            Some(error) => Err(error),
            None => Ok(tables),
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
    pub(super) fn segment_tables_here(
        &self,
        groups: &[GroupId],
        region: u8,
    ) -> Vec<Option<CacheTable>> {
        self.ranks
            .iter()
            .map(|rank| lock(rank))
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

    /// What the rest of the warm-up's instantiation is projected to add to this process on each
    /// of its ranks' devices (`Graphs::instantiation_ahead`), from the cost of a kernel node the
    /// warm-up's probe measured there: what the warm process counts beside what it holds now, so
    /// that the start gives back the cache segments the graphs need before it instantiates them.
    /// Zero once every graph is instantiated.
    ///
    /// # Errors
    ///
    /// A rank whose worker closed.
    pub(super) fn instantiations_ahead(&self) -> Result<BTreeMap<DeviceId, u64>> {
        let ahead = self.each("reading the warm-up's instantiation ahead", |_, rank| {
            let device = rank.device;
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                let bytes = runners
                    .iter()
                    .map(|runner| runner.graphs().instantiation_ahead())
                    .sum::<u64>();
                Ok((device, bytes))
            })
        })?;
        let mut devices: BTreeMap<DeviceId, u64> = BTreeMap::new();
        for (device, bytes) in ahead {
            let total = devices.entry(device).or_default();
            *total = total.saturating_add(bytes);
        }
        Ok(devices)
    }

    /// How many of the segments of device region `region` the ranks of the worker groups `groups`
    /// hold, counted from the first, every such rank, the peers' included, holds beside its warm
    /// process in its GPU's quota: what a start keeps, once its ranks are warm, of the segments
    /// it created before its warm-up (`crate::process::epoch::keep_warm_segments`). None when no
    /// rank of the groups splits its memory of the region.
    ///
    /// # Errors
    ///
    /// When a rank's process, quota or segments cannot be read, here or on a peer's host.
    pub(crate) fn warm_segments(&self, groups: &[GroupId], region: u8) -> Result<Option<u32>> {
        let responses = self.ask_peers(Some(groups), || DataOperation::WarmSegments {
            groups: groups.to_vec(),
            region,
        })?;
        let here = self.warm_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::Count(count) => Ok(count),
            other => Err(other),
        });
        let (here, peers) = both(here, peers)?;
        Ok(peers.into_iter().chain([here]).flatten().min())
    }

    /// [`Self::warm_segments`] over this process's ranks of `groups`. Each rank measures its
    /// process as [`Self::reserve_serving`] does, once its worker has passed every job before it,
    /// and keeps the segments it holds as far as its quota holds them beside that process
    /// ([`kept_beside`]). None when none of them splits its planes.
    ///
    /// # Errors
    ///
    /// When NVML cannot state a rank's process, or its quota cannot be read.
    pub(super) fn warm_here(&self, groups: &[GroupId], region: u8) -> Result<Option<u32>> {
        // A process that holds no rank of the groups measures nothing.
        if !self.ranks.iter().any(|rank| lock(rank).of(groups)) {
            return Ok(None);
        }
        let nvml = Arc::new(Nvml::init()?);
        let devices = self.device_pools();
        let ahead = self.instantiations_ahead()?;
        let kept = self.each_of(
            Some(groups),
            "measuring the warm process beside the KV planes",
            |_, rank| {
                let nvml = Arc::clone(&nvml);
                let cache = rank.cache.as_ref().map(Arc::clone);
                let client = Arc::clone(&rank.client);
                let device = rank.device;
                let (pools, unattributed) = devices.get(&device).cloned().unwrap_or_default();
                let ahead = ahead.get(&device).copied().unwrap_or(0);

                Box::new(move |_: &mut [Box<dyn Runner>]| {
                    let Some(cache) = cache else {
                        return Ok(None);
                    };
                    let Some((table, unit_bytes)) = lock(&cache).segment_table(region) else {
                        return Ok(None);
                    };

                    // The process as its reservation will state it once the warm-up's graphs are
                    // all instantiated, and by how much the quota's reservations would pass its
                    // limit with it.
                    let measured = measure(&nvml, device, &pools, unattributed)?;
                    let process = measured.saturating_add(ahead);
                    let (quota, _) = client.usage(device)?;
                    let epoch = client.epoch();
                    let excess = division::excess(&quota, epoch, process)?;

                    let kept = kept_beside(&table, unit_bytes, epoch, excess);
                    // Before the graphs are instantiated, what the warm process is made of: what
                    // the instantiation then takes is stated beside the projection
                    // (`WeightBinding::instantiate_graphs`), and the warm process after it here
                    // again, so a projection that misses is found and attributed.
                    if ahead > 0 {
                        tracing::info!(
                            device = device.0,
                            measured,
                            projected_graphs = ahead,
                            process,
                            excess,
                            held = table.held,
                            kept,
                            "the warm process counts the graphs the warm-up has yet to instantiate"
                        );
                    } else if kept < table.held {
                        tracing::info!(
                            device = device.0,
                            process,
                            excess,
                            held = table.held,
                            kept,
                            "the warm process leaves the GPU's quota fewer of the cache's segments"
                        );
                    }
                    Ok(Some(kept))
                })
            },
        )?;
        Ok(kept.into_iter().flatten().min())
    }

    /// The room each GPU of the ranks that hold `regions` (each region's worker groups and
    /// number), this process's then every peer's, must hold beside everything it reserves for the
    /// process's warm process to fit once the rank's own segments past each region's first are
    /// given back: one [`DeviceRoom`] per GPU whose own segments do not cover what the warm
    /// process passes the quota by (`division::excess`), and none for a GPU whose do. What a
    /// start beside a serving epoch asks the serving epoch for before it keeps its warm segments
    /// (`crate::process::epoch::ask_warm_room`).
    ///
    /// # Errors
    ///
    /// When NVML cannot state a rank's process, or a rank's quota or device cannot be read, here
    /// or on a peer's host.
    pub(crate) fn warm_rooms(&self, regions: &[(Vec<GroupId>, u8)]) -> Result<Vec<DeviceRoom>> {
        let responses = self.ask_peers(None, || DataOperation::WarmRooms {
            regions: regions.to_vec(),
        })?;
        let here = self.warm_rooms_here(regions);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::WarmRooms(rooms) => Ok(rooms),
            other => Err(other),
        });
        let (mut rooms, peers) = both(here, peers)?;
        rooms.extend(peers.into_iter().flatten());
        Ok(rooms)
    }

    /// [`Self::warm_rooms`] of this process's ranks. The process is measured once per device, as
    /// [`Self::warm_here`] measures it, and the own segments of every rank and region on the
    /// device count together.
    ///
    /// # Errors
    ///
    /// When NVML cannot state a rank's process, or a rank's quota or device cannot be read.
    pub(super) fn warm_rooms_here(
        &self,
        regions: &[(Vec<GroupId>, u8)],
    ) -> Result<Vec<DeviceRoom>> {
        // Per device: a rank there, to read the quota and the device by, and the bytes of the own
        // segments its ranks give back before the room is asked of anyone else.
        let mut devices: BTreeMap<DeviceId, (Arc<StorageClient>, u64)> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            let entry = devices
                .entry(rank.device)
                .or_insert_with(|| (Arc::clone(&rank.client), 0));
            let Some(cache) = &rank.cache else {
                continue;
            };
            let epoch = rank.client.epoch();
            for (groups, region) in regions {
                if !rank.of(groups) {
                    continue;
                }
                if let Some((table, unit_bytes)) = lock(cache).segment_table(*region) {
                    entry.1 = entry.1.saturating_add(own_tail_bytes(
                        &table,
                        unit_bytes,
                        epoch,
                        rank.min_cache_units,
                    ));
                }
            }
        }

        let nvml = Nvml::init()?;
        let pools = self.device_pools();
        let ahead = self.instantiations_ahead()?;
        let mut rooms = Vec::new();
        for (device, (client, own)) in devices {
            let (graphs, unattributed) = pools.get(&device).cloned().unwrap_or_default();
            // The warm process once the warm-up's graphs are all instantiated.
            let process = measure(&nvml, device, &graphs, unattributed)?
                .saturating_add(ahead.get(&device).copied().unwrap_or(0));
            let (quota, _) = client.usage(device)?;
            let excess = division::excess(&quota, client.epoch(), process)?;
            let lacking = room::warm_lacking(excess, own);
            if lacking == 0 {
                continue;
            }

            let free = device.memory_info()?.free;
            let measured = Room::of(&quota, free, client.epoch());
            tracing::info!(
                device = device.0,
                process,
                excess,
                own,
                lacking,
                "the warm process passes the GPU's quota by more than the rank's own segments \
                 give back: it asks for room"
            );
            rooms.push((
                device.uuid()?.0,
                room::wanted(measured.quota.min(measured.free), lacking),
            ));
        }
        Ok(rooms)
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
        let here = self.device_rooms_here(groups, region);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::DeviceRooms(rooms) => Ok(rooms),
            other => Err(other),
        });
        let (mut rooms, peers) = both(here, peers)?;
        rooms.extend(peers.into_iter().flatten());
        Ok(rooms)
    }

    /// Whether any rank of this binding (or any remote peer rank) runs on a GPU named in
    /// `devices`.
    ///
    /// Returns `true` conservatively when this binding spans remote peers or when a local
    /// device's UUID cannot be read, so a `MakeRoom` operation skips the serial operations
    /// thread only when it is certain no rank touches any requested GPU.
    pub(crate) fn touches_devices(&self, devices: &BTreeMap<[u8; 16], u64>) -> bool {
        if !self.remotes.is_empty() {
            return true;
        }
        self.ranks.iter().any(|rank| {
            let rank = lock(rank);
            match rank.device.uuid() {
                Ok(uuid) => devices.contains_key(&uuid.0),
                Err(_) => true,
            }
        })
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
    fn segment_facts(&self, groups: &[GroupId], region: u8) -> Result<Vec<SegmentFacts>> {
        let mut facts = Vec::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            if !rank.of(groups) {
                continue;
            }
            let Some(cache) = rank.cache.as_ref() else {
                continue;
            };
            let Some((table, unit_bytes)) = lock(cache).segment_table(region) else {
                continue;
            };

            facts.push((rank.device.uuid()?.0, room_of(&rank)?, table, unit_bytes));
        }
        Ok(facts)
    }

    /// Returns how many leading segments of a shared region's segment `table` are still retained by
    /// at least one other epoch across all local ranks of `groups` that hold a device cache,
    /// keeping at least segment 0. Returns `None` when no local rank of `groups` holds a device
    /// cache.
    pub(crate) fn shared_tail_kept(
        &self,
        groups: &[GroupId],
        table: &[(storage::Segment, u32, u32)],
    ) -> Result<Option<usize>> {
        let mut kept: Option<usize> = None;
        for rank in &self.ranks {
            let rank = lock(rank);
            if !rank.of(groups) || rank.cache.is_none() {
                continue;
            }
            let (quota, _) = rank.client.usage(rank.device)?;
            let rank_kept = shared_tail_kept_in_quota(table, &quota, rank.client.epoch());
            kept = Some(kept.map_or(rank_kept, |current| current.min(rank_kept)));
        }
        Ok(kept)
    }

    /// The ranks' side of a sleep (module documentation): the graph pools are suspended and every
    /// segment of every rank's KV planes is released. Returns each rank's segment
    /// table of its KV region.
    ///
    /// # Errors
    ///
    /// As [`Self::suspend_graphs`] and [`Self::release_segments`]; a wake undoes what was done.
    pub(crate) fn sleep(&self) -> Result<Vec<Option<CacheTable>>> {
        let responses = self.ask_peers(None, || DataOperation::Sleep)?;
        let here = self
            .suspend_here()
            .and_then(|()| self.release_of(None, None, 0));
        let tables = joined_tables(here, responses)?;

        tracing::info!("the ranks sleep: their graph storage and KV planes are given back");
        Ok(tables)
    }
}

/// States again, at the rank's Storage Server, where its part of the units of `cache`'s arena
/// lies: the runs of the segments the arena holds now, with its pages' layout
/// (`KvCacheMemory::unit_layout`), under the placement the rank's open made
/// (`KvCacheMemory::placement`). The server resolves a lent unit through the runs a rank placed,
/// so they follow every release and creation of segments. A peer's rank, whose units the
/// scheduler node states, or a rank whose arena is not retained at a Storage Server, places
/// nothing here.
///
/// # Errors
///
/// The server's refusal or the connection's failure.
fn place_units(client: &StorageClient, cache: &Mutex<KvCacheMemory>) -> Result<()> {
    let (placement, runs, layout) = {
        let cache = lock(cache);
        // A peer's rank's units are stated by the scheduler node ([`WeightBinding::place_peers`]).
        let Some(placement) = cache
            .placement()
            .filter(|placement| placement.remote.is_none())
            .cloned()
        else {
            return Ok(());
        };
        (
            placement,
            unit_runs(cache.plane_runs()),
            cache.unit_layout(),
        )
    };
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
        })
}

/// Returns how many leading segments of a shared region's segment `table` are still retained by
/// at least one other epoch in `quota` (or were created by `epoch` itself), keeping at least
/// segment 0.
///
/// After `epoch::ask_warm_room` asks a serving predecessor epoch to release tail segments from a
/// shared buffer-pool region, those tail segments have already been withdrawn from the buffer pool
/// and dropped by the predecessor, leaving only `epoch` retaining them in `quota`. Truncating to
/// the returned count lets `epoch` drop its retention of those withdrawn tail segments before
/// reserving its warm process.
pub(super) fn shared_tail_kept_in_quota(
    table: &[(storage::Segment, u32, u32)],
    quota: &storage::Quota,
    epoch: u64,
) -> usize {
    let mut kept = table.len();
    while kept > 1 {
        let segment = table[kept - 1].0;
        if segment.epoch == epoch {
            break;
        }
        let held_by_other = quota.reservations.iter().any(|reservation| {
            reservation.item == storage::Item::CacheSegment
                && reservation.segment == Some(segment)
                && reservation.epochs.iter().any(|&holder| holder != epoch)
        });
        if held_by_other {
            break;
        }
        kept -= 1;
    }
    kept
}
