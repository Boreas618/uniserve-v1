//! Head buffer-pool session management, reclaim event streaming, segment grants/withdrawals,
//! and rank region placement.

use std::collections::HashMap;
use std::os::fd::OwnedFd;
use std::sync::PoisonError;

use anyhow::{Context as _, bail};
use storage::protocol::{Event, Request, Response, UnitLayout, UnitRun};
use storage::runtime::{GroupId, Medium, Open, Opened, Segments};
use storage::{QueueDescriptors, QueuePair, Segment, StorageTag};

use super::accounting::ReclaimGpuInfo;
use super::transport::unexpected_response;
use super::{StorageClient, storage_error};
use crate::error::Result;

/// Monotonically versioned Storage Server state for a dual-arena `(rw, ro)` region pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DualRegionStates {
    pub(crate) rw_sessions: Option<u32>,
    pub(crate) ro_sessions: Option<u32>,
    pub(crate) ro_active: Option<u32>,
    pub(crate) version: u64,
}

/// The head's session with the deployment's buffer pool, and what the head states of the
/// memory spaces of its device regions.
impl StorageClient {
    /// Opens the epoch's session with the buffer pool of its deployment, stating `layout`.
    /// Returns the engine's end of each scheduler's queue pair, in the order of
    /// `layout.schedulers`; the layout and the response are kept ([`Self::session`]).
    ///
    /// The segments each device region of `layout` states were created by the engine's ranks before
    /// this call, on every rank that maps the region. A region an earlier session named keeps the
    /// numbering the buffer pool holds for it (`Opened::limits`), which may differ from the one
    /// `layout` states when the epochs measured their devices apart or state another capacity: the
    /// kept layout states each region with the numbering the response states, which the ranks lay
    /// their memory out by.
    ///
    /// The kept layout's units are those each region serves, which its schedulers resize it to
    /// once the engine is promoted (`crate::process::epoch::promote`); until then each region
    /// holds what the response states. A device region that asks for no unit at `Open`, the memory
    /// of the KV planes its ranks create once the session is open, serves its
    /// capacity: the units past its reserved ones of the numbering `layout` states, the epoch's
    /// own (`kv_cache_config.max_tokens`, or what its share holds), within the numbering the
    /// buffer pool holds. An epoch of the same layout that shares the region with an epoch of
    /// another capacity therefore resizes it to its own at its promotion, and not before.
    ///
    /// # Errors
    ///
    /// A session open already; the server's refusal of the layout; a response that does not state
    /// every region and scheduler of the layout, or a queue pair that cannot be mapped.
    pub fn open(&self, layout: Open) -> anyhow::Result<Vec<QueuePair>> {
        if self
            .inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
        {
            bail!(
                "the session of epoch {} with the buffer pool is open already",
                layout.epoch
            );
        }

        let (opened, descriptors) = match self
            .inner
            .transport
            .request(&Request::Open(layout.clone()))
            .with_context(|| format!("opening epoch {}'s session", layout.epoch))?
        {
            (Response::Opened(opened), descriptors) => (opened, descriptors),
            (other, _) => {
                return Err(anyhow::Error::new(unexpected_response("open", &other))
                    .context(format!("opening epoch {}'s session", layout.epoch)));
            }
        };
        // From Opened onward the server owns a session, even when this process
        // cannot map its queues. Do not leave it waiting for a resident PID.
        match self.map_session(layout, opened, descriptors) {
            Ok(pairs) => Ok(pairs),
            Err(error) => match self.request_close() {
                Ok(()) => Err(error),
                Err(close) => Err(error.context(format!(
                    "closing the session after opening its queues failed: {close:#}"
                ))),
            },
        }
    }

    fn map_session(
        &self,
        mut layout: Open,
        opened: Opened,
        descriptors: Vec<OwnedFd>,
    ) -> anyhow::Result<Vec<QueuePair>> {
        if let Some(offered) = layout.versions() {
            opened
                .agreed(offered)
                .map_err(storage::Error::Protocol)
                .with_context(|| format!("opening epoch {}'s session", layout.epoch))?;
        }
        let schedulers = layout.schedulers.len();
        let count = descriptors.len();
        if count != schedulers * QueueDescriptors::COUNT || opened.registers.len() != schedulers {
            bail!(
                "{schedulers} schedulers were responded to with {count} descriptors of queue pairs"
            );
        }
        if opened.regions.len() != layout.regions.len()
            || opened.segments.len() != layout.regions.len()
            || opened.limits.len() != layout.regions.len()
        {
            bail!(
                "a layout of {} regions was responded to for {} regions, {} segment tables and {} \
                 numberings",
                layout.regions.len(),
                opened.regions.len(),
                opened.segments.len(),
                opened.limits.len()
            );
        }
        for (region, &limit) in layout.regions.iter_mut().zip(&opened.limits) {
            // The stated numbering is the epoch's capacity, and the response's may be another
            // epoch's: the region serves the smaller, past its reserved units.
            if region.tier == Medium::Device && region.units == 0 {
                region.units = region.limit.min(limit).saturating_sub(region.reserved);
            }
            region.limit = limit;
        }

        // The engine's end of each queue pair: the scheduler writes its submission queue and
        // reads its completion queue.
        let mut descriptors = descriptors.into_iter();
        let pairs = std::iter::from_fn(|| QueueDescriptors::take(&mut descriptors))
            .map(|descriptors| {
                QueuePair::open(descriptors, true).context("mapping a scheduler's queue pair")
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        let mut session = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if session.is_some() {
            bail!(
                "the session of epoch {} with the buffer pool is open already",
                layout.epoch
            );
        }
        *session = Some((layout, opened));
        Ok(pairs)
    }

    /// Snapshot of the layout the session was opened with, each region numbered as the buffer pool
    /// holds it and stating the units it serves ([`Self::open`]), and the buffer pool's response
    /// to it; `None` before the session is open and on a rank's connection.
    pub(crate) fn session(&self) -> Option<(Open, Opened)> {
        self.inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Updates the served unit count recorded in this head's session layout for region `index`,
    /// clamped to `limit - reserved` (used when same-epoch rollback or deferred shared-segment
    /// import maps more units than startup division initially stated).
    pub(crate) fn set_region_units(&self, index: usize, units: u32) -> anyhow::Result<()> {
        let mut guard = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let (layout, _) = guard
            .as_mut()
            .context("the session with the buffer pool is not open")?;
        let region = layout
            .regions
            .get_mut(index)
            .with_context(|| format!("the session states no region at index {index}"))?;
        region.units = units.min(region.limit.saturating_sub(region.reserved));
        Ok(())
    }

    /// Where the `completed` word of `group` lies: the engine's mapping of the queue pair of the
    /// scheduler that lists the group, mapped again from `pairs`.
    pub(crate) fn completed_registers(
        &self,
        group: GroupId,
        pairs: &[QueuePair],
    ) -> anyhow::Result<Vec<(QueuePair, usize)>> {
        let (layout, opened) = self
            .session()
            .context("the session with the buffer pool is not open")?;

        let mut registers = Vec::new();
        for (scheduler, groups) in layout.schedulers.iter().enumerate() {
            let Some(place) = groups.iter().position(|listed| *listed == group) else {
                continue;
            };
            let index = opened
                .registers
                .get(scheduler)
                .and_then(|registers| registers.completed.get(place))
                .with_context(|| {
                    format!(
                        "the response states no completed word of group {} of scheduler \
                         {scheduler}",
                        group.0
                    )
                })?;
            let pair = pairs
                .get(scheduler)
                .with_context(|| format!("scheduler {scheduler} has no queue pair"))?;

            let descriptors = pair
                .duplicate()
                .context("duplicating a queue pair's descriptors")?;
            let mapping =
                QueuePair::open(descriptors, true).context("mapping a queue pair's registers")?;
            registers.push((mapping, *index as usize));
        }

        if registers.is_empty() {
            bail!("no scheduler of the session lists group {}", group.0);
        }
        Ok(registers)
    }

    /// Ends the session: the epoch's workers have stopped, and the buffer pool does what it does
    /// for an engine that is gone.
    pub(crate) fn close(&self) -> anyhow::Result<()> {
        if self
            .inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none()
        {
            bail!("the session with the buffer pool is not open");
        }

        self.request_close()?;
        *self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner) = None;
        Ok(())
    }

    fn request_close(&self) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Close)
            .context("closing the session with the buffer pool")?
            .0
        {
            Response::Closed => Ok(()),
            other => Err(anyhow::Error::new(unexpected_response("close", &other))
                .context("closing the session with the buffer pool")),
        }
    }

    /// Opens a transfer session over every GPU of this host the deployment holds storage on, and
    /// returns it (`None` when it holds storage on none).
    pub(crate) fn open_transfers(&self) -> anyhow::Result<Option<u64>> {
        let usage = self
            .usage_raw(Vec::new())
            .map_err(|error| storage_error("reading the deployment's quotas", error))?;

        let gpus: Vec<[u8; 16]> = usage
            .quotas
            .iter()
            .filter(|quota| quota.deployment.as_deref() == Some(self.inner.deployment.as_str()))
            .filter(|quota| {
                quota
                    .reservations
                    .iter()
                    .any(|reservation| !reservation.epochs.is_empty())
            })
            .map(|quota| quota.gpu)
            .collect();
        if gpus.is_empty() {
            return Ok(None);
        }
        self.open_session_raw(gpus)
            .map(Some)
            .context("opening the deployment's transfer session")
    }

    /// Ends the transfer session [`Self::open_transfers`] opened: each GPU's context goes once
    /// no task holds it.
    pub(crate) fn close_transfers(&self, session: u64) -> anyhow::Result<()> {
        self.close_session_raw(session)
            .context("closing the deployment's transfer session")
    }

    /// Enables unsolicited server event delivery on this connection (clears any previous stop).
    pub(crate) fn enable_events(&self) {
        self.inner.transport.enable_events();
    }

    /// Blocks until the next unsolicited server event (`Event::Reclaim`, `Event::LiftReclaim`,
    /// `Event::LocalCopy`, etc.) arrives, [`Self::stop_events`] is called, or the connection
    /// closes. Never contends with concurrent RPCs on this connection.
    pub(crate) fn recv_event(&self) -> Option<Event> {
        self.inner.transport.recv_event()
    }

    /// Wakes any thread blocked in [`Self::recv_event`] promptly without closing the socket.
    pub(crate) fn stop_events(&self) {
        self.inner.transport.stop_events();
    }

    /// Queries `gpu`'s host-link rate, shared cache segments (`epochs.len() > 1`), and whether
    /// another epoch of this deployment holds reservations on `gpu` from this host's Storage
    /// Server in one `usage` round-trip.
    pub(crate) fn reclaim_gpu_info(&self, gpu: [u8; 16]) -> ReclaimGpuInfo {
        let Ok(usage) = self.usage_raw(vec![gpu]) else {
            return ReclaimGpuInfo::default();
        };
        let host_link_bytes_per_second = usage
            .quotas
            .iter()
            .find(|quota| quota.gpu == gpu && quota.host_link_bytes_per_second.is_some())
            .and_then(|quota| quota.host_link_bytes_per_second);
        let quota = self.of_deployment(gpu, usage.quotas);
        let has_other_epoch = quota
            .reservations
            .iter()
            .any(|r| r.epochs.iter().any(|&e| e != self.inner.epoch));
        let shared_cache_segments = quota
            .reservations
            .into_iter()
            .filter(|r| r.tag == StorageTag::CacheSegment && r.epochs.len() > 1)
            .filter_map(|r| r.segment)
            .collect();
        ReclaimGpuInfo {
            host_link_bytes_per_second,
            shared_cache_segments,
            has_other_epoch,
        }
    }

    /// Reports that this head's reclaim pass for `gpu` failed with `reason` on its Storage
    /// Server connection (`Request::ReclaimFailed`).
    pub(crate) fn reclaim_failed(&self, gpu: [u8; 16], reason: &str) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::ReclaimFailed {
                gpu,
                reason: reason.to_owned(),
            })
            .context("reporting a failed GPU reclaim to the Storage Server")?
            .0
        {
            Response::ReclaimNoted => Ok(()),
            other => Err(
                anyhow::Error::new(unexpected_response("reclaim_failed", &other))
                    .context("reporting a failed GPU reclaim to the Storage Server"),
            ),
        }
    }

    /// States the release plan of this head's epoch on `gpu` (`Request::ReleasePlan`),
    /// answering `Event::DescribeRelease`: its objects in the order they are released, each with
    /// its exact bytes and the requests that hold it; `complete` when they are every object the
    /// epoch can release before it retires; and `lends`, the requests whose standing lends no
    /// object names, which keep the epoch from retiring until they are handed over.
    pub(crate) fn release_plan(
        &self,
        gpu: [u8; 16],
        steps: Vec<storage::protocol::ReleaseStep>,
        complete: bool,
        lends: Vec<storage::protocol::RequestKey>,
    ) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::ReleasePlan {
                gpu,
                steps,
                complete,
                lends,
            })
            .context("stating a release plan to the Storage Server")?
            .0
        {
            Response::ReclaimNoted => Ok(()),
            other => Err(
                anyhow::Error::new(unexpected_response("release_plan", &other))
                    .context("stating a release plan to the Storage Server"),
            ),
        }
    }

    /// Reports that the Storage Server's command `command` on `gpu` (`Event::Release` or
    /// `Event::Hand`) is done (`Request::CommandDone`).
    pub(crate) fn command_done(&self, gpu: [u8; 16], command: u64) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::CommandDone { gpu, command })
            .context("reporting a done command to the Storage Server")?
            .0
        {
            Response::ReclaimNoted => Ok(()),
            other => Err(
                anyhow::Error::new(unexpected_response("command_done", &other))
                    .context("reporting a done command to the Storage Server"),
            ),
        }
    }

    /// Reports reclaim progress or exhaustion for `gpu` on this head's Storage Server connection.
    pub(crate) fn reclaimed(&self, gpu: [u8; 16], exhausted: bool) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Reclaimed { gpu, exhausted })
            .context("reporting GPU reclaim status to the Storage Server")?
            .0
        {
            Response::ReclaimNoted => Ok(()),
            other => Err(anyhow::Error::new(unexpected_response("reclaimed", &other))
                .context("reporting GPU reclaim status to the Storage Server")),
        }
    }

    /// States that every rank that maps the device region `region` created the storages of
    /// `segments`, each `(segment, first, units)` of the region's memory space.
    pub(crate) fn grant(
        &self,
        region: &str,
        segments: &[(Segment, u32, u32)],
    ) -> anyhow::Result<()> {
        let mut rest = segments;
        while let Some(&(head, first, _)) = rest.first() {
            // The run: the segments that each start where the one before it ends.
            let mut end = first;
            let length = rest
                .iter()
                .take_while(|&&(_, from, units)| {
                    let next = from == end;
                    end = from.saturating_add(units);
                    next
                })
                .count();
            let (run, after) = rest.split_at(length);
            let units: Vec<(Segment, u32)> = run
                .iter()
                .map(|&(segment, _, units)| (segment, units))
                .collect();
            if let Some((&(segment, count), following)) = units.split_first() {
                match self
                    .inner
                    .transport
                    .request(&Request::Grant {
                        region: region.to_owned(),
                        segment,
                        first,
                        units: count,
                        following: following.to_vec(),
                    })
                    .with_context(|| {
                        format!(
                            "granting {} segments of region {region} from segment {}/{}",
                            run.len(),
                            head.epoch,
                            head.ordinal
                        )
                    })?
                    .0
                {
                    Response::Granted => {}
                    other => {
                        return Err(anyhow::Error::new(unexpected_response("grant", &other))
                            .context(format!(
                                "granting {} segments of region {region} from segment {}/{}",
                                run.len(),
                                head.epoch,
                                head.ordinal
                            )));
                    }
                }
            }

            let run_end = end;
            self.change_table(region, |table| {
                table.retain(|&(held, from, count)| {
                    let overlaps = from < run_end && first < from.saturating_add(count);
                    let same_seg = run.iter().any(|&(seg, _, _)| seg == held);
                    !overlaps && !same_seg
                });
                let at = table.partition_point(|(_, from, _)| *from < first);
                table.splice(at..at, run.iter().copied());
            });
            rest = after;
        }
        Ok(())
    }

    /// Reads the authoritative segment table currently held by the Storage Server buffer pool for
    /// the memory space of device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_segments(&self, region: &str) -> anyhow::Result<Segments> {
        Ok(self.server_region_state(region)?.0)
    }

    /// Reads the authoritative segment table, minimum mapped units of any other open session
    /// sharing `region`, and open session count currently held by the Storage Server buffer pool
    /// for device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_region_state(
        &self,
        region: &str,
    ) -> anyhow::Result<(Segments, Option<u32>, Option<u32>)> {
        match self
            .inner
            .transport
            .request(&Request::Segments {
                region: region.to_owned(),
                tail: None,
            })
            .with_context(|| format!("reading the authoritative state of region {region}"))?
            .0
        {
            Response::Segments {
                segments,
                peer_mapped_units,
                sessions,
            } => Ok((segments, peer_mapped_units, sessions)),
            other => Err(
                anyhow::Error::new(unexpected_response("segments", &other)).context(format!(
                    "reading the authoritative state of region {region}"
                )),
            ),
        }
    }

    /// The pool owns the page-to-block mapping. An ordinary segment
    /// answer from a peer without this query provides no such mapping.
    pub(crate) fn cached_blocks(
        &self,
        region: &str,
        tail: storage::protocol::TailPages,
    ) -> anyhow::Result<Vec<storage::protocol::CachedBlock>> {
        let request = Request::Segments {
            region: region.to_owned(),
            tail: Some(tail),
        };
        Ok(self
            .inner
            .transport
            .request(&request)?
            .0
            .into_cached_blocks()?)
    }

    /// Queries the authoritative region state for dual-arena pair `(rw_name, ro_name)` under a
    /// dedicated per-client serialization lock and stamps the observation with a strictly
    /// monotonic mirror version (`>= 1`).
    ///
    /// Serializes only dual-pair session queries against each other (never blocks unrelated
    /// Storage Server RPCs, the scheduler loop, or worker steps) so out-of-order delivery to the
    /// scheduler's lock-free mirror can never overwrite newer session counts with stale ones.
    pub(crate) fn dual_region_states_versioned(
        &self,
        rw_name: &str,
        ro_name: &str,
    ) -> anyhow::Result<DualRegionStates> {
        let mut seq = service::lock(&self.inner.dual_sessions_seq);
        let (_, _, rw_sessions) = self.server_region_state(rw_name)?;
        let (_, ro_active, ro_sessions) = self.server_region_state(ro_name)?;
        *seq = seq.saturating_add(1);
        Ok(DualRegionStates {
            rw_sessions,
            ro_sessions,
            ro_active,
            version: *seq,
        })
    }

    /// Replaces the local cached segment table for the memory space of `region` with `entries`
    /// without issuing a Storage Server RPC (used to sync the head's view to what its ranks map).
    pub(crate) fn set_local_table(&self, region: &str, entries: Segments) {
        self.change_table(region, |table| {
            *table = entries.clone();
        });
    }

    /// Removes `segment` from the local cached segment table of `region`'s memory space without
    /// issuing a Storage Server withdrawal.
    pub(crate) fn remove_local_segment(&self, region: &str, segment: Segment) {
        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
    }

    /// States that the ranks are about to release the storages of `segment` of the memory space
    /// of the device region `region`.
    pub(crate) fn withdraw(&self, region: &str, segment: Segment) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Withdraw {
                region: region.to_owned(),
                segment,
            })
            .with_context(|| {
                format!(
                    "withdrawing segment {}/{} of region {region}",
                    segment.epoch, segment.ordinal
                )
            })?
            .0
        {
            Response::Withdrawn => {}
            other => {
                return Err(
                    anyhow::Error::new(unexpected_response("withdraw", &other)).context(format!(
                        "withdrawing segment {}/{} of region {region}",
                        segment.epoch, segment.ordinal
                    )),
                );
            }
        }

        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
        Ok(())
    }

    /// Applies `change` to the segment table of the memory space of the region named `region`.
    fn change_table(&self, region: &str, change: impl Fn(&mut Segments)) {
        let mut guard = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let Some((layout, opened)) = guard.as_mut() else {
            return;
        };
        let Some(space) = layout
            .regions
            .iter()
            .find(|stated| stated.name == region)
            .map(|stated| stated.space.clone())
        else {
            return;
        };

        let tables = layout.regions.iter().zip(opened.segments.iter_mut());
        for (_, table) in tables.filter(|(stated, _)| stated.space == space) {
            change(table);
        }
    }

    /// States where part `part` of the units of the device region `region` lies in the device
    /// memory `memory`, for its rank of the host whose Storage Server listens at `endpoint`.
    pub(crate) fn place_remote(
        &self,
        region: &str,
        memory: &str,
        part: u32,
        (endpoint, layout): (&str, Option<UnitLayout>),
        runs: &[UnitRun],
    ) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::PlaceRemote {
                region: region.to_owned(),
                memory: memory.to_owned(),
                part,
                endpoint: endpoint.to_owned(),
                runs: runs.to_vec(),
                layout,
            })
            .with_context(|| {
                format!("placing part {part} of {endpoint} in region {region} of memory {memory}")
            })?
            .0
        {
            Response::Placed => Ok(()),
            other => Err(
                anyhow::Error::new(unexpected_response("place remote", &other)).context(format!(
                    "placing part {part} of {endpoint} in region {region} of memory {memory}"
                )),
            ),
        }
    }

    /// Opens, on a peer's host, the session of the host regions of `layout`.
    pub(crate) fn open_hosts(&self, layout: &Open) -> anyhow::Result<()> {
        let mut host_regions = Vec::new();
        let mut host_indices: HashMap<u8, u8> = HashMap::new();
        for (idx, region) in layout.regions.iter().enumerate() {
            if region.tier == Medium::Host {
                let new_idx =
                    u8::try_from(host_regions.len()).context("host region count exceeds u8")?;
                let old_idx = u8::try_from(idx).context("region count exceeds u8")?;
                host_indices.insert(old_idx, new_idx);
                host_regions.push(region.clone());
            }
        }
        // Preserve the session's class table (remapping any pre-existing host-region index into
        // `host_regions`) so later switch-time `AttachHost` RPCs on this peer host can bind
        // temporary host regions to the exact classes required by `BufferPool::attach_host`.
        let classes: Vec<_> = layout
            .classes
            .iter()
            .map(|cls| {
                let mut remapped = cls.clone();
                remapped.host = cls
                    .host
                    .and_then(|(reg_idx, units)| host_indices.get(&reg_idx).map(|&i| (i, units)));
                remapped
            })
            .collect();
        let trajectory = if classes.is_empty() {
            0
        } else {
            layout.trajectory
        };
        let hosts = Open {
            regions: host_regions,
            classes,
            trajectory,
            groups: Vec::new(),
            schedulers: Vec::new(),
            ..layout.clone()
        };
        self.open(hosts).map(drop)
    }
}

/// A rank's parts of the buffer pool's regions.
impl StorageClient {
    /// States where the rank's part of the units of the device region `region` lies in the
    /// device memory `memory` its group addresses: `runs`, each field of a unit as the rank's
    /// cache planes hold it (`KvStorage::info`). A transfer or a store that touches the
    /// rank's units is turned into copies with it.
    ///
    /// # Errors
    ///
    /// The server's refusal or the connection's failure.
    pub(crate) fn place(
        &self,
        region: &str,
        memory: &str,
        part: u32,
        runs: &[UnitRun],
        layout: Option<UnitLayout>,
    ) -> Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Place {
                region: region.to_owned(),
                memory: memory.to_owned(),
                part,
                runs: runs.to_vec(),
                layout,
            })
            .map_err(|error| storage_error("placing the rank's units", error))?
            .0
        {
            Response::Placed => Ok(()),
            other => Err(storage_error(
                "placing the rank's units",
                unexpected_response("place", &other),
            )),
        }
    }

    /// Takes part `part` of the host region `region`: `bytes` of every unit, on `numa_node` when
    /// the server creates it.
    pub(crate) fn host_part(
        &self,
        region: &str,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<(u32, OwnedFd)> {
        match self
            .inner
            .transport
            .request(&Request::HostPart {
                region: region.to_owned(),
                part,
                bytes,
                numa_node,
            })
            .map_err(|error| storage_error("taking the rank's part of a host region", error))?
        {
            (Response::HostPart { units }, descriptors) => {
                let descriptor = descriptors.into_iter().next().ok_or_else(|| {
                    storage_error(
                        "taking the rank's part of a host region",
                        storage::Error::Protocol(
                            "a host region's part arrived without its memfd".into(),
                        ),
                    )
                })?;
                Ok((units, descriptor))
            }
            (other, _) => Err(storage_error(
                "taking the rank's part of a host region",
                unexpected_response("host part", &other),
            )),
        }
    }
}
