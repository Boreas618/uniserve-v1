//! The server's side of a KV migration import (`storage::runtime::Request::Import`): the spans
//! from a lender's blocks into the importing owner's, which a copy manifest of the two replicas'
//! layouts states (`arena`: other tensor-parallel degrees, block sizes or cache element types),
//! run as one pool task.
//!
//! - **A lender of this host** lends in this host's pool: its ranks' places are this server's,
//!   and the pool holds the blocks the task reads. A read and a push are the same copy here.
//! - **A lender of another host** is borrowed from its Storage Server
//!   ([`storage::protocol::Request::Borrow`]) by a helper, which keeps the connection, and with
//!   it the borrow, until the task's parts ended, then returns the lend
//!   ([`storage::protocol::Request::Return`]). The task ends well only once the lender
//!   acknowledged the return: a borrow whose connection failed meanwhile may have been revoked
//!   there and its blocks given again while the import read them. A read runs on the Transfer
//!   Server of each destination's host, which READs the lender's units; a push runs on the
//!   lender's host, whose Transfer Server WRITEs them into this host's units, which it reaches
//!   at the address the connection leaves this host from.
//!
//! Every import of a lend ends its lend once its task's parts ended, whatever its result: a lend
//! of this host by the pool ([`crate::buffer_pool::BufferPool::give_back`]) once the pool took
//! the task's end, one of another host by the helper's return before it. An import that reads a
//! running owner of this host's shared blocks (`ImportWork::lent` false, an update's pre-copy)
//! ends no lend.

use std::collections::BTreeMap;
use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use storage::client::Wait;
use storage::protocol::{Event, Lent, LentRank, Priority, Region, Span};
use storage::runtime::{Lender, OwnerId};
use storage::{Client, Result};

use super::arena;
use super::hosts::{self, Here};
use super::placement::Rank;
use super::polling::{Notice, Notifier};
use super::{Calibration, Dispatch, PoolTask, Running, Session, Sessions};
use crate::ClientId;
use crate::Secrets;
use crate::buffer_pool::{ImportWork, NamedPage};
use crate::server::{Handling, invalid, resource};

/// Receiver-side state for one active cross-host streaming follow (`Request::Import { follow: true }`),
/// opened ONCE by [`Sessions::start_follow_remote`] via `Request::Follow` and held until
/// `Output::StopFollowRemote` (after any in-flight batch transfer finishes).
pub(super) struct RemoteFollowState {
    endpoint: String,
    /// Lender's ranks by region and part, learned once from `Response::Following`.
    source: Sources,
    /// Cumulative committed pages announced by `Response::Following` and `Event::FollowBatch`,
    /// indexed by `(class, position)`.
    pages: BTreeMap<(u8, u32), Vec<NamedPage>>,
    /// Pipe stopping the single long-lived follow helper so it calls `Request::Return` once.
    stop: hosts::Stop,
    /// Set when `Output::StopFollowRemote` arrived while a batch transfer for this follow task
    /// was still in flight; released in `end_pool_parts` once the transfer finishes.
    pub(super) stop_requested: bool,
}

impl RemoteFollowState {
    pub(super) fn stop(self) {
        self.stop.stop();
    }

    pub(super) fn into_stop(self) -> hosts::Stop {
        self.stop
    }
}

/// The spans of an import, by the host whose Transfer Server runs them (`None` for this one).
type Tasks = BTreeMap<Option<String>, Vec<(Span, Here)>>;

/// The lender's ranks of each region its lent blocks lie in, by part.
type Sources = BTreeMap<String, BTreeMap<u32, Rank>>;

/// One block of an import.
struct ImportPage {
    class: u8,
    /// The block's position in its class's table.
    position: u32,
    /// The lent blocks it reads, each with its position in the lender's table.
    reads: Vec<(u32, Vec<NamedPage>)>,
    /// The importing owner's pages of the block.
    destination: Vec<NamedPage>,
}

impl ImportPage {
    /// The pages of the block's reads that name the region they lie in.
    fn read_pages(&self) -> &[NamedPage] {
        self.reads
            .first()
            .map_or(&[], |(_, pages)| pages.as_slice())
    }
}

/// When the stages of one import ended, from its start ([`Sessions::start_import`]): the
/// borrow of the lend of another host, the plan of its spans, their submission to the Transfer
/// Servers (this host's, which registers the storage it has not registered yet with the
/// transport before it copies, and the helpers of other hosts), the end of every part's copies,
/// and the task's end (after the lender of another host acknowledged the lend's return). The
/// import's logs state them in milliseconds; nothing decides by them.
#[derive(Debug)]
pub(super) struct ImportClock {
    started: Instant,
    /// When the helper borrowed the lend of another host; `None` for a lend of this host.
    borrowed: Option<Duration>,
    /// How long the plan of the import's spans took.
    planned: Option<Duration>,
    /// The spans planned.
    spans: usize,
    /// What the planned copies cost.
    cost: Cost,
    /// When the spans were submitted.
    submitted: Option<Duration>,
    /// When every part's copies ended.
    copied: Option<Duration>,
}

/// What an import's copies cost, summed over its pairs of regions ([`arena::Plan`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cost {
    /// The bytes the copies move.
    moved: u64,
    /// The fewest bytes any copies could move.
    minimum: u64,
    /// The seconds the copies take at least at the calibrated rates.
    bound: f64,
}

/// `duration` in whole milliseconds; `None` for a stage that did not take place.
fn ms(duration: Option<Duration>) -> Option<u64> {
    duration.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
}

impl ImportClock {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            borrowed: None,
            planned: None,
            spans: 0,
            cost: Cost::default(),
            submitted: None,
            copied: None,
        }
    }

    /// The helper borrowed the lend of another host.
    fn mark_borrowed(&mut self) {
        self.borrowed = Some(self.started.elapsed());
    }

    /// The import's spans were planned in `duration`, their copies costing `cost`.
    fn mark_planned(&mut self, duration: Duration, spans: usize, cost: Cost) {
        self.planned = Some(duration);
        self.spans = spans;
        self.cost = cost;
    }

    /// The spans were submitted: logs the stages so far of the import `number` of
    /// `deployment`.
    pub(super) fn submitted(&mut self, deployment: &str, number: u64) {
        self.submitted = Some(self.started.elapsed());
        tracing::info!(
            deployment,
            import = number,
            spans = self.spans,
            borrowed_ms = ms(self.borrowed),
            plan_ms = ms(self.planned),
            submitted_ms = ms(self.submitted),
            "a migration import is submitted"
        );
    }

    /// Every part's copies ended.
    pub(super) fn copied(&mut self) {
        self.copied = Some(self.started.elapsed());
    }

    /// The import `number` of `deployment` ended, having copied everything when `ok`: logs
    /// each stage's end since its start, and what its copies cost against their bounds: the
    /// bytes moved and the fewest any copies could move, the copies' duration from their
    /// submission to their end and the least the calibrated rates allow.
    pub(super) fn ended(&self, deployment: &str, number: u64, ok: bool) {
        let copy = self
            .copied
            .zip(self.submitted)
            .map(|(copied, submitted)| copied.saturating_sub(submitted));
        tracing::info!(
            deployment,
            import = number,
            ok,
            spans = self.spans,
            moved_bytes = self.cost.moved,
            minimum_bytes = self.cost.minimum,
            copy_ms = copy.map(|copy| copy.as_secs_f64() * 1e3),
            bound_ms = self.cost.bound * 1e3,
            borrowed_ms = ms(self.borrowed),
            plan_ms = ms(self.planned),
            submitted_ms = ms(self.submitted),
            copied_ms = ms(self.copied),
            ended_ms = ms(Some(self.started.elapsed())),
            "a migration import ended"
        );
    }
}

impl Sessions {
    /// An import of the pool task `task` of `session` starts ([`ImportWork`]), its copies planned
    /// by this host's `calibration`.
    pub(super) fn start_import(
        &mut self,
        session: Session,
        task: PoolTask,
        work: ImportWork,
        calibration: Calibration<'_>,
    ) -> Option<Dispatch> {
        let number = self.next;
        self.next += 1;
        let mut running = Running::new(session.clone(), task, Vec::new());
        running.import = Some(ImportClock::new());
        let lender = work.lender.clone();
        // A lend of this host ends once the task ended; an import that read a running owner's
        // shared blocks (an update's pre-copy) ends no lend, and must not end the one that owner
        // may stand in by then.
        if lender.endpoint.is_none() && work.lent {
            running.lend = Some((lender.session, lender.owner));
        }
        self.running.insert(number, running);

        match &lender.endpoint {
            None => match self.import_local(&session, number, &work, calibration) {
                Ok(Some(dispatch)) => Some(dispatch),
                Ok(None) => {
                    self.end_pool_task(number, true);
                    None
                }
                Err(LocalImportError::PreCopyOwnerGone(reason)) => {
                    // During live pre-copy (`!work.lent`), the predecessor request can finish
                    // naturally between `Owners` listing and `Import` execution; there will be no
                    // continuation for it at the switch, so this is a benign race rather than a
                    // handoff error.
                    tracing::debug!(
                        deployment = session.0,
                        epoch = session.1,
                        queue = ?task.0,
                        request = ?task.1,
                        lender_session = work.lender.session,
                        lender_owner = work.lender.owner.0,
                        %reason,
                        "a pre-copy import skipped because the live predecessor owner already ended"
                    );
                    self.end_pool_task(number, false);
                    None
                }
                Err(LocalImportError::Refused(reason)) => {
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                    None
                }
            },
            Some(endpoint) => {
                if !work.follow && work.pages.is_empty() {
                    // Every prompt block was already streamed locally; return the remote lender's
                    // standing lend over the peer control connection without copying any bytes.
                    if let Err(reason) = self.return_remote_lend(&session, number, endpoint, work) {
                        tracing::warn!(
                            deployment = session.0,
                            endpoint,
                            %reason,
                            "cannot start helper to return zero-copy remote lend"
                        );
                        self.end_pool_task(number, true);
                    }
                    return None;
                }
                let transport = storage::runtime::transport_from_code(work.transport);
                if !self.transports.contains(&transport) {
                    let reason = format!(
                        "the import crosses hosts by {transport:?}, which this host's \
                         `storage_config.handoff_transports` does not list"
                    );
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                    return None;
                }
                if work.follow {
                    // Streaming cross-host follow reuses the single borrow opened by
                    // `FollowRemote` without issuing per-batch `Request::Borrow`/`Return`.
                    return self.import_remote_follow(
                        &session,
                        task,
                        number,
                        endpoint,
                        &work,
                        calibration,
                    );
                }
                if let Err(reason) = self.borrow_remote(&session, number, endpoint, work.clone()) {
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                }
                None
            }
        }
    }

    /// Plans and dispatches one streaming follow batch from the cached single-borrow remote
    /// follow state opened by [`Self::start_follow_remote`], at `Priority::Warming`.
    fn import_remote_follow(
        &mut self,
        session: &Session,
        task: PoolTask,
        number: u64,
        endpoint: &str,
        work: &ImportWork,
        calibration: Calibration<'_>,
    ) -> Option<Dispatch> {
        if work.pages.is_empty() {
            self.end_pool_task(number, true);
            return None;
        }
        let key = (session.0.clone(), task);
        let prepared: std::result::Result<(Sources, Vec<ImportPage>), String> = (|| {
            let state = self
                .remote_follows
                .get(&key)
                .ok_or_else(|| "the cross-host follow stream is no longer active".to_owned())?;
            let mut pages: Vec<ImportPage> = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let source = state
                    .pages
                    .get(&(*class, *position))
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "the follow stream at {} announced no page {position} of class {class}",
                            state.endpoint
                        )
                    })?;
                pages.push(ImportPage {
                    class: *class,
                    position: *position,
                    reads: vec![(*position, source)],
                    destination: destination.clone(),
                });
            }
            Ok((state.source.clone(), pages))
        })();
        let started = prepared.and_then(|(source, pages)| {
            let tasks = self.plan_import(
                number,
                session,
                work,
                (&source, &pages),
                (Some(endpoint), calibration),
            )?;
            Ok(self.prepare_transfer_with_heads(session, number, tasks, Priority::Warming, None))
        });
        match started {
            Ok(Some(dispatch)) => Some(dispatch),
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                refused(session, task, work, &reason);
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// The import from a lender of this host: its places are this server's.
    fn import_local(
        &mut self,
        session: &Session,
        number: u64,
        work: &ImportWork,
        calibration: Calibration<'_>,
    ) -> std::result::Result<Option<Dispatch>, LocalImportError> {
        if work.pages.is_empty() {
            return Ok(None);
        }
        let memory = work
            .lender_memory
            .as_deref()
            .ok_or_else(|| local_missing_lender(work.lent, "the lender's owner is gone"))?;
        let pages: Vec<ImportPage> = work
            .pages
            .iter()
            .map(|(class, position, destination, source)| ImportPage {
                class: *class,
                position: *position,
                reads: vec![(*position, source.clone())],
                destination: destination.clone(),
            })
            .collect();
        let lender_epoch = self
            .session_epoch(&session.0, work.lender.session)
            .ok_or_else(|| local_missing_lender(work.lent, "the lender's session is gone"))?;
        let mut source: Sources = BTreeMap::new();
        for page in &pages {
            let region = region_of(page.read_pages()).map_err(LocalImportError::Refused)?;
            if source.contains_key(&region) {
                continue;
            }
            let ranks = self
                .ranks(&session.0, Some(lender_epoch), &region, memory)
                .into_iter()
                .map(|(part, placed)| (part, placed.clone()))
                .collect();
            source.insert(region, ranks);
        }
        let tasks = self
            .plan_import(
                number,
                session,
                work,
                (&source, &pages),
                (None, calibration),
            )
            .map_err(LocalImportError::Refused)?;
        let priority = if work.follow {
            Priority::Warming
        } else {
            Priority::Request
        };
        let local_heads = if work.follow {
            // Streaming follow batches run on the Transfer Server at `Priority::Warming` so
            // `pre_copy_shares` paces them beneath active decode transfers.
            None
        } else {
            let dst_head = self
                .running
                .get(&number)
                .and_then(|running| self.session_head_client(&session.0, running.task.0.0));
            let lender_head = self.session_head_client(&session.0, work.lender.session);
            dst_head.zip(lender_head)
        };
        Ok(self.prepare_transfer_with_heads(session, number, tasks, priority, local_heads))
    }

    /// Returns a remote host's standing lend after a zero-page final import (every block of the
    /// prompt was already streamed by cross-host follow).
    fn return_remote_lend(
        &self,
        session: &Session,
        number: u64,
        endpoint: &str,
        work: ImportWork,
    ) -> std::result::Result<(), String> {
        return_at(
            (self.thread.notifier(), self.secrets.clone()),
            number,
            (endpoint.to_owned(), session.0.clone()),
            (work.lender.session, work.lender.owner.0),
        )
        .map_err(|error| format!("returning a zero-copy remote lend cannot start: {error}"))
    }

    /// The import from a lender of another host: a helper borrows the lend there
    /// ([`Self::borrowed`]) and returns it once the task ended.
    fn borrow_remote(
        &mut self,
        session: &Session,
        number: u64,
        endpoint: &str,
        work: ImportWork,
    ) -> std::result::Result<(), String> {
        let (release, released) = mpsc::channel();
        borrow_at(
            (self.thread.notifier(), self.secrets.clone()),
            number,
            (endpoint.to_owned(), session.0.clone()),
            work,
            released,
        )
        .map_err(|error| format!("the borrow of a handoff's lend cannot start: {error}"))?;
        if let Some(running) = self.running.get_mut(&number) {
            running.release = Some(release);
        }
        Ok(())
    }

    /// The helper of the import `number` borrowed its lend at the Storage Server at
    /// `endpoint` (`lent`), or could not: the import's spans run, planned by this host's
    /// `calibration`, or the task ends as failed.
    pub(super) fn borrowed(
        &mut self,
        number: u64,
        endpoint: &str,
        work: &ImportWork,
        lent: std::result::Result<Lent, String>,
        calibration: Calibration<'_>,
    ) -> Option<Dispatch> {
        let running = self.running.get_mut(&number)?;
        let session = running.session.clone();
        let task = running.task;
        if let Some(clock) = running.import.as_mut() {
            clock.mark_borrowed();
        }
        let started = lent.and_then(|lent| {
            if work.pages.is_empty() {
                return Ok(None);
            }
            let wanted = |class: u8, position: u32| {
                lent.pages
                    .iter()
                    .find(|(of, at, _)| *of == class && *at == position)
                    .map(|(.., pages)| pages.clone())
            };
            let mut pages: Vec<ImportPage> = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let source = wanted(*class, *position)
                    .ok_or_else(|| format!("the lend holds no page {position} of class {class}"))?;
                pages.push(ImportPage {
                    class: *class,
                    position: *position,
                    reads: vec![(*position, source)],
                    destination: destination.clone(),
                });
            }
            // A rank the lender's server states without a host is that server's.
            let mut source: Sources = BTreeMap::new();
            for LentRank {
                region,
                part,
                endpoint: at,
                runs,
                layout,
            } in &lent.ranks
            {
                let host = at.clone().or_else(|| Some(endpoint.to_owned()));
                source.entry(region.clone()).or_default().insert(
                    *part,
                    Rank {
                        endpoint: host,
                        runs: runs.clone(),
                        layout: layout.clone(),
                    },
                );
            }
            let tasks = self.plan_import(
                number,
                &session,
                work,
                (&source, &pages),
                (Some(endpoint), calibration),
            )?;
            Ok(self.prepare_transfer(&session, number, tasks, Priority::Request))
        });
        match started {
            Ok(Some(dispatch)) => Some(dispatch),
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                refused(&session, task, work, &reason);
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// [`Self::import_tasks`] for the import `number`, whose clock records how long the plan
    /// took and the spans it planned.
    fn plan_import(
        &mut self,
        number: u64,
        session: &Session,
        work: &ImportWork,
        (source, pages): (&Sources, &[ImportPage]),
        (lender, calibration): (Option<&str>, Calibration<'_>),
    ) -> std::result::Result<Tasks, String> {
        let planning = Instant::now();
        let (tasks, cost) =
            self.import_tasks(session, work, (source, pages), (lender, calibration))?;
        if let Some(clock) = self
            .running
            .get_mut(&number)
            .and_then(|running| running.import.as_mut())
        {
            clock.mark_planned(planning.elapsed(), tasks.values().map(Vec::len).sum(), cost);
        }
        Ok(tasks)
    }

    /// The spans of an import, by the host that runs them (each destination's host, reading the
    /// lender's units via receiver-side RDMA READ), with what their copies cost. `pages` are the
    /// import's blocks; `source` the lender's ranks by region and part; `lender` the host of the
    /// lender's server, `None` for this one.
    ///
    /// The blocks of each pair of regions, the lender's and the importer's, are copied through
    /// one copy manifest of the two sides' layouts, which every rank of both states of each
    /// class (`UnitLayout::paged`, [`arena::plan`]), planned by this host's `calibration`.
    ///
    /// # Errors
    ///
    /// A region a side placed no unit of; a class a rank of either side does not describe;
    /// whatever [`arena::plan`] refuses.
    fn import_tasks(
        &mut self,
        session: &Session,
        work: &ImportWork,
        (source, pages): (&Sources, &[ImportPage]),
        (_lender, calibration): (Option<&str>, Calibration<'_>),
    ) -> std::result::Result<(Tasks, Cost), String> {
        // The blocks of each pair of regions, the lender's and the importer's.
        let mut regions: BTreeMap<(String, String), Vec<&ImportPage>> = BTreeMap::new();
        for page in pages {
            let from = region_of(page.read_pages())?;
            let to = region_of(&page.destination)?;
            regions.entry((from, to)).or_default().push(page);
        }

        let transport = storage::runtime::transport_from_code(work.transport);
        let mut placed = Vec::new();
        let mut cost = Cost::default();
        for ((from_region, to_region), pages) in regions {
            let from_ranks = source
                .get(&from_region)
                .ok_or_else(|| format!("the lender placed no unit of {from_region}"))?;
            let to_ranks: BTreeMap<u32, Rank> = self
                .ranks(&session.0, Some(session.1), &to_region, &work.memory)
                .into_iter()
                .map(|(part, rank)| (part, rank.clone()))
                .collect();
            if from_ranks.is_empty() || to_ranks.is_empty() {
                return Err("a side of the handoff placed no unit".into());
            }

            // Each class's lent blocks and imported blocks, by position: a block the lend reads
            // for several of the import's is one block of the lender's.
            let mut blocks: BTreeMap<u8, arena::Blocks<'_>> = BTreeMap::new();
            for page in pages {
                let class = page.class;
                if let Some((part, _)) = from_ranks
                    .iter()
                    .chain(&to_ranks)
                    .find(|(_, rank)| arena::described(rank, class).is_none())
                {
                    return Err(format!(
                        "rank {part} of {from_region} or {to_region} describes no page of class                          {class}, which no copy manifest then states"
                    ));
                }
                let class_blocks = blocks.entry(class).or_insert_with(|| arena::Blocks {
                    class,
                    lent: BTreeMap::new(),
                    imported: BTreeMap::new(),
                });
                for (position, pages) in &page.reads {
                    class_blocks.lent.insert(*position, pages.as_slice());
                }
                class_blocks
                    .imported
                    .insert(page.position, page.destination.as_slice());
            }
            let blocks: Vec<arena::Blocks<'_>> = blocks.into_values().collect();
            // The import brings every position its blocks hold.
            let plan = arena::plan_cached(
                from_ranks,
                &to_ranks,
                &blocks,
                (u32::MAX, transport),
                calibration,
                &mut self.import_templates,
            )?;
            cost.moved += plan.moved;
            cost.minimum += plan.minimum;
            cost.bound += plan.bound;
            placed.extend(plan.spans);
        }

        let mut tasks = Tasks::new();
        for mut span in placed {
            // The host of a region another host's Storage Server holds; `None` for this host.
            let host = |region: &Region| match region {
                Region::Remote { endpoint, .. } => Some(endpoint.clone()),
                _ => None,
            };
            // Every import runs on each destination's host (receiver-side RDMA READ).
            let runs_on = host(&span.destination);
            let mut here = Here::Neither;
            let transport = storage::runtime::transport_from_code(work.transport);
            let mut name = |region: Region, destination: bool| match region {
                // The host that runs the span reaches its own region as its own.
                Region::Remote {
                    endpoint, region, ..
                } if runs_on.as_ref() == Some(&endpoint) => *region,
                remote @ Region::Remote { .. } => remote,
                // This host's storage, which the host that runs the span reaches by address,
                // unless the span runs here.
                region => {
                    if runs_on.is_some() && !destination {
                        here = Here::Source(transport);
                    }
                    region
                }
            };
            span.source = name(span.source, false);
            span.destination = name(span.destination, true);
            tasks.entry(runs_on).or_default().push((span, here));
        }
        Ok((tasks, cost))
    }

    /// See [`storage::protocol::Request::Follow`], from peer `id`: opens a single-borrow
    /// streaming follow of running owner `(session, owner)` and returns the lender's full region
    /// rank layout plus any already-committed blocks.
    pub(crate) fn follow_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let followed = self
            .thread
            .call(move |pools| pools.borrow_follow(&named, id, session, OwnerId(owner)))
            .map_err(resource)?;
        let Some((memory, blocks)) = followed else {
            return Err(invalid(&format!(
                "no running owner {owner} of session {session} stands to follow"
            )));
        };
        let lender_epoch = self.session_epoch(deployment, session);
        // Include all regions placed for the lender's memory so the follower can plan later
        // `Event::FollowBatch` blocks even when zero blocks were committed at follow start.
        let ranks: Vec<LentRank> = self
            .memory_ranks(deployment, lender_epoch, &memory)
            .into_iter()
            .map(|(region, part, rank)| LentRank {
                region,
                part,
                endpoint: rank.endpoint.clone(),
                runs: rank.runs.clone(),
                layout: rank.layout.clone(),
            })
            .collect();
        self.peer_follow_borrows
            .insert((id, deployment.to_owned(), session, owner));
        Ok(Handling::Response(
            storage::protocol::Response::Following {
                lent: Lent {
                    ranks,
                    pages: blocks,
                },
            },
            Vec::new(),
        ))
    }

    /// Opens the single-borrow remote follow helper for receiver follow task `task` of
    /// `deployment` (`Output::FollowRemote`).
    pub(super) fn start_follow_remote(
        &mut self,
        deployment: String,
        task: PoolTask,
        lender: Lender,
    ) {
        if self.draining_remote_follows {
            self.thread
                .send(move |pools| pools.follow_remote_ended(&deployment, task));
            return;
        }
        let Some(endpoint) = lender.endpoint else {
            self.thread
                .send(move |pools| pools.follow_remote_ended(&deployment, task));
            return;
        };
        let started = hosts::Stop::new().and_then(|(stop, stopped)| {
            follow_at(
                (self.thread.notifier(), self.secrets.clone()),
                (deployment.clone(), task),
                (endpoint.clone(), lender.session, lender.owner.0),
                stopped,
            )
            .map(|()| stop)
        });
        match started {
            Ok(stop) => {
                self.remote_follows.insert(
                    (deployment, task),
                    RemoteFollowState {
                        endpoint,
                        source: BTreeMap::new(),
                        pages: BTreeMap::new(),
                        stop,
                        stop_requested: false,
                    },
                );
            }
            Err(error) => {
                tracing::warn!(
                    deployment,
                    endpoint,
                    %error,
                    "a cross-host streaming follow helper cannot start"
                );
                self.thread
                    .send(move |pools| pools.follow_remote_ended(&deployment, task));
            }
        }
    }

    /// Records the initial `Response::Following` layout and committed blocks from `follow_at` and
    /// feeds initial positions into the receiver's buffer pool.
    pub(super) fn follow_remote_started(
        &mut self,
        deployment: String,
        task: PoolTask,
        endpoint: String,
        lent: std::result::Result<Lent, String>,
    ) {
        let key = (deployment.clone(), task);
        let Some(state) = self.remote_follows.get_mut(&key) else {
            return;
        };
        let lent = match lent {
            Ok(lent) => lent,
            Err(error) => {
                tracing::debug!(
                    deployment,
                    endpoint,
                    %error,
                    "cross-host streaming follow did not open; falling back to final import"
                );
                self.thread
                    .send(move |pools| pools.follow_remote_ended(&deployment, task));
                return;
            }
        };
        let mut source: Sources = BTreeMap::new();
        for LentRank {
            region,
            part,
            endpoint: at,
            runs,
            layout,
        } in lent.ranks
        {
            let host = at.or_else(|| Some(endpoint.clone()));
            source.entry(region).or_default().insert(
                part,
                Rank {
                    endpoint: host,
                    runs,
                    layout,
                },
            );
        }
        state.source = source;
        let mut positions = Vec::with_capacity(lent.pages.len());
        for (class, position, pages) in lent.pages {
            state.pages.insert((class, position), pages);
            positions.push((class, position));
        }
        if !positions.is_empty() {
            self.thread
                .send(move |pools| pools.follow_remote_batch(&deployment, task, positions));
        }
    }

    /// Caches newly announced remote follow pages and notifies the receiver's buffer pool.
    pub(super) fn follow_remote_batch(
        &mut self,
        deployment: String,
        task: PoolTask,
        pages: Vec<(u8, u32, Vec<NamedPage>)>,
    ) {
        let key = (deployment.clone(), task);
        let Some(state) = self.remote_follows.get_mut(&key) else {
            return;
        };
        let mut positions = Vec::with_capacity(pages.len());
        for (class, position, named) in pages {
            state.pages.insert((class, position), named);
            positions.push((class, position));
        }
        if !positions.is_empty() {
            self.thread
                .send(move |pools| pools.follow_remote_batch(&deployment, task, positions));
        }
    }

    /// Forwards lender completion / disconnect for a cross-host follow to the receiver's pool.
    pub(super) fn follow_remote_ended(&mut self, deployment: String, task: PoolTask) {
        self.thread
            .send(move |pools| pools.follow_remote_ended(&deployment, task));
    }

    /// Ends the single cross-host follow borrow once no batch transfer for `(deployment, task)`
    /// is still in flight (deferring release until `end_pool_parts` if a batch is running).
    pub(super) fn stop_follow_remote(&mut self, deployment: String, task: PoolTask) {
        let in_flight = self
            .running
            .values()
            .any(|running| running.session.0 == deployment && running.task == task);
        let key = (deployment, task);
        if in_flight {
            if let Some(state) = self.remote_follows.get_mut(&key) {
                state.stop_requested = true;
            }
        } else if let Some(state) = self.remote_follows.remove(&key) {
            state.stop();
        }
    }

    /// See [`storage::protocol::Request::Borrow`], from the peer `id`.
    pub(crate) fn borrow_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let borrowed = self
            .thread
            .call(move |pools| pools.borrow(&named, id, session, OwnerId(owner)))
            .map_err(resource)?;
        let Some((memory, blocks)) = borrowed else {
            return Err(invalid(&format!(
                "no lend of owner {owner} of session {session} stands"
            )));
        };
        // The other host's server places the lent pages by their bytes in the places this host's
        // ranks state, laid out as their layouts state.
        let regions: std::collections::BTreeSet<String> = blocks
            .iter()
            .flat_map(|(.., pages)| pages.iter().map(|(region, ..)| region.clone()))
            .collect();
        let lender_epoch = self.session_epoch(deployment, session);
        let ranks = regions
            .iter()
            .flat_map(|region| {
                self.ranks(deployment, lender_epoch, region, &memory)
                    .into_iter()
                    .map(|(part, rank)| LentRank {
                        region: region.clone(),
                        part,
                        endpoint: rank.endpoint.clone(),
                        runs: rank.runs.clone(),
                        layout: rank.layout.clone(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(Handling::Response(
            storage::protocol::Response::Borrowed {
                lent: Lent {
                    ranks,
                    pages: blocks,
                },
            },
            Vec::new(),
        ))
    }

    /// See [`storage::protocol::Request::Return`], from the peer `id`.
    ///
    /// A borrow opened via [`storage::protocol::Request::Follow`] releases only the peer's
    /// follow borrow without calling `give_back` on any subsequent `Lend` (which belongs to the
    /// final non-follow import).
    pub(crate) fn return_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let is_follow = self
            .peer_follow_borrows
            .remove(&(id, named.clone(), session, owner));
        self.thread.send(move |pools| {
            pools.release_borrows(&named, id, (session, OwnerId(owner)));
            if !is_follow {
                pools.give_back(&named, session, OwnerId(owner));
            }
        });
        Ok(Handling::Response(
            storage::protocol::Response::Returned,
            Vec::new(),
        ))
    }
}

/// Outcome of failing to plan a local import: distinguishes benign pre-copy races (a live
/// predecessor request finished before pre-copy started) from genuine lent handoff refusals.
#[derive(Debug, PartialEq, Eq)]
enum LocalImportError {
    PreCopyOwnerGone(&'static str),
    Refused(String),
}

/// Classifies a missing local lender owner/session by whether the import was a lent handoff
/// (`lent == true`, a genuine refusal) or an update pre-copy of a live owner (`lent == false`).
fn local_missing_lender(lent: bool, reason: &'static str) -> LocalImportError {
    if lent {
        LocalImportError::Refused(reason.to_owned())
    } else {
        LocalImportError::PreCopyOwnerGone(reason)
    }
}

/// Logs the refusal of the import of `session`'s pool task `task` (`work`), for `reason`. An
/// import moves a running request's positions to the importing owner, which then computes them
/// again: every refusal is a defect of the move, logged as an error with the request's task,
/// the lender's session and owner, and the reason (a missing region states it and both layouts,
/// [`arena::spans`]). The engine counts the failed import (`hlse_request_import_failures_total`).
fn refused(session: &Session, task: PoolTask, work: &ImportWork, reason: &str) {
    tracing::error!(
        deployment = session.0,
        epoch = session.1,
        queue = ?task.0,
        request = ?task.1,
        lender_session = work.lender.session,
        lender_owner = work.lender.owner.0,
        lender_endpoint = work.lender.endpoint.as_deref(),
        %reason,
        "a handoff's import is refused"
    );
}

/// The one region the pages of a block lie in.
fn region_of(pages: &[NamedPage]) -> std::result::Result<String, String> {
    let mut region: Option<&str> = None;
    for (name, ..) in pages {
        match region {
            Some(held) if held != name => {
                return Err(format!("a handoff's pages lie in {held} and {name}"));
            }
            _ => region = Some(name),
        }
    }
    region
        .map(str::to_owned)
        .ok_or_else(|| "a handoff's pages lie in no region".to_owned())
}

/// A helper that borrows the lend of `work.lender` at the Storage Server at `endpoint` for the
/// import `number` of `deployment` ([`Server::borrowed`]), over a connection that proves the
/// deployment's peer secret, as `secrets` states it, keeps the borrow until `release` fires,
/// which the task's end does once its parts all ended ([`Server::end_pool_task`]), then
/// returns the lend and reports whether the lender acknowledged it ([`Notice::Returned`]),
/// which ends the task. A `release` dropped unfired (the task quarantined) keeps the borrow
/// for as long as this process serves.
fn borrow_at(
    (notifier, secrets): (Notifier, Secrets),
    number: u64,
    (endpoint, deployment): (String, String),
    work: ImportWork,
    release: mpsc::Receiver<()>,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lend-borrow".into())
        .spawn(move || {
            let (session, owner) = (work.lender.session, work.lender.owner.0);
            let borrowed: Result<(Client, Lent)> = secrets
                .get(&deployment)
                .ok_or_else(|| {
                    storage::Error::Protocol(format!(
                        "no peer secret of {deployment} was stated, which the lender's server \
                         asks this host to prove"
                    ))
                })
                .and_then(|secret| Client::connect_peer(&endpoint, &deployment, &secret))
                .and_then(|mut client| {
                    let lent = client.borrow(deployment.clone(), session, owner)?;
                    Ok((client, lent))
                });
            let (client, lent) = match borrowed {
                Ok((client, lent)) => (Some(client), Ok(lent)),
                Err(error) => (
                    None,
                    Err(format!("borrowing the lend at {endpoint}: {error}")),
                ),
            };
            notifier.send(Notice::Borrowed {
                number,
                endpoint: endpoint.clone(),
                work,
                lent,
            });

            // The task's end, once its parts all ended, sends the word; the lend ends then. A
            // task quarantined, or gone, drops the sender, and a borrow it held for good is
            // returned by this process's end alone. The lender's acknowledgment of the return
            // shows that the borrow stood all along, so what the import read was lent.
            if release.recv().is_err() {
                return;
            }
            let returned = match client {
                Some(mut client) => match client.give_back(deployment, session, owner) {
                    Ok(()) => true,
                    Err(error) => {
                        tracing::warn!(endpoint, %error, "returning a handoff's lend failed");
                        false
                    }
                },
                None => false,
            };
            notifier.send(Notice::Returned { number, returned });
        })?;
    Ok(())
}

/// Helper thread returning a remote host's standing lend (`Request::Return`) for a zero-page
/// final import after streaming follow already copied every prompt block locally.
fn return_at(
    (notifier, secrets): (Notifier, Secrets),
    number: u64,
    (endpoint, deployment): (String, String),
    (session, owner): (u32, u64),
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lend-return".into())
        .spawn(move || {
            let result = secrets
                .get(&deployment)
                .ok_or_else(|| {
                    storage::Error::Protocol(format!(
                        "no peer secret of {deployment} was stated, which the lender's server \
                         asks this host to prove"
                    ))
                })
                .and_then(|secret| Client::connect_peer(&endpoint, &deployment, &secret))
                .and_then(|mut client| client.give_back(deployment, session, owner));
            if let Err(error) = result {
                tracing::warn!(
                    endpoint,
                    session,
                    owner,
                    %error,
                    "returning a zero-copy remote lend failed; decode already holds every block"
                );
            }
            // Decode already holds every prompt block locally from streaming follow, so the
            // zero-page final import still completes even if the remote lender already exited.
            notifier.send(Notice::Returned {
                number,
                returned: true,
            });
        })?;
    Ok(())
}

/// Long-lived helper thread for one cross-host streaming follow (`Output::FollowRemote`):
/// connects ONCE to `endpoint`, opens ONE borrow via `Client::follow`, pumps `Event::FollowBatch`
/// and `Event::FollowEnded` notices to the main loop, and sends ONE `Client::give_back` only
/// after `stop` fires (when `Output::StopFollowRemote` signals no batch transfer reads it).
fn follow_at(
    (notifier, secrets): (Notifier, Secrets),
    (deployment, task): (String, PoolTask),
    (endpoint, session, owner): (String, u32, u64),
    stop: OwnedFd,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lend-follow".into())
        .spawn(move || {
            let opened: Result<(Client, Lent)> = secrets
                .get(&deployment)
                .ok_or_else(|| {
                    storage::Error::Protocol(format!(
                        "no peer secret of {deployment} was stated, which the lender's server \
                         asks this host to prove"
                    ))
                })
                .and_then(|secret| Client::connect_peer(&endpoint, &deployment, &secret))
                .and_then(|mut client| {
                    let lent = client.follow(deployment.clone(), session, owner)?;
                    Ok((client, lent))
                });
            let mut client = match opened {
                Ok((client, lent)) => {
                    notifier.send(Notice::FollowRemoteStarted {
                        deployment: deployment.clone(),
                        task,
                        endpoint: endpoint.clone(),
                        lent: Ok(lent),
                    });
                    client
                }
                Err(error) => {
                    notifier.send(Notice::FollowRemoteStarted {
                        deployment,
                        task,
                        endpoint: endpoint.clone(),
                        lent: Err(format!("following the owner at {endpoint}: {error}")),
                    });
                    return;
                }
            };

            let mut lender_ended = false;
            let mut connection_broken = false;
            loop {
                match client.wait_next_event(Some(stop.as_fd()), None) {
                    Ok(Wait::Done((
                        Event::FollowBatch {
                            session: s,
                            owner: o,
                            pages,
                            ..
                        },
                        _,
                    ))) if s == session && o == owner => {
                        notifier.send(Notice::FollowRemoteBatch {
                            deployment: deployment.clone(),
                            task,
                            pages,
                        });
                    }
                    Ok(Wait::Done((
                        Event::FollowEnded {
                            session: s,
                            owner: o,
                            ..
                        },
                        _,
                    ))) if s == session && o == owner => {
                        lender_ended = true;
                        notifier.send(Notice::FollowRemoteEnded {
                            deployment: deployment.clone(),
                            task,
                        });
                        break;
                    }
                    Ok(Wait::Done(_)) | Ok(Wait::TimedOut) => {}
                    Ok(Wait::Interrupted) => break,
                    Err(error) => {
                        tracing::warn!(
                            endpoint,
                            %error,
                            "cross-host streaming follow connection ended before completion"
                        );
                        connection_broken = true;
                        notifier.send(Notice::FollowRemoteEnded {
                            deployment: deployment.clone(),
                            task,
                        });
                        break;
                    }
                }
            }

            // If the lender finished committing while the final batch may still be reading over
            // RDMA, keep the borrow open until `StopFollowRemote` signals `stop`.
            if lender_ended && !connection_broken {
                let mut fds = [::service::readable_fd(stop.as_raw_fd())];
                let _ = ::service::wait_ready(&mut fds, None);
            }
            if !connection_broken && let Err(error) = client.give_back(deployment, session, owner) {
                tracing::warn!(endpoint, %error, "returning a cross-host follow borrow failed");
            }
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_local_lender_distinguishes_precopy_race_from_lent_handoff_refusal() {
        assert_eq!(
            local_missing_lender(false, "the lender's owner is gone"),
            LocalImportError::PreCopyOwnerGone("the lender's owner is gone")
        );
        assert_eq!(
            local_missing_lender(false, "the lender's session is gone"),
            LocalImportError::PreCopyOwnerGone("the lender's session is gone")
        );
        assert_eq!(
            local_missing_lender(true, "the lender's owner is gone"),
            LocalImportError::Refused("the lender's owner is gone".to_owned())
        );
        assert_eq!(
            local_missing_lender(true, "the lender's session is gone"),
            LocalImportError::Refused("the lender's session is gone".to_owned())
        );
    }
}
