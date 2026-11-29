//! The server's side of a handoff's import (`storage::runtime::Request::Import`): the spans
//! from a lender's units into the importing owner's, which reshard the pages between the two
//! replicas' tensor-parallel layouts (`handoff` for whole-unit pages, `arena` for pages of a
//! device arena), run as one pool task.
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
//! Every import ends its lend once its task's parts ended, whatever its result: a lend of this
//! host by the pool ([`crate::buffer_pool::BufferPool::give_back`]) once the pool took the
//! task's end, one of another host by the helper's return before it.

use std::collections::BTreeMap;
use std::io;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use evoserve::kv::Transport;
use storage::protocol::{Lent, LentRank, Region, Span};
use storage::runtime::OwnerId;
use storage::{Client, Result};

use super::arena;
use super::handoff::{self, Page, Rank};
use super::hosts::Here;
use super::polling::{Notice, Notifier};
use super::{Dispatch, PoolTask, Running, Session, Sessions};
use crate::ClientId;
use crate::buffer_pool::{ImportWork, NamedPage, NamedRun};
use crate::server::peers::Secrets;
use crate::server::{Handling, invalid, resource};

/// The spans of an import, by the host whose Transfer Server runs them (`None` for this one).
type Tasks = BTreeMap<Option<String>, Vec<(Span, Here)>>;

/// The lender's ranks of each region its lent blocks lie in, by part.
type Sources = BTreeMap<String, BTreeMap<u32, Rank>>;

/// One page of an import: its class, the lender's pages and the importing owner's, and the
/// lender's runs of whole units when its pages cover whole units, which a resharded class
/// reads.
type ImportPage = (u8, Vec<NamedPage>, Vec<NamedPage>, Option<Vec<NamedRun>>);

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
    /// When the spans were submitted.
    submitted: Option<Duration>,
    /// When every part's copies ended.
    copied: Option<Duration>,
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
            submitted: None,
            copied: None,
        }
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
            "a handoff's import is submitted"
        );
    }

    /// Every part's copies ended.
    pub(super) fn copied(&mut self) {
        self.copied = Some(self.started.elapsed());
    }

    /// The import `number` of `deployment` ended, having copied everything when `ok`: logs
    /// each stage's end since its start.
    pub(super) fn ended(&self, deployment: &str, number: u64, ok: bool) {
        tracing::info!(
            deployment,
            import = number,
            ok,
            spans = self.spans,
            borrowed_ms = ms(self.borrowed),
            plan_ms = ms(self.planned),
            submitted_ms = ms(self.submitted),
            copied_ms = ms(self.copied),
            ended_ms = ms(Some(self.started.elapsed())),
            "a handoff's import ended"
        );
    }
}

impl Sessions {
    /// An import of the pool task `task` of `session` starts ([`ImportWork`]).
    pub(super) fn start_import(
        &mut self,
        session: Session,
        task: PoolTask,
        work: ImportWork,
    ) -> Option<Dispatch> {
        let number = self.next;
        self.next += 1;
        let mut running = Running::new(session.clone(), task, Vec::new());
        running.import = Some(ImportClock::new());
        let lender = work.lender.clone();
        if lender.endpoint.is_none() {
            running.lend = Some((lender.session, lender.owner));
        }
        self.running.insert(number, running);

        match &lender.endpoint {
            None => match self.import_local(&session, number, &work) {
                Ok(Some(dispatch)) => Some(dispatch),
                Ok(None) => {
                    self.end_pool_task(number, true);
                    None
                }
                Err(reason) => {
                    tracing::warn!(deployment = session.0, %reason, "a handoff's import cannot run");
                    self.end_pool_task(number, false);
                    None
                }
            },
            Some(endpoint) => {
                let transport = storage::runtime::transport_from_code(work.transport);
                if !self.transports.contains(&transport) {
                    let reason = format!(
                        "the import crosses hosts by {transport:?}, which this host's \
                         `storage_config.handoff_transports` does not list"
                    );
                    tracing::warn!(deployment = session.0, %reason, "a handoff's import cannot run");
                    self.end_pool_task(number, false);
                    return None;
                }
                if let Err(reason) = self.borrow_remote(&session, number, endpoint, work) {
                    tracing::warn!(deployment = session.0, %reason, "a handoff's import cannot run");
                    self.end_pool_task(number, false);
                }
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
    ) -> std::result::Result<Option<Dispatch>, String> {
        if work.pages.is_empty() {
            return Ok(None);
        }
        let memory = work
            .lender_memory
            .as_deref()
            .ok_or("the lender's owner is gone")?;
        let deployment = session.0.as_str();
        let pages: Vec<ImportPage> = work
            .pages
            .iter()
            .map(|(class, _, destination, source)| {
                let runs = self.runs(deployment, source).ok();
                (*class, source.clone(), destination.clone(), runs)
            })
            .collect();
        let mut source: Sources = BTreeMap::new();
        for (_, from, ..) in &pages {
            let region = region_of(from)?;
            let ranks = self
                .ranks(&session.0, &region, memory)
                .into_iter()
                .map(|(part, placed)| (part, placed.clone()))
                .collect();
            source.insert(region, ranks);
        }
        let tasks = self.plan_import(number, session, work, &source, &pages, None)?;
        Ok(self.prepare_transfer(session, number, tasks))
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
    /// `endpoint` (`lent`), or could not: the import's spans run, or the task ends as failed.
    pub(super) fn borrowed(
        &mut self,
        number: u64,
        endpoint: &str,
        work: &ImportWork,
        lent: std::result::Result<Lent, String>,
    ) -> Option<Dispatch> {
        let running = self.running.get_mut(&number)?;
        let session = running.session.clone();
        if let Some(clock) = running.import.as_mut() {
            clock.borrowed = Some(clock.started.elapsed());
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
            let units = |class: u8, position: u32| {
                lent.blocks
                    .iter()
                    .find(|(of, at, _)| *of == class && *at == position)
                    .map(|(.., runs)| runs.clone())
            };
            let mut pages: Vec<ImportPage> = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let source = wanted(*class, *position)
                    .ok_or_else(|| format!("the lend holds no page {position} of class {class}"))?;
                pages.push((
                    *class,
                    source,
                    destination.clone(),
                    units(*class, *position),
                ));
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
            let tasks =
                self.plan_import(number, &session, work, &source, &pages, Some(endpoint))?;
            Ok(self.prepare_transfer(&session, number, tasks))
        });
        match started {
            Ok(Some(dispatch)) => Some(dispatch),
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                tracing::warn!(deployment = session.0, %reason, "a handoff's import cannot run");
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
        source: &Sources,
        pages: &[ImportPage],
        lender: Option<&str>,
    ) -> std::result::Result<Tasks, String> {
        let planning = Instant::now();
        let tasks = self.import_tasks(session, work, source, pages, lender)?;
        if let Some(clock) = self
            .running
            .get_mut(&number)
            .and_then(|running| running.import.as_mut())
        {
            clock.planned = Some(planning.elapsed());
            clock.spans = tasks.values().map(Vec::len).sum();
        }
        Ok(tasks)
    }

    /// The spans of an import, by the host that runs them: a read on each destination's host, a
    /// push on each source's. `pages` are, per page, its class, the lender's runs and the
    /// importing owner's; `source` the lender's ranks by region and part; `lender` the host of
    /// the lender's server, `None` for this one.
    ///
    /// The pages of each pair of regions are copied by what the two sides' ranks state of them.
    /// An attention class the importer's layout states is resharded by heads between the two
    /// layouts ([`handoff::spans`]), over the whole units its pages cover. An arena class every
    /// rank of both sides describes (`UnitLayout::arena`: an attention block's plane or a
    /// recurrent state's page of a model that states how its fields split over the
    /// tensor-parallel group) is resharded by the ranges of the model's axes its pages hold
    /// ([`arena::spans`]). Any other class is copied from the lender's rank of the same part,
    /// which holds the same partition of it when the two replicas share their layout: byte for
    /// byte in a region whose ranks hold one field (an arena region), and unit by unit, every
    /// field, in one whose units hold several (a recurrent state's block beside pages a unit
    /// layout states); another count of ranks, or pages of other sizes, refuse the import.
    fn import_tasks(
        &self,
        session: &Session,
        work: &ImportWork,
        source: &Sources,
        pages: &[ImportPage],
        lender: Option<&str>,
    ) -> std::result::Result<Tasks, String> {
        // The pages of each pair of regions, the lender's and the importer's.
        let mut regions: BTreeMap<(String, String), Vec<&ImportPage>> = BTreeMap::new();
        for page in pages {
            let from = region_of(&page.1)?;
            let to = region_of(&page.2)?;
            regions.entry((from, to)).or_default().push(page);
        }

        let mut placed = Vec::new();
        for ((from_region, to_region), pages) in regions {
            let from_ranks = source
                .get(&from_region)
                .ok_or_else(|| format!("the lender placed no unit of {from_region}"))?;
            let to_ranks: BTreeMap<u32, Rank> = self
                .ranks(&session.0, &to_region, &work.memory)
                .into_iter()
                .map(|(part, rank)| (part, rank.clone()))
                .collect();
            if from_ranks.is_empty() || to_ranks.is_empty() {
                return Err("a side of the handoff placed no unit".into());
            }
            let laid_out = |class: u8| {
                to_ranks.values().all(|rank| {
                    rank.layout
                        .as_ref()
                        .is_some_and(|layout| layout.classes.iter().any(|page| page.class == class))
                })
            };
            let (resharded, whole): (Vec<_>, Vec<_>) =
                pages.into_iter().partition(|(class, ..)| laid_out(*class));
            let described = |class: u8| {
                from_ranks
                    .values()
                    .chain(to_ranks.values())
                    .all(|rank| arena::described(rank, class).is_some())
            };
            let (arena_pages, whole): (Vec<_>, Vec<_>) =
                whole.into_iter().partition(|(class, ..)| described(*class));

            if !resharded.is_empty() {
                let resharded: Vec<Page> = resharded
                    .iter()
                    .map(|(class, _, destination, source)| {
                        let source = source.as_deref().ok_or_else(|| {
                            format!("a page of class {class} of the lend covers no whole units")
                        })?;
                        let destination = self.runs(&session.0, destination)?;
                        Ok(Page {
                            class: *class,
                            source: units(source),
                            destination: units(&destination),
                        })
                    })
                    .collect::<std::result::Result<_, String>>()?;
                placed.extend(handoff::spans(
                    from_ranks,
                    &to_ranks,
                    &resharded,
                    storage::runtime::transport_from_code(work.transport),
                )?);
            }
            if !arena_pages.is_empty() {
                let blocks: Vec<arena::Block<'_>> = arena_pages
                    .iter()
                    .map(|(class, source, destination, _)| {
                        (*class, source.as_slice(), destination.as_slice())
                    })
                    .collect();
                placed.extend(arena::spans(
                    from_ranks,
                    &to_ranks,
                    &blocks,
                    storage::runtime::transport_from_code(work.transport),
                )?);
            }
            // A region whose ranks hold one field (an arena) copies its pages byte for byte; one
            // whose units hold several fields copies a page's whole units field by field.
            let fielded = from_ranks
                .values()
                .chain(to_ranks.values())
                .any(|rank| sole_field(rank).is_err());
            let transport = storage::runtime::transport_from_code(work.transport);
            if fielded {
                for (class, _, destination, source) in whole {
                    let source = source.as_deref().ok_or_else(|| {
                        format!("a page of class {class} of the lend covers no whole units")
                    })?;
                    let destination = self.runs(&session.0, destination)?;
                    placed.extend(unit_spans(
                        from_ranks,
                        &to_ranks,
                        source,
                        &destination,
                        transport,
                    )?);
                }
            } else {
                let whole: Vec<(&[NamedPage], &[NamedPage])> = whole
                    .iter()
                    .map(|(_, source, destination, _)| (source.as_slice(), destination.as_slice()))
                    .collect();
                if !whole.is_empty() {
                    placed.extend(page_spans(from_ranks, &to_ranks, &whole, transport)?);
                }
            }
        }

        let mut tasks = Tasks::new();
        for mut span in placed {
            // The host of a region another host's Storage Server holds; `None` for this host.
            let host = |region: &Region| match region {
                Region::Remote { endpoint, .. } => Some(endpoint.clone()),
                _ => None,
            };
            // A push runs where the lender's units are; a read where the importer's are.
            let runs_on = if work.push {
                host(&span.source).or_else(|| lender.map(str::to_owned))
            } else {
                host(&span.destination)
            };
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
                    if runs_on.is_some() {
                        here = if destination {
                            Here::Destination(transport)
                        } else {
                            Here::Source(transport)
                        };
                    }
                    region
                }
            };
            span.source = name(span.source, false);
            span.destination = name(span.destination, true);
            tasks.entry(runs_on).or_default().push((span, here));
        }
        Ok(tasks)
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
        // ranks state, and a page of whole units by those units too, which a resharded class
        // reads. A block of a page inside a unit (an arena region's) states no units.
        let units = blocks
            .iter()
            .map(|(class, position, pages)| Ok((*class, *position, self.runs(deployment, pages)?)))
            .collect::<std::result::Result<Vec<_>, String>>()
            .unwrap_or_default();
        let regions: std::collections::BTreeSet<String> = blocks
            .iter()
            .flat_map(|(.., pages)| pages.iter().map(|(region, ..)| region.clone()))
            .collect();
        let ranks = regions
            .iter()
            .flat_map(|region| {
                self.ranks(deployment, region, &memory)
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
                    blocks: units,
                    ranks,
                    pages: blocks,
                },
            },
            Vec::new(),
        ))
    }

    /// See [`storage::protocol::Request::Return`], from the peer `id`.
    pub(crate) fn return_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        self.thread.send(move |pools| {
            pools.release_borrows(&named, id, (session, OwnerId(owner)));
            pools.give_back(&named, session, OwnerId(owner));
        });
        Ok(Handling::Response(
            storage::protocol::Response::Returned,
            Vec::new(),
        ))
    }
}

/// The spans that copy pages whose class the importer's layout does not state, byte for byte:
/// from each of the lender's ranks `from` to the importer's rank of the same part in `to`, each
/// page of `pages` (the lender's, then the importer's) into the other, each end of another host
/// reached over `transport`. Both sides must have the same parts and pages of the same bytes.
///
/// A page is stated in one rank's part of its region: its bytes lie in the rank's one field of
/// the region (an arena region's storage), unit `offset / unit bytes` at byte
/// `offset % unit bytes`, and on into the next units for a page longer than what is left of its
/// first. Spans that continue one another are joined.
fn page_spans(
    from: &BTreeMap<u32, Rank>,
    to: &BTreeMap<u32, Rank>,
    pages: &[(&[NamedPage], &[NamedPage])],
    transport: Transport,
) -> std::result::Result<Vec<Span>, String> {
    if from.keys().ne(to.keys()) {
        return Err(format!(
            "the lender holds its pages over {} ranks and the importer over {}",
            from.len(),
            to.len()
        ));
    }
    let mut placed = Vec::new();
    for (part, to_rank) in to {
        let from_rank = &from[part];
        let (source_field, destination_field) = (sole_field(from_rank)?, sole_field(to_rank)?);
        let from_runs = handoff::RunIndex::new(&from_rank.runs);
        let to_runs = handoff::RunIndex::new(&to_rank.runs);
        for (source, destination) in pages {
            if source.len() != destination.len() {
                return Err(format!(
                    "a block of {} pages would fill one of {}",
                    source.len(),
                    destination.len()
                ));
            }
            for ((_, read, bytes), (_, write, written)) in source.iter().zip(destination.iter()) {
                if bytes != written {
                    return Err(format!(
                        "a page of {bytes} bytes would fill one of {written}: the replicas hold \
                         their pages in other shapes"
                    ));
                }
                let mut done = 0;
                while done < *bytes {
                    let (source_at, source_left) = byte_at(&from_runs, source_field, read + done)?;
                    let (destination_at, destination_left) =
                        byte_at(&to_runs, destination_field, write + done)?;
                    let stretch = (bytes - done).min(source_left).min(destination_left);
                    placed.push(Span {
                        source: handoff::region_at(
                            from_rank.endpoint.as_deref(),
                            source_at.0,
                            transport,
                        ),
                        source_offset: source_at.1,
                        destination: handoff::region_at(
                            to_rank.endpoint.as_deref(),
                            destination_at.0,
                            transport,
                        ),
                        destination_offset: destination_at.1,
                        bytes: stretch,
                        rows: 1,
                        source_pitch: 0,
                        destination_pitch: 0,
                    });
                    done += stretch;
                }
            }
        }
    }
    Ok(handoff::merge(placed))
}

/// The spans that copy one page of whole units whose class the importer's layout does not
/// state, in a region whose units hold several fields (a recurrent state's block beside pages a
/// unit layout states), unit by unit: from each of the lender's ranks `from` to the importer's
/// rank of the same part in `to`, every field of the page's units `source` into `destination`,
/// byte for byte, each end of another host reached over `transport`. Both sides must have the
/// same parts and hold the page in the same number of units.
fn unit_spans(
    from: &BTreeMap<u32, Rank>,
    to: &BTreeMap<u32, Rank>,
    source: &[NamedRun],
    destination: &[NamedRun],
    transport: Transport,
) -> std::result::Result<Vec<Span>, String> {
    if from.keys().ne(to.keys()) {
        return Err(format!(
            "the lender holds a recurrent state over {} ranks and the importer over {}",
            from.len(),
            to.len()
        ));
    }
    let (source, destination) = (units(source), units(destination));
    if source.len() != destination.len() {
        return Err(format!(
            "a page of {} units would fill one of {}",
            source.len(),
            destination.len()
        ));
    }
    // Coalesce adjacent `(source, destination)` unit pairs so contiguous state blocks emit one
    // stretch per segment instead of one span per unit, and index each rank's runs once.
    let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
    for (&read, &write) in source.iter().zip(&destination) {
        match pairs.last_mut() {
            Some((from_first, to_first, count))
                if *from_first + *count == read && *to_first + *count == write =>
            {
                *count += 1;
            }
            _ => pairs.push((read, write, 1)),
        }
    }

    let mut placed = Vec::new();
    for (part, to_rank) in to {
        let from_rank = &from[part];
        let from_runs = handoff::RunIndex::new(&from_rank.runs);
        let to_runs = handoff::RunIndex::new(&to_rank.runs);
        for &(read, write, count) in &pairs {
            for span in super::spans_indexed(&from_runs, &to_runs, (read, write), count)? {
                placed.push(Span {
                    source: handoff::region_at(
                        from_rank.endpoint.as_deref(),
                        span.source,
                        transport,
                    ),
                    destination: handoff::region_at(
                        to_rank.endpoint.as_deref(),
                        span.destination,
                        transport,
                    ),
                    ..span
                });
            }
        }
    }
    Ok(placed)
}

/// The one field a rank's units of an arena region hold, which its pages lie in.
pub(super) fn sole_field(rank: &Rank) -> std::result::Result<&str, String> {
    let mut fields = rank.runs.iter().map(|run| run.field.as_str());
    let first = fields
        .next()
        .ok_or("a rank of the handoff placed no unit of its region")?;
    if fields.any(|field| field != first) {
        return Err(format!(
            "a rank holds its units in fields {first} and others with no layout of its pages: a \
             page's bytes name no one of them"
        ));
    }
    Ok(first)
}

/// Where byte `byte` of a rank's part of a region lies in `runs`' field `field`: the storage
/// and the byte's offset in it, and the bytes left of its run from there, which lie one after
/// another in that storage (consecutive units of a run are consecutive bytes of its storage).
pub(super) fn byte_at(
    runs: &handoff::RunIndex<'_>,
    field: &str,
    byte: u64,
) -> std::result::Result<((Region, u64), u64), String> {
    let unit_bytes = runs
        .unit_bytes(field)
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| format!("no run of the rank holds {field}"))?;
    let unit = u32::try_from(byte / unit_bytes)
        .map_err(|_| format!("byte {byte} lies past every unit of the rank"))?;
    let run = runs
        .find(field, unit)
        .ok_or_else(|| format!("unit {unit}'s {field} lies in no run of its rank"))?;
    let within = byte % unit_bytes;
    let storage = Region::Tensor {
        key: run.key,
        at: Some(run.location),
    };
    let offset = run.offset + u64::from(unit - run.first) * run.bytes + within;
    let left = u64::from(run.first + run.count - unit) * run.bytes - within;
    Ok(((storage, offset), left))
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

/// The units of runs, in order.
fn units(runs: &[NamedRun]) -> Vec<u32> {
    runs.iter()
        .flat_map(|(_, first, count)| *first..first + count)
        .collect()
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use evoserve::kv::Transport;
    use storage::protocol::{Region, Span, UnitRun};
    use storage::{Key, Location};

    use super::{Rank, page_spans};
    use crate::buffer_pool::NamedPage;

    /// The bytes of one unit of the arena region, in one rank's part.
    const UNIT: u64 = 1 << 20;

    /// A rank of `side` whose part of the arena region is one field in two storages of
    /// `UNIT`-byte units: units 0 to 3 in the first, 4 to 7 in the second.
    fn rank(side: u8, part: u32, endpoint: Option<&str>) -> Rank {
        let run = |storage: u8, first: u32| UnitRun {
            field: "arena".to_owned(),
            key: key(side, part, storage),
            location: Location::Host { numa_node: None },
            first,
            count: 4,
            offset: 0,
            bytes: UNIT,
        };
        Rank {
            endpoint: endpoint.map(str::to_owned),
            runs: vec![run(0, 0), run(1, 4)],
            layout: None,
        }
    }

    fn key(side: u8, part: u32, storage: u8) -> Key {
        let mut key = [0; 32];
        key[0] = side;
        key[1] = part as u8;
        key[2] = storage;
        Key(key)
    }

    fn page(offset: u64, bytes: u64) -> NamedPage {
        ("kv".to_owned(), offset, bytes)
    }

    fn tensor(side: u8, part: u32, storage: u8) -> Region {
        Region::Tensor {
            key: key(side, part, storage),
            at: Some(Location::Host { numa_node: None }),
        }
    }

    fn copy(source: (Region, u64), destination: (Region, u64), bytes: u64) -> Span {
        Span {
            source: source.0,
            source_offset: source.1,
            destination: destination.0,
            destination_offset: destination.1,
            bytes,
            rows: 1,
            source_pitch: 0,
            destination_pitch: 0,
        }
    }

    fn sides(parts: u32) -> (BTreeMap<u32, Rank>, BTreeMap<u32, Rank>) {
        (
            (0..parts).map(|part| (part, rank(1, part, None))).collect(),
            (0..parts).map(|part| (part, rank(2, part, None))).collect(),
        )
    }

    /// Pages inside units, at offsets their allocator chose, copy byte for byte from each
    /// lender's rank into the importer's rank of the same part, where each lies in its storage;
    /// consecutive pages join into one copy.
    #[test]
    fn pages_inside_units_copy_byte_for_byte_from_the_rank_of_the_same_part() {
        let (from, to) = sides(2);
        let lent = [page(UNIT + 4096, 4096), page(UNIT + 8192, 4096)];
        let imported = [page(5 * UNIT + 65536, 4096), page(5 * UNIT + 69632, 4096)];

        let spans = page_spans(&from, &to, &[(&lent, &imported)], Transport::Nixl).unwrap();

        let expected: Vec<Span> = (0..2)
            .map(|part| {
                copy(
                    (tensor(1, part, 0), UNIT + 4096),
                    (tensor(2, part, 1), UNIT + 65536),
                    8192,
                )
            })
            .collect();
        assert_eq!(spans, expected);
    }

    /// A page that runs past the end of its first unit continues in the next unit's storage.
    #[test]
    fn a_page_across_a_unit_boundary_copies_into_each_unit_s_storage() {
        let (from, to) = sides(1);
        let lent = [page(3 * UNIT + UNIT / 2, UNIT)];
        let imported = [page(0, UNIT)];

        let spans = page_spans(&from, &to, &[(&lent, &imported)], Transport::Nixl).unwrap();

        assert_eq!(
            spans,
            [
                copy(
                    (tensor(1, 0, 0), 3 * UNIT + UNIT / 2),
                    (tensor(2, 0, 0), 0),
                    UNIT / 2
                ),
                copy((tensor(1, 0, 1), 0), (tensor(2, 0, 0), UNIT / 2), UNIT / 2),
            ]
        );
    }

    /// A lender on another host is reached over the import's transport.
    #[test]
    fn a_lender_of_another_host_is_read_over_the_transport() {
        let from: BTreeMap<u32, Rank> = [(0, rank(1, 0, Some("lender:7070")))].into();
        let to: BTreeMap<u32, Rank> = [(0, rank(2, 0, None))].into();
        let lent = [page(0, 4096)];
        let imported = [page(4096, 4096)];

        let spans = page_spans(&from, &to, &[(&lent, &imported)], Transport::Mooncake).unwrap();

        assert_eq!(
            spans[0].source,
            Region::Remote {
                endpoint: "lender:7070".to_owned(),
                region: Box::new(tensor(1, 0, 0)),
                transport: Transport::Mooncake,
            }
        );
        assert_eq!(spans[0].destination, tensor(2, 0, 0));
    }

    /// Replicas that split their pages differently share no copy: another count of ranks, or
    /// pages of other sizes, refuse the import.
    #[test]
    fn pages_of_other_shapes_or_parts_refuse_the_import() {
        let (from, to) = sides(2);
        let one: BTreeMap<u32, Rank> = [(0, rank(2, 0, None))].into();
        let lent = [page(0, 8192)];

        assert!(page_spans(&from, &one, &[(&lent, &[page(0, 8192)])], Transport::Nixl).is_err());
        assert!(page_spans(&from, &to, &[(&lent, &[page(0, 4096)])], Transport::Nixl).is_err());
    }
}
