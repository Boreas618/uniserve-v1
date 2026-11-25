//! The server's side of a handoff's import (`storage::runtime::Request::Import`): the spans
//! from a lender's units into the importing owner's, which reshard the pages' heads between the
//! two replicas' layouts ([`crate::handoff`]), run as one pool task.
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

use storage::protocol::{Lent, LentRank, Region, Span};
use storage::runtime::OwnerId;
use storage::{Client, Result};
use evoserve::kv::Transport;

use super::handoff::{self, Page, Rank};
use super::hosts::Here;
use super::polling::{Notice, Notifier};
use super::{Dispatch, PoolTask, Running, Session, Sessions};
use crate::ClientId;
use crate::buffer_pool::{ImportWork, NamedRun};
use crate::server::peers::Secrets;
use crate::server::{Handling, invalid, resource};

/// The spans of an import, by the host whose Transfer Server runs them (`None` for this one).
type Tasks = BTreeMap<Option<String>, Vec<(Span, Here)>>;

/// The lender's ranks of each region its lent blocks lie in, by part.
type Sources = BTreeMap<String, BTreeMap<u32, Rank>>;

/// One page of an import: its class, the lender's runs and the importing owner's.
type ImportPage = (u8, Vec<NamedRun>, Vec<NamedRun>);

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
        let mut pages: Vec<(u8, Vec<NamedRun>, Vec<NamedRun>)> = Vec::with_capacity(work.pages.len());
        for (class, _, destination, source) in &work.pages {
            pages.push((*class, self.runs(deployment, source)?, self.runs(deployment, destination)?));
        }
        let mut source: Sources = BTreeMap::new();
        for (_, runs, _) in &pages {
            let region = region_of(std::iter::once(runs))?;
            let ranks = self
                .ranks(&session.0, &region, memory)
                .into_iter()
                .map(|(part, placed)| (part, placed.clone()))
                .collect();
            source.insert(region, ranks);
        }
        let tasks = self.import_tasks(session, work, &source, &pages, None)?;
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
        let session = self.running.get(&number)?.session.clone();
        let started = lent.and_then(|lent| {
            if work.pages.is_empty() {
                return Ok(None);
            }
            let wanted = |class: u8, position: u32| {
                lent.blocks
                    .iter()
                    .find(|(of, at, _)| *of == class && *at == position)
                    .map(|(.., runs)| runs.clone())
            };
            let mut pages = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let source = wanted(*class, *position)
                    .ok_or_else(|| format!("the lend holds no page {position} of class {class}"))?;
                pages.push((*class, source, self.runs(&session.0, destination)?));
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
            let tasks = self.import_tasks(&session, work, &source, &pages, Some(endpoint))?;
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

    /// The spans of an import, by the host that runs them: a read on each destination's host, a
    /// push on each source's. `pages` are, per page, its class, the lender's runs and the
    /// importing owner's; `source` the lender's ranks by region and part; `lender` the host of
    /// the lender's server, `None` for this one.
    ///
    /// The pages of each pair of regions are copied by what the importer's ranks state of them.
    /// An attention class its layout states is resharded by heads between the two layouts
    /// ([`handoff::spans`]). A class it does not state, a recurrent state's blocks of several
    /// units in the KV region, is copied unit by unit from the lender's rank of the same part,
    /// which holds the same partition of the state when the two replicas share their layout;
    /// another count of ranks, or units of other sizes, refuse the import.
    fn import_tasks(
        &self,
        session: &Session,
        work: &ImportWork,
        source: &Sources,
        pages: &[(u8, Vec<NamedRun>, Vec<NamedRun>)],
        lender: Option<&str>,
    ) -> std::result::Result<Tasks, String> {
        // The pages of each pair of regions, the lender's and the importer's.
        let mut regions: BTreeMap<(String, String), Vec<&ImportPage>> = BTreeMap::new();
        for page in pages {
            let from = region_of(std::iter::once(&page.1))?;
            let to = region_of(std::iter::once(&page.2))?;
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

            if !resharded.is_empty() {
                let resharded: Vec<Page> = resharded
                    .iter()
                    .map(|(class, source, destination)| Page {
                        class: *class,
                        source: units(source),
                        destination: units(destination),
                    })
                    .collect();
                placed.extend(handoff::spans(
                    from_ranks,
                    &to_ranks,
                    &resharded,
                    storage::runtime::transport_from_code(work.transport),
                )?);
            }
            for (_, source, destination) in whole {
                placed.extend(unit_spans(
                    from_ranks,
                    &to_ranks,
                    source,
                    destination,
                    storage::runtime::transport_from_code(work.transport),
                )?);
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
        // The other host's server places the lent pages by the units this host's ranks state.
        let blocks = blocks
            .into_iter()
            .map(|(class, position, pages)| Ok((class, position, self.runs(deployment, &pages)?)))
            .collect::<std::result::Result<Vec<_>, String>>()
            .map_err(|reason| invalid(&reason))?;
        let regions: std::collections::BTreeSet<String> = blocks
            .iter()
            .flat_map(|(.., runs)| runs.iter().map(|(region, ..)| region.clone()))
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
                lent: Lent { blocks, ranks },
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

/// The spans that copy one page whose class the importer's layout does not state, unit by
/// unit: from each of the lender's ranks `from` to the importer's rank of the same part in `to`,
/// the page's units `source` into `destination`, byte for byte, each end of another host
/// reached over `transport`. Both sides must have the same parts and hold the page in the same
/// number of units.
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

/// The one region the runs of `blocks` lie in.
fn region_of<'a>(
    mut blocks: impl Iterator<Item = &'a Vec<NamedRun>>,
) -> std::result::Result<String, String> {
    let mut region: Option<&str> = None;
    blocks.try_for_each(|runs| {
        for (name, ..) in runs {
            match region {
                Some(held) if held != name => {
                    return Err(format!("a handoff's pages lie in {held} and {name}"));
                }
                _ => region = Some(name),
            }
        }
        Ok(())
    })?;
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
