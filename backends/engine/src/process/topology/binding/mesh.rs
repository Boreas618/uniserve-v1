//! Multi-host peer transport and GPU routing owned by [`super::WeightBinding`].
//!
//! Isolates the remote links and peer-GPU routing map into a single lock domain (`peer_gpus`)
//! separated from rank, arena, model, and quota state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use service::lock;
use storage::runtime::GroupId;

use crate::executor::messages::{DataOperation, MainProcessRequest, OperatedReply};
use crate::executor::peers::{PendingResponse, Remote, operated};
use crate::storage::pool::info::CacheTable;
use crate::worker::{Error, Result};

/// Multi-host peer links and GPU-to-peer routing for one [`super::WeightBinding`].
pub(super) struct PeerMesh {
    /// The links to the epoch's other main processes, each with the worker groups it holds ranks
    /// of, in the order of their first ranks; empty on a peer and on a single-host epoch.
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    /// Peer GPU UUID -> index in `remotes`, populated from relayed peer reclaim signals and
    /// `device_rooms` replies so reclaim queries and `Request::Reclaimed` route to the GPU's
    /// owning host Storage Server.
    peer_gpus: Mutex<BTreeMap<[u8; 16], usize>>,
}

impl PeerMesh {
    pub(super) fn new(remotes: Vec<(Vec<GroupId>, Arc<Remote>)>) -> Self {
        Self {
            remotes,
            peer_gpus: Mutex::new(BTreeMap::new()),
        }
    }

    pub(super) fn has_peers(&self) -> bool {
        !self.remotes.is_empty()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.remotes.is_empty()
    }

    /// How many peer links this process holds.
    pub(super) fn links(&self) -> usize {
        self.remotes.len()
    }

    /// Every worker group some peer link holds a rank of.
    pub(super) fn groups(&self) -> BTreeSet<GroupId> {
        self.remotes
            .iter()
            .flat_map(|(held, _)| held.iter().copied())
            .collect()
    }

    /// Worker groups held by the peer link known to own `gpu`, if any.
    pub(super) fn peer_gpu_groups(&self, gpu: [u8; 16]) -> Vec<GroupId> {
        let index = lock(&self.peer_gpus).get(&gpu).copied();
        index
            .and_then(|idx| self.remotes.get(idx))
            .map(|(held, _)| held.clone())
            .unwrap_or_default()
    }

    /// The first rank of each peer link that holds a rank of `groups`, in link order: the peers an
    /// operation on `groups` reaches, in the order their replies are listed.
    pub(super) fn ranks_of(&self, groups: &[GroupId]) -> Vec<u32> {
        self.remotes
            .iter()
            .filter(|(held, _)| held.iter().any(|group| groups.contains(group)))
            .map(|(_, remote)| remote.rank())
            .collect()
    }

    /// Sends `operation` to every peer link that holds a rank of `groups`, or to every link for
    /// `None`, before anything of this process's part is waited for, and returns where each
    /// responds with the link's first rank, in link order.
    pub(super) fn ask_peers(
        &self,
        groups: Option<&[GroupId]>,
        operation: impl Fn() -> DataOperation,
    ) -> Result<Vec<(u32, PendingResponse)>> {
        self.remotes
            .iter()
            .filter(|(held, _)| {
                groups.is_none_or(|groups| held.iter().any(|group| groups.contains(group)))
            })
            .map(|(_, remote)| Ok((remote.rank(), remote.operate(operation())?)))
            .collect()
    }

    /// Runs `peer_op.0` on every peer matching `groups` concurrently with `local` on this process.
    ///
    /// If sending to any peer fails, `local` fails, any peer returns an error, or `validate` fails,
    /// invokes `undo.0` (when `local` succeeded) and runs the operations `undo.1` names, in their
    /// order, on every peer that succeeded, awaiting all undo replies before returning the primary
    /// failure. `undo.1` fails when the caller knows no inverse of what the peer did.
    ///
    /// An undo that fails leaves the hosts different from one another, which no later operation
    /// can reconcile: the failure returned is then fatal ([`Error::is_partial_unmap`]), and the
    /// caller fails the engine.
    pub(super) fn run_with_undo<T, P>(
        &self,
        groups: Option<&[GroupId]>,
        (operation, extract): (
            impl Fn() -> DataOperation,
            impl Fn(OperatedReply) -> std::result::Result<P, OperatedReply>,
        ),
        local: impl FnOnce() -> Result<T>,
        validate: impl FnOnce(&T, &[P]) -> Result<()>,
        (undo_local, undo_peer): (
            impl FnOnce(&T) -> Result<()>,
            impl Fn(&P) -> Result<Vec<DataOperation>>,
        ),
    ) -> Result<(T, Vec<P>)> {
        let mut sent: Vec<(Arc<Remote>, PendingResponse)> = Vec::new();
        let mut send_failure: Option<Error> = None;
        for (held, remote) in &self.remotes {
            if !groups.is_none_or(|groups| held.iter().any(|group| groups.contains(group))) {
                continue;
            }
            match remote.operate(operation()) {
                Ok(pending) => sent.push((Arc::clone(remote), pending)),
                Err(error) => {
                    send_failure = Some(error);
                    break;
                }
            }
        }

        let here = if send_failure.is_none() {
            Some(local())
        } else {
            None
        };

        let mut peer_ok: Vec<(Arc<Remote>, P)> = Vec::with_capacity(sent.len());
        let mut peer_failure: Option<Error> = None;
        for (remote, pending) in sent {
            let rank = remote.rank();
            let value = operated(rank, &pending).and_then(|reply| {
                extract(reply).map_err(|other| {
                    Error::Invalid(format!(
                        "rank {rank}'s engine process responded to an operation with unexpected \
                         reply kind `{}`",
                        other.kind_name()
                    ))
                })
            });
            match value {
                Ok(val) => peer_ok.push((remote, val)),
                Err(error) => {
                    crate::error::merge_error(&mut peer_failure, error);
                }
            }
        }

        let (mut primary, here_val) = match (send_failure, here, peer_failure) {
            (None, Some(Ok(here_val)), None) => {
                let (remotes, vals): (Vec<_>, Vec<_>) = peer_ok.into_iter().unzip();
                match validate(&here_val, &vals) {
                    Ok(()) => return Ok((here_val, vals)),
                    Err(error) => {
                        peer_ok = remotes.into_iter().zip(vals).collect();
                        (error, Some(here_val))
                    }
                }
            }
            (send_err, here_res, peer_err) => {
                let (here_ok, here_err) = match here_res {
                    Some(Ok(val)) => (Some(val), None),
                    Some(Err(err)) => (None, Some(err)),
                    None => (None, None),
                };
                let mut combined = None;
                for err in [send_err, here_err, peer_err].into_iter().flatten() {
                    crate::error::merge_error(&mut combined, err);
                }
                let primary = combined.unwrap_or_else(|| {
                    Error::Invariant("peer operation failed without error".into())
                });
                (primary, here_ok)
            }
        };

        // Never roll back over partially unmapped / diverged VMM mappings: return the fatal
        // error immediately so the caller fails the engine cleanly.
        if primary.is_partial_unmap() {
            return Err(primary);
        }

        // Each peer's undo operations run in their order: the `k`-th of every peer is sent before
        // any is waited for, and a peer whose undo failed is sent none of its later ones.
        let mut undos: Vec<(Arc<Remote>, std::vec::IntoIter<DataOperation>)> = Vec::new();
        for (remote, val) in &peer_ok {
            match undo_peer(val) {
                Ok(ops) => undos.push((Arc::clone(remote), ops.into_iter())),
                Err(error) => {
                    tracing::warn!(
                        rank = remote.rank(),
                        %error,
                        "no rollback of a peer's part after split failure is known"
                    );
                    primary = crate::error::prefer_fatal(primary, diverged(error));
                }
            }
        }
        loop {
            let mut round: Vec<(usize, PendingResponse)> = Vec::new();
            for (index, (remote, ops)) in undos.iter_mut().enumerate() {
                let Some(undo_op) = ops.next() else {
                    continue;
                };
                match remote.operate(undo_op) {
                    Ok(pending) => round.push((index, pending)),
                    Err(error) => {
                        tracing::warn!(
                            rank = remote.rank(),
                            %error,
                            "sending rollback operation to peer after split failure failed"
                        );
                        primary = crate::error::prefer_fatal(primary, diverged(error));
                        ops.by_ref().for_each(drop);
                    }
                }
            }
            if round.is_empty() {
                break;
            }
            for (index, pending) in round {
                let (remote, ops) = &mut undos[index];
                if let Err(error) = operated(remote.rank(), &pending) {
                    tracing::warn!(
                        rank = remote.rank(),
                        %error,
                        "peer rollback after split failure failed"
                    );
                    primary = crate::error::prefer_fatal(primary, diverged(error));
                    ops.by_ref().for_each(drop);
                }
            }
        }
        if let Some(ref val) = here_val
            && let Err(error) = undo_local(val)
        {
            tracing::warn!(
                %error,
                "local rollback after split peer operation failure failed"
            );
            primary = crate::error::prefer_fatal(primary, diverged(error));
        }
        Err(primary)
    }

    /// Broadcasts a non-blocking one-way notification frame (such as
    /// [`MainProcessRequest::CancelPrepare`]) to every peer link without awaiting a response.
    pub(super) fn notify_peers(&self, request: impl Fn() -> MainProcessRequest) {
        for (_, remote) in &self.remotes {
            remote.notify(request());
        }
    }

    /// Records that `gpu` belongs to the remote peer process whose first rank is `remote_rank`.
    pub(super) fn record_peer_gpu(&self, remote_rank: u32, gpu: [u8; 16]) {
        if let Some(index) = self
            .remotes
            .iter()
            .position(|(_, remote)| remote.rank() == remote_rank)
        {
            lock(&self.peer_gpus).insert(gpu, index);
        }
    }

    /// Whether `gpu` is known to belong to a remote peer.
    pub(super) fn knows_peer_gpu(&self, gpu: [u8; 16]) -> bool {
        lock(&self.peer_gpus).contains_key(&gpu)
    }

    /// Resolves the remote peer owning `gpu` (assuming the caller already checked that `gpu` is
    /// not owned locally). When `has_local_ranks` is true and there is exactly one peer, any
    /// non-local GPU unambiguously routes to that sole peer even before `device_rooms` runs.
    pub(super) fn remote_for_non_local_gpu(
        &self,
        gpu: [u8; 16],
        has_local_ranks: bool,
    ) -> Option<Arc<Remote>> {
        let cached = lock(&self.peer_gpus)
            .get(&gpu)
            .and_then(|&index| self.remotes.get(index))
            .map(|(_, remote)| Arc::clone(remote));
        if cached.is_some() {
            return cached;
        }
        (has_local_ranks && self.remotes.len() == 1).then(|| Arc::clone(&self.remotes[0].1))
    }
}

/// The fatal failure of an undo ([`PeerMesh::run_with_undo`]) that failed with `error`: the hosts
/// it was to bring back alike stay different.
fn diverged(error: Error) -> Error {
    crate::error::rollback_error(
        true,
        format!("undoing an operation that failed on another host failed: {error}"),
    )
}

/// Each peer's typed reply of an operation, in the order of `responses`, once every one responded.
///
/// # Errors
///
/// The first peer's failure, or a reply of an unexpected [`OperatedReply`] variant.
pub(super) fn collect_replies<T>(
    responses: Vec<(u32, PendingResponse)>,
    extract: impl Fn(OperatedReply) -> std::result::Result<T, OperatedReply>,
) -> Result<Vec<T>> {
    let mut values = Vec::with_capacity(responses.len());
    let mut failure = None;
    for (rank, response) in responses {
        let value = operated(rank, &response).and_then(|reply| {
            extract(reply).map_err(|other| {
                Error::Invalid(format!(
                    "rank {rank}'s engine process responded to an operation with unexpected reply \
                     kind `{}`",
                    other.kind_name()
                ))
            })
        });
        match value {
            Ok(value) => values.push(value),
            Err(error) => {
                crate::error::merge_error(&mut failure, error);
            }
        }
    }

    match failure {
        Some(error) => Err(error),
        None => Ok(values),
    }
}

/// Collects every peer's typed reply concurrently using [`crossbeam_channel::Select`], returning
/// immediately on the first peer failure or link close without waiting for slower peers.
///
/// # Errors
///
/// The first peer's failure, link close, or unexpected [`OperatedReply`] variant.
pub(super) fn collect_replies_fail_fast<T>(
    responses: Vec<(u32, PendingResponse)>,
    extract: impl Fn(OperatedReply) -> std::result::Result<T, OperatedReply>,
) -> Result<Vec<T>> {
    if responses.is_empty() {
        return Ok(Vec::new());
    }
    let mut values: Vec<Option<T>> = (0..responses.len()).map(|_| None).collect();
    let mut pending: Vec<usize> = (0..responses.len()).collect();

    while !pending.is_empty() {
        let ready = {
            let mut select = crossbeam_channel::Select::new();
            for &idx in &pending {
                select.recv(&responses[idx].1);
            }
            let oper = select.select();
            let pos = oper.index();
            let idx = pending[pos];
            let rank = responses[idx].0;
            let received = oper
                .recv(&responses[idx].1)
                .map_err(|_| Error::State("the peer link ended before it responded"))?;
            let reply = crate::executor::peers::decode_operated(rank, received)?;
            let value = extract(reply).map_err(|other| {
                Error::Invalid(format!(
                    "rank {rank}'s engine process responded to an operation with unexpected reply \
                     kind `{}`",
                    other.kind_name()
                ))
            })?;
            (pos, idx, value)
        };
        let (pos, idx, value) = ready;
        values[idx] = Some(value);
        pending.swap_remove(pos);
    }

    Ok(values.into_iter().flatten().collect())
}

/// Expects every peer in `responses` to acknowledge an operation with [`OperatedReply::Unit`].
pub(super) fn expect_unit(responses: Vec<(u32, PendingResponse)>) -> Result<()> {
    collect_replies(responses, |reply| match reply {
        OperatedReply::Unit => Ok(()),
        other => Err(other),
    })
    .map(drop)
}

/// `here`, this process's part of an operation, and `there`, the peers', once both ended:
/// preserves any fatal partial-unmap error over a non-fatal error, otherwise returns the first
/// failure or both values.
pub(super) fn both<T, U>(here: Result<T>, there: Result<U>) -> Result<(T, U)> {
    match (here, there) {
        (Ok(here), Ok(there)) => Ok((here, there)),
        (Err(here), Err(there)) => Err(crate::error::prefer_fatal(here, there)),
        (Err(here), Ok(_)) => Err(here),
        (Ok(_), Err(there)) => Err(there),
    }
}

/// Every rank's segment table, this process's (`here`) then each peer's (`responses`), in rank
/// order.
pub(super) fn joined_tables(
    here: Result<Vec<Option<CacheTable>>>,
    responses: Vec<(u32, PendingResponse)>,
) -> Result<Vec<Option<CacheTable>>> {
    let peers = collect_replies(responses, |reply| match reply {
        OperatedReply::Tables(tables) => Ok(tables),
        other => Err(other),
    });
    let (mut tables, peers) = both(here, peers)?;
    tables.extend(peers.into_iter().flatten());
    Ok(tables)
}

/// Checks that every host returning `Some(value)` agrees on the exact same `value`.
pub(super) fn agree_on<T: Eq + std::fmt::Debug>(
    what: &str,
    here: Option<T>,
    peers: Vec<Option<T>>,
) -> Result<Option<T>> {
    let mut expected = here;
    for peer in peers {
        match (&expected, peer) {
            (None, Some(value)) => expected = Some(value),
            (Some(a), Some(b)) if *a != b => {
                return Err(Error::Invariant(format!(
                    "hosts disagree on {what}: {a:?} vs {b:?}"
                )));
            }
            _ => {}
        }
    }
    Ok(expected)
}
