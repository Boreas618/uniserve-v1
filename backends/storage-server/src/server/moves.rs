//! Moving an epoch's weights between its GPUs and host storage: a previous
//! epoch kept in host storage on trial (`Request::Offload`), and returned
//! to its GPUs before it starts again at a rollback (`Request::Restore`).
//!
//! The ledger picks what a move moves and admits it ([`Input::Offload`], [`Input::Restore`]):
//! an offload moves every device storage of read-only tensors that the epoch alone retains, a
//! restore every host storage an offload of the epoch left, back to the GPU it came from, each
//! target admitted against its GPU's quota first. Each copy is an output of the ledger's
//! ([`Move`]), which this module carries out: it creates the target (host storage the server
//! makes, admitted under the host rule for the whole offload, so a refused offload moves
//! nothing; device storage its Transfer Server makes), has the Transfer Server copy the whole
//! source into it, and reports the copy's end with the target's size as its creator observed
//! it. Only once a copy ended do its tensors lie in the target and the source go; a copy that
//! fails leaves its tensors where they were and frees its target. An offload's host copy holds
//! published weights once its copy ended, and is sealed read-only then
//! ([`crate::memory::seal_read_only`]): no process maps it writable from then on, whatever
//! descriptor of it it holds.
//!
//! The server never copies a byte itself: its Transfer Server does. The head's request gets its
//! response when every copy of its move ended, and holds its connection meanwhile, as an
//! exposure does.

use std::collections::BTreeMap;
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Allocation, ErrorKind, Event, FabricHandle, Location, Response, StorageRecord, TaskStatus,
};
use hlse_core::device_storage::{Done, Move};

use super::ledger::{Answer, Backing, Input, refused};
use super::{Handling, Server, invalid};
use crate::ClientId;

/// The moves under way.
#[derive(Default)]
pub(crate) struct Moves {
    /// The tag the next move's input states, which its copies' outputs repeat.
    next: u64,
    /// Each move under way by its tag.
    active: BTreeMap<u64, Moving>,
    /// Target device allocations awaiting the Transfer Server, by the target's storage number.
    allocating: BTreeMap<u64, (u64, usize, Move)>,
    /// The copies the Transfer Server runs, by their move's tag and their index in it: the
    /// output each answers, and the size its target's creator observed.
    copying: BTreeMap<(u64, usize), (Move, u64)>,
}

/// A move under way: the head waiting for it, and what its copies came to so far.
struct Moving {
    client: ClientId,
    request: u64,
    deployment: String,
    to_host: bool,
    /// The copies that have not ended.
    pending: usize,
    /// The storages moved and their bytes.
    storages: u64,
    bytes: u64,
    /// Why the move failed, from the first copy that did.
    failure: Option<String>,
    /// The storages its copies' ends freed whose creating handles the Transfer Server holds:
    /// the head's response waits for their release ([`Server::respond_once_released`]).
    freeing: Vec<u64>,
}

impl Moves {
    /// Whether no move is under way.
    pub(super) fn is_empty(&self) -> bool {
        self.active.is_empty() && self.allocating.is_empty()
    }

    /// Whether a weight move awaits the Transfer Server's allocation of `storage`.
    pub(super) fn has_allocating(&self, storage: u64) -> bool {
        self.allocating.contains_key(&storage)
    }
}

impl Server {
    /// A head's [`Request::Offload`] (`to_host`) or [`Request::Restore`] of `epoch` of
    /// `deployment`, request `request` of client `id`: responded at once when it moves nothing
    /// or is refused, and once its copies ended otherwise.
    ///
    /// [`Request::Offload`]: ::storage::protocol::Request::Offload
    /// [`Request::Restore`]: ::storage::protocol::Request::Restore
    pub(super) fn begin_move(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        epoch: u64,
        to_host: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.begin_move_inner((id, request), deployment, epoch, to_host, None)
    }

    /// Inner implementation of [`Self::begin_move`]. When resolving a FIFO head
    /// [`Waiter::Restore`](super::reclaim::Waiter::Restore) or multi-GPU group entry covering
    /// `dequeued_from`, those GPUs' own head entries are not treated as blocking queues ahead of
    /// themselves.
    pub(super) fn begin_move_inner(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        epoch: u64,
        to_host: bool,
        dequeued_from: Option<&std::collections::BTreeSet<hlse_core::device_storage::LocationId>>,
    ) -> Result<Handling, (ErrorKind, String)> {
        // When restoring host-offloaded weights back to GPUs (`!to_host`), compute each target
        // GPU's exact hardware-granularity-aligned demand first and reclaim older epochs' KV cache
        // through `ReclaimQueue` rather than refusing immediately on `QuotaExceeded`/`DeviceExceeded`.
        if !to_host && let Some(dep_id) = self.store.names.find_deployment(deployment) {
            let mut seen = std::collections::BTreeSet::new();
            let mut per_gpu_bytes: BTreeMap<hlse_core::device_storage::LocationId, u64> =
                BTreeMap::new();
            for ((_, loc), tensor) in self.store.ledger.list_tensors() {
                if *loc < super::ledger::GPUS {
                    continue;
                }
                if !tensor
                    .retainers
                    .iter()
                    .any(|&(d, _, ep)| d == dep_id && ep == epoch)
                {
                    continue;
                }
                if !seen.insert(tensor.storage) {
                    continue;
                }
                if let Some(storage) = self.store.ledger.storage(tensor.storage)
                    && let Some(origin) = storage.origin
                    && origin < super::ledger::GPUS
                {
                    let gran = self
                        .store
                        .names
                        .gpu(origin)
                        .map_or(1, |gpu| self.gpu_granularity(gpu));
                    let aligned = storage.size.max(1).next_multiple_of(gran);
                    let entry = per_gpu_bytes.entry(origin).or_insert(0);
                    *entry = entry.saturating_add(aligned);
                }
            }
            let owner = hlse_core::device_storage::WindowOwner::Proc(id);
            // `Request::Restore` is an unepoched daemon control-plane operation restoring weights
            // (which may belong to an older epoch being woken or rolled back to), not an engine
            // epoch fighting a starting successor (`epoch: None` in `ReclaimQueue`).
            let caller = super::reclaim::Caller::Deployment(dep_id);
            if per_gpu_bytes.len() > 1 {
                let needs_admission = per_gpu_bytes.iter().any(|(&loc, &needed_bytes)| {
                    let already_dequeued = dequeued_from.is_some_and(|set| set.contains(&loc));
                    if already_dequeued {
                        return false;
                    }
                    self.compute_shortfall(caller, loc, needed_bytes, true, None) > 0
                        || self.must_queue_on(loc, owner)
                });
                if needs_admission
                    && let Some(held) = self.try_enqueue_multi_gpu_admission(
                        (id, request),
                        owner,
                        caller,
                        per_gpu_bytes,
                        super::reclaim::MultiGpuOp::Restore {
                            deployment: deployment.to_owned(),
                            epoch,
                        },
                    )
                {
                    return Ok(held);
                }
            } else {
                for (&loc, &needed_bytes) in &per_gpu_bytes {
                    let already_dequeued = dequeued_from.is_some_and(|set| set.contains(&loc));
                    let shortfall = self.compute_shortfall(caller, loc, needed_bytes, true, None);
                    let must_queue = !already_dequeued && self.must_queue_on(loc, owner);
                    if (shortfall > 0 || must_queue)
                        && !already_dequeued
                        && let Some(held) = self.try_enqueue_admission(
                            (id, request),
                            owner,
                            caller,
                            loc,
                            (needed_bytes, true),
                            super::reclaim::Waiter::Restore {
                                location: loc,
                                deployment: deployment.to_owned(),
                                epoch,
                                needed_bytes,
                            },
                        )
                    {
                        return Ok(held);
                    }
                }
            }
        }
        let tag = self.moves.next;
        self.moves.next += 1;
        let input = if to_host {
            let host = self
                .store
                .names
                .location_id(Location::Host { numa_node: None })?;
            Input::Offload {
                head: id,
                epoch,
                host,
                tag,
            }
        } else {
            Input::Restore {
                head: id,
                epoch,
                tag,
            }
        };
        let what = format!("moving epoch {epoch}'s weights of {deployment}");
        let copies = match self.take(input) {
            Answer::Moves(copies) => copies,
            Answer::Done(Done::Moved { .. }) => {
                return Ok(Handling::Response(
                    Response::Moved {
                        storages: 0,
                        bytes: 0,
                    },
                    Vec::new(),
                ));
            }
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(invalid(&format!("{what}: the ledger answered nothing"))),
        };

        // Without a Transfer Server no copy runs; while the initial Transfer Server after start
        // or exec is still coming up, roll back the ledger's move records and wait for it to
        // connect rather than refusing the move. A host that cannot hold every host copy of an
        // offload takes none. Either way every copy fails, and nothing moves.
        if self.transfers.client.is_none() && self.transfers.starting() {
            for copy in copies {
                self.report(copy.failed());
            }
            return Ok(Handling::Wait);
        }
        let refusal = if self.transfers.client.is_none() {
            Some(super::transfers::unavailable())
        } else if to_host {
            self.admit_host(copies.iter().map(Move::bytes).sum()).err()
        } else {
            None
        };
        if let Some(refusal) = refusal {
            for copy in copies {
                self.report(copy.failed());
            }
            return Err(refusal);
        }

        self.moves.active.insert(
            tag,
            Moving {
                client: id,
                request,
                deployment: deployment.to_owned(),
                to_host,
                pending: copies.len(),
                storages: 0,
                bytes: 0,
                failure: None,
                freeing: Vec::new(),
            },
        );
        tracing::info!(
            storages = copies.len(),
            to_host,
            "moving an epoch's weights"
        );
        for (index, copy) in copies.into_iter().enumerate() {
            self.create_target(tag, index, copy);
        }
        Ok(Handling::Held)
    }

    /// Creates the target of copy `index` of move `tag`: host storage the server makes, which
    /// the copy starts into at once, or device storage the Transfer Server makes first
    /// ([`Self::target_allocated`]).
    fn create_target(&mut self, tag: u64, index: usize, copy: Move) {
        let Some(location) = self.store.names.location(copy.location()) else {
            self.end_copy(
                tag,
                copy,
                None,
                Some("the copy's location is unknown".to_owned()),
            );
            return;
        };
        match location {
            Location::Host { numa_node } => {
                match crate::memory::shared_memory("hlse-weights", copy.bytes(), numa_node, true) {
                    Ok((descriptor, observed)) => {
                        let record = StorageRecord {
                            location,
                            bytes: observed,
                            segment: None,
                            fabric: None,
                        };
                        self.start_copy(tag, index, copy, record, descriptor);
                    }
                    Err(error) => {
                        self.end_copy(tag, copy, None, Some(format!("host storage: {error}")));
                    }
                }
            }
            Location::Device { gpu } => {
                let Some(transfer_server) = self.transfers.client else {
                    self.end_copy(tag, copy, None, Some(super::transfers::unavailable().1));
                    return;
                };
                self.connections.push_event(
                    transfer_server,
                    Event::Allocate {
                        request: copy.target(),
                        gpu,
                        bytes: copy.bytes(),
                    },
                    Vec::new(),
                );
                self.moves
                    .allocating
                    .insert(copy.target(), (tag, index, copy));
            }
        }
    }

    /// The Transfer Server created the device storage of a pending weight-move target `storage`
    /// (`descriptor`, `bytes` long as it made it, exporting `fabric`), or `failure` says why it
    /// did not. The target is retained before anything of the copy may free it, so its release
    /// releases the creating handle of its fabric handle too.
    pub(super) fn target_allocated(
        &mut self,
        storage: u64,
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        let Some((tag, index, copy)) = self.moves.allocating.remove(&storage) else {
            if fabric.is_some() {
                self.storage_released(storage);
            }
            return;
        };
        let gpu = self.store.names.gpu(copy.location());
        match (failure, descriptor, gpu) {
            (None, Some(descriptor), Some(gpu)) => {
                let record = StorageRecord {
                    location: Location::Device { gpu },
                    bytes,
                    segment: None,
                    fabric,
                };
                self.start_copy(tag, index, copy, record, descriptor);
            }
            (failure, _, _) => {
                // Storage the Transfer Server created that the server does not retain.
                if fabric.is_some() {
                    self.storage_released(copy.target());
                }
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                self.end_copy(tag, copy, None, Some(format!("device storage: {reason}")));
            }
        }
    }

    /// The Transfer Server ended: every pending weight-move target allocation fails.
    pub(super) fn fail_move_allocations(&mut self) {
        let requests: Vec<u64> = self.moves.allocating.keys().copied().collect();
        for request in requests {
            self.target_allocated(request, (0, None), Some("the Transfer Server ended"), None);
        }
    }

    /// Holds the target of copy `index` of move `tag` (`record`, over `descriptor`) and has the
    /// Transfer Server copy the whole source into it.
    fn start_copy(
        &mut self,
        tag: u64,
        index: usize,
        copy: Move,
        record: StorageRecord,
        descriptor: OwnedFd,
    ) {
        let (source, target) = (copy.source(), copy.target());
        let observed = record.bytes;
        self.back(target, Backing { record, descriptor });
        let Some(deployment) = self
            .moves
            .active
            .get(&tag)
            .map(|moving| moving.deployment.clone())
        else {
            self.end_copy(tag, copy, None, Some("the move ended".to_owned()));
            return;
        };
        match self.copy_storage(&deployment, (source, target), copy.bytes(), (tag, index)) {
            Ok(()) => {
                self.moves.copying.insert((tag, index), (copy, observed));
            }
            Err((_, message)) => self.end_copy(tag, copy, None, Some(message)),
        }
    }

    /// The Transfer Server's copy `index` of move `tag` ended as `end`. The host copy an
    /// offload's copy filled holds published weights from then on: it is sealed read-only, so
    /// no process maps it writable again (the Transfer Server's mapping that wrote it was made
    /// before and is unmapped once the copy is taken), and a copy that cannot be sealed fails.
    pub(super) fn moved(&mut self, tag: u64, index: usize, end: &TaskStatus) {
        let Some((copy, observed)) = self.moves.copying.remove(&(tag, index)) else {
            return;
        };
        let mut failure = match end {
            TaskStatus::Complete => None,
            TaskStatus::Cancelled => Some("the copy was cancelled".to_owned()),
            TaskStatus::Failed { message, .. } => Some(message.clone()),
            // A move copies between this host's storages alone, which no copy leaves unseen:
            // only a copy with another host is lost.
            TaskStatus::Lost { message } => Some(message.clone()),
        };
        let to_host = self
            .moves
            .active
            .get(&tag)
            .is_some_and(|moving| moving.to_host);
        if failure.is_none()
            && to_host
            && let Some(backing) = self.store.storages.get(&copy.target())
            && let Err(error) = crate::memory::seal_read_only(&backing.descriptor)
        {
            failure = Some(format!("sealing the host copy read-only: {error}"));
        }
        self.end_copy(tag, copy, Some(observed), failure);
    }

    /// Copy `copy` of move `tag` ended: its target holds the source's bytes, `observed` long
    /// as its creator made it, unless `failure` says why not. The ledger takes the end: the
    /// tensors lie in the target and the source is freed, or the target is freed. The move
    /// ends with its last copy.
    fn end_copy(&mut self, tag: u64, copy: Move, observed: Option<u64>, failure: Option<String>) {
        let target = copy.target();
        let bytes = copy.bytes();
        let input = match (observed, &failure) {
            (Some(observed), None) => copy.done(observed),
            _ => copy.failed(),
        };
        let answer = self.take(input);
        let Some(moving) = self.moves.active.get_mut(&tag) else {
            return;
        };
        moving.pending -= 1;
        // The source an offload's copy left, freed by the ledger just now, is the move's to wait
        // for, not the Transfer Server's report this end came in.
        if let Some(freeing) = &mut self.transfers.freeing {
            moving.freeing.append(freeing);
        }
        match (answer, failure) {
            (_, Some(failure)) => {
                moving.failure.get_or_insert(failure);
            }
            (Answer::Done(Done::Moved { .. }), None) => {
                moving.storages += 1;
                moving.bytes += bytes;
                // The Transfer Server mapped the target for writing, and pinned a host copy: it
                // unmaps it now, and a later task maps it as the read-only content it is.
                self.allocation_released(Allocation::Storage { storage: target });
            }
            (Answer::Refused(reason), None) => {
                let (_, message) = refused(reason, "the ledger refused the copy's end");
                moving.failure.get_or_insert(message);
            }
            (_, None) => {
                moving
                    .failure
                    .get_or_insert("the ledger answered nothing".to_owned());
            }
        }
        if self
            .moves
            .active
            .get(&tag)
            .is_some_and(|moving| moving.pending == 0)
        {
            self.end_move(tag);
        }
    }

    /// Move `tag` ended: responds to the head.
    fn end_move(&mut self, tag: u64) {
        let Some(moving) = self.moves.active.remove(&tag) else {
            return;
        };
        let reply = match &moving.failure {
            Some(failure) => {
                tracing::warn!(failure, to_host = moving.to_host, "a weight move failed");
                Response::Error {
                    kind: ErrorKind::Resource,
                    message: format!("moving the weights failed: {failure}"),
                }
            }
            None => {
                tracing::info!(
                    storages = moving.storages,
                    bytes = moving.bytes,
                    to_host = moving.to_host,
                    "moved an epoch's weights"
                );
                Response::Moved {
                    storages: moving.storages,
                    bytes: moving.bytes,
                }
            }
        };
        // The device storages an offload left leave their GPU once the Transfer Server released
        // their creating handles, which the head's response waits for, as a worker's release
        // does.
        self.respond_once_released(
            (moving.client, moving.request),
            (reply, Vec::new()),
            moving.freeing,
        );
    }
}
