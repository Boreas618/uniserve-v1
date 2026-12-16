//! Derived storage: a worker's read-only tensors on a GPU, filled from read-only tensors of this
//! host its scope and epoch retains, or of another host (`Request::Derive`): the weights of a
//! rank of a new parallel configuration resharded from the copies the previous epoch holds, on
//! this host or on the host the deployment moves from.
//!
//! The ledger admits each tensor's derivation ([`Input::Derive`]): every source of this host a
//! read-only tensor the worker's epoch retains, the key with no copy at the location, the
//! storage counted on its deployment's quota at once. A source of another host
//! ([`Region::Remote`]) is that host's to check: its server exposes the range for the copy only
//! while it holds the tensor there, read-only, and a copy that finds it gone fails the
//! derivation. This module carries out the ledger's [`Derive`]s of one request together: the
//! Transfer Server creates every tensor's device storage, then copies the request's spans into
//! them as one task in the rounds the request states (a task per wave of another host's ranges,
//! [`remote_waves`]), and the end goes back to the ledger for every tensor ([`Derive::done`]
//! once every copy landed, [`Derive::failed`] otherwise). Only then does each key lie in its
//! storage, read-only, retained by the worker's scope and epoch; until then no tensor names the
//! storage, so no process maps partial bytes. A derivation that fails frees every storage and
//! publishes nothing.
//!
//! The worker's request is responded once the derivation ended, and holds its connection
//! meanwhile, as a move does.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Allocation, ErrorKind, Event, FabricHandle, Location, Priority, Region, Response, Role, Rounds,
    Span, StorageRecord, TaskFailure, TaskStatus, TensorRecord,
};
use hlse_core::device_storage::{Derive, Done, Refusal, TensorId};

use super::ledger::{Answer, Backing, Input, Meta, refused};
use super::succession::MustBeEmpty;
use super::{Handling, Server, StorageId, invalid};
use crate::ClientId;

/// Derives the per-wave remote staging byte budget by dividing the configured `peer_staging_bytes`
/// cap equally across `concurrent` simultaneous derivations/workers on this host, rounded down to
/// [`crate::transfer::staging::alignment`]. Returns `None` when `peer_staging_bytes` is unset (no
/// artificial wave cap; bounded only by host/device quota).
fn remote_wave_bytes(peer_staging_bytes: Option<u64>, concurrent: usize) -> Option<u64> {
    let cap = peer_staging_bytes?;
    let align = crate::transfer::staging::alignment();
    let shares = u64::try_from(concurrent.max(1)).unwrap_or(u64::MAX);
    let raw = cap / shares;
    Some((raw / align).max(1) * align)
}

/// Largest total page-aligned remote staging footprint targeting any single `(endpoint, transport)`
/// peer group inside `wave` (`0` when `wave` has no remote spans).
fn max_remote_endpoint_bytes(wave: &[(u32, Span)]) -> u64 {
    let mut by_peer: BTreeMap<(&str, hlse::kv::Transport), u64> = BTreeMap::new();
    for (_, span) in wave {
        if let Region::Remote {
            endpoint,
            transport,
            ..
        } = &span.source
        {
            let footprint = remote_footprint(span);
            by_peer
                .entry((endpoint.as_str(), *transport))
                .and_modify(|total| *total = total.saturating_add(footprint))
                .or_insert(footprint);
        }
    }
    by_peer.into_values().max().unwrap_or(0)
}

/// Halves the remote staging wave budget strictly below `min(current_budget, wave_remote_bytes)`,
/// aligned down to [`crate::transfer::staging::alignment`]. Returns `None` once the budget has
/// already reached a single hardware page (`alignment()`) and cannot be split further.
fn halve_wave_budget(current_budget: Option<u64>, wave_remote_bytes: u64) -> Option<u64> {
    let align = crate::transfer::staging::alignment();
    let ceiling = current_budget.map_or(wave_remote_bytes, |limit| limit.min(wave_remote_bytes));
    if ceiling <= align {
        return None;
    }
    let halved = (ceiling / 2 / align).max(1) * align;
    debug_assert!(halved < ceiling);
    Some(halved)
}

/// The derivations under way.
#[derive(Default)]
pub(crate) struct Derives {
    /// The tag the next derivation's inputs state, which their outputs repeat.
    next: u64,
    /// Each derivation under way by its tag.
    active: BTreeMap<u64, Deriving>,
    /// Target device allocations awaiting the Transfer Server: the tag of the derivation each
    /// storage number belongs to.
    allocating: BTreeMap<u64, u64>,
}

impl Derives {
    /// Active derivation tags requested by `client`.
    pub(super) fn tags_for_client(&self, client: ClientId) -> Vec<u64> {
        self.active
            .iter()
            .filter(|(_, deriving)| deriving.client == client)
            .map(|(&tag, _)| tag)
            .collect()
    }
}

/// A derivation under way: the worker waiting for it, and what its copies need.
struct Deriving {
    client: ClientId,
    request: u64,
    deployment: String,
    /// Each derived tensor's region at its location and the ledger's output for it, in the
    /// request's order: every span's destination names one of the regions, and each output is
    /// answered once every wave's copies ended.
    targets: Vec<(Region, Derive)>,
    /// The spans with the round of each, until the storages exist; then the waves still to
    /// submit after the current one completes ([`remote_waves`]).
    waves: VecDeque<Vec<(u32, Span)>>,
    /// The wave currently executing in the Transfer Server, retained so an `ErrorKind::Resource`
    /// refusal from a peer's staging quota can halve the wave budget and re-split remaining spans.
    in_flight_wave: Vec<(u32, Span)>,
    /// Active per-wave remote staging budget in bytes (`Some` when configured via
    /// `peer_staging_bytes` or narrowed adaptively after a peer `ErrorKind::Resource` refusal).
    wave_budget: Option<u64>,
    /// The storages the Transfer Server has yet to create, and the first reason one was not.
    allocating: usize,
    failure: Option<String>,
    /// Each storage's size as the Transfer Server made it, by its number.
    observed: BTreeMap<u64, u64>,
    /// Whether a task of the derivation's copies is under way.
    copying: bool,
    /// When the request was taken and when every storage existed: its end reports the time to
    /// create the storages and the time of the copies, beside a copy manifest's prediction.
    requested: std::time::Instant,
    allocated: Option<std::time::Instant>,
}

impl MustBeEmpty for Derives {
    fn is_empty(&self) -> bool {
        let Self {
            next: _,
            active,
            allocating,
        } = self;
        active.is_empty() && allocating.is_empty()
    }
}

impl Derives {
    /// Whether a derivation awaits the Transfer Server's allocation of `storage`.
    pub(super) fn has_allocating(&self, storage: u64) -> bool {
        self.allocating.contains_key(&storage)
    }

    /// Whether any active derivation currently awaits a Transfer Server device allocation on
    /// `location`.
    pub(super) fn has_allocating_on(
        &self,
        location: hlse_core::device_storage::LocationId,
    ) -> bool {
        self.active.values().any(|deriving| {
            deriving.allocating > 0
                && deriving
                    .targets
                    .iter()
                    .any(|(_, derive)| derive.location() == location)
        })
    }
}

impl Server {
    /// Reports that a pending derivation `derive` will not be carried out, freeing its pending
    /// storage cleanly. The ledger answers `Refusal::CopyFailed`, which is expected; any other
    /// answer indicates a ledger protocol mismatch.
    fn fail_pending_derive(&mut self, derive: Derive) {
        match self.take(derive.failed()) {
            Answer::Refused(Refusal::CopyFailed) => {}
            Answer::Refused(reason) => {
                tracing::error!(
                    ?reason,
                    "the ledger refused the report of a failed derivation"
                );
            }
            _ => tracing::error!("the ledger answered the report of a failed derivation"),
        }
    }

    /// A worker's [`Request::Derive`] of `tensors`, each on the GPU it states, from `spans` in
    /// `rounds`, request `request` of client `id` of `deployment`: refused at once, or responded
    /// once its copies ended.
    ///
    /// The ledger admits each tensor as a derivation of its own on its GPU ([`Input::Derive`],
    /// from the sources of the spans that write it), so a refusal of any tensor refuses the
    /// request and fails those admitted before it; the copies of all of them, on every GPU, then
    /// run as one task of rounds, whose end publishes every tensor or none.
    ///
    /// [`Request::Derive`]: ::storage::protocol::Request::Derive
    pub(super) fn begin_derive(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        tensors: &[(Location, TensorRecord)],
        (spans, rounds): (&[Span], &Rounds),
    ) -> Result<Handling, (ErrorKind, String)> {
        self.begin_derive_inner((id, request), deployment, tensors, (spans, rounds), None)
    }

    /// Inner implementation of [`Self::begin_derive`]. When invoked while resolving a FIFO head
    /// [`Waiter::Operation`](super::reclaim::Waiter::Operation) or multi-GPU group entry covering
    /// `dequeued_from`, those GPUs' own head entries are not treated as blocking queues ahead of
    /// themselves.
    pub(super) fn begin_derive_inner(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        tensors: &[(Location, TensorRecord)],
        (spans, rounds): (&[Span], &Rounds),
        dequeued_from: Option<&BTreeSet<hlse_core::device_storage::LocationId>>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = match tensors {
            [(_, tensor)] => format!("deriving {}", tensor.name),
            _ => format!("deriving {} tensors", tensors.len()),
        };
        // The GPUs the tensors lie on, each once.
        let mut gpus: BTreeSet<[u8; 16]> = BTreeSet::new();
        for (location, _) in tensors {
            let Location::Device { gpu } = location else {
                return Err(invalid(&format!("{what}: a derived tensor lies on a GPU")));
            };
            gpus.insert(*gpu);
        }
        if spans.is_empty() || tensors.is_empty() {
            return Err(invalid(&format!(
                "{what}: a derivation copies at least one span into at least one tensor"
            )));
        }
        let span_rounds = rounds
            .of(spans.len())
            .map_err(|reason| invalid(&format!("{what}: its rounds: {reason}")))?;
        if self.transfers.awaiting_measurement() {
            return Ok(Handling::Wait);
        }
        if self.transfers.client().is_none() {
            return Err(super::transfers::unavailable());
        }

        // Each tensor's region on its GPU, and the sources of this host its spans read, each a
        // tensor at a location the span states: the ledger admits a tensor's derivation only
        // when the worker's epoch retains every one, read-only. A source of another host is a
        // tensor there, which that host's server checks as it exposes the range to this host's
        // Transfer Server. A host's derivation names thousands of tensors, so a span finds the
        // tensor it writes by its region rather than by a walk of all of them.
        let regions: BTreeMap<(::storage::Key, Location), usize> = tensors
            .iter()
            .enumerate()
            .map(|(index, (location, tensor))| ((tensor.key, *location), index))
            .collect();
        if regions.len() != tensors.len() {
            return Err(invalid(&format!("{what}: a tensor is derived twice")));
        }
        let mut sources: Vec<BTreeSet<TensorId>> = vec![BTreeSet::new(); tensors.len()];
        let mut derive_spans: Vec<hlse_core::transfer_plan::TargetWrite> =
            Vec::with_capacity(spans.len());
        for span in spans {
            let target = match &span.destination {
                Region::Tensor { key, at: Some(at) } => regions.get(&(*key, *at)).copied(),
                _ => None,
            };
            let Some(target) = target else {
                return Err(invalid(&format!(
                    "{what}: a span writes one of the derived tensors"
                )));
            };
            derive_spans.push(hlse_core::transfer_plan::TargetWrite {
                space: target as u32,
                region: hlse_core::transfer_plan::Strided {
                    offset: span.destination_offset,
                    length: span.bytes,
                    rows: span.rows,
                    pitch: span.destination_pitch,
                },
            });
            match &span.source {
                Region::Tensor { key, at: Some(at) } => {
                    sources[target].insert((*key, self.store.names.location_id(*at)?));
                }
                Region::Remote { region, .. } if matches!(**region, Region::Tensor { .. }) => {}
                _ => {
                    return Err(invalid(&format!(
                        "{what}: a span reads a tensor of this host at a stated location, or a \
                         tensor of another host"
                    )));
                }
            }
        }
        // Gate every derivation through the Verus-verified transfer plan checker before admitting
        // any storage in the ledger: proves valid rounds, non-overflowing 2D strided bounds within
        // each derived tensor, full target coverage, and pairwise byte-disjoint target writes.
        let target_bytes: Vec<u64> = tensors.iter().map(|(_, tensor)| tensor.bytes).collect();
        let mut order: Vec<usize> = (0..derive_spans.len()).collect();
        order.sort_unstable_by_key(|&i| (derive_spans[i].space, derive_spans[i].region.offset));
        if let Err(err) =
            hlse_core::transfer_plan::check_derive(&target_bytes, &derive_spans, &rounds.0, &order)
        {
            return Err(invalid(&format!(
                "{what}: transfer plan verification failed ({err:?})"
            )));
        }

        // Compute each target tensor's exact physical allocation size (rounded up to the Transfer
        // Server's startup-reported hardware VMM granularity, matching `device_storage()` and
        // `Input::Derived { observed }`) and aggregate per target GPU in deterministic
        // `LocationId` order. Every target is admitted directly at its physical bytes in
        // `DeviceStorage` so no unbooked rounding slack exists outside the ledger.
        let mut physical_sizes = Vec::with_capacity(tensors.len());
        let mut gpu_demands = Vec::with_capacity(tensors.len());
        for (location, tensor) in tensors {
            let Location::Device { gpu } = location else {
                unreachable!("validated device locations above");
            };
            let loc = self.store.names.location_id(*location)?;
            let gran = self.gpu_granularity(*gpu)?;
            let physical = tensor
                .bytes
                .max(1)
                .checked_next_multiple_of(gran)
                .ok_or_else(|| {
                    (
                        ErrorKind::Resource,
                        format!("{what}: physical byte alignment overflow"),
                    )
                })?;
            physical_sizes.push((loc, physical));
            gpu_demands.push((loc, tensor.bytes));
        }
        let per_gpu_bytes = self.align_gpu_demands(gpu_demands)?;
        let owner = hlse_core::device_storage::WindowOwner::Proc(id);
        let caller = self.proc_caller(id);
        for (&gpu, &bytes) in &per_gpu_bytes {
            self.check_credit(caller, gpu, bytes)?;
        }
        let build_operation = || super::reclaim::SuspendedOperation::Derive {
            deployment: deployment.to_owned(),
            tensors: tensors.to_vec(),
            spans: spans.to_vec(),
            rounds: rounds.clone(),
        };
        if let Some(held) = self.admit_gpu_operation(
            (id, request),
            owner,
            caller,
            &per_gpu_bytes,
            dequeued_from,
            build_operation,
        ) {
            return Ok(held);
        }

        let tag = self.derives.next;
        self.derives.next += 1;
        let mut targets: Vec<(Region, Derive)> = Vec::with_capacity(tensors.len());
        for (((location, tensor), sources), (location_id, physical_bytes)) in
            tensors.iter().zip(sources).zip(physical_sizes)
        {
            let input = Input::Derive {
                proc_id: id,
                key: tensor.key,
                location: location_id,
                bytes: physical_bytes,
                len: tensor.bytes,
                sources: sources.into_iter().collect(),
                meta: Meta::of(tensor).encode(),
                tag,
            };
            let (refusal, reclaimable) = match self.take(input) {
                Answer::Derive(derive) => {
                    let region = Region::Tensor {
                        key: tensor.key,
                        at: Some(*location),
                    };
                    targets.push((region, derive));
                    continue;
                }
                Answer::Refused(Refusal::QuotaExceeded) => {
                    let deployment = self.deployment_of_proc(id);
                    (self.quota_refusal(&deployment, location_id, &what), true)
                }
                Answer::Refused(Refusal::DeviceExceeded) => {
                    (self.device_refusal(location_id, &what), true)
                }
                Answer::Refused(reason) => {
                    (refused(reason, &format!("{what}: {}", tensor.name)), false)
                }
                _ => (
                    invalid(&format!("{what}: the ledger answered nothing")),
                    false,
                ),
            };
            // The tensors admitted before free their storage: the request derives all or none.
            for (_, derive) in targets {
                self.fail_pending_derive(derive);
            }
            let already_dequeued = dequeued_from.is_some_and(|set| set.contains(&location_id));
            if reclaimable
                && !already_dequeued
                && let Some(held) = self.try_enqueue_operation(
                    (id, request),
                    owner,
                    caller,
                    &per_gpu_bytes,
                    build_operation(),
                )
            {
                return Ok(held);
            }
            return Err(refusal);
        }
        let fail_all = |server: &mut Self, targets: Vec<(Region, Derive)>| {
            for (_, derive) in targets {
                server.fail_pending_derive(derive);
            }
        };
        let Some(transfer_server) = self.transfers.client() else {
            fail_all(self, targets);
            if self.transfers.starting() {
                return Ok(Handling::Wait);
            }
            return Err(super::transfers::unavailable());
        };
        for (region, derive) in &targets {
            let Region::Tensor {
                at: Some(Location::Device { gpu }),
                ..
            } = region
            else {
                continue;
            };
            self.connections.push_event(
                transfer_server,
                Event::Allocate {
                    request: derive.storage(),
                    gpu: *gpu,
                    bytes: derive.bytes(),
                },
                Vec::new(),
            );
            self.derives.allocating.insert(derive.storage(), tag);
        }
        let pinned_locs: BTreeSet<hlse_core::device_storage::LocationId> = targets
            .iter()
            .map(|(_, derive)| derive.location())
            .collect();
        self.derives.active.insert(
            tag,
            Deriving {
                client: id,
                request,
                deployment: deployment.to_owned(),
                allocating: targets.len(),
                targets,
                waves: VecDeque::from([span_rounds
                    .into_iter()
                    .zip(spans.iter().cloned())
                    .collect()]),
                in_flight_wave: Vec::new(),
                wave_budget: None,
                failure: None,
                observed: BTreeMap::new(),
                copying: false,
                requested: std::time::Instant::now(),
                allocated: None,
            },
        );
        for loc in pinned_locs {
            self.note_transfer_context_pinned(loc);
        }
        Ok(Handling::Held)
    }

    /// The Transfer Server created the storage of a pending derivation `storage` (`descriptor`,
    /// `bytes` long as it made it, exporting `fabric`), or `failure` says why it did not. The
    /// storage is held before its copies start, so its release releases the creating handle of
    /// its fabric handle too. Once every storage of the derivation exists its copies run as one
    /// task; once every one was answered and one does not exist, the derivation fails.
    pub(super) fn derive_allocated(
        &mut self,
        storage: u64,
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        let deriving = self
            .derives
            .allocating
            .remove(&storage)
            .and_then(|tag| Some(tag).zip(self.derives.active.get(&tag)));
        let Some((tag, deriving)) = deriving else {
            // Storage the Transfer Server created that the server does not retain.
            if fabric.is_some() {
                self.storage_released(storage, None);
            }
            return;
        };
        let target_loc = deriving
            .targets
            .iter()
            .find(|(_, derive)| derive.storage() == storage)
            .map(|(_, derive)| derive.location());
        let gpu = target_loc.and_then(|loc| self.store.names.gpu(loc));
        match (failure, descriptor, gpu) {
            (None, Some(descriptor), Some(gpu)) => {
                let record = StorageRecord {
                    location: Location::Device { gpu },
                    bytes,
                    segment: None,
                    fabric,
                };
                self.back(storage, Backing { record, descriptor });
                if let Some(deriving) = self.derives.active.get_mut(&tag) {
                    deriving.observed.insert(storage, bytes);
                }
            }
            (failure, _, _) => {
                if fabric.is_some() {
                    let device_release = target_loc
                        .filter(|&loc| super::ledger::Names::is_gpu(loc))
                        .map(|loc| (loc, bytes));
                    self.storage_released(storage, device_release);
                }
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                if let Some(deriving) = self.derives.active.get_mut(&tag) {
                    deriving
                        .failure
                        .get_or_insert_with(|| format!("device storage: {reason}"));
                }
            }
        }

        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return;
        };
        deriving.allocating -= 1;
        if deriving.allocating > 0 {
            return;
        }
        if let Some(failure) = deriving.failure.take() {
            self.end_derive(tag, Some(failure));
            return;
        }
        // Share the configured `peer_staging_bytes` cap dynamically across all concurrent workers /
        // active derivations on this host; when unset, submit all spans in one wave bounded only
        // by host/device quota.
        let deployment_workers = self
            .connections
            .clients
            .values()
            .filter(|client| {
                matches!(
                    &client.role,
                    Some(Role::Worker { scope, .. }) if scope.deployment == deriving.deployment
                )
            })
            .count();
        let concurrent = self.derives.active.len().max(deployment_workers).max(1);
        let wave_bytes = remote_wave_bytes(self.settings.server.peer_staging_bytes, concurrent);
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return;
        };
        deriving.allocated = Some(std::time::Instant::now());
        deriving.wave_budget = wave_bytes;
        // Split remote spans into waves only when an explicit `peer_staging_bytes` cap is set;
        // when unset, start in one wave and adaptively halve on peer `ErrorKind::Resource`.
        let spans = deriving.waves.pop_front().unwrap_or_default();
        deriving.waves = match wave_bytes {
            Some(limit) => VecDeque::from(remote_waves(&spans, limit)),
            None => VecDeque::from([spans]),
        };
        let (waves, bytes) = (
            deriving.waves.len(),
            deriving.observed.values().sum::<u64>(),
        );
        match self.submit_wave(tag) {
            Ok(task) => tracing::info!(
                task,
                tensors = self.derived_tensors(tag),
                bytes,
                waves,
                "deriving tensors"
            ),
            Err(message) => self.end_derive(tag, Some(message)),
        }
    }

    /// How many tensors derivation `tag` derives.
    fn derived_tensors(&self, tag: u64) -> usize {
        self.derives
            .active
            .get(&tag)
            .map_or(0, |deriving| deriving.targets.len())
    }

    /// Submits the next wave of derivation `tag`'s copies as one task of the rounds its spans
    /// carry, into the derivation's storages.
    fn submit_wave(&mut self, tag: u64) -> Result<u64, String> {
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return Err("the derivation ended".to_owned());
        };
        let wave = deriving.waves.pop_front().unwrap_or_default();
        let rounds: Rounds = wave.iter().map(|(round, _)| *round).collect();
        let spans: Vec<Span> = wave.iter().map(|(_, span)| span.clone()).collect();
        let targets: Vec<(Region, StorageId)> = deriving
            .targets
            .iter()
            .map(|(region, derive)| (region.clone(), derive.storage()))
            .collect();
        let deployment = deriving.deployment.clone();
        let task = self
            .submit_for(
                super::transfers::Owner::Derive { number: tag },
                &deployment,
                (&spans, &rounds),
                Priority::Background,
                None,
                &targets,
            )
            .map_err(|(_, message)| message)?;
        if let Some(deriving) = self.derives.active.get_mut(&tag) {
            deriving.in_flight_wave = wave;
            deriving.copying = true;
        }
        Ok(task)
    }

    /// The Transfer Server ended: every pending derivation storage allocation fails.
    pub(super) fn fail_derive_allocations(&mut self) {
        let requests: Vec<u64> = self.derives.allocating.keys().copied().collect();
        for request in requests {
            self.derive_allocated(request, (0, None), Some("the Transfer Server ended"), None);
        }
    }

    /// The Transfer Server's task of derivation `tag` ended as `end`: the next wave starts once
    /// one completed, a peer `ErrorKind::Resource` refusal adaptively halves the remote wave
    /// budget down to `staging::alignment()` and retries the remaining spans, and the derivation
    /// ends after the last wave or at any terminal failure.
    pub(super) fn derived(&mut self, tag: u64, end: &TaskStatus) {
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return;
        };
        if !std::mem::replace(&mut deriving.copying, false) {
            return;
        }
        let in_flight = std::mem::take(&mut deriving.in_flight_wave);
        if !self.connections.clients.contains_key(&deriving.client) {
            self.end_derive(
                tag,
                Some("the worker disconnected during derivation".to_owned()),
            );
            return;
        }
        if matches!(
            end,
            TaskStatus::Failed {
                failure: TaskFailure::Refused {
                    kind: ErrorKind::Resource
                },
                ..
            }
        ) {
            let max_remote = max_remote_endpoint_bytes(&in_flight);
            if let Some(next_limit) = halve_wave_budget(deriving.wave_budget, max_remote) {
                deriving.wave_budget = Some(next_limit);
                let mut remaining = in_flight;
                for wave in deriving.waves.drain(..) {
                    remaining.extend(wave);
                }
                deriving.waves = VecDeque::from(remote_waves(&remaining, next_limit));
                let waves = deriving.waves.len();
                tracing::info!(
                    tag,
                    previous_remote_bytes = max_remote,
                    next_wave_bytes = next_limit,
                    waves,
                    "halving remote derivation wave budget after peer staging resource refusal"
                );
                match self.submit_wave(tag) {
                    Ok(task) => tracing::debug!(
                        task,
                        next_wave_bytes = next_limit,
                        waves,
                        "re-submitted halved remote derivation wave"
                    ),
                    Err(message) => self.end_derive(tag, Some(message)),
                }
                return;
            }
        }
        let failure = match end {
            TaskStatus::Complete => None,
            TaskStatus::Cancelled => Some("the copy was cancelled".to_owned()),
            TaskStatus::Failed { message, .. } | TaskStatus::Lost { message } => {
                Some(message.clone())
            }
        };
        if failure.is_some() || deriving.waves.is_empty() {
            self.end_derive(tag, failure);
            return;
        }
        match self.submit_wave(tag) {
            Ok(task) => tracing::debug!(task, "deriving tensors' next remote wave"),
            Err(message) => self.end_derive(tag, Some(message)),
        }
    }

    /// Derivation `tag` ended: every copy landed in its storages, each as long as its creator
    /// made it, unless `failure` says why not. The ledger takes the end of each tensor: its key
    /// lies in its storage, or the storage is freed (the worker left, or its epoch stopped
    /// retaining a source, in between). The worker's request is responded.
    fn end_derive(&mut self, tag: u64, failure: Option<String>) {
        let Some(deriving) = self.derives.active.remove(&tag) else {
            return;
        };
        // What the derivation wrote, for the record of its times.
        let tensors = deriving.targets.len();
        let gpus: BTreeSet<Option<Location>> = deriving
            .targets
            .iter()
            .map(|(region, _)| match region {
                Region::Tensor { at, .. } => *at,
                _ => None,
            })
            .collect();
        let target_locations: BTreeSet<hlse_core::device_storage::LocationId> = deriving
            .targets
            .iter()
            .map(|(_, derive)| derive.location())
            .collect();
        let mut refusal = None;
        for (_, derive) in deriving.targets {
            let storage = derive.storage();
            let input = match (deriving.observed.get(&storage), &failure) {
                (Some(observed), None) => derive.done(*observed),
                _ => derive.failed(),
            };
            match self.take(input) {
                // The Transfer Server mapped the storage for writing: it unmaps it now, and a
                // later task maps it as the read-only tensor it holds.
                Answer::Done(Done::Derived { .. }) => {
                    self.allocation_released(Allocation::Storage { storage });
                }
                _ if failure.is_some() => {}
                Answer::Refused(reason) => {
                    refusal.get_or_insert_with(|| {
                        refused(reason, "the ledger refused the derivation's end")
                    });
                }
                _ => {
                    refusal.get_or_insert_with(|| {
                        (
                            ErrorKind::Invalid,
                            "the ledger answered nothing to the derivation's end".to_owned(),
                        )
                    });
                }
            }
        }
        let freeing = self
            .transfers
            .in_flight
            .freeing
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        let reply = match (failure, refusal) {
            (Some(failure), _) => {
                tracing::warn!(failure, "a derivation failed");
                Response::Error {
                    kind: ErrorKind::Resource,
                    message: format!("deriving the tensors failed: {failure}"),
                }
            }
            (None, Some((kind, message))) => Response::Error { kind, message },
            (None, None) => {
                let now = std::time::Instant::now();
                let allocated = deriving.allocated.unwrap_or(now);
                tracing::info!(
                    tensors,
                    gpus = gpus.len(),
                    bytes = deriving.observed.values().sum::<u64>(),
                    allocation_ms = allocated.duration_since(deriving.requested).as_millis() as u64,
                    copies_ms = now.duration_since(allocated).as_millis() as u64,
                    "derived tensors"
                );
                Response::Derived {
                    bytes: deriving.observed.values().sum(),
                }
            }
        };
        // A failed derivation's storages leave their GPU once the Transfer Server released their
        // creating handles, which the response waits for. Wake any reclaim waiters on target GPUs
        // now that this derivation's storages are settled or freed.
        for loc in target_locations {
            self.reclaim.note_freed_gpu(loc);
        }
        self.respond_once_released(
            (deriving.client, deriving.request),
            (reply, Vec::new()),
            freeing,
        );
    }
}

/// Splits `spans` (each with its round) whose sources lie on another host ([`Region::Remote`])
/// and packs them into sequential waves each exposing at most `wave_bytes` aligned bytes, so no
/// derivation exceeds a peer host's staging chunk bound even for multi-hundred-MiB or multi-GiB
/// weights. A piece keeps its span's round, and the spans keep their order, so the rounds of
/// each wave do not decrease.
///
/// Local spans and small remote spans stay in a single wave. Malformed spans (zero length,
/// invalid pitch, or overflowing offsets) pass through unsplit so `submit_for` rejects them with
/// its standard validation errors.
fn remote_waves(spans: &[(u32, Span)], wave_bytes: u64) -> Vec<Vec<(u32, Span)>> {
    let limit = wave_bytes.max(crate::transfer::staging::alignment());
    let mut waves: Vec<Vec<(u32, Span)>> = Vec::new();
    let mut current: Vec<(u32, Span)> = Vec::new();
    let mut current_remote: u64 = 0;

    for (round, span) in spans {
        if !matches!(span.source, Region::Remote { .. }) {
            current.push((*round, span.clone()));
            continue;
        }
        for piece in split_remote_span(span, limit) {
            let footprint = remote_footprint(&piece);
            if !current.is_empty() && current_remote.saturating_add(footprint) > limit {
                waves.push(std::mem::take(&mut current));
                current_remote = 0;
            }
            current_remote = current_remote.saturating_add(footprint);
            current.push((*round, piece));
        }
    }
    if !current.is_empty() || waves.is_empty() {
        waves.push(current);
    }
    waves
}

/// The contiguous remote byte extent a valid `span` exposes on its source host, or `None` when
/// the span is malformed or overflows.
fn remote_extent(span: &Span) -> Option<u64> {
    if span.bytes == 0 || span.rows == 0 {
        return None;
    }
    if span.rows > 1 && (span.source_pitch < span.bytes || span.destination_pitch < span.bytes) {
        return None;
    }
    (span.rows - 1)
        .checked_mul(span.source_pitch)
        .and_then(|start| start.checked_add(span.bytes))
}

/// The page-aligned staging footprint of `span` on the source host (`0` for malformed spans).
fn remote_footprint(span: &Span) -> u64 {
    remote_extent(span)
        .and_then(|extent| extent.checked_next_multiple_of(crate::transfer::staging::alignment()))
        .unwrap_or(0)
}

/// Splits one remote `span` into sub-spans whose individual remote extents each fit within
/// `wave_bytes`, preserving exact source and destination byte mappings for both 1D and 2D
/// pitched transfers.
fn split_remote_span(span: &Span, wave_bytes: u64) -> Vec<Span> {
    let Some(extent) = remote_extent(span) else {
        return vec![span.clone()];
    };
    let Some(dst_extent) = (span.rows - 1)
        .checked_mul(span.destination_pitch)
        .and_then(|start| start.checked_add(span.bytes))
    else {
        return vec![span.clone()];
    };
    if span.source_offset.checked_add(extent).is_none()
        || span.destination_offset.checked_add(dst_extent).is_none()
    {
        return vec![span.clone()];
    }
    if extent <= wave_bytes {
        return vec![span.clone()];
    }

    let mut pieces = Vec::new();
    if span.bytes > wave_bytes {
        // Each row is wider than one wave: split every row into 1D strips of at most `wave_bytes`.
        for row in 0..span.rows {
            let row_src = span.source_offset + row * span.source_pitch;
            let row_dst = span.destination_offset + row * span.destination_pitch;
            let mut done = 0_u64;
            while done < span.bytes {
                let take = (span.bytes - done).min(wave_bytes);
                pieces.push(Span {
                    source: span.source.clone(),
                    source_offset: row_src + done,
                    destination: span.destination.clone(),
                    destination_offset: row_dst + done,
                    bytes: take,
                    rows: 1,
                    source_pitch: take,
                    destination_pitch: take,
                });
                done += take;
            }
        }
        return pieces;
    }

    // Multiple rows whose combined extent exceeds one wave: split along rows so each piece's
    // `(take - 1) * source_pitch + bytes <= wave_bytes`.
    let chunk_rows = (wave_bytes - span.bytes)
        .checked_div(span.source_pitch)
        .map_or(span.rows, |extra| extra + 1);
    let mut done = 0_u64;
    while done < span.rows {
        let take = (span.rows - done).min(chunk_rows);
        let (source_pitch, destination_pitch) = if take == 1 {
            (span.bytes, span.bytes)
        } else {
            (span.source_pitch, span.destination_pitch)
        };
        pieces.push(Span {
            source: span.source.clone(),
            source_offset: span.source_offset + done * span.source_pitch,
            destination: span.destination.clone(),
            destination_offset: span.destination_offset + done * span.destination_pitch,
            bytes: span.bytes,
            rows: take,
            source_pitch,
            destination_pitch,
        });
        done += take;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::storage::Key;

    fn remote_region() -> Region {
        Region::Remote {
            endpoint: "10.0.0.1:41001".to_owned(),
            region: Box::new(Region::Tensor {
                key: Key([1; 32]),
                at: Some(Location::Device { gpu: [2; 16] }),
            }),
            transport: hlse::kv::Transport::Nixl,
        }
    }

    fn local_region() -> Region {
        Region::Tensor {
            key: Key([3; 32]),
            at: Some(Location::Device { gpu: [4; 16] }),
        }
    }

    fn target_region() -> Region {
        Region::Tensor {
            key: Key([5; 32]),
            at: Some(Location::Device { gpu: [6; 16] }),
        }
    }

    /// Replays `waves` by copying bytes from `src` into `dst` so every test checks exact
    /// byte-for-byte reconstruction alongside the wave footprint bound.
    fn replay_waves(waves: &[Vec<(u32, Span)>], src: &[u8], dst: &mut [u8], wave_bytes: u64) {
        for wave in waves {
            let remote_bytes: u64 = wave
                .iter()
                .map(|(_, span)| span)
                .filter(|span| matches!(span.source, Region::Remote { .. }))
                .map(remote_footprint)
                .sum();
            assert!(
                remote_bytes <= wave_bytes,
                "wave remote footprint {remote_bytes} exceeded {wave_bytes}"
            );
            for (_, span) in wave {
                for row in 0..span.rows {
                    let s = usize::try_from(span.source_offset + row * span.source_pitch).unwrap();
                    let d = usize::try_from(span.destination_offset + row * span.destination_pitch)
                        .unwrap();
                    let n = usize::try_from(span.bytes).unwrap();
                    dst[d..d + n].copy_from_slice(&src[s..s + n]);
                }
            }
        }
    }

    #[test]
    fn large_1d_and_2d_remote_spans_split_into_bounded_waves_and_reconstruct_exact_bytes() {
        let align = crate::transfer::staging::alignment();
        let wave_bytes = 3 * align;
        // 1D remote span larger than 2.5 waves regardless of host page size.
        let len_1d = (7 * align + align / 2 + 37) as usize;
        let src_1d: Vec<u8> = (0..len_1d + 128).map(|i| (i * 31 + 7) as u8).collect();
        let span_1d = Span {
            source: remote_region(),
            source_offset: 64,
            destination: target_region(),
            destination_offset: 16,
            bytes: len_1d as u64,
            rows: 1,
            source_pitch: len_1d as u64,
            destination_pitch: len_1d as u64,
        };
        let waves_1d = remote_waves(&[(0, span_1d)], wave_bytes);
        assert_eq!(waves_1d.len(), 3);
        let mut dst_1d = vec![0_u8; len_1d + 64];
        replay_waves(&waves_1d, &src_1d, &mut dst_1d, wave_bytes);
        assert_eq!(&dst_1d[16..16 + len_1d], &src_1d[64..64 + len_1d]);

        // 2D pitched remote span exceeding `wave_bytes` splits across multiple waves.
        let rows = 8_usize;
        let row_bytes = (align / 2 + 300) as usize;
        let src_pitch = (align + 300) as usize;
        let dst_pitch = (align / 2 + 500) as usize;
        let src_2d: Vec<u8> = (0..rows * src_pitch + 128)
            .map(|i| (i * 17 + 3) as u8)
            .collect();
        let span_2d = Span {
            source: remote_region(),
            source_offset: 32,
            destination: target_region(),
            destination_offset: 24,
            bytes: row_bytes as u64,
            rows: rows as u64,
            source_pitch: src_pitch as u64,
            destination_pitch: dst_pitch as u64,
        };
        let waves_2d = remote_waves(&[(0, span_2d)], wave_bytes);
        assert!(waves_2d.len() > 1);
        let mut dst_2d = vec![0_u8; rows * dst_pitch + 64];
        replay_waves(&waves_2d, &src_2d, &mut dst_2d, wave_bytes);
        for row in 0..rows {
            let s = 32 + row * src_pitch;
            let d = 24 + row * dst_pitch;
            assert_eq!(&dst_2d[d..d + row_bytes], &src_2d[s..s + row_bytes]);
        }

        // Wide-stride 2D remote span (source pitch > wave_bytes) splits into 1-row pieces.
        let wide_stride = Span {
            source: remote_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: 1024,
            rows: 3,
            source_pitch: wave_bytes + 4096,
            destination_pitch: 1024,
        };
        let src_wide: Vec<u8> = (0..(3 * (wave_bytes + 4096)) as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        let waves_wide = remote_waves(&[(0, wide_stride)], wave_bytes);
        assert_eq!(waves_wide.len(), 1);
        assert_eq!(waves_wide[0].len(), 3);
        let mut dst_wide = vec![0_u8; 3 * 1024];
        replay_waves(&waves_wide, &src_wide, &mut dst_wide, wave_bytes);
        for row in 0..3 {
            let s = row * (wave_bytes + 4096) as usize;
            let d = row * 1024;
            assert_eq!(&dst_wide[d..d + 1024], &src_wide[s..s + 1024]);
        }
    }

    #[test]
    fn local_and_small_remote_spans_stay_in_one_wave() {
        const CAP: u64 = 128 << 20;
        assert_eq!(remote_wave_bytes(None, 4), None);
        let wave_bytes = remote_wave_bytes(Some(CAP), 4).unwrap();
        assert_eq!(wave_bytes, CAP / 4);
        assert_eq!(remote_wave_bytes(Some(CAP), 1), Some(CAP));
        assert_eq!(remote_wave_bytes(Some(CAP), 8), Some(CAP / 8));

        let local = Span {
            source: local_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: wave_bytes * 4,
            rows: 1,
            source_pitch: wave_bytes * 4,
            destination_pitch: wave_bytes * 4,
        };
        let small_remote = Span {
            source: remote_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: 8192,
            rows: 1,
            source_pitch: 8192,
            destination_pitch: 8192,
        };
        let waves = remote_waves(&[(0, local), (1, small_remote)], wave_bytes);
        assert_eq!(waves.len(), 1);
        let rounds: Vec<u32> = waves[0].iter().map(|(round, _)| *round).collect();
        assert_eq!(rounds, [0, 1]);
    }

    #[test]
    fn halve_wave_budget_monotonically_converges_to_alignment_without_magic_constants() {
        let align = crate::transfer::staging::alignment();
        // Zero remote bytes (local-only wave) or already at a single page cannot split further.
        assert_eq!(halve_wave_budget(None, 0), None);
        assert_eq!(halve_wave_budget(None, align), None);
        assert_eq!(halve_wave_budget(Some(align), align * 8), None);

        // Strictly monotonic halving down to `align` from an unbounded multi-page wave.
        let mut budget = None;
        let mut cur = align * 16;
        let mut steps = Vec::new();
        while let Some(next) = halve_wave_budget(budget, cur) {
            assert!(next < cur);
            assert_eq!(next % align, 0);
            steps.push(next);
            budget = Some(next);
            cur = next;
        }
        assert_eq!(steps, vec![align * 8, align * 4, align * 2, align]);

        // Odd multiple above `align` still strictly decreases down to `align`.
        assert_eq!(halve_wave_budget(None, align * 3), Some(align));

        // Multi-endpoint wave reports the largest single `(endpoint, transport)` footprint.
        let make_remote = |endpoint: &str, bytes: u64| Span {
            source: Region::Remote {
                endpoint: endpoint.to_owned(),
                region: Box::new(Region::Tensor {
                    key: Key([1; 32]),
                    at: Some(Location::Device { gpu: [2; 16] }),
                }),
                transport: hlse::kv::Transport::Nixl,
            },
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes,
            rows: 1,
            source_pitch: bytes,
            destination_pitch: bytes,
        };
        let wave = vec![
            (0, make_remote("10.0.0.1:41001", align * 3)),
            (0, make_remote("10.0.0.1:41001", align * 5)),
            (0, make_remote("10.0.0.2:41001", align * 4)),
        ];
        assert_eq!(max_remote_endpoint_bytes(&wave), align * 8);
    }
}
