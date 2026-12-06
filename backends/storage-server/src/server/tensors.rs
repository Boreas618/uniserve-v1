//! The requests the server's ledger decides ([`super::ledger`]): a head's claims, epochs and
//! retention, a worker's allocations, puts, maps and write access, the GPUs' quotas, and the
//! host's admission of new host storage. Each request becomes one input of the ledger; its
//! response is made from what the ledger answered.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Claim, Claimant, ErrorKind, FabricHandle, HostStorage, Key, Location, Mode, Response, Scope,
    Segment, StorageRecord, StorageTag, TensorRecord, Tensors, Usage,
};
use hlse_core::device_storage::{Allocate, Done, Put, Refusal};

use super::ledger::{
    Answer, Backing, Input, Meta, access_of, mode_of, random_token, refused, token,
};
use super::{Attachment, Handling, Server, invalid, resource};
use crate::ClientId;
use crate::memory;

/// A worker's device storage allocation that the Transfer Server makes for the ledger, until
/// it reports it ([`Server::worker_allocated`]).
///
/// For a worker's [`Request::Allocate`], request `request` of client `client`, whose response it
/// is.
///
/// [`Request::Allocate`]: ::storage::protocol::Request::Allocate
pub(super) struct Pending {
    allocate: Allocate,
    client: ClientId,
    request: u64,
    gpu: [u8; 16],
    segment: Option<Segment>,
}

/// Who reserves on a GPU's quota ([`Server::reserve`]).
#[derive(Clone)]
pub(super) enum Reserver {
    /// A worker, in its deployment's quota.
    Worker { deployment: String },
    /// The Transfer Server, in every quota of the GPU.
    Transfer,
}

impl Server {
    /// `claim`: see [`::storage::protocol::Request::Claim`], by `claimant` for `scopes`.
    /// Returns the handling result together with any uncommitted trial epochs that were rolled
    /// back so the caller can notify the buffer pool sessions.
    pub(super) fn claim(
        &mut self,
        id: ClientId,
        deployment: &str,
        (claimant, scopes): (Claimant, &[Scope]),
        epoch: u64,
        retire: &[u64],
    ) -> Result<(Handling, Vec<u64>), (ErrorKind, String)> {
        let what = format!("claiming epoch {epoch} of {deployment}");
        let deployment_id = self.names.deployment_id(deployment);
        // The numbers the deployment's epochs name their claimants by: a claimant they no
        // longer name gives its number up.
        let named: BTreeSet<u8> = self
            .ledger
            .deployment(deployment_id)
            .into_iter()
            .flat_map(|entry| &entry.named)
            .flat_map(|(_, claimants)| claimants.iter().map(|(claimant, _)| *claimant))
            .collect();
        let claimant = self
            .names
            .claimant_id(deployment_id, claimant, &named)
            .ok_or_else(|| invalid(&format!("{what}: every claimant number is taken")))?;
        let scopes = self.names.scope_ids(scopes);
        let secret = random_token().map_err(resource)?;
        let input = Input::Claim {
            head: id,
            claimant,
            scopes,
            epoch,
            retire: retire.to_vec(),
            secret,
        };
        match self.take(input) {
            Answer::Done(Done::Claimed {
                secret,
                rolled_back,
                ..
            }) => {
                tracing::info!(deployment, epoch, ?retire, "a head claimed the deployment");
                let claim = Claim(secret.to_le_bytes());
                Ok((
                    Handling::Response(Response::Claimed { claim }, Vec::new()),
                    rolled_back,
                ))
            }
            Answer::Wait => Ok((Handling::Wait, Vec::new())),
            Answer::Refused(Refusal::NotHead) => Err((
                ErrorKind::Claimed,
                format!("deployment {deployment} has a connected head"),
            )),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// `unclaim`: see [`::storage::protocol::Request::Unclaim`]. Every claimant of `epoch` stops
    /// naming `scopes`, and the epoch's retention of them ends.
    pub(super) fn unclaim(
        &mut self,
        id: ClientId,
        deployment: &str,
        epoch: u64,
        scopes: &[Scope],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("ending epoch {epoch}'s retention of scopes of {deployment}");
        let scopes = self.names.scope_ids(scopes);
        match self.take(Input::Unclaim {
            head: id,
            epoch,
            scopes,
        }) {
            Answer::Done(Done::Retained { released }) => {
                tracing::info!(
                    deployment,
                    epoch,
                    released,
                    "a head ended an epoch's retention of scopes"
                );
                Ok(Handling::Response(
                    Response::Unclaimed { released },
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::NotHead) => {
                Err(invalid("only the claiming head ends an epoch's scopes"))
            }
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// Publish a committed set atomically before any reader can observe it.
    /// Returns the response together with newly published epochs so the caller can commit them
    /// in the buffer pool sessions.
    pub(super) fn publish_epochs(
        &mut self,
        id: ClientId,
        deployment: &str,
        epochs: &[u64],
    ) -> Result<(Handling, Vec<u64>), (ErrorKind, String)> {
        let what = format!("publishing epochs {epochs:?} of {deployment}");
        match self.take(Input::Publish {
            head: id,
            epochs: epochs.to_vec(),
        }) {
            Answer::Done(Done::Published { newly }) => {
                Ok((Handling::Response(Response::Published, Vec::new()), newly))
            }
            Answer::Refused(Refusal::NotHead) => {
                Err(invalid("only the claiming head publishes committed epochs"))
            }
            Answer::Refused(Refusal::UnheldEpoch) => {
                Err(invalid("only claimed epochs can be published"))
            }
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// `keep_weights`: see [`::storage::protocol::Request::KeepWeights`]. Refused unless the
    /// caller is the deployment's head.
    pub(super) fn keep_weights(
        &mut self,
        id: ClientId,
        deployment: &str,
        epochs: &[u64],
        cache_keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("keeping epochs {epochs:?} of {deployment} as their weights");
        match self.take(Input::KeepWeights {
            head: id,
            epochs: epochs.to_vec(),
            keep_exclusive: cache_keys.to_vec(),
        }) {
            Answer::Done(Done::Retained { released }) => {
                tracing::info!(
                    deployment,
                    ?epochs,
                    released,
                    "epochs retain their weights and rollback cache"
                );
                Ok(Handling::Response(
                    Response::Retained { released },
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::NotHead) => Err(invalid(&format!(
                "only the head that claimed {deployment} keeps its epochs' weights"
            ))),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// Refuse `bytes` of new host storage that the host cannot hold: its
    /// available storage less the server's reserve and what retained storage
    /// have yet to allocate.
    pub(super) fn admit_host(&self, bytes: u64) -> Result<(), (ErrorKind, String)> {
        let host = self.host_storage().map_err(resource)?;
        let room = host.room();
        if bytes > room {
            return Err((
                ErrorKind::Resource,
                format!(
                    "{bytes} bytes of host storage exceed the {room} bytes the host can hold: \
                    {} bytes available, less {} bytes retained storage has yet to allocate and \
                     the server's reserve of {} bytes",
                    host.available, host.unallocated, host.reserve
                ),
            ));
        }
        Ok(())
    }

    /// What the host admits of new host storage now ([`Self::admit_host`]).
    pub(super) fn host_storage(&self) -> io::Result<HostStorage> {
        Ok(HostStorage {
            available: platform::host::available_memory()?,
            reserve: self.settings.server.host_reserve_bytes(),
            // Every host storage the server holds (a host region's parts among them) was
            // admitted whole as it was created: what it has yet to allocate counts here.
            unallocated: self
                .storages
                .values()
                .filter(|storage| matches!(storage.record.location, Location::Host { .. }))
                .map(|storage| {
                    let allocated = rustix::fs::fstat(&storage.descriptor)
                        .map_or(0, |stat| (stat.st_blocks as u64).saturating_mul(512));
                    storage.record.bytes.saturating_sub(allocated)
                })
                .sum::<u64>(),
        })
    }

    /// `reserve`: see [`::storage::protocol::Request::Quota`]. A worker reserves in its
    /// deployment's quota, the Transfer Server in every quota of the GPU.
    pub(super) fn reserve(
        &mut self,
        (id, request_id): (ClientId, u64),
        reserver: Reserver,
        gpu: [u8; 16],
        (total, limit): (u64, Option<u64>),
        items: &[(StorageTag, u64)],
    ) -> Result<Handling, (ErrorKind, String)> {
        let allowed = |tag: &StorageTag| match &reserver {
            Reserver::Worker { .. } => {
                matches!(
                    tag,
                    StorageTag::GraphPool
                        | StorageTag::Process
                        | StorageTag::Staging
                        | StorageTag::Sanitizer
                        | StorageTag::Private
                )
            }
            Reserver::Transfer => {
                matches!(tag, StorageTag::Staging | StorageTag::TransferContext)
            }
        };
        if let Some(&(tag, _)) = items.iter().find(|(tag, _)| !allowed(tag)) {
            return Err(invalid(&match &reserver {
                Reserver::Worker { .. } => format!("a worker reserves no {}", tag.name()),
                Reserver::Transfer => {
                    format!("the Transfer Server reserves no {}", tag.name())
                }
            }));
        }
        let location = self.names.location_id(Location::Device { gpu })?;
        let owner = match reserver {
            Reserver::Worker { .. } => hlse_core::device_storage::WindowOwner::Proc(id),
            Reserver::Transfer => hlse_core::device_storage::WindowOwner::TransferServer,
        };
        let (raises_bytes, in_quota) = self.reservation_raise_delta(id, &reserver, location, items);
        let caller_dep_epoch = match reserver {
            Reserver::Worker { .. } => self.proc_dep_epoch(id),
            Reserver::Transfer => None,
        };
        if raises_bytes > 0
            && self.must_queue_on(location, owner)
            && let Some(held) = self.try_enqueue_admission(
                (id, request_id),
                owner,
                caller_dep_epoch,
                location,
                (raises_bytes, in_quota),
                Box::new(super::reclaim::QuotaWaiter {
                    reserver: reserver.clone(),
                    gpu,
                    location,
                    total,
                    limit,
                    tags: items.to_vec(),
                }),
            )
        {
            return Ok(held);
        }
        let prev_usage = self.device_total_usage(location);
        match self.try_reserve_immediate(id, reserver.clone(), gpu, (total, limit), items) {
            Ok(handling) => {
                if self.device_total_usage(location) < prev_usage {
                    self.reclaim.note_freed_gpu(location);
                }
                Ok(handling)
            }
            Err((ErrorKind::Quota, msg)) if raises_bytes > 0 => {
                if let Some(held) = self.try_enqueue_admission(
                    (id, request_id),
                    owner,
                    caller_dep_epoch,
                    location,
                    (raises_bytes, in_quota),
                    Box::new(super::reclaim::QuotaWaiter {
                        reserver,
                        gpu,
                        location,
                        total,
                        limit,
                        tags: items.to_vec(),
                    }),
                ) {
                    Ok(held)
                } else {
                    Err((ErrorKind::Quota, msg))
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Computes the exact positive raise in bytes (`0` if non-increasing) and whether any raised
    /// tag counts inside the deployment's quota.
    pub(super) fn reservation_raise_delta(
        &self,
        id: ClientId,
        reserver: &Reserver,
        location: hlse_core::device_storage::LocationId,
        items: &[(StorageTag, u64)],
    ) -> (u64, bool) {
        let mut add: u64 = 0;
        let mut in_quota = false;
        for &(tag, new_bytes) in items {
            let Some(iid) = tag.slot_id() else {
                continue;
            };
            let cur = match reserver {
                Reserver::Worker { .. } => self
                    .ledger
                    .list_procs()
                    .find(|(pid, _)| *pid == id)
                    .and_then(|(_, st)| {
                        st.reservations
                            .iter()
                            .find(|((loc, it), _)| *loc == location && *it == iid)
                            .map(|(_, b)| *b)
                    })
                    .unwrap_or(0),
                Reserver::Transfer => self
                    .ledger
                    .transfer_reservations()
                    .iter()
                    .find(|((loc, it), _)| *loc == location && *it == iid)
                    .map_or(0, |(_, b)| *b),
            };
            if new_bytes > cur {
                add = add.saturating_add(new_bytes - cur);
                if tag.in_quota() {
                    in_quota = true;
                }
            }
        }
        (add, in_quota)
    }

    /// Attempts to apply a reservation directly against [`DeviceStorage`] without queuing.
    pub(super) fn try_reserve_immediate(
        &mut self,
        id: ClientId,
        reserver: Reserver,
        gpu: [u8; 16],
        (total, limit): (u64, Option<u64>),
        items: &[(StorageTag, u64)],
    ) -> Result<Handling, (ErrorKind, String)> {
        let numbered: Vec<_> = items
            .iter()
            .filter_map(|(tag, bytes)| Some((tag.slot_id()?, *bytes)))
            .collect();
        let location = self.names.location_id(Location::Device { gpu })?;
        let what = format!("reserving on GPU {}", ::storage::protocol::gpu_name(&gpu));
        let owner = match reserver {
            Reserver::Worker { .. } => hlse_core::device_storage::WindowOwner::Proc(id),
            Reserver::Transfer => hlse_core::device_storage::WindowOwner::TransferServer,
        };
        let (input, deployment) = match reserver {
            Reserver::Worker { deployment } => (
                Input::Reserve {
                    proc_id: id,
                    gpu: location,
                    limit,
                    items: numbered.clone(),
                },
                Some(deployment),
            ),
            Reserver::Transfer => (
                Input::TransferServerReserve {
                    gpu: location,
                    items: numbered.clone(),
                },
                None,
            ),
        };
        match self.take(input) {
            Answer::Done(Done::Reserved { .. }) => {
                // Clear any prior measurement overrun for items whose exact reservation was just
                // accepted cleanly into `DeviceStorage`.
                for &(iid, _) in &numbered {
                    self.clear_overrun(owner, location, iid);
                }
                // The GPU's total as the last process that reserved on it stated it.
                if total > 0 {
                    self.totals.insert(gpu, total);
                }
                Ok(Handling::Response(
                    Response::Usage(Usage {
                        quotas: self.quotas_for(Some(id), &[gpu], deployment.as_deref()),
                        host: self.host_storage().map_err(resource)?,
                        tasks: Vec::new(),
                    }),
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployments: Vec<String> = match deployment {
                    Some(deployment) => vec![deployment],
                    None => self
                        .quotas_of(&[gpu], None)
                        .into_iter()
                        .filter_map(|quota| quota.deployment)
                        .collect(),
                };
                let mut refusal = refused(Refusal::QuotaExceeded, &what);
                for deployment in deployments {
                    refusal = self.quota_refusal(&deployment, location, &what);
                }
                Err(refusal)
            }
            Answer::Refused(Refusal::DeviceExceeded) => Err(self.device_refusal(location, &what)),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// `retain`: the copies on `at` of the listed keys that exist are held for the caller's
    /// scope in its epoch, and the epoch releases every other tensor of the scope; other epochs
    /// keep theirs.
    pub(super) fn retain(
        &mut self,
        id: ClientId,
        keys: &[Key],
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        let at = self.names.location_ids(at)?;
        match self.take(Input::Retain {
            proc_id: id,
            keys: keys.to_vec(),
            at,
        }) {
            Answer::Done(Done::Retained { released }) => Ok(Handling::Response(
                Response::Retained { released },
                Vec::new(),
            )),
            Answer::Refused(reason) => Err(refused(reason, "retaining tensors")),
            _ => Err(unanswered("retaining tensors")),
        }
    }

    /// `get`: see [`::storage::protocol::Request::Get`].
    pub(super) fn get(
        &mut self,
        id: ClientId,
        keys: &[Key],
        mode: Mode,
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        let at = self.names.location_ids(at)?;
        let grant = match self.take(Input::Get {
            proc_id: id,
            keys: keys.to_vec(),
            at,
            mode: mode_of(mode),
        }) {
            Answer::Grant(grant) => grant,
            Answer::Wait => return Ok(Handling::Wait),
            Answer::Refused(reason) => return Err(refused(reason, "mapping tensors")),
            _ => return Err(unanswered("mapping tensors")),
        };

        // Each storage once, in the order the grant lists them, which the tensors index.
        let mut index = BTreeMap::new();
        let mut storages = Vec::with_capacity(grant.storages().len());
        let mut attachments = Vec::with_capacity(grant.storages().len());
        for (storage, _, _) in grant.storages() {
            let Some(backing) = self.storages.get(storage) else {
                return Err(invalid(&format!("storage {storage} has no descriptor")));
            };
            index.insert(*storage, storages.len() as u32);
            storages.push(backing.record);
            attachments.push(Attachment::Storage(*storage));
        }
        let tensors = grant
            .tensors()
            .iter()
            .filter_map(|granted| {
                let storage = *index.get(&granted.storage)?;
                Some(Meta::decode(&granted.meta).record(
                    granted.key,
                    storage,
                    (granted.offset, granted.len),
                    granted.access,
                ))
            })
            .collect();
        Ok(Handling::Response(
            Response::Tensors(Tensors {
                tensors,
                storages,
                missing: grant.missing().clone(),
            }),
            attachments,
        ))
    }

    /// `allocate`: see [`::storage::protocol::Request::Allocate`], request `request` of the
    /// worker `id`. Host storage is created here and responded at once; device storage is the
    /// Transfer Server's to create, and its request is responded once it reported it
    /// ([`Self::allocated`]).
    pub(super) fn allocate(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Location::Device { gpu } = location {
            let location_id = self.names.location_id(location)?;
            let owner = hlse_core::device_storage::WindowOwner::Proc(id);
            let caller_dep_epoch = self.proc_dep_epoch(id);
            if self.must_queue_on(location_id, owner)
                && let Some(held) = self.try_enqueue_admission(
                    (id, request),
                    owner,
                    caller_dep_epoch,
                    location_id,
                    (bytes, true),
                    Box::new(super::reclaim::AllocateWaiter {
                        location: location_id,
                        gpu,
                        bytes,
                        segment,
                    }),
                )
            {
                return Ok(held);
            }
            match self.try_allocate_immediate((id, request), location, bytes, segment) {
                Ok(handling) => return Ok(handling),
                Err((ErrorKind::Quota, msg)) => {
                    if let Some(held) = self.try_enqueue_admission(
                        (id, request),
                        owner,
                        caller_dep_epoch,
                        location_id,
                        (bytes, true),
                        Box::new(super::reclaim::AllocateWaiter {
                            location: location_id,
                            gpu,
                            bytes,
                            segment,
                        }),
                    ) {
                        return Ok(held);
                    }
                    return Err((ErrorKind::Quota, msg));
                }
                Err(err) => return Err(err),
            }
        }
        self.try_allocate_immediate((id, request), location, bytes, segment)
    }

    /// Attempts to allocate storage immediately against [`DeviceStorage`] without queuing.
    pub(super) fn try_allocate_immediate(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("allocating {bytes} bytes of storage");
        let location_id = self.names.location_id(location)?;
        let allocate = match self.take(Input::Allocate {
            proc_id: id,
            location: location_id,
            bytes,
            tag: request,
        }) {
            Answer::Allocate(allocate) => allocate,
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployment = self.deployment_of_proc(id);
                return Err(self.quota_refusal(&deployment, location_id, &what));
            }
            Answer::Refused(Refusal::DeviceExceeded) => {
                return Err(self.device_refusal(location_id, &what));
            }
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(unanswered(&what)),
        };
        match location {
            Location::Host { numa_node } => {
                // The host admits it whole, as the server creates it; the ledger counts it at
                // the size the server made it.
                let created = self.admit_host(bytes).and_then(|()| {
                    memory::shared_memory("hlse-storage", bytes, numa_node, false).map_err(resource)
                });
                match created {
                    Ok((descriptor, observed)) => Ok(self.grant(
                        id,
                        allocate.done(observed),
                        (location, segment, None),
                        descriptor,
                    )),
                    Err(refusal) => {
                        self.allocation_failed(allocate);
                        Err(refusal)
                    }
                }
            }
            Location::Device { gpu } => {
                let Some(transfer_server) = self.transfers.client else {
                    self.allocation_failed(allocate);
                    if self.transfers.starting() {
                        return Ok(Handling::Wait);
                    }
                    return Err(super::transfers::unavailable());
                };
                self.events.push((
                    transfer_server,
                    ::storage::protocol::Event::Allocate {
                        request: allocate.storage(),
                        gpu,
                        bytes,
                    },
                    Vec::new(),
                ));
                self.allocating.insert(
                    allocate.storage(),
                    Pending {
                        allocate,
                        client: id,
                        request,
                        gpu,
                        segment,
                    },
                );
                Ok(Handling::Held)
            }
        }
    }

    /// The ledger takes `done`, an allocation's end for worker `id`, created over `descriptor`
    /// at `location` for `segment`, with the fabric handle its creator exported: the response
    /// grants the storage, or refuses it, freeing it.
    fn grant(
        &mut self,
        id: ClientId,
        done: Input,
        (location, segment, fabric): (Location, Option<Segment>, Option<FabricHandle>),
        descriptor: OwnedFd,
    ) -> Handling {
        let what = "allocating storage";
        match self.take(done) {
            Answer::Granting(granting) => {
                let storage = granting.storage();
                let record = StorageRecord {
                    location,
                    bytes: granting.bytes(),
                    segment,
                    fabric,
                };
                self.back(storage, Backing { record, descriptor });
                Handling::Response(
                    Response::Allocated { storage, record },
                    vec![Attachment::Storage(storage)],
                )
            }
            Answer::Refused(reason) => {
                let (kind, message) = match reason {
                    Refusal::QuotaExceeded => {
                        let deployment = self.deployment_of_proc(id);
                        match self.names.find_location(&location) {
                            Some(location) => self.quota_refusal(&deployment, location, what),
                            None => refused(reason, what),
                        }
                    }
                    Refusal::DeviceExceeded => match self.names.find_location(&location) {
                        Some(location) => self.device_refusal(location, what),
                        None => refused(reason, what),
                    },
                    reason => refused(reason, what),
                };
                Handling::Response(Response::Error { kind, message }, Vec::new())
            }
            _ => {
                let (kind, message) = unanswered(what);
                Handling::Response(Response::Error { kind, message }, Vec::new())
            }
        }
    }

    /// The Transfer Server created the device storage of a worker's pending ledger storage
    /// `storage` (`descriptor`, `bytes` long as it made it, exporting `fabric`), or `failure`
    /// says why it did not. Storage with a fabric handle that the server does not retain after
    /// all is released at once, so the Transfer Server holds no creating handle of it.
    pub(super) fn worker_allocated(
        &mut self,
        storage: u64,
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        let Some(Pending {
            allocate,
            client,
            request,
            gpu,
            segment,
        }) = self.allocating.remove(&storage)
        else {
            if fabric.is_some() {
                self.storage_released(storage);
            }
            return;
        };
        let handling = match (failure, descriptor) {
            (None, Some(descriptor)) => self.grant(
                client,
                allocate.done(bytes),
                (Location::Device { gpu }, segment, fabric),
                descriptor,
            ),
            (failure, _) => {
                self.allocation_failed(allocate);
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                Handling::Response(
                    Response::Error {
                        kind: ErrorKind::Resource,
                        message: format!("creating device storage: {reason}"),
                    },
                    Vec::new(),
                )
            }
        };
        // A refused grant freed the storage; the worker's next requests, served below,
        // release a granted one through the ledger.
        if fabric.is_some() && !self.storages.contains_key(&storage) {
            self.storage_released(storage);
        }
        if let Handling::Response(reply, attachments) = handling {
            self.respond(client, request, reply, &attachments);
        }
        if let Some(entry) = self.clients.get_mut(&client) {
            entry.held = false;
        }
        self.serve_queue(client);
    }

    /// The Transfer Server ended: every worker allocation it owed fails, and the request that
    /// waits for it learns why.
    pub(super) fn fail_worker_allocations(&mut self) {
        let requests: Vec<u64> = self.allocating.keys().copied().collect();
        for request in requests {
            self.worker_allocated(request, (0, None), Some("the Transfer Server ended"), None);
        }
    }

    /// `put`: see [`::storage::protocol::Request::Put`].
    pub(super) fn put(
        &mut self,
        id: ClientId,
        storages: &[u64],
        tensors: &[TensorRecord],
    ) -> Result<Handling, (ErrorKind, String)> {
        let mut puts = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let Some(storage) = storages.get(tensor.storage as usize) else {
                return Err(invalid(&format!("{} names no storage", tensor.name)));
            };
            if tensor.shape.len() != tensor.strides.len() {
                return Err(invalid(&format!("{} has one stride per axis", tensor.name)));
            }
            // A copy or an exposure reaches the tensor's stated bytes alone, so its elements lie
            // within them; an element type the server does not know the width of is taken at
            // its stated length.
            if let Some(extent) = tensor_bytes(&tensor.dtype, &tensor.shape, &tensor.strides)
                && extent > tensor.bytes
            {
                return Err(invalid(&format!(
                    "{}'s elements take {extent} bytes, past its {} bytes",
                    tensor.name, tensor.bytes
                )));
            }
            puts.push(Put {
                key: tensor.key,
                access: access_of(tensor.access),
                storage: *storage,
                offset: tensor.offset,
                len: tensor.bytes,
                meta: Meta::of(tensor).encode(),
            });
        }
        // Every storage the request names goes to the ledger, a storage no tensor lies in among
        // them: the put frees it.
        match self.take(Input::Put {
            proc_id: id,
            tensors: puts,
            storages: storages.to_vec(),
        }) {
            Answer::Done(Done::Put) => Ok(Handling::Response(Response::Put, Vec::new())),
            Answer::Refused(reason) => Err(refused(reason, "putting tensors")),
            _ => Err(unanswered("putting tensors")),
        }
    }

    /// `promote`: see [`::storage::protocol::Request::Promote`].
    pub(super) fn promote(
        &mut self,
        id: ClientId,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        match self.take(Input::Promote {
            proc_id: id,
            keys: keys.to_vec(),
        }) {
            Answer::Done(Done::Promoted) => Ok(Handling::Response(Response::Promoted, Vec::new())),
            Answer::Wait => Ok(Handling::Wait),
            Answer::Refused(reason) => Err(refused(reason, "promoting tensors held in standby")),
            _ => Err(unanswered("promoting tensors held in standby")),
        }
    }

    /// `release`: see [`::storage::protocol::Request::Release`].
    pub(super) fn release(
        &mut self,
        id: ClientId,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        match self.take(Input::ReleaseWrite {
            proc_id: id,
            keys: keys.to_vec(),
        }) {
            Answer::Done(Done::Released) => Ok(Handling::Response(Response::Released, Vec::new())),
            Answer::Refused(reason) => Err(refused(reason, "giving up write access")),
            _ => Err(unanswered("giving up write access")),
        }
    }

    /// Whether worker `id` is a worker of its deployment's current head, of an epoch the
    /// deployment holds: only such a worker reaches its deployment's sessions and host regions.
    pub(super) fn current(&self, id: ClientId) -> bool {
        self.ledger.proc(id).is_some_and(|process| {
            process.claim > 0
                && self
                    .ledger
                    .deployment(process.identity.deployment)
                    .is_some_and(|entry| {
                        entry.claim == process.claim && entry.epochs.contains(&process.epoch)
                    })
        })
    }
}

/// A claim token as the ledger states it, for a worker's or a head's hello.
pub(super) fn stated(claim: Option<Claim>) -> Option<u128> {
    claim.map(token)
}

/// The refusal of a request the ledger answered with nothing it could answer it with.
fn unanswered(what: &str) -> (ErrorKind, String) {
    (
        ErrorKind::Resource,
        format!("{what}: the server's ledger gave no answer"),
    )
}

pub(super) fn stale(pid: i32, scope: &Scope, epoch: u64) -> (ErrorKind, String) {
    (
        ErrorKind::Invalid,
        format!(
            "process {pid} of {scope} in epoch {epoch} belongs to a previous head of its \
             deployment or to an epoch its head does not hold"
        ),
    )
}

/// The bytes a tensor's elements take, from its first: one element past the farthest an index
/// of its shape reaches along its strides, at its element type's width; `None` for an element
/// type the server does not know the width of, or an extent that overflows. A tensor with an
/// axis of no element takes none.
fn tensor_bytes(dtype: &str, shape: &[u64], strides: &[u64]) -> Option<u64> {
    let width: u64 = match dtype {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" | "float4_e2m1fn_x2" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" => 8,
        _ => return None,
    };
    if shape.len() != strides.len() {
        return None;
    }
    if shape.contains(&0) {
        return Some(0);
    }
    let farthest = shape
        .iter()
        .zip(strides)
        .try_fold(0_u64, |reach, (&size, &stride)| {
            (size - 1)
                .checked_mul(stride)
                .and_then(|along| reach.checked_add(along))
        })?;
    farthest.checked_add(1)?.checked_mul(width)
}

#[cfg(test)]
mod tests {
    use super::tensor_bytes;

    /// A tensor's bytes are its elements' extent along its strides: a byte tensor's length, a
    /// row-major matrix's elements, a column of one alone, and nothing for an unknown type.
    #[test]
    fn a_tensor_takes_the_bytes_its_strides_reach() {
        assert_eq!(tensor_bytes("uint8", &[4096], &[1]), Some(4096));
        assert_eq!(tensor_bytes("bfloat16", &[3, 4], &[4, 1]), Some(24));
        assert_eq!(tensor_bytes("float32", &[3], &[4]), Some(36));
        assert_eq!(tensor_bytes("float32", &[0, 4], &[4, 1]), Some(0));
        assert_eq!(tensor_bytes("complex32", &[1], &[1]), None);
        assert_eq!(tensor_bytes("uint8", &[u64::MAX, 2], &[2, 1]), None);
    }
}
