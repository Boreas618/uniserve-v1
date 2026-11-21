//! Deployment claims, epoch lifecycle, GPU/host quotas, and tensor retention/ownership
//! operations on [`Server`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;

use ::storage::protocol::{
    Allocation, Claim, Claimant, ErrorKind, HostStorage, Item, Key, Location, Mode, Sharing, Quota,
    Response, Scope, StorageRecord, TensorRecord, Tensors, Usage,
};

use super::quota;
use super::{
    Attachment, Deployment, Handling, Holder, Server, StorageEntry, StorageId, TensorEntry,
    TensorId, invalid, resource,
};
use crate::ClientId;
use crate::memory;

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
        if let Some(entry) = self.deployments.get(deployment)
            && let Some(head) = entry.head
            && head != id
            && self.clients.contains_key(&head)
        {
            return Err((
                ErrorKind::Claimed,
                format!("deployment {deployment} has a connected head"),
            ));
        }
        // The head that holds the claim keeps it for every epoch it claims:
        // its workers, of any epoch, stay current.
        let held = self
            .deployments
            .get(deployment)
            .filter(|entry| entry.head == Some(id))
            .map(|entry| entry.claim);
        if held.is_none() {
            // Every process that holds access to the deployment's tensors
            // under a previous claim, and every worker of a previous claim
            // still connected, is out before the new claim stands.
            let current = self.deployments.get(deployment).map(|entry| entry.claim);
            let mut victims: Vec<Holder> = self
                .tensors
                .values()
                .flat_map(|tensor| tensor.writer.iter().chain(&tensor.standby))
                .filter(|holder| holder.scope.deployment == deployment)
                .filter(|holder| Some(holder.claim) != current || current.is_none())
                .cloned()
                .collect();
            victims.extend(
                self.clients
                    .iter()
                    .filter(|(other, _)| **other != id)
                    .filter_map(|(other, client)| match (&client.role, &client.pidfd) {
                        (
                            Some(::storage::protocol::Role::Worker {
                                scope,
                                generation,
                                claim,
                                epoch,
                            }),
                            Some(pidfd),
                        ) if scope.deployment == deployment => Some(Holder {
                            client: Some(*other),
                            pid: client.pid,
                            pidfd: Arc::clone(pidfd),
                            scope: scope.clone(),
                            generation: *generation,
                            claim: *claim,
                            epoch: *epoch,
                        }),
                        _ => None,
                    }),
            );
            victims.retain(|victim| !self.shootdowns.finished(&victim.pidfd));
            if let Some(failed) = victims
                .iter()
                .find(|victim| self.shootdowns.failed(&victim.pidfd))
            {
                return Err(shoot_down_failed(failed.pid));
            }
            dedup(&mut victims);
            if !victims.is_empty() {
                return Ok((Handling::Wait(victims), Vec::new()));
            }
        }

        let claim = match held {
            Some(claim) => claim,
            None => Claim(random_token().map_err(resource)?),
        };
        // The head that holds the claim adds and retires epochs. A new head
        // starts from its own epoch: the epochs a previous head kept on
        // trial are discarded with that head, never committed, and the
        // epochs discarded before are forgotten, so that the new head's
        // epochs may take their numbers.
        let previous = self.deployments.get(deployment);
        let trial: BTreeSet<u64> = previous
            .map(|entry| entry.epochs.difference(&entry.published).copied().collect())
            .unwrap_or_default();
        let (mut discarded, mut epochs, mut published, mut claimed) = previous
            .map(|entry| {
                (
                    entry.discarded.clone(),
                    entry.epochs.clone(),
                    entry.published.clone(),
                    entry.claimed.clone(),
                )
            })
            .unwrap_or_default();
        let mut retired: BTreeSet<u64> = retire.iter().copied().collect();
        if held.is_none() {
            retired.extend(trial.iter().filter(|&&old| old != epoch));
            epochs.clear();
            published.clear();
            claimed.clear();
        }
        epochs.insert(epoch);
        discarded.remove(&epoch);
        epochs.retain(|epoch| !retired.contains(epoch));
        published.retain(|epoch| epochs.contains(epoch));
        claimed.retain(|epoch, _| epochs.contains(epoch));
        // The claimant's scopes replace those it named before; the epoch
        // keeps every scope one of its claimants names.
        claimed
            .entry(epoch)
            .or_default()
            .insert(claimant, scopes.iter().cloned().collect());
        let named: BTreeSet<Scope> = claimed
            .get(&epoch)
            .into_iter()
            .flat_map(BTreeMap::values)
            .flatten()
            .cloned()
            .collect();
        // Retiring an uncommitted epoch rolls its update back.
        let mut rolled_back = Vec::new();
        for &old in &trial {
            if retired.contains(&old) {
                rolled_back.push(old);
                discarded.insert(old);
            }
        }
        if held.is_none() {
            discarded.clear();
            // Every process of the previous claim is out (above): nothing it
            // reserved is kept for a relaunch the new head will not make.
            self.quotas.claim_anew(deployment);
        }
        self.deployments.insert(
            deployment.to_owned(),
            Deployment {
                claim,
                head: Some(id),
                epochs,
                claimed,
                published,
                discarded,
            },
        );
        // The epoch's retention of the scopes no claimant of it names ends,
        // and every retired epoch's retention ends.
        let released: Vec<TensorId> = self
            .tensors
            .iter_mut()
            .filter_map(|(id, tensor)| {
                tensor.retainers.retain(|retainer| {
                    retainer.scope.deployment != deployment
                        || !(retired.contains(&retainer.epoch)
                            || (retainer.epoch == epoch && !named.contains(&retainer.scope)))
                });
                tensor.retainers.is_empty().then_some(*id)
            })
            .collect();
        let count = released.len();
        for id in released {
            self.remove_tensor(&id);
        }
        // A retired epoch's quota ends with its storage: the quota then
        // reserves what its successor alone holds, under the successor's.
        self.quotas.retire(deployment, &retired);
        tracing::info!(
            deployment,
            epoch,
            ?claimant,
            ?retire,
            released = count,
            "a head claimed the deployment"
        );
        Ok((
            Handling::Response(Response::Claimed { claim }, Vec::new()),
            rolled_back,
        ))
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
        let entry = self
            .deployments
            .get_mut(deployment)
            .filter(|entry| entry.head == Some(id))
            .ok_or_else(|| invalid("only the claiming head ends an epoch's scopes"))?;
        if let Some(claimants) = entry.claimed.get_mut(&epoch) {
            for named in claimants.values_mut() {
                named.retain(|scope| !scopes.contains(scope));
            }
        }
        let released: Vec<TensorId> = self
            .tensors
            .iter_mut()
            .filter_map(|(tensor_id, tensor)| {
                tensor.retainers.retain(|retainer| {
                    retainer.scope.deployment != deployment
                        || retainer.epoch != epoch
                        || !scopes.contains(&retainer.scope)
                });
                tensor.retainers.is_empty().then_some(*tensor_id)
            })
            .collect();
        let count = released.len() as u64;
        for tensor_id in released {
            self.remove_tensor(&tensor_id);
        }
        tracing::info!(
            deployment,
            epoch,
            scopes = scopes.len(),
            released = count,
            "a head ended an epoch's retention of scopes"
        );
        Ok(Handling::Response(
            Response::Unclaimed { released: count },
            Vec::new(),
        ))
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
        let entry = self
            .deployments
            .get_mut(deployment)
            .filter(|entry| entry.head == Some(id))
            .ok_or_else(|| invalid("only the claiming head publishes committed epochs"))?;
        if epochs.iter().any(|epoch| !entry.epochs.contains(epoch)) {
            return Err(invalid("only claimed epochs can be published"));
        }
        let newly: Vec<_> = epochs
            .iter()
            .copied()
            .filter(|epoch| !entry.published.contains(epoch))
            .collect();
        entry.published.extend(epochs);
        for epoch in epochs {
            entry.discarded.remove(epoch);
        }
        Ok((Handling::Response(Response::Published, Vec::new()), newly))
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

    /// Refuses `bytes` of new device storage on `gpu` that would take
    /// `deployment`'s quota of it past its quota, naming `what`.
    pub(super) fn admit_device(
        &self,
        deployment: &str,
        gpu: [u8; 16],
        bytes: u64,
        what: &str,
    ) -> Result<(), (ErrorKind, String)> {
        for quota in self.quotas_of(&[gpu], Some(deployment)) {
            let (Some(limit), usage) = (quota.limit, quota.usage()) else {
                continue;
            };
            if usage + bytes > limit {
                return Err((
                    ErrorKind::Quota,
                    format!(
                        "{bytes} bytes of {what} would take the usage of GPU {} to {} \
                         bytes, past its quota of {limit} bytes:\n{}",
                        ::storage::protocol::gpu_name(&gpu),
                        usage + bytes,
                        quota.describe()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// What the host admits of new host storage now ([`Self::admit_host`]).
    pub(super) fn host_storage(&self) -> io::Result<HostStorage> {
        Ok(HostStorage {
            available: platform::host::available_memory()?,
            reserve: self.settings.server.host_reserve_bytes(),
            // A host region's parts are storages of their own, admitted whole as each is
            // created: what they have yet to allocate counts here.
            unallocated: self
                .storages
                .values()
                .filter(|storage| matches!(storage.record.location, Location::Host { .. }))
                .map(|storage| {
                    let allocated = rustix::fs::fstat(&storage._descriptor)
                        .map_or(0, |stat| (stat.st_blocks as u64).saturating_mul(512));
                    storage.record.bytes.saturating_sub(allocated)
                })
                .sum::<u64>(),
        })
    }

    /// The device storages on `gpus` (every GPU when empty) that hold tensors: each storage's
    /// record, with its tensors.
    fn retained(&self, gpus: &[[u8; 16]]) -> Vec<(&StorageRecord, Vec<&TensorEntry>)> {
        let mut retained: HashMap<StorageId, (&StorageRecord, Vec<&TensorEntry>)> =
            HashMap::with_capacity(self.storages.len());
        for tensor in self.tensors.values() {
            let Some(storage) = self.storages.get(&tensor.storage) else {
                continue;
            };
            let Location::Device { gpu } = storage.record.location else {
                continue;
            };
            if !gpus.is_empty() && !gpus.contains(&gpu) {
                continue;
            }
            retained
                .entry(tensor.storage)
                .or_insert_with(|| (&storage.record, Vec::with_capacity(1)))
                .1
                .push(tensor);
        }
        retained.into_values().collect()
    }

    /// The quotas of `gpus` (every GPU when empty) of `deployment` (every
    /// deployment when `None`).
    pub(super) fn quotas_of(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        let mut quotas = self.quotas.quotas(
            self.retained(gpus),
            &self.transfer_contexts(),
            &|gpu| gpus.is_empty() || gpus.contains(gpu),
            &|name| deployment.is_none_or(|deployment| name == Some(deployment)),
        );
        for quota in &mut quotas {
            quota.host_link_bytes_per_second = self.host_link(quota.gpu);
        }
        quotas
    }

    /// `reserve`: see [`::storage::protocol::Request::Quota`]. A worker reserves in its
    /// deployment's quota, the Transfer Server in every quota of the GPU.
    pub(super) fn reserve(
        &mut self,
        id: ClientId,
        reserver: quota::Reserver,
        gpu: [u8; 16],
        total: u64,
        quota: Option<u64>,
        items: &[(Item, u64)],
    ) -> Result<Handling, (ErrorKind, String)> {
        let deployment = match &reserver {
            quota::Reserver::Worker { scope, .. } => {
                let worker =
                    |item: &Item| matches!(item, Item::GraphPool | Item::Process | Item::Staging);
                if let Some(&(item, _)) = items.iter().find(|(item, _)| !worker(item)) {
                    return Err(invalid(&format!("a worker reserves no {}", item.name())));
                }
                Some(scope.deployment.clone())
            }
            quota::Reserver::Transfer => {
                let transfer = |item: &Item| matches!(item, Item::Staging | Item::TransferContext);
                if let Some(&(item, _)) = items.iter().find(|(item, _)| !transfer(item)) {
                    return Err(invalid(&format!(
                        "the Transfer Server reserves no {}",
                        item.name()
                    )));
                }
                None
            }
        };
        let previous = self.quotas.reserve(id, reserver, gpu, total, quota, items);
        let after = self.quotas_of(&[gpu], deployment.as_deref());
        if let Some(refusal) = quota::overrun(&after) {
            self.quotas = previous;
            return Err((ErrorKind::Quota, refusal));
        }
        Ok(Handling::Response(
            Response::Usage(Usage {
                quotas: after,
                host: self.host_storage().map_err(resource)?,
                tasks: Vec::new(),
            }),
            Vec::new(),
        ))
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
        if !self
            .deployments
            .get(deployment)
            .is_some_and(|entry| entry.head == Some(id))
        {
            return Err(invalid(&format!(
                "only the head that claimed {deployment} keeps its epochs' weights"
            )));
        }
        let released: Vec<(Key, Location)> = self
            .tensors
            .iter_mut()
            .filter(|((key, _), tensor)| {
                tensor.access == Sharing::Private && !cache_keys.contains(key)
            })
            .filter_map(|(key, tensor)| {
                tensor.retainers.retain(|retainer| {
                    retainer.scope.deployment != deployment || !epochs.contains(&retainer.epoch)
                });
                tensor.retainers.is_empty().then_some(*key)
            })
            .collect();
        let count = released.len() as u64;
        for copy in released {
            self.remove_tensor(&copy);
        }
        // The head stopped these epochs' processes: what they reserved ends
        // with them, however they ended.
        self.quotas.keep_weights(deployment, epochs);
        tracing::info!(
            deployment,
            ?epochs,
            released = count,
            "epochs retain their weights and rollback cache"
        );
        Ok(Handling::Response(
            Response::Retained { released: count },
            Vec::new(),
        ))
    }

    /// Whether a worker of `holder`'s epoch reads `tensor`: its own epoch
    /// published it, or an epoch of its deployment that every epoch reads
    /// did. What an epoch on trial publishes stays its own until its commit,
    /// whichever epochs retain it, and what another deployment publishes is
    /// never seen.
    fn sees(&self, holder: &Holder, tensor: &TensorEntry) -> bool {
        let (deployment, epoch) = &tensor.publisher;
        *deployment == holder.scope.deployment
            && (*epoch == holder.epoch
                || !self
                    .deployments
                    .get(deployment)
                    .is_some_and(|entry| entry.private().contains(epoch)))
    }

    /// Whether `holder` is a worker of its deployment's current head, of an epoch the
    /// deployment holds: only such a worker reaches the deployment's tensors. A process of an
    /// epoch its head has not claimed, or has retired, publishes nothing another epoch could
    /// take for a committed epoch's (`tools/verification/device-storage`, S2).
    pub(super) fn current(&self, holder: &Holder) -> bool {
        self.deployments
            .get(&holder.scope.deployment)
            .is_some_and(|entry| {
                entry.claim == holder.claim && entry.epochs.contains(&holder.epoch)
            })
    }

    /// `retain`: the copies on `at` of the listed keys that exist are held
    /// for the caller's scope in its epoch, and the epoch releases every
    /// other tensor of the scope; other epochs keep theirs.
    pub(super) fn retain(
        &mut self,
        holder: &Holder,
        keys: &[Key],
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.current(holder) {
            return Err(stale(holder));
        }
        // An epoch retains only what it reads, at the locations it names.
        let listed: std::collections::HashSet<TensorId> = keys
            .iter()
            .flat_map(|key| self.copies_of(key, at))
            .filter(|id| {
                self.tensors
                    .get(id)
                    .is_some_and(|tensor| self.sees(holder, tensor))
            })
            .collect();
        let retainer = holder.retainer();
        let mut released = Vec::new();
        for (id, tensor) in &mut self.tensors {
            if listed.contains(id) {
                tensor.retainers.insert(retainer.clone());
            } else if tensor.retainers.remove(&retainer) && tensor.retainers.is_empty() {
                released.push(*id);
            }
        }
        let count = released.len() as u64;
        for id in released {
            self.remove_tensor(&id);
        }
        if count > 0 {
            tracing::info!(
                scope = %holder.scope,
                epoch = holder.epoch,
                generation = holder.generation,
                pid = holder.pid,
                released = count,
                "a worker's retention released its scope's tensors"
            );
        }
        Ok(Handling::Response(
            Response::Retained { released: count },
            Vec::new(),
        ))
    }

    /// Previous holders of `tensor` that must be out before `holder` writes
    /// it, or the error that refuses `holder`.
    fn writer_out(
        &self,
        holder: &Holder,
        writer: Option<&Holder>,
    ) -> Result<Option<Holder>, (ErrorKind, String)> {
        let Some(writer) = writer else {
            return Ok(None);
        };
        if Arc::ptr_eq(&writer.pidfd, &holder.pidfd) {
            return Ok(None);
        }
        if self.shootdowns.finished(&writer.pidfd) {
            return Ok(None);
        }
        if self.shootdowns.failed(&writer.pidfd) {
            return Err(shoot_down_failed(writer.pid));
        }
        // A live writer of the current head that is not superseded keeps the
        // tensor: two current workers of one scope at once is a location
        // error, never resolved by killing one of them.
        let superseded = !self.current(writer)
            || writer.client.is_none()
            || (writer.scope == holder.scope && writer.generation < holder.generation);
        if !superseded {
            return Err((
                ErrorKind::Held,
                format!(
                    "process {} of {} holds write access",
                    writer.pid, writer.scope
                ),
            ));
        }
        Ok(Some(writer.clone()))
    }

    /// `get`: see [`::storage::protocol::Request::Get`].
    pub(super) fn get(
        &mut self,
        holder: &Holder,
        keys: &[Key],
        mode: Mode,
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.current(holder) {
            return Err(stale(holder));
        }
        // The copies at the locations asked for that the caller sees: a
        // tensor another epoch keeps to itself is missing to the caller.
        let ids: Vec<TensorId> = keys
            .iter()
            .flat_map(|key| self.copies_of(key, at))
            .filter(|id| {
                self.tensors
                    .get(id)
                    .is_some_and(|tensor| self.sees(holder, tensor))
            })
            .collect();
        let mut victims = Vec::new();
        for id in &ids {
            let Some(tensor) = self.tensors.get(id) else {
                continue;
            };
            match (tensor.access, mode) {
                (Sharing::Private, Mode::Read) => {
                    return Err(invalid(&format!(
                        "{} is exclusive and is taken for writing or in standby",
                        tensor.name
                    )));
                }
                (Sharing::Private, Mode::Write) => {
                    victims.extend(self.writer_out(holder, tensor.writer.as_ref())?);
                }
                // A buffer pool region's storage records no writer: every
                // session maps it writable, and the pool keeps blocks apart.
                _ => {}
            }
        }
        dedup(&mut victims);
        if !victims.is_empty() {
            return Ok(Handling::Wait(victims));
        }

        let mut storages: Vec<StorageId> = Vec::new();
        let mut storage_indices: HashMap<StorageId, u32> = HashMap::new();
        let mut tensors = Vec::new();
        let found: BTreeSet<Key> = ids.iter().map(|(key, _)| *key).collect();
        let missing = keys
            .iter()
            .filter(|key| !found.contains(key))
            .copied()
            .collect();
        for id in &ids {
            let Some(tensor) = self.tensors.get_mut(id) else {
                continue;
            };
            let key = &id.0;
            if tensor.access == Sharing::Private {
                match mode {
                    Mode::Write => tensor.writer = Some(holder.clone()),
                    Mode::Standby => {
                        tensor
                            .standby
                            .retain(|standby| !Arc::ptr_eq(&standby.pidfd, &holder.pidfd));
                        tensor.standby.push(holder.clone());
                    }
                    Mode::Read | Mode::Region => {}
                }
            }
            tensor.retainers.insert(holder.retainer());
            let index = *storage_indices.entry(tensor.storage).or_insert_with(|| {
                let idx = storages.len() as u32;
                storages.push(tensor.storage);
                idx
            });
            tensors.push(record(*key, tensor, index));
        }
        let records = storages
            .iter()
            .map(|storage| self.storages[storage].record)
            .collect();
        Ok(Handling::Response(
            Response::Tensors(Tensors {
                tensors,
                storages: records,
                missing,
            }),
            storages.into_iter().map(Attachment::Storage).collect(),
        ))
    }

    pub(super) fn allocate_host(
        &mut self,
        holder: &Holder,
        key: Key,
        name: &str,
        bytes: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.admit_host(bytes)?;
        let at = Location::Host { numa_node: None };
        let descriptor =
            memory::shared_memory("uniserve-storage", bytes, None, false).map_err(resource)?;
        self.put(
            holder,
            &[TensorRecord {
                key,
                name: name.to_owned(),
                storage: 0,
                offset: 0,
                dtype: "uint8".into(),
                shape: vec![bytes],
                strides: vec![1],
                access: Sharing::Private,
            }],
            &[StorageRecord {
                location: at,
                bytes,
                segment: None,
                fabric: None,
            }],
            vec![descriptor],
        )?;
        self.get(holder, &[key], Mode::Write, &[at])
    }

    /// `put`: see [`::storage::protocol::Request::Put`].
    pub(super) fn put(
        &mut self,
        holder: &Holder,
        tensors: &[TensorRecord],
        storages: &[StorageRecord],
        descriptors: Vec<OwnedFd>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.current(holder) {
            return Err(stale(holder));
        }
        if descriptors.len() != storages.len() {
            return Err(invalid(&format!(
                "{} storages arrived with {} descriptors",
                storages.len(),
                descriptors.len()
            )));
        }
        for tensor in tensors {
            let Some(storage) = storages.get(tensor.storage as usize) else {
                return Err(invalid(&format!("{} names no storage", tensor.name)));
            };
            // A key is a content address: a read-only tensor already
            // retained at the same location holds these very bytes, and
            // the put only adds the caller's scope to it. Exclusive tensors
            // are created once.
            if let Some(existing) = self.tensors.get(&(tensor.key, storage.location))
                && (existing.access, tensor.access) != (Sharing::Shared, Sharing::Shared)
            {
                return Err(invalid(&format!("{} is already retained", tensor.name)));
            }
            // A deployment's storage is its own: a key another deployment retains at the
            // location is neither shared with it nor replaced by it.
            if let Some(existing) = self.tensors.get(&(tensor.key, storage.location))
                && existing.publisher.0 != holder.scope.deployment
            {
                return Err(invalid(&format!(
                    "{} is retained by deployment {} at its location",
                    tensor.name, existing.publisher.0
                )));
            }
            if tensor.shape.len() != tensor.strides.len() {
                return Err(invalid(&format!("{} has one stride per axis", tensor.name)));
            }
        }
        self.admit_storages(holder, tensors, storages)?;
        let ids: Vec<StorageId> = storages
            .iter()
            .zip(descriptors)
            .map(|(record, descriptor)| {
                let id = self.next_storage;
                self.next_storage += 1;
                self.storages.insert(
                    id,
                    StorageEntry {
                        record: *record,
                        _descriptor: descriptor,
                        tensors: 0,
                        exclusive_tensors: 0,
                        moved_from: None,
                        moving: false,
                        part: false,
                    },
                );
                id
            })
            .collect();
        for tensor in tensors {
            let location = storages[tensor.storage as usize].location;
            let unseen = self
                .tensors
                .get(&(tensor.key, location))
                .is_some_and(|existing| !self.sees(holder, existing));
            if let Some(existing) = self.tensors.get_mut(&(tensor.key, location)) {
                existing.retainers.insert(holder.retainer());
                if !unseen {
                    continue;
                }
                // An epoch on trial, which the caller does not read,
                // published the key: the caller's bytes take the place of
                // that epoch's, so that no epoch reads them through the
                // caller. The epoch on trial's processes keep the storage
                // they map.
                let storage = ids[tensor.storage as usize];
                let previous = std::mem::replace(&mut existing.storage, storage);
                let exclusive = existing.access == Sharing::Private;
                existing.publisher = (holder.scope.deployment.clone(), holder.epoch);
                existing.name.clone_from(&tensor.name);
                existing.offset = tensor.offset;
                existing.dtype.clone_from(&tensor.dtype);
                existing.shape.clone_from(&tensor.shape);
                existing.strides.clone_from(&tensor.strides);
                if let Some(entry) = self.storages.get_mut(&storage) {
                    entry.tensors += 1;
                    if exclusive {
                        entry.exclusive_tensors += 1;
                    }
                }
                if let Some(entry) = self.storages.get_mut(&previous) {
                    entry.tensors -= 1;
                    if exclusive {
                        entry.exclusive_tensors -= 1;
                    }
                }
                continue;
            }
            let storage = ids[tensor.storage as usize];
            if let Some(entry) = self.storages.get_mut(&storage) {
                entry.tensors += 1;
                if tensor.access == Sharing::Private {
                    entry.exclusive_tensors += 1;
                }
            }
            self.insert_tensor(
                (tensor.key, location),
                TensorEntry {
                    name: tensor.name.clone(),
                    storage,
                    offset: tensor.offset,
                    dtype: tensor.dtype.clone(),
                    shape: tensor.shape.clone(),
                    strides: tensor.strides.clone(),
                    access: tensor.access,
                    retainers: BTreeSet::from([holder.retainer()]),
                    publisher: (holder.scope.deployment.clone(), holder.epoch),
                    writer: (tensor.access == Sharing::Private).then(|| holder.clone()),
                    standby: Vec::new(),
                },
            );
        }
        // A storage no tensor names is not retained, unless a move fills it
        // or it is a part of a host region.
        self.storages
            .retain(|_, entry| entry.tensors > 0 || entry.moving || entry.part);
        Ok(Handling::Response(Response::Put, Vec::new()))
    }

    /// Refuses a put whose new device storages would take a quota of the
    /// holder's deployment past its quota.
    fn admit_storages(
        &self,
        holder: &Holder,
        tensors: &[TensorRecord],
        storages: &[StorageRecord],
    ) -> Result<(), (ErrorKind, String)> {
        let created: BTreeSet<usize> = tensors
            .iter()
            .filter(|tensor| {
                let location = storages
                    .get(tensor.storage as usize)
                    .map(|storage| storage.location);
                location.is_none_or(|location| {
                    self.tensors
                        .get(&(tensor.key, location))
                        .is_none_or(|existing| !self.sees(holder, existing))
                })
            })
            .map(|tensor| tensor.storage as usize)
            .collect();
        let mut added: BTreeMap<[u8; 16], u64> = BTreeMap::new();
        for index in created {
            if let Location::Device { gpu } = storages[index].location {
                *added.entry(gpu).or_default() += storages[index].bytes;
            }
        }
        for (gpu, bytes) in added {
            let what = format!("new device storage of {}", holder.scope);
            self.admit_device(&holder.scope.deployment, gpu, bytes, &what)?;
        }
        Ok(())
    }

    /// `promote`: see [`::storage::protocol::Request::Promote`].
    pub(super) fn promote(
        &mut self,
        holder: &Holder,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.current(holder) {
            return Err(stale(holder));
        }
        let mut promoted = Vec::with_capacity(keys.len());
        for key in keys {
            let id = self
                .copies_of(key, &[])
                .into_iter()
                .find(|id| {
                    self.tensors.get(id).is_some_and(|tensor| {
                        self.sees(holder, tensor)
                            && tensor
                                .standby
                                .iter()
                                .any(|standby| Arc::ptr_eq(&standby.pidfd, &holder.pidfd))
                    })
                })
                .ok_or_else(|| invalid(&format!("{key:?} is not held in standby")))?;
            promoted.push(id);
        }
        let mut victims = Vec::new();
        for id in &promoted {
            let Some(tensor) = self.tensors.get(id) else {
                continue;
            };
            if let Some(writer) = &tensor.writer
                && !Arc::ptr_eq(&writer.pidfd, &holder.pidfd)
                && !self.shootdowns.finished(&writer.pidfd)
            {
                if self.shootdowns.failed(&writer.pidfd) {
                    return Err(shoot_down_failed(writer.pid));
                }
                if self.current(writer) && writer.client.is_some() && writer.scope != holder.scope {
                    return Err((
                        ErrorKind::Held,
                        format!(
                            "process {} of {} holds write access",
                            writer.pid, writer.scope
                        ),
                    ));
                }
                victims.push(writer.clone());
            }
        }
        dedup(&mut victims);
        if !victims.is_empty() {
            return Ok(Handling::Wait(victims));
        }
        for id in &promoted {
            if let Some(tensor) = self.tensors.get_mut(id) {
                tensor
                    .standby
                    .retain(|standby| !Arc::ptr_eq(&standby.pidfd, &holder.pidfd));
                tensor.writer = Some(holder.clone());
            }
        }
        Ok(Handling::Response(Response::Promoted, Vec::new()))
    }

    /// `release`: see [`::storage::protocol::Request::Release`].
    pub(super) fn release(
        &mut self,
        holder: &Holder,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        for key in keys {
            for id in self.copies_of(key, &[]) {
                if let Some(tensor) = self.tensors.get_mut(&id)
                    && tensor
                        .writer
                        .as_ref()
                        .is_some_and(|writer| Arc::ptr_eq(&writer.pidfd, &holder.pidfd))
                {
                    tensor.writer = None;
                }
            }
        }
        Ok(Handling::Response(Response::Released, Vec::new()))
    }

    /// Index a tensor under `id`.
    pub(super) fn insert_tensor(&mut self, id: TensorId, tensor: TensorEntry) {
        let locations = self.copies.entry(id.0).or_default();
        if !locations.contains(&id.1) {
            locations.push(id.1);
        }
        self.tensors.insert(id, tensor);
    }

    /// Take a tensor out of the index, its storage left as it is.
    pub(super) fn take_tensor(&mut self, id: &TensorId) -> Option<TensorEntry> {
        let tensor = self.tensors.remove(id)?;
        if let Some(locations) = self.copies.get_mut(&id.0) {
            locations.retain(|location| *location != id.1);
            if locations.is_empty() {
                self.copies.remove(&id.0);
            }
        }
        Some(tensor)
    }

    /// Remove a tensor and release its storage with its last tensor.
    fn remove_tensor(&mut self, id: &TensorId) {
        let Some(tensor) = self.take_tensor(id) else {
            return;
        };
        let empty = self.storages.get_mut(&tensor.storage).is_some_and(|entry| {
            entry.tensors -= 1;
            if tensor.access == Sharing::Private {
                entry.exclusive_tensors -= 1;
            }
            entry.tensors == 0
        });
        if empty {
            self.storages.remove(&tensor.storage);
            self.allocation_released(Allocation::Storage {
                storage: tensor.storage,
            });
        }
    }

    /// The GPUs whose storage process `pidfd` may still address: those of the
    /// device tensors it holds access to.
    pub(super) fn gpus_held_by(&self, pidfd: &Arc<OwnedFd>) -> Vec<[u8; 16]> {
        let mut gpus: Vec<[u8; 16]> = self
            .tensors
            .values()
            .filter(|tensor| {
                tensor
                    .writer
                    .iter()
                    .chain(&tensor.standby)
                    .any(|holder| Arc::ptr_eq(&holder.pidfd, pidfd))
            })
            .filter_map(
                |tensor| match self.storages.get(&tensor.storage)?.record.location {
                    Location::Device { gpu } => Some(gpu),
                    Location::Host { .. } => None,
                },
            )
            .collect();
        gpus.sort_unstable();
        gpus.dedup();
        gpus
    }

    /// Clear the access of every process whose shoot-down finished.
    pub(super) fn settle_shootdowns(&mut self) {
        let shootdowns = &self.shootdowns;
        for tensor in self.tensors.values_mut() {
            if tensor
                .writer
                .as_ref()
                .is_some_and(|writer| shootdowns.finished(&writer.pidfd))
            {
                tensor.writer = None;
            }
            tensor
                .standby
                .retain(|holder| !shootdowns.finished(&holder.pidfd));
        }
    }
}

/// The record of a retained tensor, naming storage `storage` of a reply.
fn record(key: Key, tensor: &TensorEntry, storage: u32) -> TensorRecord {
    TensorRecord {
        key,
        name: tensor.name.clone(),
        storage,
        offset: tensor.offset,
        dtype: tensor.dtype.clone(),
        shape: tensor.shape.clone(),
        strides: tensor.strides.clone(),
        access: tensor.access,
    }
}

/// Keep one holder per process.
fn dedup(holders: &mut Vec<Holder>) {
    let mut seen: Vec<Arc<OwnedFd>> = Vec::new();
    holders.retain(|holder| {
        let new = !seen.iter().any(|pidfd| Arc::ptr_eq(pidfd, &holder.pidfd));
        if new {
            seen.push(Arc::clone(&holder.pidfd));
        }
        new
    });
}

pub(super) fn stale(holder: &Holder) -> (ErrorKind, String) {
    (
        ErrorKind::Invalid,
        format!(
            "process {} of {} in epoch {} belongs to a previous head of its deployment or to an \
             epoch its head does not hold",
            holder.pid, holder.scope, holder.epoch
        ),
    )
}

fn shoot_down_failed(pid: i32) -> (ErrorKind, String) {
    (
        ErrorKind::ShootDown,
        format!("process {pid} did not leave its GPU after it was killed; the GPU needs a reset"),
    )
}

/// A fresh claim token, from the kernel's random source (`getrandom(2)`).
fn random_token() -> io::Result<[u8; 16]> {
    let mut token = [0_u8; 16];
    let filled = rustix::rand::getrandom(&mut token, rustix::rand::GetRandomFlags::empty())?;
    if filled != token.len() {
        return Err(io::Error::other(
            "the kernel gave fewer random bytes than asked",
        ));
    }
    Ok(token)
}
