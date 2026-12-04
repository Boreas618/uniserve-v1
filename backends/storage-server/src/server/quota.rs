//! The GPUs' quotas ([`Quota`]) as the server's ledger counts them: one per GPU for each
//! deployment that uses it, which the server states in its responses ([`Request::Usage`],
//! [`Request::Quota`], its listing). The ledger decides what a quota admits, with one rule
//! beside it that this module holds: a quota grows, by an allocation or a worker's raised
//! reservation, only while it leaves room for the Transfer Server's CUDA context on the GPU,
//! which the ledger counts only once the server holds it
//! ([`Server::check_transfer_context_quota`], [`Server::check_reservation_raise`]).
//!
//! A quota's usage has three parts:
//!
//! - The storages the deployment owns on the GPU, each once at the size its creator observed
//!   (the Transfer Server's device allocation): read-only storages as [`Item::Weights`], one a
//!   worker allocated for a KV cache segment as [`Item::CacheSegment`], any other as
//!   [`Item::Exclusive`]. An entry names the scopes and epochs that retain its storages, so a
//!   segment a successor epoch maps read-only appears once, held by both epochs, and becomes the
//!   successor's alone when the predecessor is retired. An allocation not put yet is its
//!   worker's scope and epoch's.
//! - What the processes reserve themselves ([`Request::Quota`]), which the server cannot see: a
//!   worker's graph pool, process storage and staging under its scope and epoch, the largest of
//!   the processes of one scope and epoch (a rank and the relaunch or standby that replaces it)
//!   and of what a lost process of theirs left for its relaunch.
//! - The Transfer Server's staging, and its CUDA context while it holds the context on the GPU,
//!   against every quota of the GPU.
//!
//! The limit of a deployment's quota is `⌊total × fraction⌋` of the whole GPU, which its workers
//! state with their reservations; while two epochs that state different fractions hold storage
//! on the GPU, the smaller limit holds.
//!
//! [`Request::Quota`]: ::storage::protocol::Request::Quota
//! [`Request::Usage`]: ::storage::protocol::Request::Usage

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{ErrorKind, Item, Quota, Reservation, STAGING_BYTES, Scope, Segment};
use hlse_core::device_storage::{
    DeploymentId, ItemId, LocationId, Refusal, ScopeId, StorageHolder, StorageState, TensorAccess,
};

use super::Server;
use super::ledger::{item_id, item_of, refused};
use crate::ClientId;

impl Server {
    /// The quotas of `gpus` (every GPU when empty) of `deployment` (every deployment when
    /// `None`), as the ledger counts them: each storage once, at the size its creator observed,
    /// under its deployment, each process's reservation (the largest of its scope, epoch and
    /// item, and of what a lost process of theirs left), and the Transfer Server's against every
    /// quota of its GPU. A GPU only the Transfer Server uses has a quota of no deployment.
    pub(super) fn quotas_of(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        self.quotas_for(None, gpus, deployment)
    }

    /// [`Self::quotas_of`] as the client `id` reads them: a connection of a version before 40
    /// is sent no staging room ([`Quota::transfer_staging`]), which that version does not have.
    pub(super) fn quotas_for(
        &self,
        id: Option<ClientId>,
        gpus: &[[u8; 16]],
        deployment: Option<&str>,
    ) -> Vec<Quota> {
        let staging = id
            .and_then(|id| self.clients.get(&id))
            .is_none_or(|client| client.version >= 40);
        let mut quotas = self.quotas(gpus, deployment);
        if !staging {
            for quota in &mut quotas {
                quota.transfer_staging = 0;
            }
        }
        quotas
    }

    /// The quotas [`Self::quotas_of`] states.
    fn quotas(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        let selected_gpu = |location: LocationId| -> Option<[u8; 16]> {
            let gpu = self.names.gpu(location)?;
            (gpus.is_empty() || gpus.contains(&gpu)).then_some(gpu)
        };
        let selected_deployment =
            |id: DeploymentId| deployment.is_none_or(|name| name == self.names.deployment(id));
        type Entry = (Item, Option<Scope>, Vec<u64>, Option<Segment>);
        let mut usage: BTreeMap<(Option<DeploymentId>, LocationId), BTreeMap<Entry, u64>> =
            BTreeMap::new();

        // Each storage once, under its owner: read-only weights, a cache segment, or other
        // exclusive storage, held by the scopes and epochs that retain its tensors, or by the
        // process an allocation not put yet is for.
        for (id, storage) in self.ledger.list_storages() {
            if !selected_deployment(storage.owner) || selected_gpu(storage.location).is_none() {
                continue;
            }
            let segment = self
                .storages
                .get(id)
                .and_then(|backing| backing.record.segment);
            let mut shared = false;
            let mut retainers: BTreeSet<(ScopeId, u64)> = BTreeSet::new();
            for (key, location) in self.ledger.storage_tensors(*id) {
                if let Some(tensor) = self.ledger.tensor(*key, *location) {
                    shared |= tensor.access == TensorAccess::Shared;
                    retainers.extend(
                        tensor
                            .retainers
                            .iter()
                            .map(|(_, scope, epoch)| (*scope, *epoch)),
                    );
                }
            }
            if let StorageState::Allocating(StorageHolder::Proc(holder))
            | StorageState::Allocated(StorageHolder::Proc(holder)) = storage.state
                && let Some(process) = self.ledger.proc(holder)
            {
                retainers.insert((process.identity.scope, process.epoch));
            }
            let item = match (shared, segment) {
                (true, _) => Item::Weights,
                (false, Some(_)) => Item::CacheSegment,
                (false, None) => Item::Exclusive,
            };
            let scopes: BTreeSet<ScopeId> = retainers.iter().map(|(scope, _)| *scope).collect();
            let scope = match scopes.iter().collect::<Vec<_>>().as_slice() {
                [only] => self.names.scope(**only).cloned(),
                _ => None,
            };
            let epochs: BTreeSet<u64> = retainers.iter().map(|(_, epoch)| *epoch).collect();
            let entry = (
                item,
                scope,
                epochs.into_iter().collect(),
                segment.filter(|_| item == Item::CacheSegment),
            );
            *usage
                .entry((Some(storage.owner), storage.location))
                .or_default()
                .entry(entry)
                .or_default() += storage.size;
        }

        // Each scope and epoch's reservation of an item, the largest of its processes' and of
        // what a lost process of theirs left.
        let mut workers: BTreeMap<(DeploymentId, LocationId, ScopeId, u64, ItemId), u64> =
            BTreeMap::new();
        let mut largest = |key, bytes: u64| {
            let counted = workers.entry(key).or_default();
            *counted = (*counted).max(bytes);
        };
        for (_, process) in self.ledger.list_procs() {
            let identity = process.identity;
            for ((location, item), bytes) in &process.reservations {
                largest(
                    (
                        identity.deployment,
                        *location,
                        identity.scope,
                        process.epoch,
                        *item,
                    ),
                    *bytes,
                );
            }
        }
        for ((of, scope, epoch), items) in self.ledger.list_lost() {
            for ((location, item), bytes) in items {
                largest((*of, *location, *scope, *epoch, *item), *bytes);
            }
        }
        for ((of, location, scope, epoch, item), bytes) in workers {
            if !selected_deployment(of) || selected_gpu(location).is_none() {
                continue;
            }
            let (Some(item), Some(scope)) = (item_of(item), self.names.scope(scope)) else {
                continue;
            };
            *usage
                .entry((Some(of), location))
                .or_default()
                .entry((item, Some(scope.clone()), vec![epoch], None))
                .or_default() += bytes;
        }

        // A deployment that stated a limit for a GPU has a quota there even before it holds
        // anything.
        for ((of, location, _), _) in self.ledger.list_limits() {
            if selected_deployment(*of) && selected_gpu(*location).is_some() {
                usage.entry((Some(*of), *location)).or_default();
            }
        }

        // The Transfer Server's items count against every quota of their GPU; a GPU no
        // deployment uses has a quota of its own for them, which only a listing of every
        // deployment states.
        let transfer = self.ledger.transfer_reservations();
        let transfer_gpus: BTreeSet<LocationId> = transfer
            .iter()
            .map(|((location, _), _)| *location)
            .filter(|location| selected_gpu(*location).is_some())
            .collect();
        for location in transfer_gpus {
            let mut holders: Vec<Option<DeploymentId>> = usage
                .keys()
                .filter(|(_, of)| *of == location)
                .map(|(holder, _)| *holder)
                .collect();
            if holders.is_empty() && deployment.is_none() {
                holders.push(None);
            }
            for holder in holders {
                let entries = usage.entry((holder, location)).or_default();
                for ((of, item), bytes) in transfer {
                    if *of == location
                        && let Some(item) = item_of(*item)
                    {
                        *entries.entry((item, None, Vec::new(), None)).or_default() += *bytes;
                    }
                }
            }
        }

        let contexts = self.transfer_contexts();
        // The stagings the Transfer Server may keep for the deployment's other hosts, one of
        // `STAGING_BYTES` at most for each on every GPU their exposures reach.
        let stagings = STAGING_BYTES.saturating_mul(u64::from(self.settings.server.peer_hosts));
        usage
            .into_iter()
            .filter_map(|((holder, location), entries)| {
                let gpu = self.names.gpu(location)?;
                let staged: u64 = entries
                    .iter()
                    .filter(|((item, scope, ..), _)| *item == Item::Staging && scope.is_none())
                    .map(|(_, bytes)| *bytes)
                    .sum();
                Some(Quota {
                    gpu,
                    deployment: holder.map(|id| self.names.deployment(id).to_owned()),
                    total: self.totals.get(&gpu).copied().unwrap_or(0),
                    limit: holder.and_then(|id| self.ledger.quota(id, location).limit),
                    reservations: entries
                        .into_iter()
                        .map(|((item, scope, epochs, segment), bytes)| Reservation {
                            item,
                            scope,
                            epochs,
                            segment,
                            bytes,
                        })
                        .collect(),
                    host_link_bytes_per_second: self.host_link(gpu),
                    transfer_context: contexts
                        .iter()
                        .find(|(of, _)| *of == gpu)
                        .map_or(0, |&(_, bytes)| bytes),
                    transfer_staging: stagings.saturating_sub(staged),
                })
            })
            .collect()
    }

    /// Checks that an unheld Transfer Server CUDA context on `gpu` fits within every quota of
    /// `gpu` after the caller's own allocation was admitted by the ledger. When the Transfer
    /// Server does not currently hold its context on `gpu` and retaining it would take any quota
    /// past its limit, returns [`ErrorKind::Quota`] so engine weight loads can ask the serving
    /// engine to make room from KV cache and retry instead of failing with [`ErrorKind::Resource`].
    ///
    /// Runs in O(deployments with limits on `gpu`) via the ledger's maintained totals
    /// (`Ledger::quota`) and short-circuits in O(GPUs) when the Transfer Server already holds its
    /// context, avoiding full storage-table scans on the per-segment allocation hot path.
    pub(super) fn check_transfer_context_quota(
        &self,
        id: ClientId,
        gpu: [u8; 16],
        location: LocationId,
    ) -> Result<(), (ErrorKind, String)> {
        let context = self.unheld_context(gpu, location);
        if context == 0 {
            return Ok(());
        }
        let mut checked: Vec<DeploymentId> = Vec::new();
        for ((deployment, of, _), _) in self.ledger.list_limits() {
            if *of != location || checked.contains(deployment) {
                continue;
            }
            checked.push(*deployment);
            if leaves_no_context_room(&self.ledger.quota(*deployment, location), context) {
                let caller = self.deployment_of_proc(id);
                return Err(self.quota_refusal(
                    &caller,
                    location,
                    "reserving the Transfer Server's CUDA context",
                ));
            }
        }
        Ok(())
    }

    /// Refuses a worker's reservation `items` on `gpu` (stating `limit`) that raises its
    /// deployment's quota there into the room of the Transfer Server's unheld CUDA context: the
    /// rule [`Self::check_transfer_context_quota`] holds an allocation to, applied to the quota
    /// as the reservation would leave it ([`DeviceStorage::reserve_quota`]), before the ledger
    /// takes it. A reservation that does not raise the quota's usage is left to the ledger,
    /// which admits it within the limit: a process that gives quota back is never refused for
    /// room it did not take.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Quota`], naming every reservation of the quota, so the engine makes room
    /// from its KV cache and asks again.
    ///
    /// [`DeviceStorage::reserve_quota`]: hlse_core::device_storage::DeviceStorage::reserve_quota
    pub(super) fn check_reservation_raise(
        &self,
        id: ClientId,
        (gpu, location): ([u8; 16], LocationId),
        limit: Option<u64>,
        items: &[(ItemId, u64)],
        what: &str,
    ) -> Result<(), (ErrorKind, String)> {
        let context = self.unheld_context(gpu, location);
        if context == 0 {
            return Ok(());
        }
        // A reservation the machine refuses before it weighs the quota is refused by its take.
        let Some((deployment, after)) =
            self.ledger
                .reserve_quota(id, location, limit, &items.to_vec())
        else {
            return Ok(());
        };
        let before = self.ledger.quota(deployment, location).usage();
        let raises = match (before, after.usage()) {
            (Some(before), Some(after)) => after > before,
            // Past `u64::MAX` the ledger refuses the reservation itself.
            _ => false,
        };
        if raises && leaves_no_context_room(&after, context) {
            let name = self.names.deployment(deployment).to_owned();
            return Err(self.quota_refusal(&name, location, what));
        }
        Ok(())
    }

    /// The bytes of the Transfer Server's CUDA context on `gpu` (numbered `location`) that every
    /// quota of the GPU keeps room for: zero while the server holds the context, which its
    /// `Item::TransferContext` reservation counts then, or states no context there.
    fn unheld_context(&self, gpu: [u8; 16], location: LocationId) -> u64 {
        let held = item_id(Item::TransferContext).is_some_and(|context_item| {
            self.ledger
                .transfer_reservations()
                .iter()
                .any(|((of, item), bytes)| *of == location && *item == context_item && *bytes > 0)
        });
        if held {
            0
        } else {
            self.transfer_context_bytes(gpu)
        }
    }

    /// The refusal of a request doing `what` that would take the quota of `deployment` on `gpu`
    /// past its limit, naming every reservation of the quota.
    pub(super) fn quota_refusal(
        &self,
        deployment: &str,
        location: LocationId,
        what: &str,
    ) -> (ErrorKind, String) {
        let Some(gpu) = self.names.gpu(location) else {
            return refused(Refusal::QuotaExceeded, what);
        };
        let quotas = self.quotas_of(&[gpu], Some(deployment));
        let described: Vec<String> = quotas.iter().map(Quota::describe).collect();
        let limit = quotas
            .iter()
            .find_map(|quota| quota.limit)
            .map_or_else(String::new, |limit| format!(" of {limit} bytes"));
        (
            ErrorKind::Quota,
            format!(
                "{what} would take the usage of GPU {} past its quota{limit}:\n{}",
                ::storage::protocol::gpu_name(&gpu),
                described.join("\n")
            ),
        )
    }
}

/// Whether `quota` leaves less than `context` bytes beside its usage within its limit: the room
/// the Transfer Server's unheld CUDA context needs in every quota of its GPU. A quota of no limit
/// always leaves it; a usage past `u64::MAX` never does.
fn leaves_no_context_room(quota: &hlse_core::device_storage::Quota, context: u64) -> bool {
    quota.limit.is_some_and(|limit| {
        quota
            .usage()
            .and_then(|usage| usage.checked_add(context))
            .is_none_or(|total| total > limit)
    })
}
