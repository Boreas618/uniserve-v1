//! The GPUs' quotas ([`Quota`]): one per GPU for each deployment that uses
//! it.
//!
//! A quota's reservations are derived on demand from two sources:
//!
//! - The device storages the server retains, each reserved once against the
//!   quota of every deployment that retains it, however many scopes and
//!   epochs map it: a read-only storage as [`Item::Weights`], one a client
//!   marked with its KV cache segment as [`Item::CacheSegment`], any other
//!   exclusive one as [`Item::Exclusive`]. A reservation names the epochs
//!   that hold it, so a segment a successor epoch maps read-only appears
//!   once, held by both epochs, and becomes the successor's alone when the
//!   predecessor is retired: the commit's handover of the segments moves
//!   the reservation, and never releases and allocates.
//! - What the processes reserve themselves ([`Request::Quota`]), which the
//!   server cannot see: a worker's graph pool, process storage and staging
//!   under its scope and epoch; the Transfer Server's staging, and its CUDA
//!   context while it holds the context on the GPU, against every quota of
//!   the GPU. The processes of one scope and epoch serve in turn (a rank
//!   and the relaunch or standby that replaces it), so the largest of their
//!   reservations of an item counts. A worker that ends in order releases
//!   its reservations first; a worker's process that is lost leaves them
//!   kept for the process that replaces it, which takes each item over as
//!   it reserves it, so a successor epoch cannot take a lost rank's storage
//!   before its relaunch does. A kept reservation ends with its epoch's
//!   retirement or the deployment, or when its epoch keeps its weights alone
//!   ([`Request::KeepWeights`]): the head stopped that epoch's processes, and
//!   nothing replaces them until a rollback starts them again, which reserves
//!   afresh, so what they reserved ends with them however they ended. Every
//!   kept reservation of a deployment also ends when a new head claims it
//!   ([`Request::Claim`]), which stands only once every process of the
//!   previous claim is out: the new head's processes reserve afresh and
//!   relaunch none of the previous claim's, though its epochs may take the
//!   same numbers. The Transfer Server's reservations end with its
//!   connection.
//!
//! The limit of a deployment's quota is `⌊total × fraction⌋` of the whole
//! GPU, which its workers state with their reservations; while two epochs
//! that state different fractions hold storage on the GPU, the smaller
//! limit holds. Every change that adds to a quota's usage, a reservation or
//! a new device storage, is refused when it would take the usage past the
//! limit, and so is a reservation that states a limit below what the quota
//! holds, so the usage never exceeds it (`tools/verification/device-storage`,
//! S1). The Transfer Server reserves its
//! context before it retains the context, so a quota without room for it
//! refuses the context and the work that needed it.
//!
//! [`Request::Quota`]: ::storage::protocol::Request::Quota
//! [`Request::KeepWeights`]: ::storage::protocol::Request::KeepWeights

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{
    Item, Quota, Reservation, Retainer, Scope, Segment, Sharing, StorageRecord,
};
use serde::{Deserialize, Serialize};

use super::TensorEntry;
use crate::ClientId;

/// What reserves an item: a worker of a scope and epoch, or the Transfer
/// Server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Reserver {
    Worker { scope: Scope, epoch: u64 },
    Transfer,
}

/// Bytes per GPU and item; an item reserved at 0 is absent.
pub(crate) type ItemBytes = BTreeMap<([u8; 16], Item), u64>;

/// The quotas' own state: every GPU's total storage, the limits the epochs
/// state and the processes' reservations. The storages the rest is derived
/// from are the server's.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(crate) struct Quotas {
    /// Each GPU's total storage, as the last process that reserved on it
    /// stated it.
    totals: BTreeMap<[u8; 16], u64>,
    /// The limit each epoch of a deployment states for a GPU, by
    /// `(deployment, GPU, epoch)`.
    limits: BTreeMap<(String, [u8; 16], u64), u64>,
    /// The reservations of each connected process, with what it is.
    reservations: BTreeMap<ClientId, (Reserver, ItemBytes)>,
    /// The reservations of each scope and epoch whose worker's process was
    /// lost, per GPU and item, until a process of the scope and epoch
    /// reserves the item again or the epoch retires.
    lost: BTreeMap<(Scope, u64), ItemBytes>,
    /// The `(deployment, epoch)`s that keep their weights alone: no
    /// reservation is kept for their processes, which the head stopped,
    /// until one of their processes reserves again.
    weights_only: BTreeSet<(String, u64)>,
}

/// A reservation's identity within a quota, under which its bytes add up.
type ReservationKey = (Item, Option<Scope>, Vec<u64>, Option<Segment>);

impl Quotas {
    /// Applies `client`'s reservations on `gpu` and returns the state
    /// before them, for the caller to restore when it refuses the result.
    pub(crate) fn reserve(
        &mut self,
        client: ClientId,
        reserver: Reserver,
        gpu: [u8; 16],
        total: u64,
        limit: Option<u64>,
        items: &[(Item, u64)],
    ) -> Self {
        let before = self.clone();

        if total > 0 {
            self.totals.insert(gpu, total);
        }
        if let (Reserver::Worker { scope, epoch }, Some(limit)) = (&reserver, limit) {
            self.limits
                .insert((scope.deployment.clone(), gpu, *epoch), limit);
        }

        // A process of an epoch kept as its weights that reserves storage runs
        // again (a rollback started the epoch again): what it reserves is kept
        // for its relaunch, as any serving process's is.
        if let Reserver::Worker { scope, epoch } = &reserver
            && items.iter().any(|&(_, bytes)| bytes > 0)
        {
            self.weights_only
                .remove(&(scope.deployment.clone(), *epoch));
        }

        // A process of a scope and epoch takes each item it reserves over
        // from the reservation its lost predecessor left.
        if let Reserver::Worker { scope, epoch } = &reserver
            && let Some(lost) = self.lost.get_mut(&(scope.clone(), *epoch))
        {
            for &(item, _) in items {
                lost.remove(&(gpu, item));
            }
            if lost.is_empty() {
                self.lost.remove(&(scope.clone(), *epoch));
            }
        }

        let (_, reserved) = self
            .reservations
            .entry(client)
            .or_insert_with(|| (reserver, BTreeMap::new()));
        for &(item, bytes) in items {
            if bytes == 0 {
                reserved.remove(&(gpu, item));
            } else {
                reserved.insert((gpu, item), bytes);
            }
        }

        before
    }

    /// The connection of `client` ends: its process is gone. A worker's
    /// remaining reservations that no other process of its scope and epoch
    /// holds (one that ended in order released them first) are kept for the
    /// process that replaces it, unless its epoch keeps its weights alone or
    /// is no longer claimed (`claimed` says whether its deployment still holds
    /// it: a commit or a rollback may retire the epoch of a process the head
    /// stopped before the server sees its connection end); the Transfer
    /// Server's end.
    pub(crate) fn disconnect(&mut self, client: ClientId, claimed: impl Fn(&str, u64) -> bool) {
        let Some((Reserver::Worker { scope, epoch }, items)) = self.reservations.remove(&client)
        else {
            return;
        };
        if !claimed(&scope.deployment, epoch)
            || self
                .weights_only
                .contains(&(scope.deployment.clone(), epoch))
        {
            return;
        }

        let served: BTreeSet<([u8; 16], Item)> = self
            .reservations
            .values()
            .filter(|(reserver, _)| match reserver {
                Reserver::Worker {
                    scope: of,
                    epoch: at,
                } => *of == scope && *at == epoch,
                Reserver::Transfer => false,
            })
            .flat_map(|(_, items)| items.keys().copied())
            .collect();
        let unserved: Vec<_> = items
            .into_iter()
            .filter(|(key, _)| !served.contains(key))
            .collect();
        if unserved.is_empty() {
            return;
        }

        let lost = self.lost.entry((scope, epoch)).or_default();
        for (key, bytes) in unserved {
            let counted = lost.entry(key).or_default();
            *counted = (*counted).max(bytes);
        }
    }

    /// Ends the reservations of every process but those `kept` names: an exec's handover ends
    /// the children's with their connections, and none is kept for a relaunch.
    pub(crate) fn keep_clients(&mut self, kept: impl Fn(ClientId) -> bool) {
        self.reservations.retain(|id, _| kept(*id));
    }

    /// The epochs `epochs` of `deployment` keep their weights alone: the
    /// reservations kept for their processes end, and none is kept for a
    /// process of theirs that ends from now on, until one of them reserves
    /// again. Their limits stay, which a rollback's relaunch states again.
    pub(crate) fn keep_weights(&mut self, deployment: &str, epochs: &[u64]) {
        self.lost
            .retain(|(scope, epoch), _| scope.deployment != deployment || !epochs.contains(epoch));
        self.weights_only
            .extend(epochs.iter().map(|&epoch| (deployment.to_owned(), epoch)));
    }

    /// The limits the epochs of `retired` stated, and the reservations kept
    /// for their lost processes, end with their storage.
    pub(crate) fn retire(&mut self, deployment: &str, retired: &BTreeSet<u64>) {
        self.limits
            .retain(|(of, _, epoch), _| of != deployment || !retired.contains(epoch));
        self.lost
            .retain(|(scope, epoch), _| scope.deployment != deployment || !retired.contains(epoch));
        self.weights_only
            .retain(|(of, epoch)| of != deployment || !retired.contains(epoch));
    }

    /// A new head claimed `deployment`, once every process of the previous
    /// claim was out: the reservations kept for those processes end, since no
    /// process of the new claim relaunches them and each of its processes
    /// reserves afresh, and so does the rule that keeps none for the processes
    /// of the previous head's stopped epochs, whose numbers the new head's
    /// epochs may take.
    pub(crate) fn claim_anew(&mut self, deployment: &str) {
        self.lost
            .retain(|(scope, _), _| scope.deployment != deployment);
        self.weights_only.retain(|(of, _)| of != deployment);
    }

    /// The quotas of the GPUs `gpus` admits and the deployments `deployment`
    /// admits, derived from the retained device storages `retained` and the
    /// processes' reservations, sorted by GPU and deployment, each with the
    /// bytes the Transfer Server's CUDA context takes on its GPU while held
    /// (`contexts`, as it measured them). A GPU that only the Transfer
    /// Server uses has a quota of no deployment.
    pub(crate) fn quotas<'a>(
        &self,
        retained: impl IntoIterator<Item = (&'a StorageRecord, Vec<&'a TensorEntry>)>,
        contexts: &[([u8; 16], u64)],
        gpus: &dyn Fn(&[u8; 16]) -> bool,
        deployment: &dyn Fn(Option<&str>) -> bool,
    ) -> Vec<Quota> {
        // By deployment (`None` for the Transfer Server's quota of a GPU no deployment uses) and
        // GPU.
        let mut usage: BTreeMap<(Option<String>, [u8; 16]), BTreeMap<ReservationKey, u64>> =
            BTreeMap::new();

        // Each retained storage once per deployment that retains it. Reuse scratch buffers across
        // the thousands of retained weight tensors instead of allocating fresh `BTreeSet`s and
        // `BTreeMap`s for every storage on every `Request::Usage` poll.
        let mut retainers_buf: Vec<&Retainer> = Vec::new();
        let mut epochs_buf: Vec<u64> = Vec::new();
        for (record, tensors) in retained {
            // A storage's tensors share their access: read-only weights, or exclusive state.
            let Some(access) = tensors.first().map(|tensor| tensor.access) else {
                continue;
            };
            let ::storage::protocol::Location::Device { gpu } = record.location else {
                continue;
            };
            if !gpus(&gpu) {
                continue;
            }
            let item = match (access, record.segment) {
                (Sharing::Shared, _) => Item::Weights,
                (Sharing::Private, Some(_)) => Item::CacheSegment,
                (Sharing::Private, None) => Item::Exclusive,
            };
            let segment = record.segment.filter(|_| item == Item::CacheSegment);

            // Common fast path: a single-tensor, single-retainer storage (all steady-state weights
            // and cache segments) needs zero intermediate sorting or set allocations.
            if tensors.len() == 1 && tensors[0].retainers.len() == 1 {
                if let Some(retainer) = tensors[0].retainers.iter().next() {
                    let name = retainer.scope.deployment.as_str();
                    if deployment(Some(name)) {
                        let key = (
                            item,
                            Some(retainer.scope.clone()),
                            vec![retainer.epoch],
                            segment,
                        );
                        *usage
                            .entry((Some(name.to_owned()), gpu))
                            .or_default()
                            .entry(key)
                            .or_default() += record.bytes;
                    }
                }
                continue;
            }

            retainers_buf.clear();
            for tensor in &tensors {
                retainers_buf.extend(tensor.retainers.iter());
            }
            if retainers_buf.is_empty() {
                continue;
            }
            retainers_buf.sort_unstable_by(|a, b| {
                a.scope
                    .deployment
                    .cmp(&b.scope.deployment)
                    .then_with(|| a.scope.cmp(&b.scope))
                    .then_with(|| a.epoch.cmp(&b.epoch))
            });
            retainers_buf.dedup();

            let mut start = 0;
            while start < retainers_buf.len() {
                let name = retainers_buf[start].scope.deployment.as_str();
                let mut end = start + 1;
                while end < retainers_buf.len() && retainers_buf[end].scope.deployment == name {
                    end += 1;
                }
                if deployment(Some(name)) {
                    let slice = &retainers_buf[start..end];
                    let first_scope = &slice[0].scope;
                    let single_scope = slice.iter().all(|retainer| &retainer.scope == first_scope);
                    let scope = single_scope.then(|| first_scope.clone());
                    epochs_buf.clear();
                    epochs_buf.extend(slice.iter().map(|retainer| retainer.epoch));
                    epochs_buf.sort_unstable();
                    epochs_buf.dedup();
                    *usage
                        .entry((Some(name.to_owned()), gpu))
                        .or_default()
                        .entry((item, scope, epochs_buf.clone(), segment))
                        .or_default() += record.bytes;
                }
                start = end;
            }
        }

        // Each worker's reservation, the largest of its scope and epoch's
        // processes and of what a lost process of theirs left; the Transfer
        // Server's, the largest of its processes.
        let mut workers: BTreeMap<(String, [u8; 16], ReservationKey), u64> = BTreeMap::new();
        let mut transfer: BTreeMap<([u8; 16], Item), u64> = BTreeMap::new();
        for ((scope, epoch), items) in &self.lost {
            if !deployment(Some(&scope.deployment)) {
                continue;
            }
            for (&(gpu, item), &bytes) in items {
                if !gpus(&gpu) {
                    continue;
                }
                let key = (item, Some(scope.clone()), vec![*epoch], None);
                let counted = workers
                    .entry((scope.deployment.clone(), gpu, key))
                    .or_default();
                *counted = (*counted).max(bytes);
            }
        }
        for (reserver, items) in self.reservations.values() {
            for (&(gpu, item), &bytes) in items {
                if !gpus(&gpu) {
                    continue;
                }
                match reserver {
                    Reserver::Worker { scope, epoch } => {
                        if !deployment(Some(&scope.deployment)) {
                            continue;
                        }
                        let key = (item, Some(scope.clone()), vec![*epoch], None);
                        let counted = workers
                            .entry((scope.deployment.clone(), gpu, key))
                            .or_default();
                        *counted = (*counted).max(bytes);
                    }
                    Reserver::Transfer => {
                        let counted = transfer.entry((gpu, item)).or_default();
                        *counted = (*counted).max(bytes);
                    }
                }
            }
        }
        for ((name, gpu, key), bytes) in workers {
            *usage
                .entry((Some(name), gpu))
                .or_default()
                .entry(key)
                .or_default() += bytes;
        }

        // A deployment that stated a limit for a GPU has a quota there even
        // before it holds anything.
        for (name, gpu, _) in self.limits.keys() {
            if gpus(gpu) && deployment(Some(name)) {
                usage.entry((Some(name.clone()), *gpu)).or_default();
            }
        }

        // The Transfer Server's items count against every quota of their
        // GPU; a GPU no deployment uses has a quota of its own for them.
        let transfer_gpus: BTreeSet<[u8; 16]> = transfer.keys().map(|(gpu, _)| *gpu).collect();
        for gpu in transfer_gpus {
            let mut names: Vec<Option<String>> = usage
                .keys()
                .filter(|(_, of)| *of == gpu)
                .map(|(name, _)| name.clone())
                .collect();
            if names.is_empty() && deployment(None) {
                names.push(None);
            }
            for name in names {
                let reservations = usage.entry((name, gpu)).or_default();
                for (&(of, item), &bytes) in &transfer {
                    if of == gpu {
                        *reservations
                            .entry((item, None, Vec::new(), None))
                            .or_default() += bytes;
                    }
                }
            }
        }

        usage
            .into_iter()
            .map(|((name, gpu), reservations)| Quota {
                gpu,
                limit: self
                    .limits
                    .iter()
                    .filter(|((of, at, _), _)| name.as_ref() == Some(of) && *at == gpu)
                    .map(|(_, limit)| *limit)
                    .min(),
                deployment: name,
                transfer_context: contexts
                    .iter()
                    .find(|(of, _)| *of == gpu)
                    .map_or(0, |&(_, bytes)| bytes),
                total: self.totals.get(&gpu).copied().unwrap_or(0),
                // The server sets it from the Transfer Server's links.
                host_link_bytes_per_second: None,
                reservations: reservations
                    .into_iter()
                    .map(|((item, scope, epochs, segment), bytes)| Reservation {
                        item,
                        scope,
                        epochs,
                        segment,
                        bytes,
                    })
                    .collect(),
            })
            .collect()
    }
}

impl Quotas {
    /// The quotas' own state as the server's trace states it ([`super::trace`]): the limits
    /// the epochs stated, each connected worker's reservations, the Transfer Server's (the
    /// largest of its processes', per GPU and item), what lost processes left, and the epochs
    /// kept as their weights.
    #[cfg(feature = "verification")]
    pub(crate) fn trace_state(&self) -> serde_json::Value {
        let gpu_label = |gpu: &[u8; 16]| {
            let hex: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
            format!("gpu:{hex}")
        };
        let slot = |gpu: &[u8; 16], item: &Item| format!("{}|{}", gpu_label(gpu), item.name());
        let limits: Vec<serde_json::Value> = self
            .limits
            .iter()
            .map(|((deployment, gpu, epoch), limit)| {
                serde_json::json!([deployment, gpu_label(gpu), epoch, limit])
            })
            .collect();
        let mut workers = BTreeMap::new();
        let mut transfer: BTreeMap<String, u64> = BTreeMap::new();
        for (client, (reserver, items)) in &self.reservations {
            let items: BTreeMap<String, u64> = items
                .iter()
                .filter(|(_, bytes)| **bytes > 0)
                .map(|((gpu, item), bytes)| (slot(gpu, item), *bytes))
                .collect();
            match reserver {
                Reserver::Worker { .. } => {
                    workers.insert(format!("c{client}"), items);
                }
                Reserver::Transfer => {
                    for (at, bytes) in items {
                        let counted = transfer.entry(at).or_default();
                        *counted = (*counted).max(bytes);
                    }
                }
            }
        }
        let lost: Vec<serde_json::Value> = self
            .lost
            .iter()
            .map(|((scope, epoch), items)| {
                let items: BTreeMap<String, u64> = items
                    .iter()
                    .filter(|(_, bytes)| **bytes > 0)
                    .map(|((gpu, item), bytes)| (slot(gpu, item), *bytes))
                    .collect();
                let scope_name = format!("{}/{}", scope.group, scope.rank);
                serde_json::json!([scope.deployment, scope_name, epoch, items])
            })
            .collect();
        serde_json::json!({
            "limits": limits,
            "workers": workers,
            "transfer": transfer,
            "lost": lost,
            "weights_only": self.weights_only,
        })
    }
}

/// The first quota of `after` whose usage exceeds its limit: a change that adds to a quota's
/// usage past its limit, or states a limit below what the quota holds, is refused, so the
/// usage never exceeds the limit. Returns the refusal's message, which names every
/// reservation of the quota.
pub(crate) fn overrun(after: &[Quota]) -> Option<String> {
    after.iter().find_map(|quota| {
        let limit = quota.limit?;
        let usage = quota.usage();
        (usage > limit).then(|| {
            format!(
                "the reservations on GPU {} would take {usage} bytes, past its quota of \
                 {limit} bytes by {}:\n{}",
                ::storage::protocol::gpu_name(&quota.gpu),
                usage - limit,
                quota.describe()
            )
        })
    })
}
