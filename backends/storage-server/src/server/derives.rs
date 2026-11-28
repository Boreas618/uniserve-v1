//! Derived storage: a worker's read-only tensor on a GPU, filled from read-only tensors of this
//! host its scope and epoch retains, or of another host (`Request::Derive`): a weight of a new
//! parallel configuration resharded from the copies the previous epoch holds, on this host or on
//! the host the deployment moves from.
//!
//! The ledger admits the derivation ([`Input::Derive`]): every source of this host a read-only
//! tensor the worker's epoch retains, the key with no copy at the location, the storage counted
//! on its deployment's quota at once. A source of another host ([`Region::Remote`]) is that
//! host's to check: its server exposes the range for the copy only while it holds the tensor
//! there, read-only, and a copy that finds it gone fails the derivation. This module carries out the ledger's [`Derive`]: the Transfer
//! Server creates the device storage, then copies the request's spans into it as one task, and
//! the task's end goes back to the ledger ([`Derive::done`] once every copy landed,
//! [`Derive::failed`] otherwise). Only then does the key lie in the storage, read-only, retained
//! by the worker's scope and epoch; until then no tensor names the storage, so no process maps
//! partial bytes. A derivation that fails frees its storage and publishes nothing.
//!
//! The worker's request is responded once the derivation ended, and holds its connection
//! meanwhile, as a move does.

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Allocation, ErrorKind, Event, FabricHandle, Location, Priority, Region, Response, Span,
    StorageRecord, TaskStatus, TensorRecord,
};
use evoserve_core::device_storage::{Derive, Done, TensorId};

use super::ledger::{Answer, Backing, Input, Meta, refused};
use super::{Handling, Server, invalid};
use crate::ClientId;

/// The derivations under way.
#[derive(Default)]
pub(crate) struct Derives {
    /// The tag the next derivation's input states, which its output repeats.
    next: u64,
    /// Each derivation under way by its tag.
    active: BTreeMap<u64, Deriving>,
}

/// A derivation under way: the worker waiting for it, and what its copies need.
struct Deriving {
    client: ClientId,
    request: u64,
    deployment: String,
    /// The derived tensor's region at its location, which every span's destination names.
    target: Region,
    spans: Vec<Span>,
    /// The ledger's output, answered once the copies ended.
    derive: Option<Derive>,
    /// The storage's size as the Transfer Server made it, once it did.
    observed: Option<u64>,
}

impl Derives {
    /// Whether no derivation is under way.
    pub(super) fn is_empty(&self) -> bool {
        self.active.is_empty()
    }
}

impl Server {
    /// A worker's [`Request::Derive`] of `tensor` at `location` from `spans`, request `request`
    /// of client `id` of `deployment`: refused at once, or responded once its copies ended.
    ///
    /// [`Request::Derive`]: ::storage::protocol::Request::Derive
    pub(super) fn begin_derive(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        location: Location,
        tensor: &TensorRecord,
        spans: &[Span],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("deriving {}", tensor.name);
        let Location::Device { gpu } = location else {
            return Err(invalid(&format!("{what}: a derived tensor lies on a GPU")));
        };
        if spans.is_empty() {
            return Err(invalid(&format!(
                "{what}: a derivation copies at least one span"
            )));
        }
        if self.transfers.client.is_none() {
            return Err(super::transfers::unavailable());
        }
        let target = Region::Tensor {
            key: tensor.key,
            at: Some(location),
        };
        // The sources of this host, each a tensor at a location the span states: the ledger
        // admits the derivation only when the worker's epoch retains every one, read-only. A
        // source of another host is a tensor there, which that host's server checks as it
        // exposes the range to this host's Transfer Server.
        let mut sources: BTreeSet<TensorId> = BTreeSet::new();
        for span in spans {
            if span.destination != target {
                return Err(invalid(&format!(
                    "{what}: a span writes the derived tensor alone"
                )));
            }
            match &span.source {
                Region::Tensor { key, at: Some(at) } => {
                    sources.insert((*key, self.names.location_id(*at)?));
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
        let location_id = self.names.location_id(location)?;
        let tag = self.derives.next;
        self.derives.next += 1;
        let input = Input::Derive {
            proc_id: id,
            key: tensor.key,
            location: location_id,
            bytes: tensor.bytes,
            sources: sources.into_iter().collect(),
            meta: Meta::of(tensor).encode(),
            tag,
        };
        let derive = match self.take(input) {
            Answer::Derive(derive) => derive,
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(invalid(&format!("{what}: the ledger answered nothing"))),
        };
        let Some(transfer_server) = self.transfers.client else {
            self.report(derive.failed());
            return Err(super::transfers::unavailable());
        };
        self.derives.active.insert(
            tag,
            Deriving {
                client: id,
                request,
                deployment: deployment.to_owned(),
                target,
                spans: spans.to_vec(),
                derive: None,
                observed: None,
            },
        );
        self.events.push((
            transfer_server,
            Event::Allocate {
                request: derive.storage(),
                gpu,
                bytes: derive.bytes(),
            },
            Vec::new(),
        ));
        self.allocating.insert(
            derive.storage(),
            super::tensors::Pending::Derive { tag, derive },
        );
        Ok(Handling::Held)
    }

    /// The Transfer Server created the storage of derivation `tag` (`descriptor`, `bytes` long
    /// as it made it, exporting `fabric`), or `failure` says why it did not. The storage is held
    /// before its copies start, so its release releases the creating handle of its fabric handle
    /// too; the copies then run as one task.
    pub(super) fn derive_allocated(
        &mut self,
        (tag, derive): (u64, Derive),
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        let storage = derive.storage();
        let gpu = self.names.gpu(derive.location());
        let (descriptor, gpu) = match (failure, descriptor, gpu) {
            (None, Some(descriptor), Some(gpu)) => (descriptor, gpu),
            (failure, _, _) => {
                // Storage the Transfer Server created that the server does not retain.
                if fabric.is_some() {
                    self.storage_released(storage);
                }
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                self.end_derive(tag, derive, None, Some(format!("device storage: {reason}")));
                return;
            }
        };
        let record = StorageRecord {
            location: Location::Device { gpu },
            bytes,
            segment: None,
            fabric,
        };
        self.storages
            .insert(storage, Backing { record, descriptor });
        let Some(deriving) = self.derives.active.get(&tag) else {
            self.end_derive(tag, derive, None, Some("the derivation ended".to_owned()));
            return;
        };
        let (deployment, target, spans) = (
            deriving.deployment.clone(),
            deriving.target.clone(),
            deriving.spans.clone(),
        );
        match self.submit_for(
            super::transfers::Owner::Derive { number: tag },
            &deployment,
            &spans,
            Priority::Background,
            None,
            Some((&target, storage)),
        ) {
            Ok(task) => {
                tracing::info!(task, storage, bytes, "deriving a tensor");
                if let Some(deriving) = self.derives.active.get_mut(&tag) {
                    deriving.derive = Some(derive);
                    deriving.observed = Some(bytes);
                }
            }
            Err((_, message)) => self.end_derive(tag, derive, None, Some(message)),
        }
    }

    /// The Transfer Server's task of derivation `tag` ended as `end`.
    pub(super) fn derived(&mut self, tag: u64, end: &TaskStatus) {
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return;
        };
        let (Some(derive), observed) = (deriving.derive.take(), deriving.observed) else {
            return;
        };
        let failure = match end {
            TaskStatus::Complete => None,
            TaskStatus::Cancelled => Some("the copy was cancelled".to_owned()),
            TaskStatus::Failed { message, .. } | TaskStatus::Lost { message } => {
                Some(message.clone())
            }
        };
        self.end_derive(tag, derive, observed, failure);
    }

    /// Derivation `tag` ended: every copy landed in its storage, `observed` long as its creator
    /// made it, unless `failure` says why not. The ledger takes the end: the key lies in the
    /// storage, or the storage is freed (the worker left, or its epoch stopped retaining a
    /// source, in between). The worker's request is responded.
    fn end_derive(
        &mut self,
        tag: u64,
        derive: Derive,
        observed: Option<u64>,
        failure: Option<String>,
    ) {
        let storage = derive.storage();
        let input = match (observed, &failure) {
            (Some(observed), None) => derive.done(observed),
            _ => derive.failed(),
        };
        let answer = self.take(input);
        let freeing = self
            .transfers
            .freeing
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        let Some(deriving) = self.derives.active.remove(&tag) else {
            return;
        };
        let reply = match (answer, failure) {
            (Answer::Done(Done::Derived { .. }), None) => {
                // The Transfer Server mapped the storage for writing: it unmaps it now, and a
                // later task maps it as the read-only tensor it holds.
                self.allocation_released(Allocation::Storage { storage });
                Response::Derived {
                    bytes: observed.unwrap_or_default(),
                }
            }
            (_, Some(failure)) => {
                tracing::warn!(failure, "a derivation failed");
                Response::Error {
                    kind: ErrorKind::Resource,
                    message: format!("deriving the tensor failed: {failure}"),
                }
            }
            (Answer::Refused(reason), None) => {
                let (kind, message) = refused(reason, "the ledger refused the derivation's end");
                Response::Error { kind, message }
            }
            (_, None) => Response::Error {
                kind: ErrorKind::Invalid,
                message: "the ledger answered nothing to the derivation's end".to_owned(),
            },
        };
        // A failed derivation's storage leaves its GPU once the Transfer Server released its
        // creating handle, which the response waits for.
        self.respond_once_released(
            (deriving.client, deriving.request),
            (reply, Vec::new()),
            freeing,
        );
    }
}
