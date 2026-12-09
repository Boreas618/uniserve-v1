//! Peer admission: the deployments' peer secrets, and the proof a connection from another host
//! makes at its hello that it holds its deployment's.
//!
//! Every host of a deployment holds the same secret ([`PeerSecret`]): the leader's daemon issues
//! one per deployment with the deployment's claims and gives it to each host's daemon, which
//! states it to its Storage Server over the claim it holds ([`Request::Peers`]). A connection
//! from another host (a head's or a peer's, over the TCP endpoint) says hello as a role of one
//! deployment; the server answers with a fresh nonce ([`ServerMessage::Challenge`]) and serves
//! the connection only once it answered with the proof of its hello and the nonce under that
//! deployment's secret ([`ClientMessage::Proof`], [`Hello::proof`]). Until then the connection
//! has no role, so every request it sends (a task's `Submit`, an `Expose`, a `Borrow`) is
//! refused; a wrong proof, a hello of a version before proofs, or a deployment whose secret the
//! server does not hold is refused, and the connection closed. A proven connection reaches only
//! its own deployment's storage.
//!
//! The server's own connections to other hosts prove the same secrets: its buffer pools'
//! helpers (a borrow of a lend, a transfer or a host part's pages on another host), its reports
//! to the cluster directory, and its Transfer Server's exposures, which it is given each
//! deployment's secret for ([`Event::Peers`]). [`Secrets`] shares them with each.
//!
//! [`Request::Peers`]: ::storage::protocol::Request::Peers
//! [`ServerMessage::Challenge`]: ::storage::protocol::ServerMessage::Challenge
//! [`ClientMessage::Proof`]: ::storage::protocol::ClientMessage::Proof
//! [`Event::Peers`]: ::storage::protocol::Event::Peers

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};

use ::storage::protocol::{
    ErrorKind, Event, Hello, Key, Location, PeerSecret, Proof, Refusal, Response, RetainedWeights,
    Retainer, Role, TensorListing, WeightsManifest,
};
use hlse_core::device_storage::TensorAccess;

use super::ledger::{Meta, sharing_of};
use super::{Handling, Server, invalid, resource};
use crate::ClientId;
pub(crate) use crate::Secrets;

/// A connection from another host the server challenged: its hello, the version it agreed on,
/// and the nonce its proof answers.
pub(super) struct Challenge {
    hello: Hello,
    version: u32,
    nonce: [u8; 32],
}

impl Challenge {
    /// The challenge of a connection from another host that said `hello`, agreed on `version`:
    /// a nonce from the kernel's random source; `Err` for a hello the server serves no proof
    /// of.
    ///
    /// # Errors
    ///
    /// Refuses a role other than a head's or a peer's, a deployment whose secret the server does
    /// not hold, and a nonce the kernel does not give. Every version the server speaks proves
    /// the secret, so the hello's agreement already refused a version before proofs.
    pub(super) fn new(hello: Hello, version: u32, secrets: &Secrets) -> Result<Self, Refusal> {
        let unproven = |reason: String| Refusal::Unproven { reason };
        let Some(deployment) = hello.role.deployment_proven() else {
            return Err(Refusal::Remote);
        };
        if secrets.get(deployment).is_none() {
            return Err(unproven(format!(
                "no head of this host stated the peer secret of {deployment}"
            )));
        }
        let mut nonce = [0_u8; 32];
        rustix::rand::getrandom(&mut nonce, rustix::rand::GetRandomFlags::empty())
            .ok()
            .filter(|filled| *filled == nonce.len())
            .ok_or_else(|| unproven("the kernel gave no random nonce".into()))?;
        Ok(Self {
            hello,
            version,
            nonce,
        })
    }

    /// The nonce the connection's proof answers.
    pub(super) fn nonce(&self) -> [u8; 32] {
        self.nonce
    }

    /// The hello and the version agreed of a connection whose `proof` is right under its
    /// deployment's secret in `secrets` now.
    ///
    /// # Errors
    ///
    /// [`Refusal::Unproven`] for a wrong proof, or a deployment whose secret went meanwhile.
    pub(super) fn proven(self, proof: &Proof, secrets: &Secrets) -> Result<(Hello, u32), Refusal> {
        let unproven = |reason: &str| Refusal::Unproven {
            reason: reason.to_owned(),
        };
        let secret = self
            .hello
            .role
            .deployment_proven()
            .and_then(|deployment| secrets.get(deployment))
            .ok_or_else(|| unproven("the deployment has no peer secret here"))?;
        let expected = self
            .hello
            .proof(&secret, &self.nonce)
            .map_err(|_| unproven("its hello does not encode"))?;
        if !expected.matches(proof) {
            return Err(unproven("its proof is not of the deployment's secret"));
        }
        Ok((self.hello, self.version))
    }
}

impl Server {
    /// See [`::storage::protocol::Request::Peers`], from the client `id` of `role`: the
    /// deployment's claim's holder states its peer secret, which is given to the Transfer Server
    /// for its own connections to other hosts.
    pub(super) fn admit_peers(
        &mut self,
        id: ClientId,
        role: &Role,
        secret: PeerSecret,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Role::Head { deployment, .. } = role else {
            return Err(invalid(
                "the claim's holder states its deployment's peer secret",
            ));
        };
        let holds = self
            .connections
            .clients
            .get(&id)
            .is_some_and(|client| client.pidfd.is_some())
            && self.claim_held_by(deployment, id);
        if !holds {
            return Err(invalid(&format!(
                "only the holder of {deployment}'s claim on this host states its peer secret"
            )));
        }
        if self.sessions.secrets().set(deployment, secret) {
            tracing::info!(deployment, "the deployment's peer secret was stated");
            self.give_peer_secret(deployment, secret);
        }
        Ok(Handling::Response(Response::Noted, Vec::new()))
    }

    /// Gives the connected Transfer Server `deployment`'s peer secret.
    fn give_peer_secret(&mut self, deployment: &str, secret: PeerSecret) {
        if let Some(transfer_server) = self.transfers.client {
            self.connections.push_event(
                transfer_server,
                Event::Peers {
                    deployment: deployment.to_owned(),
                    secret,
                },
                Vec::new(),
            );
        }
    }

    /// Gives a Transfer Server that just connected every deployment's peer secret.
    pub(super) fn give_peer_secrets(&mut self) {
        for (deployment, secret) in self.sessions.secrets().all() {
            self.give_peer_secret(&deployment, secret);
        }
    }

    /// Whether a proven connection of `role` reaches `deployment`: a connection from another
    /// host proved its own deployment's secret alone.
    pub(super) fn peer_of(role: &Role, deployment: &str) -> Result<(), (ErrorKind, String)> {
        match role {
            Role::Peer { deployment: proven } if proven == deployment => Ok(()),
            Role::Peer { deployment: proven } => Err(invalid(&format!(
                "a peer of {proven} reaches no storage of {deployment}"
            ))),
            _ => Err(invalid("not a peer")),
        }
    }

    /// See [`::storage::protocol::Request::PeerWeights`]: asks the peer Storage Server at
    /// `endpoint`, on a helper thread as a [`Role::Peer`] of `deployment` proving its peer
    /// secret, for the shared tensors and weights manifests it retains for `deployment`. The
    /// worker's request is held until the helper posts [`Notice::PeerWeights`].
    pub(super) fn peer_weights(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        endpoint: &str,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(secret) = self.sessions.secrets().get(deployment) else {
            return Err(invalid(&format!(
                "no peer secret of {deployment} was stated"
            )));
        };
        let notifier = self.sessions.notifier();
        let deployment = deployment.to_owned();
        let endpoint = endpoint.to_owned();
        std::thread::Builder::new()
            .name("peer-weights".into())
            .spawn(move || {
                let result = fetch_peer_weights(&endpoint, &deployment, &secret);
                notifier.peer_weights(id, request, result);
            })
            .map_err(resource)?;
        self.sessions.note_peer_weights_started();
        Ok(Handling::Held)
    }

    /// Delivers the answer of a helper thread started by [`Self::peer_weights`] and resumes the
    /// waiting client's queue.
    pub(super) fn finish_peer_weights(
        &mut self,
        id: ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
    ) {
        self.sessions.note_peer_weights_finished();
        let reply = match result {
            Ok(weights) => Response::Weights(weights),
            Err((kind, message)) => Response::Error { kind, message },
        };
        self.respond(id, request, reply, &[]);
        self.connections.clear_held(id);
        self.serve_queue(id);
    }

    /// See [`::storage::protocol::Request::Weights`]: every shared tensor `deployment` retains on
    /// this host and the UTF-8 texts of its weights manifests, read from their host storage
    /// descriptors.
    ///
    /// Cached per `(deployment, store.ledger_version)` so concurrent `Describe` / peer weight
    /// queries against an unchanged ledger avoid repeating the full-ledger scan, `Meta::decode`,
    /// sort, and manifest `pread`s on the main event loop.
    pub(super) fn retained_weights(
        &mut self,
        deployment: &str,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Some((version, cached)) = self.store.weights_cache.get(deployment)
            && *version == self.store.ledger_version
        {
            return Ok(Handling::Response(
                Response::Weights(cached.clone()),
                Vec::new(),
            ));
        }

        let Some(target_dep) = self.store.names.find_deployment(deployment) else {
            return Ok(Handling::Response(
                Response::Weights(RetainedWeights {
                    tensors: Vec::new(),
                    manifests: Vec::new(),
                }),
                Vec::new(),
            ));
        };

        let mut tensors = Vec::new();
        let mut manifests = BTreeMap::<Key, String>::new();
        // Reused scratch buffers avoid per-tensor `BTreeSet` heap allocations and repeated
        // `Scope` String comparisons across tens of thousands of tensors.
        let mut scope_ids: HashMap<hlse_core::device_storage::ScopeId, ::storage::protocol::Scope> =
            HashMap::new();
        let mut matched_retainers: Vec<(hlse_core::device_storage::ScopeId, u64)> = Vec::new();
        for ((key, location), tensor) in self.store.ledger.list_tensors() {
            if tensor.access != TensorAccess::Shared {
                continue;
            }
            matched_retainers.clear();
            for &(dep, scope, epoch) in &tensor.retainers {
                if dep == target_dep {
                    matched_retainers.push((scope, epoch));
                }
            }
            if matched_retainers.is_empty() {
                continue;
            }
            let (Some(storage), Some(location)) = (
                self.store.ledger.storage(tensor.storage),
                self.store.names.location(*location),
            ) else {
                continue;
            };
            if matched_retainers.len() > 1 {
                matched_retainers.sort_unstable();
                matched_retainers.dedup();
            }
            let mut retainers: Vec<Retainer> = Vec::with_capacity(matched_retainers.len());
            let mut scopes: Vec<::storage::protocol::Scope> =
                Vec::with_capacity(matched_retainers.len());
            for &(scope_id, epoch) in &matched_retainers {
                let scope = if let Some(cached) = scope_ids.get(&scope_id) {
                    cached.clone()
                } else if let Some(resolved) = self.store.names.scope(scope_id) {
                    if resolved.deployment != deployment {
                        continue;
                    }
                    let owned = resolved.clone();
                    scope_ids.insert(scope_id, owned.clone());
                    owned
                } else {
                    continue;
                };
                if !scopes.contains(&scope) {
                    scopes.push(scope.clone());
                }
                retainers.push(Retainer { scope, epoch });
            }
            if retainers.is_empty() {
                continue;
            }
            if retainers.len() > 1 {
                retainers.sort();
            }
            if scopes.len() > 1 {
                scopes.sort();
            }
            let meta = Meta::decode(&tensor.meta);
            if matches!(location, Location::Host { .. })
                && meta.name == ::storage::manifest::weights::NAME
                && !manifests.contains_key(key)
                && let Some(backing) = self.store.storages.get(&tensor.storage)
            {
                let length = usize::try_from(tensor.len).map_err(|_| {
                    resource(io::Error::other(
                        "weights manifest length exceeds address space",
                    ))
                })?;
                let bytes = pread_exact(backing.descriptor.as_fd(), tensor.offset, length)
                    .map_err(resource)?;
                if let Ok(text) = String::from_utf8(bytes) {
                    manifests.insert(*key, text);
                }
            }
            tensors.push(TensorListing {
                key: *key,
                name: meta.name,
                scopes,
                retainers,
                location,
                storage_bytes: storage.size,
                dtype: meta.dtype,
                shape: meta.shape,
                access: sharing_of(tensor.access),
                writer: None,
                publisher: tensor.publisher.1,
                private: self.private_epoch(tensor.publisher.0, tensor.publisher.1),
            });
        }
        tensors.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then(left.key.0.cmp(&right.key.0))
        });
        let manifests = manifests
            .into_iter()
            .map(|(key, text)| WeightsManifest { key, text })
            .collect();
        let weights = RetainedWeights { tensors, manifests };
        self.store.weights_cache.insert(
            deployment.to_owned(),
            (self.store.ledger_version, weights.clone()),
        );
        Ok(Handling::Response(Response::Weights(weights), Vec::new()))
    }
}

/// Connects to the peer Storage Server at `endpoint` as a [`Role::Peer`] of `deployment` proving
/// `secret` and fetches its retained weights and weights manifests.
fn fetch_peer_weights(
    endpoint: &str,
    deployment: &str,
    secret: &PeerSecret,
) -> Result<RetainedWeights, (ErrorKind, String)> {
    let map = |error: ::storage::Error| match error {
        ::storage::Error::Server { kind, message } => (kind, message),
        ::storage::Error::Refused(refusal) => (ErrorKind::Invalid, refusal.to_string()),
        ::storage::Error::Version(refusal) => (ErrorKind::Invalid, refusal.to_string()),
        ::storage::Error::Protocol(message) | ::storage::Error::Manifest(message) => {
            (ErrorKind::Invalid, message)
        }
        ::storage::Error::Io(error) => (
            ErrorKind::Unavailable,
            format!("reaching peer Storage Server at {endpoint}: {error}"),
        ),
    };
    let mut client = ::storage::Client::connect_peer(endpoint, deployment, secret).map_err(map)?;
    client.weights(deployment.to_owned()).map_err(map)
}

/// Reads `length` bytes at `offset` from `descriptor` without altering its file offset or closing
/// it.
fn pread_exact(descriptor: BorrowedFd<'_>, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0_u8; length];
    let mut done = 0;
    while done < length {
        match rustix::io::pread(descriptor, &mut bytes[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "weights manifest storage shorter than its tensor",
                ));
            }
            Ok(read) => done += read,
            Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(bytes)
}
