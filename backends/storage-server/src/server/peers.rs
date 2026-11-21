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

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use ::storage::protocol::{
    ErrorKind, Event, Hello, PROVEN, PeerSecret, Proof, Refusal, Response, Role,
};

use super::{Handling, Server, invalid};
use crate::ClientId;

/// The peer secret of each deployment the server serves, as its claim's holder stated it,
/// shared by the server and every helper of its that connects to another host.
#[derive(Clone, Default)]
pub(crate) struct Secrets(Arc<RwLock<BTreeMap<String, PeerSecret>>>);

impl Secrets {
    /// The secrets a predecessor passed on.
    pub(crate) fn of(secrets: Vec<(String, PeerSecret)>) -> Self {
        Self(Arc::new(RwLock::new(secrets.into_iter().collect())))
    }

    /// The peer secret of `deployment`, once its claim's holder stated one.
    pub(crate) fn get(&self, deployment: &str) -> Option<PeerSecret> {
        read(&self.0).get(deployment).copied()
    }

    /// Every deployment's secret, as an exec of the process passes them on.
    pub(crate) fn all(&self) -> Vec<(String, PeerSecret)> {
        read(&self.0)
            .iter()
            .map(|(deployment, secret)| (deployment.clone(), *secret))
            .collect()
    }

    /// States `secret` as `deployment`'s; returns whether it changed.
    fn set(&self, deployment: &str, secret: PeerSecret) -> bool {
        #[expect(
            clippy::expect_used,
            reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
        )]
        let mut secrets = self
            .0
            .write()
            .expect("a thread panicked while it held the peer secrets");
        secrets.insert(deployment.to_owned(), secret) != Some(secret)
    }
}

#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
fn read(
    secrets: &RwLock<BTreeMap<String, PeerSecret>>,
) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, PeerSecret>> {
    secrets
        .read()
        .expect("a thread panicked while it held the peer secrets")
}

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
    /// Refuses a role other than a head's or a peer's, a version before proofs, a deployment
    /// whose secret the server does not hold, and a nonce the kernel does not give.
    pub(super) fn new(hello: Hello, version: u32, secrets: &Secrets) -> Result<Self, Refusal> {
        let unproven = |reason: String| Refusal::Unproven { reason };
        let Some(deployment) = hello.role.deployment_proven() else {
            return Err(Refusal::Remote);
        };
        if version < PROVEN {
            return Err(unproven(format!(
                "it speaks version {version} of the storage protocol, which proves no secret"
            )));
        }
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
            .clients
            .get(&id)
            .is_some_and(|client| client.pidfd.is_some())
            && self
                .deployments
                .get(deployment)
                .is_some_and(|entry| entry.head == Some(id));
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
            self.events.push((
                transfer_server,
                Event::Peers {
                    deployment: deployment.to_owned(),
                    secret,
                },
                Vec::new(),
            ));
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
}
