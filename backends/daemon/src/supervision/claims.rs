//! The deployment's storage server on this node, and the deployment's claim at it.
//!
//! The daemon, the node's state-holding process, serves the deployment's storage itself: its
//! storage server runs on a thread of this process ([`storage_server::Storage`]), listens on the
//! deployment's storage socket (`storage::socket`), holds every block by file descriptor and
//! creates no CUDA context. It starts when the node first needs it, with the settings the
//! deployment states, and ends with the daemon, which releases what it held.
//!
//! An engine asks every node's daemon to claim the deployment before a worker starts there
//! (`Claim`): the daemon claims the scopes the engine's epoch places on the node and holds the
//! claim's client (`storage::ClaimClient`) for as long as it runs. The claim therefore outlives
//! every engine and every epoch: an engine that succeeds another claims the scopes of its own
//! epoch under the same claim, and its workers hold the same token as the running epoch's, so
//! neither epoch's storage is touched by the other's claim. Each claim is made for its claimant
//! ([`storage::Claimant`]): the engine that asked, by its number, or the updater on its epoch's
//! behalf, so one engine's claim never ends the retention of another's storage. A claim names
//! the epochs whose storage on the node ends (`retire`): the epoch a commit superseded, or the
//! epoch a rollback discarded.
//!
//! A change of the storage settings that the running server reads when it acts is taken at once
//! (`storage::Client::configure`); one it takes only at its start is taken across the daemon's
//! `exec` ([`ClaimHolder::handoff`]): the server passes itself on with the new settings, and the
//! daemon's next image goes on with every connection, tensor and buffer pool under them.
//!
//! A previous epoch kept in host storage on trial (`KeepWeights` with
//! `to_host`) has its weights moved there by the server's Transfer Server
//! (`Request::Offload`). Every claim of an epoch returns that epoch's weights
//! to the GPUs they left before it gets its response (`Request::Restore`), after
//! the epochs it retires released their storage: an epoch started again at a
//! rollback claims, and its workers then map its weights where they were.

use std::os::fd::OwnedFd;
use std::path::PathBuf;

use anyhow::Context as _;
use proto::process::{Claim, Claimed, WeightsKept};

/// The deployment's storage server on this node, the settings it serves with, and the
/// deployment's claim at it.
pub(crate) struct ClaimHolder {
    /// The node's runtime directory, where the deployment's storage server keeps its socket.
    runtime: service::RuntimeDirectory,
    /// The deployment this node's daemon serves, whose Storage Server it claims.
    deployment: String,
    /// This node's name in the deployment, its entry of `hosts`, which its Storage Server
    /// serves the node as.
    node: String,
    /// Whether processes on other nodes reach this node's server (their
    /// engine's page requests, their Transfer Servers' reads of its
    /// storage): the server it starts then also listens on TCP.
    remote_pages: bool,
    /// This node's address other nodes reach, which names that listener.
    address: Option<std::net::IpAddr>,
    /// The settings of the deployment's storage server (`storage_config` and its Mooncake
    /// connector, `kv_cache_config.mooncake`), which a claim that states none of its own takes
    /// ([`Self::settings`]): the ones the server serves with, or, when they differ in a setting
    /// it takes only at its start, the ones it serves with after the daemon's next exec.
    settings: storage::Settings,
    /// The storage server, once the node needed it.
    storage: Option<storage_server::Storage>,
    /// The claim, with the `host:port` other nodes reach the server at (empty when they
    /// cannot), as its engines are told; `None` until an engine claimed the node.
    claim: Option<(storage::ClaimClient, String)>,
    /// The deployment's peer secret, which every node's Storage Server admits the
    /// deployment's other hosts by: issued here on the leader's node ([`Self::peer_secret`]),
    /// stated by the leader's claims on every other node.
    peer_secret: Option<storage::protocol::PeerSecret>,
    /// The secret the claim's connection stated to the server last, which it states again
    /// only once it changes.
    stated: Option<storage::protocol::PeerSecret>,
}

/// A node's storage server and claim as they cross the daemon's exec: the server's state, the
/// claim's state and the endpoint its engines were told. The descriptors travel beside it: the
/// claiming connection's first, then the server's ([`storage_server::Handoff::descriptors`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Handoff {
    runtime: service::RuntimeDirectory,
    deployment: String,
    remote_pages: bool,
    settings: storage::Settings,
    claim: Option<(storage::ClaimHandoff, String)>,
    /// The storage server's state ([`storage_server::Handoff::state`]) and how many descriptors
    /// it names, once the node started one.
    storage: Option<(Vec<u8>, usize)>,
    /// The deployment's peer secret, as this node knows it, and as its claim stated it.
    #[serde(default)]
    peer_secret: Option<storage::protocol::PeerSecret>,
    #[serde(default)]
    stated: Option<storage::protocol::PeerSecret>,
}

impl ClaimHolder {
    pub(crate) fn new(
        runtime: service::RuntimeDirectory,
        deployment: String,
        node: String,
        remote_pages: bool,
        address: Option<std::net::IpAddr>,
        settings: storage::Settings,
    ) -> Self {
        Self {
            runtime,
            deployment,
            node,
            remote_pages,
            address,
            settings,
            storage: None,
            claim: None,
            peer_secret: None,
            stated: None,
        }
    }

    /// The deployment's peer secret, which the leader states in every claim it routes: the one
    /// this node holds, or, on the leader's node before any, a new one from the kernel's random
    /// source, which the daemon keeps across its execs.
    ///
    /// # Errors
    ///
    /// Fails when the kernel gives no random bytes.
    pub(crate) fn peer_secret(&mut self) -> anyhow::Result<storage::protocol::PeerSecret> {
        if let Some(secret) = self.peer_secret {
            return Ok(secret);
        }
        let mut secret = [0_u8; 32];
        let filled = rustix::rand::getrandom(&mut secret, rustix::rand::GetRandomFlags::empty())
            .context("drawing the deployment's peer secret")?;
        anyhow::ensure!(
            filled == secret.len(),
            "the kernel gave {filled} of the peer secret's 32 random bytes"
        );
        let secret = storage::protocol::PeerSecret(secret);
        self.peer_secret = Some(secret);
        Ok(secret)
    }

    /// The deployment this claim holder serves.
    pub(crate) fn deployment(&self) -> &str {
        &self.deployment
    }

    /// The deployment's peer secret if already issued or received, without generating a new one.
    pub(crate) fn current_peer_secret(&self) -> Option<storage::protocol::PeerSecret> {
        self.peer_secret
    }

    /// Adopts leader storage settings and peer secret when this member daemon promotes to leader,
    /// keeping the live Storage Server and claim running without restarting them.
    pub(crate) fn promote_to_leader(
        &mut self,
        peer_secret: Option<[u8; 32]>,
        settings: storage::Settings,
        remote_pages: bool,
        address: Option<std::net::IpAddr>,
    ) {
        if let Some(secret) = peer_secret {
            self.peer_secret = Some(storage::protocol::PeerSecret(secret));
        }
        self.remote_pages = remote_pages;
        self.address = address;
        if let Err(error) = self.configure(&self.deployment.clone(), settings) {
            tracing::warn!("updating storage settings during leader promotion failed: {error:#}");
        }
    }

    /// The deployment's default Storage Server settings in wire form, which the leader fills into
    /// any claim that states none so that every node's server starts with them.
    pub(crate) fn default_storage_settings(&self) -> proto::process::StorageSettings {
        (&self.settings).into()
    }

    /// The socket of the deployment's storage server on this node.
    fn socket(&self) -> anyhow::Result<PathBuf> {
        storage::socket(&self.runtime, &self.deployment).with_context(|| {
            format!(
                "finding the storage socket of deployment {}",
                self.deployment
            )
        })
    }

    /// Starts the deployment's storage server on this node with [`Self::settings`] when it has
    /// none yet, and returns its readiness record.
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be started: its socket is another process's, or it cannot
    /// be bound.
    fn serve(&mut self) -> anyhow::Result<storage::Readiness> {
        if let Some(storage) = &self.storage {
            return Ok(storage.record().clone());
        }
        let socket = self.socket()?;
        let mut prefix = service::logging::arguments();
        prefix.push(storage::SERVICE.to_owned());
        let program = storage_server::Program::running(prefix)
            .context("opening this daemon's image for the storage server's children")?;
        let storage =
            storage_server::Storage::serve(&socket, &self.node, self.settings.clone(), program)
                .with_context(|| format!("starting the storage server of {}", self.deployment))?;
        tracing::info!(
            deployment = %self.deployment,
            socket = %socket.display(),
            "the daemon serves the deployment's storage"
        );
        let record = storage.record().clone();
        self.storage = Some(storage);
        Ok(record)
    }

    /// Has the storage server of `deployment` serve with `settings` from now on, as the
    /// deployment states them anew: a server that serves takes every setting it reads when it
    /// acts at once; settings it takes only at its start are its settings after the daemon's
    /// next exec, which passes it on with them ([`Self::handoff`]); a server this node starts
    /// later starts with them.
    ///
    /// # Errors
    ///
    /// Fails when `deployment` is not this daemon's, or a serving server cannot take the
    /// settings.
    pub(crate) fn configure(
        &mut self,
        deployment: &str,
        settings: storage::Settings,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            deployment == self.deployment,
            "this node's daemon serves deployment {}, not {deployment}",
            self.deployment
        );
        self.settings = settings;
        let Some(storage) = &self.storage else {
            return Ok(());
        };
        if storage.restarts(&self.settings) {
            tracing::info!(
                deployment = %self.deployment,
                "the storage server takes its new settings across the daemon's next exec"
            );
            return Ok(());
        }
        let socket = self.socket()?;
        let mut operator = storage::Client::connect(&socket, storage::Role::Operator)
            .with_context(|| format!("connecting to the storage server at {}", socket.display()))?;
        operator
            .configure(self.settings.server.clone())
            .context("changing the storage server's settings")?;
        tracing::info!(deployment = %self.deployment, "the storage server serves with new settings");
        Ok(())
    }

    /// The spans the deployment's Storage Server on this node keeps in its rings that ended at
    /// or after `since` (`storage::protocol::Request::Spans`); none where no server serves.
    ///
    /// # Errors
    ///
    /// Fails when `deployment` is not this daemon's, or the server cannot be reached.
    pub(crate) fn spans(
        &mut self,
        deployment: &str,
        since: u64,
    ) -> anyhow::Result<Vec<service::span::Span>> {
        anyhow::ensure!(
            deployment == self.deployment,
            "this node's daemon serves deployment {}, not {deployment}",
            self.deployment
        );
        let spans = match &mut self.claim {
            Some((client, _)) => client.spans(since),
            None if self.storage.is_none() => return Ok(Vec::new()),
            None => self.head()?.spans(since),
        };
        spans.with_context(|| format!("reading the Storage Server's spans of {deployment}"))
    }

    /// A connection to the deployment's Storage Server on this node as a head of the deployment
    /// that claims nothing: what reads its spans before an epoch claimed the node.
    fn head(&self) -> anyhow::Result<storage::Client> {
        let socket = self.socket()?;
        let role = storage::Role::Head {
            deployment: self.deployment.clone(),
            epoch: 0,
            generation: 0,
            claim: None,
        };
        storage::Client::connect(&socket, role)
            .with_context(|| format!("connecting to the Storage Server at {}", socket.display()))
    }

    /// The TCP endpoint (`host:port`) other nodes reach this node's Storage Server at, starting
    /// the server with the deployment's settings when none serves and admitting the deployment's
    /// peer secret so remote peers (such as member nodes reporting to the leader's cluster
    /// directory when no engine runs on the leader) can connect; `None` when it accepts no
    /// other hosts.
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be started, claimed, or told the peer secret.
    pub(crate) fn endpoint(&mut self) -> anyhow::Result<Option<String>> {
        let record = self.serve()?;
        let tcp = self.tcp(&record);
        if tcp.is_empty() {
            return Ok(None);
        }
        let secret = self.peer_secret()?;
        if self.stated != Some(secret) {
            if self.claim.is_none() {
                let socket = self.socket()?;
                let mut client = storage::ClaimClient::connect(&socket, &self.deployment)
                    .with_context(|| {
                        format!("connecting to the storage server at {}", socket.display())
                    })?;
                client
                    .claim(storage::Claimant::Head, 0, Vec::new(), Vec::new())
                    .with_context(|| {
                        format!("claiming deployment {} on directory node", self.deployment)
                    })?;
                self.claim = Some((client, tcp.clone()));
                self.stated = None;
            }
            if let Some((client, _)) = &mut self.claim {
                client
                    .admit_peers(secret)
                    .with_context(|| format!("stating the peer secret of {}", self.deployment))?;
                self.stated = Some(secret);
            }
        }
        Ok(Some(tcp))
    }

    /// The TCP endpoint (`host:port`) other nodes reach this node's already-running Storage Server
    /// at, without starting one if none serves; `None` when none serves or it accepts no peers.
    pub(crate) fn current_endpoint(&self) -> Option<String> {
        let storage = self.storage.as_ref()?;
        let tcp = self.tcp(storage.record());
        (!tcp.is_empty()).then_some(tcp)
    }

    /// Has the other nodes reach this node's server at `address` from now on, as a leader that
    /// begins to lead several nodes: the server, passed on to this image with settings that have
    /// it accept other hosts, is reached there, the claim held states that endpoint to every
    /// engine that claims the node from now on, and the deployment's peer secret is admitted to
    /// the local Storage Server so newly joined hosts can connect immediately.
    pub(crate) fn reach(&mut self, address: std::net::IpAddr) {
        self.remote_pages = true;
        self.address = Some(address);
        let tcp = self
            .storage
            .as_ref()
            .map(|storage| self.tcp(storage.record()));
        if let (Some((_, endpoint)), Some(tcp)) = (&mut self.claim, tcp) {
            *endpoint = tcp;
        }
        if self.claim.is_some() {
            match self.peer_secret() {
                Ok(secret) if self.stated != Some(secret) => {
                    if let Some((client, _)) = &mut self.claim {
                        match client.admit_peers(secret) {
                            Ok(()) => self.stated = Some(secret),
                            Err(error) => tracing::warn!(
                                deployment = %self.deployment,
                                %error,
                                "failed to state peer secret while enabling remote peers"
                            ),
                        }
                    }
                }
                Ok(_) => {}
                Err(error) => tracing::warn!(
                    deployment = %self.deployment,
                    %error,
                    "failed to obtain peer secret while enabling remote peers"
                ),
            }
        }
    }

    /// The `host:port` other nodes reach the server of `record` at: this node's address, on the
    /// port it bound; empty when they reach it not.
    fn tcp(&self, record: &storage::Readiness) -> String {
        match (&record.endpoints.peer, self.address) {
            (Some(peer), Some(address)) if self.remote_pages => peer.with_host(address).to_string(),
            _ => String::new(),
        }
    }

    /// Claims the deployment for `claim`'s epoch at its Storage Server on this node as
    /// `claimant`, starting the server when the node has none; a claimant that claimed the same
    /// scopes and retires nothing keeps the claim held. Either way the epoch's weights an
    /// offload left in host storage return to their GPUs first.
    ///
    /// # Errors
    ///
    /// Fails when the claim names another deployment than this daemon's, the server cannot be
    /// started or reached, or it refuses the claim because another head of the deployment
    /// holds it.
    pub(crate) fn claim(
        &mut self,
        claimant: storage::Claimant,
        claim: &Claim,
    ) -> anyhow::Result<Claimed> {
        anyhow::ensure!(
            claim.deployment == self.deployment,
            "this node's daemon serves deployment {}, not {}",
            self.deployment,
            claim.deployment
        );
        let socket = self.socket()?;
        let scopes: Vec<storage::Scope> = claim
            .scopes
            .iter()
            .map(|scope| storage::Scope {
                deployment: claim.deployment.clone(),
                group: scope.group.clone(),
                rank: scope.rank,
            })
            .collect();

        if self.claim.is_none() {
            if let Some(stated) = &claim.storage {
                self.settings = storage::Settings::try_from(stated)
                    .map_err(anyhow::Error::msg)
                    .context("reading the claim's Storage Server settings")?;
            }
            let record = self.serve()?;
            let client =
                storage::ClaimClient::connect(&socket, &claim.deployment).with_context(|| {
                    format!("connecting to the storage server at {}", socket.display())
                })?;
            self.claim = Some((client, self.tcp(&record)));
            self.stated = None;
        }
        if !claim.peer_secret.is_empty() {
            let secret: [u8; 32] = claim.peer_secret.as_slice().try_into().map_err(|_| {
                anyhow::anyhow!(
                    "the claim states a peer secret of {} bytes, not 32",
                    claim.peer_secret.len()
                )
            })?;
            self.peer_secret = Some(storage::protocol::PeerSecret(secret));
        }
        let Some((client, tcp)) = &mut self.claim else {
            anyhow::bail!("the deployment's claim is held once it is made");
        };

        let token = client
            .claim(claimant, claim.epoch, scopes, claim.retire.clone())
            .with_context(|| format!("claiming deployment {}", claim.deployment))?;
        // The server admits the deployment's other hosts by the secret the leader issued, which
        // the claim's connection states once it holds the claim.
        if let Some(secret) = self.peer_secret
            && self.stated != Some(secret)
        {
            client
                .admit_peers(secret)
                .with_context(|| format!("stating the peer secret of {}", claim.deployment))?;
            self.stated = Some(secret);
        }
        // The scopes of the replicas another epoch serves now end in this one.
        if !claim.release.is_empty() {
            let released = claim
                .release
                .iter()
                .map(|scope| storage::Scope {
                    deployment: claim.deployment.clone(),
                    group: scope.group.clone(),
                    rank: scope.rank,
                })
                .collect();
            client
                .unclaim(claim.epoch, released)
                .with_context(|| format!("ending scopes of epoch {}", claim.epoch))?;
        }
        restore(client, claim.epoch)?;
        tracing::info!(
            deployment = %claim.deployment,
            epoch = claim.epoch,
            ?claimant,
            scopes = claim.scopes.len(),
            retired = ?claim.retire,
            "claimed the deployment's storage for an epoch"
        );

        Ok(Claimed {
            socket: socket.to_string_lossy().into_owned(),
            claim: token.0.to_vec(),
            tcp: tcp.clone(),
        })
    }

    /// The version of the storage protocol the claim's connection agreed on at its hello, once
    /// an engine claimed the node: the daemon's next image goes on with the connection in it.
    pub(crate) fn version(&self) -> Option<u32> {
        self.claim.as_ref().map(|(client, _)| client.version())
    }

    /// The claim this node holds of `deployment`.
    fn held(&mut self, deployment: &str) -> anyhow::Result<&mut storage::ClaimClient> {
        self.claim
            .as_mut()
            .filter(|_| deployment == self.deployment)
            .map(|(client, _)| client)
            .with_context(|| format!("this node holds no claim of deployment {deployment}"))
    }

    /// Publishes committed epochs through this node's deployment claim.
    pub(crate) fn publish_epochs(
        &mut self,
        deployment: &str,
        epochs: &[u64],
    ) -> anyhow::Result<()> {
        self.held(deployment)?.publish(epochs.to_vec())?;
        Ok(())
    }

    /// Has this node's Storage Server keep the weights alone of `epochs` of
    /// `deployment` (`Request::KeepWeights`), over the claim this daemon
    /// holds, and with `to_host` move them to host storage
    /// (`Request::Offload`). Returns how many storages it released, the
    /// bytes it moved, and why it kept the weights on the GPUs when the
    /// server refused or failed the move: the weights then stay where they
    /// are, as a previous epoch kept as its weights keeps them.
    ///
    /// # Errors
    ///
    /// Fails when this daemon holds no claim of the deployment, or the
    /// server cannot be reached or refuses to keep the weights alone.
    pub(crate) fn keep_weights(
        &mut self,
        deployment: &str,
        epochs: &[u64],
        to_host: bool,
        cache_keys: &[Vec<u8>],
    ) -> anyhow::Result<WeightsKept> {
        let client = self.held(deployment)?;
        let cache_keys = cache_keys
            .iter()
            .map(|key| {
                key.as_slice()
                    .try_into()
                    .map(storage::Key)
                    .map_err(|_| anyhow::anyhow!("a retained cache key has 32 bytes"))
            })
            .collect::<anyhow::Result<_>>()?;
        let released = client
            .keep_weights(epochs.to_vec(), cache_keys)
            .with_context(|| {
                format!("retaining weights and rollback cache of epochs {epochs:?}")
            })?;
        tracing::info!(
            deployment,
            ?epochs,
            released,
            "epochs keep their weights alone"
        );

        let mut kept = WeightsKept {
            released,
            ..WeightsKept::default()
        };
        if !to_host {
            return Ok(kept);
        }
        for &epoch in epochs {
            match client.offload(epoch) {
                Ok((storages, bytes)) => {
                    kept.moved_bytes += bytes;
                    tracing::info!(
                        deployment,
                        epoch,
                        storages,
                        bytes,
                        "an epoch's weights moved to host storage"
                    );
                }
                // The refusal is the response's: the update records it in its status
                // (`host_refused`), and the epoch's weights stay where they are.
                Err(error) => {
                    tracing::warn!(deployment, epoch, %error, "an epoch's weights stay on the GPUs");
                    kept.refused = format!("epoch {epoch}: {error}");
                    break;
                }
            }
        }
        Ok(kept)
    }

    /// Halves, or restores when not `halve`, the byte budgets of the links
    /// `deployment`'s tasks use at this node's Transfer Server, over the
    /// claim this daemon holds: a halving takes every link a task of the
    /// deployment copies over now, a restoration every link a halving
    /// reduced (`Request::Throttle` with no links).
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be reached or runs no Transfer Server.
    pub(crate) fn throttle(&mut self, deployment: &str, halve: bool) -> anyhow::Result<()> {
        // A node that holds no claim of the deployment runs none of its
        // tasks: no epoch of it has claimed the node yet.
        let Some((client, _)) = self
            .claim
            .as_mut()
            .filter(|_| deployment == self.deployment)
        else {
            tracing::debug!(
                deployment,
                "no claim of the deployment: nothing to throttle"
            );
            return Ok(());
        };
        let throttle = if halve {
            storage::protocol::Throttle::Halve
        } else {
            storage::protocol::Throttle::Restore
        };
        client
            .throttle(throttle)
            .with_context(|| format!("throttling the tasks of deployment {deployment}"))?;
        tracing::info!(
            deployment,
            ?throttle,
            "changed the budgets of the tasks' links"
        );
        Ok(())
    }

    /// The epochs currently retaining device storage on this node's Storage Server, used to verify
    /// reconstructed GPU retention when adopting from an older daemon image. Returns an empty set
    /// when no Storage Server is running, and `None` when the server cannot be queried.
    pub(crate) fn retained_device_epochs(&mut self) -> Option<std::collections::BTreeSet<u64>> {
        if self.storage.is_none() {
            return Some(std::collections::BTreeSet::new());
        }
        let socket = match self.socket() {
            Ok(socket) => socket,
            Err(error) => {
                tracing::warn!(%error, "could not locate Storage Server socket while reconstructing GPU retention");
                return None;
            }
        };
        let mut operator = match storage::Client::connect(&socket, storage::Role::Operator) {
            Ok(client) => client,
            Err(error) => {
                tracing::warn!(%error, "could not connect to Storage Server while reconstructing GPU retention");
                return None;
            }
        };
        match operator.list() {
            Ok(listing) => Some(
                listing
                    .device_bytes
                    .into_iter()
                    .filter(|entry| entry.scope.deployment == self.deployment)
                    .map(|entry| entry.epoch)
                    .collect(),
            ),
            Err(error) => {
                tracing::warn!(%error, "could not list Storage Server while reconstructing GPU retention");
                None
            }
        }
    }

    /// The quotas this node's Storage Server keeps for `deployment`, one
    /// per GPU of the node it uses, what the host admits of new host
    /// storage, and what the deployment's tasks copied on the host by
    /// priority, read over the claim this daemon holds. A freshly joined
    /// node that has never launched an engine of `deployment` holds no claim
    /// yet and reports empty usage instead of failing cluster-wide queries.
    ///
    /// # Errors
    ///
    /// Fails when `deployment` is not this daemon's, or when a held claim's
    /// server cannot be reached.
    pub(crate) fn usage(&mut self, deployment: &str) -> anyhow::Result<storage::protocol::Usage> {
        anyhow::ensure!(
            deployment == self.deployment,
            "this node's daemon serves deployment {}, not {deployment}",
            self.deployment
        );
        let Some((client, _)) = self.claim.as_mut() else {
            return Ok(storage::protocol::Usage {
                quotas: Vec::new(),
                host: storage::protocol::HostStorage::default(),
                tasks: Vec::new(),
            });
        };
        client
            .usage()
            .with_context(|| format!("reading the quotas of deployment {deployment}"))
    }

    /// Passes the storage server and the claim on across the daemon's exec
    /// ([`ClaimHolder::adopt`]): their state, and the descriptors in the second value, the
    /// claiming connection's first. The server passes itself on once nothing is in flight, with
    /// [`Self::settings`]. This daemon holds neither afterwards.
    ///
    /// # Errors
    ///
    /// Fails when the claiming connection has unread messages, or the server cannot pass
    /// itself on.
    pub(crate) fn handoff(&mut self) -> anyhow::Result<(Handoff, Vec<OwnedFd>)> {
        let mut descriptors = Vec::new();
        let claim = match self.claim.take() {
            Some((client, tcp)) => {
                let (claim, descriptor) = client.handoff()?;
                descriptors.push(descriptor);
                Some((claim, tcp))
            }
            None => None,
        };
        let storage = match self.storage.take() {
            Some(storage) => {
                let handoff = storage.freeze(Some(self.settings.clone()))?;
                let count = handoff.descriptors.len();
                descriptors.extend(handoff.descriptors);
                Some((handoff.state, count))
            }
            None => None,
        };
        let handoff = Handoff {
            runtime: self.runtime.clone(),
            deployment: self.deployment.clone(),
            remote_pages: self.remote_pages,
            settings: self.settings.clone(),
            claim,
            storage,
            peer_secret: self.peer_secret,
            stated: self.stated,
        };
        Ok((handoff, descriptors))
    }

    /// The storage server's state `handoff` carries, once the node started one.
    pub(crate) fn storage_state(handoff: &Handoff) -> Option<&[u8]> {
        handoff.storage.as_ref().map(|(state, _)| state.as_slice())
    }

    /// Goes on with the storage server and the claim the daemon's previous image passed on,
    /// with their descriptors; `node` is this node's name in the deployment and `address` the
    /// address the other nodes reach it at.
    ///
    /// # Errors
    ///
    /// Fails when the descriptors are not the handoff's, this build does not read the server's
    /// state, or the claim's connection cannot be resumed.
    pub(crate) fn adopt(
        node: String,
        address: Option<std::net::IpAddr>,
        handoff: Handoff,
        descriptors: Vec<OwnedFd>,
    ) -> anyhow::Result<Self> {
        let mut descriptors = descriptors.into_iter();
        let mut holder = Self::new(
            handoff.runtime,
            handoff.deployment,
            node,
            handoff.remote_pages,
            address,
            handoff.settings,
        );
        let claim = match handoff.claim {
            Some((claim, tcp)) => {
                let descriptor = descriptors
                    .next()
                    .context("the claim's handoff lacks its connection")?;
                Some((storage::ClaimClient::resume(claim, descriptor)?, tcp))
            }
            None => None,
        };
        if let Some((state, count)) = handoff.storage {
            let handoff = storage_server::Handoff {
                state,
                descriptors: descriptors.by_ref().take(count).collect(),
            };
            anyhow::ensure!(
                handoff.descriptors.len() == count,
                "the storage server's handoff lacks descriptors"
            );
            let mut prefix = service::logging::arguments();
            prefix.push(storage::SERVICE.to_owned());
            let program = storage_server::Program::running(prefix)
                .context("opening this daemon's image for the storage server's children")?;
            holder.storage = Some(storage_server::Storage::resume(
                handoff,
                &holder.node,
                program,
            )?);
        }
        holder.claim = claim;
        holder.peer_secret = handoff.peer_secret;
        holder.stated = handoff.stated;
        Ok(holder)
    }
}

/// Returns `epoch`'s weights that an offload left in host storage to the
/// GPUs they left (`Request::Restore`), which responds at once when there
/// are none.
fn restore(client: &mut storage::ClaimClient, epoch: u64) -> anyhow::Result<()> {
    use anyhow::Context as _;

    let (storages, bytes) = client
        .restore(epoch)
        .with_context(|| format!("returning the weights of epoch {epoch} to its GPUs"))?;
    if storages > 0 {
        tracing::info!(
            deployment = client.deployment(),
            epoch,
            storages,
            bytes,
            "an epoch's weights returned from host storage"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use storage_server::transfer::calibration::{Calibration, Cost, FORMAT, LinkCost, Method};

    #[test]
    fn usage_returns_empty_for_unclaimed_deployment_and_refuses_other_deployment() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = service::RuntimeDirectory::within(dir.path()).unwrap();
        let mut holder = ClaimHolder::new(
            runtime,
            "dep".to_owned(),
            "member".to_owned(),
            true,
            None,
            storage::Settings::default(),
        );
        let usage = holder.usage("dep").unwrap();
        assert!(usage.quotas.is_empty());
        assert!(usage.tasks.is_empty());
        assert!(holder.usage("other").is_err());
    }

    #[test]
    fn endpoint_states_peer_secret_for_directory_node_without_local_engines() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = service::RuntimeDirectory::within(dir.path()).unwrap();
        let mut settings = storage::Settings::default();
        settings.server.tcp = Some("127.0.0.1:0".parse().unwrap());
        // The server reads the calibration its settings name, a current record of a host
        // calibrated without its GPUs (host storage's link to itself alone) in this test's own
        // directory: it never reads or measures the user's own record, and never runs the
        // calibration step. The test copies nothing, so the cost is any the record accepts.
        let calibration = dir.path().join("transfer-calibration.json");
        Calibration {
            format: FORMAT,
            method: Method {
                chunk_us: settings.server.transfer_chunk_us,
                sample_bytes: 1 << 20,
                samples: 1,
            },
            gpus: Vec::new(),
            links: vec![LinkCost {
                link: storage::protocol::Link {
                    source: storage::protocol::LinkEnd::Host,
                    destination: storage::protocol::LinkEnd::Host,
                },
                cost: Cost {
                    bytes_per_second: 1 << 30,
                    overhead_ns: 1,
                },
            }],
            ends: Vec::new(),
            remote: Vec::new(),
        }
        .write(&calibration)
        .unwrap();
        settings.server.transfer_calibration = Some(calibration);
        let mut holder = ClaimHolder::new(
            runtime,
            "dep-dir".to_owned(),
            "leader".to_owned(),
            true,
            Some([127, 0, 0, 1].into()),
            settings,
        );
        let endpoint = holder.endpoint().unwrap().expect("peer TCP endpoint");
        assert!(endpoint.starts_with("127.0.0.1:"), "{endpoint}");
        let secret = holder.current_peer_secret().expect("peer secret issued");
        assert_eq!(holder.stated, Some(secret));
        assert!(holder.claim.is_some());
    }
}
