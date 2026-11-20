//! Readiness reporting (`--ready-fd`) and instance-directory management for the daemon process.

use anyhow::{Context as _, Result};
use tracing::{info, warn};

/// What a daemon reports of itself ([`service::Readiness`]): to the descriptor its caller passed
/// (`--ready-fd`), once its listeners are bound and once it serves.
pub(crate) struct Ready {
    /// The caller's descriptor, until the daemon serves.
    fd: Option<service::ReadyFd>,
    instance: std::path::PathBuf,
    endpoints: service::Endpoints,
}

impl Ready {
    /// The reports of a daemon whose instance directory is `instance`, to `fd` when its caller
    /// passed one.
    pub(crate) fn new(fd: Option<service::ReadyFd>, instance: &std::path::Path) -> Self {
        Self {
            fd,
            instance: instance.to_owned(),
            endpoints: service::Endpoints::default(),
        }
    }

    /// Sets the client, admin, and optional join endpoints reported by the daemon.
    pub(crate) fn set_endpoints(
        &mut self,
        client: Option<service::Endpoint>,
        admin: Option<service::Endpoint>,
        join: Option<service::Endpoint>,
    ) {
        self.endpoints.client = client;
        self.endpoints.admin = admin;
        self.endpoints.join = join;
    }

    /// Sets the join listener endpoint reported by the leader daemon.
    pub(crate) fn set_join_endpoint(&mut self, join: service::Endpoint) {
        self.endpoints.join = Some(join);
    }

    /// The record of `state`.
    pub(crate) fn record(&self, state: service::State) -> service::Readiness {
        service::Readiness::of_process(
            state,
            Some(self.instance.clone()),
            self.endpoints.clone(),
            (),
        )
    }

    /// Reports `state`; the descriptor closes once the daemon serves.
    pub(crate) fn report(&mut self, state: service::State) {
        let record = self.record(state);
        info!(
            state = ?state,
            endpoints = ?record.endpoints,
            instance = %self.instance.display(),
            "readiness"
        );
        if let Some(fd) = &mut self.fd
            && let Err(error) = fd.report(&record)
        {
            warn!(%error, "the caller did not take the readiness record");
        }
        if state == service::State::Serving {
            self.fd = None;
        }
    }

    /// Adds the endpoints of the storage server of `deployment` on this node, as the server
    /// published them, once the node started it.
    pub(crate) fn add_storage(&mut self, deployment: &str) {
        let running = service::RuntimeDirectory::of_user()
            .and_then(|runtime| storage::socket(&runtime, deployment))
            .and_then(|socket| service::host::running::<storage::Settings>(&socket));
        match running {
            Ok(Some(record)) => {
                self.endpoints.storage = record.endpoints.storage;
                self.endpoints.peer = record.endpoints.peer;
            }
            Ok(None) => {}
            Err(error) => warn!(%error, "the deployment's storage server's record is unreadable"),
        }
    }
}

/// The instance directory of a daemon of this process, in the user's runtime directory.
pub(crate) fn create_instance() -> Result<service::Instance> {
    let runtime =
        service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
    service::Instance::create(&runtime, "daemon")
        .context("creating the daemon's instance directory")
}
