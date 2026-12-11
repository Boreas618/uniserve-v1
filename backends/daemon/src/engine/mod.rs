//! The leader's view of its processes: starting a main process (`control`), the
//! client of the request interface it serves (`client`), the launch file it reads (`launch`),
//! and the hold every request passes, which waits while no engine is ready
//! (`hold`).

pub mod client;
pub mod control;
pub mod hold;
pub(crate) mod launch;
mod operations;
mod protocol;

use std::sync::{Arc, Mutex};

use anyhow::Context as _;
use proto::process::{self, downstream, hello, reply, request, upstream};
use service::Connection;

/// The worker group a daemon supervises an engine process under.
pub(crate) const ENGINE_GROUP: &str = "engine";

/// The daemon's process socket as the deployment's head reaches it, as a client that is no link
/// of an engine: what engine control asks for every start, reservation and node operation, and
/// what an engine's client asks to stop the engine's process when its request link fails
/// ([`ProcessSocket::stop`]).
#[derive(Debug, Clone)]
pub struct ProcessSocket {
    /// The daemon's process socket.
    endpoint: service::Endpoint,
    /// The deployment whose head the connections speak for.
    deployment: String,
    /// Instance-scoped engine-interface version window spoken by this daemon.
    window: VersionWindow,
}

impl ProcessSocket {
    /// The process socket at `endpoint` of the daemon serving `deployment`.
    pub(crate) fn new(endpoint: service::Endpoint, deployment: String) -> Self {
        Self {
            endpoint,
            deployment,
            window: VersionWindow::new(),
        }
    }

    /// Binds this socket handle to the owning daemon's instance-scoped [`VersionWindow`].
    #[must_use]
    pub(crate) fn with_window(mut self, window: VersionWindow) -> Self {
        self.window = window;
        self
    }

    /// Connects to the daemon's process socket as a client of it, and returns the connection and
    /// the deployment's nodes the daemon's welcome states. The daemon's service responds to every
    /// request on it, so each read of a response ends with the response or with the connection's
    /// end.
    fn connect(&self) -> anyhow::Result<(Connection, Vec<process::Node>)> {
        let mut control = Connection::connect(&self.endpoint)
            .with_context(|| format!("connecting to the daemon at {}", self.endpoint))?;
        let window = self.window.current();
        control.deliver(&process::Hello {
            oldest: window.oldest(),
            newest: window.newest(),
            build: proto::BUILD.to_owned(),
            peer: Some(hello::Peer::Engine(process::Engine {
                deployment: self.deployment.clone(),
                // This connection asks the daemon's supervisor to start and stop processes; it is
                // not one itself, so it states no engine number and no interface, and no command is
                // addressed to it.
                engine: 0,
                interface: 0,
            })),
        })?;
        let welcome: process::Welcome = control
            .recv_next()
            .context("the daemon closed the control connection before its welcome")?;
        if let Some(refusal) = welcome.refusal {
            return Err(
                anyhow::Error::new(refusal).context("the daemon refused the control connection")
            );
        }

        Ok((control, welcome.nodes))
    }

    /// Has the daemon stop launch `generation` of worker group `group` (an engine process is
    /// the launch of its number in [`ENGINE_GROUP`]) on whichever node runs it, and returns once
    /// the daemon reports it stopped.
    ///
    /// The report is the supervision's: a node responds to a stop once it signalled every
    /// process of the launch and reaped it through its pidfd, and at once when it supervises none
    /// of the launch any more, every one having exited and been reaped already; the leader
    /// responds once every node did. Stopping a launch that ended is therefore harmless, and
    /// what returns is the proof that the launch's processes run no more.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, closes the connection before it responds, or
    /// responds with an error: the launch's end is then not proven.
    pub(crate) fn stop(&self, group: &str, generation: u64) -> anyhow::Result<()> {
        let (mut connection, _) = self.connect()?;
        connection.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 1,
                kind: Some(request::Kind::Stop(process::Stop {
                    group: group.to_owned(),
                    generation: Some(generation),
                })),
            })),
        })?;
        let reply = await_reply(&mut connection, 1)
            .with_context(|| format!("awaiting the stop of {group} launch {generation}"))?;
        anyhow::ensure!(
            reply.error.is_empty(),
            "the daemon did not stop {group} launch {generation}: {}",
            reply.error
        );
        anyhow::ensure!(
            matches!(reply.kind, Some(reply::Kind::Stopped(_))),
            "the daemon responded to the stop of {group} launch {generation} with no stop"
        );
        Ok(())
    }

    /// Queries live GPU inventory, registration holders, and NVML hardware recovery actions from
    /// `hosts` (or every joined node returned in `Welcome::nodes` when `hosts` is `None`).
    ///
    /// Nodes that return an error reply are logged and omitted so healthy remaining nodes can
    /// still serve failover placement.
    pub(crate) fn query_gpus(
        &self,
        hosts: Option<&[String]>,
    ) -> anyhow::Result<Vec<process::GpusReport>> {
        let (mut connection, nodes) = self.connect()?;
        let targets: Vec<String> = match hosts {
            Some(hosts) => hosts.to_vec(),
            None => nodes.into_iter().map(|node| node.host).collect(),
        };
        let mut reports = Vec::with_capacity(targets.len());
        for (index, host) in targets.into_iter().enumerate() {
            let id = u64::try_from(index + 1).unwrap_or(u64::MAX);
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id,
                    kind: Some(request::Kind::Gpus(process::GpusQuery {
                        host: host.clone(),
                    })),
                })),
            })?;
            let reply = await_reply(&mut connection, id)
                .with_context(|| format!("awaiting GPU inventory of host {host}"))?;
            if !reply.error.is_empty() {
                tracing::warn!(host = %host, error = %reply.error, "GPU inventory query failed");
                continue;
            }
            if let Some(reply::Kind::Gpus(report)) = reply.kind {
                reports.push(report);
            }
        }
        Ok(reports)
    }
}

/// Reads the reply `id` on a control connection. The daemon's service responds to every request on
/// it, so the read ends with the reply or with the connection's end.
fn await_reply(control: &mut Connection, id: u64) -> anyhow::Result<process::Reply> {
    loop {
        let message: process::Downstream = control.recv_next()?;
        if let Some(downstream::Kind::Reply(reply)) = message.kind
            && reply.id == id
        {
            return Ok(reply);
        }
    }
}

/// Active narrowed engine-interface windows owned by a single [`VersionWindow`] instance.
#[derive(Debug, Default)]
struct VersionWindowState {
    next_id: u64,
    narrowed: Vec<(u64, ::service::Versions)>,
}

/// Instance-scoped engine-interface version window shared across one daemon's listeners, dialers,
/// and active rollback-capable `exec` guards ([`Within`]).
///
/// Storing the active rollback window per daemon instance instead of a process-global static
/// keeps multiple daemons in one process isolated and ensures dropping one [`Within`] guard
/// removes only its own narrowing constraint.
#[derive(Clone, Debug, Default)]
pub(crate) struct VersionWindow(Arc<Mutex<VersionWindowState>>);

impl VersionWindow {
    /// Creates an unconstrained version window speaking this build's full `ENGINE_INTERFACE`.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The engine-interface window this daemon currently speaks: `proto::ENGINE_INTERFACE`
    /// intersected with every active rollback target window held by this instance.
    pub(crate) fn current(&self) -> ::service::Versions {
        let state = ::service::lock(&self.0);
        state
            .narrowed
            .iter()
            .fold(proto::ENGINE_INTERFACE, |window, &(_, previous)| {
                window.intersect(previous).unwrap_or(window)
            })
    }

    /// Narrows what this daemon speaks to versions also spoken by `previous` until the returned
    /// [`Within`] guard drops.
    pub(crate) fn narrow(&self, previous: ::service::Versions) -> Within {
        let mut state = ::service::lock(&self.0);
        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1);
        state.narrowed.push((id, previous));
        Within {
            window: self.clone(),
            id,
        }
    }
}

/// RAII guard narrowing a [`VersionWindow`] to the versions of a previous image this daemon may
/// still roll back to, releasing only its own entry on [`Drop`].
#[derive(Debug)]
pub(crate) struct Within {
    window: VersionWindow,
    id: u64,
}

impl Drop for Within {
    fn drop(&mut self) {
        let mut state = ::service::lock(&self.window.0);
        state.narrowed.retain(|&(id, _)| id != self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_windows_are_isolated_per_instance_and_stack_cleanly() {
        let a = VersionWindow::new();
        let b = VersionWindow::new();
        assert_eq!(a.current(), proto::ENGINE_INTERFACE);
        assert_eq!(b.current(), proto::ENGINE_INTERFACE);

        let low = proto::ENGINE_INTERFACE.oldest();
        let high = proto::ENGINE_INTERFACE.newest();
        assert!(
            high > low,
            "ENGINE_INTERFACE must span at least two versions"
        );

        let single = ::service::Versions::one(low);
        let guard_a = a.narrow(single);
        assert_eq!(a.current(), single);
        assert_eq!(b.current(), proto::ENGINE_INTERFACE);

        // Stacking a second guard on `a` keeps the narrowed window active even if the earlier
        // guard drops first, and restores the full window once the last guard drops.
        let guard_a2 = a.narrow(single);
        assert_eq!(a.current(), single);
        drop(guard_a);
        assert_eq!(a.current(), single);
        drop(guard_a2);
        assert_eq!(a.current(), ::service::Versions::new(low, high));
    }
}
