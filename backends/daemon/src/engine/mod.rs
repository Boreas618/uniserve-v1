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
}

impl ProcessSocket {
    /// The process socket at `endpoint` of the daemon serving `deployment`.
    pub(crate) fn new(endpoint: service::Endpoint, deployment: String) -> Self {
        Self {
            endpoint,
            deployment,
        }
    }

    /// Connects to the daemon's process socket as a client of it, and returns the connection and
    /// the deployment's nodes the daemon's welcome states. The daemon's service responds to every
    /// request on it, so each read of a response ends with the response or with the connection's
    /// end.
    fn connect(&self) -> anyhow::Result<(Connection, Vec<process::Node>)> {
        let mut control = Connection::connect(&self.endpoint)
            .with_context(|| format!("connecting to the daemon at {}", self.endpoint))?;
        let window = engine_window();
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

/// The window of the previous image while this daemon may execute it again ([`Within`]).
static PREVIOUS_WINDOW: std::sync::Mutex<Option<::service::Versions>> = std::sync::Mutex::new(None);

/// The window of the engine interface this daemon speaks on every connection it greets or is
/// greeted on: its image's (`proto::ENGINE_INTERFACE`), narrowed to the window of the image it
/// may hand its connections back to while it holds one ([`Within`]).
///
/// A daemon executed for a change holds the image that executed it until the change converged,
/// and executes it again with every connection should the change not converge. That image goes
/// on only with connections that speak versions it speaks, so a connection greeted in the
/// meantime agrees on a version both images speak, and the connections agreed earlier speak one
/// already. Once the change converged the daemon speaks its image's whole window again; what a
/// connection agreed on stays its version until it closes.
pub(crate) fn engine_window() -> ::service::Versions {
    let previous = *::service::lock(&PREVIOUS_WINDOW);
    previous
        .and_then(|previous| proto::ENGINE_INTERFACE.intersect(previous))
        .unwrap_or(proto::ENGINE_INTERFACE)
}

/// This daemon speaking the engine interface within the window of an image it may hand its
/// connections back to ([`engine_window`]), from [`Within::window`] until it is dropped.
#[derive(Debug)]
pub(crate) struct Within(());

impl Within {
    /// Narrows what this daemon speaks to the versions `previous` holds too. A handoff is taken
    /// only when the two windows share a version, so the narrowed window holds one.
    pub(crate) fn window(previous: ::service::Versions) -> Self {
        *::service::lock(&PREVIOUS_WINDOW) = Some(previous);
        Self(())
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        *::service::lock(&PREVIOUS_WINDOW) = None;
    }
}
