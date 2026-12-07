//! The leader node's carrier of its engines' outbound connection asks.
//!
//! Every engine's packages dial through the leader daemon: an engine sends each ask on its process
//! link (`Report::dial`, `send`, `receive`, `hangup`), the leader's service hands it here
//! ([`EgressLink`]), and this node carries it out over its connections ([`ConnectionManager`]),
//! admitting a dial only to an address of the live `server_config.egress`, and answers on the
//! engine's link with the command of the ask's number. Each ask runs as a task of its own, so a
//! dial that waits for its peer holds no other engine's ask back; an engine's asks of one package
//! call follow one another, since the call waits for each answer. The listeners packages hold
//! ([`Inbound`]) are this node's too: a report of no kind states that the engine's process link
//! closed, and releases what the engine held.

use std::sync::Arc;
use std::time::Duration;

use proto::process::{
    Accepted, Command, Dialed, HungUp, Listened, Received, Report, Sent, Unlistened, command,
    report,
};
use tokio_util::sync::CancellationToken;

use crate::connections::ConnectionManager;
use crate::connections::inbound::Inbound;
use crate::leader::Leader;
use crate::supervision::EgressLink;

/// Carries out every ask of `link` until the leader's service ends it: dials under `token`, the
/// deployment's, whose cancellation ends the dialed connections' readers.
pub(crate) fn serve(
    link: EgressLink,
    connections: Arc<ConnectionManager>,
    leader: Arc<Leader>,
    token: CancellationToken,
) {
    let runtime = tokio::runtime::Handle::current();
    let EgressLink { asks, answers } = link;
    let inbound = Arc::new(Inbound::new());
    let spawned = std::thread::Builder::new()
        .name("egress".into())
        .spawn(move || {
            // The service drops its end when it stops: the thread ends with it.
            while let Ok((engine, ask)) = asks.recv() {
                if ask.kind.is_none() {
                    inbound.release(&connections, engine);
                    continue;
                }
                let inbound = Arc::clone(&inbound);
                let connections = Arc::clone(&connections);
                let leader = Arc::clone(&leader);
                let answers = answers.clone();
                let token = token.clone();
                runtime.spawn(async move {
                    let asking = Asking {
                        connections: &connections,
                        inbound: &inbound,
                        engine,
                    };
                    let Some(answer) = carry(&asking, &leader, ask, token).await else {
                        return;
                    };
                    let command = Command { kind: Some(answer) };
                    if answers.send((engine, command)).is_err() {
                        tracing::debug!(engine, "the service stopped before an egress answer");
                    }
                });
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "the engines' outbound connections are not carried");
    }
}

/// Where an ask of `engine` is carried out: the node's connections and its packages' listeners.
struct Asking<'a> {
    connections: &'a Arc<ConnectionManager>,
    inbound: &'a Inbound,
    engine: u64,
}

/// Carries out one ask and makes its answer; `None` for a report that is no ask.
async fn carry(
    asking: &Asking<'_>,
    leader: &Leader,
    ask: Report,
    token: CancellationToken,
) -> Option<command::Kind> {
    let Asking {
        connections,
        inbound,
        engine,
    } = *asking;
    let error = |result: Result<(), String>| result.err().unwrap_or_default();
    Some(match ask.kind? {
        report::Kind::Dial(dial) => {
            // The allowlist is read at each dial: a revision that changes it governs the next.
            let egress = leader.server_config().egress;
            let timeout = Duration::from_millis(dial.timeout_ms);
            let dialed = connections
                .dial(&dial.address, &egress, timeout, token)
                .await;
            if let Err(refused) = &dialed {
                tracing::info!(address = %dial.address, %refused, "a package's dial failed");
            }
            command::Kind::Dialed(Dialed {
                id: dial.id,
                connection: dialed.as_ref().copied().unwrap_or_default(),
                error: dialed.err().unwrap_or_default(),
            })
        }
        report::Kind::Send(send) => command::Kind::Sent(Sent {
            id: send.id,
            error: error(connections.send(send.connection, send.bytes)),
        }),
        report::Kind::Receive(receive) => {
            let max_bytes = usize::try_from(receive.max_bytes).unwrap_or(usize::MAX);
            let received = connections.receive(receive.connection, max_bytes);
            command::Kind::Received(Received {
                id: receive.id,
                bytes: received.as_ref().cloned().unwrap_or_default(),
                error: received.err().unwrap_or_default(),
            })
        }
        report::Kind::Hangup(hangup) => command::Kind::HungUp(HungUp {
            id: hangup.id,
            error: error(connections.hangup(hangup.connection)),
        }),
        report::Kind::Listen(listen) => {
            let listened = inbound.listen(engine, &listen.address);
            if let Err(refused) = &listened {
                tracing::info!(address = %listen.address, %refused, "a package's listen failed");
            }
            command::Kind::Listened(Listened {
                id: listen.id,
                listener: listened.as_ref().copied().unwrap_or_default(),
                error: listened.err().unwrap_or_default(),
            })
        }
        report::Kind::Accept(accept) => {
            let accepted = inbound.accept(connections, engine, accept.listener, token);
            command::Kind::Accepted(Accepted {
                id: accept.id,
                connection: accepted
                    .as_ref()
                    .ok()
                    .copied()
                    .flatten()
                    .unwrap_or_default(),
                error: accepted.err().unwrap_or_default(),
            })
        }
        report::Kind::Unlisten(unlisten) => command::Kind::Unlistened(Unlistened {
            id: unlisten.id,
            error: error(inbound.unlisten(engine, unlisten.listener)),
        }),
        _ => return None,
    })
}
