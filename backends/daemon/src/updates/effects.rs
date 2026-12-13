//! How the daemon carries out the effects [`core::Updater`] asks for, and how each one's end
//! becomes the machine's input.
//!
//! Every effect on the deployment is a value only the machine constructs (`core::Spawn`,
//! `core::Stop`, `core::Claim`, ...), and every report of how one ended is made by consuming that
//! value (`stop.exited(now)`, `claim.refused(reason, now)`, ...). An effect that needs a node's
//! reply is sent without waiting: the request goes to the leader's service, the effect waits here
//! beside the request's id with a deadline ([`Awaiting`]), and the reply, or the deadline passing,
//! is turned into the effect's end ([`answer`]). Nothing here waits for a node, so no node holds
//! the updater's lock; a node that does not reply in time leaves the effect's end unknown, which
//! the machine never takes as done.

use std::time::{Duration, Instant};

use hlse_core::updater as core;
use proto::process;

use crate::supervision::processes::{Processes, Unstarted};

/// How long a node has to reply to the copy of the module's source, which may carry the whole
/// package to another host.
const COPY_BOUND: Duration = Duration::from_secs(600);

/// How long a node has to reply to a spawn: it claims the engine's GPUs and starts its process.
const SPAWN_BOUND: Duration = Duration::from_secs(120);

/// How long a node has to reply to a claim, which may start the node's Storage Server.
const CLAIM_BOUND: Duration = Duration::from_secs(120);

/// How long a node has to reply to a publication.
const PUBLISH_BOUND: Duration = Duration::from_secs(60);

/// How long a node has to reply to a retention of weights, which may move them to host storage.
pub(crate) const KEEP_BOUND: Duration = Duration::from_secs(600);

/// How long the nodes have to reply to a stop: derived from `supervisor::STOP_BOUND` (`2x`) so a
/// member daemon's reply has full headroom across the network after reaping.
pub(crate) const STOP_BOUND: Duration =
    Duration::from_secs(crate::supervision::STOP_BOUND.as_secs() * 2);

/// An effect whose request was sent to a node, awaiting the reply.
pub(super) struct Awaiting {
    /// The request's id, which its reply repeats.
    pub(super) id: u64,
    /// When the effect's end is taken as unknown if no reply came.
    pub(super) deadline: Instant,
    pub(super) effect: Awaited,
}

/// The effect a request carries out, which its reply ends.
pub(super) enum Awaited {
    Copy(core::CopySource),
    /// The copy of the source a spawn's engine is built from, after which the spawn is sent.
    Source {
        spawn: core::Spawn,
        inherit: Vec<u64>,
        launch: Box<proto::config::EngineArgs>,
    },
    Spawn(core::Spawn),
    Claim(core::Claim),
    Publish(core::Publish),
    Keep(core::KeepWeights),
    Stop(core::Stop),
    /// Advisory `GiveUpEpochs` RPC awaiting a node reply for logging only (never blocks
    /// quiescence or produces a core input).
    GiveUp {
        update: u64,
        host: String,
    },
}

/// What carrying out one effect left: its request in flight, its end at once (the request
/// could not be sent), or nothing further to report to the core machine.
pub(super) enum Sent {
    Awaiting(Awaiting),
    Ended(core::Input),
    Logged,
}

/// Sends the request `effect` makes, at `now` (`now_ns` on the updater's clock).
pub(super) fn send(processes: &mut Processes, effect: Awaited, now: Instant, now_ns: u64) -> Sent {
    let sent = match &effect {
        // A copy names the packages it carries ([`send_copy`]).
        Awaited::Copy(copy) => Err(format!(
            "copying the module's source to {}: no packages are stated",
            copy.host()
        )),
        Awaited::Source { spawn, launch, .. } => {
            let config = &launch.engine_config;
            processes
                .send_copy(spawn.host(), (config.package.as_deref(), &config.builtins))
                .map(|id| (id, COPY_BOUND))
        }
        Awaited::Spawn(_) => Err("a spawn is sent once its source is copied".to_owned()),
        Awaited::Claim(claim) => processes.send_claim(claim).map(|id| (id, CLAIM_BOUND)),
        Awaited::Publish(publish) => processes
            .send_publish(publish)
            .map(|id| (id, PUBLISH_BOUND)),
        Awaited::Keep(keep) => processes.send_keep(keep).map(|id| (id, KEEP_BOUND)),
        Awaited::Stop(stop) => processes.send_stop(stop).map(|id| (id, STOP_BOUND)),
        Awaited::GiveUp { .. } => Err("give-up is sent via send_give_up".to_owned()),
    };
    match sent {
        Ok((id, bound)) => Sent::Awaiting(Awaiting {
            id,
            deadline: now + bound,
            effect,
        }),
        Err(reason) => Sent::Ended(failed(processes, effect, reason, now_ns)),
    }
}

/// Sends the copy of the deployment package's source `copy` names, from the packages
/// `packages` the update moves to.
pub(super) fn send_copy(
    processes: &mut Processes,
    copy: core::CopySource,
    packages: (Option<&proto::config::Package>, &proto::config::Package),
    now: Instant,
    now_ns: u64,
) -> Sent {
    match processes.send_copy(copy.host(), packages) {
        Ok(id) => Sent::Awaiting(Awaiting {
            id,
            deadline: now + COPY_BOUND,
            effect: Awaited::Copy(copy),
        }),
        Err(reason) => Sent::Ended(copy.failed(reason, now_ns)),
    }
}

/// Sends an advisory `GiveUpEpochs` notice to `host` for `epochs`; replies are logged on arrival
/// and produce no core input.
pub(super) fn send_give_up(
    processes: &mut Processes,
    update: u64,
    host: String,
    epochs: &[u64],
    now: Instant,
) -> Option<Awaiting> {
    match processes.send_give_up(&host, epochs) {
        Ok(id) => Some(Awaiting {
            id,
            deadline: now + PUBLISH_BOUND,
            effect: Awaited::GiveUp { update, host },
        }),
        Err(error) => {
            tracing::warn!(
                update,
                host = %host,
                ?epochs,
                %error,
                "the node could not be told the update gave its target up"
            );
            None
        }
    }
}

/// The end of `effect` whose request could not be sent, for `reason`: nothing reached a node.
fn failed(processes: &mut Processes, effect: Awaited, reason: String, now_ns: u64) -> core::Input {
    match effect {
        Awaited::Copy(copy) => copy.failed(reason, now_ns),
        Awaited::Source { spawn, .. } => spawn.refused(reason, now_ns),
        Awaited::Spawn(spawn) => {
            // Whatever the spawn recorded of its launch goes with the request it did not send.
            let _ = processes.spawned(spawn.launch(), None);
            spawn.refused(reason, now_ns)
        }
        Awaited::Claim(claim) => claim.refused(reason, now_ns),
        Awaited::Publish(publish) => publish.failed(reason, now_ns),
        Awaited::Keep(keep) => keep.failed(reason, now_ns),
        Awaited::Stop(stop) => stop.unknown(reason, now_ns),
        Awaited::GiveUp { .. } => unreachable!("GiveUp is sent via send_give_up"),
    }
}

/// What the reply `reply` (`None`: none came by the deadline) of `awaiting`'s request ends:
/// the effect's end as the machine's input, or the next request the effect makes (a spawn whose
/// source was copied).
pub(super) fn answer(
    processes: &mut Processes,
    awaiting: Awaiting,
    reply: Option<&process::Reply>,
    now: Instant,
    now_ns: u64,
) -> Sent {
    let ended = match awaiting.effect {
        Awaited::Copy(copy) => match Processes::copied(copy.host(), reply) {
            Ok(()) => copy.copied(now_ns),
            Err(reason) => copy.failed(reason, now_ns),
        },
        Awaited::Source {
            spawn,
            inherit,
            launch,
        } => {
            if let Err(reason) = Processes::copied(spawn.host(), reply) {
                return Sent::Ended(spawn.refused(reason, now_ns));
            }
            return match processes.send_spawn(&spawn, inherit, &launch) {
                Ok(id) => Sent::Awaiting(Awaiting {
                    id,
                    deadline: now + SPAWN_BOUND,
                    effect: Awaited::Spawn(spawn),
                }),
                Err(reason) => Sent::Ended(spawn.refused(reason, now_ns)),
            };
        }
        Awaited::Spawn(spawn) => match processes.spawned(spawn.launch(), reply) {
            Ok(_) => spawn.started(now_ns),
            Err(Unstarted::Refused(reason)) => spawn.refused(reason, now_ns),
            Err(Unstarted::Lost(reason)) => spawn.lost(reason, now_ns),
        },
        Awaited::Claim(claim) => match Processes::claimed(reply) {
            Ok(()) => claim.claimed(now_ns),
            Err(reason) => claim.refused(reason, now_ns),
        },
        Awaited::Publish(publish) => match Processes::published(reply) {
            Ok(()) => publish.published(now_ns),
            Err(reason) => publish.failed(reason, now_ns),
        },
        Awaited::Keep(keep) => match Processes::kept(reply) {
            Ok(kept) => keep.kept(kept.moved_bytes, kept.refused, now_ns),
            Err(reason) => keep.failed(reason, now_ns),
        },
        Awaited::Stop(stop) => match processes.stopped(&stop, reply) {
            Ok(()) => stop.exited(now_ns),
            Err(reason) => stop.unknown(reason, now_ns),
        },
        Awaited::GiveUp { update, host } => {
            if let Some(reply) = reply {
                match &reply.kind {
                    _ if !reply.error.is_empty() => tracing::warn!(
                        update,
                        host = %host,
                        error = %reply.error,
                        "the node did not give the update's target up"
                    ),
                    Some(process::reply::Kind::EpochsGivenUp(given)) if !given.given_up => {
                        tracing::warn!(
                            update,
                            host = %host,
                            "the node's Storage Server predates giving an epoch up; the target's \
                             booking returns when the target stops"
                        );
                    }
                    _ => tracing::info!(
                        update,
                        host = %host,
                        "the node gave the update's target up"
                    ),
                }
            }
            return Sent::Logged;
        }
    };
    Sent::Ended(ended)
}
