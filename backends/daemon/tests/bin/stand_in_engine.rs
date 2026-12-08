//! A stand-in for an engine process, which the daemon's supervision tests have a node start.
//!
//! A node starts it exactly as it starts an engine: it is the image the tests' nodes run their
//! engines from (`DaemonOptions::image`), and its command line is an engine's: the command
//! `engine` (`proto::ENGINE_COMMAND`), `--launch FD` (`proto::LAUNCH_OPTION`, the inherited sealed
//! launch), the daemon's log level options and `--lifeline FD` (`proto::LIFELINE_OPTION`). As it
//! starts it creates the file `started.<engine>` beside the Unix process socket its launch names,
//! when it names one, with the engine number its launch states, which a test reads as the node
//! having served the spawn. What it does then is what the model its launch names
//! (`engine_config.model.model`) stands for:
//!
//! - `fails`: exits with status 1 and the error [`FAILURE`], as an engine that fails at its start;
//!   like the engine, it states the error it ends with as its exit reason
//!   (`service::exit_reason`), which the node reads into its exit report.
//! - `succeeds`: exits with status 0.
//! - `follows-lifeline`: runs until its lifeline ends, which the kernel delivers once every write
//!   end of the pipe closed (its daemon's end), or until it is killed.
//! - `serves-store`: accepts one peer on the store socket it inherited at the descriptor its
//!   launch's world states (`world.inherited.store`), as a group's first rank serves the group's
//!   collective store, responds to it `served <engine>` with the engine number its launch states, and
//!   exits with status 0.
//! - `host`, `host-serves-store`, `host-exiting-race`, `host-sticky-fault`: resident `EngineHost`
//!   stand-ins speaking the `--host-control` (`FromHost`/`ToHost` + `SCM_RIGHTS`) protocol for
//!   testing same-build EpochSlot multiplexing, per-slot stop, last-slot exit race, and sticky
//!   fault crash recovery.

use std::collections::HashSet;
use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

use anyhow::Context as _;
use proto::process::{self, FromHost, ToHost, from_host, to_host};

/// The error the `fails` model ends with, as an engine that cannot read its launch does: the
/// tests' `model::FAILURE`.
const FAILURE: &str = "reading the launch at descriptor 3: unknown field `boundary_interval`";

/// The value of option `name` on this process's command line, as a descriptor number.
fn descriptor(arguments: &[String], name: &str) -> anyhow::Result<RawFd> {
    let position = arguments
        .iter()
        .position(|argument| argument == name)
        .with_context(|| format!("the command line names no {name}"))?;
    arguments
        .get(position + 1)
        .with_context(|| format!("{name} names no descriptor"))?
        .parse()
        .with_context(|| format!("{name} names no descriptor"))
}

/// Takes the inherited descriptor `descriptor`.
fn inherited(descriptor: RawFd) -> OwnedFd {
    // SAFETY: the node that started this process passed the descriptor for this option, and
    // nothing else in the process owns it.
    unsafe { OwnedFd::from_raw_fd(descriptor) }
}

fn main() -> anyhow::Result<()> {
    service::exit_reason::take();
    let ended = act();
    if let Err(error) = &ended {
        service::exit_reason::state(&format!("{error:#}"));
    }
    ended
}

/// What the model the launch names stands for.
fn act() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().collect();
    let mut text = String::new();
    std::fs::File::from(inherited(descriptor(&arguments, proto::LAUNCH_OPTION)?))
        .read_to_string(&mut text)
        .context("reading the launch")?;
    let launch: proto::config::EngineArgs =
        serde_json::from_str(&text).context("reading the launch as an engine's")?;
    let lifeline = inherited(descriptor(&arguments, proto::LIFELINE_OPTION)?);
    let host_control = descriptor(&arguments, proto::HOST_CONTROL_OPTION)
        .ok()
        .map(inherited);
    anyhow::ensure!(
        arguments.get(1).map(String::as_str) == Some(proto::ENGINE_COMMAND),
        "the command line names no `{}` command",
        proto::ENGINE_COMMAND
    );

    match launch.engine_config.model.model.as_str() {
        "fails" => {
            record_started(&launch)?;
            drop(host_control);
            anyhow::bail!(FAILURE);
        }
        "succeeds" => {
            record_started(&launch)?;
            drop(host_control);
            Ok(())
        }
        "follows-lifeline" => {
            record_started(&launch)?;
            drop(host_control);
            // The read returns at the pipe's end: no byte is ever written to it.
            std::fs::File::from(lifeline)
                .read(&mut [0])
                .context("following the lifeline")?;
            Ok(())
        }
        "serves-store" => {
            record_started(&launch)?;
            drop(host_control);
            let inherited = launch
                .world
                .and_then(|world| world.inherited)
                .context("the launch states no socket the process inherited")?;
            let store = std::net::TcpListener::from(self::inherited(inherited.store));
            let (mut peer, _) = store.accept().context("accepting the store's peer")?;
            peer.write_all(format!("served {}\n", launch.engine).as_bytes())
                .context("responding to the store's peer")
        }
        "host" | "host-serves-store" | "host-exiting-race" | "host-sticky-fault" => {
            let control_fd = host_control.context("host stand-in requires --host-control FD")?;
            run_host(launch, control_fd, lifeline)
        }
        other => anyhow::bail!("no stand-in engine of model {other}"),
    }
}

/// Records `started.<engine>` beside the Unix process socket named in `launch`, if any.
fn record_started(launch: &proto::config::EngineArgs) -> anyhow::Result<()> {
    if let Ok(service::Endpoint::Unix(socket)) = launch.processes.parse() {
        let started = socket.with_file_name(format!("started.{}", launch.engine));
        std::fs::write(&started, launch.engine.to_string()).context("stating the start")?;
    }
    Ok(())
}

/// Serves one store peer on `store` and replies `served <engine>\n`.
fn spawn_store_responder(store: std::net::TcpListener, engine: u64) {
    std::thread::spawn(move || {
        if let Ok((mut peer, _)) = store.accept() {
            let _ = peer.write_all(format!("served {engine}\n").as_bytes());
        }
    });
}

/// Runs the resident `EngineHost` stand-in over `--host-control`, multiplexing `SpawnEpoch` and
/// `StopEpoch` requests in one OS process.
fn run_host(
    initial: proto::config::EngineArgs,
    control_fd: OwnedFd,
    lifeline: OwnedFd,
) -> anyhow::Result<()> {
    let initial_model = initial.engine_config.model.model.clone();
    let initial_engine = initial.engine;
    if initial_model == "host-serves-store"
        && let Some(inherited) = initial.world.as_ref().and_then(|world| world.inherited)
    {
        spawn_store_responder(
            std::net::TcpListener::from(self::inherited(inherited.store)),
            initial_engine,
        );
    }

    let mut conn = service::Connection::new(UnixStream::from(control_fd))
        .context("wrapping --host-control stream")?;
    conn.deliver(&FromHost {
        kind: Some(from_host::Kind::Hello(process::HostHello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            initial_engine,
        })),
    })
    .context("sending HostHello")?;
    record_started(&initial)?;

    let mut active = HashSet::from([initial_engine]);
    let exiting_race = initial_model == "host-exiting-race";

    loop {
        loop {
            match conn.try_recv_with::<ToHost>() {
                Ok(Some((
                    ToHost {
                        kind: Some(to_host::Kind::SpawnEpoch(req)),
                    },
                    mut fds,
                ))) => {
                    if exiting_race {
                        conn.deliver(&FromHost {
                            kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
                                request_id: req.request_id,
                                engine: req.engine,
                                error: "host is exiting".to_owned(),
                            })),
                        })
                        .context("declining SpawnEpoch during exit race")?;
                        return Ok(());
                    }
                    if fds.len() != 1 + req.inherited_count as usize {
                        conn.deliver(&FromHost {
                            kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
                                request_id: req.request_id,
                                engine: req.engine,
                                error: format!(
                                    "expected {} fds (memfd + {} inherited), got {}",
                                    1 + req.inherited_count,
                                    req.inherited_count,
                                    fds.len()
                                ),
                            })),
                        })?;
                        continue;
                    }
                    let mut memfd = std::fs::File::from(fds.remove(0));
                    memfd.rewind().context("rewinding SpawnEpoch memfd")?;
                    let mut text = String::new();
                    memfd
                        .read_to_string(&mut text)
                        .context("reading SpawnEpoch memfd")?;
                    let slot_launch: proto::config::EngineArgs =
                        serde_json::from_str(&text).context("decoding SpawnEpoch EngineArgs")?;
                    record_started(&slot_launch)?;
                    let slot_model = slot_launch.engine_config.model.model.as_str();
                    if slot_model == "host-serves-store" && !fds.is_empty() {
                        spawn_store_responder(
                            std::net::TcpListener::from(fds.remove(0)),
                            slot_launch.engine,
                        );
                    }
                    active.insert(req.engine);
                    conn.deliver(&FromHost {
                        kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
                            request_id: req.request_id,
                            engine: req.engine,
                            error: String::new(),
                        })),
                    })
                    .context("acknowledging SpawnEpoch")?;

                    if slot_model == "host-sticky-fault" {
                        let fault_reason =
                            "CUDA_ERROR_ILLEGAL_ADDRESS: simulated sticky CUDA fault";
                        let _ = conn.deliver(&FromHost {
                            kind: Some(from_host::Kind::EpochExited(process::EpochExited {
                                engine: req.engine,
                                code: 1,
                                reason: fault_reason.to_owned(),
                                sticky_fault: true,
                            })),
                        });
                        service::exit_reason::state(fault_reason);
                        std::process::exit(1);
                    }
                }
                Ok(Some((
                    ToHost {
                        kind: Some(to_host::Kind::StopEpoch(stop)),
                    },
                    _,
                ))) => {
                    active.remove(&stop.engine);
                    conn.deliver(&FromHost {
                        kind: Some(from_host::Kind::EpochExited(process::EpochExited {
                            engine: stop.engine,
                            code: 0,
                            reason: stop.reason,
                            sticky_fault: false,
                        })),
                    })
                    .context("sending EpochExited")?;
                    if active.is_empty() {
                        return Ok(());
                    }
                }
                Ok(Some((ToHost { kind: None }, _))) => {}
                Ok(None) => break,
                Err(_) => return Ok(()),
            }
        }
        let mut poll = conn.poll_fds().to_vec();
        poll.push(service::readable_fd(lifeline.as_raw_fd()));
        service::wait_ready(&mut poll, None).context("waiting on host-control or lifeline")?;
        if poll.last().is_some_and(|fd| fd.revents != 0) {
            return Ok(());
        }
    }
}
