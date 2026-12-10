//! IPC framing, leader/member request feed, failure classification, and multi-host rendezvous
//! wiring for the sanitizer worker process.

use std::net::TcpListener;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};

use crate::parallel::Rendezvous;
use crate::process::topology::ranks::Meeting;

use super::super::group::{Leader, Lost, Member, Peers};
use super::super::progress::Progress;
use super::super::{
    Role, SanitizerFrame, SanitizerRequest, SanitizerSpec, read_frame, write_frame,
};

pub(super) type Stated = (String, bool);

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Built {
    pub(super) failure: Option<Stated>,
    pub(super) changed: bool,
    pub(super) opens: u64,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Decided {
    pub(super) changed: bool,
    pub(super) opens: u64,
}

impl Built {
    pub(super) fn decide(parts: Vec<Self>) -> std::result::Result<Decided, Stated> {
        if let Some(failure) = first_failure(parts.iter().map(|part| part.failure.clone())) {
            return Err(failure);
        }
        Ok(Decided {
            changed: parts.iter().any(|part| part.changed),
            opens: parts.iter().map(|part| part.opens).sum(),
        })
    }
}

#[derive(Debug)]
pub(in crate::process::sanitizer) struct Failure {
    pub(in crate::process::sanitizer) reason: String,
    pub(in crate::process::sanitizer) poisoned: bool,
    pub(in crate::process::sanitizer) agreed: bool,
}

impl Failure {
    pub(in crate::process::sanitizer) fn clean(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
            agreed: false,
        }
    }

    pub(in crate::process::sanitizer) fn poisoned(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: true,
            agreed: false,
        }
    }
}

pub(super) fn first_failure(parts: impl IntoIterator<Item = Option<Stated>>) -> Option<Stated> {
    parts
        .into_iter()
        .flatten()
        .reduce(|first, next| match (first.1, next.1) {
            (false, true) => next,
            _ => first,
        })
}

pub(super) enum Incoming {
    Request(SanitizerRequest),
    PeerLost(String),
    Closed,
}

enum RequestFeed {
    Leader(std::sync::mpsc::Receiver<Incoming>),
    Member {
        requests: std::sync::mpsc::Receiver<SanitizerRequest>,
        lost: Arc<Mutex<Option<String>>>,
    },
}

pub(super) struct SanitizerIpc {
    frames: Option<Frames>,
    requests: RequestFeed,
}

impl SanitizerIpc {
    pub(super) fn recv(&self) -> Incoming {
        match &self.requests {
            RequestFeed::Leader(requests) => requests.recv().unwrap_or(Incoming::Closed),
            RequestFeed::Member { requests, lost } => match requests.recv() {
                Ok(request) => Incoming::Request(request),
                Err(_) => match service::lock(lost).take() {
                    Some(reason) => Incoming::PeerLost(reason),
                    None => Incoming::Closed,
                },
            },
        }
    }

    pub(super) fn send(&self, frame: &SanitizerFrame) -> Result<()> {
        match &self.frames {
            Some(frames) => frames.send(frame),
            None => Ok(()),
        }
    }

    pub(super) fn fail(&self, peers: &Peers, reason: &str) {
        match peers {
            Peers::Member(member) => member.failed(reason),
            Peers::Alone | Peers::Leader(_) => {
                let _ = self.send(&SanitizerFrame::Failed {
                    reason: reason.to_owned(),
                    poisoned: true,
                });
            }
        }
    }
}

#[derive(Clone)]
struct Frames(Arc<Mutex<UnixStream>>);

impl Frames {
    fn new(ipc: UnixStream) -> Self {
        Self(Arc::new(Mutex::new(ipc)))
    }

    fn send(&self, frame: &SanitizerFrame) -> Result<()> {
        write_frame(&mut *service::lock(&self.0), frame)
    }

    fn reader(&self) -> Result<UnixStream> {
        service::lock(&self.0)
            .try_clone()
            .context("sharing the sanitizer's socket with its reader")
    }
}

fn listen(
    frames: &Frames,
    progress: &Arc<Progress>,
    leader: &Arc<OnceLock<Arc<Leader>>>,
    diagnose_timeout: Duration,
) -> Result<(
    std::sync::mpsc::Receiver<Incoming>,
    std::sync::mpsc::Sender<Incoming>,
)> {
    let mut reader = frames.reader()?;
    let (frames, progress, leader) = (frames.clone(), Arc::clone(progress), Arc::clone(leader));
    let (sender, requests) = std::sync::mpsc::channel();
    let reader_tx = sender.clone();
    std::thread::Builder::new()
        .name("sanitizer-requests".to_owned())
        .spawn(move || {
            loop {
                match read_frame::<SanitizerRequest>(&mut reader) {
                    Ok(SanitizerRequest::Diagnose) => {
                        let mut standings = progress.report();
                        let silent = match leader.get() {
                            Some(leader) => {
                                let (members, silent) = leader.diagnose(diagnose_timeout);
                                standings.extend(members);
                                silent
                            }
                            None => Vec::new(),
                        };
                        let report = SanitizerFrame::Diagnosis { standings, silent };
                        if frames.send(&report).is_err() {
                            break;
                        }
                    }
                    Ok(request) => {
                        let shutting_down = matches!(request, SanitizerRequest::Shutdown);
                        if reader_tx.send(Incoming::Request(request)).is_err() || shutting_down {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .context("starting the sanitizer's request reader")?;
    Ok((requests, sender))
}

/// Connects this sanitizer worker process to its parent engine IPC socket (for `Alone`/`Leader`)
/// and/or its cross-host sanitizer peer group (`Leader`/`Member`).
pub(super) fn connect_ipc_and_peers(
    spec: &SanitizerSpec,
    ipc: Option<RawFd>,
    progress: &Arc<Progress>,
    peer_lost: &Arc<Mutex<Option<String>>>,
) -> Result<(SanitizerIpc, Peers)> {
    let join = spec.launch.engine_config.worker.join_timeout;
    match (&spec.role, ipc) {
        (
            Role::Member {
                instance,
                link,
                first_rank,
                ..
            },
            None,
        ) => {
            let lost_slot = Arc::clone(peer_lost);
            let lost: Lost = Arc::new(move |reason: String| {
                tracing::error!(reason, "sanitizer member lost its leader link unexpectedly");
                let mut slot = service::lock(&lost_slot);
                if slot.is_none() {
                    *slot = Some(reason);
                }
            });
            let (member, requests) = Member::connect(
                link,
                (*instance, *first_rank, &spec.launch.host),
                Instant::now() + join,
                progress,
                &lost,
            )?;
            let engine = SanitizerIpc {
                frames: None,
                requests: RequestFeed::Member {
                    requests,
                    lost: Arc::clone(peer_lost),
                },
            };
            Ok((engine, Peers::Member(member)))
        }
        (Role::Member { .. }, Some(_)) => bail!("a sanitizer member speaks with its leader alone"),
        (_, None) => bail!("the sanitizer leader requires its engine IPC socket"),
        (role, Some(ipc)) => {
            // SAFETY: sets FD_CLOEXEC on this process's own IPC descriptor.
            unsafe { libc::fcntl(ipc, libc::F_SETFD, libc::FD_CLOEXEC) };
            // SAFETY: the parent engine created the socketpair exclusively for this process.
            let frames = Frames::new(unsafe { UnixStream::from_raw_fd(ipc) });
            let leader: Arc<OnceLock<Arc<Leader>>> = Arc::default();
            let diagnose_timeout = spec.launch.engine_config.sanitizer.timeout.min(join);
            let (requests, request_tx) = listen(&frames, progress, &leader, diagnose_timeout)?;
            let peers = match role {
                Role::Leader {
                    instance,
                    members,
                    link,
                    ..
                } => {
                    let lost: Lost = {
                        let frames = frames.clone();
                        let lost_slot = Arc::clone(peer_lost);
                        let request_tx = request_tx.clone();
                        Arc::new(move |reason: String| {
                            tracing::error!(
                                reason,
                                "sanitizer leader lost a cross-host member; signalling poisoned teardown"
                            );
                            let _ = frames.send(&SanitizerFrame::Failed {
                                reason: reason.clone(),
                                poisoned: true,
                            });
                            {
                                let mut slot = service::lock(&lost_slot);
                                if slot.is_none() {
                                    *slot = Some(reason.clone());
                                }
                            }
                            let _ = request_tx.send(Incoming::PeerLost(reason));
                        })
                    };
                    // SAFETY: listener fd inherited exclusively by this leader process.
                    let listener = unsafe { TcpListener::from_raw_fd(*link) };
                    let accepted = Leader::accept(
                        &listener,
                        (*members, *instance),
                        Instant::now() + join,
                        &lost,
                    );
                    let accepted = match accepted {
                        Ok(accepted) => Arc::new(accepted),
                        Err(error) => {
                            let _ = frames.send(&SanitizerFrame::Failed {
                                reason: format!("{error:#}"),
                                poisoned: true,
                            });
                            return Err(error);
                        }
                    };
                    let _ = leader.set(Arc::clone(&accepted));
                    Peers::Leader(accepted)
                }
                _ => Peers::Alone,
            };
            let engine = SanitizerIpc {
                frames: Some(frames),
                requests: RequestFeed::Leader(requests),
            };
            Ok((engine, peers))
        }
    }
}

pub(super) fn meeting(spec: &SanitizerSpec) -> Result<Meeting> {
    let world = || {
        spec.launch
            .world
            .as_ref()
            .context("a multi-host sanitizer serves an engine of no world")
    };
    let rendezvous = |listener, endpoint: &str, instance| -> Result<Meeting> {
        Ok(Meeting::World(Rendezvous {
            listener,
            endpoint: endpoint.to_owned(),
            epoch: world()?.scheduler,
            formation: instance,
            timeout: spec.launch.engine_config.worker.join_timeout,
        }))
    };
    match &spec.role {
        Role::Alone => Ok(Meeting::Local),
        Role::Leader {
            instance,
            ranks,
            rendezvous: endpoint,
            ..
        } => {
            // SAFETY: listener fd inherited exclusively by this leader process.
            let listener = unsafe { TcpListener::from_raw_fd(*ranks) };
            rendezvous(Some(listener), endpoint, *instance)
        }
        Role::Member {
            instance,
            rendezvous: endpoint,
            ..
        } => rendezvous(None, endpoint, *instance),
    }
}
