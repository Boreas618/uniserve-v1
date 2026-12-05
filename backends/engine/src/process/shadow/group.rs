//! The processes of a sandbox whose ranks span several hosts, and how they act as one.
//!
//! An engine whose ranks lie on several hosts runs one engine process per host; its sandbox does
//! the same. The scheduler node's engine starts the sandbox's **leader**, which holds the ranks of
//! the scheduler node's host, and asks every peer engine to start a **member** on its own host,
//! which holds that host's ranks (`ShadowSandbox::spawn`, `ShadowMember`). The sandbox's ranks
//! form their host group and communicators across the processes as the engine's do
//! (`parallel::HostGroup::world`), at a rendezvous of the sandbox's own, so every probe step's
//! collectives meet across the hosts as the serving ranks' do.
//!
//! The leader alone speaks with the engine. Every member connects once to a listener the
//! engine bound for the leader before either started ([`Leader::accept`], [`Member::connect`])
//! and states the sandbox instance it belongs to, the first rank it holds and its host. Over that
//! link the leader relays each request of the engine ([`Down::Request`]), so every process takes
//! the same requests in the same order; the baseline's grant reaches a member as the points the
//! leader's ranks passed ([`Down::Pass`]); and every decision that depends on all the ranks is
//! taken once, by the leader, from what every process reports ([`Peers::agree`]): whether a
//! candidate built everywhere, the probe metrics over every rank, the per-operator comparison.
//! Each process then acts on the same decision, so no process enters a collective another
//! skips.
//!
//! A process that fails outside an agreement ends the sandbox: a member reports why
//! ([`Up::Failed`]) and ends, and the leader, which reads every member's link on a thread of its
//! own, reports the failure to the engine as a poisoned one and ends. A member whose link to the
//! leader closes ends at once: the leader ended, and with it the sandbox.

use std::io::Write as _;
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::progress::{Progress, Standing};
use super::worker::{Failure, Grant};
use super::{ShadowRequest, read_frame, write_frame};

/// How long the leader waits for a member's answer to a diagnosis before it reports the member
/// silent.
const DIAGNOSIS_BOUND: Duration = Duration::from_secs(5);

/// A frame the leader sends a member.
#[derive(Debug, Serialize, Deserialize)]
pub(super) enum Down {
    /// The engine's request, which the member serves as the leader does; boxed, as a generation's
    /// request is far larger than the other frames.
    Request(Box<ShadowRequest>),
    /// The leader's ranks passed `point` of the baseline suite `suite` under the engine's grant:
    /// the member's ranks may pass it too ([`Grant::lead`]).
    Pass { suite: u64, point: usize },
    /// The decision of the agreement the member reported to ([`Peers::agree`]), in MessagePack.
    Decision(Vec<u8>),
    /// Answer where every rank of the member stands ([`Up::Diagnosis`]).
    Diagnose,
}

/// A frame a member sends the leader.
#[derive(Debug, Serialize, Deserialize)]
pub(super) enum Up {
    /// The first frame of a member's link: the sandbox instance it belongs to, the build it runs,
    /// the first rank it holds, which orders the members, and its host, which names it.
    Hello {
        instance: u64,
        build: String,
        first_rank: u32,
        host: String,
    },
    /// The member's part of an agreement ([`Peers::agree`]), in MessagePack.
    Report(Vec<u8>),
    /// Where every rank of the member stands, in rank order.
    Diagnosis(Vec<Standing>),
    /// The member failed outside an agreement, and ends.
    Failed(String),
}

/// The other processes of the sandbox, as this process reaches them.
pub(super) enum Peers {
    /// The sandbox is this process: every rank lies on its host.
    Alone,
    /// This process leads the sandbox: it speaks with the engine and holds rank 0. The reader of
    /// the engine's requests shares it to answer a diagnosis, and the grant to tell the members
    /// of its passes.
    Leader(Arc<Leader>),
    /// This process is a member, led over its link.
    Member(Member),
}

/// The leader's links to the members, in rank order.
pub(super) struct Leader {
    members: Vec<Link>,
}

/// The leader's link to one member.
struct Link {
    host: String,
    first_rank: u32,
    writer: Mutex<TcpStream>,
    /// The member's reports to agreements, in the order it sent them.
    reports: Mutex<Receiver<Vec<u8>>>,
    /// The member's answers to diagnoses.
    diagnoses: Mutex<Receiver<Vec<Standing>>>,
}

/// A member's link to the leader.
pub(super) struct Member {
    writer: Mutex<TcpStream>,
    /// The leader's decisions, in the order it took them.
    decisions: Mutex<Receiver<Vec<u8>>>,
}

/// What ends a process of the sandbox once another process it depends on is lost: the leader
/// reports the reason to the engine and ends, a member ends.
pub(super) type Lost = Arc<dyn Fn(String) + Send + Sync>;

impl Leader {
    /// Accepts the `members` members of sandbox `instance` on `listener` before `deadline`, then
    /// reads each member's link on a thread of its own: a member's report or diagnosis is kept
    /// for the agreement or diagnosis that waits for it, and a member that fails or whose link
    /// closes is `lost`. A connection of another instance or build is closed and the wait goes
    /// on: it is a process of an ended sandbox.
    ///
    /// # Errors
    ///
    /// The members not all connecting before `deadline`, or two stating the same first rank.
    pub(super) fn accept(
        listener: &TcpListener,
        (members, instance): (usize, u64),
        deadline: Instant,
        lost: &Lost,
    ) -> Result<Self> {
        listener
            .set_nonblocking(true)
            .context("polling the sandbox's member listener")?;
        let mut accepted: Vec<(u32, String, TcpStream)> = Vec::with_capacity(members);
        while accepted.len() < members {
            let (mut stream, from) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        bail!(
                            "{} of the sandbox's {members} member processes connected in time",
                            accepted.len()
                        );
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
                Err(error) => return Err(error).context("accepting a sandbox member"),
            };
            stream
                .set_nonblocking(false)
                .context("taking a sandbox member's link")?;
            let left = deadline.saturating_duration_since(Instant::now());
            stream.set_read_timeout(Some(left.max(Duration::from_millis(1))))?;
            let hello = read_frame::<Up>(&mut stream);
            stream.set_read_timeout(None)?;
            match hello {
                Ok(Up::Hello {
                    instance: theirs,
                    build,
                    first_rank,
                    host,
                }) if theirs == instance && build == proto::ENGINE_BUILD => {
                    if accepted.iter().any(|(first, ..)| *first == first_rank) {
                        bail!("two sandbox members state rank {first_rank} as their first");
                    }
                    let _ = stream.set_nodelay(true);
                    accepted.push((first_rank, host, stream));
                }
                other => tracing::warn!(
                    %from,
                    frame = ?other.map_err(|error| format!("{error:#}")),
                    "a connection that is no member of this sandbox was closed"
                ),
            }
        }
        accepted.sort_by_key(|(first_rank, ..)| *first_rank);

        let members = accepted
            .into_iter()
            .map(|(first_rank, host, stream)| Link::serve(first_rank, host, stream, lost))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { members })
    }

    /// Relays `request`, the engine's, to every member.
    ///
    /// # Errors
    ///
    /// A link that cannot be written.
    pub(super) fn relay(&self, request: ShadowRequest) -> Result<()> {
        let frame = Down::Request(Box::new(request));
        for member in &self.members {
            member.send(&frame)?;
        }
        Ok(())
    }

    /// Tells every member that the leader's ranks passed `point` of baseline suite `suite`.
    pub(super) fn pass(&self, suite: u64, point: usize) {
        for member in &self.members {
            // A link that cannot be written is lost: its reader reports it.
            if let Err(error) = member.send(&Down::Pass { suite, point }) {
                tracing::warn!(host = member.host, error = %format!("{error:#}"), "a sandbox member was not told a pass");
            }
        }
    }

    /// Where every member's ranks stand, in rank order, each member asked at once and waited for
    /// within [`DIAGNOSIS_BOUND`], and the hosts of the members that did not answer.
    pub(super) fn diagnose(&self) -> (Vec<Standing>, Vec<String>) {
        let mut standings = Vec::new();
        let mut silent = Vec::new();
        let asked: Vec<bool> = self
            .members
            .iter()
            .map(|member| member.send(&Down::Diagnose).is_ok())
            .collect();
        for (member, asked) in self.members.iter().zip(asked) {
            let answer = asked
                .then(|| service::lock(&member.diagnoses).recv_timeout(DIAGNOSIS_BOUND))
                .and_then(Result::ok);
            match answer {
                Some(answer) => standings.extend(answer),
                None => silent.push(format!(
                    "{} (ranks from {})",
                    member.host, member.first_rank
                )),
            }
        }
        (standings, silent)
    }
}

impl Link {
    /// Serves the link `stream` to the member of first rank `first_rank` on host `host`: a thread
    /// reads its frames until it fails or closes, which `lost` reports.
    fn serve(first_rank: u32, host: String, stream: TcpStream, lost: &Lost) -> Result<Self> {
        let mut reader = stream
            .try_clone()
            .context("sharing a sandbox member's link with its reader")?;
        let (reported, reports) = std::sync::mpsc::channel();
        let (answered, diagnoses) = std::sync::mpsc::channel();
        let (named, lost) = (host.clone(), Arc::clone(lost));
        std::thread::Builder::new()
            .name(format!("shadow-member-{first_rank}"))
            .spawn(move || {
                let reason = loop {
                    match read_frame::<Up>(&mut reader) {
                        Ok(Up::Report(bytes)) => {
                            let _ = reported.send(bytes);
                        }
                        Ok(Up::Diagnosis(standings)) => {
                            let _ = answered.send(standings);
                        }
                        Ok(Up::Failed(reason)) => {
                            break format!(
                                "the sandbox's process on host {named} failed: {reason}"
                            );
                        }
                        Ok(Up::Hello { .. }) => {
                            break format!(
                                "the sandbox's process on host {named} stated itself twice"
                            );
                        }
                        Err(error) => {
                            break format!(
                                "the sandbox's process on host {named} ended: {error:#}"
                            );
                        }
                    }
                };
                lost(reason);
            })
            .context("starting a sandbox member's reader")?;
        Ok(Self {
            host,
            first_rank,
            writer: Mutex::new(stream),
            reports: Mutex::new(reports),
            diagnoses: Mutex::new(diagnoses),
        })
    }

    /// Writes `frame` to the member.
    fn send(&self, frame: &Down) -> Result<()> {
        write_frame(&mut *service::lock(&self.writer), frame)
    }
}

impl Member {
    /// Connects to the leader of sandbox `instance` at `endpoint` before `deadline` and states
    /// this process as the member of first rank `first_rank` on `host`. A thread then reads the
    /// leader's frames: each request is passed on in order on the returned channel, a pass
    /// reaches `grant`, a decision is kept for the agreement that waits for it, and a diagnosis is
    /// answered with where every rank stands (`progress`). The link closing ends the process
    /// (`lost`): the leader ended.
    ///
    /// # Errors
    ///
    /// The leader not reachable before `deadline`, or a link that cannot be written.
    pub(super) fn connect(
        endpoint: &str,
        (instance, first_rank, host): (u64, u32, &str),
        deadline: Instant,
        (grant, progress): (&Arc<Grant>, &Arc<Progress>),
        lost: &Lost,
    ) -> Result<(Self, Receiver<ShadowRequest>)> {
        let mut stream = loop {
            match TcpStream::connect(endpoint) {
                Ok(stream) => break stream,
                // The engine bound the listener before it started any process of the sandbox:
                // a refusal is a host that is not reachable yet, retried within the bound.
                Err(error) if Instant::now() < deadline => {
                    tracing::debug!(%error, endpoint, "the sandbox's leader is not reachable yet");
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("reaching the sandbox's leader at {endpoint}"));
                }
            }
        };
        let _ = stream.set_nodelay(true);
        write_frame(
            &mut stream,
            &Up::Hello {
                instance,
                build: proto::ENGINE_BUILD.to_owned(),
                first_rank,
                host: host.to_owned(),
            },
        )
        .context("stating this member to the sandbox's leader")?;

        let mut reader = stream
            .try_clone()
            .context("sharing the link to the sandbox's leader with its reader")?;
        let mut answering = stream
            .try_clone()
            .context("sharing the link to the sandbox's leader with its reader")?;
        let (requested, requests): (Sender<ShadowRequest>, _) = std::sync::mpsc::channel();
        let (decided, decisions) = std::sync::mpsc::channel();
        let (grant, progress, lost) = (Arc::clone(grant), Arc::clone(progress), Arc::clone(lost));
        std::thread::Builder::new()
            .name("shadow-leader".to_owned())
            .spawn(move || {
                let reason = loop {
                    match read_frame::<Down>(&mut reader) {
                        Ok(Down::Request(request)) => {
                            let _ = requested.send(*request);
                        }
                        Ok(Down::Pass { suite, point }) => grant.lead(suite, point),
                        Ok(Down::Decision(bytes)) => {
                            let _ = decided.send(bytes);
                        }
                        Ok(Down::Diagnose) => {
                            let answer = Up::Diagnosis(progress.report());
                            if let Err(error) = write_frame(&mut answering, &answer) {
                                break format!("answering the leader's diagnosis: {error:#}");
                            }
                            let _ = answering.flush();
                        }
                        Err(error) => break format!("the sandbox's leader ended: {error:#}"),
                    }
                };
                lost(reason);
            })
            .context("starting the reader of the link to the sandbox's leader")?;
        Ok((
            Self {
                writer: Mutex::new(stream),
                decisions: Mutex::new(decisions),
            },
            requests,
        ))
    }

    /// Tells the leader this member failed outside an agreement, before it ends.
    pub(super) fn failed(&self, reason: &str) {
        let _ = write_frame(
            &mut *service::lock(&self.writer),
            &Up::Failed(reason.to_owned()),
        );
    }
}

impl Peers {
    /// Whether the sandbox has processes beside this one.
    pub(super) fn spans_hosts(&self) -> bool {
        !matches!(self, Self::Alone)
    }

    /// Whether this process speaks with the engine: the leader, or a sandbox of one process.
    pub(super) fn speaks(&self) -> bool {
        !matches!(self, Self::Member(_))
    }

    /// Agrees one decision across the sandbox's processes: every process states `local`, its
    /// own part, and the leader decides from every process's part in rank order (its own first)
    /// with `decide` and sends the decision to every member, so each process returns the same
    /// decision. A sandbox of one process decides from its own part alone. Every process must
    /// reach the same agreements in the same order.
    ///
    /// # Errors
    ///
    /// A poisoned failure when a link fails or a part cannot be encoded or decoded: the processes
    /// no longer act as one, and the sandbox ends.
    pub(super) fn agree<L, D>(
        &self,
        local: L,
        decide: impl FnOnce(Vec<L>) -> D,
    ) -> std::result::Result<D, Failure>
    where
        L: Serialize + DeserializeOwned,
        D: Serialize + DeserializeOwned,
    {
        let broken = |error: anyhow::Error| {
            Failure::poisoned(format!("agreeing across the sandbox's hosts: {error:#}"))
        };
        match self {
            Self::Alone => Ok(decide(vec![local])),
            Self::Leader(leader) => {
                let mut parts = vec![local];
                for member in &leader.members {
                    let bytes = service::lock(&member.reports).recv().map_err(|_| {
                        Failure::poisoned(format!(
                            "the sandbox's process on host {} ended within an agreement",
                            member.host
                        ))
                    })?;
                    parts.push(
                        service::msgpack::decode(&bytes).map_err(|error| broken(error.into()))?,
                    );
                }
                let decision = decide(parts);
                let bytes =
                    service::msgpack::encode(&decision).map_err(|error| broken(error.into()))?;
                for member in &leader.members {
                    member
                        .send(&Down::Decision(bytes.clone()))
                        .map_err(broken)?;
                }
                Ok(decision)
            }
            Self::Member(member) => {
                let bytes =
                    service::msgpack::encode(&local).map_err(|error| broken(error.into()))?;
                write_frame(&mut *service::lock(&member.writer), &Up::Report(bytes))
                    .map_err(broken)?;
                let decision = service::lock(&member.decisions).recv().map_err(|_| {
                    Failure::poisoned("the sandbox's leader ended within an agreement")
                })?;
                service::msgpack::decode(&decision).map_err(|error| broken(error.into()))
            }
        }
    }
}
