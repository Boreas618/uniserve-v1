//! The processes of a sandbox whose ranks span several hosts, and how they act as one.
//!
//! An engine whose ranks lie on several hosts runs one engine process per host; its sandbox does
//! the same. The scheduler node's engine starts the sandbox's **leader**, which holds the ranks of
//! the scheduler node's host, and asks every peer engine to start a **member** on its own host,
//! which holds that host's ranks (`Sanitizer::spawn`, `SanitizerMember`). The sandbox's ranks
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
use std::net::{TcpListener, TcpStream, ToSocketAddrs as _};
use std::os::fd::AsFd as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::progress::{Progress, Standing};
use super::worker::Failure;
use super::{SanitizerRequest, read_frame, write_frame};

/// A frame the leader sends a member.
#[derive(Debug, Serialize, Deserialize)]
pub(super) enum Down {
    /// The engine's request, which the member serves as the leader does; boxed, as a generation's
    /// request is far larger than the other frames.
    Request(Box<SanitizerRequest>),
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
    /// Set before relaying [`SanitizerRequest::Shutdown`] so member reader threads treat the
    /// subsequent TCP EOF from members completing orderly teardown as normal rather than a lost
    /// peer, while still reporting explicit [`Up::Failed`] frames.
    closing: Arc<AtomicBool>,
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
    /// Shared write half so `Peers::agree` (`Up::Report`), `Member::failed` (`Up::Failed`), and
    /// the reader thread's `Down::Diagnose` replies (`Up::Diagnosis`) strictly serialize writes
    /// onto the single TCP byte stream without interleaving length-prefixed frames.
    writer: Arc<Mutex<TcpStream>>,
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
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero()
                || !service::poll_readable(listener.as_fd(), Some(left))
                    .context("polling the sandbox's member listener")?
            {
                bail!(
                    "{} of the sandbox's {members} member processes connected in time",
                    accepted.len()
                );
            }
            let (mut stream, from) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(error) => return Err(error).context("accepting a sandbox member"),
            };
            stream
                .set_nonblocking(false)
                .context("taking a sandbox member's link")?;
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                bail!(
                    "{} of the sandbox's {members} member processes connected in time",
                    accepted.len()
                );
            }
            stream.set_read_timeout(Some(left))?;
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

        let closing = Arc::new(AtomicBool::new(false));
        let members = accepted
            .into_iter()
            .map(|(first_rank, host, stream)| {
                Link::serve(first_rank, host, stream, Arc::clone(&closing), lost)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { members, closing })
    }

    /// Relays `request`, the engine's, to every member.
    ///
    /// # Errors
    ///
    /// A link that cannot be written.
    pub(super) fn relay(&self, request: SanitizerRequest) -> Result<()> {
        let shutting_down = matches!(request, SanitizerRequest::Shutdown);
        if shutting_down {
            // Disarm EOF-as-loss before writing `Shutdown` to any member so a member that finishes
            // orderly teardown and closes its TCP link before the leader never triggers `lost`.
            self.closing.store(true, Ordering::Release);
        }
        let frame = Down::Request(Box::new(request));
        let mut first_error = None;
        for member in &self.members {
            if let Err(error) = member.send(&frame) {
                if !shutting_down {
                    return Err(error);
                }
                first_error.get_or_insert(error);
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(())
    }

    /// Where every member's ranks stand, in rank order, each member asked at once and waited for
    /// within `timeout`, and the hosts of the members that did not answer.
    pub(super) fn diagnose(&self, timeout: Duration) -> (Vec<Standing>, Vec<String>) {
        let mut standings = Vec::new();
        let mut silent = Vec::new();
        let asked: Vec<bool> = self
            .members
            .iter()
            .map(|member| member.send(&Down::Diagnose).is_ok())
            .collect();
        for (member, asked) in self.members.iter().zip(asked) {
            let answer = asked
                .then(|| service::lock(&member.diagnoses).recv_timeout(timeout))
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
    /// reads its frames until it fails or closes, which `lost` reports (suppressing normal EOF
    /// once `closing` is set for an orderly [`SanitizerRequest::Shutdown`]).
    fn serve(
        first_rank: u32,
        host: String,
        stream: TcpStream,
        closing: Arc<AtomicBool>,
        lost: &Lost,
    ) -> Result<Self> {
        let mut reader = stream
            .try_clone()
            .context("sharing a sandbox member's link with its reader")?;
        let (reported, reports) = std::sync::mpsc::channel();
        let (answered, diagnoses) = std::sync::mpsc::channel();
        let (named, lost) = (host.clone(), Arc::clone(lost));
        std::thread::Builder::new()
            .name(format!("sanitizer-member-{first_rank}"))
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
                            if closing.load(Ordering::Acquire) {
                                return;
                            }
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
        progress: &Arc<Progress>,
        lost: &Lost,
    ) -> Result<(Self, Receiver<SanitizerRequest>)> {
        // The engine bound the leader's listener before starting any member process, so each
        // resolved address accepts a bounded kernel TCP handshake directly without sleep retries.
        let addrs: Vec<std::net::SocketAddr> = endpoint
            .to_socket_addrs()
            .with_context(|| format!("resolving the sandbox's leader at {endpoint}"))?
            .collect();
        if addrs.is_empty() {
            bail!("the sandbox's leader address {endpoint} resolved to no socket address");
        }
        let mut last_error = None;
        let mut connected = None;
        for addr in addrs {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&addr, left) {
                Ok(stream) => {
                    connected = Some(stream);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        let mut stream = match connected {
            Some(stream) => stream,
            None => {
                let error = last_error.unwrap_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "deadline expired before connecting to the sandbox's leader",
                    )
                });
                return Err(error)
                    .with_context(|| format!("reaching the sandbox's leader at {endpoint}"));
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
        let writer = Arc::new(Mutex::new(stream));
        let answering = Arc::clone(&writer);
        let (requested, requests): (Sender<SanitizerRequest>, _) = std::sync::mpsc::channel();
        let (decided, decisions) = std::sync::mpsc::channel();
        let (progress, lost) = (Arc::clone(progress), Arc::clone(lost));
        std::thread::Builder::new()
            .name("sanitizer-leader".to_owned())
            .spawn(move || {
                let reason = loop {
                    match read_frame::<Down>(&mut reader) {
                        Ok(Down::Request(request)) => {
                            let shutting_down = matches!(*request, SanitizerRequest::Shutdown);
                            let _ = requested.send(*request);
                            if shutting_down {
                                return;
                            }
                        }
                        Ok(Down::Decision(bytes)) => {
                            let _ = decided.send(bytes);
                        }
                        Ok(Down::Diagnose) => {
                            let answer = Up::Diagnosis(progress.report());
                            let mut stream = service::lock(&answering);
                            if let Err(error) = write_frame(&mut *stream, &answer) {
                                break format!("answering the leader's diagnosis: {error:#}");
                            }
                            let _ = stream.flush();
                        }
                        Err(error) => break format!("the sandbox's leader ended: {error:#}"),
                    }
                };
                lost(reason);
            })
            .context("starting the reader of the link to the sandbox's leader")?;
        Ok((
            Self {
                writer,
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

    /// Runs ordered two-phase cross-host GPU turnstile acquisition across `Leader` and `Member`s:
    ///
    /// 1. **Pre-request (`Member`s -> `Leader`)**: every `Member` posts `PHASE_REQUESTED` on its
    ///    local [`super::turnstile::TurnstileClient`] via an RAII `PendingRequestGuard` (never
    ///    jumping straight to `PHASE_GRANTED`) so peer hosts always see `PHASE_REQUESTED` before
    ///    `Leader` acquires or `Route` stamps a coordinated yield boundary.
    /// 2. **Leader acquire (`Leader` -> `Member`s)**: `Leader` acquires its local `TurnGuard`
    ///    (`PHASE_GRANTED`) and broadcasts `Ok / Err` to `Member`s. On failure, every `Member`
    ///    immediately drops its `PendingRequestGuard`, cancelling `PHASE_REQUESTED` in microseconds.
    /// 3. **Member acquire & commit (`Member`s <-> `Leader`)**: every `Member` upgrades its
    ///    `PendingRequestGuard` into a `TurnGuard` (`PHASE_GRANTED`) and reports `Ok / Err`. If
    ///    ANY host fails, revokes, or times out, `Leader` immediately drops its own `TurnGuard`
    ///    and broadcasts `Err` so no host ever enters cross-host NCCL holding `PHASE_GRANTED`.
    pub(super) fn coordinate_turnstile_step<'a>(
        &self,
        client: Option<&'a super::turnstile::TurnstileClient>,
        timeout: Duration,
    ) -> Result<Option<super::turnstile::TurnGuard<'a>>> {
        let first_err = |parts: Vec<Option<String>>| -> std::result::Result<(), String> {
            match parts.into_iter().flatten().next() {
                Some(err) => Err(err),
                None => Ok(()),
            }
        };
        match self {
            Self::Alone => client.map(|c| c.acquire(timeout)).transpose(),
            Self::Leader(_) => {
                // Phase 1: confirm every member posted `PHASE_REQUESTED` on its host first.
                let pre = self
                    .agree(None::<String>, first_err)
                    .map_err(|f| anyhow!(f.reason))?;
                if let Err(reason) = pre {
                    bail!("cross-host sanitizer turnstile pre-request failed: {reason}");
                }

                // Phase 2: acquire Leader's local GPU gang window and broadcast result to members.
                let leader_res = client.map(|c| c.acquire(timeout)).transpose();
                let leader_err = leader_res.as_ref().err().map(|e| format!("{e:#}"));
                let leader_decided = self
                    .agree(leader_err, first_err)
                    .map_err(|f| anyhow!(f.reason))?;
                let leader_guard = match (leader_res, leader_decided) {
                    (Ok(guard), Ok(())) => guard,
                    (Ok(guard), Err(reason)) => {
                        drop(guard);
                        bail!("cross-host sanitizer leader turnstile aborted: {reason}");
                    }
                    (Err(error), _) => return Err(error),
                };

                // Phase 3: collect every member's `PHASE_GRANTED` acquisition; if any member
                // failed or was revoked, drop `leader_guard` immediately before returning.
                let members_decided = match self.agree(None::<String>, first_err) {
                    Ok(decided) => decided,
                    Err(failure) => {
                        drop(leader_guard);
                        return Err(anyhow!(failure.reason));
                    }
                };
                if let Err(reason) = members_decided {
                    drop(leader_guard);
                    bail!(
                        "cross-host sanitizer member turnstile failed (released leader turnstile): \
                         {reason}"
                    );
                }
                Ok(leader_guard)
            }
            Self::Member(_) => {
                // Phase 1: post `PHASE_REQUESTED` via RAII guard before Leader acquires.
                let pending_res = client.map(|c| c.post_request()).transpose();
                let pending_err = pending_res.as_ref().err().map(|e| format!("{e:#}"));
                let pre = self
                    .agree(pending_err, first_err)
                    .map_err(|f| anyhow!(f.reason))?;
                let pending = match (pending_res, pre) {
                    (Ok(pending), Ok(())) => pending,
                    (Ok(pending), Err(reason)) => {
                        drop(pending);
                        bail!("cross-host sanitizer turnstile pre-request aborted: {reason}");
                    }
                    (Err(error), _) => return Err(error),
                };

                // Phase 2: await Leader's acquisition decision; drop `pending` immediately if
                // Leader failed or link dropped so peer live workers wake in microseconds.
                let leader_decided = match self.agree(None::<String>, first_err) {
                    Ok(decided) => decided,
                    Err(failure) => {
                        drop(pending);
                        return Err(anyhow!(failure.reason));
                    }
                };
                if let Err(reason) = leader_decided {
                    drop(pending);
                    bail!("cross-host sanitizer leader turnstile failed: {reason}");
                }

                // Phase 3: upgrade `pending` to exclusive `TurnGuard` and report to Leader.
                let member_res = pending.map(|p| p.acquire(timeout)).transpose();
                let member_err = member_res.as_ref().err().map(|e| format!("{e:#}"));
                let members_decided = match self.agree(member_err, first_err) {
                    Ok(decided) => decided,
                    Err(failure) => {
                        drop(member_res);
                        return Err(anyhow!(failure.reason));
                    }
                };
                match (member_res, members_decided) {
                    (Ok(guard), Ok(())) => Ok(guard),
                    (Ok(guard), Err(reason)) => {
                        drop(guard);
                        bail!("cross-host sanitizer turnstile aborted by peer: {reason}");
                    }
                    (Err(error), _) => Err(error),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::RecvTimeoutError;

    use super::*;

    fn connect_pair(
        instance: u64,
    ) -> (
        Leader,
        Member,
        Receiver<SanitizerRequest>,
        Receiver<String>,
        Receiver<String>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(5);
        let (leader_lost_tx, leader_lost_rx) = std::sync::mpsc::channel();
        let (member_lost_tx, member_lost_rx) = std::sync::mpsc::channel();
        let lost_leader: Lost = Arc::new(move |reason| {
            let _ = leader_lost_tx.send(reason);
        });
        let lost_member: Lost = Arc::new(move |reason| {
            let _ = member_lost_tx.send(reason);
        });
        let progress = Arc::new(Progress::default());

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(&listener, (1, instance), deadline, &lost_leader).unwrap()
        });
        let (member, requests) = Member::connect(
            &endpoint,
            (instance, 1, "member-host"),
            deadline,
            &progress,
            &lost_member,
        )
        .unwrap();
        let leader = accept_thread.join().unwrap();
        (leader, member, requests, leader_lost_rx, member_lost_rx)
    }

    /// An unexpected member disconnect before `SanitizerRequest::Shutdown` must fire the leader's
    /// `lost` callback so the engine poisons and tears down the broken cross-host sandbox.
    #[test]
    fn member_disconnect_before_shutdown_triggers_lost() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(5);
        let (lost_tx, lost_rx) = std::sync::mpsc::channel();
        let lost: Lost = Arc::new(move |reason| {
            let _ = lost_tx.send(reason);
        });

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(&listener, (1, 11), deadline, &lost).unwrap()
        });
        let mut member_stream = TcpStream::connect(&endpoint).unwrap();
        write_frame(
            &mut member_stream,
            &Up::Hello {
                instance: 11,
                build: proto::ENGINE_BUILD.to_owned(),
                first_rank: 1,
                host: "member-host".to_owned(),
            },
        )
        .unwrap();
        let leader = accept_thread.join().unwrap();

        // Close the member TCP connection before any `Shutdown` is relayed.
        drop(member_stream);

        let reason = lost_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("unexpected member EOF before Shutdown must trigger leader lost");
        assert!(
            reason.contains("member-host") && reason.contains("ended"),
            "unexpected lost reason: {reason}"
        );
        assert!(matches!(
            service::lock(&leader.members[0].reports).recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        ));
    }

    /// Once `Leader::relay(SanitizerRequest::Shutdown)` runs, a member that completes orderly
    /// teardown and closes its TCP link before the leader finishes must NOT trigger `lost`.
    #[test]
    fn member_eof_after_shutdown_does_not_trigger_lost() {
        let (leader, member, requests, leader_lost_rx, member_lost_rx) = connect_pair(12);

        leader.relay(SanitizerRequest::Shutdown).unwrap();
        let request = requests
            .recv_timeout(Duration::from_secs(5))
            .expect("member must receive relayed Shutdown");
        assert!(matches!(request, SanitizerRequest::Shutdown));

        // Member's reader exited on `Shutdown`; dropping `member` closes the TCP link (EOF).
        drop(member);
        drop(requests);

        // Wait deterministically for both reader threads to exit (dropping `reported` and both
        // `lost` closures without ever sending a loss notification).
        assert!(matches!(
            service::lock(&leader.members[0].reports).recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        ));
        assert!(
            matches!(
                leader_lost_rx.recv_timeout(Duration::from_secs(5)),
                Err(RecvTimeoutError::Disconnected)
            ),
            "member EOF after Shutdown must exit reader without firing leader lost"
        );
        assert!(
            matches!(
                member_lost_rx.recv_timeout(Duration::from_secs(5)),
                Err(RecvTimeoutError::Disconnected)
            ),
            "member must exit reader without firing lost on orderly Shutdown"
        );
    }

    /// Even after `Leader::relay(SanitizerRequest::Shutdown)` arms `closing`, an explicit
    /// `Up::Failed` frame sent by a member during teardown must still trigger `lost`.
    #[test]
    fn member_explicit_failure_during_shutdown_still_triggers_lost() {
        let (leader, member, requests, leader_lost_rx, _member_lost_rx) = connect_pair(13);

        leader.relay(SanitizerRequest::Shutdown).unwrap();
        let request = requests
            .recv_timeout(Duration::from_secs(5))
            .expect("member must receive relayed Shutdown");
        assert!(matches!(request, SanitizerRequest::Shutdown));

        member.failed("teardown fault");
        drop(member);
        drop(requests);

        let reason = leader_lost_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("explicit Up::Failed during shutdown must still trigger leader lost");
        assert!(
            reason.contains("member-host") && reason.contains("teardown fault"),
            "unexpected lost reason: {reason}"
        );
        assert!(matches!(
            service::lock(&leader.members[0].reports).recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        ));
    }

    /// Concurrent `Leader::diagnose` (causing the member reader thread to write
    /// `Up::Diagnosis`) and `Peers::agree` (writing large `Up::Report` frames from the member's
    /// main thread) serialize cleanly on `Member::writer` without corrupting TCP frame boundaries.
    #[test]
    fn concurrent_diagnose_and_agree_preserve_tcp_framing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(5);
        let lost_flag = Arc::new(AtomicBool::new(false));
        let lost_flag_leader = Arc::clone(&lost_flag);
        let lost_leader: Lost = Arc::new(move |_| {
            lost_flag_leader.store(true, Ordering::SeqCst);
        });
        let lost_flag_member = Arc::clone(&lost_flag);
        let lost_member: Lost = Arc::new(move |_| {
            lost_flag_member.store(true, Ordering::SeqCst);
        });

        let progress = Arc::new(Progress::default());
        let watch = progress.watch(1);
        watch.phase("running concurrent framing test");

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(&listener, (1, 42), deadline, &lost_leader).unwrap()
        });
        let (member, _requests) = Member::connect(
            &endpoint,
            (42, 1, "member-host"),
            deadline,
            &progress,
            &lost_member,
        )
        .unwrap();
        let leader = Arc::new(accept_thread.join().unwrap());

        let leader_peers = Peers::Leader(Arc::clone(&leader));
        let member_peers = Peers::Member(member);
        let done = Arc::new(AtomicBool::new(false));

        // Continuously fire `Leader::diagnose()` while both sides run 64 large `Peers::agree()`
        // rounds (~32 KiB payload each) so `Up::Diagnosis` and `Up::Report` race heavily on the
        // member's TCP socket.
        let rounds = 64_usize;
        let payload = vec![0xA5_u8; 32 * 1024];
        std::thread::scope(|scope| {
            let diag_leader = Arc::clone(&leader);
            let diag_done = Arc::clone(&done);
            let diag = scope.spawn(move || {
                let mut diagnosed = 0_usize;
                while !diag_done.load(Ordering::Relaxed) {
                    let (standings, silent) = diag_leader.diagnose(Duration::from_secs(5));
                    assert!(silent.is_empty(), "member went silent during framing test");
                    assert_eq!(standings.len(), 1);
                    diagnosed += 1;
                }
                diagnosed
            });

            let member_payload = payload.clone();
            let member_task = scope.spawn(move || {
                for round in 0..rounds {
                    let sum: usize = member_peers
                        .agree((round, member_payload.clone()), |_| unreachable!())
                        .expect("member agree must not fail from framing corruption");
                    assert_eq!(sum, round * 2 + member_payload.len());
                }
            });

            for round in 0..rounds {
                let sum = leader_peers
                    .agree((round, payload.clone()), |parts| {
                        assert_eq!(parts.len(), 2);
                        assert_eq!(parts[1].1.len(), payload.len());
                        parts[0].0 + parts[1].0 + parts[1].1.len()
                    })
                    .expect("leader agree must not fail from framing corruption");
                assert_eq!(sum, round * 2 + payload.len());
            }
            member_task.join().unwrap();
            done.store(true, Ordering::Relaxed);
            let diagnosed = diag.join().unwrap();
            assert!(diagnosed > 0, "expected at least one concurrent diagnosis");
        });
        assert!(
            !lost_flag.load(Ordering::SeqCst),
            "no link should be lost during normal concurrent framing"
        );
    }

    /// Regression test for Defect 2b (success path): real TCP loopback `Leader` + `Member`
    /// coordinate two-phase turnstile acquisition across two independent host `TurnstileHub`s so
    /// both hosts acquire `PHASE_GRANTED` together, run `work()`, and release back to idle.
    #[test]
    fn cross_host_rank_gang_coordinates_two_phase_acquire_across_leader_and_member() {
        use std::collections::BTreeSet;

        use super::super::turnstile::{RankGang, TurnstileClient, TurnstileHub};

        let (leader, member, _requests, _leader_lost, _member_lost) = connect_pair(71);
        let leader_peers = Peers::Leader(Arc::new(leader));
        let member_peers = Peers::Member(member);

        let hub_leader = Arc::new(TurnstileHub::default());
        let hub_member = Arc::new(TurnstileHub::default());
        let reg_leader = hub_leader
            .register_session(BTreeSet::from([[1_u8; 16]]), Duration::from_secs(5))
            .expect("register leader");
        let reg_member = hub_member
            .register_session(BTreeSet::from([[2_u8; 16]]), Duration::from_secs(5))
            .expect("register member");
        let cli_leader =
            TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
        let cli_member =
            TurnstileClient::from_dup_fds(reg_member.raw_fd(), reg_member.event_fd()).unwrap();

        let gang_leader = RankGang::new(
            1,
            Some(&cli_leader),
            Some(&leader_peers),
            Duration::from_secs(5),
        );
        let gang_member = RankGang::new(
            1,
            Some(&cli_member),
            Some(&member_peers),
            Duration::from_secs(5),
        );

        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ran_l = Arc::clone(&ran);
        let ran_m = Arc::clone(&ran);
        std::thread::scope(|scope| {
            let l = scope.spawn(|| {
                gang_leader.run_step(0, || {
                    ran_l.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            });
            let m = scope.spawn(|| {
                gang_member.run_step(0, || {
                    ran_m.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            });
            l.join().unwrap().expect("leader step ok");
            m.join().unwrap().expect("member step ok");
        });
        assert_eq!(ran.load(Ordering::SeqCst), 2);
        // Both hosts released their turnstiles cleanly (no pending request remains).
        assert!(hub_leader.pending_request_token().is_none());
        assert!(hub_member.pending_request_token().is_none());
    }

    /// Regression test for Defect 2b (single-host revocation/failure path): when Member's host
    /// revokes its turnstile while Leader's host is healthy, `Peers` immediately aborts the step,
    /// releases Leader's turnstile back to idle (`pending_request_token == None`), and neither
    /// host enters `work()` (zero 300s cross-host NCCL freeze).
    #[test]
    fn cross_host_rank_gang_releases_leader_turnstile_immediately_when_member_revoked() {
        use std::collections::BTreeSet;

        use super::super::turnstile::{RankGang, TurnstileClient, TurnstileHub};

        let (leader, member, _requests, _leader_lost, _member_lost) = connect_pair(72);
        let leader_peers = Peers::Leader(Arc::new(leader));
        let member_peers = Peers::Member(member);

        let hub_leader = Arc::new(TurnstileHub::default());
        let hub_member = Arc::new(TurnstileHub::default());
        let reg_leader = hub_leader
            .register_session(BTreeSet::from([[3_u8; 16]]), Duration::from_secs(5))
            .expect("register leader");
        let reg_member = hub_member
            .register_session(BTreeSet::from([[4_u8; 16]]), Duration::from_secs(5))
            .expect("register member");
        let cli_leader =
            TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
        let cli_member =
            TurnstileClient::from_dup_fds(reg_member.raw_fd(), reg_member.event_fd()).unwrap();

        // Revoke Member's host turnstile before the step starts.
        reg_member.revoke();

        let gang_leader = RankGang::new(
            1,
            Some(&cli_leader),
            Some(&leader_peers),
            Duration::from_secs(5),
        );
        let gang_member = RankGang::new(
            1,
            Some(&cli_member),
            Some(&member_peers),
            Duration::from_secs(5),
        );

        let work_entered = Arc::new(AtomicBool::new(false));
        let w_l = Arc::clone(&work_entered);
        let w_m = Arc::clone(&work_entered);
        let began = Instant::now();
        std::thread::scope(|scope| {
            let l = scope.spawn(|| {
                gang_leader.run_step(0, || {
                    w_l.store(true, Ordering::SeqCst);
                    Ok(())
                })
            });
            let m = scope.spawn(|| {
                gang_member.run_step(0, || {
                    w_m.store(true, Ordering::SeqCst);
                    Ok(())
                })
            });
            assert!(l.join().unwrap().is_err(), "leader must abort cleanly");
            assert!(m.join().unwrap().is_err(), "member must abort cleanly");
        });
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "abort must complete promptly without stalling"
        );
        assert!(
            !work_entered.load(Ordering::SeqCst),
            "neither host may enter cross-host GPU work when one host failed to acquire"
        );
        assert!(
            hub_leader.pending_request_token().is_none(),
            "leader turnstile must be released immediately so live Engine resumes"
        );
    }
}
