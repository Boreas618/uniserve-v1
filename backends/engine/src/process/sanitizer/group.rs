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
use std::os::fd::{AsFd as _, AsRawFd as _, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::process::control::host::CancelSignal;

use super::progress::{Progress, Standing};
use super::worker::Failure;
use super::{SanitizerRequest, read_frame, write_frame};

/// Polls `fd` for `events` (`POLLIN` / `POLLOUT`) until ready, `timeout` elapses, or `cancel`
/// triggers via its `eventfd`. Returns `Ok(true)` when `fd` is ready, `Ok(false)` on timeout,
/// and `Err` when cancelled or `poll(2)` fails.
fn poll_fd_or_cancel(
    fd: RawFd,
    events: i16,
    cancel: &CancelSignal,
    timeout: Duration,
) -> Result<bool> {
    if cancel.is_cancelled() {
        bail!("sanitizer cancelled while waiting on peer socket");
    }
    let deadline = Instant::now() + timeout;
    let wake = cancel.wake_fd();
    loop {
        if cancel.is_cancelled() {
            bail!("sanitizer cancelled while waiting on peer socket");
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(false);
        }
        let timeout_ms = i32::try_from(left.as_millis()).unwrap_or(i32::MAX).max(1);
        let mut fds = [
            libc::pollfd {
                fd,
                events,
                revents: 0,
            },
            libc::pollfd {
                fd: wake.unwrap_or(-1),
                events: if wake.is_some() { libc::POLLIN } else { 0 },
                revents: 0,
            },
        ];
        let nfds: libc::nfds_t = if wake.is_some() { 2 } else { 1 };
        // SAFETY: `fds` points to `nfds` initialized `pollfd` entries.
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.into());
        }
        if rc == 0 {
            return Ok(false);
        }
        if wake.is_some() && (fds[1].revents & libc::POLLIN) != 0 || cancel.is_cancelled() {
            bail!("sanitizer cancelled while waiting on peer socket");
        }
        if fds[0].revents != 0 {
            return Ok(true);
        }
    }
}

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

/// The other hosts of the sanitizer session, as this host reaches them, bound to a shared
/// [`CancelSignal`] for millisecond abort across agreements and connects.
pub(super) struct Peers {
    kind: PeerKind,
    cancel: Arc<CancelSignal>,
    cancel_rx: Receiver<()>,
}

enum PeerKind {
    /// Every rank lies on this host.
    Alone,
    /// This host leads the sanitizer session and holds rank 0.
    Leader(Arc<Leader>),
    /// This host is a peer member, led over TCP by the leader engine.
    Member(Member),
}

impl Peers {
    pub(super) fn alone(cancel: Arc<CancelSignal>) -> Self {
        let cancel_rx = cancel.channel();
        Self {
            kind: PeerKind::Alone,
            cancel,
            cancel_rx,
        }
    }

    pub(super) fn leader(leader: Arc<Leader>, cancel: Arc<CancelSignal>) -> Self {
        let cancel_rx = cancel.channel();
        Self {
            kind: PeerKind::Leader(leader),
            cancel,
            cancel_rx,
        }
    }

    pub(super) fn member(member: Member, cancel: Arc<CancelSignal>) -> Self {
        let cancel_rx = cancel.channel();
        Self {
            kind: PeerKind::Member(member),
            cancel,
            cancel_rx,
        }
    }

    pub(super) fn cancel_signal(&self) -> &Arc<CancelSignal> {
        &self.cancel
    }

    pub(super) fn check_cancelled(&self) -> std::result::Result<(), Failure> {
        if self.cancel.is_cancelled() {
            return Err(Failure::cancelled("sanitizer run cancelled"));
        }
        Ok(())
    }

    pub(super) fn as_leader(&self) -> Option<&Arc<Leader>> {
        match &self.kind {
            PeerKind::Leader(leader) => Some(leader),
            _ => None,
        }
    }

    pub(super) fn as_member(&self) -> Option<&Member> {
        match &self.kind {
            PeerKind::Member(member) => Some(member),
            _ => None,
        }
    }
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
        cancel: &CancelSignal,
    ) -> Result<Self> {
        listener
            .set_nonblocking(true)
            .context("polling the sanitizer's member listener")?;
        let mut accepted: Vec<(u32, String, TcpStream)> = Vec::with_capacity(members);
        while accepted.len() < members {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero()
                || !poll_fd_or_cancel(listener.as_fd().as_raw_fd(), libc::POLLIN, cancel, left)
                    .context("polling the sanitizer's member listener")?
            {
                bail!(
                    "{} of the sanitizer's {members} member hosts connected in time",
                    accepted.len()
                );
            }
            let (mut stream, from) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(error) => return Err(error).context("accepting a sanitizer member"),
            };
            stream
                .set_nonblocking(false)
                .context("taking a sanitizer member's link")?;
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero()
                || !poll_fd_or_cancel(stream.as_fd().as_raw_fd(), libc::POLLIN, cancel, left)
                    .context("waiting for sanitizer member Hello")?
            {
                bail!(
                    "{} of the sanitizer's {members} member hosts connected in time",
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
                        bail!("two sanitizer members state rank {first_rank} as their first");
                    }
                    let _ = stream.set_nodelay(true);
                    accepted.push((first_rank, host, stream));
                }
                other => tracing::warn!(
                    %from,
                    frame = ?other.map_err(|error| format!("{error:#}")),
                    "a connection that is no member of this sanitizer was closed"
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
        let (reported, reports) = crossbeam_channel::unbounded();
        let (answered, diagnoses) = crossbeam_channel::unbounded();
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
        cancel: &CancelSignal,
    ) -> Result<(Self, Receiver<SanitizerRequest>)> {
        if cancel.is_cancelled() {
            bail!("sanitizer member cancelled before connecting to leader");
        }
        // The engine bound the leader's listener before starting any member session, so each
        // resolved address accepts a bounded kernel TCP handshake directly without sleep retries.
        let addrs: Vec<std::net::SocketAddr> = endpoint
            .to_socket_addrs()
            .with_context(|| format!("resolving the sanitizer's leader at {endpoint}"))?
            .collect();
        if addrs.is_empty() {
            bail!("the sanitizer's leader address {endpoint} resolved to no socket address");
        }
        let mut last_error = None;
        let mut connected = None;
        for addr in addrs {
            if cancel.is_cancelled() {
                bail!("sanitizer member cancelled while dialing leader at {endpoint}");
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&addr, left.min(Duration::from_millis(250))) {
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
                        "deadline expired before connecting to the sanitizer's leader",
                    )
                });
                return Err(error)
                    .with_context(|| format!("reaching the sanitizer's leader at {endpoint}"));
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
        .context("stating this member to the sanitizer's leader")?;

        let mut reader = stream
            .try_clone()
            .context("sharing the link to the sanitizer's leader with its reader")?;
        let writer = Arc::new(Mutex::new(stream));
        let answering = Arc::clone(&writer);
        let (requested, requests): (Sender<SanitizerRequest>, _) = crossbeam_channel::unbounded();
        let (decided, decisions) = crossbeam_channel::unbounded();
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
    /// Whether the sanitizer session spans multiple hosts.
    pub(super) fn spans_hosts(&self) -> bool {
        !matches!(self.kind, PeerKind::Alone)
    }

    /// Agrees one decision across participating sanitizer hosts, aborting in microseconds if
    /// [`CancelSignal`] fires while waiting for a peer's report or the leader's decision.
    pub(super) fn agree<L, D>(
        &self,
        local: L,
        decide: impl FnOnce(Vec<L>) -> D,
    ) -> std::result::Result<D, Failure>
    where
        L: Serialize + DeserializeOwned,
        D: Serialize + DeserializeOwned,
    {
        self.check_cancelled()?;
        let broken = |error: anyhow::Error| {
            Failure::poisoned(format!("agreeing across the sanitizer's hosts: {error:#}"))
        };
        match &self.kind {
            PeerKind::Alone => Ok(decide(vec![local])),
            PeerKind::Leader(leader) => {
                let mut parts = vec![local];
                for member in &leader.members {
                    let reports = service::lock(&member.reports);
                    let bytes = crossbeam_channel::select! {
                        recv(reports) -> msg => msg.map_err(|_| {
                            Failure::poisoned(format!(
                                "the sanitizer session on host {} ended within an agreement",
                                member.host
                            ))
                        })?,
                        recv(self.cancel_rx) -> _ => {
                            return Err(Failure::cancelled(format!(
                                "sanitizer cancelled while waiting for host {} in agreement",
                                member.host
                            )));
                        }
                    };
                    drop(reports);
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
            PeerKind::Member(member) => {
                let bytes =
                    service::msgpack::encode(&local).map_err(|error| broken(error.into()))?;
                write_frame(&mut *service::lock(&member.writer), &Up::Report(bytes))
                    .map_err(broken)?;
                let decisions = service::lock(&member.decisions);
                let decision = crossbeam_channel::select! {
                    recv(decisions) -> msg => msg.map_err(|_| {
                        Failure::poisoned("the sanitizer's leader ended within an agreement")
                    })?,
                    recv(self.cancel_rx) -> _ => {
                        return Err(Failure::cancelled(
                            "sanitizer member cancelled while waiting for leader decision",
                        ));
                    }
                };
                drop(decisions);
                service::msgpack::decode(&decision).map_err(|error| broken(error.into()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crossbeam_channel::RecvTimeoutError;

    use super::*;

    fn connect_pair(
        instance: u64,
    ) -> (
        Leader,
        Member,
        Receiver<SanitizerRequest>,
        std::sync::mpsc::Receiver<String>,
        std::sync::mpsc::Receiver<String>,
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
        let cancel_leader = Arc::new(CancelSignal::default());
        let cancel_member = Arc::new(CancelSignal::default());

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(
                &listener,
                (1, instance),
                deadline,
                &lost_leader,
                &cancel_leader,
            )
            .unwrap()
        });
        let (member, requests) = Member::connect(
            &endpoint,
            (instance, 1, "member-host"),
            deadline,
            &progress,
            &lost_member,
            &cancel_member,
        )
        .unwrap();
        let leader = accept_thread.join().unwrap();
        (leader, member, requests, leader_lost_rx, member_lost_rx)
    }

    #[test]
    fn member_disconnect_before_shutdown_triggers_lost() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(5);
        let (lost_tx, lost_rx) = std::sync::mpsc::channel();
        let lost: Lost = Arc::new(move |reason| {
            let _ = lost_tx.send(reason);
        });
        let cancel = Arc::new(CancelSignal::default());
        let cancel_bg = Arc::clone(&cancel);

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(&listener, (1, 11), deadline, &lost, &cancel_bg).unwrap()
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

    #[test]
    fn member_eof_after_shutdown_does_not_trigger_lost() {
        let (leader, member, requests, leader_lost_rx, member_lost_rx) = connect_pair(12);

        leader.relay(SanitizerRequest::Shutdown).unwrap();
        let request = requests
            .recv_timeout(Duration::from_secs(5))
            .expect("member must receive relayed Shutdown");
        assert!(matches!(request, SanitizerRequest::Shutdown));

        drop(member);
        drop(requests);

        assert!(matches!(
            service::lock(&leader.members[0].reports).recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        ));
        assert!(
            matches!(
                leader_lost_rx.recv_timeout(Duration::from_secs(5)),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
            ),
            "member EOF after Shutdown must exit reader without firing leader lost"
        );
        assert!(
            matches!(
                member_lost_rx.recv_timeout(Duration::from_secs(5)),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
            ),
            "member must exit reader without firing lost on orderly Shutdown"
        );
    }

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
        let cancel_leader = Arc::new(CancelSignal::default());
        let cancel_member = Arc::new(CancelSignal::default());
        let cancel_leader_bg = Arc::clone(&cancel_leader);

        let accept_thread = std::thread::spawn(move || {
            Leader::accept(
                &listener,
                (1, 42),
                deadline,
                &lost_leader,
                &cancel_leader_bg,
            )
            .unwrap()
        });
        let (member, _requests) = Member::connect(
            &endpoint,
            (42, 1, "member-host"),
            deadline,
            &progress,
            &lost_member,
            &cancel_member,
        )
        .unwrap();
        let leader = Arc::new(accept_thread.join().unwrap());

        let leader_peers = Peers::leader(Arc::clone(&leader), cancel_leader);
        let member_peers = Peers::member(member, cancel_member);
        let done = Arc::new(AtomicBool::new(false));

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

    #[test]
    fn peers_agree_and_accept_abort_in_milliseconds_when_cancelled() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cancel_accept = Arc::new(CancelSignal::default());
        let cancel_trigger = Arc::clone(&cancel_accept);
        let lost: Lost = Arc::new(|_| {});
        let trigger_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            cancel_trigger.trigger();
        });
        let began = Instant::now();
        let err = Leader::accept(
            &listener,
            (1, 99),
            Instant::now() + Duration::from_secs(30),
            &lost,
            &cancel_accept,
        )
        .err()
        .expect("accept must abort on cancellation");
        trigger_thread.join().unwrap();
        assert!(
            began.elapsed() < Duration::from_millis(500),
            "Leader::accept took {:?} to abort on cancel",
            began.elapsed()
        );
        assert!(
            format!("{err:#}").contains("cancelled"),
            "unexpected accept error: {err:#}"
        );

        let (leader, _member, _requests, _l_lost, _m_lost) = connect_pair(100);
        let cancel_agree = Arc::new(CancelSignal::default());
        let leader_peers = Peers::leader(Arc::new(leader), Arc::clone(&cancel_agree));
        let trigger_agree = Arc::clone(&cancel_agree);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            trigger_agree.trigger();
        });
        let began = Instant::now();
        let err = leader_peers
            .agree(1_u32, |parts| parts.into_iter().sum::<u32>())
            .expect_err("agree must abort immediately when cancelled");
        trigger.join().unwrap();
        assert!(
            began.elapsed() < Duration::from_millis(500),
            "Peers::agree took {:?} to abort on cancel",
            began.elapsed()
        );
        assert!(err.cancelled);
    }
}
