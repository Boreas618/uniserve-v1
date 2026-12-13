//! The process's outbound connections: what its packages dial, send, receive and hang up
//! (`registry::Egress`, lent to every host through the epoch's [`crate::stats::Store::objects`]),
//! carried to the leader daemon on the process interface.
//!
//! Each call of a package is one ask (`Report::dial`, `send`, `receive`, `hangup`, `listen`,
//! `accept`, `unlisten`) numbered by this process, which the daemon carries out over its
//! `Connections` machine and answers with the command of the same number (`Command::dialed`,
//! `sent`, `received`, `hung_up`, `listened`, `accepted`, `unlistened`). The asking thread (a
//! scheduler's, the probes', a handler's) writes its ask on the interface's write half itself and
//! waits for its answer, which the interface's reader hands it directly: neither passes through
//! the control thread, so a package the control thread runs may dial too. A wait is bounded by
//! what the calling instance's deadline leaves, which the base charges the call with
//! (`registry::Egress`).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::Sender;
use proto::process::{
    Accept, Dial, Hangup, Listen, Receive, Report, Send, Unlisten, Upstream, command, report,
    upstream,
};
use service::{Connection, lock};

/// Writer handle for the daemon process interface separating reliable lifecycle reports from
/// bounded droppable telemetry and outbound package asks.
///
/// Lifecycle state transitions, update results, and fault reports travel on a dedicated reliable
/// control channel drained ahead of telemetry and package asks so telemetry bursts or ask
/// backpressure never drop or crowd out daemon-visible state transitions (`Prepared`, `Switched`,
/// `Committed`, `RolledBack`, `Parked`, `Serving`, `Drained`, `Fault`, `Stalled`, `Shrunk`).
#[derive(Clone)]
pub(crate) struct DaemonLink {
    inner: Arc<ProcessLinkInner>,
}

enum ControlOp {
    Report(Box<Upstream>),
    Replace(Connection),
    Close,
    Shutdown,
}

enum TrafficOp {
    Telemetry(Box<Upstream>),
    Ask {
        frame: Box<Upstream>,
        reply: Sender<Result<(), String>>,
    },
}

struct LinkSenders {
    control: Sender<ControlOp>,
    traffic: Sender<TrafficOp>,
}

struct ProcessLinkInner {
    senders: Option<LinkSenders>,
    connected: std::sync::atomic::AtomicBool,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for ProcessLinkInner {
    fn drop(&mut self) {
        if let Some(senders) = self.senders.take() {
            let _ = senders.control.send(ControlOp::Shutdown);
            drop(senders);
        }
        if let Some(handle) = lock(&self.thread).take() {
            let _ = handle.join();
        }
    }
}

/// Whether `report` is advisory telemetry that may be dropped when the bounded traffic queue is
/// full, rather than a lifecycle/update/fault transition that must be delivered reliably.
fn is_telemetry(report: &Report) -> bool {
    match report.kind.as_ref() {
        Some(report::Kind::Warming(_) | report::Kind::NonFiniteLogits(_)) => true,
        Some(
            report::Kind::Prepared(_)
            | report::Kind::PrepareFailed(_)
            | report::Kind::Switched(_)
            | report::Kind::Committed(_)
            | report::Kind::RolledBack(_)
            | report::Kind::Parked(_)
            | report::Kind::Serving(_)
            | report::Kind::Drained(_)
            | report::Kind::Stalled(_)
            | report::Kind::Fault(_)
            | report::Kind::ScheduleRolledBack(_)
            | report::Kind::Shrunk(_)
            | report::Kind::Dial(_)
            | report::Kind::Send(_)
            | report::Kind::Receive(_)
            | report::Kind::Hangup(_)
            | report::Kind::Listen(_)
            | report::Kind::Accept(_)
            | report::Kind::Unlisten(_),
        )
        | None => false,
    }
}

fn deliver_frame(active: Option<&mut Connection>, frame: &Upstream) -> Result<(), String> {
    match active {
        Some(conn) => conn
            .deliver(frame)
            .map_err(|error| format!("writing process interface: {error}")),
        None => Err("the daemon closed this engine's process interface".to_owned()),
    }
}

fn deliver_report(active: Option<&mut Connection>, frame: &Upstream) {
    if let Err(error) = deliver_frame(active, frame) {
        tracing::warn!(%error, "reporting to the daemon failed");
    }
}

impl DaemonLink {
    /// Maximum droppable telemetry and outbound ask frames buffered before callers experience
    /// drops (telemetry) or backpressure (asks).
    const QUEUE_CAPACITY: usize = 256;

    /// Creates a live process link backed by a dedicated writer thread owning `connection`.
    ///
    /// # Errors
    ///
    /// Fails if the writer OS thread cannot be spawned.
    pub(crate) fn new(connection: Connection) -> std::io::Result<Self> {
        let (control_tx, control_rx) = crossbeam_channel::unbounded::<ControlOp>();
        let (traffic_tx, traffic_rx) =
            crossbeam_channel::bounded::<TrafficOp>(Self::QUEUE_CAPACITY);
        let handle = std::thread::Builder::new()
            .name("process-link-writer".to_owned())
            .spawn(move || {
                let mut active: Option<Connection> = Some(connection);
                let mut traffic_open = true;
                let handle_control = |op: Result<ControlOp, crossbeam_channel::RecvError>,
                                      active: &mut Option<Connection>|
                 -> bool {
                    match op {
                        Ok(ControlOp::Report(frame)) => {
                            deliver_report(active.as_mut(), frame.as_ref());
                            true
                        }
                        Ok(ControlOp::Replace(next)) => {
                            if let Some(previous) = active.replace(next) {
                                previous.shutdown();
                            }
                            true
                        }
                        Ok(ControlOp::Close) => {
                            *active = None;
                            true
                        }
                        Ok(ControlOp::Shutdown) | Err(_) => false,
                    }
                };
                loop {
                    if traffic_open {
                        // Drain reliable control/lifecycle frames strictly ahead of telemetry and
                        // outbound package asks so a burst on the bounded traffic channel never
                        // starves or drops daemon-visible state transitions.
                        crossbeam_channel::select_biased! {
                            recv(control_rx) -> op => {
                                if !handle_control(op, &mut active) {
                                    break;
                                }
                            }
                            recv(traffic_rx) -> op => match op {
                                Ok(TrafficOp::Telemetry(frame)) => {
                                    deliver_report(active.as_mut(), frame.as_ref());
                                }
                                Ok(TrafficOp::Ask { frame, reply }) => {
                                    let outcome = deliver_frame(active.as_mut(), frame.as_ref());
                                    let _ = reply.send(outcome);
                                }
                                Err(_) => {
                                    traffic_open = false;
                                }
                            },
                        }
                    } else if !handle_control(control_rx.recv(), &mut active) {
                        break;
                    }
                }
                if let Some(conn) = active.take() {
                    conn.shutdown();
                }
            })?;
        Ok(Self {
            inner: Arc::new(ProcessLinkInner {
                senders: Some(LinkSenders {
                    control: control_tx,
                    traffic: traffic_tx,
                }),
                connected: std::sync::atomic::AtomicBool::new(true),
                thread: Mutex::new(Some(handle)),
            }),
        })
    }

    /// Whether the link currently holds an active daemon connection.
    pub(crate) fn is_connected(&self) -> bool {
        self.inner.connected.load(Ordering::Acquire)
    }

    /// Enqueues a daemon report without blocking on socket I/O.
    ///
    /// Advisory telemetry (`Warming`, `NonFiniteLogits`) rides the bounded traffic queue and is
    /// dropped if full; lifecycle state transitions, update results, and faults ride the
    /// reliable control queue so telemetry bursts can never drop them.
    pub(crate) fn send_report(&self, report: Report) {
        if !self.is_connected() {
            tracing::debug!("the process interface closed; a report goes nowhere");
            return;
        }
        let Some(senders) = self.inner.senders.as_ref() else {
            return;
        };
        let telemetry = is_telemetry(&report);
        let frame = Box::new(Upstream {
            kind: Some(upstream::Kind::Report(report)),
        });
        if telemetry {
            if let Err(error) = senders.traffic.try_send(TrafficOp::Telemetry(frame)) {
                tracing::warn!(
                    %error,
                    "dropping telemetry report because the process-link traffic queue is full or closed"
                );
            }
        } else if let Err(error) = senders.control.send(ControlOp::Report(frame)) {
            tracing::warn!(%error, "the process-link writer stopped before taking a lifecycle report");
        }
    }

    /// Enqueues a cluster-wide GPU collective lease request on the reliable control channel so
    /// telemetry bursts or outbound ask backpressure never delay or drop lease handshakes.
    pub(crate) fn send_collective_lease(
        &self,
        request: proto::process::CollectiveLeaseRequest,
    ) -> Result<(), String> {
        if !self.is_connected() {
            return Err("the daemon closed this engine's process interface".to_owned());
        }
        let Some(senders) = self.inner.senders.as_ref() else {
            return Err("the process-link writer has shut down".to_owned());
        };
        let frame = Box::new(Upstream {
            kind: Some(upstream::Kind::CollectiveLease(request)),
        });
        senders
            .control
            .send(ControlOp::Report(frame))
            .map_err(|_| "the process-link writer stopped before taking a lease request".to_owned())
    }

    /// Sends an ask frame and waits up to `timeout` (when non-zero) for the socket write outcome.
    fn send_ask(&self, frame: Upstream, timeout: Duration) -> Result<(), String> {
        if !self.is_connected() {
            return Err("the daemon closed this engine's process interface".to_owned());
        }
        let Some(senders) = self.inner.senders.as_ref() else {
            return Err("the process-link writer has shut down".to_owned());
        };
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        let op = TrafficOp::Ask {
            frame: Box::new(frame),
            reply: done_tx,
        };
        if timeout.is_zero() {
            senders
                .traffic
                .try_send(op)
                .map_err(|_| "the process-link writer queue is full or closed".to_owned())?;
            return Ok(());
        }
        senders
            .traffic
            .send_timeout(op, timeout)
            .map_err(|_| "timed out queuing outbound ask on the process interface".to_owned())?;
        done_rx
            .recv_timeout(timeout)
            .map_err(|_| "timed out writing outbound ask on the process interface".to_owned())?
    }

    /// Replaces the underlying daemon connection on reconnect and shuts down the previous one.
    pub(crate) fn replace(&self, next: Connection) {
        self.inner.connected.store(true, Ordering::Release);
        if let Some(senders) = self.inner.senders.as_ref() {
            let _ = senders.control.send(ControlOp::Replace(next));
        }
    }

    /// Marks the link closed after the daemon's read half ended.
    pub(crate) fn close(&self) {
        self.inner.connected.store(false, Ordering::Release);
        if let Some(senders) = self.inner.senders.as_ref() {
            let _ = senders.control.send(ControlOp::Close);
        }
    }

    /// Shuts down the active connection cleanly during engine exit and joins the writer thread.
    pub(crate) fn shutdown(&self) {
        self.inner.connected.store(false, Ordering::Release);
        if let Some(senders) = self.inner.senders.as_ref() {
            let _ = senders.control.send(ControlOp::Shutdown);
        }
        if let Some(handle) = lock(&self.inner.thread).take() {
            let _ = handle.join();
        }
    }
}

/// The asks waiting for their answers, by number, and the number the next ask takes.
#[derive(Default)]
struct Waiting {
    next: u64,
    answers: BTreeMap<u64, Sender<command::Kind>>,
}

/// The process interface's carrier of its packages' outbound connection asks.
pub(crate) struct Relay {
    link: DaemonLink,
    waiting: Mutex<Waiting>,
}

impl Relay {
    /// The relay of the interface whose write half is `link`.
    pub(crate) fn new(link: DaemonLink) -> Self {
        Self {
            link,
            waiting: Mutex::new(Waiting::default()),
        }
    }

    /// Hands `kind`, a command the interface's reader read, to the ask it answers. Returns it
    /// back when it answers no ask (it is the control thread's, or its ask stopped waiting).
    pub(crate) fn answer(&self, kind: command::Kind) -> Option<command::Kind> {
        let id = match &kind {
            command::Kind::Dialed(dialed) => dialed.id,
            command::Kind::Sent(sent) => sent.id,
            command::Kind::Received(received) => received.id,
            command::Kind::HungUp(hung_up) => hung_up.id,
            command::Kind::Listened(listened) => listened.id,
            command::Kind::Accepted(accepted) => accepted.id,
            command::Kind::Unlistened(unlistened) => unlistened.id,
            _ => return Some(kind),
        };
        let Some(waiter) = lock(&self.waiting).answers.remove(&id) else {
            tracing::debug!(id, "an outbound connection answer no ask waits for");
            return None;
        };
        let _ = waiter.send(kind);
        None
    }

    /// Writes the ask `ask` makes of its number and waits at most `timeout` for its answer; a
    /// zero `timeout` writes it and waits for nothing.
    fn ask(
        &self,
        ask: impl FnOnce(u64) -> report::Kind,
        timeout: Duration,
    ) -> Result<command::Kind, String> {
        let (answer, answered) = crossbeam_channel::bounded(1);
        let id = {
            let mut waiting = lock(&self.waiting);
            let id = waiting.next;
            waiting.next += 1;
            if !timeout.is_zero() {
                waiting.answers.insert(id, answer);
            }
            id
        };

        let frame = Upstream {
            kind: Some(upstream::Kind::Report(Report {
                kind: Some(ask(id)),
            })),
        };
        let written = self
            .link
            .send_ask(frame, timeout)
            .map_err(|error| format!("asking the daemon: {error}"));
        if let Err(error) = written {
            lock(&self.waiting).answers.remove(&id);
            return Err(error);
        }
        if timeout.is_zero() {
            return Err("the ask waits for no answer".to_owned());
        }

        answered.recv_timeout(timeout).map_err(|_| {
            lock(&self.waiting).answers.remove(&id);
            format!(
                "the daemon did not answer within {} ms",
                timeout.as_millis()
            )
        })
    }
}

/// The error of an answer: empty when the daemon carried the ask out.
fn outcome(error: String) -> Result<(), String> {
    if error.is_empty() { Ok(()) } else { Err(error) }
}

impl registry::Egress for Relay {
    fn dial(&self, address: &str, timeout: Duration) -> Result<u64, String> {
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let address = address.to_owned();
        match self.ask(
            |id| {
                report::Kind::Dial(Dial {
                    id,
                    address,
                    timeout_ms,
                })
            },
            timeout,
        )? {
            command::Kind::Dialed(dialed) => outcome(dialed.error).map(|()| dialed.connection),
            other => Err(format!("the daemon answered a dial with {other:?}")),
        }
    }

    fn send(&self, connection: u64, bytes: &[u8], timeout: Duration) -> Result<(), String> {
        let bytes = bytes.to_vec();
        match self.ask(
            |id| {
                report::Kind::Send(Send {
                    id,
                    connection,
                    bytes,
                })
            },
            timeout,
        )? {
            command::Kind::Sent(sent) => outcome(sent.error),
            other => Err(format!("the daemon answered a send with {other:?}")),
        }
    }

    fn receive(
        &self,
        connection: u64,
        max_bytes: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        match self.ask(
            |id| {
                report::Kind::Receive(Receive {
                    id,
                    connection,
                    max_bytes: u64::from(max_bytes),
                })
            },
            timeout,
        )? {
            command::Kind::Received(received) => outcome(received.error).map(|()| received.bytes),
            other => Err(format!("the daemon answered a receive with {other:?}")),
        }
    }

    fn hangup(&self, connection: u64, timeout: Duration) -> Result<(), String> {
        match self.ask(
            |id| report::Kind::Hangup(Hangup { id, connection }),
            timeout,
        ) {
            Ok(command::Kind::HungUp(hung_up)) => outcome(hung_up.error),
            Ok(other) => Err(format!("the daemon answered a hangup with {other:?}")),
            // A hangup the instance's end asks waits for nothing: its ask is written.
            Err(_) if timeout.is_zero() => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn listen(&self, address: &str, timeout: Duration) -> Result<u64, String> {
        let address = address.to_owned();
        match self.ask(|id| report::Kind::Listen(Listen { id, address }), timeout)? {
            command::Kind::Listened(listened) => {
                outcome(listened.error).map(|()| listened.listener)
            }
            other => Err(format!("the daemon answered a listen with {other:?}")),
        }
    }

    fn accept(&self, listener: u64, timeout: Duration) -> Result<Option<u64>, String> {
        match self.ask(|id| report::Kind::Accept(Accept { id, listener }), timeout)? {
            // Connection identities start at 1: 0 states that none waits.
            command::Kind::Accepted(accepted) => outcome(accepted.error)
                .map(|()| (accepted.connection != 0).then_some(accepted.connection)),
            other => Err(format!("the daemon answered an accept with {other:?}")),
        }
    }

    fn unlisten(&self, listener: u64, timeout: Duration) -> Result<(), String> {
        match self.ask(
            |id| report::Kind::Unlisten(Unlisten { id, listener }),
            timeout,
        ) {
            Ok(command::Kind::Unlistened(unlistened)) => outcome(unlistened.error),
            Ok(other) => Err(format!("the daemon answered an unlisten with {other:?}")),
            // A release the instance's end asks waits for nothing: its ask is written.
            Err(_) if timeout.is_zero() => Ok(()),
            Err(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;

    use proto::process::{Dialed, Downstream, Event, Upstream, downstream, event, upstream};
    use registry::Egress as _;

    use super::*;
    use crate::process::control::{Input, daemon};

    /// A relay over one end of a process interface, with its reader handing the control thread's
    /// commands to the returned inbox, and the daemon's end.
    fn relay() -> (Arc<Relay>, crossbeam_channel::Receiver<Input>, Connection) {
        let (engine, daemon) = UnixStream::pair().unwrap();
        let engine = Connection::new(engine).unwrap();
        let link = DaemonLink::new(engine.writer().unwrap()).unwrap();
        let relay = Arc::new(Relay::new(link));
        let (inbox, commands) = crossbeam_channel::unbounded();
        daemon::read_commands(0, engine, inbox, Arc::clone(&relay), None).unwrap();
        (relay, commands, Connection::new(daemon).unwrap())
    }

    /// The next ask the daemon's end read.
    fn asked(daemon: &mut Connection) -> report::Kind {
        let upstream = daemon
            .recv::<Upstream>(Duration::from_secs(5))
            .unwrap()
            .expect("an ask arrives");
        match upstream.kind {
            Some(upstream::Kind::Report(Report { kind: Some(kind) })) => kind,
            other => panic!("expected a report, got {other:?}"),
        }
    }

    /// Answers on the daemon's end with `kind`.
    fn answer(daemon: &mut Connection, kind: command::Kind) {
        daemon
            .deliver(&Downstream {
                kind: Some(downstream::Kind::Event(Event {
                    kind: Some(event::Kind::Command(proto::process::Command {
                        kind: Some(kind),
                    })),
                })),
            })
            .unwrap();
    }

    /// A package's dial, send, receive and hangup each reach the daemon as an ask of its own
    /// number and return the daemon's answer of that number; a refusal is the call's error, and
    /// a command that answers no ask reaches the control thread.
    #[test]
    fn each_call_returns_the_answer_of_its_ask() {
        let (relay, commands, mut daemon) = relay();

        let dialing = std::thread::spawn({
            let relay = Arc::clone(&relay);
            move || relay.dial("127.0.0.1:5557", Duration::from_secs(5))
        });
        let report::Kind::Dial(dial) = asked(&mut daemon) else {
            panic!("a dial is asked");
        };
        assert_eq!(dial.address, "127.0.0.1:5557");
        assert!(dial.timeout_ms > 0 && dial.timeout_ms <= 5_000);
        // A command of the control thread's goes on to it, past the waiting ask.
        answer(
            &mut daemon,
            command::Kind::Pause(proto::process::Pause { paused: true }),
        );
        answer(
            &mut daemon,
            command::Kind::Dialed(Dialed {
                id: dial.id,
                connection: 7,
                error: String::new(),
            }),
        );
        assert_eq!(dialing.join().unwrap(), Ok(7));
        assert!(matches!(
            commands.recv_timeout(Duration::from_secs(5)),
            Ok(Input::Command(0, Some(command))) if matches!(command.kind, Some(command::Kind::Pause(_)))
        ));

        let receiving = std::thread::spawn({
            let relay = Arc::clone(&relay);
            move || relay.receive(7, 64, Duration::from_secs(5))
        });
        let report::Kind::Receive(receive) = asked(&mut daemon) else {
            panic!("a receive is asked");
        };
        assert_eq!((receive.connection, receive.max_bytes), (7, 64));
        answer(
            &mut daemon,
            command::Kind::Received(proto::process::Received {
                id: receive.id,
                bytes: b"pong".to_vec(),
                error: String::new(),
            }),
        );
        assert_eq!(receiving.join().unwrap(), Ok(b"pong".to_vec()));

        let sending = std::thread::spawn({
            let relay = Arc::clone(&relay);
            move || relay.send(7, b"ping", Duration::from_secs(5))
        });
        let report::Kind::Send(send) = asked(&mut daemon) else {
            panic!("a send is asked");
        };
        assert_eq!(send.bytes, b"ping");
        answer(
            &mut daemon,
            command::Kind::Sent(proto::process::Sent {
                id: send.id,
                error: "connection 7 is closed".to_owned(),
            }),
        );
        assert_eq!(
            sending.join().unwrap(),
            Err("connection 7 is closed".to_owned())
        );

        // The instance's end hangs up without waiting.
        assert_eq!(relay.hangup(7, Duration::ZERO), Ok(()));
        assert!(matches!(
            asked(&mut daemon),
            report::Kind::Hangup(Hangup { connection: 7, .. })
        ));
    }

    /// A call whose answer does not come within its bound fails; the answer that comes later
    /// answers nothing.
    #[test]
    fn an_unanswered_ask_fails_at_its_bound() {
        let (asker, _commands, mut daemon) = relay();
        let refused = asker.dial("127.0.0.1:5557", Duration::from_millis(50));
        assert!(refused.unwrap_err().contains("did not answer"));
        let report::Kind::Dial(dial) = asked(&mut daemon) else {
            panic!("a dial is asked");
        };
        answer(
            &mut daemon,
            command::Kind::Dialed(Dialed {
                id: dial.id,
                connection: 9,
                error: String::new(),
            }),
        );
        assert!(lock(&asker.waiting).answers.is_empty());
    }

    /// Flooding the bounded telemetry queue (past `QUEUE_CAPACITY` while the peer is not yet
    /// draining the socket) may drop excess advisory telemetry reports, but must never drop or
    /// crowd out lifecycle state transitions (`Serving`, `Prepared`, `RolledBack`, `Drained`).
    #[test]
    fn lifecycle_reports_are_never_dropped_when_telemetry_floods_the_queue() {
        let (engine, daemon) = UnixStream::pair().unwrap();
        let link = DaemonLink::new(Connection::new(engine).unwrap()).unwrap();
        let mut daemon = Connection::new(daemon).unwrap();

        // Enqueue far more advisory telemetry reports than `QUEUE_CAPACITY` before the daemon
        // reads any frame, saturating the bounded traffic queue.
        let flood = DaemonLink::QUEUE_CAPACITY * 4;
        for index in 0..flood {
            link.send_report(Report {
                kind: Some(report::Kind::NonFiniteLogits(
                    proto::process::NonFiniteLogits {
                        request: format!("req-{index}"),
                    },
                )),
            });
        }

        // Now send four distinct lifecycle state transitions; all four must arrive reliably.
        link.send_report(Report {
            kind: Some(report::Kind::Serving(proto::process::Serving::default())),
        });
        link.send_report(Report {
            kind: Some(report::Kind::Prepared(proto::process::Prepared {
                generation: 2,
                ..Default::default()
            })),
        });
        link.send_report(Report {
            kind: Some(report::Kind::RolledBack(proto::process::RolledBack {
                reason: "trial failed".to_owned(),
                update: 9,
            })),
        });
        link.send_report(Report {
            kind: Some(report::Kind::Drained(proto::process::Drained { epoch: 3 })),
        });
        link.shutdown();

        let mut received_lifecycle = Vec::new();
        while let Ok(Some(upstream)) = daemon.recv::<Upstream>(Duration::from_secs(5)) {
            if let Some(upstream::Kind::Report(Report { kind: Some(kind) })) = upstream.kind {
                match kind {
                    report::Kind::Serving(_) => received_lifecycle.push("serving"),
                    report::Kind::Prepared(p) if p.generation == 2 => {
                        received_lifecycle.push("prepared");
                    }
                    report::Kind::RolledBack(r) if r.update == 9 => {
                        received_lifecycle.push("rolled_back");
                    }
                    report::Kind::Drained(d) if d.epoch == 3 => {
                        received_lifecycle.push("drained");
                    }
                    report::Kind::NonFiniteLogits(_) => {}
                    other => panic!("unexpected report: {other:?}"),
                }
            }
        }
        assert_eq!(
            received_lifecycle,
            vec!["serving", "prepared", "rolled_back", "drained"],
            "every lifecycle transition must be delivered in order despite telemetry flood"
        );
    }
}
