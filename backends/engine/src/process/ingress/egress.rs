//! The process's outbound connections: what its packages dial, send, receive and hang up
//! (`registry::Egress`, lent to every host through the base's object table,
//! `crate::stats::objects`), carried to the leader daemon on the process interface.
//!
//! Each call of a package is one ask (`Report::dial`, `send`, `receive`, `hangup`) numbered by
//! this process, which the daemon carries out over its `Connections` machine and answers with the
//! command of the same number (`Command::dialed`, `sent`, `received`, `hung_up`). The asking
//! thread (a scheduler's, the probes', a handler's) writes its ask on the interface's write half
//! itself and waits for its answer, which the interface's reader hands it directly: neither
//! passes through the control thread, so a package the control thread runs may dial too. A wait
//! is bounded by what the calling instance's deadline leaves, which the base charges the call
//! with (`registry::Egress`).
//!
//! A link that agreed on a version before `proto::CONNECTIONS` carries no ask: every dial then
//! fails, stating so.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crossbeam_channel::Sender;
use proto::process::{
    Accept, Dial, Hangup, Listen, Receive, Report, Send, Unlisten, Upstream, command, report,
    upstream,
};
use service::{Connection, lock};

/// Bounded non-blocking writer handle for the daemon process interface.
///
/// Control-thread reports and package outbound connection asks enqueue onto a dedicated writer
/// thread so a slow socket write on an outbound ask never blocks `MainProcess::report` heartbeats
/// and frames never interleave on the wire.
#[derive(Clone)]
pub(crate) struct ProcessLink {
    inner: Arc<ProcessLinkInner>,
}

enum LinkOp {
    Send {
        frame: Box<Upstream>,
        reply: Option<Sender<Result<(), String>>>,
    },
    Replace(Connection),
    Close,
    Shutdown,
}

struct ProcessLinkInner {
    tx: Option<Sender<LinkOp>>,
    connected: std::sync::atomic::AtomicBool,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for ProcessLinkInner {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(LinkOp::Shutdown);
            drop(tx);
        }
        if let Some(handle) = lock(&self.thread).take() {
            let _ = handle.join();
        }
    }
}

impl ProcessLink {
    /// Maximum frames buffered on the process link before callers experience backpressure.
    const QUEUE_CAPACITY: usize = 256;

    /// Creates a live process link backed by a dedicated writer thread owning `connection`.
    ///
    /// # Errors
    ///
    /// Fails if the writer OS thread cannot be spawned.
    pub(crate) fn new(connection: Connection) -> std::io::Result<Self> {
        let (tx, rx) = crossbeam_channel::bounded::<LinkOp>(Self::QUEUE_CAPACITY);
        let handle = std::thread::Builder::new()
            .name("process-link-writer".to_owned())
            .spawn(move || {
                let mut active: Option<Connection> = Some(connection);
                while let Ok(op) = rx.recv() {
                    match op {
                        LinkOp::Send { frame, reply } => {
                            let outcome = match active.as_mut() {
                                Some(conn) => conn
                                    .deliver(frame.as_ref())
                                    .map_err(|error| format!("writing process interface: {error}")),
                                None => {
                                    Err("the daemon closed this engine's process interface"
                                        .to_owned())
                                }
                            };
                            if let Some(reply) = reply {
                                let _ = reply.send(outcome);
                            } else if let Err(error) = outcome {
                                tracing::warn!(%error, "reporting to the daemon failed");
                            }
                        }
                        LinkOp::Replace(next) => {
                            if let Some(previous) = active.replace(next) {
                                previous.shutdown();
                            }
                        }
                        LinkOp::Close => {
                            active = None;
                        }
                        LinkOp::Shutdown => {
                            break;
                        }
                    }
                }
                if let Some(conn) = active.take() {
                    conn.shutdown();
                }
            })?;
        Ok(Self {
            inner: Arc::new(ProcessLinkInner {
                tx: Some(tx),
                connected: std::sync::atomic::AtomicBool::new(true),
                thread: Mutex::new(Some(handle)),
            }),
        })
    }

    /// Whether the link currently holds an active daemon connection.
    pub(crate) fn is_connected(&self) -> bool {
        self.inner.connected.load(Ordering::Acquire)
    }

    /// Enqueues a control-plane report frame without blocking on socket I/O.
    pub(crate) fn send_report(&self, report: Report) {
        if !self.is_connected() {
            tracing::debug!("the process interface closed; a report goes nowhere");
            return;
        }
        let Some(tx) = self.inner.tx.as_ref() else {
            return;
        };
        let frame = Box::new(Upstream {
            kind: Some(upstream::Kind::Report(report)),
        });
        if let Err(error) = tx.try_send(LinkOp::Send { frame, reply: None }) {
            tracing::warn!(%error, "dropping daemon report because the process-link queue is full or closed");
        }
    }

    /// Sends an ask frame and waits up to `timeout` (when non-zero) for the socket write outcome.
    fn send_ask(&self, frame: Upstream, timeout: Duration) -> Result<(), String> {
        if !self.is_connected() {
            return Err("the daemon closed this engine's process interface".to_owned());
        }
        let Some(tx) = self.inner.tx.as_ref() else {
            return Err("the process-link writer has shut down".to_owned());
        };
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        let op = LinkOp::Send {
            frame: Box::new(frame),
            reply: Some(done_tx),
        };
        if timeout.is_zero() {
            tx.try_send(op)
                .map_err(|_| "the process-link writer queue is full or closed".to_owned())?;
            return Ok(());
        }
        tx.send_timeout(op, timeout)
            .map_err(|_| "timed out queuing outbound ask on the process interface".to_owned())?;
        done_rx
            .recv_timeout(timeout)
            .map_err(|_| "timed out writing outbound ask on the process interface".to_owned())?
    }

    /// Replaces the underlying daemon connection on reconnect and shuts down the previous one.
    pub(crate) fn replace(&self, next: Connection) {
        self.inner.connected.store(true, Ordering::Release);
        if let Some(tx) = self.inner.tx.as_ref() {
            let _ = tx.send(LinkOp::Replace(next));
        }
    }

    /// Marks the link closed after the daemon's read half ended.
    pub(crate) fn close(&self) {
        self.inner.connected.store(false, Ordering::Release);
        if let Some(tx) = self.inner.tx.as_ref() {
            let _ = tx.try_send(LinkOp::Close);
        }
    }

    /// Shuts down the active connection cleanly during engine exit and joins the writer thread.
    pub(crate) fn shutdown(&self) {
        self.inner.connected.store(false, Ordering::Release);
        if let Some(tx) = self.inner.tx.as_ref() {
            let _ = tx.send(LinkOp::Shutdown);
        }
        if let Some(handle) = lock(&self.inner.thread).take() {
            let _ = handle.join();
        }
    }
}

/// Process-wide slot-aware [`registry::Egress`] multiplexer installed once into
/// [`crate::stats::install_egress`]. Each [`EpochSlot`](crate::process::control) registers its own
/// [`Relay`] via [`register`] and enters [`enter`] on its slot threads so multiple co-resident
/// epochs never overwrite each other's outbound egress link and a retiring slot cleanly unregisters
/// without disrupting surviving slots.
struct MultiplexRelay {
    slots: Mutex<Vec<(u64, Arc<Relay>)>>,
}

static MUX: OnceLock<Arc<MultiplexRelay>> = OnceLock::new();
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CURRENT_RELAY: RefCell<Option<Arc<Relay>>> = const { RefCell::new(None) };
}

impl MultiplexRelay {
    fn global() -> &'static Arc<Self> {
        MUX.get_or_init(|| {
            let mux = Arc::new(Self {
                slots: Mutex::new(Vec::new()),
            });
            let egress: Arc<dyn registry::Egress> = Arc::clone(&mux) as Arc<dyn registry::Egress>;
            crate::stats::install_egress(egress);
            mux
        })
    }

    fn resolve(&self) -> Result<Arc<Relay>, String> {
        if let Some(local) = CURRENT_RELAY.with(|cell| cell.borrow().clone()) {
            return Ok(local);
        }
        let slots = lock(&self.slots);
        match slots.as_slice() {
            [(_, relay)] => Ok(Arc::clone(relay)),
            [] => Err("no active engine slot registered an outbound egress relay".to_owned()),
            _ => Err(
                "multiple engine slots are active without a bound thread-local egress scope"
                    .to_owned(),
            ),
        }
    }
}

impl registry::Egress for MultiplexRelay {
    fn dial(&self, address: &str, timeout: Duration) -> Result<u64, String> {
        self.resolve()?.dial(address, timeout)
    }

    fn send(&self, connection: u64, bytes: &[u8], timeout: Duration) -> Result<(), String> {
        self.resolve()?.send(connection, bytes, timeout)
    }

    fn receive(
        &self,
        connection: u64,
        max_bytes: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        self.resolve()?.receive(connection, max_bytes, timeout)
    }

    fn hangup(&self, connection: u64, timeout: Duration) -> Result<(), String> {
        self.resolve()?.hangup(connection, timeout)
    }

    fn listen(&self, address: &str, timeout: Duration) -> Result<u64, String> {
        self.resolve()?.listen(address, timeout)
    }

    fn accept(&self, listener: u64, timeout: Duration) -> Result<Option<u64>, String> {
        self.resolve()?.accept(listener, timeout)
    }

    fn unlisten(&self, listener: u64, timeout: Duration) -> Result<(), String> {
        self.resolve()?.unlisten(listener, timeout)
    }
}

/// RAII registration keeping one epoch slot's [`Relay`] active in the process egress multiplexer
/// until the slot shuts down.
pub(crate) struct EgressRegistration {
    token: u64,
}

impl Drop for EgressRegistration {
    fn drop(&mut self) {
        if let Some(mux) = MUX.get() {
            lock(&mux.slots).retain(|(token, _)| *token != self.token);
        }
    }
}

/// Thread-local RAII guard routing outbound egress calls on the current thread to a specific slot's
/// [`Relay`].
pub(crate) struct EgressScope {
    previous: Option<Arc<Relay>>,
}

impl Drop for EgressScope {
    fn drop(&mut self) {
        let prev = self.previous.take();
        CURRENT_RELAY.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Registers an epoch slot's `relay` in the process-wide slot-aware egress multiplexer and returns
/// an RAII guard that unregisters it when the slot exits.
pub(crate) fn register(relay: Arc<Relay>) -> EgressRegistration {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mux = MultiplexRelay::global();
    lock(&mux.slots).push((token, relay));
    EgressRegistration { token }
}

/// Scopes outbound egress calls made on the current thread to `relay` until the returned guard
/// drops.
pub(crate) fn enter(relay: Arc<Relay>) -> EgressScope {
    let previous = CURRENT_RELAY.with(|cell| cell.borrow_mut().replace(relay));
    EgressScope { previous }
}

/// The asks waiting for their answers, by number, and the number the next ask takes.
#[derive(Default)]
struct Waiting {
    next: u64,
    answers: BTreeMap<u64, Sender<command::Kind>>,
}

/// The process interface's carrier of its packages' outbound connection asks.
pub(crate) struct Relay {
    link: ProcessLink,
    /// Whether the interface agreed on `proto::CONNECTIONS` or later.
    speaks: bool,
    /// Whether the interface agreed on `proto::LISTENERS` or later: whether it carries listener
    /// asks.
    listens: bool,
    waiting: Mutex<Waiting>,
}

impl Relay {
    /// The relay of the interface whose write half is `link` and which agreed on `agreed`.
    pub(crate) fn new(link: ProcessLink, agreed: proto::Version) -> Self {
        Self {
            link,
            speaks: agreed.0 >= proto::CONNECTIONS,
            listens: agreed.0 >= proto::LISTENERS,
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
        if !self.speaks {
            return Err(format!(
                "the daemon's process interface agreed on a version before {}, which carries no \
                 outbound connection",
                proto::CONNECTIONS
            ));
        }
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
        self.listening()?;
        let address = address.to_owned();
        match self.ask(|id| report::Kind::Listen(Listen { id, address }), timeout)? {
            command::Kind::Listened(listened) => {
                outcome(listened.error).map(|()| listened.listener)
            }
            other => Err(format!("the daemon answered a listen with {other:?}")),
        }
    }

    fn accept(&self, listener: u64, timeout: Duration) -> Result<Option<u64>, String> {
        self.listening()?;
        match self.ask(|id| report::Kind::Accept(Accept { id, listener }), timeout)? {
            // Connection identities start at 1: 0 states that none waits.
            command::Kind::Accepted(accepted) => outcome(accepted.error)
                .map(|()| (accepted.connection != 0).then_some(accepted.connection)),
            other => Err(format!("the daemon answered an accept with {other:?}")),
        }
    }

    fn unlisten(&self, listener: u64, timeout: Duration) -> Result<(), String> {
        self.listening()?;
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

impl Relay {
    /// Refuses a listener ask on an interface that agreed on a version before
    /// `proto::LISTENERS`, whose daemon would not read it.
    fn listening(&self) -> Result<(), String> {
        if self.listens {
            Ok(())
        } else {
            Err(format!(
                "the daemon's process interface agreed on a version before {}, which carries no \
                 listener",
                proto::LISTENERS
            ))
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

    /// A relay over one end of a process interface that agreed on `version`, with its reader
    /// handing the control thread's commands to the returned inbox, and the daemon's end.
    fn relay(version: u32) -> (Arc<Relay>, crossbeam_channel::Receiver<Input>, Connection) {
        let (engine, daemon) = UnixStream::pair().unwrap();
        let engine = Connection::new(engine).unwrap();
        let link = ProcessLink::new(engine.writer().unwrap()).unwrap();
        let relay = Arc::new(Relay::new(link, proto::Version(version)));
        let (inbox, commands) = crossbeam_channel::unbounded();
        daemon::read_commands(0, engine, inbox, Arc::clone(&relay)).unwrap();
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
        let (relay, commands, mut daemon) = relay(proto::CONNECTIONS);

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
    /// answers nothing. A link of a version before `CONNECTIONS` asks nothing.
    #[test]
    fn an_unanswered_ask_fails_at_its_bound_and_an_old_link_asks_nothing() {
        let (asker, _commands, mut daemon) = relay(proto::CONNECTIONS);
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

        let (old, _commands, mut daemon) = relay(proto::SERIES);
        assert!(
            old.dial("127.0.0.1:5557", Duration::from_secs(1))
                .unwrap_err()
                .contains("version")
        );
        assert!(
            daemon
                .recv::<Upstream>(Duration::from_millis(100))
                .unwrap()
                .is_none()
        );
    }

    /// Co-resident epoch slots isolate their egress relays via `enter()` and unregister cleanly on
    /// exit without breaking surviving slots.
    #[test]
    fn multiplex_relay_isolates_slots_and_survives_first_slot_exit() {
        let (relay1, _cmd1, mut daemon1) = relay(proto::CONNECTIONS);
        let (relay2, _cmd2, mut daemon2) = relay(proto::CONNECTIONS);

        let reg1 = register(Arc::clone(&relay1));
        let reg2 = register(Arc::clone(&relay2));
        let mux = MultiplexRelay::global();

        // Thread scoped to slot 1 routes strictly to daemon1 even after slot 2 registered.
        let t1 = std::thread::spawn({
            let r1 = Arc::clone(&relay1);
            move || {
                let _scope = enter(r1);
                MultiplexRelay::global().dial("10.0.0.1:1001", Duration::from_secs(5))
            }
        });
        let report::Kind::Dial(d1) = asked(&mut daemon1) else {
            panic!("slot 1 dial must reach daemon1");
        };
        assert_eq!(d1.address, "10.0.0.1:1001");
        answer(
            &mut daemon1,
            command::Kind::Dialed(Dialed {
                id: d1.id,
                connection: 11,
                error: String::new(),
            }),
        );
        assert_eq!(t1.join().unwrap(), Ok(11));

        // An unscoped thread while multiple slots are active must fail loudly rather than
        // silently routing to the last registered slot.
        let unscoped = std::thread::spawn({
            let mux = Arc::clone(mux);
            move || mux.dial("10.0.0.9:9999", Duration::from_secs(1))
        })
        .join()
        .unwrap();
        assert!(
            unscoped
                .unwrap_err()
                .contains("multiple engine slots are active"),
            "multi-slot unscoped dial must refuse instead of misrouting"
        );

        // Retiring slot 1 leaves slot 2 as the sole slot; unscoped resolution now unambiguously
        // targets slot 2.
        drop(reg1);
        let t2 = std::thread::spawn(move || mux.dial("10.0.0.2:2002", Duration::from_secs(5)));
        let report::Kind::Dial(d2) = asked(&mut daemon2) else {
            panic!("surviving slot 2 dial must reach daemon2");
        };
        assert_eq!(d2.address, "10.0.0.2:2002");
        answer(
            &mut daemon2,
            command::Kind::Dialed(Dialed {
                id: d2.id,
                connection: 22,
                error: String::new(),
            }),
        );
        assert_eq!(t2.join().unwrap(), Ok(22));
        drop(reg2);
    }
}
