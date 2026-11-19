//! The connections and responses in flight of one daemon, and how an exec of the daemon's
//! process stops them so its next image goes on with each.
//!
//! Every connection the daemon serves registers here for its life ([`Handoff::connection`]), and
//! every response whose body the daemon produces itself — a chat completion streamed as
//! server-sent events, one answered as a JSON body, a video artifact streamed from retained
//! media — registers while it is written ([`Handoff::register`]). An exec asks the registry to
//! pause ([`Handoff::pause`]): admissions close, each response stops at its next event boundary
//! and reports the state the next image continues from together with a descriptor of its socket,
//! and each connection between two requests reports its socket with the request bytes it read
//! ahead ([`Idle`]) and leaves it to the next image. The pause ends once no connection is in the
//! middle of a request that has no response registered yet (its head read, its handler running)
//! and every registered response answered: so every connection crosses the exec, at a request
//! boundary or at a response's event boundary.
//!
//! A response registers when its handler attaches its body, not when its request is admitted: a
//! handler that generates before it responds (the synchronous video route) has no body to hand
//! over while it runs, and the pause waits for it to respond. A response that registers while
//! the pause runs is asked to pause too.
//!
//! The round asks a response by arming its report and then raising its pause request, so a
//! response that sees the request always has a round to report to; a response is asked at most
//! once. Every report is answered: a frozen response is decided by the exec, and one dropped
//! undecided resumes here ([`FrozenStream`]).

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{Notify, oneshot, watch};
use tokio_util::sync::CancellationToken;

use proto::handoff;

/// The HTTP framing of a frozen response, as the handoff state carries it.
pub(crate) use proto::handoff::Http;

/// The current time on `CLOCK_MONOTONIC`, in nanoseconds.
///
/// The daemon records when it stopped a response's socket and its next image
/// records when it first writes there; the clock counts on across the exec,
/// so the difference is the response's pause.
pub(crate) fn now_ns() -> u64 {
    let time = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    // `CLOCK_MONOTONIC` counts from the boot, so both fields are non-negative.
    time.tv_sec.unsigned_abs() * 1_000_000_000 + time.tv_nsec.unsigned_abs()
}

/// What an exec decides about one frozen response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// No exec took the response over; write it here.
    Resume,
    /// The next image owns the response. This image ends its consumption of
    /// the request's engine stream without cancelling it (the next image takes
    /// the stream over), and never writes on the socket again.
    Adopt,
}

/// Whether this daemon admits new requests, as its connections read it.
///
/// An exec closes admissions when its pause starts, for good: the deployment's next request is
/// the next image's, and a connection that reaches a request boundary hands itself over there
/// ([`Idle`]) instead of starting a request this image would serve. A response already in flight
/// is unaffected — it is what the pause is for.
#[derive(Debug, Clone, Default)]
pub(crate) struct Admissions(CancellationToken);

impl Admissions {
    /// Whether a request may be admitted now.
    pub(crate) fn open(&self) -> bool {
        !self.0.is_cancelled()
    }

    /// Stops admitting: the deployment's next request is the next image's.
    pub(crate) fn close(&self) {
        self.0.cancel();
    }

    /// Resolves once admissions closed.
    pub(crate) async fn closed(&self) {
        self.0.cancelled().await;
    }
}

/// A connection that crossed an exec between two requests: its socket, and the request bytes it
/// read and had not parsed, which the next image reads as its own.
#[derive(Debug)]
pub(crate) struct Idle {
    pub(crate) descriptor: OwnedFd,
    pub(crate) read_ahead: Vec<u8>,
}

/// What a pause stopped: every response frozen at its event boundary, and every connection
/// between two requests.
#[derive(Debug, Default)]
pub(crate) struct Paused {
    pub(crate) streams: Vec<FrozenStream>,
    pub(crate) idle: Vec<Idle>,
}

/// One response in flight, frozen at an event boundary: everything the next
/// image needs of it besides the state and the socket, and the channel the
/// exec's decision reaches it by.
///
/// A frozen response is decided once ([`FrozenStream::decide`]); one dropped
/// undecided resumes here, so the response that waits for its decision always
/// receives one.
#[derive(Debug)]
pub(crate) struct FrozenStream {
    /// The request's identity as the deployment named it, which the pause
    /// record reports.
    pub(crate) request_id: String,
    /// When this daemon stopped the response's socket, on `CLOCK_MONOTONIC`.
    pub(crate) frozen_at_ns: u64,
    /// The state the next image continues from, with the HTTP framing the
    /// connection filled in.
    pub(crate) state: handoff::Stream,
    /// A descriptor of the response's socket: the same socket object the
    /// kernel holds the connection's bytes in.
    pub(crate) descriptor: std::os::fd::OwnedFd,
    /// Where the exec's decision is delivered, once the response reported
    /// itself ([`Registration::report`]).
    decision: Option<oneshot::Sender<Decision>>,
}

impl FrozenStream {
    /// The response `request_id` frozen now with `state`, on the socket
    /// `descriptor`.
    pub(crate) fn new(
        request_id: String,
        state: handoff::Stream,
        descriptor: std::os::fd::OwnedFd,
    ) -> Self {
        Self {
            request_id,
            frozen_at_ns: now_ns(),
            state,
            descriptor,
            decision: None,
        }
    }

    /// Delivers the exec's decision to the response. A response whose
    /// connection already ended takes none, and needs none.
    pub(crate) fn decide(mut self, decision: Decision) {
        if let Some(decided) = self.decision.take() {
            let _ = decided.send(decision);
        }
    }
}

impl Drop for FrozenStream {
    /// A frozen response nobody decided resumes here.
    fn drop(&mut self) {
        if let Some(decided) = self.decision.take() {
            let _ = decided.send(Decision::Resume);
        }
    }
}

/// What a response reports to the round that asked it.
#[derive(Debug)]
enum Report {
    /// It froze at its boundary: the next image may take it over.
    Frozen(Box<FrozenStream>),
    /// Its state cannot be frozen at its boundary; its connection ends it.
    Unhandable,
}

/// The connections and responses in flight of one daemon.
#[derive(Debug, Clone, Default)]
pub(crate) struct Handoff {
    inner: Arc<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    next: AtomicU64,
    /// Whether new requests are admitted; closed once a pause starts.
    admitting: Admissions,
    /// The responses in flight, weakly: the connection owns its registration,
    /// and the registry must not keep one alive — a response that ended has to
    /// reach `Drop` for the pause to see it go.
    streaming: Mutex<BTreeMap<u64, std::sync::Weak<Registration>>>,
    /// The connections that have neither handed themselves over nor a response the pause asks,
    /// and the connections handed over between two requests.
    connections: Mutex<Connections>,
    /// Notified when a connection hands itself over, ends, or writes a response the pause asks.
    changed: Notify,
}

#[derive(Debug, Default)]
struct Connections {
    busy: usize,
    idle: Vec<Idle>,
}

impl Handoff {
    /// A registry of a daemon that is serving.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Registers one connection for its life, from its accept: until it hands itself over at a
    /// request boundary or writes a response the pause asks, the pause waits for it.
    pub(crate) fn connection(&self) -> ConnectionState {
        service::lock(&self.inner.connections).busy += 1;
        ConnectionState {
            inner: Arc::clone(&self.inner),
            busy: true,
        }
    }

    /// Registers one response that is about to write a body this daemon can
    /// hand over.
    ///
    /// The registration leaves the registry when it is dropped, which is when
    /// the response ended on this daemon. A response registered while a pause
    /// runs is asked by it.
    pub(crate) fn register(&self) -> Arc<Registration> {
        let id = self.inner.next.fetch_add(1, Ordering::Relaxed) + 1;
        let (request, requested) = watch::channel(false);
        let registration = Arc::new(Registration {
            id,
            request,
            requested,
            registrations: Arc::downgrade(&self.inner),
            asked: AtomicBool::new(false),
            report: Mutex::new(None),
        });
        service::lock(&self.inner.streaming).insert(id, Arc::downgrade(&registration));
        registration
    }

    /// Closes admissions, asks every response in flight to stop at its next event boundary, and
    /// returns once every connection reached a boundary: the frozen responses with their
    /// sockets, and the connections between two requests.
    ///
    /// Responses that end before they freeze are not returned, and neither are responses that
    /// cannot be handed over: the connection ends such a one rather than keeping it. A
    /// connection in the middle of a request is waited for: its handler responds, and its
    /// response either registers (and is asked) or is written before the connection reaches its
    /// next request boundary.
    pub(crate) async fn pause(&self) -> Paused {
        // No connection starts a request from here on: each hands itself over at its next
        // request boundary.
        self.inner.admitting.close();
        let mut seen = BTreeSet::new();
        let mut streams = Vec::new();
        loop {
            let changed = self.inner.changed.notified();
            tokio::pin!(changed);
            // Registered before the check, so a connection that leaves the middle of its request
            // after the check wakes this wait.
            changed.as_mut().enable();
            let fresh: Vec<Arc<Registration>> = {
                let streaming = service::lock(&self.inner.streaming);
                streaming
                    .values()
                    .filter_map(std::sync::Weak::upgrade)
                    .filter(|registration| !seen.contains(&registration.id))
                    .collect()
            };
            if fresh.is_empty() {
                if service::lock(&self.inner.connections).busy == 0 {
                    let idle = std::mem::take(&mut service::lock(&self.inner.connections).idle);
                    return Paused { streams, idle };
                }
                changed.await;
                continue;
            }
            for registration in fresh {
                seen.insert(registration.id);
                let Some(answered) = registration.ask() else {
                    continue;
                };
                // This loop's own reference goes before the wait: a response
                // that ends now must reach `Drop`, which is what tells the
                // pause it left (the registry holds the registration weakly).
                drop(registration);
                // A response that ended before it froze dropped its report.
                if let Ok(Report::Frozen(stream)) = answered.await {
                    streams.push(*stream);
                }
            }
        }
    }

    /// Whether new requests are admitted, for the connections that serve them.
    pub(crate) fn admissions(&self) -> Admissions {
        self.inner.admitting.clone()
    }
}

/// Where one connection is, as the pause reads it.
#[derive(Debug)]
pub(crate) struct ConnectionState {
    inner: Arc<Inner>,
    /// Whether the pause waits for the connection: it neither handed itself over nor writes a
    /// response the pause asks.
    busy: bool,
}

impl ConnectionState {
    /// The connection serves its next request: the pause waits until it hands itself over or
    /// responds.
    pub(crate) fn busy(&mut self) {
        if !self.busy {
            self.busy = true;
            service::lock(&self.inner.connections).busy += 1;
        }
    }

    /// The connection writes a response whose registration the pause asks instead, or ended.
    pub(crate) fn settled(&mut self) {
        if self.busy {
            self.busy = false;
            service::lock(&self.inner.connections).busy -= 1;
            self.inner.changed.notify_waiters();
        }
    }

    /// Hands the connection over at a request boundary: its socket and the request bytes it
    /// read ahead travel to the next image.
    pub(crate) fn idle(mut self, idle: Idle) {
        self.settled();
        service::lock(&self.inner.connections).idle.push(idle);
        self.inner.changed.notify_waiters();
    }
}

impl Drop for ConnectionState {
    fn drop(&mut self) {
        self.settled();
    }
}

/// One response in flight, from its body's start to its end.
#[derive(Debug)]
pub(crate) struct Registration {
    id: u64,
    /// Tells the response to pause at its next event boundary.
    request: watch::Sender<bool>,
    requested: watch::Receiver<bool>,
    registrations: std::sync::Weak<Inner>,
    /// Whether a round asked this response; it is asked at most once.
    asked: AtomicBool,
    /// Where the response reports to the round that asked it: armed by the
    /// round before it raises the pause request, taken by the response's
    /// report or by its drop.
    report: Mutex<Option<oneshot::Sender<Report>>>,
}

impl Registration {
    /// Watches for this response being asked to pause, for a connection that
    /// waits for the next body frame: `changed()` resolves on the request.
    pub(crate) fn watch(&self) -> watch::Receiver<bool> {
        self.requested.clone()
    }

    /// Arms this response's report and asks it to pause; the receiver of its
    /// report, or `None` when a round asked it before.
    fn ask(&self) -> Option<oneshot::Receiver<Report>> {
        if self.asked.swap(true, Ordering::AcqRel) {
            return None;
        }
        let (report, answered) = oneshot::channel();
        *service::lock(&self.report) = Some(report);
        // The report is armed before the request is visible, so a response
        // that sees the request finds its report.
        self.request.send_replace(true);
        Some(answered)
    }

    /// Takes the report the round armed before asking this response to pause.
    fn take_report(&self) -> oneshot::Sender<Report> {
        #[expect(
            clippy::expect_used,
            reason = "a response reports once, after it saw its pause request, which the round \
                      raises only once it armed the report"
        )]
        let report = service::lock(&self.report).take().expect("an armed report");
        report
    }

    /// Reports the response frozen and waits for the exec's decision.
    ///
    /// The connection calls this once, after it saw the pause request. The
    /// socket is not written and the request's engine stream is not read until
    /// the decision arrives, so the response still belongs to this daemon:
    /// [`Decision::Resume`] continues it here, [`Decision::Adopt`] ends it.
    pub(crate) async fn report(&self, mut frozen: FrozenStream) -> Decision {
        let report = self.take_report();
        let (decide, decided) = oneshot::channel();
        frozen.decision = Some(decide);
        // A round that is gone drops the response it was handed, which resumes
        // it (`FrozenStream`'s drop), so the decision always arrives.
        let _ = report.send(Report::Frozen(Box::new(frozen)));
        #[expect(
            clippy::expect_used,
            reason = "a frozen response is decided, or resumes when it is dropped undecided"
        )]
        let decision = decided.await.expect("a decision");
        decision
    }

    /// Reports that the response cannot be handed over at its boundary; its
    /// connection ends it. The connection calls this once, after it saw the
    /// pause request.
    pub(crate) fn unhandable(&self) {
        let _ = self.take_report().send(Report::Unhandable);
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        if let Some(inner) = self.registrations.upgrade() {
            service::lock(&inner.streaming).remove(&self.id);
        }
        // A round waiting for this response's report sees it end before it
        // froze, when the armed report is dropped with it.
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Decision, FrozenStream, Handoff, Idle, Registration};

    /// A frozen response's minimal state: a socket descriptor is all the
    /// pause needs of it beyond the state the connection filled in.
    fn frozen(request_id: &str) -> FrozenStream {
        let (socket, _peer) = std::os::unix::net::UnixStream::pair().expect("a socket pair");
        FrozenStream::new(
            request_id.to_owned(),
            proto::handoff::Stream::default(),
            socket.into(),
        )
    }

    /// Waits until a round asks `registration` to pause.
    async fn asked(registration: &Registration) {
        registration
            .watch()
            .wait_for(|asked| *asked)
            .await
            .expect("the registration's request");
    }

    /// A pause ends when every response in flight has answered: one that ends
    /// before it freezes neither holds the pause nor is handed over.
    #[tokio::test]
    async fn a_response_that_ends_before_it_freezes_does_not_hold_the_pause() {
        let handoff = Handoff::new();
        let kept = handoff.register();
        let ended = handoff.register();
        let freezing = tokio::spawn({
            let kept = Arc::clone(&kept);
            async move {
                asked(&kept).await;
                kept.report(frozen("kept")).await
            }
        });

        // The other response's connection ends before it can freeze.
        drop(ended);

        let paused = handoff.pause().await.streams;
        assert_eq!(
            paused.len(),
            1,
            "only the response that froze is handed over"
        );
        assert_eq!(paused[0].request_id, "kept");

        // The exec's decision reaches the response that froze.
        paused
            .into_iter()
            .next()
            .expect("the frozen response")
            .decide(Decision::Adopt);
        assert_eq!(freezing.await.expect("the freeze task"), Decision::Adopt);
    }

    /// A frozen response the exec drops without a decision resumes here.
    #[tokio::test]
    async fn a_frozen_response_dropped_undecided_resumes() {
        let handoff = Handoff::new();
        let kept = handoff.register();
        let freezing = tokio::spawn({
            let kept = Arc::clone(&kept);
            async move {
                asked(&kept).await;
                kept.report(frozen("kept")).await
            }
        });
        drop(handoff.pause().await.streams);
        assert_eq!(freezing.await.expect("the freeze task"), Decision::Resume);
    }

    /// A pause closes admissions for good, and waits for a connection until it reaches a request
    /// boundary and hands itself over there.
    #[tokio::test]
    async fn a_pause_waits_for_a_request_in_flight_and_takes_its_connection() {
        let handoff = Handoff::new();
        let connection = handoff.connection();
        let pausing = tokio::spawn({
            let handoff = handoff.clone();
            async move { handoff.pause().await }
        });
        tokio::task::yield_now().await;
        assert!(!handoff.admissions().open(), "the pause closed admissions");
        assert!(
            !pausing.is_finished(),
            "the request in flight holds the pause"
        );

        // The request is answered and the connection reaches its boundary with a request's
        // first bytes read ahead.
        let (socket, _peer) = std::os::unix::net::UnixStream::pair().expect("a socket pair");
        connection.idle(Idle {
            descriptor: socket.into(),
            read_ahead: b"GET /health".to_vec(),
        });
        let paused = pausing.await.expect("the pause task");
        assert!(paused.streams.is_empty());
        assert_eq!(paused.idle.len(), 1);
        assert_eq!(paused.idle[0].read_ahead, b"GET /health");
        assert!(!handoff.admissions().open(), "admissions stay closed");
    }

    /// A pause hands over a response that registers while it is pausing, so
    /// the handed set is what is in flight when the pause ends.
    ///
    /// One response holds the pause open until the test says so, so a
    /// registration that happens while the pause runs is a registration into a
    /// pause that has not concluded.
    #[tokio::test]
    async fn a_response_that_registers_during_the_pause_is_handed_over_too() {
        let handoff = Handoff::new();
        let held = handoff.register();
        let (round_runs, running) = tokio::sync::oneshot::channel();
        let (go_on, released) = tokio::sync::oneshot::channel();
        let freezing = tokio::spawn({
            let held = Arc::clone(&held);
            async move {
                asked(&held).await;
                round_runs.send(()).expect("the test waits for the round");
                released.await.expect("the pause goes on");
                held.report(frozen("held")).await
            }
        });
        let pausing = tokio::spawn({
            let handoff = handoff.clone();
            async move { handoff.pause().await }
        });
        running.await.expect("the round asked the held response");

        let late = handoff.register();
        let waiting = tokio::spawn(async move {
            asked(&late).await;
            late.report(frozen("late")).await
        });
        go_on.send(()).expect("the pause goes on");

        let paused = pausing.await.expect("the pause task").streams;
        assert!(
            paused.iter().any(|stream| stream.request_id == "late"),
            "the response registered during the pause is handed over"
        );
        assert!(
            paused.iter().any(|stream| stream.request_id == "held"),
            "the response that held the pause is handed over"
        );
        for stream in paused {
            stream.decide(Decision::Resume);
        }
        assert_eq!(freezing.await.expect("the held response"), Decision::Resume);
        assert_eq!(
            waiting.await.expect("the late registration"),
            Decision::Resume
        );
    }
}
